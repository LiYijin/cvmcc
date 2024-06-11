//===- TranslateNPUToLLVM.cpp - Convert NPU to LLVMIR --------===//
//
// This file implements the translation of the NPU dialect to LLVM IR:
// npu -> LLVM IR
//
//===----------------------------------------------------------------------===//
#include "NPU/Passes/PassDetails.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"

#include "NPU/NPUToLLVMIRTranslation.h"
#include "NPU/NPUDialect.h"
#include "NPU/Passes/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "NPU/MyDebug.h"
#include "llvm/Transforms/Scalar/HACL/MemAllocaTransform.h"
#include "llvm/Transforms/Scalar/HACL/LoopDedicatedExitInserting.h"
#include "llvm/Transforms/Scalar/HACL/GemmDMATransform.h"
#include "llvm/Transforms/Scalar/HACL/SyncInsertTransform.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/IntrinsicsHivm.h"
#include "llvm/IR/IRBuilder.h"


using namespace mlir;
using namespace npu;

namespace TranslateNPUToLLVMSpace{
  void clearMLIRValueToLLVMValueMap();
  void replacePHIPtr(llvm::Function *F);
  extern unsigned nameSpaceBurstLen;

  struct TranslateNPUToLLVMPass : public TranslateNPUToLLVMBase<TranslateNPUToLLVMPass> {
    TranslateNPUToLLVMPass(std::string npuIRDumpFile, unsigned vectorizeSize) {
      this->npuIRDumpFile = npuIRDumpFile;
      this->vectorizeSize = vectorizeSize;
      if(vectorizeSize == 1) {
        // If vectorizeSize is 1, it means we use scalar unit to compute, but we
        // still need vector unit to execute some compute which scalar unit do
        // not support(such as expf), in such case, we load a scalar value from
        // GM -> broadcast to a minimized veector(i.e. element number is 8) ->
        // execute vector compute -> load scalar value from vector -> store
        // scalar value to GM. So when vectorizeSize is 1, we set
        // nameSpaceBurstLen = 1.
        nameSpaceBurstLen = 1;
      } else {
        nameSpaceBurstLen = vectorizeSize / 8;
        if(vectorizeSize % 8 != 0) {
          ICT_ERROR("Error! TranslateNPUToLLVMPass::TranslateNPUToLLVMPass(): "
                    "vectorizeSize should be multiple of 8, but got: " << vectorizeSize);
          exit(-1);
        }
      }
    }
    void runOnOperation() override;
    void processMetadatas(llvm::Function *F);
    void callOtherPasses(llvm::Function *F);
    void processGpuModule(mlir::gpu::GPUModuleOp gpuModule, mlir::ModuleOp moduleOp);
    void printLLVMIRToFile(llvm::Module *llvmModule);
    void demangleName(const std::string &mangledName,
                      std::string &demangledName);
  };
} // end TranslateNPUToLLVMSpace namespace

using namespace TranslateNPUToLLVMSpace;
// Demangle function name.
void TranslateNPUToLLVMPass::demangleName(const std::string &mangledName,
                              std::string &demangledName) {
  ICT_DEBUG("TranslateNPUToLLVMPass::demangleName(): entering, mangledName: " << mangledName);
  size_t size = 1;
  char *buf = static_cast<char *>(std::malloc(size));

  llvm::ItaniumPartialDemangler demangler;
  if (demangler.partialDemangle(mangledName.c_str())) {
    ICT_ERROR("Failed to demangle function name");
    exit(-1);
  }
  char* result = demangler.getFunctionBaseName(buf, &size);
  CHECK_NULLPTR(result);
  demangledName = std::string(result);
}

void TranslateNPUToLLVMPass::callOtherPasses(llvm::Function *F) {
  llvm::Module *llvmModule = F->getParent();
  std::unique_ptr<llvm::legacy::FunctionPassManager> FPM;
  FPM = std::make_unique<llvm::legacy::FunctionPassManager>(llvmModule);

  FPM->add(createHACLMemAllocaTransformPass());
  FPM->add(createLoopDedicatedExitInsertingPass());
  FPM->add(createHACLGemmDMATransformPass());
  FPM->add(createHACLSyncInsertTransformPass());
  FPM->doInitialization();
  FPM->run(*F);
  ICT_DEBUG("TranslateNPUToLLVMPass::callOtherPasses(): over");
}

void TranslateNPUToLLVMPass::processMetadatas(llvm::Function *F) {
  F->addFnAttr("target-cpu", "dav-c100");
  F->addFnAttr("target-features", "+dav-c100");
  F->addFnAttr("correctly-rounded-divide-sqrt-fp-math", "false");
  F->addFnAttr("disable-tail-calls", "false");
  F->addFnAttr("frame-pointer", "all");
  F->addFnAttr("less-precise-fpmad", "false");
  F->addFnAttr("min-legal-vector-width", "0");
  F->addFnAttr("no-infs-fp-math", "false");
  F->addFnAttr("no-jump-tables", "false");
  F->addFnAttr("no-nans-fp-math", "false");
  F->addFnAttr("no-signed-zeros-fp-math", "false");
  F->addFnAttr("no-trapping-math", "false");
  F->addFnAttr("stack-protector-buffer-size", "8");
  F->addFnAttr("unsafe-fp-math", "false");
  F->addFnAttr("use-soft-float", "false");

  F->setDSOLocal(true);

  F->setUnnamedAddr(llvm::GlobalVariable::UnnamedAddr::Local);

  llvm::Module *llvmModule = F->getParent();
  llvmModule->setTargetTriple("hiipu64-hisilicon-cce");
  llvmModule->setDataLayout("e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n64-S64");

  // add hivm.annotation.
  llvm::LLVMContext &context = F->getContext();
  SmallVector<Metadata *, 3> MDs;
  MDs.push_back(llvm::ValueAsMetadata::get(F));
  MDs.push_back(llvm::MDString::get(context, "kernel"));
  MDs.push_back(llvm::ValueAsMetadata::get(
      llvm::ConstantInt::get(llvm::IntegerType::get(context, 32), APInt(32, 1))));

  NamedMDNode *hivmMetadata =
      llvmModule->getOrInsertNamedMetadata("hivm.annotations");
  hivmMetadata->addOperand(llvm::MDNode::get(context, MDs));

  // add llvm.ident metadata.
  llvm::NamedMDNode *identMetadata =
    llvmModule->getOrInsertNamedMetadata("llvm.ident");
  std::string version = "ACT_1.0";

  llvm::Metadata *identNode[] = {llvm::MDString::get(context, version)};
  identMetadata->addOperand(llvm::MDNode::get(context, identNode));

  // add llvm.module.flags metadata: wchar_size
  llvmModule->addModuleFlag(llvm::Module::Error, "wchar_size", 4);
}

void TranslateNPUToLLVMPass::printLLVMIRToFile(llvm::Module *llvmModule) {
  std::error_code EC;
  llvm::raw_fd_ostream outputFile(npuIRDumpFile, EC);

  // 将模块输出到文件中
  llvmModule->print(outputFile, nullptr);

  // 关闭文件
  outputFile.close();
}

void TranslateNPUToLLVMPass::processGpuModule(mlir::gpu::GPUModuleOp gpuModule, mlir::ModuleOp moduleOp) {
  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): entering, the gpuModule: \n");
  gpuModule.dump();
  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): entering, the gpuModule: end\n");
  mlir::ModuleOp tmpModule(
      mlir::ModuleOp::create(mlir::OpBuilder(moduleOp->getContext()).getUnknownLoc()));
  // Clone the gpuModule into tmpModule. i.e. construct a `clean` tmpModule.
  tmpModule->getRegion(0).front().erase();

  IRMapping mapping;
  gpuModule->getRegion(0).cloneInto(&tmpModule->getRegion(0), mapping);

  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): tmpModule: \n");
  tmpModule.dump();
  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): tmpModule: end\n");

  mlir::LLVM::LLVMFuncOp llvmFuncOp = llvm::dyn_cast_or_null<LLVM::LLVMFuncOp>(
      tmpModule->getRegion(0).front().front());
  if(!llvmFuncOp) {
    ICT_ERROR("Error! TranslateNPUToLLVMPass::runOnOperation(): !llvmFuncOp\n");
    exit(-1);
  }
  llvm::StringRef funcName = llvmFuncOp.getSymName();

  // Clear the MLIRValue to LLVMValue map.
  clearMLIRValueToLLVMValueMap();

  llvm::LLVMContext llvmContext;
  std::unique_ptr<llvm::Module> llvmModule =
      translateModuleToLLVMIR(tmpModule, llvmContext, "myLLVMDialectModule");
  if (!llvmModule) {
    ICT_ERROR("Failed to translate NPU to LLVM IR");
    exit(-1);
  }

  ICT_DEBUG("TranslateNPUToLLVMPass::processGPUModule(): after translate, llvmModule: \n");
  llvm::errs() << *llvmModule;
  ICT_DEBUG("TranslateNPUToLLVMPass::processGPUModule(): after translate, llvmModule: end\n");

  /// Call other passes: alloc memory, insert sync, etc.
  // Get the kernel function of the module
  llvm::Function *F = llvmModule->getFunction(funcName);
  CHECK_NULLPTR(F);

  replacePHIPtr(F);

  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): after replacePHIPtr, "
            "llvmModule: \n");
  llvm::errs() << *llvmModule;
  ICT_DEBUG("TranslateNPUToLLVMPass::processGpuModule(): after replacePHIPtr, "
            "llvmModule: end\n");

  callOtherPasses(F);
  if(llvm::verifyFunction(*F, &llvm::errs())) {
    ICT_ERROR("Error! TranslateNPUToLLVMPass::runOnOperation(): verifyFunction failed\n");
    exit(-1);
  }

  CHECK_NULLPTR(llvmModule);

  // After all passes over, add funtion metadata.
  processMetadatas(F);

  // Demangle the function name
  std::string manglingName = F->getName().str();
  bool hasKernelSuffix = false;
  if(F->getName().ends_with("_kernel")) {
    hasKernelSuffix = true;
    manglingName = manglingName.substr(0, manglingName.size() -
                                            std::string("_kernel").size());
  }

  // std::string demangledName;
  // demangleName(manglingName, demangledName);
  // demangledName += "_kernel";
  // F->setName(demangledName);

  // Append blocksize to function name
  char *blockSizeStr = std::getenv("POLYGEIST_GPU_KERNEL_BLOCK_SIZE");
  if (blockSizeStr == NULL) {
    ICT_ERROR(
        "TranslateNPUToLLVMPass::processGpuModel: Cannot get POLYGEIST_GPU_KERNEL_BLOCK_SIZE from environment variable.");
    exit(-1);
  }
  unsigned blockSize = std::stoi(blockSizeStr);

  manglingName += "_blocksize" + std::to_string(blockSize);
  if (hasKernelSuffix)
    manglingName += "_kernel";
  F->setName(manglingName);

  // Print llvmModule to `npuIRDumpFile`
  // Note:: now only the last gpuModule will be printed to file, because it
  // overwrites the previous gpuModules.
  printLLVMIRToFile(llvmModule.get());

  tmpModule->erase();
}

void TranslateNPUToLLVMPass::runOnOperation() {
  mlir::ModuleOp moduleOp = getOperation();
  std::vector<mlir::gpu::GPUModuleOp> gpuModules;
  moduleOp->walk([&](mlir::gpu::GPUModuleOp gpum) {
    // For now, skip other vecadd kernels, only process vecadd kernel with
    // blockDimX = 512.
    auto llvmFunc = llvm::dyn_cast_or_null<LLVM::LLVMFuncOp>(
        gpum.getBodyRegion().front().front());
    if(llvmFunc) {
      gpuModules.push_back(gpum);
    }
    
  });

  for(auto gpuModule : gpuModules) {
    processGpuModule(gpuModule, moduleOp);
  }
}

std::unique_ptr<mlir::Pass>
mlir::npu::createTranslateNPUToLLVMPass(std::string npuIRDumpFile,
                                        unsigned vectorizeSize) {
  return std::make_unique<TranslateNPUToLLVMPass>(npuIRDumpFile, vectorizeSize);
}

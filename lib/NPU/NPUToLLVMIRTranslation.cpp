//=====-====- NPUToLLVMIRTranslation.cpp - Translate NPU to LLVM IR -=========//
//
// This file implements a translation between the NPU dialect and LLVM IR.
//
//===----------------------------------------------------------------------===//

#include "NPU/NPUToLLVMIRTranslation.h"
#include "NPU/NPUDialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsHivm.h"
#include "NPU/NPUToLLVMIRTranslation.h"
#include "NPU/MyDebug.h"

using namespace mlir;
using namespace mlir::LLVM;
using namespace llvm;

// BURST_LEN * 32(bytes) / sizeof(float) = 8 is element_once, i.e. copy 8
// elements once.
// BURST_LEN * 8 = VECTOR_SIZE
#define BURST_LEN 1

namespace {
  unsigned ub_var_id = 0;
  llvm::DenseMap<mlir::Value, llvm::Value *> mlirValueToLLVMValueMap;

  // WARNING: all arguments of getBinaryConfig() are (1, 1, 1, 1, 8, 8, 8)?
  int64_t getBinaryConfig(uint8_t RepeatTime, uint8_t DstBlock,
                                    uint8_t SrcBlock0, uint8_t SrcBlock1,
                                    uint8_t DstStride, uint8_t SrcStride0,
                                    uint8_t SrcStride1) {
    const uint32_t POS_DSTBLOCK = 0;
    const uint32_t POS_SRCBLOCK0 = 8;
    const uint32_t POS_SRCBLOCK1 = 16;
    const uint32_t POS_DSTSTRIDE = 24;
    const uint32_t POS_SRCSTRIDE0 = 32;
    const uint32_t POS_SRCSTRIDE1 = 40;
    const uint32_t POS_REPEAT = 56;

    int64_t ret = 0;
    ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
    ret |= (uint64_t)SrcBlock0 << POS_SRCBLOCK0;
    ret |= (uint64_t)SrcBlock1 << POS_SRCBLOCK1;
    ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
    ret |= (uint64_t)SrcStride0 << POS_SRCSTRIDE0;
    ret |= (uint64_t)SrcStride1 << POS_SRCSTRIDE1;
    ret |= (uint64_t)SrcStride1 << POS_SRCSTRIDE1;
    ret |= (uint64_t)RepeatTime << POS_REPEAT;

    return ret;
  }

  // Note: now, only BurstLen is variable, others are hard-coded.
  // Compute config value by BurstNum, BurstLen, DstStride, SrcStride
  int64_t GetMovConfig() {
    uint16_t BurstNum = 1;
    uint16_t BurstLen = BURST_LEN;
    uint16_t SrcStride = 0;
    uint16_t DstStride = 0;
    const uint32_t POS_NBURST = 4;
    const uint32_t POS_LENBURST = 16;
    const uint32_t POS_SRCSTRIDE = 32;
    const uint32_t POS_DSTSTRIDE = 48;
    int64_t config = 0;
    config |= (uint64_t)BurstNum << POS_NBURST;
    config |= (uint64_t)BurstLen << POS_LENBURST;
    config |= (uint64_t)SrcStride << POS_SRCSTRIDE;
    config |= (uint64_t)DstStride << POS_DSTSTRIDE;
    return config;
  }

/// Implementation of the dialect interface that converts operations belonging
/// to the NPU dialect to LLVM IR.
class NPUDialectLLVMIRTranslationInterface
    : public LLVMTranslationDialectInterface {
public:
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;
  void translateMovOutToUBOp(mlir::npu::MovOutToUBOp op,
                             llvm::IRBuilderBase &builder,
                             LLVM::ModuleTranslation &moduleTranslation) const;
  void translateMovUBToOutOp(mlir::npu::MovUBToOutOp op,
                             llvm::IRBuilderBase &builder,
                             LLVM::ModuleTranslation &moduleTranslation) const;
  void translateVAddF32Op(mlir::npu::VAddF32Op op, llvm::IRBuilderBase &builder,
                          LLVM::ModuleTranslation &moduleTranslation) const;

  /// Translates the given operation to LLVM IR using the provided IR builder
  /// and saving the state in `moduleTranslation`.
  LogicalResult
  convertOperation(Operation *op, llvm::IRBuilderBase &builder,
                   LLVM::ModuleTranslation &moduleTranslation) const final {
    Operation &opInst = *op;

    if(mlir::npu::MovOutToUBOp movOutToUBOp = dyn_cast<mlir::npu::MovOutToUBOp>(opInst)) {
      ICT_DEBUG("Found MovOutToUBOp\n");
      translateMovOutToUBOp(movOutToUBOp, builder, moduleTranslation);
      return success();
    }
    if(mlir::npu::MovUBToOutOp movUBToOutOp = dyn_cast<mlir::npu::MovUBToOutOp>(opInst)) {
      ICT_DEBUG("Found MovUBToOutOp\n");
      translateMovUBToOutOp(movUBToOutOp, builder, moduleTranslation);
      return success();
    }
    if(mlir::npu::VAddF32Op vAddF32op = dyn_cast<mlir::npu::VAddF32Op>(opInst)) {
      ICT_DEBUG("Found VAddF32Op\n");
      translateVAddF32Op(vAddF32op, builder, moduleTranslation);
      return success();
    }

    return failure();
  }

};

void NPUDialectLLVMIRTranslationInterface::translateMovOutToUBOp(
    mlir::npu::MovOutToUBOp op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *MOV_OUT_TO_UBFunc = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_MOV_OUT_TO_UB);
  ICT_DEBUG("MOV_OUT_TO_UB intrinsic create over\n");

  /// Get i8src
  // Get llvm ptr corresponding to the dialect's src address
  llvm::Value *i8src = moduleTranslation.lookupValue(op.getSrcAddr());
  CHECK_NULLPTR(i8src);
  if (i8src->getType()->getPointerAddressSpace() != 1) {
    ICT_DEBUG("i8src->getType()->getPointerAddressSpace() != 1\n");
    exit(-1);
  }

  // Get i8dst: addrspace 6
  llvm::Type *ubDstFloatPtrType =
      llvm::PointerType::get(builder.getFloatTy(), 6);
  Function *Callee = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_GET_ADDR, ubDstFloatPtrType);
  unsigned numElements = op.getNumElems();
  llvm::Value *sizeValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
  llvm::Value *IDValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
  SmallVector<llvm::Value *, 2> Args;
  Args.push_back(sizeValue);
  Args.push_back(IDValue);
  llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
  CHECK_NULLPTR(Get_ADDRInst);

  llvm::Value *i8dst = Get_ADDRInst;
  mlirValueToLLVMValueMap[op.getRes()] = i8dst;

  /// Get config
  int64_t config = GetMovConfig();
  ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

  /// Create MOV_OUT_TO_UB intrinsic call.
  MOV_OUT_TO_UBFunc->setDoesNotThrow();
  SmallVector<llvm::Value *, 3> MOV_OUT_TO_UBArgs;
  MOV_OUT_TO_UBArgs.push_back(i8dst);
  MOV_OUT_TO_UBArgs.push_back(i8src);
  MOV_OUT_TO_UBArgs.push_back(configValue);
  builder.CreateCall(MOV_OUT_TO_UBFunc, MOV_OUT_TO_UBArgs);
}

void NPUDialectLLVMIRTranslationInterface::translateMovUBToOutOp(
    mlir::npu::MovUBToOutOp op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *MOV_UB_TO_OUTFunc = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_MOV_UB_TO_OUT, {});
  ICT_DEBUG("MOV_UB_TO_OUT intrinsic create over\n");

  /// Get i8dst
  // Get llvm ptr corresponding to the dialect's dst address
  llvm::Value *i8dst = moduleTranslation.lookupValue(op.getDstAddr());
  CHECK_NULLPTR(i8dst);
  if (i8dst->getType()->getPointerAddressSpace() != 1) {
    ICT_DEBUG("i8dst->getType()->getPointerAddressSpace() != 1\n");
    exit(-1);
  }
  /// Get i8src: addrspace 6
  mlir::Value src = op.getValueToStore();
  if (mlirValueToLLVMValueMap.find(src) == mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("src not found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  llvm::Value *i8src = mlirValueToLLVMValueMap[src];

  /// Get config
  int64_t config = GetMovConfig();
  ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

  /// Create MOV_UB_TO_OUT intrinsic call.
  MOV_UB_TO_OUTFunc->setDoesNotThrow();
  SmallVector<llvm::Value *, 3> MOV_UB_TO_OUTArgs;
  MOV_UB_TO_OUTArgs.push_back(i8dst);
  MOV_UB_TO_OUTArgs.push_back(i8src);
  MOV_UB_TO_OUTArgs.push_back(configValue);
  builder.CreateCall(MOV_UB_TO_OUTFunc, MOV_UB_TO_OUTArgs);
}

void NPUDialectLLVMIRTranslationInterface::translateVAddF32Op(
    mlir::npu::VAddF32Op op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *VADD_f32Func = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_VADD_f32, {});
  ICT_DEBUG("VADD_F32 intrinsic create over\n");

  mlir::Value res = op.getRes();
  mlir::Value lhs = op.getLhs();
  mlir::Value rhs = op.getRhs();

  if (mlirValueToLLVMValueMap.find(lhs) == mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("lhs not found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  if (mlirValueToLLVMValueMap.find(rhs) == mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("rhs not found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }

  /// Get i8dst: addrspace 6
  llvm::Type *ubDstFloatPtrType =
      llvm::PointerType::get(builder.getFloatTy(), 6);
  Function *Callee = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_GET_ADDR, ubDstFloatPtrType);
  unsigned numElements = op.getNumElems();
  llvm::Value *sizeValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
  llvm::Value *IDValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
  SmallVector<llvm::Value *, 2> Args;
  Args.push_back(sizeValue);
  Args.push_back(IDValue);
  llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
  CHECK_NULLPTR(Get_ADDRInst);

  llvm::Value *i8dst = builder.CreateBitCast(
      Get_ADDRInst, llvm::PointerType::get(builder.getInt8PtrTy(), 6));
  mlirValueToLLVMValueMap[res] = i8dst;

  /// Get lhs and rhs: addrspace 6
  llvm::Value *lhsValue = mlirValueToLLVMValueMap[lhs];
  llvm::Value *rhsValue = mlirValueToLLVMValueMap[rhs];

  /// Get VADD's config
  int64_t VADDConfig = getBinaryConfig(1, 1, 1, 1, 8, 8, 8);
  llvm::Value *VADDConfigValue =
      ConstantInt::get(builder.getInt64Ty(), VADDConfig);

  /// Create VADD intrinsic call.
  SmallVector<llvm::Value *, 4> VADDArgs;
  VADDArgs.push_back(i8dst);
  VADDArgs.push_back(lhsValue);
  VADDArgs.push_back(rhsValue);
  VADDArgs.push_back(VADDConfigValue);
  builder.CreateCall(VADD_f32Func, VADDArgs);
}

} // namespace


void mlir::registerNPUDialectTranslation(DialectRegistry &registry) {
  registry.insert<npu::NPUDialect>();
  registry.addExtension(+[](MLIRContext *ctx, npu::NPUDialect *dialect) {
    dialect->addInterfaces<NPUDialectLLVMIRTranslationInterface>();
  });
}

void mlir::registerNPUDialectTranslation(MLIRContext &context) {
  DialectRegistry registry;
  registerNPUDialectTranslation(registry);
  context.appendDialectRegistry(registry);
}
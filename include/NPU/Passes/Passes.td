#ifndef NPU_PASSES
#define NPU_PASSES

include "mlir/Pass/PassBase.td"
include "mlir/Rewrite/PassUtil.td"

def TranslateNPUToLLVM : Pass<"translate-npu-to-llvm", "mlir::ModuleOp"> {
  let summary = "Translate NPU dialect to LLVM IR";
  let constructor = "mlir::npu::createTranslateNPUToLLVMPass()";
  let dependentDialects = [
    "memref::MemRefDialect",
    "LLVM::LLVMDialect"
  ];
  let options = [
    Option<"npuIRDumpFile", "npuIRDumpFile", "std::string", 
            /*default=*/"\"ascend-file.ll\"", "dump NPU IR to this file">,
    Option<"vectorizeSize", "vectorize-size", "unsigned",
           /*vectorize size default=1*/"1",
           "The vectorize size, 1 or multiples of 8">
  ];
}

#endif // NPU_PASSES
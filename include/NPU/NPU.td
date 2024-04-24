//===- NPU.td - NPU dialect ------------------------------------*- tablegen -*-===//
//
// This file declares the NPU dialect.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_DIALECT
#define NPU_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let description = [{}];
  let cppNamespace = "::mlir::npu";
}



class NPU_Op<string mnemonic, list<Trait> traits = []> 
  : Op<NPU_Dialect, mnemonic, traits>;

def VAddF32Op : NPU_Op<"vadd", [Pure]> {
  let summary = "Vector add operation";
  let description = [{
    The `vadd` operation adds two vectors element-wise.
  }];

  let arguments = (ins AnyVector:$lhs, AnyVector:$rhs, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];
}

def MovOutToUBOp : NPU_Op<"mov_out_to_ub", [MemoryEffects<[MemRead]>]> {
  let summary = "Move data from main memory to UB";
  let description = [{
    The `npu.mov_out_to_ub` op represents loading data from global
    memory to ub. This op represents the distributed version of a 
    `vector.transfer_read` as an intermediate step between lowering 
    from `vector.transfer_read` to `npu.mov_out_to_ub`.
  }];

  // TODO: The 2nd argument is num of elements or num of bytes? or num of 
  // 256 bytes?
  let arguments = (ins 
    Arg<LLVM_AnyPointer, "the address to move data from", [MemRead]>:$srcAddr, 
    I32Attr:$numElems
  );
  
  let results = (outs AnyVector:$res);
}

def MovUBToOutOp : NPU_Op<"mov_ub_to_out", [MemoryEffects<[MemWrite]>]> {
  let summary = "Move data from UB to main memory";
  let description = [{
    The `npu.mov_ub_to_out` op represents storing data from ub to global
    memory. This op represents the distributed version of a 
    `vector.transfer_write` as an intermediate step between lowering from 
    `vector.transfer_write` to `npu.mov_ub_to_out`.
  }];

  let arguments = (ins 
    Arg<LLVM_AnyPointer, "the address to store data to", [MemWrite]>:$dstAddr, 
    AnyVector:$valueToStore, 
    I32Attr:$numElems
  );

}

#endif // NPU_DIALECT

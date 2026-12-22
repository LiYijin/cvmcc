//===- NPU.td - NPU dialect ------------------------------------*- tablegen -*-===//
//
// This file declares the NPU dialect.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_DIALECT
#define NPU_DIALECT

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let description = [{}];
  let cppNamespace = "::mlir::npu";
}

def NRAMPointer : LLVM_OpaquePointerInAddressSpace<6>;

class NPU_Op<string mnemonic, list<Trait> traits = []> 
  : Op<NPU_Dialect, mnemonic, traits>;

def VAddF32Op : NPU_Op<"vadd", [Pure]> {
  let summary = "Vector add operation";
  let description = [{
    The `vadd` operation adds two vectors element-wise.
  }];

  let arguments = (ins
      AnyVector:$lhs,
      AnyTypeOf<[AnyVector, F32]>:$rhs,
      I32Attr:$numElems);

  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VSubF32Op : NPU_Op<"vsub_f32", [Pure]> {
  let summary = "Vector float32 sub operation";
  let description = [{
    The `vsub_f32` operation subs two vectors element-wise.
  }];

  let arguments = (ins
      AnyVector:$lhs,
      AnyTypeOf<[AnyVector, F32]>:$rhs,
      I32Attr:$numElems);

  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VMulF32Op : NPU_Op<"vmul_f32", [Pure]> {
  let summary = "Vector float32 mul operation";
  let description = [{
    The `vmul_f32` operation muls two vectors element-wise.
  }];

  let arguments = (ins
      AnyVector:$lhs,
      AnyTypeOf<[AnyVector, F32]>:$rhs,
      I32Attr:$numElems);

  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VDivF32Op : NPU_Op<"vdiv_f32", [Pure]> {
  let summary = "Vector float32 div operation";
  let description = [{
    The `vdiv_f32` operation divs two vectors element-wise.
  }];

  let arguments = (ins AnyVector:$lhs, AnyVector:$rhs, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizeMethod = 1;
}

def VExpF32Op : NPU_Op<"vexp_f32", [Pure]> {
  let summary = "Vector float32 exp operation";
  let description = [{
    The `vexp_f32` operation compute exp value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VRsqrtF32Op : NPU_Op<"vrsqrt_f32", [Pure]> {
  let summary = "Vector float32 rsqrt operation";
  let description = [{
    The `vrsqrt_f32` operation compute rsqrt value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VSqrtF32Op : NPU_Op<"vsqrt_f32", [Pure]> {
  let summary = "Vector float32 sqrt operation";
  let description = [{
    The `vsqrt_f32` operation compute sqrt value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VLogF32Op : NPU_Op<"vlog_f32", [Pure]> {
  let summary = "Vector float32 log operation.";

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let hasCanonicalizer = 1;
}

def VAbsF32Op : NPU_Op<"vabs_f32", [Pure]> {
  let summary = "Vector float32 abs operation.";

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let hasCanonicalizer = 1;
}

def VMaxF32Op : NPU_Op<"vmax_f32", [Pure]> {
  let summary = "Vector float32 max operation";
  let description = [{
    The `vmax_f32` operation compute max value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$lhs, AnyVector:$rhs, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];
}

def VMinF32Op : NPU_Op<"vmin_f32", [Pure]> {
  let summary = "Vector float32 min operation";
  let description = [{
    The `vmin_f32` operation compute min value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$lhs, AnyVector:$rhs, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$lhs, "Value":$rhs, "IntegerAttr":$numElems)>
  ];
}

def VGeluF32Op : NPU_Op<"vgelu_f32", [Pure, AllTypesMatch<["operand", "res"]>]> {
  let summary = "Vector float32 GeLU operation";

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let hasCanonicalizer = 1;
}

def VTanhF32Op : NPU_Op<"vtanh_f32", [Pure]> {
  let summary = "Vector float32 tanh operation";
  let description = [{
    The `vtanh_f32` operation compute tanh value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VSigmoidF32Op : NPU_Op<"vsigmoid_f32", [Pure]> {
  let summary = "Vector float32 sigmoid operation";
  let description = [{
    The `vsigmoid_f32` operation compute sigmoid value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizer = 1;
}

def VRecipF32Op : NPU_Op<"vrecip_f32", [Pure]> {
  let summary = "Vector float32 recip operation";
  let description = [{
    The `vrecip_f32` operation compute reciprocal value of input vector element-wise.
  }];

  let arguments = (ins AnyVector:$operand, I32Attr:$numElems);
  let results = (outs AnyVector:$res);

  let builders = [
    OpBuilder<(ins "Value":$operand, "IntegerAttr":$numElems)>
  ];

  let hasCanonicalizeMethod = 1;
}

def SigmoidOp : NPU_Op<"sigmoid", [Pure, SameOperandsAndResultType]> {
  let summary = "Scalar float sigmoid operation";

  let arguments = (ins AnyTypeOf<[AnyFloat, AnyVector]>:$operand);
  let results = (outs AnyTypeOf<[AnyFloat, AnyVector]>:$res);
}

def GeluOp : NPU_Op<"gelu", [Pure, SameOperandsAndResultType]> {
  let summary = "Scalar float GeLU operation";

  let arguments = (ins AnyTypeOf<[AnyFloat, AnyVector]>:$operand);
  let results = (outs AnyTypeOf<[AnyFloat, AnyVector]>:$res);
}

def NPU_BlockIdOp : NPU_Op<"block_id", [Pure]> {
  let summary = "Get block id";
  let description = [{
    The `npu.block_id` operation returns the block id.
  }];

  let arguments = (ins
      DefaultValuedOptionalAttr<StrAttr, "\"X\"">:$dimension);

  let results = (outs I64:$res);
}

def NPU_BlockNumOp : NPU_Op<"block_num", [Pure]> {
  let summary = "Get block num";
  let description = [{
    The `npu.block_num` operation returns the block num.
  }];

  let arguments = (ins
      DefaultValuedOptionalAttr<StrAttr, "\"X\"">:$dimension);
      
  let results = (outs I64:$res);
}

def AtomicAddF32Op : NPU_Op<"atomic_add_f32", [MemoryEffects<[MemWrite, MemWrite]>]> {
  let summary = "Atomic add f32 operation";
  // NOTE: Is scalar atomic_add_f32 possible? Or only vector type?
  let description = [{
    The `atomic_add_f32` operation atomically adds a float32 vector to a 
    float32 vector in memory.
  }];
  let arguments = (ins 
    Arg<LLVM_AnyPointer, "the address to add to", [MemWrite]>:$dstAddr, 
    AnyVector:$valueToAdd, 
    I32Attr:$numElems
  );
}

def LoadF32Op : NPU_Op<"load_f32", [MemoryEffects<[MemRead]>]> {
  let summary = "Load float32 from vector(ub memory)";
  let description = [{
    The `load_f32` operation loads vector(ub memory)'s first scalar float32 value.
  }];

  let arguments = (ins AnyVector:$srcVector);
  let results = (outs F32:$res);

  let hasCanonicalizeMethod = 1;
}

def NPU_MOVEVF32Op : NPU_Op<"movev_f32", [Pure]> {
  let summary = "broadcast float32 scalar to vector";
  let description = [{
    The `movev_f32` operation broadcast a float32 scalar to a vector.
  }];

  let arguments = (ins F32:$scalar, I32Attr:$numElems);
  let results = (outs AnyVector:$res);
}

def AllocaOp : NPU_Op<"alloca", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocate memory on ub";
  let description = [{
    The `alloca` operation allocates memory on ub.
  }];

  let arguments = (ins I32Attr:$numElems);
  let results = (outs Res<NRAMPointer, "", [MemAlloc<AutomaticAllocationScopeResource>]>:$addrPtr);
}

// The reason why there are 2 types `mov_ub_to_ub`, is that at the beginning, 
// the ub variable in NPU dialect is in the form of vector, after introducing
// shared memory, the ub has another form: pointer, so design 2 `move_ub_to_ub`
// to move data between these 2 forms ub.
def MovUBToUBReadOp : NPU_Op<"mov_ub_to_ub_read", [MemoryEffects<[MemRead]>]> {
  let summary = "Move/Read data from ub(ptr) to ub(vector)";
  let description = [{
    The `npu.mov_ub_to_ub_read` op represents moving data from ub memory to ub vector.
  }];

  let arguments = (ins 
    Arg<LLVM_AnyPointer, "the ub address to move data from", [MemRead]>:$srcAddr, 
    I32Attr:$numElems
  );
  let results = (outs AnyVector:$res);

  let hasCanonicalizeMethod = 1;
}

def MovUBToUBWriteOp : NPU_Op<"mov_ub_to_ub_write", [MemoryEffects<[MemWrite]>]> {
  let summary = "Move/Write data from ub(vector) to ub(ptr)";
  let description = [{
    The `npu.mov_ub_to_ub_write` op represents moving data from ub vector to ub memory.
  }];

  let arguments = (ins 
    Arg<LLVM_AnyPointer, "the ub address to move data to", [MemWrite]>:$dstAddr,
    AnyVector:$valueToStore,
    I32Attr:$numElems
  );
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

def MlpOp : NPU_Op<"mlp", [Pure]> {
  let summary = "Perform a Cambricon NPU mlp operation.";
  let description = [{}];

  let arguments = (ins
    AnyVector:$input,
    AnyVector:$filter,
    I32Attr:$numRows,
    I32Attr:$numCols);

  let results = (outs AnyVector:$res);
}

def ReshapeFilterOp : NPU_Op<"reshape_filter", [Pure]> {
  let summary = "Perform a Cambricon NPU reshape filter operation.";
  let description = [{}];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$batch,
    I32Attr:$channels,
    I32Attr:$height,
    I32Attr:$width);

  let results = (outs AnyVector:$res);
}

def TransposeOp : NPU_Op<"transpose", [Pure]> {
  let summary = "Perform a 2D transpose operation.";
  let description = [{}];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$numRows,
    I32Attr:$numCols);
  
  let results = (outs AnyVector:$res);
}

// def NPU_ReductionKindAttr : I64EnumAttr<"ReductionKind", "",
//     [
//       I64EnumAttrCase<"SUM", 0, "sum">,
//       I64EnumAttrCase<"MAX", 1, "max">,
//       I64EnumAttrCase<"MIN", 2, "min">,
//       /* TODO */
//     ]> {
//   let cppNamespace = "::mlir::npu";
// }

def VReduceF32Op : NPU_Op<"vreduce_f32", [Pure]> {
  let summary = "Perform 1D vector reduce operation.";
  let description = [{}];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$numElems,
    StrAttr:$kind);
  
  let results = (outs F32:$res);
}


// BANG intrinsic wrapper for prefix integral / prefix sum.
//
// This op corresponds to __bang_integral for float32 inclusive prefix sum.
// The fixed 4096-byte WRAM kernel required by BANG C is a backend
// implementation detail and is not exposed as an NPU IR operand.
def VIntegralF32Op : NPU_Op<"vintegral_f32", [Pure]> {
  let summary = "Perform float32 inclusive prefix sum";

  let description = [{
    Wraps the BANG C __bang_integral intrinsic for float32 inclusive
    prefix sum.

    The source and destination vectors reside in NRAM. The fixed lower
    triangular integral kernel required by BANG C is an implementation
    detail and is materialized by the backend in NRAM/WRAM.

    The result must not alias the input, matching the requirements of
    __bang_integral.
  }];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$numElems
  );

  let results = (outs AnyVector:$res);
}


// Reverse cumulative sum implemented using the BANG integral primitive.
//
// For an input vector x:
//   prefix[i] = x[0] + ... + x[i]
//   total     = prefix[N - 1]
//   suffix[i] = total - prefix[i] + x[i]
//
// The fixed lower-triangular integral kernel is a backend implementation
// detail, as in VIntegralF32Op.
def VReverseIntegralF32Op
    : NPU_Op<"vreverse_integral_f32", [Pure]> {
  let summary = "Perform float32 reverse cumulative sum";

  let description = [{
    Computes an inclusive reverse cumulative sum for a float32 vector
    using __bang_integral followed by vector broadcast, subtraction and
    addition.

    The input and result reside in NRAM. The BANG integral kernel and
    intermediate vectors are materialized internally by the backend.
  }];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$numElems
  );

  let results = (outs AnyVector:$res);
}


// Inclusive prefix product implemented as a parallel NRAM scan.
//
// For a fixed 128-element float32 input, the backend performs the
// Hillis-Steele scan stages with offsets:
//
//   1, 2, 4, 8, 16, 32, 64
//
// using NRAM-to-NRAM copies and the native BANG vector multiply.
def VCumprodF32Op
    : NPU_Op<"vcumprod_f32", [Pure]> {
  let summary = "Perform float32 inclusive prefix product";

  let description = [{
    Computes an inclusive cumulative product for a float32 vector.

    This is a compiler-level composite NPU operation. It is lowered by
    the BANG backend to a sequence of NRAM-to-NRAM copies and native
    __bang_mul operations implementing a parallel prefix-product scan.

    The operation currently targets the fixed 128-element fast path.
  }];

  let arguments = (ins
    AnyVector:$input,
    I32Attr:$numElems
  );

  let results = (outs AnyVector:$res);
}

def VFusionF32Op : NPU_Op<"vfusion_f32", [Pure]> {
  let summary = "Perform fused arithmetic calculation on vectors according to `op_code`.";
  
  let description = [{
    This function performs fused arithmetic calculation on vectors <src0> , <src1> and <src2> element-wisely
    according to <op_code> and saves the result in <dst>. <op_code> indicates the type of operator. 
    <op_code> is assigned to an enumerated type called mluFusionOpCode that contains eight enumerators.

    /------------+-----------------------------------------------\
    | Type       |   Semantic                                    |
    +------------+-----------------------------------------------+
    | FUSION_FMA | <dst> = <src0> x <src1> + <src2>              |
    +------------+-----------------------------------------------+
    | FUSION_FMS | <dst> = <src0> x <src1> - <src2>              |
    +------------+-----------------------------------------------+
    + ... ...    + ... ...                                       |
    +------------+-----------------------------------------------+
    | FUSION_FSA | <dst> = <src0> - <src1> + <src2>              |
    \------------+-----------------------------------------------/

    NOTE: For the last two characters of enumerators,
    `M` means multiplication, `A` means addition and `S` means subtraction.
  }];

  let arguments = (ins
    AnyVector:$src0,
    AnyTypeOf<[AnyVector, F32]>:$src1,
    AnyTypeOf<[AnyVector, F32]>:$src2,
    StrAttr:$kind,
    I32Attr:$numSrcElems,
    OptionalAttr<I32Attr>:$numSegElems);
  
  let results = (outs AnyVector:$res);

  let hasCanonicalizer = 1;
}

def VCmpF32Op : NPU_Op<"vcmp_f32", [Pure]> {
  let summary = "Perform element-wise comparison for float vectors.";

  let arguments = (ins
    AnyVector:$lhs,
    AnyTypeOf<[AnyVector, F32]>:$rhs,
    StrAttr:$predicate,
    I32Attr:$numElems);
  
  let results = (outs AnyVector:$res);

  let hasCanonicalizer = 1;
}

def VFilterF32Op : NPU_Op<"vfilter_f32", [Pure, SameOperandsAndResultType]> {
  let summary = "Select elements from `lhs` or `rhs` based on value of `index`.";

  let arguments = (ins
    AnyVector:$lhs,
    AnyVector:$rhs,
    AnyVector:$index,
    I32Attr:$numElems);
  
  let results = (outs AnyVector:$res);

  let hasCanonicalizeMethod = 1;
}

def VCmpFilterF32Op : NPU_Op<"vcmpfilter_f32", [Pure]> {
  let summary = "Fusion of fcmp and filter operations.";

  let arguments = (ins 
    AnyVector:$lhs,
    AnyTypeOf<[AnyVector, F32]>:$rhs,
    StrAttr:$mode,
    I32Attr:$numElems);

  let results = (outs AnyVector:$res);

  let hasCanonicalizeMethod = 1;
}

#endif // NPU_DIALECT

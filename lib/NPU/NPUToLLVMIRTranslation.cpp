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

namespace TranslateNPUToLLVMSpace{
  unsigned ub_var_id = 0;
  llvm::DenseMap<mlir::Value, llvm::Value *> mlirValueToLLVMValueMap;

  void clearMLIRValueToLLVMValueMap() {
    mlirValueToLLVMValueMap.shrink_and_clear();
  }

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

  /// Get config of HACL vector computation intrinsics
  /// according to repeat time and stride.
  static int64_t GetUnaryConfig(uint8_t RepeatTime, uint8_t DstBlock,
                                    uint8_t SrcBlock, uint8_t DstStride,
                                    uint8_t SrcStride) {
    // 0-15: Stride size for dst
    // 16-31:Stride size for src
    // 32-39: repeat stride size for dst
    // 40-47: repeat stride size for src
    // 56-63: repeat times
    const uint32_t POS_DSTBLOCK = 0;
    const uint32_t POS_SRCBLOCK = 16;
    const uint32_t POS_DSTSTRIDE = 32;
    const uint32_t POS_SRCSTRIDE = 40;
    const uint32_t POS_REPEAT = 56;

    int64_t ret = 0;
    ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
    ret |= (uint64_t)SrcBlock << POS_SRCBLOCK;
    ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
    ret |= (uint64_t)SrcStride << POS_SRCSTRIDE;
    ret |= (uint64_t)RepeatTime << POS_REPEAT;

    return ret;
  }

  /// Get config of vector dup intrinsics
  /// according to repeat time and stride.
  // For example: Vector<float_8, 128> vec; then `RepeatTime` = 128 / 8;
  int64_t GetVecdupConfig(uint8_t RepeatTime, uint8_t DstBlock,
                                    uint8_t SrcBlock, uint8_t DstStride,
                                    uint8_t SrcStride) {
    // 0-15: Stride size for dst
    // 15-31:Stride size for src
    // 32-39: repeat stride size for dst
    // 40-47: repeat stride size for src
    // 56-63: repeat times
    const uint32_t POS_DSTBLOCK = 0;
    const uint32_t POS_SRCBLOCK = 16;
    const uint32_t POS_DSTSTRIDE = 32;
    const uint32_t POS_SRCSTRIDE = 40;
    const uint32_t POS_REPEAT = 56;

    int64_t ret = 0;
    ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
    ret |= (uint64_t)SrcBlock << POS_SRCBLOCK;
    ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
    ret |= (uint64_t)SrcStride << POS_SRCSTRIDE;
    ret |= (uint64_t)RepeatTime << POS_REPEAT;

    return ret;
  }

  int64_t GetMask(unsigned Num) {
    return 0xFFFFFFFFFFFFFFFF >> (64 - Num);
  }

  // Here `Count` is the number of float/int/... variables.
  void EmitMoveMask(llvm::IRBuilderBase &builder, unsigned Count) {
    llvm::Module *module = builder.GetInsertBlock()->getModule();
    llvm::Value *Zero = ConstantInt::get(
        builder.getInt64Ty(), 0);
    llvm::Value *One = ConstantInt::get(
        builder.getInt64Ty(), 1);
    Function *MoveMaskFunc =
        Intrinsic::getDeclaration(module, Intrinsic::hivm_MOVEMASK);
    MoveMaskFunc->setDoesNotThrow();
    llvm::Value *Mask0, *Mask1;

    Mask0 = ConstantInt::get(
        builder.getInt64Ty(),
        Count > 64 ? GetMask(64) : GetMask(Count));
    Mask1 = ConstantInt::get(
        builder.getInt64Ty(),
        Count > 64 ? GetMask(Count - 64) : 0);
    
    builder.CreateCall(MoveMaskFunc, {One, Mask1});
    builder.CreateCall(MoveMaskFunc, {Zero, Mask0});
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
  template <typename SrcNPUOp>
  void translateBinaryF32Op(SrcNPUOp op,
                            llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
                            llvm::IRBuilderBase &builder,
                            LLVM::ModuleTranslation &moduleTranslation) const;
  void translateVExpF32Op(mlir::npu::VExpF32Op vExpF32op,
                          llvm::IRBuilderBase &builder,
                          LLVM::ModuleTranslation &moduleTranslation) const;
  void translateVTanhF32Op(mlir::npu::VTanhF32Op vTanhF32op,
                           llvm::IRBuilderBase &builder,
                           LLVM::ModuleTranslation &moduleTranslation) const;
  llvm::CallInst *createGetAddrInstCall(llvm::IRBuilderBase &builder,
                                        llvm::Module *module,
                                        llvm::Type *ubPtrType,
                                        unsigned numElements) const;
  void translateMOVEVF32Op(mlir::npu::MOVEVF32Op moveVF32Op,
                           llvm::IRBuilderBase &builder,
                           LLVM::ModuleTranslation &moduleTranslation) const;
  void translateBlockIdOp(mlir::npu::BlockIdOp blockIdOp,
                          llvm::IRBuilderBase &builder,
                          LLVM::ModuleTranslation &moduleTranslation) const;

  /// Translates the given operation to LLVM IR using the provided IR
  /// builder and saving the state in `moduleTranslation`.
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
    if (mlir::npu::VAddF32Op vAddF32op =
            dyn_cast<mlir::npu::VAddF32Op>(opInst)) {
      ICT_DEBUG("Found VAddF32Op\n");
      translateBinaryF32Op<mlir::npu::VAddF32Op>(vAddF32op,
                                                 llvm::Intrinsic::hivm_VADD_f32,
                                                 builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::VSubF32Op vSubF32op =
            dyn_cast<mlir::npu::VSubF32Op>(opInst)) {
      ICT_DEBUG("Found VSubF32Op\n");
      translateBinaryF32Op<mlir::npu::VSubF32Op>(vSubF32op,
                                                 llvm::Intrinsic::hivm_VSUB_f32,
                                                 builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::VMulF32Op vMulF32op =
            dyn_cast<mlir::npu::VMulF32Op>(opInst)) {
      ICT_DEBUG("Found VMulF32Op\n");
      translateBinaryF32Op<mlir::npu::VMulF32Op>(vMulF32op,
                                                 llvm::Intrinsic::hivm_VMUL_f32,
                                                 builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::VDivF32Op vDivF32op =
            dyn_cast<mlir::npu::VDivF32Op>(opInst)) {
      ICT_DEBUG("Found VDivF32Op\n");
      translateBinaryF32Op<mlir::npu::VDivF32Op>(vDivF32op,
                                                 llvm::Intrinsic::hivm_VDIV_f32,
                                                 builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::VExpF32Op vExpF32op =
            dyn_cast<mlir::npu::VExpF32Op>(opInst)) {
      ICT_DEBUG("Found VExpF32Op\n");
      translateVExpF32Op(vExpF32op, builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::VTanhF32Op vTanhF32op =
            dyn_cast<mlir::npu::VTanhF32Op>(opInst)) {
      ICT_DEBUG("Found VTanhF32Op\n");
      translateVTanhF32Op(vTanhF32op, builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::MOVEVF32Op moveVF32Op =
            dyn_cast<mlir::npu::MOVEVF32Op>(opInst)) {
      ICT_DEBUG("Found MOVEVF32Op\n");
      translateMOVEVF32Op(moveVF32Op, builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::BlockIdOp blockIdOp =
            dyn_cast<mlir::npu::BlockIdOp>(opInst)) {
      ICT_DEBUG("Found BlockIdOp\n");
      translateBlockIdOp(blockIdOp, builder, moduleTranslation);
      ICT_DEBUG("BlockId intrinsic create over\n");
      return success();
    }

    return failure();
  }
};

void NPUDialectLLVMIRTranslationInterface::translateBlockIdOp(
    mlir::npu::BlockIdOp blockIdOp, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *BlockIdFunc = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_GET_BLOCK_IDX);
  ICT_DEBUG("BlockId intrinsic create over\n");
  llvm::CallInst *BlockIdInst = builder.CreateCall(BlockIdFunc, {});
  ICT_DEBUG("translateBlockIdOp(): BlockIdInst: " << *BlockIdInst << "\n");
  moduleTranslation.mapValue(blockIdOp.getRes()) = BlockIdInst;
  CHECK_NULLPTR(BlockIdInst);
}

void NPUDialectLLVMIRTranslationInterface::translateMOVEVF32Op(
    mlir::npu::MOVEVF32Op moveVF32Op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *MOVEVFunc =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_MOVEV_f32);
  ICT_DEBUG("MOVEV intrinsic create over\n");
  llvm::Value *scalarValue =
      moduleTranslation.lookupValue(moveVF32Op.getScalar());
  CHECK_NULLPTR(scalarValue);

  llvm::Type *ubDstFloatPtrType =
      llvm::PointerType::get(builder.getFloatTy(), 6);
  unsigned numElements = moveVF32Op.getNumElems();
  llvm::Value *Get_ADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(Get_ADDRInst);

  mlir::Value res = moveVF32Op.getRes();
  if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  mlirValueToLLVMValueMap[res] = Get_ADDRInst;

  llvm::Value *movevConfig = llvm::ConstantInt::get(
      builder.getInt64Ty(), GetVecdupConfig(1, 1, 0, 8, 0));
  SmallVector<llvm::Value *, 4> MOVEVArgs;
  MOVEVArgs.push_back(Get_ADDRInst);
  MOVEVArgs.push_back(scalarValue);
  MOVEVArgs.push_back(movevConfig);
  llvm::CallInst *MOVEVInst = builder.CreateCall(MOVEVFunc, MOVEVArgs);
  CHECK_NULLPTR(MOVEVInst);
}

void NPUDialectLLVMIRTranslationInterface::translateVTanhF32Op(
    mlir::npu::VTanhF32Op vTanhF32op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *VEXP_f32Func = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_VEXP_f32, {});
  ICT_DEBUG("VEXP_f32Func intrinsic create over\n");

  mlir::Value res = vTanhF32op.getRes();
  mlir::Value operand = vTanhF32op.getOperand();

  if (mlirValueToLLVMValueMap.find(operand) == mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("operand not found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }

  /// Get_ADDR: addrspace 6: the tanh's dst result.
  // TODO: Change other codes to use createGetAddrInstCall()
  llvm::Type *ubDstFloatPtrType =
      llvm::PointerType::get(builder.getFloatTy(), 6);
  unsigned numElements = vTanhF32op.getNumElems();
  llvm::CallInst *Get_ADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(Get_ADDRInst);
  mlirValueToLLVMValueMap[res] = Get_ADDRInst;

  /// Get operand: addrspace 6
  llvm::Value *operandValue = mlirValueToLLVMValueMap[operand];

  /// Get VEXP's config
  // TODO: config value's arguments should be variable.
  int64_t VEXPF32Config = GetUnaryConfig(1, 1, 1, 8, 8);
  llvm::Value *VEXPF32ConfigValue =
      ConstantInt::get(builder.getInt64Ty(), VEXPF32Config);

  // get exp(x)
  // Create VEXP intrinsic call.
  llvm::CallInst *vEXPXDstPtrGetADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(vEXPXDstPtrGetADDRInst);

  SmallVector<llvm::Value *, 4> VEXPF32Args;
  VEXPF32Args.push_back(vEXPXDstPtrGetADDRInst);
  VEXPF32Args.push_back(operandValue);
  VEXPF32Args.push_back(VEXPF32ConfigValue);
  llvm::CallInst *vEXPXInst = builder.CreateCall(VEXP_f32Func, VEXPF32Args);
  CHECK_NULLPTR(vEXPXInst);

  // get exp(-x)
  // get 0;
  llvm::Function *MOVEVFunc =
      Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_MOVEV_f32);
  llvm::CallInst *zeroUBGetAddrInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(zeroUBGetAddrInst);

  llvm::Value *zeroValue = llvm::ConstantFP::get(builder.getFloatTy(), 0);

  llvm::Value *movevConfig = llvm::ConstantInt::get(
      builder.getInt64Ty(), GetVecdupConfig(1, 1, 0, 8, 0));
  SmallVector<llvm::Value *, 4> zeroMOVEVArgs;
  zeroMOVEVArgs.push_back(zeroUBGetAddrInst);
  zeroMOVEVArgs.push_back(zeroValue);
  zeroMOVEVArgs.push_back(movevConfig);
  llvm::CallInst *zeroMOVEVInst = builder.CreateCall(MOVEVFunc, zeroMOVEVArgs);
  CHECK_NULLPTR(zeroMOVEVInst);

  // get 0-x;
  llvm::Function *VSUBFunc =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VSUB_f32);
  llvm::CallInst *zeroMinusXUBGetAddrInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(zeroMinusXUBGetAddrInst);

  int64_t VBinaryF32Config = getBinaryConfig(1, 1, 1, 1, 8, 8, 8);
  llvm::Value *VBinaryF32ConfigValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), VBinaryF32Config);

  SmallVector<llvm::Value *, 4> VSUBF32Args;
  VSUBF32Args.push_back(zeroMinusXUBGetAddrInst);
  VSUBF32Args.push_back(zeroUBGetAddrInst);
  VSUBF32Args.push_back(operandValue);
  VSUBF32Args.push_back(VBinaryF32ConfigValue);
  llvm::CallInst *zeroMinusXInst = builder.CreateCall(VSUBFunc, VSUBF32Args);
  CHECK_NULLPTR(zeroMinusXInst);

  // get exp(-x)
  llvm::CallInst *vEXPNegXDstPtrGetADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(vEXPNegXDstPtrGetADDRInst);

  SmallVector<llvm::Value *, 4> VEXPNegXF32Args;
  VEXPNegXF32Args.push_back(vEXPNegXDstPtrGetADDRInst);
  VEXPNegXF32Args.push_back(zeroMinusXUBGetAddrInst);
  VEXPNegXF32Args.push_back(VEXPF32ConfigValue);
  llvm::CallInst *vEXPNegXInst =
      builder.CreateCall(VEXP_f32Func, VEXPNegXF32Args);
  CHECK_NULLPTR(vEXPNegXInst);

  // get exp(x) - exp(-x)
  llvm::CallInst *expXMinusEXPNegXUBGetAddrInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(expXMinusEXPNegXUBGetAddrInst);

  SmallVector<llvm::Value *, 4> VSUBF32EXPXMinusEXPNegXArgs;
  VSUBF32EXPXMinusEXPNegXArgs.push_back(expXMinusEXPNegXUBGetAddrInst);
  VSUBF32EXPXMinusEXPNegXArgs.push_back(vEXPXDstPtrGetADDRInst);
  VSUBF32EXPXMinusEXPNegXArgs.push_back(vEXPNegXDstPtrGetADDRInst);
  VSUBF32EXPXMinusEXPNegXArgs.push_back(VBinaryF32ConfigValue);
  llvm::CallInst *VSUBF32EXPXMinusEXPNegXInst =
      builder.CreateCall(VSUBFunc, VSUBF32EXPXMinusEXPNegXArgs);
  CHECK_NULLPTR(VSUBF32EXPXMinusEXPNegXInst);

  // get exp(x) + exp(-x)
  llvm::Function *VADDFunc =
      Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VADD_f32);
  llvm::CallInst *expXPlusEXPNegXUBGetAddrInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(expXPlusEXPNegXUBGetAddrInst);

  SmallVector<llvm::Value *, 4> VADDF32EXPXPlusEXPNegXArgs;
  VADDF32EXPXPlusEXPNegXArgs.push_back(expXPlusEXPNegXUBGetAddrInst);
  VADDF32EXPXPlusEXPNegXArgs.push_back(vEXPXDstPtrGetADDRInst);
  VADDF32EXPXPlusEXPNegXArgs.push_back(vEXPNegXDstPtrGetADDRInst);
  VADDF32EXPXPlusEXPNegXArgs.push_back(VBinaryF32ConfigValue);
  llvm::CallInst *VADDF32EXPXPlusEXPNegXInst =
      builder.CreateCall(VADDFunc, VADDF32EXPXPlusEXPNegXArgs);
  CHECK_NULLPTR(VADDF32EXPXPlusEXPNegXInst);

  // get (exp(x) - exp(-x)) / (exp(x) + exp(-x))
  llvm::Function *VDIVFunc =
      Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VDIV_f32);
  SmallVector<llvm::Value *, 4> VDIVF32Args;
  VDIVF32Args.push_back(Get_ADDRInst);
  VDIVF32Args.push_back(expXMinusEXPNegXUBGetAddrInst);
  VDIVF32Args.push_back(expXPlusEXPNegXUBGetAddrInst);
  VDIVF32Args.push_back(VBinaryF32ConfigValue);
  llvm::CallInst *VDIVF32Inst = builder.CreateCall(VDIVFunc, VDIVF32Args);
  CHECK_NULLPTR(VDIVF32Inst);
}

llvm::CallInst *NPUDialectLLVMIRTranslationInterface::createGetAddrInstCall(
    llvm::IRBuilderBase &builder, llvm::Module *module, llvm::Type *ubPtrType,
    unsigned numElements) const {

  Function *Callee = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_GET_ADDR, ubPtrType);
  llvm::Value *sizeValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
  llvm::Value *IDValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
  SmallVector<llvm::Value *, 2> Args;
  Args.push_back(sizeValue);
  Args.push_back(IDValue);
  llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
  return Get_ADDRInst;
}

void NPUDialectLLVMIRTranslationInterface::translateVExpF32Op(
    mlir::npu::VExpF32Op vExpF32op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *VEXP_f32Func = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_VEXP_f32, {});
  ICT_DEBUG("VEXP_f32Func intrinsic create over\n");

  mlir::Value res = vExpF32op.getRes();
  mlir::Value operand = vExpF32op.getOperand();

  if (mlirValueToLLVMValueMap.find(operand) == mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("operand not found in mlirValueToLLVMValueMap\n");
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
  unsigned numElements = vExpF32op.getNumElems();
  llvm::Value *sizeValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
  llvm::Value *IDValue =
      llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
  SmallVector<llvm::Value *, 2> Args;
  Args.push_back(sizeValue);
  Args.push_back(IDValue);
  llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
  CHECK_NULLPTR(Get_ADDRInst);
  // TODO:: other codes can also delete this line.
  // BitCast is useless, because llvm ptr has no type info.
  mlirValueToLLVMValueMap[res] = Get_ADDRInst;

  /// Get operand: addrspace 6
  llvm::Value *operandValue = mlirValueToLLVMValueMap[operand];

  /// Get VEXP's config
  // TODO: config value's arguments should be variable.
  int64_t VEXPF32Config = GetUnaryConfig(1, 1, 1, 8, 8);
  llvm::Value *VEXPF32ConfigValue =
      ConstantInt::get(builder.getInt64Ty(), VEXPF32Config);

  /// Create VEXP intrinsic call.
  SmallVector<llvm::Value *, 4> VEXPF32Args;
  VEXPF32Args.push_back(Get_ADDRInst);
  VEXPF32Args.push_back(operandValue);
  VEXPF32Args.push_back(VEXPF32ConfigValue);
  builder.CreateCall(VEXP_f32Func, VEXPF32Args);
}

template <typename SrcNPUOp>
void NPUDialectLLVMIRTranslationInterface::translateBinaryF32Op(
    SrcNPUOp op, llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
    llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *VBinary_f32Func =
      llvm::Intrinsic::getDeclaration(module, npuIntrinsic, {});
  ICT_DEBUG("VBinary_F32 intrinsic create over\n");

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

  /// Get Get_ADDRInst: addrspace 6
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

  mlirValueToLLVMValueMap[res] = Get_ADDRInst;

  /// Get lhs and rhs: addrspace 6
  llvm::Value *lhsValue = mlirValueToLLVMValueMap[lhs];
  llvm::Value *rhsValue = mlirValueToLLVMValueMap[rhs];

  /// Get VBinary's config
  int64_t VBinaryConfig = getBinaryConfig(1, 1, 1, 1, 8, 8, 8);
  llvm::Value *VBinaryConfigValue =
      ConstantInt::get(builder.getInt64Ty(), VBinaryConfig);

  // Emit MoveMask instructions.
  EmitMoveMask(builder, BURST_LEN * 8);

  /// Create VBinary intrinsic call.
  SmallVector<llvm::Value *, 4> VBinaryArgs;
  VBinaryArgs.push_back(Get_ADDRInst);
  VBinaryArgs.push_back(lhsValue);
  VBinaryArgs.push_back(rhsValue);
  VBinaryArgs.push_back(VBinaryConfigValue);
  builder.CreateCall(VBinary_f32Func, VBinaryArgs);
}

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


} // namespace TranslateNPUToLLVMSpace

using namespace TranslateNPUToLLVMSpace;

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
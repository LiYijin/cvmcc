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
  unsigned namespaceNumElements = 0;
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

  void checkNumElements(unsigned numElements) {
    if (namespaceNumElements == 0) {
      namespaceNumElements = numElements;
    } else {
      if (namespaceNumElements != numElements) {
        ICT_ERROR("Error! TranslateNPUToLLVMSpace::checkNumElements(): "
                  "namespaceNumElements != numElements\n");
        exit(-1);
      }
    }
  }

  llvm::CallInst *IRBuildercreateGetAddrInstCall(llvm::IRBuilder<> &builder,
                                                 llvm::Module *module,
                                                 llvm::Type *ubPtrType,
                                                 unsigned numElements) {
    LLVMContext &context = module->getContext();

    Function *Callee = llvm::Intrinsic::getDeclaration(
        module, llvm::Intrinsic::hivm_GET_ADDR, ubPtrType);
    llvm::Value *sizeValue = llvm::ConstantInt::get(
        builder.getInt64Ty(), numElements * sizeof(float));
    llvm::Value *IDValue =
        llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
    SmallVector<llvm::Value *, 2> Args;
    Args.push_back(sizeValue);
    Args.push_back(IDValue);
    llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
    return Get_ADDRInst;
  }

  // In order to avoid the live variable analysis bug, we need this
  // function/pass. For ptr phi inst, replace the ptr phi with i64 phi, if, and
  // mov.ub.to.ub instruction. For example,
  //    ptr phi inst:
  //        %49 = phi ptr addrspace(6) [ %7, %51 ], [ %5, %38 ]
  //        inst_blabla
  //    to multi insts:
  //        %tmp1 = phi i64 [ 0, %51 ], [ 1, %38 ]
  //        %tmp2_ub = GET.ADDR
  //        if %tmp1 == 0
  //            mov.ub.to.ub %tmp2 %7
  //        else
  //            mov.ub.to.ub %tmp2 %5
  //        inst_blabla
  //  and replace all the uses of %49 with %tmp2
  void replacePHIPtr(llvm::Function *F) {
    std::vector<llvm::PHINode *> phiPtrs;
    for (auto &BB : *F) {
      for (auto &I : BB) {
        if (auto *phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
          if (phi->getType()->isPointerTy()) {
            phiPtrs.push_back(phi);
          }
        }
      }
    }

    for (auto *ptrPhi : phiPtrs) {
      llvm::LLVMContext &context = F->getContext();
      llvm::IRBuilder<> builder(context);
      // get ptrPhi's parent BB.
      llvm::BasicBlock *ptrPhiParentBB = ptrPhi->getParent();
      /// Split ptrPhi inst's parent BB into 2 BBs. at the first non phi inst.
      llvm::Instruction *firstNonPhiInst = ptrPhiParentBB->getFirstNonPHI();
      llvm::BasicBlock *newBB =
          ptrPhiParentBB->splitBasicBlock(firstNonPhiInst);

      llvm::Instruction *ptrPhiParentBBOldTerminator =
          ptrPhiParentBB->getTerminator();

      /// Create and insert i64 phi inst.
      llvm::PHINode *i64Phi =
          llvm::PHINode::Create(llvm::Type::getInt64Ty(context), 2);
      llvm::Value *zeroValue =
          llvm::ConstantInt::get(llvm::Type::getInt64Ty(context), 0);
      llvm::Value *oneValue =
          llvm::ConstantInt::get(llvm::Type::getInt64Ty(context), 1);
      i64Phi->addIncoming(zeroValue, ptrPhi->getIncomingBlock(0));
      i64Phi->addIncoming(oneValue, ptrPhi->getIncomingBlock(1));

      // insert i64Phi before the first non phi inst of ptrPhi's parent BB.
      i64Phi->insertBefore(ptrPhiParentBB->getFirstNonPHI());

      // Create GET_ADDR inst.
      llvm::Type *ubFloatPtrType =
          llvm::PointerType::get(llvm::Type::getFloatTy(context), 6);
      if (namespaceNumElements == 0) {
        ICT_ERROR("Error! TranslateNPUToLLVMSpace::replacePHIPtr(): "
                  "namespaceNumElements == 0\n");
        exit(-1);
      }
      llvm::CallInst *getAddrInst = IRBuildercreateGetAddrInstCall(
          builder, F->getParent(), ubFloatPtrType, namespaceNumElements);
      getAddrInst->insertAfter(i64Phi);

      // Create icmp inst.
      llvm::ICmpInst *icmpInst =
          new ICmpInst(llvm::ICmpInst::ICMP_EQ, i64Phi, zeroValue);
      icmpInst->insertAfter(getAddrInst);
      // Create condBr inst, thenBB, elseBB.
      // Create thenBB.
      llvm::BasicBlock *thenBB =
          llvm::BasicBlock::Create(context, "", F, newBB);
      // Create elseBB.
      llvm::BasicBlock *elseBB =
          llvm::BasicBlock::Create(context, "", F, newBB);
      // Create condBr inst.
      llvm::BranchInst *branchInst =
          llvm::BranchInst::Create(thenBB, elseBB, icmpInst);
      branchInst->insertAfter(icmpInst);

      // Create mov.ub.to.ub inst.
      llvm::Function *MOV_UB_TO_UB_FUNC = llvm::Intrinsic::getDeclaration(
          F->getParent(), llvm::Intrinsic::hivm_MOV_UB_TO_UB);
      MOV_UB_TO_UB_FUNC->setDoesNotThrow();

      int64_t config = GetMovConfig();
      ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

      SmallVector<llvm::Value *, 3> MOV_UB_TO_UBArgs;
      MOV_UB_TO_UBArgs.push_back(getAddrInst);
      MOV_UB_TO_UBArgs.push_back(ptrPhi->getIncomingValue(0));
      MOV_UB_TO_UBArgs.push_back(configValue);

      builder.SetInsertPoint(thenBB);
      llvm::Instruction *movInst =
          builder.CreateCall(MOV_UB_TO_UB_FUNC, MOV_UB_TO_UBArgs);
      // Create unconditional br inst.
      llvm::BranchInst *branchInst1 = llvm::BranchInst::Create(newBB, thenBB);

      // Create another mov.ub.to.ub inst.
      SmallVector<llvm::Value *, 3> anothor_MOV_UB_TO_UBArgs;
      anothor_MOV_UB_TO_UBArgs.push_back(getAddrInst);
      anothor_MOV_UB_TO_UBArgs.push_back(ptrPhi->getIncomingValue(1));
      anothor_MOV_UB_TO_UBArgs.push_back(configValue);
      builder.SetInsertPoint(elseBB);
      llvm::Instruction *anotherMovInst =
          builder.CreateCall(MOV_UB_TO_UB_FUNC, anothor_MOV_UB_TO_UBArgs);
      // Create unconditional br inst.
      llvm::BranchInst *branchInst2 = llvm::BranchInst::Create(newBB, elseBB);

      // replace all phi's user to getAddrInst.
      std::vector<llvm::User *> ptrPhiUsers;
      for (auto *user : ptrPhi->users()) {
        ptrPhiUsers.push_back(user);
      }

      for (auto *user : ptrPhiUsers) {
        user->replaceUsesOfWith(ptrPhi, getAddrInst);
      }

      if (!ptrPhi->users().empty()) {
        ICT_ERROR("Error! TranslateNPUToLLVMSpace::replacePHIPtr(): ptrPhi's "
                  "user is not empty\n");
        exit(-1);
      }
      ptrPhi->eraseFromParent();
      ptrPhiParentBBOldTerminator->eraseFromParent();
    }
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
  void translateBlockNumOp(mlir::npu::BlockNumOp blockNumOp,
                           llvm::IRBuilderBase &builder,
                           LLVM::ModuleTranslation &moduleTranslation) const;
  void
  translateAtomicAddF32Op(mlir::npu::AtomicAddF32Op atomicAddF32Op,
                          llvm::IRBuilderBase &builder,
                          LLVM::ModuleTranslation &moduleTranslation) const;
  void translateNPULoadF32Op(mlir::npu::LoadF32Op loadF32Op,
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
    if (mlir::npu::BlockNumOp blockNumOp =
            dyn_cast<mlir::npu::BlockNumOp>(opInst)) {
      ICT_DEBUG("Found BlockNumOp\n");
      translateBlockNumOp(blockNumOp, builder, moduleTranslation);
      ICT_DEBUG("BlockNum intrinsic create over\n");
      return success();
    }
    if (mlir::npu::AtomicAddF32Op atomicAddF32Op =
            dyn_cast<mlir::npu::AtomicAddF32Op>(opInst)) {
      ICT_DEBUG("Found AtomicAddF32Op\n");
      translateAtomicAddF32Op(atomicAddF32Op, builder, moduleTranslation);
      return success();
    }
    if (mlir::npu::LoadF32Op loadF32Op =
            dyn_cast<mlir::npu::LoadF32Op>(opInst)) {
      ICT_DEBUG("Found LoadF32Op\n");
      translateNPULoadF32Op(loadF32Op, builder, moduleTranslation);
      return success();
    }

    return failure();
  }
};

// NOTE: I don't know if a vadd directive is needed here: before mov.ub.to.out.
// But now, it runs OK that there is no vadd directive.

// npu.atomic_add_f32 translate to:
//   value = llvm.hivm.GET.CTRL()
//   value2 = llvm.hivm.SBITSET1(value, 60)
//   value3 = llvm.hivm.SBITSET0(value, 61)
//   llvm.hivm.SET.CTRL(value3)
//
//   llvm.hivm.mov.ub.to.out
//
//   value4 = llvm.hivm.GET.CTRL()
//   value5 = llvm.hivm.SBITSET0(value, 60)
//   value6 = llvm.hivm.SBITSET0(value, 61)
//   llvm.hivm.SET.CTRL(value6)
void NPUDialectLLVMIRTranslationInterface::translateAtomicAddF32Op(
    mlir::npu::AtomicAddF32Op atomicAddF32Op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *GET_CTRLFunc =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_GET_CTRL);
  llvm::Function *SET_CTRLFunc =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SET_CTRL);
  llvm::Function *SBITSET0Func =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SBITSET0);
  llvm::Function *SBITSET1Func =
      llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SBITSET1);
  llvm::CallInst *GET_CTRLInst = builder.CreateCall(GET_CTRLFunc, {});
  llvm::CallInst *SBITSET1Inst = builder.CreateCall(
      SBITSET1Func, {GET_CTRLInst, ConstantInt::get(builder.getInt64Ty(), 60)});
  llvm::CallInst *SBITSET0Inst = builder.CreateCall(
      SBITSET0Func, {SBITSET1Inst, ConstantInt::get(builder.getInt64Ty(), 61)});
  llvm::CallInst *SET_CTRLInst =
      builder.CreateCall(SET_CTRLFunc, {SBITSET0Inst});

  /// create llvm.hivm.mov.ub.to.out
  // Get dst addr: addrspace 1
  llvm::Value *dstAddr =
      moduleTranslation.lookupValue(atomicAddF32Op.getDstAddr());
  CHECK_NULLPTR(dstAddr);
  if (dstAddr->getType()->getPointerAddressSpace() != 1) {
    ICT_ERROR("dstAddr's address space is not 1\n");
    exit(-1);
  }

  // Get src addr: address space 6
  mlir::Value src = atomicAddF32Op.getValueToAdd();
  // 优先级：先找自己的map，再找moduleTranslation的map
  // TODO: my map is actually ovelapped by moduleTranslation's map, so we can delete my map.
  llvm::Value *srcAddr = nullptr;
  if (mlirValueToLLVMValueMap.find(src) == mlirValueToLLVMValueMap.end()) {
    ICT_DEBUG("src not found in mlirValueToLLVMValueMap\n");
    // Now, we process the specific case that src is a block argument.
    if (!(src.isa<mlir::BlockArgument>())) {
      ICT_ERROR("src not found in mlirValueToLLVMValueMap, and is not a block "
                "argument!\n");
      exit(-1);
    }
    llvm::Value *oldMapedSrc = moduleTranslation.lookupValue(src);
    if (!oldMapedSrc) {
      ICT_ERROR("oldMapedSrc not found in moduleTranslation's map\n");
      exit(-1);
    }
    // if src's type is block argument, create a pointer type PHI node.
    // Create new PHINode.
    llvm::Type *floatPtrType = llvm::PointerType::get(builder.getFloatTy(), 6);
    llvm::PHINode *oldMapedSrcInst = dyn_cast<llvm::PHINode>(oldMapedSrc);
    CHECK_NULLPTR(oldMapedSrcInst);
    llvm::PHINode *newMapedSrcPhi = llvm::PHINode::Create(
        floatPtrType, oldMapedSrcInst->getNumIncomingValues());
    newMapedSrcPhi->insertAfter(oldMapedSrcInst);

    // 然后：1.replace掉所有srcAddr的use；2.改掉moduleTranslation
    // map中src的map值；加到我的map中
    // oldMapedSrc->replaceAllUsesWith(newMapedSrcPhi);
    if (!(oldMapedSrc->users().empty())) {
      ICT_ERROR("oldMapedSrc's users is not empty!\n");
    }
    oldMapedSrcInst->eraseFromParent();

    // Note: We'd better replace moduleTranslation's `valueMapping`, but we
    // can't: moduleTranslation's `valueMapping` is private, and through api, we
    // can't map a value that is already mapped.

    // But in fact, even if we can't modify `valueMapping`, it's not a big
    // problem, because the variables we need to modify are all variables we
    // will use ourselves, and when we search the value we used, the priority of
    // the map we defined is higher than `valueMapping`. The priority is high,
    // so in theory as long as it maps its own map, it is enough.
    moduleTranslation.mapValue(src, newMapedSrcPhi);
    mlirValueToLLVMValueMap[src] = newMapedSrcPhi;
    moduleTranslation.mapValue(src) = newMapedSrcPhi;
    srcAddr = newMapedSrcPhi;
  } else {
    srcAddr = mlirValueToLLVMValueMap[src];
  }

  if (srcAddr->getType()->getPointerAddressSpace() != 6) {
    ICT_ERROR("srcAddr's address space is not 6\n");
    exit(-1);
  }

  // Get config value
  int64_t config = GetMovConfig();
  ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

  // Create llvm.hivm.mov.ub.to.out intrinsic call
  llvm::Function *MOVUBTOOUTFunc = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_MOV_UB_TO_OUT);
  MOVUBTOOUTFunc->setDoesNotThrow();
  llvm::CallInst *MOVUBTOOUTInst =
      builder.CreateCall(MOVUBTOOUTFunc, {dstAddr, srcAddr, configValue});
  CHECK_NULLPTR(MOVUBTOOUTInst);

  /// Set ctrl
  llvm::CallInst *GET_CTRLInst2 = builder.CreateCall(GET_CTRLFunc, {});
  llvm::CallInst *SBITSET0Inst2 = builder.CreateCall(
      SBITSET0Func,
      {GET_CTRLInst2, ConstantInt::get(builder.getInt64Ty(), 60)});
  llvm::CallInst *SBITSET0Inst3 = builder.CreateCall(
      SBITSET0Func,
      {SBITSET0Inst2, ConstantInt::get(builder.getInt64Ty(), 61)});
  builder.CreateCall(SET_CTRLFunc, {SBITSET0Inst3});
}

// Translate to llvm.load
void NPUDialectLLVMIRTranslationInterface::translateNPULoadF32Op(
    mlir::npu::LoadF32Op loadF32Op, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::LoadInst *loadInst = builder.CreateLoad(
      builder.getFloatTy(),
      moduleTranslation.lookupValue(loadF32Op.getSrcVector()));
  moduleTranslation.mapValue(loadF32Op.getRes()) = loadInst;
}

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
void NPUDialectLLVMIRTranslationInterface::translateBlockNumOp(
    mlir::npu::BlockNumOp blockNumOp, llvm::IRBuilderBase &builder,
    LLVM::ModuleTranslation &moduleTranslation) const {
  llvm::Module *module = builder.GetInsertBlock()->getModule();
  llvm::Function *BlockNumFunc = llvm::Intrinsic::getDeclaration(
      module, llvm::Intrinsic::hivm_GET_BLOCK_NUM);
  ICT_DEBUG("BlockNum intrinsic create over\n");
  llvm::CallInst *BlockNumInst = builder.CreateCall(BlockNumFunc, {});
  ICT_DEBUG("translateBlockNumOp(): BlockBumInst: " << *BlockNumInst << "\n");
  moduleTranslation.mapValue(blockNumOp.getRes()) = BlockNumInst;
  CHECK_NULLPTR(blockNumOp);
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
  checkNumElements(numElements);
  llvm::Value *Get_ADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(Get_ADDRInst);

  mlir::Value res = moveVF32Op.getRes();
  if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
    ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
    exit(-1);
  }
  mlirValueToLLVMValueMap[res] = Get_ADDRInst;
  moduleTranslation.mapValue(res) = Get_ADDRInst;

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
  checkNumElements(numElements);
  llvm::CallInst *Get_ADDRInst =
      createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
  CHECK_NULLPTR(Get_ADDRInst);
  mlirValueToLLVMValueMap[res] = Get_ADDRInst;
  moduleTranslation.mapValue(res) = Get_ADDRInst;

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
  checkNumElements(numElements);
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
  moduleTranslation.mapValue(res) = Get_ADDRInst;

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
  checkNumElements(numElements);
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
  moduleTranslation.mapValue(res) = Get_ADDRInst;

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
  checkNumElements(numElements);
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
  moduleTranslation.mapValue(op.getRes()) = i8dst;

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
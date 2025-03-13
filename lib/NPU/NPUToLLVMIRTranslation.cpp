// //=====-====- NPUToLLVMIRTranslation.cpp - Translate NPU to LLVM IR -=========//
// //
// // This file implements a translation between the NPU dialect and LLVM IR.
// // NOTE: 因为我们要切换到CCE后端了, 所以不再在往 LLVM IR的翻译上费功夫了, 
// // 从NPU dialect 到 LLVM IR的这部分，先不继续往下做了
// //
// //===----------------------------------------------------------------------===//

// #include "NPU/NPUToLLVMIRTranslation.h"
// #include "NPU/NPUDialect.h"
// #include "mlir/IR/Operation.h"
// #include "mlir/Target/LLVMIR/ModuleTranslation.h"

// #include "llvm/IR/IRBuilder.h"
// #include "llvm/IR/IntrinsicsHivm.h"
// #include "NPU/NPUToLLVMIRTranslation.h"
// #include "NPU/MyDebug.h"

// using namespace mlir;
// using namespace mlir::LLVM;
// using namespace llvm;

// namespace TranslateNPUToLLVMSpace{
//   // nameSpaceBurstLen * 8 = vectorizeSize
//   // For example, if nameSpaceBurstLen = 1, then
//   // nameSpaceBurstLen * 32(bytes) / sizeof(float) = 8 is element_once, 
//   // i.e. copy 8 elements once.
//   // nameSpaceBurstLen is 1 by default. In fact, the vectorizeSize = 1 by 
//   // default, i.e. in scalar mode, the reson why we set nameSpaceBurstLen = 1 
//   // when vectorizeSize = 1 has been explained in TranslateNPUToLLVMPass::
//   // TranslateNPUToLLVMPass().
//   unsigned nameSpaceBurstLen = 1;
//   unsigned ub_var_id = 0;
//   unsigned namespaceNumElements = 0;
//   llvm::DenseMap<mlir::Value, llvm::Value *> mlirValueToLLVMValueMap;

//   void clearMLIRValueToLLVMValueMap() {
//     mlirValueToLLVMValueMap.shrink_and_clear();
//   }

//   // WARNING: all arguments of getBinaryConfig() are (1, 1, 1, 1, 8, 8, 8)?
//   int64_t getBinaryConfig(uint8_t RepeatTime, uint8_t DstBlock,
//                                     uint8_t SrcBlock0, uint8_t SrcBlock1,
//                                     uint8_t DstStride, uint8_t SrcStride0,
//                                     uint8_t SrcStride1) {
//     const uint32_t POS_DSTBLOCK = 0;
//     const uint32_t POS_SRCBLOCK0 = 8;
//     const uint32_t POS_SRCBLOCK1 = 16;
//     const uint32_t POS_DSTSTRIDE = 24;
//     const uint32_t POS_SRCSTRIDE0 = 32;
//     const uint32_t POS_SRCSTRIDE1 = 40;
//     const uint32_t POS_REPEAT = 56;

//     int64_t ret = 0;
//     ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
//     ret |= (uint64_t)SrcBlock0 << POS_SRCBLOCK0;
//     ret |= (uint64_t)SrcBlock1 << POS_SRCBLOCK1;
//     ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
//     ret |= (uint64_t)SrcStride0 << POS_SRCSTRIDE0;
//     ret |= (uint64_t)SrcStride1 << POS_SRCSTRIDE1;
//     ret |= (uint64_t)SrcStride1 << POS_SRCSTRIDE1;
//     ret |= (uint64_t)RepeatTime << POS_REPEAT;

//     return ret;
//   }

//   /// Get config of HACL vector computation intrinsics
//   /// according to repeat time and stride.
//   static int64_t GetUnaryConfig(uint8_t RepeatTime, uint8_t DstBlock,
//                                     uint8_t SrcBlock, uint8_t DstStride,
//                                     uint8_t SrcStride) {
//     // 0-15: Stride size for dst
//     // 16-31:Stride size for src
//     // 32-39: repeat stride size for dst
//     // 40-47: repeat stride size for src
//     // 56-63: repeat times
//     const uint32_t POS_DSTBLOCK = 0;
//     const uint32_t POS_SRCBLOCK = 16;
//     const uint32_t POS_DSTSTRIDE = 32;
//     const uint32_t POS_SRCSTRIDE = 40;
//     const uint32_t POS_REPEAT = 56;

//     int64_t ret = 0;
//     ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
//     ret |= (uint64_t)SrcBlock << POS_SRCBLOCK;
//     ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
//     ret |= (uint64_t)SrcStride << POS_SRCSTRIDE;
//     ret |= (uint64_t)RepeatTime << POS_REPEAT;

//     return ret;
//   }

//   /// Get config of vector dup intrinsics
//   /// according to repeat time and stride.
//   // For example: Vector<float_8, 128> vec; then `RepeatTime` = 128 / 8;
//   int64_t GetVecdupConfig(uint8_t RepeatTime, uint8_t DstBlock,
//                                     uint8_t SrcBlock, uint8_t DstStride,
//                                     uint8_t SrcStride) {
//     // 0-15: Stride size for dst
//     // 15-31:Stride size for src
//     // 32-39: repeat stride size for dst
//     // 40-47: repeat stride size for src
//     // 56-63: repeat times
//     const uint32_t POS_DSTBLOCK = 0;
//     const uint32_t POS_SRCBLOCK = 16;
//     const uint32_t POS_DSTSTRIDE = 32;
//     const uint32_t POS_SRCSTRIDE = 40;
//     const uint32_t POS_REPEAT = 56;

//     int64_t ret = 0;
//     ret |= (uint64_t)DstBlock << POS_DSTBLOCK;
//     ret |= (uint64_t)SrcBlock << POS_SRCBLOCK;
//     ret |= (uint64_t)DstStride << POS_DSTSTRIDE;
//     ret |= (uint64_t)SrcStride << POS_SRCSTRIDE;
//     ret |= (uint64_t)RepeatTime << POS_REPEAT;

//     return ret;
//   }

//   int64_t GetMask(unsigned Num) {
//     return 0xFFFFFFFFFFFFFFFF >> (64 - Num);
//   }

//   // Here `Count` is the number of float/int/... variables.
//   void EmitMoveMask(llvm::IRBuilderBase &builder, unsigned Count) {
//     llvm::Module *module = builder.GetInsertBlock()->getModule();
//     llvm::Value *Zero = ConstantInt::get(
//         builder.getInt64Ty(), 0);
//     llvm::Value *One = ConstantInt::get(
//         builder.getInt64Ty(), 1);
//     Function *MoveMaskFunc =
//         Intrinsic::getDeclaration(module, Intrinsic::hivm_MOVEMASK);
//     MoveMaskFunc->setDoesNotThrow();
//     llvm::Value *Mask0, *Mask1;

//     Mask0 = ConstantInt::get(
//         builder.getInt64Ty(),
//         Count > 64 ? GetMask(64) : GetMask(Count));
//     Mask1 = ConstantInt::get(
//         builder.getInt64Ty(),
//         Count > 64 ? GetMask(Count - 64) : 0);
    
//     builder.CreateCall(MoveMaskFunc, {One, Mask1});
//     builder.CreateCall(MoveMaskFunc, {Zero, Mask0});
//   }

//   // Note: now, only BurstLen is variable, others are hard-coded.
//   // Compute config value by BurstNum, BurstLen, DstStride, SrcStride
//   int64_t GetMovConfig() {
//     uint16_t BurstNum = 1;
//     uint16_t BurstLen = nameSpaceBurstLen;
//     uint16_t SrcStride = 0;
//     uint16_t DstStride = 0;
//     const uint32_t POS_NBURST = 4;
//     const uint32_t POS_LENBURST = 16;
//     const uint32_t POS_SRCSTRIDE = 32;
//     const uint32_t POS_DSTSTRIDE = 48;
//     int64_t config = 0;
//     config |= (uint64_t)BurstNum << POS_NBURST;
//     config |= (uint64_t)BurstLen << POS_LENBURST;
//     config |= (uint64_t)SrcStride << POS_SRCSTRIDE;
//     config |= (uint64_t)DstStride << POS_DSTSTRIDE;
//     return config;
//   }

//   void checkNumElements(unsigned numElements) {
//     if (namespaceNumElements == 0) {
//       namespaceNumElements = numElements;
//     } else {
//       if (namespaceNumElements != numElements) {
//         ICT_ERROR("Error! TranslateNPUToLLVMSpace::checkNumElements(): "
//                   "namespaceNumElements != numElements\n");
//         exit(-1);
//       }
//     }
//   }

//   // Because the `createGetAddrInstCall()` function is declared and defined in
//   // `NPUDialectLLVMIRTranslationInterface`, here is outside of the class, so
//   // here defined a new function `IRBuildercreateGetAddrInstCall()`. The
//   // function body is the same as the `createGetAddrInstCall()` function.
//   llvm::CallInst *IRBuildercreateGetAddrInstCall(llvm::IRBuilder<> &builder,
//                                                  llvm::Module *module,
//                                                  llvm::Type *ubPtrType,
//                                                  unsigned numElements) {

//     Function *Callee = llvm::Intrinsic::getDeclaration(
//         module, llvm::Intrinsic::hivm_GET_ADDR, ubPtrType);
//     llvm::Value *sizeValue = llvm::ConstantInt::get(
//         builder.getInt64Ty(), numElements * sizeof(float));
//     llvm::Value *IDValue =
//         llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
//     SmallVector<llvm::Value *, 2> Args;
//     Args.push_back(sizeValue);
//     Args.push_back(IDValue);
//     llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
//     return Get_ADDRInst;
//   }

//   // In order to avoid the live variable analysis bug, we need this
//   // function/pass. For ptr phi inst, replace the ptr phi with i64 phi, if, and
//   // mov.ub.to.ub instruction. For example,
//   //    ptr phi inst:
//   //        %49 = phi ptr addrspace(6) [ %7, %51 ], [ %5, %38 ]
//   //        inst_blabla
//   //    to multi insts:
//   //        %tmp1 = phi i64 [ 0, %51 ], [ 1, %38 ]
//   //        %tmp2_ub = GET.ADDR
//   //        if %tmp1 == 0
//   //            mov.ub.to.ub %tmp2 %7
//   //        else
//   //            mov.ub.to.ub %tmp2 %5
//   //        inst_blabla
//   //  and replace all the uses of %49 with %tmp2
//   void replacePHIPtr(llvm::Function *F) {
//     std::vector<llvm::PHINode *> phiPtrs;
//     for (auto &BB : *F) {
//       for (auto &I : BB) {
//         if (auto *phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
//           if (phi->getType()->isPointerTy()) {
//             auto ptrTy = dyn_cast<llvm::PointerType>(phi->getType());
//             if (ptrTy->getAddressSpace() == 6)
//               phiPtrs.push_back(phi);
//           }
//         }
//       }
//     }

//     for (auto *ptrPhi : phiPtrs) {
//       llvm::LLVMContext &context = F->getContext();
//       llvm::IRBuilder<> builder(context);
//       // get ptrPhi's parent BB.
//       llvm::BasicBlock *ptrPhiParentBB = ptrPhi->getParent();
//       /// Split ptrPhi inst's parent BB into 2 BBs. at the first non phi inst.
//       llvm::Instruction *firstNonPhiInst = ptrPhiParentBB->getFirstNonPHI();
//       llvm::BasicBlock *newBB =
//           ptrPhiParentBB->splitBasicBlock(firstNonPhiInst);

//       llvm::Instruction *ptrPhiParentBBOldTerminator =
//           ptrPhiParentBB->getTerminator();

//       /// Create and insert i64 phi inst.
//       llvm::PHINode *i64Phi =
//           llvm::PHINode::Create(llvm::Type::getInt64Ty(context), 2);
//       llvm::Value *zeroValue =
//           llvm::ConstantInt::get(llvm::Type::getInt64Ty(context), 0);
//       llvm::Value *oneValue =
//           llvm::ConstantInt::get(llvm::Type::getInt64Ty(context), 1);
//       i64Phi->addIncoming(zeroValue, ptrPhi->getIncomingBlock(0));
//       i64Phi->addIncoming(oneValue, ptrPhi->getIncomingBlock(1));

//       // insert i64Phi before the first non phi inst of ptrPhi's parent BB.
//       i64Phi->insertBefore(ptrPhiParentBB->getFirstNonPHI());

//       // Create GET_ADDR inst.
//       llvm::Type *ubFloatPtrType =
//           llvm::PointerType::get(llvm::Type::getFloatTy(context), 6);
//       if (namespaceNumElements == 0) {
//         ICT_ERROR("Error! TranslateNPUToLLVMSpace::replacePHIPtr(): "
//                   "namespaceNumElements == 0\n");
//         exit(-1);
//       }
//       llvm::CallInst *getAddrInst = IRBuildercreateGetAddrInstCall(
//           builder, F->getParent(), ubFloatPtrType, namespaceNumElements);
//       getAddrInst->insertAfter(i64Phi);

//       // Create icmp inst.
//       llvm::ICmpInst *icmpInst =
//           new ICmpInst(llvm::ICmpInst::ICMP_EQ, i64Phi, zeroValue);
//       icmpInst->insertAfter(getAddrInst);
//       // Create condBr inst, thenBB, elseBB.
//       // Create thenBB.
//       llvm::BasicBlock *thenBB =
//           llvm::BasicBlock::Create(context, "", F, newBB);
//       // Create elseBB.
//       llvm::BasicBlock *elseBB =
//           llvm::BasicBlock::Create(context, "", F, newBB);
//       // Create condBr inst.
//       llvm::BranchInst *branchInst =
//           llvm::BranchInst::Create(thenBB, elseBB, icmpInst);
//       branchInst->insertAfter(icmpInst);

//       // Create mov.ub.to.ub inst.
//       llvm::Function *MOV_UB_TO_UB_FUNC = llvm::Intrinsic::getDeclaration(
//           F->getParent(), llvm::Intrinsic::hivm_MOV_UB_TO_UB);
//       MOV_UB_TO_UB_FUNC->setDoesNotThrow();

//       int64_t config = GetMovConfig();
//       ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//       SmallVector<llvm::Value *, 3> MOV_UB_TO_UBArgs;
//       MOV_UB_TO_UBArgs.push_back(getAddrInst);
//       MOV_UB_TO_UBArgs.push_back(ptrPhi->getIncomingValue(0));
//       MOV_UB_TO_UBArgs.push_back(configValue);

//       builder.SetInsertPoint(thenBB);
//       llvm::Instruction *movInst =
//           builder.CreateCall(MOV_UB_TO_UB_FUNC, MOV_UB_TO_UBArgs);
//       // Create unconditional br inst.
//       llvm::BranchInst *branchInst1 = llvm::BranchInst::Create(newBB, thenBB);

//       // Create another mov.ub.to.ub inst.
//       SmallVector<llvm::Value *, 3> anothor_MOV_UB_TO_UBArgs;
//       anothor_MOV_UB_TO_UBArgs.push_back(getAddrInst);
//       anothor_MOV_UB_TO_UBArgs.push_back(ptrPhi->getIncomingValue(1));
//       anothor_MOV_UB_TO_UBArgs.push_back(configValue);
//       builder.SetInsertPoint(elseBB);
//       llvm::Instruction *anotherMovInst =
//           builder.CreateCall(MOV_UB_TO_UB_FUNC, anothor_MOV_UB_TO_UBArgs);
//       // Create unconditional br inst.
//       llvm::BranchInst *branchInst2 = llvm::BranchInst::Create(newBB, elseBB);

//       // replace all phi's user to getAddrInst.
//       std::vector<llvm::User *> ptrPhiUsers;
//       for (auto *user : ptrPhi->users()) {
//         ptrPhiUsers.push_back(user);
//       }

//       for (auto *user : ptrPhiUsers) {
//         user->replaceUsesOfWith(ptrPhi, getAddrInst);
//       }

//       if (!ptrPhi->users().empty()) {
//         ICT_ERROR("Error! TranslateNPUToLLVMSpace::replacePHIPtr(): ptrPhi's "
//                   "user is not empty\n");
//         exit(-1);
//       }
//       ptrPhi->eraseFromParent();
//       ptrPhiParentBBOldTerminator->eraseFromParent();
//     }
//   }

// /// Implementation of the dialect interface that converts operations belonging
// /// to the NPU dialect to LLVM IR.
// class NPUDialectLLVMIRTranslationInterface
//     : public LLVMTranslationDialectInterface {
// public:
//   using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;
//   void translateMovOutToUBOp(mlir::npu::MovOutToUBOp op,
//                              llvm::IRBuilderBase &builder,
//                              LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateMovUBToOutOp(mlir::npu::MovUBToOutOp op,
//                              llvm::IRBuilderBase &builder,
//                              LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateMovUBToOutMaskedOp(mlir::npu::MovUBToOutMaskedOp op,
//                                      llvm::IRBuilderBase &builder,
//                                      LLVM::ModuleTranslation &moduleTranslation) const;
//   template <typename SrcNPUOp>
//   void translateBinaryF32Op(SrcNPUOp op,
//                             llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
//                             llvm::IRBuilderBase &builder,
//                             LLVM::ModuleTranslation &moduleTranslation) const;
//   template <typename SrcNPUOp>
//   void translateUnaryF32Op(SrcNPUOp op,
//                             llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
//                             llvm::IRBuilderBase &builder,
//                             LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateVTanhF32Op(mlir::npu::VTanhF32Op vTanhF32op,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateVSqrtF32Op(mlir::npu::VSqrtF32Op vSqrtF32Op,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateSSQRTF32Op(mlir::npu::SSQRTF32Op sSqrtF32Op,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   llvm::CallInst *createGetAddrInstCall(llvm::IRBuilderBase &builder,
//                                         llvm::Module *module,
//                                         llvm::Type *ubPtrType,
//                                         unsigned numElements) const;
//   void translateMOVEVF32Op(mlir::npu::MOVEVF32Op moveVF32Op,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateBroadCastI32Op(mlir::npu::BroadCastI32Op broadCastI32Op,
//                                 llvm::IRBuilderBase &builder,
//                                 LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateBlockIdOp(mlir::npu::BlockIdOp blockIdOp,
//                           llvm::IRBuilderBase &builder,
//                           LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateBlockNumOp(mlir::npu::BlockNumOp blockNumOp,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   void
//   translateAtomicAddF32Op(mlir::npu::AtomicAddF32Op atomicAddF32Op,
//                           llvm::IRBuilderBase &builder,
//                           LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateNPULoadF32Op(mlir::npu::LoadF32Op loadF32Op,
//                              llvm::IRBuilderBase &builder,
//                              LLVM::ModuleTranslation &moduleTranslation) const;
//   void translateAllocaOp(mlir::npu::AllocaOp allocaOp,
//                          llvm::IRBuilderBase &builder,
//                          LLVM::ModuleTranslation &moduleTranslation) const;
//   void
//   translateMovUBToUBReadOp(mlir::npu::MovUBToUBReadOp movUBToUBReadOp,
//                            llvm::IRBuilderBase &builder,
//                            LLVM::ModuleTranslation &moduleTranslation) const;
//   void
//   translateMovUBToUBWriteOp(mlir::npu::MovUBToUBWriteOp movUBToUBWriteOp,
//                             llvm::IRBuilderBase &builder,
//                             LLVM::ModuleTranslation &moduleTranslation) const;

//   llvm::PHINode *replaceVectorPHINodeWithPtrPHINode(llvm::PHINode *oldPHINode,
//                                                     llvm::Type *ptrType) const;

//   /// Translates the given operation to LLVM IR using the provided IR
//   /// builder and saving the state in `moduleTranslation`.
//   LogicalResult
//   convertOperation(Operation *op, llvm::IRBuilderBase &builder,
//                    LLVM::ModuleTranslation &moduleTranslation) const final {
//     Operation &opInst = *op;

//     if(mlir::npu::MovOutToUBOp movOutToUBOp = dyn_cast<mlir::npu::MovOutToUBOp>(opInst)) {
//       ICT_DEBUG("Found MovOutToUBOp\n");
//       translateMovOutToUBOp(movOutToUBOp, builder, moduleTranslation);
//       return success();
//     }
//     if(mlir::npu::MovUBToOutOp movUBToOutOp = dyn_cast<mlir::npu::MovUBToOutOp>(opInst)) {
//       ICT_DEBUG("Found MovUBToOutOp\n");
//       translateMovUBToOutOp(movUBToOutOp, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::MovUBToOutMaskedOp movUBToOutMaskedOp =
//             dyn_cast<mlir::npu::MovUBToOutMaskedOp>(opInst)) {
//       ICT_DEBUG("Found MovUBToOutMaskedOp\n");
//       ICT_ERROR("Error! Because we turned to CCE backend, we do not plan to "
//                 "implement this function: translateMovUBToOutMaskedOp()\n");
//       exit(-1);
//       // translateMovUBToOutMaskedOp(movUBToOutMaskedOp, builder,
//       //                             moduleTranslation);
//       // return success();
//     }
//     if (mlir::npu::VAddF32Op vAddF32op =
//             dyn_cast<mlir::npu::VAddF32Op>(opInst)) {
//       ICT_DEBUG("Found VAddF32Op\n");
//       vAddF32op.dump();
//       translateBinaryF32Op<mlir::npu::VAddF32Op>(vAddF32op,
//                                                  llvm::Intrinsic::hivm_VADD_f32,
//                                                  builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VSubF32Op vSubF32op =
//             dyn_cast<mlir::npu::VSubF32Op>(opInst)) {
//       ICT_DEBUG("Found VSubF32Op\n");
//       vSubF32op.dump();
//       translateBinaryF32Op<mlir::npu::VSubF32Op>(vSubF32op,
//                                                  llvm::Intrinsic::hivm_VSUB_f32,
//                                                  builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VMulF32Op vMulF32op =
//             dyn_cast<mlir::npu::VMulF32Op>(opInst)) {
//       ICT_DEBUG("Found VMulF32Op\n");
//       vMulF32op.dump();
//       translateBinaryF32Op<mlir::npu::VMulF32Op>(vMulF32op,
//                                                  llvm::Intrinsic::hivm_VMUL_f32,
//                                                  builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VDivF32Op vDivF32op =
//             dyn_cast<mlir::npu::VDivF32Op>(opInst)) {
//       ICT_DEBUG("Found VDivF32Op\n");
//       vDivF32op.dump();
//       translateBinaryF32Op<mlir::npu::VDivF32Op>(vDivF32op,
//                                                  llvm::Intrinsic::hivm_VDIV_f32,
//                                                  builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VMaxF32Op vMaxF32Op =
//             dyn_cast<mlir::npu::VMaxF32Op>(opInst)) {
//       ICT_DEBUG("Found VMaxF32Op\n");
//       vMaxF32Op.dump();
//       translateBinaryF32Op<mlir::npu::VMaxF32Op>(vMaxF32Op,
//                                                  llvm::Intrinsic::hivm_VMAX_f32,
//                                                  builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VExpF32Op vExpF32op =
//             dyn_cast<mlir::npu::VExpF32Op>(opInst)) {
//       ICT_DEBUG("Found VExpF32Op\n");
//       vExpF32op.dump();
//       // translateVExpF32Op(vExpF32op, builder, moduleTranslation);
//       translateUnaryF32Op<mlir::npu::VExpF32Op>(vExpF32op,
//                                                llvm::Intrinsic::hivm_VEXP_f32,
//                                                builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VRsqrtF32Op vRsqrtF32op =
//             dyn_cast<mlir::npu::VRsqrtF32Op>(opInst)) {
//       ICT_DEBUG("Found VRsqrtF32Op\n");
//       vRsqrtF32op.dump();
//       translateUnaryF32Op<mlir::npu::VRsqrtF32Op>(
//           vRsqrtF32op, llvm::Intrinsic::hivm_VRSQRT_f32, builder,
//           moduleTranslation);
//       return success();
//     }
//     if(mlir::npu::VSqrtF32Op vSqrtF32Op = dyn_cast<mlir::npu::VSqrtF32Op>(opInst)) {
//       ICT_DEBUG("Found VSqrtF32Op\n");
//       vSqrtF32Op.dump();
//       translateVSqrtF32Op(vSqrtF32Op, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::VTanhF32Op vTanhF32op =
//             dyn_cast<mlir::npu::VTanhF32Op>(opInst)) {
//       ICT_DEBUG("Found VTanhF32Op\n");
//       vTanhF32op.dump();
//       translateVTanhF32Op(vTanhF32op, builder, moduleTranslation);
//       return success();
//     }
//     if(mlir::npu::SSQRTF32Op sSqrtF32Op = dyn_cast<mlir::npu::SSQRTF32Op>(opInst)) {
//       ICT_DEBUG("Found SSQRTF32Op\n");
//       sSqrtF32Op.dump();
//       translateSSQRTF32Op(sSqrtF32Op, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::MOVEVF32Op moveVF32Op =
//             dyn_cast<mlir::npu::MOVEVF32Op>(opInst)) {
//       ICT_DEBUG("Found MOVEVF32Op\n");
//       moveVF32Op.dump();
//       translateMOVEVF32Op(moveVF32Op, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::BroadCastI32Op broadCastI32Op =
//             dyn_cast<mlir::npu::BroadCastI32Op>(opInst)) {
//       ICT_DEBUG("Found BroadCastI32Op\n");
//       broadCastI32Op.dump();
//       ICT_ERROR("Error! Because we turned to CCE backend, we do not plan to "
//                 "implement this function: translateBroadCastI32Op()\n");
//       exit(-1);
//       // translateBroadCastI32Op(broadCastI32Op, builder, moduleTranslation);
//       // return success();
//     }
//     if (mlir::npu::BlockIdOp blockIdOp =
//             dyn_cast<mlir::npu::BlockIdOp>(opInst)) {
//       ICT_DEBUG("Found BlockIdOp\n");
//       blockIdOp.dump();
//       translateBlockIdOp(blockIdOp, builder, moduleTranslation);
//       ICT_DEBUG("BlockId intrinsic create over\n");
//       return success();
//     }
//     if (mlir::npu::BlockNumOp blockNumOp =
//             dyn_cast<mlir::npu::BlockNumOp>(opInst)) {
//       ICT_DEBUG("Found BlockNumOp\n");
//       translateBlockNumOp(blockNumOp, builder, moduleTranslation);
//       ICT_DEBUG("BlockNum intrinsic create over\n");
//       return success();
//     }
//     if (mlir::npu::AtomicAddF32Op atomicAddF32Op =
//             dyn_cast<mlir::npu::AtomicAddF32Op>(opInst)) {
//       ICT_DEBUG("Found AtomicAddF32Op\n");
//       atomicAddF32Op.dump();
//       translateAtomicAddF32Op(atomicAddF32Op, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::LoadF32Op loadF32Op =
//             dyn_cast<mlir::npu::LoadF32Op>(opInst)) {
//       ICT_DEBUG("Found LoadF32Op\n");
//       loadF32Op.dump();
//       translateNPULoadF32Op(loadF32Op, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::AllocaOp allocaOp =
//             dyn_cast<mlir::npu::AllocaOp>(opInst)) {
//       ICT_DEBUG("Found AllocaOp\n");
//       allocaOp.dump();
//       translateAllocaOp(allocaOp, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::MovUBToUBReadOp movUBToUBReadOp =
//             dyn_cast<mlir::npu::MovUBToUBReadOp>(opInst)) {
//       ICT_DEBUG("Found MovUBToUBReadOp\n");
//       movUBToUBReadOp.dump();
//       translateMovUBToUBReadOp(movUBToUBReadOp, builder, moduleTranslation);
//       return success();
//     }
//     if (mlir::npu::MovUBToUBWriteOp movUBToUBWriteOp =
//             dyn_cast<mlir::npu::MovUBToUBWriteOp>(opInst)) {
//       ICT_DEBUG("Found MovUBToUBWriteOp\n");
//       movUBToUBWriteOp.dump();
//       translateMovUBToUBWriteOp(movUBToUBWriteOp, builder, moduleTranslation);
//       return success();
//     }

//     return failure();
//   }
// };

// // npu.alloca -> llvm.hivm.GET.ADDR
// void NPUDialectLLVMIRTranslationInterface::translateAllocaOp(
//     mlir::npu::AllocaOp allocaOp, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();

//   // Get addrspace
//   unsigned addrspace = allocaOp.getAddrPtr().getType().getAddressSpace();

//   // Get pointer type
//   LLVMContext &context = module->getContext();
//   llvm::Type *ubPtrType = llvm::PointerType::get(context, addrspace);
//   CHECK_NULLPTR(ubPtrType);

//   // Get number of elements
//   unsigned sharedMemNumElements = allocaOp.getNumElems();
//   ICT_DEBUG("translateAllocaOp(): sharedMemNumElements: " << sharedMemNumElements << "\n");

//   llvm::CallInst *Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubPtrType, sharedMemNumElements);
//   CHECK_NULLPTR(Get_ADDRInst);
//   moduleTranslation.mapValue(allocaOp.getAddrPtr()) = Get_ADDRInst;
// }

// // NOTE: I don't know if a vadd directive is needed here: before mov.ub.to.out.
// // But now, it runs OK that there is no vadd directive.

// // npu.atomic_add_f32 translate to:
// //   value = llvm.hivm.GET.CTRL()
// //   value2 = llvm.hivm.SBITSET1(value, 60)
// //   value3 = llvm.hivm.SBITSET0(value, 61)
// //   llvm.hivm.SET.CTRL(value3)
// //
// //   llvm.hivm.mov.ub.to.out
// //
// //   value4 = llvm.hivm.GET.CTRL()
// //   value5 = llvm.hivm.SBITSET0(value, 60)
// //   value6 = llvm.hivm.SBITSET0(value, 61)
// //   llvm.hivm.SET.CTRL(value6)
// void NPUDialectLLVMIRTranslationInterface::translateAtomicAddF32Op(
//     mlir::npu::AtomicAddF32Op atomicAddF32Op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *GET_CTRLFunc =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_GET_CTRL);
//   llvm::Function *SET_CTRLFunc =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SET_CTRL);
//   llvm::Function *SBITSET0Func =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SBITSET0);
//   llvm::Function *SBITSET1Func =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_SBITSET1);
//   llvm::CallInst *GET_CTRLInst = builder.CreateCall(GET_CTRLFunc, {});
//   llvm::CallInst *SBITSET1Inst = builder.CreateCall(
//       SBITSET1Func, {GET_CTRLInst, ConstantInt::get(builder.getInt64Ty(), 60)});
//   llvm::CallInst *SBITSET0Inst = builder.CreateCall(
//       SBITSET0Func, {SBITSET1Inst, ConstantInt::get(builder.getInt64Ty(), 61)});
//   llvm::CallInst *SET_CTRLInst =
//       builder.CreateCall(SET_CTRLFunc, {SBITSET0Inst});

//   /// create llvm.hivm.mov.ub.to.out
//   // Get dst addr: addrspace 1
//   llvm::Value *dstAddr =
//       moduleTranslation.lookupValue(atomicAddF32Op.getDstAddr());
//   CHECK_NULLPTR(dstAddr);
//   if (dstAddr->getType()->getPointerAddressSpace() != 1) {
//     ICT_ERROR("dstAddr's address space is not 1\n");
//     exit(-1);
//   }

//   // Get src addr: address space 6
//   mlir::Value src = atomicAddF32Op.getValueToAdd();
//   // 优先级：先找自己的map，再找moduleTranslation的map
//   // TODO: my map is actually ovelapped by moduleTranslation's map, so we can delete my map.
//   llvm::Value *srcAddr = nullptr;
//   if (mlirValueToLLVMValueMap.find(src) == mlirValueToLLVMValueMap.end()) {
//     ICT_DEBUG("src not found in mlirValueToLLVMValueMap\n");
//     // Now, we process the specific case that src is a block argument.
//     if (!(src.isa<mlir::BlockArgument>())) {
//       ICT_ERROR("src not found in mlirValueToLLVMValueMap, and is not a block "
//                 "argument!\n");
//       exit(-1);
//     }
//     llvm::Value *oldMapedSrc = moduleTranslation.lookupValue(src);
//     if (!oldMapedSrc) {
//       ICT_ERROR("oldMapedSrc not found in moduleTranslation's map\n");
//       exit(-1);
//     }
//     if (isa<llvm::PointerType>(oldMapedSrc->getType()) &&
//         oldMapedSrc->getType()->getPointerAddressSpace() == 6) {
//       ICT_DEBUG("oldMapedSrc's address space is 6, use the origin mapped value.\n");
//       srcAddr = oldMapedSrc;
//     } else {
//       // oldMapedSrc is not pointer type, or its address space is not 6.
//       // if src's type is block argument, create a pointer type PHI node.
//       // Create new PHINode.
//       llvm::Type *floatPtrType = llvm::PointerType::get(builder.getFloatTy(), 6);
//       llvm::PHINode *oldMapedSrcInst = dyn_cast<llvm::PHINode>(oldMapedSrc);
//       CHECK_NULLPTR(oldMapedSrcInst);
//       llvm::PHINode *newMapedSrcPhi =
//           replaceVectorPHINodeWithPtrPHINode(oldMapedSrcInst, floatPtrType);
//       mlirValueToLLVMValueMap[src] = newMapedSrcPhi;
//       moduleTranslation.mapValueAgain(src) = newMapedSrcPhi;
//       srcAddr = newMapedSrcPhi;
//     }

//   } else {
//     srcAddr = mlirValueToLLVMValueMap[src];
//   }

//   if (srcAddr->getType()->getPointerAddressSpace() != 6) {
//     ICT_ERROR("srcAddr's address space is not 6\n");
//     exit(-1);
//   }

//   // Get config value
//   int64_t config = GetMovConfig();
//   ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//   // Create llvm.hivm.mov.ub.to.out intrinsic call
//   llvm::Function *MOVUBTOOUTFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_MOV_UB_TO_OUT);
//   MOVUBTOOUTFunc->setDoesNotThrow();
//   llvm::CallInst *MOVUBTOOUTInst =
//       builder.CreateCall(MOVUBTOOUTFunc, {dstAddr, srcAddr, configValue});
//   CHECK_NULLPTR(MOVUBTOOUTInst);

//   /// Set ctrl
//   llvm::CallInst *GET_CTRLInst2 = builder.CreateCall(GET_CTRLFunc, {});
//   llvm::CallInst *SBITSET0Inst2 = builder.CreateCall(
//       SBITSET0Func,
//       {GET_CTRLInst2, ConstantInt::get(builder.getInt64Ty(), 60)});
//   llvm::CallInst *SBITSET0Inst3 = builder.CreateCall(
//       SBITSET0Func,
//       {SBITSET0Inst2, ConstantInt::get(builder.getInt64Ty(), 61)});
//   builder.CreateCall(SET_CTRLFunc, {SBITSET0Inst3});
// }

// // Translate to llvm.load
// void NPUDialectLLVMIRTranslationInterface::translateNPULoadF32Op(
//     mlir::npu::LoadF32Op loadF32Op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::LoadInst *loadInst = builder.CreateLoad(
//       builder.getFloatTy(),
//       moduleTranslation.lookupValue(loadF32Op.getSrcVector()));
//   moduleTranslation.mapValue(loadF32Op.getRes()) = loadInst;
// }

// void NPUDialectLLVMIRTranslationInterface::translateBlockIdOp(
//     mlir::npu::BlockIdOp blockIdOp, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *BlockIdFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_GET_BLOCK_IDX);
//   ICT_DEBUG("BlockId intrinsic create over\n");
//   llvm::CallInst *BlockIdInst = builder.CreateCall(BlockIdFunc, {});
//   ICT_DEBUG("translateBlockIdOp(): BlockIdInst: " << *BlockIdInst << "\n");
//   moduleTranslation.mapValue(blockIdOp.getRes()) = BlockIdInst;
//   CHECK_NULLPTR(BlockIdInst);
// }
// void NPUDialectLLVMIRTranslationInterface::translateBlockNumOp(
//     mlir::npu::BlockNumOp blockNumOp, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *BlockNumFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_GET_BLOCK_NUM);
//   ICT_DEBUG("BlockNum intrinsic create over\n");
//   llvm::CallInst *BlockNumInst = builder.CreateCall(BlockNumFunc, {});
//   ICT_DEBUG("translateBlockNumOp(): BlockBumInst: " << *BlockNumInst << "\n");
//   moduleTranslation.mapValue(blockNumOp.getRes()) = BlockNumInst;
//   CHECK_NULLPTR(blockNumOp);
// }
// void NPUDialectLLVMIRTranslationInterface::translateMOVEVF32Op(
//     mlir::npu::MOVEVF32Op moveVF32Op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *MOVEVFunc =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_MOVEV_f32);
//   ICT_DEBUG("MOVEV intrinsic create over\n");
//   llvm::Value *scalarValue =
//       moduleTranslation.lookupValue(moveVF32Op.getScalar());
//   CHECK_NULLPTR(scalarValue);

//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   unsigned numElements = moveVF32Op.getNumElems();
//   checkNumElements(numElements);
//   llvm::Value *Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(Get_ADDRInst);

//   mlir::Value res = moveVF32Op.getRes();
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   mlirValueToLLVMValueMap[res] = Get_ADDRInst;
//   moduleTranslation.mapValue(res) = Get_ADDRInst;

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   llvm::Value *movevConfig = llvm::ConstantInt::get(
//       builder.getInt64Ty(), GetVecdupConfig(1, 1, 0, 8, 0));
//   SmallVector<llvm::Value *, 4> MOVEVArgs;
//   MOVEVArgs.push_back(Get_ADDRInst);
//   MOVEVArgs.push_back(scalarValue);
//   MOVEVArgs.push_back(movevConfig);
//   llvm::CallInst *MOVEVInst = builder.CreateCall(MOVEVFunc, MOVEVArgs);
//   CHECK_NULLPTR(MOVEVInst);
// }

// // The reson why we choose to directly translate npu.tanh to combination of LLVM
// // intrinsics, rather than convert npu.tanh to combination of npu.exp, npu.div,
// // and so on, then translate them to LLVM intrinsics, is that we want to contain
// // tanh as a normal operation in npu dialect: it just need to translate to
// // combination of exp and div on Ascend platform.
// void NPUDialectLLVMIRTranslationInterface::translateVTanhF32Op(
//     mlir::npu::VTanhF32Op vTanhF32op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *VEXP_f32Func = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_VEXP_f32, {});
//   ICT_DEBUG("VEXP_f32Func intrinsic create over\n");

//   mlir::Value res = vTanhF32op.getRes();
//   mlir::Value operand = vTanhF32op.getOperand();

//   if (mlirValueToLLVMValueMap.find(operand) == mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("operand not found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }

//   /// Get_ADDR: addrspace 6: the tanh's dst result.
//   // TODO: Change other codes to use createGetAddrInstCall()
//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   unsigned numElements = vTanhF32op.getNumElems();
//   checkNumElements(numElements);
//   llvm::CallInst *Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(Get_ADDRInst);
//   mlirValueToLLVMValueMap[res] = Get_ADDRInst;
//   moduleTranslation.mapValue(res) = Get_ADDRInst;

//   /// Get operand: addrspace 6
//   llvm::Value *operandValue = mlirValueToLLVMValueMap[operand];

//   /// Get VEXP's config
//   // TODO: config value's arguments should be variable.
//   int64_t VEXPF32Config = GetUnaryConfig(1, 1, 1, 8, 8);
//   llvm::Value *VEXPF32ConfigValue =
//       ConstantInt::get(builder.getInt64Ty(), VEXPF32Config);

//   // get exp(x)
//   // Create VEXP intrinsic call.
//   llvm::CallInst *vEXPXDstPtrGetADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(vEXPXDstPtrGetADDRInst);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   SmallVector<llvm::Value *, 4> VEXPF32Args;
//   VEXPF32Args.push_back(vEXPXDstPtrGetADDRInst);
//   VEXPF32Args.push_back(operandValue);
//   VEXPF32Args.push_back(VEXPF32ConfigValue);
//   llvm::CallInst *vEXPXInst = builder.CreateCall(VEXP_f32Func, VEXPF32Args);
//   CHECK_NULLPTR(vEXPXInst);

//   // get exp(-x)
//   // get 0;
//   llvm::Function *MOVEVFunc =
//       Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_MOVEV_f32);
//   llvm::CallInst *zeroUBGetAddrInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(zeroUBGetAddrInst);

//   llvm::Value *zeroValue = llvm::ConstantFP::get(builder.getFloatTy(), 0);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   llvm::Value *movevConfig = llvm::ConstantInt::get(
//       builder.getInt64Ty(), GetVecdupConfig(1, 1, 0, 8, 0));
//   SmallVector<llvm::Value *, 4> zeroMOVEVArgs;
//   zeroMOVEVArgs.push_back(zeroUBGetAddrInst);
//   zeroMOVEVArgs.push_back(zeroValue);
//   zeroMOVEVArgs.push_back(movevConfig);
//   llvm::CallInst *zeroMOVEVInst = builder.CreateCall(MOVEVFunc, zeroMOVEVArgs);
//   CHECK_NULLPTR(zeroMOVEVInst);

//   // get 0-x;
//   llvm::Function *VSUBFunc =
//       llvm::Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VSUB_f32);
//   llvm::CallInst *zeroMinusXUBGetAddrInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(zeroMinusXUBGetAddrInst);

//   int64_t VBinaryF32Config = getBinaryConfig(1, 1, 1, 1, 8, 8, 8);
//   llvm::Value *VBinaryF32ConfigValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), VBinaryF32Config);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   SmallVector<llvm::Value *, 4> VSUBF32Args;
//   VSUBF32Args.push_back(zeroMinusXUBGetAddrInst);
//   VSUBF32Args.push_back(zeroUBGetAddrInst);
//   VSUBF32Args.push_back(operandValue);
//   VSUBF32Args.push_back(VBinaryF32ConfigValue);
//   llvm::CallInst *zeroMinusXInst = builder.CreateCall(VSUBFunc, VSUBF32Args);
//   CHECK_NULLPTR(zeroMinusXInst);

//   // get exp(-x)
//   llvm::CallInst *vEXPNegXDstPtrGetADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(vEXPNegXDstPtrGetADDRInst);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   SmallVector<llvm::Value *, 4> VEXPNegXF32Args;
//   VEXPNegXF32Args.push_back(vEXPNegXDstPtrGetADDRInst);
//   VEXPNegXF32Args.push_back(zeroMinusXUBGetAddrInst);
//   VEXPNegXF32Args.push_back(VEXPF32ConfigValue);
//   llvm::CallInst *vEXPNegXInst =
//       builder.CreateCall(VEXP_f32Func, VEXPNegXF32Args);
//   CHECK_NULLPTR(vEXPNegXInst);

//   // get exp(x) - exp(-x)
//   llvm::CallInst *expXMinusEXPNegXUBGetAddrInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(expXMinusEXPNegXUBGetAddrInst);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   SmallVector<llvm::Value *, 4> VSUBF32EXPXMinusEXPNegXArgs;
//   VSUBF32EXPXMinusEXPNegXArgs.push_back(expXMinusEXPNegXUBGetAddrInst);
//   VSUBF32EXPXMinusEXPNegXArgs.push_back(vEXPXDstPtrGetADDRInst);
//   VSUBF32EXPXMinusEXPNegXArgs.push_back(vEXPNegXDstPtrGetADDRInst);
//   VSUBF32EXPXMinusEXPNegXArgs.push_back(VBinaryF32ConfigValue);
//   llvm::CallInst *VSUBF32EXPXMinusEXPNegXInst =
//       builder.CreateCall(VSUBFunc, VSUBF32EXPXMinusEXPNegXArgs);
//   CHECK_NULLPTR(VSUBF32EXPXMinusEXPNegXInst);

//   // get exp(x) + exp(-x)
//   llvm::Function *VADDFunc =
//       Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VADD_f32);
//   llvm::CallInst *expXPlusEXPNegXUBGetAddrInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(expXPlusEXPNegXUBGetAddrInst);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   SmallVector<llvm::Value *, 4> VADDF32EXPXPlusEXPNegXArgs;
//   VADDF32EXPXPlusEXPNegXArgs.push_back(expXPlusEXPNegXUBGetAddrInst);
//   VADDF32EXPXPlusEXPNegXArgs.push_back(vEXPXDstPtrGetADDRInst);
//   VADDF32EXPXPlusEXPNegXArgs.push_back(vEXPNegXDstPtrGetADDRInst);
//   VADDF32EXPXPlusEXPNegXArgs.push_back(VBinaryF32ConfigValue);
//   llvm::CallInst *VADDF32EXPXPlusEXPNegXInst =
//       builder.CreateCall(VADDFunc, VADDF32EXPXPlusEXPNegXArgs);
//   CHECK_NULLPTR(VADDF32EXPXPlusEXPNegXInst);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   // get (exp(x) - exp(-x)) / (exp(x) + exp(-x))
//   llvm::Function *VDIVFunc =
//       Intrinsic::getDeclaration(module, llvm::Intrinsic::hivm_VDIV_f32);
//   SmallVector<llvm::Value *, 4> VDIVF32Args;
//   VDIVF32Args.push_back(Get_ADDRInst);
//   VDIVF32Args.push_back(expXMinusEXPNegXUBGetAddrInst);
//   VDIVF32Args.push_back(expXPlusEXPNegXUBGetAddrInst);
//   VDIVF32Args.push_back(VBinaryF32ConfigValue);
//   llvm::CallInst *VDIVF32Inst = builder.CreateCall(VDIVFunc, VDIVF32Args);
//   CHECK_NULLPTR(VDIVF32Inst);
// }

// llvm::CallInst *NPUDialectLLVMIRTranslationInterface::createGetAddrInstCall(
//     llvm::IRBuilderBase &builder, llvm::Module *module, llvm::Type *ubPtrType,
//     unsigned numElements) const {

//   Function *Callee = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_GET_ADDR, ubPtrType);
//   llvm::Value *sizeValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
//   llvm::Value *IDValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
//   SmallVector<llvm::Value *, 2> Args;
//   Args.push_back(sizeValue);
//   Args.push_back(IDValue);
//   llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
//   return Get_ADDRInst;
// }

// void NPUDialectLLVMIRTranslationInterface::translateSSQRTF32Op(
//   mlir::npu::SSQRTF32Op sSqrtF32Op, llvm::IRBuilderBase &builder,
//   LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *SSQRT_f32Func = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_SQRT_f32, {});
//   ICT_DEBUG("SSQRT_f32Func intrinsic create over\n");
//   mlir::Value res = sSqrtF32Op.getRes();
//   mlir::Value operand = sSqrtF32Op.getOperand();
//   if (mlirValueToLLVMValueMap.find(operand) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("operand found in mlirValueToLLVMValueMap! It's a scalar, should not vectorization.\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap! It's a scalar, should not vectorization.\n");
//     exit(-1);
//   }

//   llvm::Value *operandValue = moduleTranslation.lookupValue(operand);
//   CHECK_NULLPTR(operandValue);

//   // Create VRSQRT intrinsic call.
//   SmallVector<llvm::Value *, 1> SSQRTF32Args;
//   SSQRTF32Args.push_back(operandValue);
//   auto inst = builder.CreateCall(SSQRT_f32Func, SSQRTF32Args);
//   moduleTranslation.mapValue(res) = inst;
// }


// // Because the VSqrtF32Op need convert to rsqrt + rec, so we implement it separately.
// void NPUDialectLLVMIRTranslationInterface::translateVSqrtF32Op(
//     mlir::npu::VSqrtF32Op vSqrtF32op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *VRSQRT_f32Func = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_VRSQRT_f32, {});
//   llvm::Function *VREC_f32Func = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_VREC_f32, {});
//   ICT_DEBUG("hivm_VRSQRT_f32 and hivm_VREC_f32 intrinsic create over\n");

//   mlir::Value res = vSqrtF32op.getRes();
//   mlir::Value operand = vSqrtF32op.getOperand();

//   if (mlirValueToLLVMValueMap.find(operand) == mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("operand not found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }

//   /// Create dst address ptrs: addrspace 6
//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   unsigned numElements = vSqrtF32op.getNumElems();
//   checkNumElements(numElements);
//   llvm::CallInst *RSQRT_Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(RSQRT_Get_ADDRInst);
//   // REC_Get_ADDRInst is the real result of VSqrtF32Op.
//   llvm::CallInst *REC_Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);

//   mlirValueToLLVMValueMap[res] = REC_Get_ADDRInst;
//   moduleTranslation.mapValue(res) = REC_Get_ADDRInst;

//   /// Generate VRSQRT.
//   // Get operand: addrspace 6
//   llvm::Value *operandValue = mlirValueToLLVMValueMap[operand];

//   // Get VRSQRT's config
//   // TODO: config value's arguments should be variable.
//   int64_t VRSQRTF32Config = GetUnaryConfig(1, 1, 1, 8, 8);
//   llvm::Value *VRSQRTF32ConfigValue =
//       ConstantInt::get(builder.getInt64Ty(), VRSQRTF32Config);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   // Create VRSQRT intrinsic call.
//   SmallVector<llvm::Value *, 3> VRSQRTF32Args;
//   VRSQRTF32Args.push_back(RSQRT_Get_ADDRInst);
//   VRSQRTF32Args.push_back(operandValue);
//   VRSQRTF32Args.push_back(VRSQRTF32ConfigValue);
//   builder.CreateCall(VRSQRT_f32Func, VRSQRTF32Args);

//   /// Generate VREC.
//   // Get VREC's config
//   // share the same config with VRSQRT.
//   llvm::Value *VRECF32ConfigValue =
//       ConstantInt::get(builder.getInt64Ty(), VRSQRTF32Config);
  
//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   // Create VREC intrinsic call.
//   SmallVector<llvm::Value *, 3> VRECF32Args;
//   VRECF32Args.push_back(REC_Get_ADDRInst);
//   VRECF32Args.push_back(RSQRT_Get_ADDRInst);
//   VRECF32Args.push_back(VRECF32ConfigValue);
//   builder.CreateCall(VREC_f32Func, VRECF32Args);
// }

// // Which ops can use this template class? Those that meet these conditions:
// //    --> The vector unit has corresponding unary float32 instruction.
// // Such as: exp, rsqrt, relu
// // The other unary float32 instructions, such as: tanh, sqrt, need to be
// // processed separately.
// template <typename SrcNPUOp>
// void NPUDialectLLVMIRTranslationInterface::translateUnaryF32Op(
//     SrcNPUOp unaryF32op, llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
//     llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *VUnary_f32Func = llvm::Intrinsic::getDeclaration(
//       module, npuIntrinsic, {});
//   ICT_DEBUG("VUnary_f32Func intrinsic create over\n");

//   mlir::Value res = unaryF32op.getRes();
//   mlir::Value operand = unaryF32op.getOperand();

//   if (mlirValueToLLVMValueMap.find(operand) == mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("operand not found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }

//   /// Get i8dst: addrspace 6
//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   unsigned numElements = unaryF32op.getNumElems();
//   checkNumElements(numElements);
//   llvm::CallInst *Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstFloatPtrType, numElements);
//   CHECK_NULLPTR(Get_ADDRInst);

//   mlirValueToLLVMValueMap[res] = Get_ADDRInst;
//   moduleTranslation.mapValue(res) = Get_ADDRInst;

//   /// Get operand: addrspace 6
//   llvm::Value *operandValue = mlirValueToLLVMValueMap[operand];

//   /// Get VUnary's config
//   // TODO: config value's arguments should be variable.
//   int64_t VUnaryF32Config = GetUnaryConfig(1, 1, 1, 8, 8);
//   llvm::Value *VUnaryF32ConfigValue =
//       ConstantInt::get(builder.getInt64Ty(), VUnaryF32Config);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   /// Create VUnary intrinsic call.
//   SmallVector<llvm::Value *, 3> VUnaryF32Args;
//   VUnaryF32Args.push_back(Get_ADDRInst);
//   VUnaryF32Args.push_back(operandValue);
//   VUnaryF32Args.push_back(VUnaryF32ConfigValue);
//   builder.CreateCall(VUnary_f32Func, VUnaryF32Args);
// }

// // Which ops can use this template class? Those that meet these conditions:
// //    --> The vector unit has corresponding binary float32 instruction.
// // Such as: vadd, vsub, vmul, vdiv, vmax
// // The other binary float32 instructions need to be processed separately.
// template <typename SrcNPUOp>
// void NPUDialectLLVMIRTranslationInterface::translateBinaryF32Op(
//     SrcNPUOp op, llvm::Intrinsic::HIVMIntrinsics npuIntrinsic,
//     llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *VBinary_f32Func =
//       llvm::Intrinsic::getDeclaration(module, npuIntrinsic, {});
//   ICT_DEBUG("VBinary_F32 intrinsic create over\n");

//   mlir::Value res = op.getRes();
//   mlir::Value lhs = op.getLhs();
//   mlir::Value rhs = op.getRhs();

//   if (mlirValueToLLVMValueMap.find(lhs) == mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("lhs not found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(rhs) == mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("rhs not found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }
//   if (mlirValueToLLVMValueMap.find(res) != mlirValueToLLVMValueMap.end()) {
//     ICT_ERROR("res found in mlirValueToLLVMValueMap\n");
//     exit(-1);
//   }

//   /// Get Get_ADDRInst: addrspace 6
//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   Function *Callee = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_GET_ADDR, ubDstFloatPtrType);
//   unsigned numElements = op.getNumElems();
//   checkNumElements(numElements);
//   llvm::Value *sizeValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
//   llvm::Value *IDValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
//   SmallVector<llvm::Value *, 2> Args;
//   Args.push_back(sizeValue);
//   Args.push_back(IDValue);
//   llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
//   CHECK_NULLPTR(Get_ADDRInst);

//   mlirValueToLLVMValueMap[res] = Get_ADDRInst;
//   moduleTranslation.mapValue(res) = Get_ADDRInst;

//   /// Get lhs and rhs: addrspace 6
//   llvm::Value *lhsValue = mlirValueToLLVMValueMap[lhs];
//   llvm::Value *rhsValue = mlirValueToLLVMValueMap[rhs];

//   /// Get VBinary's config
//   int64_t VBinaryConfig = getBinaryConfig(1, 1, 1, 1, 8, 8, 8);
//   llvm::Value *VBinaryConfigValue =
//       ConstantInt::get(builder.getInt64Ty(), VBinaryConfig);

//   // Emit MoveMask instructions.
//   EmitMoveMask(builder, nameSpaceBurstLen * 8);

//   /// Create VBinary intrinsic call.
//   SmallVector<llvm::Value *, 4> VBinaryArgs;
//   VBinaryArgs.push_back(Get_ADDRInst);
//   VBinaryArgs.push_back(lhsValue);
//   VBinaryArgs.push_back(rhsValue);
//   VBinaryArgs.push_back(VBinaryConfigValue);
//   builder.CreateCall(VBinary_f32Func, VBinaryArgs);
// }

// void NPUDialectLLVMIRTranslationInterface::translateMovUBToUBReadOp(
//     mlir::npu::MovUBToUBReadOp movUBToUBReadOp, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *MOV_UB_TO_UBFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_MOV_UB_TO_UB, {});
//   ICT_DEBUG("translateMovUBToUBReadOp(): MOV_UB_TO_UB intrinsic create over\n");

//   /// Get i8src: addrspace 6
//   // Get llvm ptr corresponding to the dialect's src address
//   llvm::Value *i8src = moduleTranslation.lookupValue(movUBToUBReadOp.getSrcAddr());
//   CHECK_NULLPTR(i8src);
//   if (i8src->getType()->getPointerAddressSpace() != 6) {
//     ICT_DEBUG("translateMovUBToUBReadOp(): "
//               "i8src->getType()->getPointerAddressSpace() != 6\n");
//     exit(-1);
//   }

//   // Get i8dst: addrspace 6
//   LLVMContext &context = module->getContext();
//   llvm::Type *ubDstPtrType = llvm::PointerType::get(context, 6);
//   CHECK_NULLPTR(ubDstPtrType);
//   unsigned numElements = movUBToUBReadOp.getNumElems();
//   checkNumElements(numElements);
//   llvm::CallInst *Get_ADDRInst =
//       createGetAddrInstCall(builder, module, ubDstPtrType, numElements);
//   CHECK_NULLPTR(Get_ADDRInst);

//   llvm::Value *i8dst = Get_ADDRInst;
//   mlirValueToLLVMValueMap[movUBToUBReadOp.getRes()] = i8dst;
//   moduleTranslation.mapValue(movUBToUBReadOp.getRes()) = i8dst;

//   /// Get config
//   int64_t config = GetMovConfig();
//   ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//   /// Create MOV_UB_TO_UB intrinsic call.
//   MOV_UB_TO_UBFunc->setDoesNotThrow();
//   SmallVector<llvm::Value *, 3> MOV_UB_TO_UBArgs;
//   MOV_UB_TO_UBArgs.push_back(i8dst);
//   MOV_UB_TO_UBArgs.push_back(i8src);
//   MOV_UB_TO_UBArgs.push_back(configValue);
//   builder.CreateCall(MOV_UB_TO_UBFunc, MOV_UB_TO_UBArgs);
// }

// void NPUDialectLLVMIRTranslationInterface::translateMovUBToUBWriteOp(
//     mlir::npu::MovUBToUBWriteOp movUBToUBWriteOp, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *MOV_UB_TO_UBFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_MOV_UB_TO_UB, {});
//   ICT_DEBUG("translateMovUBToUBWriteOp(): MOV_UB_TO_UB intrinsic create over\n");

//   /// Get i8dst: addrspace 6
//   // Get llvm ptr corresponding to the dialect's src address
//   llvm::Value *i8dst = moduleTranslation.lookupValue(movUBToUBWriteOp.getDstAddr());
//   CHECK_NULLPTR(i8dst);
//   if (i8dst->getType()->getPointerAddressSpace() != 6) {
//     ICT_ERROR("translateMovUBToUBWriteOp(): "
//               "i8dst->getType()->getPointerAddressSpace() != 6\n");
//     exit(-1);
//   }
//   /// Get i8src: addrspace 6
//   mlir::Value src = movUBToUBWriteOp.getValueToStore();
//   // Here can also find in moduleTranslation's map.
//   if(moduleTranslation.lookupValue(src) == nullptr) {
//     ICT_ERROR("translateMovUBToUBWriteOp(): src not found in moduleTranslation's map\n");
//     exit(-1);
//   }
//   llvm::Value *i8src = nullptr;
//   llvm::Value *oldSrc = moduleTranslation.lookupValue(src);
//   CHECK_NULLPTR(oldSrc);

//   if (isa<llvm::PointerType>(oldSrc->getType()) &&
//       oldSrc->getType()->getPointerAddressSpace() == 6) {
//     i8src = oldSrc;
//   } else {
//     // oldSrc is not pointer type, or its address space is not 6.
//     // if src's type is block argument, create a pointer type PHI node.
//     // Create new PHINode.
//     llvm::Type *floatPtrType = llvm::PointerType::get(builder.getFloatTy(), 6);
//     llvm::PHINode *oldSrcPhiInst = dyn_cast<llvm::PHINode>(oldSrc);
//     CHECK_NULLPTR(oldSrcPhiInst);

//     llvm::PHINode *newSrcPhi =
//         replaceVectorPHINodeWithPtrPHINode(oldSrcPhiInst, floatPtrType);
//     mlirValueToLLVMValueMap[src] = newSrcPhi;
//     moduleTranslation.mapValueAgain(src) = newSrcPhi;
//     i8src = newSrcPhi;
//   }

//   /// Get config
//   int64_t config = GetMovConfig();
//   ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//   /// Create MOV_UB_TO_UB intrinsic call.
//   MOV_UB_TO_UBFunc->setDoesNotThrow();
//   SmallVector<llvm::Value *, 3> MOV_UB_TO_UBArgs;
//   MOV_UB_TO_UBArgs.push_back(i8dst);
//   MOV_UB_TO_UBArgs.push_back(i8src);
//   MOV_UB_TO_UBArgs.push_back(configValue);
//   builder.CreateCall(MOV_UB_TO_UBFunc, MOV_UB_TO_UBArgs);
// }

// llvm::PHINode *
// NPUDialectLLVMIRTranslationInterface::replaceVectorPHINodeWithPtrPHINode(
//     llvm::PHINode *oldPHINode, llvm::Type *ptrType) const {
//   /// Create new PHINode.
//   llvm::PHINode *newPHINode =
//       llvm::PHINode::Create(ptrType, oldPHINode->getNumIncomingValues());
//   CHECK_NULLPTR(newPHINode);
//   newPHINode->insertAfter(oldPHINode);
//   /// Replace and erase.
//   // Check if there is user of oldSrc, if so, replace all oldSrc's use with
//   // newPHINode. But it should has no uses of it. Because: before I process the
//   // block argument(PHINode), there should be no use of PHINode.
//   if (!(oldPHINode->users().empty())) {
//     ICT_ERROR("translateMovUBToUBWriteOp(): oldSrc's users is not empty!\n");
//     exit(-1);
//   }
//   oldPHINode->eraseFromParent();
//   return newPHINode;
// }

// void NPUDialectLLVMIRTranslationInterface::translateMovOutToUBOp(
//     mlir::npu::MovOutToUBOp op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *MOV_OUT_TO_UBFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_MOV_OUT_TO_UB);
//   ICT_DEBUG("MOV_OUT_TO_UB intrinsic create over\n");

//   /// Get i8src
//   // Get llvm ptr corresponding to the dialect's src address
//   llvm::Value *i8src = moduleTranslation.lookupValue(op.getSrcAddr());
//   CHECK_NULLPTR(i8src);
//   if (i8src->getType()->getPointerAddressSpace() != 1) {
//     ICT_DEBUG("i8src->getType()->getPointerAddressSpace() != 1\n");
//     exit(-1);
//   }

//   // Get i8dst: addrspace 6
//   llvm::Type *ubDstFloatPtrType =
//       llvm::PointerType::get(builder.getFloatTy(), 6);
//   Function *Callee = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_GET_ADDR, ubDstFloatPtrType);
//   unsigned numElements = op.getNumElems();
//   checkNumElements(numElements);
//   llvm::Value *sizeValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), numElements * sizeof(float));
//   llvm::Value *IDValue =
//       llvm::ConstantInt::get(builder.getInt64Ty(), ub_var_id++);
//   SmallVector<llvm::Value *, 2> Args;
//   Args.push_back(sizeValue);
//   Args.push_back(IDValue);
//   llvm::CallInst *Get_ADDRInst = builder.CreateCall(Callee, Args);
//   CHECK_NULLPTR(Get_ADDRInst);

//   llvm::Value *i8dst = Get_ADDRInst;
//   mlirValueToLLVMValueMap[op.getRes()] = i8dst;
//   moduleTranslation.mapValue(op.getRes()) = i8dst;

//   /// Get config
//   int64_t config = GetMovConfig();
//   ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//   /// Create MOV_OUT_TO_UB intrinsic call.
//   MOV_OUT_TO_UBFunc->setDoesNotThrow();
//   SmallVector<llvm::Value *, 3> MOV_OUT_TO_UBArgs;
//   MOV_OUT_TO_UBArgs.push_back(i8dst);
//   MOV_OUT_TO_UBArgs.push_back(i8src);
//   MOV_OUT_TO_UBArgs.push_back(configValue);
//   builder.CreateCall(MOV_OUT_TO_UBFunc, MOV_OUT_TO_UBArgs);
// }

// void NPUDialectLLVMIRTranslationInterface::translateMovUBToOutOp(
//     mlir::npu::MovUBToOutOp op, llvm::IRBuilderBase &builder,
//     LLVM::ModuleTranslation &moduleTranslation) const {
//   ICT_DEBUG("translateMovUBToOutOp(): current op: " << op << "\n");
//   llvm::Module *module = builder.GetInsertBlock()->getModule();
//   llvm::Function *MOV_UB_TO_OUTFunc = llvm::Intrinsic::getDeclaration(
//       module, llvm::Intrinsic::hivm_MOV_UB_TO_OUT, {});
//   ICT_DEBUG("MOV_UB_TO_OUT intrinsic create over\n");

//   /// Get i8dst
//   // Get llvm ptr corresponding to the dialect's dst address
//   llvm::Value *i8dst = moduleTranslation.lookupValue(op.getDstAddr());
//   CHECK_NULLPTR(i8dst);
//   if (i8dst->getType()->getPointerAddressSpace() != 1) {
//     ICT_DEBUG("i8dst->getType()->getPointerAddressSpace() != 1\n");
//     exit(-1);
//   }
//   /// Get i8src: addrspace 6
//   mlir::Value src = op.getValueToStore();
//   // if (mlirValueToLLVMValueMap.find(src) == mlirValueToLLVMValueMap.end()) {
//   //   ICT_ERROR("src not found in mlirValueToLLVMValueMap\n");
//   //   exit(-1);
//   // }

//   llvm::Value *i8src = nullptr;
//   if (mlirValueToLLVMValueMap.find(src) != mlirValueToLLVMValueMap.end()) {
//     i8src = mlirValueToLLVMValueMap[src];
//   } else if(moduleTranslation.lookupValue(src) != nullptr) {
//     i8src = moduleTranslation.lookupValue(src);
//     ICT_DEBUG("translateMovUBToOutOp(): i8src found by moduleTranslation's map: " << *i8src << "\n");
//   } else {
//     ICT_ERROR("src can either not found in mlirValueToLLVMValueMap or moduleTranslation's map\n");
//     exit(-1);
//   }
//   // llvm::Value *i8src = mlirValueToLLVMValueMap[src];

//   /// Get config
//   int64_t config = GetMovConfig();
//   ConstantInt *configValue = ConstantInt::get(builder.getInt64Ty(), config);

//   /// Create MOV_UB_TO_OUT intrinsic call.
//   MOV_UB_TO_OUTFunc->setDoesNotThrow();
//   SmallVector<llvm::Value *, 3> MOV_UB_TO_OUTArgs;
//   MOV_UB_TO_OUTArgs.push_back(i8dst);
//   MOV_UB_TO_OUTArgs.push_back(i8src);
//   MOV_UB_TO_OUTArgs.push_back(configValue);
//   builder.CreateCall(MOV_UB_TO_OUTFunc, MOV_UB_TO_OUTArgs);
//   ICT_DEBUG("translateMovUBToOutOp(): MOV_UB_TO_OUT intrinsic call create over\n");
// }


// } // namespace TranslateNPUToLLVMSpace

// using namespace TranslateNPUToLLVMSpace;

// void mlir::registerNPUDialectTranslation(DialectRegistry &registry) {
//   registry.insert<npu::NPUDialect>();
//   registry.addExtension(+[](MLIRContext *ctx, npu::NPUDialect *dialect) {
//     dialect->addInterfaces<NPUDialectLLVMIRTranslationInterface>();
//   });
// }

// void mlir::registerNPUDialectTranslation(MLIRContext &context) {
//   DialectRegistry registry;
//   registerNPUDialectTranslation(registry);
//   context.appendDialectRegistry(registry);
// }

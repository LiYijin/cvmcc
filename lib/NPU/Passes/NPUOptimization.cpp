//===- NPUOptimization.cpp - NPU Level Optimizations --------===//
//
// This file implements some special optimizations on NPU Dialect.
//
//===----------------------------------------------------------------------===//

#include "NPU/NPUDialect.h"
#include "NPU/NPUUtils.h"
#include "NPU/Passes/Passes.h"
#include "polygeist/Passes/VectorToNPU.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"

#include <memory>
#include <optional>

#define GEN_PASS_CLASSES
#include "NPU/Passes/Passes.h.inc"

#define DEBUG_TYPE "npu-opt"

using namespace mlir;
using namespace npu;

namespace cl = llvm::cl;

// The purpose of this file is using some pattern-driven algorithms after
// vectorization, to raise a group basic opraitons into a group of more
// complicated and more effient operations with same semantics.

namespace {
// Shuffle scratch must never alias program storage or escape through a cast.
static bool privateLaneBuffer(Value v, int rank = 1) {
  auto cast = v.getDefiningOp<UnrealizedConversionCastOp>();
  if (!cast || cast->getNumOperands() != 1 || cast->getNumResults() != 1 ||
      !cast->getOperand(0).hasOneUse() ||
      !cast->getOperand(0).getDefiningOp<npu::AllocaOp>())
    return false;
  auto type = dyn_cast<MemRefType>(v.getType());
  return type && type.getRank() == rank && type.getLayout().isIdentity() &&
         type.getMemorySpaceAsInt() == 5;
}

// A shuffle-up/down may publish a second copy of a value which the barrier
// distributor also saves for the calling lane. Reuse that snapshot, not the
// original array: the consumer can update the latter during the exchange.
static bool reuseShiftSnapshot(memref::StoreOp store, memref::LoadOp peer,
                               scf::ForOp publish, scf::ForOp consume,
                               Value base, int64_t width) {
  auto read = store.getValue().getDefiningOp<memref::LoadOp>();
  if (!read || !base || read->getBlock() != publish.getBody() ||
      read.getIndices().size() != 1 ||
      read.getIndices()[0] != store.getIndices()[0] ||
      !privateLaneBuffer(read.getMemref()))
    return false;
  // The only intervening phase allowed is another lane-wise snapshot.
  auto save = dyn_cast<scf::ForOp>(consume->getPrevNode());
  if (!save || (save != publish && save->getPrevNode() != publish) ||
      save.getLowerBound() != publish.getLowerBound() ||
      save.getUpperBound() != publish.getUpperBound() ||
      save.getStep() != publish.getStep())
    return false;
  Value snapshot;
  for (Operation &op : save.getBody()->without_terminator()) {
    if (isa<arith::AddIOp, memref::LoadOp>(op))
      continue;
    auto copy = dyn_cast<memref::StoreOp>(op);
    if (!copy || copy.getMemref() == read.getMemref())
      return false;
    if (copy.getIndices().size() != 1 ||
        copy.getIndices()[0] != save.getInductionVar())
      continue;
    auto src = copy.getValue().getDefiningOp<memref::LoadOp>();
    if (!src || src.getMemref() != read.getMemref())
      continue;
    auto index = src.getIndices()[0].getDefiningOp<arith::AddIOp>();
    if (index && index.getLhs() == base &&
        index.getRhs() == save.getInductionVar())
      snapshot = copy.getMemref();
  }
  if (!snapshot || !privateLaneBuffer(snapshot) ||
      cast<MemRefType>(snapshot.getType()).getDimSize(0) != width)
    return false;
  unsigned writes = 0;
  for (auto *op : snapshot.getUsers()) {
    if (isa<memref::LoadOp>(op))
      continue;
    if (!isa<memref::StoreOp>(op) || op->getBlock() != save.getBody() ||
        ++writes > 1)
      return false;
  }
  if (save != publish && publish.getBody()->getOperations().size() != 4)
    return false;
  OpBuilder b(peer);
  auto local =
      b.create<arith::SubIOp>(peer.getLoc(), peer.getIndices()[0], base);
  peer->setOperand(0, snapshot);
  peer->setOperand(1, local);
  if (save == publish)
    store.erase();
  else
    publish.erase();
  return true;
}

// An XOR exchange can read the existing immutable lane snapshot directly.
// For multiple warps, prove the source and destination are in the same
// segment before replacing a block-wide index with a lane-local index.
static void foldWarpExchange(memref::StoreOp store) {
  auto publish = dyn_cast<scf::ForOp>(store->getParentOp());
  if (!publish || publish.getNumResults() ||
      !matchPattern(publish.getLowerBound(), m_Zero()) ||
      !matchPattern(publish.getStep(), m_One()))
    return;
  APInt n;
  if (!matchPattern(publish.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isPowerOf2() || n.getZExtValue() > 32)
    return;
  int64_t width = n.getZExtValue();
  Value scratch = store.getMemref();
  if (!privateLaneBuffer(scratch))
    return;
  memref::LoadOp peer;
  for (Operation *use : scratch.getUsers()) {
    if (use == store)
      continue;
    if (peer || !(peer = dyn_cast<memref::LoadOp>(use)))
      return;
  }
  if (!peer)
    return;
  auto consume = dyn_cast<scf::ForOp>(peer->getParentOp());
  if (!consume || consume == publish ||
      consume->getBlock() != publish->getBlock() ||
      !publish->isBeforeInBlock(consume) ||
      consume.getLowerBound() != publish.getLowerBound() ||
      consume.getUpperBound() != publish.getUpperBound() ||
      consume.getStep() != publish.getStep())
    return;
  auto address = peer.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
  if (!address || !address.getIn().getType().isInteger(32))
    return;
  Value base;
  Value dst = store.getIndices()[0];
  if (dst != publish.getInductionVar()) {
    auto add = dst.getDefiningOp<arith::AddIOp>();
    if (!add || add.getRhs() != publish.getInductionVar())
      return;
    base = add.getLhs();
    auto warp = dyn_cast<BlockArgument>(base);
    if (!warp)
      return;
    auto parent = dyn_cast<scf::ForOp>(warp.getOwner()->getParentOp());
    APInt step, upper;
    if (!parent || parent.getInductionVar() != base ||
        !matchPattern(parent.getLowerBound(), m_Zero()) ||
        !matchPattern(parent.getStep(), m_ConstantInt(&step)) ||
        step.getSExtValue() != width ||
        !matchPattern(parent.getUpperBound(), m_ConstantInt(&upper)) ||
        upper.getZExtValue() > INT32_MAX)
      return;
  }
  auto sameLane = [&](Value v) {
    auto cast = v.getDefiningOp<arith::IndexCastOp>();
    if (!cast)
      return false;
    if (!base)
      return cast.getIn() == consume.getInductionVar();
    auto add = cast.getIn().getDefiningOp<arith::AddIOp>();
    return add && add.getLhs() == base &&
           add.getRhs() == consume.getInductionVar();
  };

  auto shift = address.getIn().getDefiningOp<arith::SelectOp>();
  if (shift) {
    auto tag = shift->getAttrOfType<IntegerAttr>("cvmcc.shift_width");
    if (!tag || tag.getInt() != width || !sameLane(shift.getFalseValue()) ||
        reuseShiftSnapshot(store, peer, publish, consume, base, width))
      return;
  }

  // Only pure conversion chains are safe to move to a broadcast source.
  Value value = store.getValue();
  SmallVector<Operation *> conversions;
  while (
      isa_and_nonnull<arith::ExtFOp, arith::TruncFOp>(value.getDefiningOp())) {
    conversions.push_back(value.getDefiningOp());
    value = value.getDefiningOp()->getOperand(0);
  }
  auto read = value.getDefiningOp<memref::LoadOp>();
  if (!read || read->getBlock() != publish.getBody() ||
      !privateLaneBuffer(read.getMemref()) ||
      read.getIndices()[0] != publish.getInductionVar() ||
      cast<MemRefType>(read.getMemref().getType()).getDimSize(0) != width ||
      publish.getBody()->getOperations().size() !=
          3 + unsigned(bool(base)) + conversions.size())
    return;
  Value source = read.getMemref();
  for (Operation *user : source.getUsers()) {
    if (isa<memref::LoadOp>(user))
      continue;
    if (!isa<memref::StoreOp>(user))
      return;
    auto *phase = publish->getBlock()->findAncestorOpInBlock(*user);
    if (phase && !phase->isBeforeInBlock(publish) &&
        !consume->isBeforeInBlock(phase))
      return;
  }
  OpBuilder b(peer);
  auto loc = peer.getLoc();
  auto x = address.getIn().getDefiningOp<arith::XOrIOp>();
  if (x || shift) {
    if (!conversions.empty())
      return;
    if (x) {
      auto tag = x->getAttrOfType<IntegerAttr>("cvmcc.xor_width");
      if (!sameLane(x.getLhs()) || !tag || tag.getInt() != width)
        return;
    }
    Value lane = address;
    if (base)
      lane = b.create<arith::SubIOp>(loc, lane, base);
    peer->setOperand(0, source);
    peer->setOperand(1, lane);
    peer->setAttr(x ? "cvmcc.local_xor" : "cvmcc.local_shift", b.getUnitAttr());
  } else {
    // Broadcast: (thread & -width) | (uniform_src & (width-1)).
    Value local = address.getIn();
    if (base) {
      auto join = local.getDefiningOp<arith::OrIOp>();
      if (!join)
        return;
      auto high = join.getLhs().getDefiningOp<arith::AndIOp>();
      APInt mask;
      if (!high || !sameLane(high.getLhs()) ||
          !matchPattern(high.getRhs(), m_ConstantInt(&mask)) ||
          mask.getSExtValue() != -width)
        return;
      local = join.getRhs();
    }
    auto low = local.getDefiningOp<arith::AndIOp>();
    APInt mask;
    if (!low || !consume.isDefinedOutsideOfLoop(local) ||
        !matchPattern(low.getRhs(), m_ConstantInt(&mask)) ||
        mask.getSExtValue() != width - 1)
      return;
    b.setInsertionPoint(consume);
    Value idx = b.create<arith::IndexCastOp>(loc, b.getIndexType(), local);
    Value result = b.create<memref::LoadOp>(loc, source, ValueRange{idx});
    for (auto *op : llvm::reverse(conversions)) {
      IRMapping map;
      map.map(op->getOperand(0), result);
      result = b.clone(*op, map)->getResult(0);
    }
    peer.replaceAllUsesWith(result);
    peer.erase();
  }
  publish.erase();
}

// In a butterfly, lane data varies but the distance is often initialized
// to a constant and shifted identically by every lane. Keep one distance
// per logical warp. Never infer uniformity from the loop test alone.
static void hoistWarpDistance(scf::WhileOp loop) {
  Block &before = loop.getBefore().front(), &after = loop.getAfter().front();
  if (loop.getNumOperands() || loop.getNumResults() ||
      after.getOperations().size() < 2 || before.getOperations().size() != 3)
    return;
  auto test = dyn_cast<scf::ForOp>(before.front());
  auto work = dyn_cast<scf::ForOp>(after.getTerminator()->getPrevNode());
  if (!test || !work || !matchPattern(test.getLowerBound(), m_Zero()) ||
      !matchPattern(test.getStep(), m_One()))
    return;
  auto current = dyn_cast<memref::LoadOp>(test.getBody()->front());
  if (!current || !current.getType().isInteger(32) ||
      !privateLaneBuffer(current.getMemref()))
    return;
  // Independent phases may intervene between initialization and the
  // scan. Identify the unique dominating writer by its private array.
  scf::ForOp init;
  memref::StoreOp first, next, save;
  for (Operation *op : current.getMemref().getUsers()) {
    if (op == current)
      continue;
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!store)
      return;
    if (op->getBlock() == work.getBody() && !next) {
      next = store;
      continue;
    }
    init = dyn_cast<scf::ForOp>(op->getParentOp());
    if (first || !init || init->getBlock() != loop->getBlock() ||
        !init->isBeforeInBlock(loop))
      return;
    first = store;
  }
  if (!init)
    return;
  APInt n;
  if (!matchPattern(init.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isPowerOf2() || n.getZExtValue() > 32)
    return;
  for (auto phase : {init, test, work})
    if (phase.getNumResults() ||
        phase.getLowerBound() != init.getLowerBound() ||
        phase.getUpperBound() != init.getUpperBound() ||
        phase.getStep() != init.getStep())
      return;

  if (!first || !next || first.getIndices()[0] != init.getInductionVar() ||
      current.getIndices()[0] != test.getInductionVar() ||
      next.getIndices()[0] != work.getInductionVar())
    return;
  arith::DivSIOp start;
  if (!init.isDefinedOutsideOfLoop(first.getValue())) {
    start = first.getValue().getDefiningOp<arith::DivSIOp>();
    APInt k;
    if (!start || start->getBlock() != init.getBody() ||
        !matchPattern(start.getRhs(), m_ConstantInt(&k)) ||
        !k.isStrictlyPositive() ||
        !init.isDefinedOutsideOfLoop(start.getRhs()) ||
        !init.isDefinedOutsideOfLoop(start.getLhs()) ||
        start.getLhs().getDefiningOp<emitc::VariableOp>())
      return;
  }
  for (auto *user : current->getUsers()) {
    if (auto store = dyn_cast<memref::StoreOp>(user)) {
      if (save || store->getBlock() != test.getBody() ||
          !privateLaneBuffer(store.getMemref()) ||
          store.getIndices()[0] != test.getInductionVar())
        return;
      save = store;
    }
  }
  if (!save)
    return;
  auto *step = next.getValue().getDefiningOp();
  if (!isa_and_nonnull<arith::ShRSIOp, arith::ShRUIOp, arith::ShLIOp,
                       arith::DivSIOp>(step) ||
      step->getBlock() != work.getBody() ||
      !loop.isDefinedOutsideOfLoop(step->getOperand(1)))
    return;
  auto distance = step->getOperand(0).getDefiningOp<memref::LoadOp>();
  if (!distance || distance.getMemref() != save.getMemref() ||
      distance->getBlock() != work.getBody() ||
      distance.getIndices()[0] != work.getInductionVar() ||
      llvm::range_size(save.getMemref().getUses()) != 2)
    return;
  bool exchange = false;
  for (Operation &op : work.getBody()->without_terminator())
    exchange |=
        op.hasAttr("cvmcc.xor_width") || op.hasAttr("cvmcc.shift_width");
  if (!exchange)
    return;
  // Both arrays are private, with no observers beyond this recurrence.
  if (start)
    start->moveBefore(init);
  auto zero = init.getLowerBound();
  first->setOperand(2, zero);
  first->moveBefore(loop);
  current->setOperand(1, zero);
  current->moveBefore(test);
  current->setAttr("cvmcc.uniform_distance", UnitAttr::get(loop.getContext()));
  save->setOperand(2, zero);
  save->moveBefore(test);
  distance->setOperand(1, zero);
  distance->moveBefore(work);
  step->moveBefore(work);
  next->setOperand(2, zero);
  next->moveAfter(work);
}

// Recognize the descending XOR reduction or ascending inclusive scan after
// distance hoisting. The exchange folder has already proved alignment and
// segment isolation. Form the same balanced tree as lane zero, then broadcast
// its root. Only commutative addition qualifies; ordered compare/select with
// ties does not.
static void foldWarpSum(scf::WhileOp loop) {
  auto &before = loop.getBefore().front();
  auto &after = loop.getAfter().front();
  if (before.getOperations().size() != 5 || after.getOperations().size() != 5 ||
      loop.getNumOperands() || loop.getNumResults())
    return;
  auto counter = dyn_cast<memref::LoadOp>(before.front());
  auto delta = dyn_cast<memref::LoadOp>(after.front());
  if (!counter || !delta || !counter->hasAttr("cvmcc.uniform_distance"))
    return;
  auto init = dyn_cast_or_null<memref::StoreOp>(loop->getPrevNode());
  auto test = dyn_cast<scf::ForOp>(counter->getNextNode()->getNextNode());
  auto work = dyn_cast<scf::ForOp>(delta->getNextNode()->getNextNode());
  auto shift = delta->getNextNode();
  bool scan = isa<arith::ShLIOp>(shift);
  APInt n, start;
  if (!init || init.getMemref() != counter.getMemref() || !test || !work ||
      (!scan && !isa<arith::ShRSIOp, arith::ShRUIOp>(shift)) ||
      !matchPattern(shift->getOperand(1), m_One()) ||
      !matchPattern(test.getUpperBound(), m_ConstantInt(&n)) ||
      !matchPattern(init.getValue(), m_ConstantInt(&start)) ||
      n.getZExtValue() < 2 ||
      start.getZExtValue() != (scan ? 1 : n.getZExtValue() / 2) ||
      test.getBody()->getOperations().size() != 6)
    return;
  auto input = dyn_cast<memref::LoadOp>(test.getBody()->front());
  auto copy =
      dyn_cast<memref::StoreOp>(test.getBody()->getTerminator()->getPrevNode());
  auto flag = dyn_cast<memref::LoadOp>(test->getNextNode());
  if (!input || !copy || !flag || !privateLaneBuffer(input.getMemref()) ||
      !privateLaneBuffer(flag.getMemref(), 0) ||
      !privateLaneBuffer(copy.getMemref()) ||
      llvm::range_size(flag.getMemref().getUses()) != 2 ||
      !flag.getIndices().empty() ||
      cast<scf::ConditionOp>(before.back()).getCondition() != flag ||
      input.getIndices()[0] != test.getInductionVar() ||
      copy.getIndices()[0] != test.getInductionVar() ||
      copy.getValue() != input || copy.getMemref() == input.getMemref())
    return;
  auto cmp = dyn_cast<arith::CmpIOp>(input->getNextNode());
  auto lane = dyn_cast<arith::CmpIOp>(copy->getPrevNode()->getPrevNode());
  auto guard = dyn_cast<emitc::IfOp>(copy->getPrevNode());
  APInt bound;
  if (!cmp || !lane || !guard ||
      cmp.getPredicate() !=
          (scan ? arith::CmpIPredicate::slt : arith::CmpIPredicate::sgt) ||
      cmp.getLhs() != counter ||
      !matchPattern(cmp.getRhs(), m_ConstantInt(&bound)) ||
      bound.getZExtValue() != (scan ? n.getZExtValue() : 0) ||
      lane.getPredicate() != arith::CmpIPredicate::eq ||
      lane.getLhs() != test.getInductionVar() ||
      !matchPattern(lane.getRhs(), m_Zero()) || guard->getOperand(0) != lane ||
      !guard.getElseRegion().empty() ||
      guard.getThenRegion().front().getOperations().size() != 2)
    return;
  auto set = dyn_cast<memref::StoreOp>(guard.getThenRegion().front().front());
  if (!set || set.getMemref() != flag.getMemref() ||
      !set.getIndices().empty() || set.getValue() != cmp)
    return;
  auto result =
      dyn_cast<memref::StoreOp>(work.getBody()->getTerminator()->getPrevNode());
  if (!result || result.getMemref() != input.getMemref() ||
      result.getIndices()[0] != work.getInductionVar())
    return;
  emitc::IfOp branch;
  emitc::VariableOp temp;
  auto add = result.getValue().getDefiningOp<emitc::AddOp>();
  if (scan) {
    temp = result.getValue().getDefiningOp<emitc::VariableOp>();
    branch = dyn_cast<emitc::IfOp>(result->getPrevNode());
    if (!temp || !branch || temp->getNextNode() != branch ||
        branch.getElseRegion().empty() ||
        branch.getThenRegion().front().getOperations().size() != 3 ||
        branch.getElseRegion().front().getOperations().size() != 2)
      return;
    auto &yes = branch.getThenRegion().front();
    add = dyn_cast<emitc::AddOp>(yes.front());
    auto update = dyn_cast<emitc::AssignOp>(yes.front().getNextNode());
    auto keep =
        dyn_cast<emitc::AssignOp>(branch.getElseRegion().front().front());
    if (!add || !update || !keep || update.getVar() != temp ||
        keep.getVar() != temp || update.getValue() != add ||
        keep.getValue() != add->getOperand(0))
      return;
  }
  if (!add || !add.getType().isF32())
    return;
  auto self = add->getOperand(0).getDefiningOp<memref::LoadOp>();
  auto peer = add->getOperand(1).getDefiningOp<memref::LoadOp>();
  if (!self || !peer || self.getMemref() != copy.getMemref() ||
      peer.getMemref() != copy.getMemref() ||
      self.getIndices()[0] != work.getInductionVar() ||
      !peer->hasAttr(scan ? "cvmcc.local_shift" : "cvmcc.local_xor"))
    return;
  Value idx = peer.getIndices()[0];
  if (auto sub = idx.getDefiningOp<arith::SubIOp>())
    idx = sub.getLhs();
  auto castIdx = idx.getDefiningOp<arith::IndexCastOp>();
  if (!castIdx)
    return;
  if (scan) {
    auto up = castIdx.getIn().getDefiningOp<arith::SelectOp>();
    if (!up || !up.getTrueValue().getDefiningOp<arith::SubIOp>())
      return;
    auto valid = up.getCondition().getDefiningOp<arith::CmpIOp>();
    auto active = branch->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!valid || !active ||
        active.getPredicate() != arith::CmpIPredicate::sge ||
        valid.getLhs() != active.getLhs() || valid.getRhs() != delta ||
        active.getRhs() != delta)
      return;
  } else {
    auto x = castIdx.getIn().getDefiningOp<arith::XOrIOp>();
    if (!x)
      return;
    auto safe = x.getRhs().getDefiningOp<arith::SelectOp>();
    if (!safe || safe.getTrueValue() != delta)
      return;
  }
  for (Operation &op : work.getBody()->without_terminator())
    if (&op != branch.getOperation() && &op != temp.getOperation() &&
        &op != result && &op != self && &op != peer && &op != add &&
        !isa<arith::IndexCastOp, arith::AddIOp, arith::SubIOp, arith::CmpIOp,
             arith::SelectOp, arith::AndIOp, arith::XOrIOp>(op))
      return;

  OpBuilder b(loop);
  auto loc = loop.getLoc();
  SmallVector<Value> values;
  for (unsigned i = 0; i < n.getZExtValue(); ++i) {
    auto idx = b.create<arith::ConstantIndexOp>(loc, i);
    values.push_back(
        b.create<memref::LoadOp>(loc, input.getMemref(), ValueRange{idx}));
  }
  if (scan) {
    // Descending lane order keeps the previous stage's lower lanes live.
    for (unsigned d = 1; d < values.size(); d *= 2)
      for (unsigned i = values.size(); i-- > d;)
        values[i] = b.create<emitc::AddOp>(loc, add.getType(), values[i],
                                           values[i - d]);
    for (unsigned i = 0; i < values.size(); ++i) {
      auto idx = b.create<arith::ConstantIndexOp>(loc, i);
      for (auto buf : {input.getMemref(), copy.getMemref()})
        b.create<memref::StoreOp>(loc, values[i], buf, ValueRange{idx});
    }
  } else {
    for (unsigned d = values.size() / 2; d; d /= 2)
      for (unsigned i = 0; i < d; ++i)
        values[i] = b.create<emitc::AddOp>(loc, add.getType(), values[i],
                                           values[i + d]);
    auto fill = b.create<scf::ForOp>(loc, test.getLowerBound(),
                                     test.getUpperBound(), test.getStep());
    b.setInsertionPointToStart(fill.getBody());
    for (auto buf : {input.getMemref(), copy.getMemref()})
      b.create<memref::StoreOp>(loc, values.front(), buf,
                                ValueRange{fill.getInductionVar()});
  }
  loop.erase();
  init.erase();
}

// A block reduction often runs all N lanes with a single unsigned
// lane < (K >> stage) guard. K bounds every active prefix, including
// the last stage. Narrow the loop instead of executing inactive lanes.
static void narrowReductionPrefix(scf::ForOp loop) {
  APInt n, k;
  if (loop.getNumResults() || loop.getBody()->getOperations().size() != 4 ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isStrictlyPositive() || n.getZExtValue() > INT32_MAX)
    return;
  auto lane = dyn_cast<arith::IndexCastOp>(loop.getBody()->front());
  auto cmp = dyn_cast<arith::CmpIOp>(loop.getBody()->front().getNextNode());
  auto guard =
      dyn_cast<emitc::IfOp>(loop.getBody()->getTerminator()->getPrevNode());
  if (!lane || !cmp || !guard || lane.getIn() != loop.getInductionVar() ||
      !lane.getType().isInteger(32) ||
      cmp.getPredicate() != arith::CmpIPredicate::ult || cmp.getLhs() != lane ||
      guard->getOperand(0) != cmp || !guard.getElseRegion().empty() ||
      !cmp->hasOneUse())
    return;
  auto shift = cmp.getRhs().getDefiningOp<arith::ShRUIOp>();
  if (!shift || !loop.isDefinedOutsideOfLoop(shift) ||
      !matchPattern(shift.getLhs(), m_ConstantInt(&k)) ||
      k.getZExtValue() > n.getZExtValue())
    return;
  OpBuilder b(loop);
  auto bound =
      b.create<arith::IndexCastOp>(loop.getLoc(), b.getIndexType(), shift);
  loop.getUpperBoundMutable().assign(bound);
  auto &body = guard.getThenRegion().front();
  while (&body.front() != body.getTerminator())
    body.front().moveBefore(guard);
  guard.erase();
  cmp.erase();
}

// Flatten short-circuit tie breaks into SSA. Only speculate comparisons
// and boolean selects, never loads, division or a user-visible assignment.
static void foldComparisonChoice(emitc::IfOp branch) {
  auto var = dyn_cast_or_null<emitc::VariableOp>(branch->getPrevNode());
  if (!var || !(var.getType().isInteger(1) || var.getType().isF32()) ||
      branch.getElseRegion().empty())
    return;
  SmallVector<emitc::AssignOp> stores;
  for (auto *r : {&branch.getThenRegion(), &branch.getElseRegion()}) {
    auto &block = r->front();
    auto store =
        dyn_cast_or_null<emitc::AssignOp>(block.getTerminator()->getPrevNode());
    if (!store || store.getVar() != var)
      return;
    for (auto &op : block.without_terminator())
      if (&op != store &&
          !isa<arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op))
        return;
    stores.push_back(store);
  }
  for (auto *user : var->getUsers()) {
    if (user == stores[0] || user == stores[1])
      continue;
    if (user->getBlock() != branch->getBlock() ||
        !branch->isBeforeInBlock(user) ||
        (!isa<arith::SelectOp, emitc::IfOp>(user) &&
         !(isa<emitc::AssignOp>(user) &&
           cast<emitc::AssignOp>(user).getVar() != var)))
      return;
  }
  for (auto store : stores)
    while (&store->getBlock()->front() != store.getOperation())
      store->getBlock()->front().moveBefore(branch);
  OpBuilder b(branch);
  auto selected =
      b.create<arith::SelectOp>(branch.getLoc(), branch->getOperand(0),
                                stores[0].getValue(), stores[1].getValue());
  branch.erase();
  var.replaceAllUsesWith(selected.getResult());
  var.erase();
}

// Barrier distribution may duplicate an entire scan just to carry a value
// around a cycle of private spills. A write-only test misses cyclic uses.
// Follow data edges through loop yields and local assignments. Stop at
// control flow, address computation, escaping storage or unknown consumers.
static bool deadSpill(Value root) {
  llvm::SmallDenseSet<Value, 16> seen;
  SmallVector<Value> work{root};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (auto &use : v.getUses()) {
      auto *op = use.getOwner();
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (use.getOperandNumber() == 1)
          continue;
        if (use.getOperandNumber() != 0 ||
            !privateLaneBuffer(store.getMemref()))
          return false;
        work.push_back(store.getMemref());
      } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (use.getOperandNumber() != 0)
          return false;
        work.push_back(load);
      } else if (auto assign = dyn_cast<emitc::AssignOp>(op)) {
        if (!assign.getVar().getDefiningOp<emitc::VariableOp>())
          return false;
        work.push_back(assign.getVar());
      } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (use.getOperandNumber() < 3)
          return false;
        auto i = use.getOperandNumber() - 3;
        work.push_back(loop.getRegionIterArgs()[i]);
        work.push_back(loop.getResult(i));
      } else if (isa<scf::YieldOp>(op)) {
        auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
        if (!loop)
          return false;
        auto i = use.getOperandNumber();
        work.push_back(loop.getRegionIterArgs()[i]);
        work.push_back(loop.getResult(i));
      } else if (isa<arith::SelectOp, arith::IndexCastOp, arith::AddIOp,
                     arith::SubIOp>(op)) {
        work.push_back(op->getResult(0));
      } else
        return false;
    }
  }
  return true;
}

static void removeDeadScans(Operation *root) {
  SmallVector<memref::StoreOp> dead;
  llvm::SmallDenseSet<Value, 16> visited;
  root->walk([&](memref::StoreOp store) {
    Value dest = store.getMemref();
    if (!privateLaneBuffer(dest) || !visited.insert(dest).second ||
        !deadSpill(dest))
      return;
    for (auto *user : dest.getUsers())
      if (auto write = dyn_cast<memref::StoreOp>(user))
        dead.push_back(write);
  });
  for (auto store : dead)
    store.erase();
  // EmitC assignments prevent ordinary DCE even if their temporary
  // cannot be observed outside the loop.
  root->walk([](scf::ForOp loop) {
    if (!loop.getNumResults() || !loop->use_empty())
      return;
    auto status = loop.getBody()->walk([&](Operation *op) {
      if (auto assign = dyn_cast<emitc::AssignOp>(op)) {
        auto var = assign.getVar().getDefiningOp<emitc::VariableOp>();
        if (var && loop->isAncestor(var))
          return WalkResult::advance();
      } else if (isa<emitc::IfOp, emitc::VariableOp, emitc::YieldOp,
                     scf::YieldOp, memref::LoadOp>(op) ||
                 (op->getNumRegions() == 0 && isMemoryEffectFree(op)))
        return WalkResult::advance();
      return WalkResult::interrupt();
    });
    if (!status.wasInterrupted())
      loop.erase();
  });
}

// Cache the output of a pure lane map across iterations of a surrounding
// loop. Every access to the private matrix must be visible and every read
// must be of the current row. Invalidate on writes, including indirect
// writes, rather than assuming how many winners the algorithm updates.
static void cacheRowScan(scf::ForOp map) {
  auto outer = dyn_cast<scf::WhileOp>(map->getParentOp());
  APInt n;
  if (!outer || map->getBlock() != &outer.getAfter().front() ||
      map.getNumResults() || !matchPattern(map.getLowerBound(), m_Zero()) ||
      !matchPattern(map.getStep(), m_One()) ||
      !matchPattern(map.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isPowerOf2() || n.getZExtValue() < 8 || n.getZExtValue() > 32 ||
      !outer.isDefinedOutsideOfLoop(map.getUpperBound()) ||
      !outer.isDefinedOutsideOfLoop(map.getLowerBound()) ||
      !outer.isDefinedOutsideOfLoop(map.getStep()))
    return;
  Value row = map.getInductionVar(), matrix;
  SmallVector<memref::StoreOp> stores, writes;
  bool nested = false;
  auto result = map.getBody()->walk([&](Operation *op) {
    if (isa<UnrealizedConversionCastOp>(op) && op->use_empty())
      return WalkResult::advance();
    for (auto v : op->getOperands()) {
      if (!map.isDefinedOutsideOfLoop(v))
        continue;
      if (!outer.isDefinedOutsideOfLoop(v) ||
          v.getDefiningOp<emitc::VariableOp>())
        return WalkResult::interrupt();
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (!privateLaneBuffer(load.getMemref(), 2) ||
          load.getIndices()[0] != row ||
          (matrix && matrix != load.getMemref()) ||
          cast<MemRefType>(load.getMemref().getType()).getDimSize(0) !=
              n.getSExtValue())
        return WalkResult::interrupt();
      matrix = load.getMemref();
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (op->getBlock() != map.getBody() ||
          !privateLaneBuffer(store.getMemref()) ||
          store.getIndices()[0] != row ||
          !(store.getValue().getType().isInteger(32) ||
            store.getValue().getType().isF32()) ||
          cast<MemRefType>(store.getMemref().getType()).getDimSize(0) !=
              n.getSExtValue())
        return WalkResult::interrupt();
      stores.push_back(store);
    } else if (auto var = dyn_cast<emitc::AssignOp>(op)) {
      if (!var.getVar().getDefiningOp<emitc::VariableOp>() ||
          map.isDefinedOutsideOfLoop(var.getVar()))
        return WalkResult::interrupt();
    } else if (auto scan = dyn_cast<scf::ForOp>(op)) {
      nested |= scan.getNumResults() > 0;
    } else if (!isa<arith::IndexCastOp, arith::RemSIOp, arith::MulIOp,
                    arith::CmpIOp, arith::CmpFOp, arith::SelectOp, emitc::AddOp,
                    emitc::VariableOp, scf::YieldOp, emitc::YieldOp,
                    emitc::IfOp>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (result.wasInterrupted() || !nested || !matrix || stores.empty() ||
      stores.size() > 2)
    return;
  for (auto *user : matrix.getUsers()) {
    if (isa<memref::LoadOp>(user))
      continue;
    auto w = dyn_cast<memref::StoreOp>(user);
    if (!w || w.getMemref() != matrix)
      return;
    if (outer->isAncestor(user))
      writes.push_back(w);
  }
  if (writes.empty())
    return;
  OpBuilder b(outer);
  auto loc = map.getLoc();
  auto cloneBuffer = [&](Value v) {
    auto *castOp = v.getDefiningOp();
    IRMapping remap;
    b.clone(*castOp->getOperand(0).getDefiningOp(), remap);
    return b.clone(*castOp, remap)->getResult(0);
  };
  SmallVector<Value> cache;
  Value dirty;
  for (auto store : stores)
    if (store.getValue().getType().isInteger(32))
      dirty = store.getMemref();
  if (!dirty)
    return;
  dirty = cloneBuffer(dirty);
  for (auto store : stores)
    cache.push_back(cloneBuffer(store.getMemref()));
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 32),
        zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
  auto init = b.create<scf::ForOp>(loc, map.getLowerBound(),
                                   map.getUpperBound(), map.getStep());
  b.setInsertionPointToStart(init.getBody());
  b.create<memref::StoreOp>(loc, one, dirty,
                            ValueRange{init.getInductionVar()});
  b.setInsertionPointToStart(map.getBody());
  auto check = b.create<memref::LoadOp>(loc, dirty, ValueRange{row});
  auto cond =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, check, zero);
  auto guard = b.create<emitc::IfOp>(loc, cond, false);
  emitc::IfOp::ensureTerminator(guard.getThenRegion(), b, loc);
  auto *end = guard.getThenRegion().front().getTerminator();
  auto *yield = map.getBody()->getTerminator();
  while (guard->getNextNode() != yield)
    guard->getNextNode()->moveBefore(end);
  b.setInsertionPoint(end);
  b.create<memref::StoreOp>(loc, zero, dirty, ValueRange{row});
  b.setInsertionPoint(yield);
  for (auto [store, buf] : llvm::zip(stores, cache)) {
    Value output = store.getMemref();
    store->setOperand(1, buf);
    auto reuse = b.create<memref::LoadOp>(loc, buf, ValueRange{row});
    b.create<memref::StoreOp>(loc, reuse, output, ValueRange{row});
  }
  for (auto store : writes) {
    b.setInsertionPoint(store);
    b.create<memref::StoreOp>(loc, one, dirty,
                              ValueRange{store.getIndices()[0]});
  }
}

// A fixed-capacity lane scan often forwards every accumulator unchanged
// past a runtime length. Drop the inactive suffix, including its branches.
static void trimGuardedScan(scf::ForOp loop) {
  APInt lo, hi;
  if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lo)) ||
      lo.isNegative() ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&hi)) ||
      !hi.isStrictlyPositive() || hi.getZExtValue() > INT32_MAX ||
      !matchPattern(loop.getStep(), m_One()))
    return;
  auto &body = *loop.getBody();
  auto guard =
      dyn_cast_or_null<emitc::IfOp>(body.getTerminator()->getPrevNode());
  if (!guard || body.getOperations().size() != 4 + loop.getNumResults())
    return;
  auto lane = dyn_cast<arith::IndexCastOp>(body.front());
  auto cmp = dyn_cast<arith::CmpIOp>(body.front().getNextNode());
  if (!lane || !cmp || lane.getIn() != loop.getInductionVar() ||
      !lane.getType().isInteger(32) ||
      cmp.getPredicate() != arith::CmpIPredicate::slt || cmp.getLhs() != lane ||
      guard->getOperand(0) != cmp || !cmp->hasOneUse() ||
      !loop.isDefinedOutsideOfLoop(cmp.getRhs()) ||
      cmp.getRhs().getDefiningOp<emitc::VariableOp>())
    return;
  if (guard.getElseRegion().empty()) {
    if (loop.getNumResults())
      return;
  } else {
    auto &other = guard.getElseRegion().front();
    if (other.getOperations().size() != loop.getNumResults() + 1)
      return;
    auto *decl = cmp->getNextNode();
    for (auto [op, init, out] :
         llvm::zip(other.without_terminator(), loop.getRegionIterArgs(),
                   body.getTerminator()->getOperands())) {
      auto store = dyn_cast<emitc::AssignOp>(op);
      if (!store || !isa<emitc::VariableOp>(decl) ||
          decl->getResult(0) != out || store.getVar() != out ||
          store.getValue() != init)
        return;
      decl = decl->getNextNode();
    }
  }
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  Value length =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), cmp.getRhs());
  Value less = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, length,
                                       loop.getUpperBound());
  Value end =
      b.create<arith::SelectOp>(loc, less, length, loop.getUpperBound());
  Value positive = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, end,
                                           loop.getLowerBound());
  loop.getUpperBoundMutable().assign(
      b.create<arith::SelectOp>(loc, positive, end, loop.getLowerBound()));
  auto &active = guard.getThenRegion().front();
  while (&active.front() != active.getTerminator())
    active.front().moveBefore(guard);
  guard.erase();
  cmp.erase();
}

static void optimizeLaneSelection(scf::ForOp loop) {
  bool exchange = false;
  for (auto &op : loop.getBody()->without_terminator())
    exchange |=
        op.hasAttr("cvmcc.xor_width") || op.hasAttr("cvmcc.shift_width");
  auto old = loop.getUpperBound();
  narrowReductionPrefix(loop);
  if (exchange || old != loop.getUpperBound())
    loop.walk(foldComparisonChoice);
}

// Recover counted maps whose bound lives in a layout descriptor. The
// affine tile contract separates integer metadata from floating outputs.
// Split one invariant optional input before LICM so an absent input is
// never dereferenced, including for empty rows.
static void recoverAffineMap(scf::WhileOp loop) {
  auto &test = loop.getBefore().front(), &body = loop.getAfter().front();
  if (loop.getNumOperands() != 1 || loop.getNumResults() != 1 ||
      !loop->use_empty() || !loop.getOperand(0).getType().isInteger(64) ||
      !matchPattern(loop.getOperand(0), m_Zero()) ||
      test.getOperations().size() != 3)
    return;
  auto bound = dyn_cast<LLVM::LoadOp>(test.front());
  auto cmp = dyn_cast<arith::CmpIOp>(test.front().getNextNode());
  auto cond = cast<scf::ConditionOp>(test.back());
  auto yield = cast<scf::YieldOp>(body.back());
  auto inc = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!bound || bound.getVolatile_() ||
      bound.getOrdering() != LLVM::AtomicOrdering::not_atomic || !cmp ||
      cmp.getPredicate() != arith::CmpIPredicate::ult ||
      cmp.getLhs() != test.getArgument(0) ||
      cmp.getRhs() != bound.getResult() || cond.getCondition() != cmp ||
      cond.getArgs()[0] != test.getArgument(0) || !inc ||
      inc.getLhs() != body.getArgument(0) ||
      !matchPattern(inc.getRhs(), m_One()) || !inc->hasOneUse())
    return;
  emitc::IfOp choice;
  emitc::VariableOp temp;
  memref::StoreOp store;
  for (auto &op : body.without_terminator()) {
    if (auto br = dyn_cast<emitc::IfOp>(op)) {
      if (choice || !loop.isDefinedOutsideOfLoop(br->getOperand(0)) ||
          br.getElseRegion().empty())
        return;
      choice = br;
    } else if (auto v = dyn_cast<emitc::VariableOp>(op)) {
      if (temp)
        return;
      temp = v;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (store || !isa<FloatType>(st.getValue().getType()) ||
          !loop.isDefinedOutsideOfLoop(st.getMemRef()))
        return;
      store = st;
    }
  }
  if (!temp || !choice || !store || temp->getNextNode() != choice ||
      !temp.getType().isF32())
    return;
  for (auto *user : temp->getUsers())
    if (!isa<emitc::AssignOp>(user) &&
        (user->getBlock() != &body || !choice->isBeforeInBlock(user)))
      return;
  for (auto &r : choice->getRegions()) {
    auto set =
        dyn_cast_or_null<emitc::AssignOp>(r.front().back().getPrevNode());
    if (!set || set.getVar() != temp)
      return;
  }
  // Only descriptor loads can be invariant. Leave floating data reads
  // inside the map for the affine access matcher.
  auto valid = [&](Operation &op) {
    if (auto ld = dyn_cast<LLVM::LoadOp>(op))
      return !ld.getVolatile_() &&
             ld.getOrdering() == LLVM::AtomicOrdering::not_atomic &&
             isa<IntegerType, MemRefType>(ld.getType());
    if (auto a = dyn_cast<emitc::AssignOp>(op))
      return a->getParentOp() == choice &&
             a->getNextNode() == a->getBlock()->getTerminator();
    return &op == temp || &op == choice || &op == store ||
           isa<LLVM::GEPOp, UnrealizedConversionCastOp, arith::IndexCastOp,
               arith::AddIOp, arith::MulIOp, arith::ExtFOp, arith::TruncFOp,
               memref::LoadOp, emitc::AddOp, emitc::MulOp, emitc::SubOp>(op);
  };
  for (auto &op : body.without_terminator())
    if (!valid(op))
      return;
  for (auto &r : choice->getRegions())
    for (auto &op : r.front().without_terminator())
      if (!valid(op))
        return;
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  auto end = b.clone(*bound)->getResult(0);
  auto nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, end,
                                          loop.getOperand(0));
  auto outer = b.create<emitc::IfOp>(loc, nonempty, false);
  emitc::IfOp::ensureTerminator(outer.getThenRegion(), b, loc);
  b.setInsertionPointToStart(&outer.getThenRegion().front());
  auto n = b.create<arith::IndexCastOp>(loc, b.getIndexType(), end);
  auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto one = b.create<arith::ConstantIndexOp>(loc, 1);
  auto split = b.create<emitc::IfOp>(loc, choice->getOperand(0), true);
  for (unsigned arm = 0; arm < 2; ++arm) {
    emitc::IfOp::ensureTerminator(split->getRegion(arm), b, loc);
    b.setInsertionPointToStart(&split->getRegion(arm).front());
    auto map = b.create<scf::ForOp>(loc, zero, n, one);
    map->setAttr("cvmcc.descriptor_map", b.getUnitAttr());
    b.setInsertionPointToStart(map.getBody());
    IRMapping remap;
    remap.map(body.getArgument(0),
              b.create<arith::IndexCastOp>(loc, b.getI64Type(),
                                           map.getInductionVar()));
    auto copy = [&](Operation &op) {
      if (auto a = dyn_cast<emitc::AssignOp>(op)) {
        remap.map(temp.getResult(), remap.lookupOrDefault(a.getValue()));
        return;
      }
      OpBuilder::InsertionGuard guard(b);
      if (&op != store &&
          llvm::all_of(op.getOperands(),
                       [&](Value v) {
                         return map.isDefinedOutsideOfLoop(
                             remap.lookupOrDefault(v));
                       }) &&
          !(isa<memref::LoadOp>(op) &&
            isa<FloatType>(op.getResult(0).getType())))
        b.setInsertionPoint(map);
      b.clone(op, remap);
    };
    for (auto &op : body.without_terminator()) {
      if (&op == temp || &op == inc)
        continue;
      if (&op == choice) {
        for (auto &nested : choice->getRegion(arm).front().without_terminator())
          copy(nested);
      } else
        copy(op);
    }
  }
  loop.erase();
}

// Layout decoding consumes both the quotient and remainder. Keep the
// original signedness and compute the remainder from the single quotient.
static void shareIndexDivision(Operation *op) {
  if (!isa<arith::RemUIOp, arith::RemSIOp>(op) ||
      !op->getResult(0).getType().isInteger(64))
    return;
  if (matchPattern(op->getOperand(1), m_Constant()))
    return;
  // Layout strides and offset arithmetic can separate the two operations.
  // The operands of a matching quotient already dominate the remainder.
  Operation *div = nullptr;
  for (Operation *user : op->getOperand(0).getUsers()) {
    if (user->getBlock() == op->getBlock() &&
        (isa<arith::RemUIOp>(op) ? isa<arith::DivUIOp>(user)
                                 : isa<arith::DivSIOp>(user)) &&
        user->getOperand(0) == op->getOperand(0) &&
        user->getOperand(1) == op->getOperand(1)) {
      div = user;
      break;
    }
  }
  if (!div)
    return;
  if (op->isBeforeInBlock(div))
    div->moveBefore(op);
  OpBuilder b(op);
  div->setAttr("cvmcc.index_div", b.getUnitAttr());
  auto product = b.create<arith::MulIOp>(op->getLoc(), div->getResult(0),
                                         op->getOperand(1));
  auto rem = b.create<arith::SubIOp>(op->getLoc(), op->getOperand(0), product);
  if (isa<arith::RemUIOp>(op)) {
    product->setAttr("cvmcc.unsigned_index", b.getUnitAttr());
    rem->setAttr("cvmcc.unsigned_index", b.getUnitAttr());
  }
  op->getResult(0).replaceAllUsesWith(rem);
  op->erase();
}

// After lane distribution, several scalar products can update the same
// private array element between two loads. Only the last store is live.
// A region or a read from any index of the array ends the proof.
static void dropIntermediateStores(scf::ForOp loop) {
  DenseMap<Value, memref::StoreOp> pending;
  SmallVector<memref::StoreOp> dead;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions()) {
      pending.clear();
      continue;
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      pending.erase(load.getMemRef());
      continue;
    }
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!store || !store.getValue().getType().isF32())
      continue;
    Value buffer = store.getMemRef();
    if (!privateLaneBuffer(buffer, 2) ||
        !llvm::all_of(buffer.getUsers(), [](Operation *u) {
          return isa<memref::LoadOp, memref::StoreOp>(u);
        }))
      continue;
    auto previous = pending.lookup(buffer);
    if (previous && llvm::equal(previous.getIndices(), store.getIndices()))
      dead.push_back(previous);
    pending[buffer] = store;
  }
  for (auto store : dead)
    store.erase();
}

// Unroll only short fixed stages, allowing the backend to fold the XOR
// pair predicate and turn fixed private array offsets into registers.
static void specializeSmallStage(scf::ForOp loop) {
  APInt n;
  if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isPowerOf2() || n.getZExtValue() > 8 || n.getZExtValue() < 2)
    return;
  unsigned products = 0;
  bool exchange = false;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (isa<scf::ForOp, scf::WhileOp>(op))
      return;
    if (auto x = dyn_cast<arith::XOrIOp>(op)) {
      auto lane = x.getLhs().getDefiningOp<arith::IndexCastOp>();
      APInt d;
      if (lane && lane.getIn() == loop.getInductionVar() &&
          matchPattern(x.getRhs(), m_ConstantInt(&d)) && d.isPowerOf2() &&
          d.getZExtValue() < n.getZExtValue())
        exchange = true;
    }
    if (auto mul = dyn_cast<emitc::MulOp>(op))
      if (mul.getType().isF32())
        ++products;
  }
  if (exchange || (products >= 4 && n.getZExtValue() <= 2))
    loop->setAttr("cvmcc.unroll_stage", UnitAttr::get(loop.getContext()));
}

// Barrier distribution spills a loop counter into two arrays (current and
// next). If all lanes start equal and apply the same integer recurrence,
// only lane zero needs to run the control phases. Keep the work phase intact.
static void compressUniformCounter(scf::WhileOp loop) {
  auto init = dyn_cast_or_null<scf::ForOp>(loop->getPrevNode());
  Block &before = loop.getBefore().front(), &after = loop.getAfter().front();
  if (!init || loop.getNumResults() || loop.getNumOperands() ||
      before.getOperations().size() != 3 || after.getOperations().size() != 3)
    return;
  auto test = dyn_cast<scf::ForOp>(before.front());
  auto work = dyn_cast<scf::ForOp>(after.front());
  auto update = dyn_cast<scf::ForOp>(after.front().getNextNode());
  APInt n;
  if (!matchPattern(init.getLowerBound(), m_Zero()) ||
      !matchPattern(init.getStep(), m_One()) ||
      !matchPattern(init.getUpperBound(), m_ConstantInt(&n)) ||
      !n.isStrictlyPositive())
    return;
  for (auto phase : {init, test, work, update})
    if (!phase || phase.getNumResults() ||
        phase.getLowerBound() != init.getLowerBound() ||
        phase.getUpperBound() != init.getUpperBound() ||
        phase.getStep() != init.getStep())
      return;
  if (init.getBody()->getOperations().size() != 2 ||
      update.getBody()->getOperations().size() != 4 ||
      test.getBody()->getOperations().size() != 6)
    return;
  auto first = dyn_cast<memref::StoreOp>(init.getBody()->front());
  auto current = dyn_cast<memref::LoadOp>(test.getBody()->front());
  auto saved =
      dyn_cast<memref::StoreOp>(test.getBody()->getTerminator()->getPrevNode());
  auto old = dyn_cast<memref::LoadOp>(update.getBody()->front());
  auto next = dyn_cast<memref::StoreOp>(
      update.getBody()->getTerminator()->getPrevNode());
  if (!first || !current || !saved || !old || !next ||
      first.getMemref() != current.getMemref() ||
      next.getMemref() != current.getMemref() ||
      saved.getMemref() != old.getMemref() || saved.getValue() != current ||
      !init.isDefinedOutsideOfLoop(first.getValue()))
    return;
  auto privateArray = [](Value v) {
    auto c = v.getDefiningOp<UnrealizedConversionCastOp>();
    return c && c->getNumOperands() == 1 && c->getNumResults() == 1 &&
           c->getOperand(0).hasOneUse() &&
           c->getOperand(0).getDefiningOp<npu::AllocaOp>();
  };
  if (!privateArray(current.getMemref()) || !privateArray(old.getMemref()) ||
      current.getMemref() == old.getMemref())
    return;
  Operation *step = old->getNextNode();
  if (!isa<arith::DivUIOp, arith::ShRUIOp, arith::ShLIOp, arith::AddIOp,
           arith::MulIOp, arith::SubIOp>(step) ||
      step->getOperand(0) != old ||
      !loop.isDefinedOutsideOfLoop(step->getOperand(1)) ||
      next.getValue() != step->getResult(0))
    return;
  auto lane = dyn_cast<arith::CmpIOp>(current->getNextNode()->getNextNode());
  auto guard = dyn_cast<emitc::IfOp>(saved->getPrevNode());
  if (!isa<arith::CmpIOp>(current->getNextNode()) || !lane || !guard ||
      lane.getPredicate() != arith::CmpIPredicate::eq ||
      lane.getLhs() != test.getInductionVar() ||
      !matchPattern(lane.getRhs(), m_Zero()) || guard->getOperand(0) != lane ||
      !guard.getElseRegion().empty())
    return;
  SmallVector<memref::LoadOp> users;
  for (Value array : {current.getMemref(), old.getMemref()}) {
    for (Operation *op : array.getUsers()) {
      auto forOp = dyn_cast<scf::ForOp>(op->getParentOp());
      if (!forOp)
        return;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (load.getIndices().size() != 1 ||
            load.getIndices()[0] != forOp.getInductionVar())
          return;
        if (op != current && op != old) {
          if (forOp != work || array != old.getMemref())
            return;
          users.push_back(load);
        }
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if ((op != first && op != saved && op != next) ||
            store.getIndices().size() != 1 ||
            store.getIndices()[0] != forOp.getInductionVar())
          return;
      } else {
        return;
      }
    }
  }
  for (auto read : users)
    read->setOperand(1, init.getLowerBound());
  for (auto phase : {init, test, update})
    phase->setOperand(1, init.getStep());
  // A tree reduction often guards its entire work phase with lane < step.
  // Hoist the now uniform bound and retain the original guard in the loop.
  auto guardWork =
      dyn_cast<emitc::IfOp>(work.getBody()->getTerminator()->getPrevNode());
  if (!guardWork || !guardWork.getElseRegion().empty() || users.size() != 1 ||
      work.getBody()->getOperations().size() != 5 ||
      n.getZExtValue() > INT32_MAX)
    return;
  auto cmp = guardWork->getOperand(0).getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
      cmp.getRhs() != users[0] || !cmp.getLhs().getType().isInteger(32))
    return;
  auto laneId = cmp.getLhs().getDefiningOp<arith::IndexCastOp>();
  if (!laneId || laneId.getIn() != work.getInductionVar() ||
      laneId->getBlock() != work.getBody() || cmp->getBlock() != work.getBody())
    return;
  users[0]->moveBefore(work);
  OpBuilder builder(work);
  auto loc = work.getLoc();
  Value limit =
      builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), users[0]);
  Value smaller = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                limit, work.getUpperBound());
  work->setOperand(1, builder.create<arith::SelectOp>(loc, smaller, limit,
                                                      work.getUpperBound()));
}

// Barrier distribution creates private arrays even for a struct of uniform
// launch parameters. Follow field accesses and an optional by-value copy.
// A different lane loop may read only a complete, invariant initialization.
static void forwardLaneRecord(Value buffer, scf::ForOp init,
                              memref::StoreOp copy = {}) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type || !privateLaneBuffer(buffer, 2) || type.getDimSize(1) != 1)
    return;
  // A same-block copy can also appear inside a conditional. It needs
  // identical lane indices, but no assumptions about the surrounding loop.
  bool fullRange = init && matchPattern(init.getLowerBound(), m_Zero()) &&
                   matchPattern(init.getStep(), m_One()) &&
                   (!copy || copy.getIndices()[0] == init.getInductionVar());
  if (!copy && !fullRange)
    return;
  Block *home = copy ? copy->getBlock() : init.getBody();
  Value origin = copy ? copy.getIndices()[0] : init.getInductionVar();
  auto record = dyn_cast<LLVM::LLVMStructType>(type.getElementType());
  if (!record || record.isOpaque())
    return;
  memref::LoadOp read;
  if (copy) {
    read = copy.getValue().getDefiningOp<memref::LoadOp>();
    if (!read || !read->hasOneUse() || read->getBlock() != copy->getBlock() ||
        read.getMemref() == buffer || read.getMemref().getType() != type ||
        !llvm::equal(read.getIndices(), copy.getIndices()) ||
        !matchPattern(copy.getIndices()[1], m_Zero()))
      return;
  }
  SmallVector<Value> fields(record.getBody().size());
  SmallVector<Operation *> writes(fields.size()), addresses;
  SmallVector<std::pair<LLVM::LoadOp, unsigned>> pending;
  SmallVector<std::pair<LLVM::LoadOp, Value>> reads;
  auto collect = [&](Value buffer, Operation *whole, bool source) {
    auto castOp = buffer.getDefiningOp<UnrealizedConversionCastOp>();
    if (!castOp || castOp->getNumOperands() != 1 ||
        castOp->getNumResults() != 1 || !castOp->getOperand(0).hasOneUse() ||
        !castOp->getOperand(0).getDefiningOp<npu::AllocaOp>())
      return false;
    addresses.push_back(castOp->getOperand(0).getDefiningOp());
    addresses.push_back(castOp);
    SmallVector<std::pair<Value, int>> work{{buffer, -2}};
    while (!work.empty()) {
      auto [ptr, field] = work.pop_back_val();
      for (auto &use : ptr.getUses()) {
        Operation *op = use.getOwner();
        if (op == whole)
          continue;
        if (isa<UnrealizedConversionCastOp, LLVM::BitcastOp>(op) &&
            op->getNumOperands() == 1 && op->getNumResults() == 1) {
          addresses.push_back(op);
          work.emplace_back(op->getResult(0), field);
          continue;
        }
        if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
          if (use.getOperandNumber() || !gep.getElemType())
            return false;
          addresses.push_back(op);
          auto indices = gep.getRawConstantIndices();
          if (indices.size() != 2)
            return false;
          if (field == -2) {
            auto arr = dyn_cast<LLVM::LLVMArrayType>(*gep.getElemType());
            if (!arr || arr.getNumElements() != 1 ||
                arr.getElementType() != record ||
                indices[0] != LLVM::GEPOp::kDynamicIndex ||
                !(indices[1] == 0 ||
                  (op->getNumOperands() == 3 &&
                   matchPattern(op->getOperand(2), m_Zero()))))
              return false;
            auto lane = op->getOperand(1).getDefiningOp<UnrealizedConversionCastOp>();
            if (!lane || lane->getNumOperands() != 1 ||
                !op->getOperand(1).getType().isInteger(64))
              return false;
            if (lane->getOperand(0) != origin) {
              auto iv = dyn_cast<BlockArgument>(lane->getOperand(0));
              if (!fullRange || source || !iv)
                return false;
              auto phase = dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp());
              if (!phase || iv != phase.getInductionVar() ||
                  phase.getLowerBound() != init.getLowerBound() ||
                  phase.getUpperBound() != init.getUpperBound() ||
                  phase.getStep() != init.getStep() ||
                  init->isAncestor(phase) || !phase->isAncestor(op))
                return false;
            }
            work.emplace_back(gep.getResult(), -1);
          } else if (field == -1 && *gep.getElemType() == record &&
                     indices[0] == 0 && indices[1] >= 0) {
            work.emplace_back(gep.getResult(), indices[1]);
          } else {
            return false;
          }
          continue;
        }
        unsigned i = field == -1 ? 0 : field;
        if (i >= fields.size())
          return false;
        if (auto store = dyn_cast<LLVM::StoreOp>(op)) {
          if (!source || use.getOperandNumber() != 1 || fields[i] ||
              store.getVolatile_() ||
              store.getOrdering() != LLVM::AtomicOrdering::not_atomic ||
              op->getBlock() != home ||
              (whole && !op->isBeforeInBlock(whole)) ||
              store.getValue().getType() != record.getBody()[i] ||
              (!copy && !init.isDefinedOutsideOfLoop(store.getValue())) ||
              store.getValue().getDefiningOp<emitc::VariableOp>())
            return false;
          fields[i] = store.getValue();
          writes[i] = op;
        } else {
          auto load = dyn_cast<LLVM::LoadOp>(op);
          if ((source && copy) || !load || load.getVolatile_() ||
              load.getOrdering() != LLVM::AtomicOrdering::not_atomic ||
              load.getType() != record.getBody()[i])
            return false;
          pending.emplace_back(load, i);
        }
      }
    }
    return true;
  };
  if (copy && !collect(read.getMemref(), read, true))
    return;
  if (!collect(buffer, copy, !copy) || pending.empty())
    return;
  for (auto [load, i] : pending) {
    if (!fields[i])
      return;
    auto *site = home->findAncestorOpInBlock(*load);
    if (site) {
      if (!(copy ? copy.getOperation() : writes[i])->isBeforeInBlock(site))
        return;
    } else {
      if (!fullRange)
        return;
      auto *later = init->getBlock()->findAncestorOpInBlock(*load);
      if (!later || !init->isBeforeInBlock(later) ||
          !init.isDefinedOutsideOfLoop(fields[i]))
        return;
    }
    reads.emplace_back(load, fields[i]);
  }
  for (auto [load, value] : reads) {
    load.getResult().replaceAllUsesWith(value);
    load.erase();
  }
  for (Operation *op : writes)
    if (op)
      op->erase();
  if (copy) {
    copy.erase();
    read.erase();
  }
  // The local struct may now have no live type witness for codegen.
  for (Operation *op : llvm::reverse(addresses))
    if (op->use_empty())
      op->erase();
}

static cl::opt<bool>
    enableReductionMatcher("enable-reduction-matcher",
                           cl::desc("Enable to match vector reduction of NPU."),
                           cl::init(true));

struct ReductionInfo {
  Operation *op;
  int64_t iterNumber;
};

static FailureOr<ReductionInfo> matchSerialReductionLoop(scf::ForOp forOp) {
  ReductionInfo reduceInfo;
  if (forOp->getNumResults() != 1 ||
      !isa<VectorType>(forOp.getResult(0).getType()))
    return failure();

  auto cstStep = forOp.getConstantStep();
  if (!cstStep || !cstStep.value().isOne())
    return failure();

  auto lb = forOp.getLowerBound();
  auto ub = forOp.getUpperBound();

  APInt lowerBound, upperBound;
  if (matchPattern(lb, m_ConstantInt(&lowerBound)) &&
      matchPattern(ub, m_ConstantInt(&upperBound))) {
    reduceInfo.iterNumber =
        upperBound.getSExtValue() - lowerBound.getSExtValue();
  } else if (auto addIOp = ub.getDefiningOp<arith::AddIOp>()) {
    APInt offset;
    if (addIOp.getLhs() == lb &&
        matchPattern(addIOp.getRhs(), m_ConstantInt(&offset))) {
      reduceInfo.iterNumber = offset.getSExtValue();
    } else {
      return failure();
    }
  } else {
    return failure();
  }

  auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  auto iterVal = forOp.getRegionIterArgs().front();

  reduceInfo.op = yieldOp.getResults().front().getDefiningOp();
  assert(reduceInfo.op != nullptr);

  if (isa<npu::VFusionF32Op>(reduceInfo.op) &&
      cast<npu::VFusionF32Op>(reduceInfo.op).getKind() == "FUSION_FMA" &&
      reduceInfo.op->getOperand(2) == iterVal)
    return reduceInfo;

  return failure();
}

FailureOr<std::pair<Value, Value>> getAddrBaseAndOffset(Value ptr) {
  auto GEP = ptr.getDefiningOp<LLVM::GEPOp>();
  if (!GEP || GEP.getIndices().size() != 1 ||
      GEP.getDynamicIndices().size() != 1)
    return failure();

  Value offset = GEP.getDynamicIndices().front();
  Value base = GEP.getBase();

  while (!isa<IndexType>(offset.getType())) {
    auto defOp = offset.getDefiningOp();
    if (isa<UnrealizedConversionCastOp>(defOp) ||
        isa<arith::IndexCastOp>(defOp) || isa<emitc::CastOp>(defOp)) {
      offset = defOp->getOperand(0);
      continue;
    }
    return failure();
  }

  return std::make_pair(base, offset);
}

FailureOr<std::pair<Value, Value>> getAddrBaseAndOffset(memref::LoadOp loadOp) {
  auto indices = loadOp.getIndices();
  if (indices.size() != 1)
    return failure();
  return std::make_pair(loadOp.getMemRef(), indices.front());
}

FailureOr<std::pair<Value, Value>> matchVectorLoad(Value vec) {
  if (!isa<VectorType>(vec.getType()))
    return failure();
  if (auto movOutToUB = vec.getDefiningOp<npu::MovOutToUBOp>()) {
    return getAddrBaseAndOffset(movOutToUB.getSrcAddr());
  }
  return failure();
}

FailureOr<std::pair<Value, Value>> matchScalarLoad(Value val) {
  if (auto loadOp = val.getDefiningOp<LLVM::LoadOp>()) {
    return getAddrBaseAndOffset(loadOp.getAddr());
  }
  if (auto loadOp = val.getDefiningOp<memref::LoadOp>()) {
    return getAddrBaseAndOffset(loadOp);
  }
  return failure();
}

template <typename OpTy>
bool matchArithBinOp(Value value, Value &lhs, Value &rhs) {
  auto addIOp = value.getDefiningOp<OpTy>();
  if (!addIOp)
    return false;

  lhs = addIOp.getLhs();
  rhs = addIOp.getRhs();

  return true;
}

struct NPUMlpPattern : public RewritePattern {
  NPUMlpPattern(MLIRContext *context) : RewritePattern("scf.for", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto forOp = dyn_cast<scf::ForOp>(op);
    auto loc = forOp.getLoc();

    // Step 1: try to match the reduction loop.
    auto reduceInfo = matchSerialReductionLoop(forOp);
    if (failed(reduceInfo))
      return failure();

    // Step 2: try to match the reduction FMA operation.
    auto fmaOp = cast<npu::VFusionF32Op>((*reduceInfo).op);

    auto lhs = fmaOp.getSrc0();
    auto rhs = fmaOp.getSrc1();

    auto cols = fmaOp.getNumSrcElems();
    auto rows = (*reduceInfo).iterNumber;

    // Step 3: the reduction op is `<src0> x <src1> + <src2>`
    //  - `<src2>` is the loop iterator, its value is result of FMA in previous
    //  iteration
    //  - `<src0>` is a row vector of the weight matrix, it was loaded from
    //  global memory
    //  - `<src1>` is a vector with same size of `<src0>`, note each item in
    //  this vector
    //     has the same value, which loaded from one slot of input vector on
    //     global memory.
    auto pairV = matchVectorLoad(lhs);
    auto pairS = matchScalarLoad(rhs);

    if (failed(pairV) || failed(pairS))
      return failure();

    auto [baseV, offsetV] = *pairV;
    auto [baseS, offsetS] = *pairS;

    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto elemType = rhs.getType();

    // Step 4: Got the base address pointers of both input matrix and input
    // vector.
    //  The pattern of loading pointer of input matrix is like `%BASE_MATRIX[%IV
    //  * STRIDE + %OFFSET0]`, and the pattern for input vector is
    //  `%BASE_VECTOR[%IV + %OFFSET1]`, both `%OFFSET0` and `%OFFSET1` might be
    //  absent, so we should match above patterns, and replace %IV with
    //  lowerBound of the forOp, which might always be zero.
    auto inductor = forOp.getInductionVar();
    if (!isa<LLVM::LLVMPointerType>(baseS.getType()))
      baseS = rewriter
                  .create<UnrealizedConversionCastOp>(forOp.getLoc(), ptrType,
                                                      baseS)
                  .getResult(0);
    // Step 4.1: match the pointer to load input vector inside the loop.

    // If the offset expression equals to %IV, the pattern will be matched.
    // Otherwise, continue to match the offset.
    if (offsetS != inductor) {
      Value a, b;
      if (!matchArithBinOp<arith::AddIOp>(offsetS, a, b))
        return failure();

      if (a != inductor)
        std::swap(a, b);

      if (a != inductor)
        return failure();

      offsetS = rewriter.create<arith::AddIOp>(loc, forOp.getLowerBound(), b);
    } else {
      offsetS = forOp.getLowerBound();
    }

    if (isa<IndexType>(offsetS.getType()))
      offsetS = rewriter.create<arith::IndexCastOp>(loc, i64Type, offsetS);

    // Use `LLVM::GEPOp` to build the new offset value for input vector.
    baseS = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseS,
                                         ValueRange{offsetS});

    // Step 4.2: match the pointer to load matrix inside the loop.

    // Firstly, try to match and peel the offset expression.
    Value a, b;
    if (matchArithBinOp<arith::AddIOp>(offsetV, a, b)) {
      if (a.getParentBlock() == forOp.getBody())
        std::swap(a, b);
      if (a.getParentBlock() == forOp.getBody())
        return failure();

      if (isa<IndexType>(a.getType()))
        a = rewriter.create<arith::IndexCastOp>(loc, i64Type, a);

      baseV = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseV,
                                           ValueRange{a});
      offsetV = b;
    }

    // Then, match the pattern of `%IV * STRIDE`.
    if (!matchArithBinOp<arith::MulIOp>(offsetV, a, b))
      return failure();

    if (a != inductor)
      std::swap(a, b);

    APInt stride;
    if (a != inductor || !matchPattern(b, m_ConstantInt(&stride)))
      return failure();

    // The `STRIDE` must be equal to the vector size of the FMA op recognized
    // previously.
    if (stride.getSExtValue() != cols)
      return failure();

    // Create a new base pointer to load the matrix, using the lowerBound to
    // replace the inductor.
    offsetV = rewriter.create<arith::MulIOp>(loc, forOp.getLowerBound(), b);
    baseV = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseV,
                                         ValueRange{offsetV});

    // A GEMV pattern has been matched, replace this forOp with a
    // `npu.mlp` operation, with M = rows, and N = cols.
    //   <rows> x <rows, cols> ==> <cols>
    auto resType = cast<VectorType>(forOp.getResultTypes().front());

    // Load the filter vector from a pointer to global memory.
    auto filterType = VectorType::get(ArrayRef<int64_t>{rows * cols},
                                      resType.getElementType());
    auto filterVec = rewriter.create<npu::MovOutToUBOp>(
        loc, filterType, baseV, rewriter.getI32IntegerAttr(rows * cols));

    // Load the input vector from a pointer to global memory.
    auto inputType =
        VectorType::get(ArrayRef<int64_t>{rows}, resType.getElementType());
    auto inputVec = rewriter.create<npu::MovOutToUBOp>(
        loc, inputType, baseS, rewriter.getI32IntegerAttr(rows));

    auto mlpOp = rewriter.create<npu::MlpOp>(loc, resType, inputVec,
                                             filterVec, rows, cols);

    // If initialized value is non-zero vector, add it onto the result of mlp.
    // TODO(wcao): Provide an optional `bias` operand for `npu.mlp`.
    auto initArg = forOp.getInitArgs().front();
    if (!matchPattern(initArg, m_AnyZeroFloat())) {
      rewriter.replaceOpWithNewOp<npu::VAddF32Op>(
          forOp, mlpOp.getRes(), initArg, rewriter.getI32IntegerAttr(cols));
    } else {
      rewriter.replaceOp(forOp, mlpOp);
    }

    return success();
  }
};

static int64_t getVectorSize() {
  if (auto env = ::getenv("POLYGEIST_VECTORIZE_SIZE")) {
    return ::atoi(env);
  }
  return 32; // Default warp size
}

static int64_t getBlockSize() {
  SmallVector<int> dim;
  auto blockSize = mlir::npu::getBlockSize(dim);
  if (failed(blockSize))
    return getVectorSize();

  return *blockSize;
}

static bool matchConstForOp(scf::ForOp forOp, int64_t &lb, int64_t &ub,
                            int64_t &step) {
  if (forOp.getNumResults() != 0)
    return false;

  auto cstStep = forOp.getConstantStep();
  if (!cstStep)
    return false;

  APInt lowerBound, upperBound;
  if (matchPattern(forOp.getLowerBound(), m_ConstantInt(&lowerBound)) &&
      matchPattern(forOp.getUpperBound(), m_ConstantInt(&upperBound))) {
    step = cstStep.value().getSExtValue();
    lb = lowerBound.getSExtValue();
    ub = upperBound.getSExtValue();
    return true;
  }
  return false;
}

/// This pattern was desgined to match CUDA warp-level reduction
/// using shared memory.
struct NPUVReductionPattern : public RewritePattern {
  NPUVReductionPattern(MLIRContext *context)
      : RewritePattern("scf.for", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto vectorSize = getVectorSize();
    auto log2VectorSize = std::log2(vectorSize);
    auto blockSize = getBlockSize();

    // Step 1: match the outermost for loop, such as:
    // ```
    //    for (s = WARP_SIZE/2; s > 0; s >>= 1) { ... }
    // ```
    // after loop normalization:
    // ```
    //    for (i0 = 0; i0 < log2(WARP_SIZE); i0 += 1) {
    //        s = (WARP_SIZE/2) >> i0;
    //        ...
    //    }
    // ```
    auto outerLoop = dyn_cast<scf::ForOp>(op);
    int64_t step, ub, lb;
    if (!matchConstForOp(outerLoop, lb, ub, step) || step != 1 || lb != 0 ||
        ub != log2VectorSize)
      return failure();

    Value i0 = outerLoop.getInductionVar();

    // Step 2: try to match the inner loop, the iterator is threadId.
    // ```
    //    for (i1 = 0; i1 < BLOCK_SIZE; i1++) { ... }
    // ```
    SmallVector<scf::ForOp> innerLoops;
    outerLoop.getBody()->walk(
        [&](scf::ForOp forOp) { innerLoops.push_back(forOp); });

    if (innerLoops.size() != 1)
      return failure();

    if (!matchConstForOp(innerLoops.front(), lb, ub, step) || step != 1 ||
        lb != 0 || ub != blockSize)
      return failure();

    SmallVector<Operation *> innerOps;
    for (auto &op : innerLoops.front().getBody()->without_terminator())
      innerOps.push_back(&op);

    // Step 3: try to match the if conditional operation:
    // ```
    //    for (i1 = 0; i1 < BLOCK_SIZE; i1++) {
    //      if (laneId < s) { ... }
    //    }
    // ```
    if (innerOps.size() == 0 || !isa<emitc::IfOp, scf::IfOp>(innerOps.back()) ||
        innerOps.back()->getNumResults() != 0 ||
        innerOps.back()->getNumRegions() != 2) {
      return failure();
    }

    auto ifOp = innerOps.back();
    auto &thenBlock = ifOp->getRegion(0).front();

    if (!ifOp->getRegion(1).empty() &&
        ifOp->getRegion(1).front().getOperations().size() > 1)
      return failure();

    auto cond = ifOp->getOperand(0);
    auto i1 = innerLoops.front().getInductionVar();

    // Step 4.1: match the lhs and rhs of condition expr,
    // the lhs is `laneId`, rhs is casted from `s`.
    Value cmpL, cmpR;
    arith::CmpIPredicateAttr predicate;
    if (!matchPattern(cond, m_Op<arith::CmpIOp>(matchers::m_Any(&cmpL),
                                                matchers::m_Any(&cmpR))) ||
        !matchPattern(cond, m_Attr<>("predicate", &predicate)) ||
        predicate.getValue() != arith::CmpIPredicate::ult)
      return failure();

    APInt icst;
    Value threadId;

    // Step 4.2: match `laneId`, which has two forms, one is `i1 % WARP_SIZE`
    // the other one is `i1 & (WARP_SIZE-1)` iff `WARP_SIZE` is power of 2.
    {
      Value rhs;

      if ((!matchPattern(cmpL, m_Op<arith::RemSIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs))) &&
          !matchPattern(cmpL, m_Op<arith::RemUIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs)))) ||
          !matchPattern(rhs, m_ConstantInt(&icst)) ||
          icst.getSExtValue() != vectorSize) {
        
        if ((1 << (unsigned)log2VectorSize) != vectorSize)
          return failure();
        
        if (!matchPattern(cmpL, m_Op<arith::AndIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs))) ||
            !matchPattern(rhs, m_ConstantInt(&icst)) ||
            icst.getSExtValue() != (vectorSize - 1))
          return failure();
      }

      if (!matchPattern(threadId, m_Op<arith::IndexCastOp>(matchers::m_Val(i1))))
        return failure();
    }

    // Step 4.3: match `s`, which equals `WARP_SIZE/2 >> i0`.
    Value shrL, shrR;
    if (!matchPattern(cmpR, m_Op<arith::ShRUIOp>(matchers::m_Any(&shrL),
                                                 matchers::m_Any(&shrR))) ||
        !matchPattern(shrL, m_ConstantInt(&icst)) ||
        icst.getSExtValue() != vectorSize / 2 ||
        !matchPattern(shrR, m_Op<arith::IndexCastOp>(matchers::m_Val(i0))))
      return failure();

    // Step 5: match the ops inside if condition.
    auto *lastOp = thenBlock.back().getPrevNode();
    if (auto storeOp = dyn_cast<memref::StoreOp>(lastOp)) {
      // Step 5.1: the last op of then block is a memref.store,
      // the value is a scalar, with type f32.
      auto valueToStore = storeOp.getValueToStore();
      auto memref = storeOp.getMemRef();
      auto indices = storeOp.getIndices();
      if (indices.size() != 1 || indices[0] != i1)
        return failure();

      // The memref must be a pointer to GPU shared memory space.
      if (storeOp.getMemRefType().getMemorySpaceAsInt() != 5)
        return failure();

      if (auto defOp = valueToStore.getDefiningOp()) {
        // Step 5.2: try to find the producer of the value to store,
        // which used to determine the kind of reduction operation.
        // Only `reduce_max` and `reduce_sum` are supported now.
        if (!isa<arith::AddFOp>(defOp) && !isa<emitc::AddOp>(defOp) &&
            !isa<arith::MaximumFOp, arith::MaxNumFOp>(defOp) &&
            !isa<arith::MinimumFOp, arith::MinNumFOp>(defOp))
          return failure();

        // Step 5.3: try to match the operators of reduce op,
        // both of operands are produced by `memref.load` and
        // the loading base address should be same with the last
        // `memref.store`. And the offset of lhs should
        // also be equal to the offset of store op.
        auto lhs = defOp->getOperand(0);
        auto rhs = defOp->getOperand(1);

        auto loadLhs = lhs.getDefiningOp<memref::LoadOp>();
        auto loadRhs = rhs.getDefiningOp<memref::LoadOp>();

        if (!loadLhs || !loadRhs || loadLhs.getMemRef() != memref ||
            loadRhs.getMemref() != memref || loadLhs.getIndices().size() != 1 ||
            loadRhs.getIndices().size() != 1 ||
            loadLhs.getIndices().front() != indices.front())
          return failure();

        // Step 5.4: match the offset of rhs' loading address should be `landId
        // + s`.
        auto index = loadRhs.getIndices().front();

        if (!matchPattern(index,
                          m_Op<arith::IndexCastOp>(matchers::m_Any(&lhs))) ||
            !matchPattern(lhs, m_Op<arith::AddIOp>(matchers::m_Val(threadId),
                                                   matchers::m_Val(cmpR))))
          return failure();

        // The warp-reduction has been matched, now we can
        // replace these nested loops with a vector reduction op.
        StringRef kind = "sum";
        if (isa<arith::MaximumFOp, arith::MaxNumFOp>(defOp))
          kind = "max";
        else if (isa<arith::MinimumFOp, arith::MinNumFOp>(defOp))
          kind = "min";

        // By now, we can only solve the case when `blockSize` equals
        // to `vectorSize`.
        // TODO(wcao): Otherwise, we should do vector-reductions for
        // `blockSize/vectorSize` times, and store each result back.
        if (blockSize != vectorSize)
          return failure();

        auto loc = outerLoop.getLoc();
        auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 6);
        auto elemType = loadLhs.getType();

        auto inputAddr =
            rewriter.create<UnrealizedConversionCastOp>(loc, ptrType, memref)
                .getResult(0);

        auto offset = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI64IntegerAttr(0));
        inputAddr = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType,
                                                 inputAddr, ValueRange{offset});

        auto input = rewriter.create<npu::MovUBToUBReadOp>(
            loc, VectorType::get(ArrayRef<int64_t>{blockSize}, elemType),
            inputAddr, blockSize);

        auto scalar = rewriter.create<npu::VReduceF32Op>(loc, elemType, input,
                                                         blockSize, kind);

        IRMapping mapper;
        mapper.map(i1, rewriter.create<arith::ConstantOp>(
                           loc, rewriter.getIndexAttr(0)));
        mapper.map(valueToStore, scalar);

        rewriter.clone(*storeOp.getOperation(), mapper);
        rewriter.eraseOp(outerLoop);

        return success();
      }
    }
    return failure();
  }
};

struct NPULoadEliminationPattern : public RewritePattern {
  NPULoadEliminationPattern(MLIRContext *context)
      : RewritePattern("memref.load", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto loadOp = dyn_cast<memref::LoadOp>(op);
    if (!loadOp)
      return failure();

    if (auto storeOp =
            dyn_cast_or_null<memref::StoreOp>(loadOp->getPrevNode())) {
      auto memref = loadOp.getMemRef();
      auto indices = loadOp.getIndices();

      if (memref == storeOp.getMemRef() && indices == storeOp.getIndices()) {
        // This load is immediately following a store with the same address, so
        // we can replace this operation directly using the value to store.
        rewriter.replaceOp(loadOp, storeOp.getValueToStore());
        return success();
      }
    }

    return failure();
  }
};

struct NPUOptimizationPass
    : public NPUOptimizationBase<NPUOptimizationPass> {

  void runOnOperation() override {
    MLIRContext *context = &getContext();

    // Step 1: Raise special ops using a pattern-driven based method.
    {
      RewritePatternSet patterns(context);

      patterns.add<NPUMlpPattern>(context);

      if (enableReductionMatcher)
        patterns.add<NPUVReductionPattern>(context);

      patterns.add<NPULoadEliminationPattern>(context);

      if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                              std::move(patterns))))
        signalPassFailure();
    }

    // Step 2: Do common optimizations, delete all unused operations as more as
    // possible.
    {
      mlir::PassManager mypm(context);

      mypm.addPass(mlir::createCanonicalizerPass());
      mypm.addPass(mlir::createCSEPass());

      if (mlir::failed(mypm.run(getOperation()))) {
        signalPassFailure();
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "\nAfter npu pattern-driven optimizations:\n";
               getOperation()->print(llvm::dbgs());
               llvm::dbgs() << "End of dump.\n\n");

    // Forwarding also removes later field loads. Finish walking first.
    SmallVector<memref::StoreOp> copies;
    getOperation()->walk([&](memref::StoreOp op) {
      if (isa<LLVM::LLVMStructType>(op.getValue().getType()))
        copies.push_back(op);
    });
    // A constructor can first materialize another temporary in the
    // copy's loop. Forward its invariant fields before the aggregate.
    llvm::SmallDenseSet<Operation *, 8> initializers;
    for (auto copy : copies)
      if (auto loop = dyn_cast<scf::ForOp>(copy->getParentOp()))
        initializers.insert(loop);
    for (auto *init : initializers) {
      llvm::SmallDenseSet<Value, 4> records;
      for (auto store :
           cast<scf::ForOp>(init).getBody()->getOps<LLVM::StoreOp>()) {
        Value ptr = store.getAddr();
        while (auto *def = ptr.getDefiningOp()) {
          if (privateLaneBuffer(ptr, 2)) {
            records.insert(ptr);
            break;
          }
          if (!isa<LLVM::GEPOp, LLVM::BitcastOp, UnrealizedConversionCastOp>(
                  def) ||
              !def->getNumOperands())
            break;
          ptr = def->getOperand(0);
        }
      }
      for (auto buffer : records)
        forwardLaneRecord(buffer, cast<scf::ForOp>(init));
    }
    for (auto copy : copies)
      forwardLaneRecord(copy.getMemref(),
                        dyn_cast<scf::ForOp>(copy->getParentOp()), copy);

    // Step 3: Collect all WRITE-ONLY local UB buffers, and eliminate all store
    // ops related on those buffers.
    {
      getOperation()->walk([&](npu::AllocaOp allocaOp) {
        // A forward slice stops at region yields and assignments. A pointer
        // escaping there (or through a stored value) can still be read later.
        // Prove each use is an address calculation or a destination store.
        SmallVector<Value> pending{allocaOp->getResult(0)};
        SmallVector<Operation *> stores;
        while (!pending.empty()) {
          Value address = pending.pop_back_val();
          for (OpOperand &use : address.getUses()) {
            Operation *user = use.getOwner();
            if (isa<memref::StoreOp, LLVM::StoreOp>(user) &&
                use.getOperandNumber() == 1) {
              stores.push_back(user);
            } else if (isa<UnrealizedConversionCastOp, LLVM::GEPOp,
                           LLVM::BitcastOp, memref::CastOp>(user) &&
                       use.getOperandNumber() == 0 &&
                       user->getNumResults() == 1) {
              pending.push_back(user->getResult(0));
            } else {
              return;
            }
          }
        }
        for (Operation *store : stores)
          store->erase();
      });
    }

    // Final Step: Convert all illegal ops into emitc as possible.
    {
      auto &context = getContext();
      ConversionTarget target(context);
      RewritePatternSet patterns(&context);

      TypeConverter converter;
      converter.addConversion([](Type type) {return type;});

      target.addIllegalDialect<math::MathDialect>();
      // target.addIllegalDialect<arith::ArithDialect>();

      target.addLegalDialect<emitc::EmitCDialect>();
      target.addLegalDialect<npu::NPUDialect>();

      populateLowerToEmitCPatterns(patterns, context, converter);

      if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
        signalPassFailure();
      }
    }

    SmallVector<memref::StoreOp> publishes;
    getOperation()->walk([&](memref::StoreOp op) {
      if (isa<scf::ForOp>(op->getParentOp()))
        publishes.push_back(op);
    });
    for (auto store : publishes)
      foldWarpExchange(store);
    if (std::getenv("CUDA2BANG_COOPERATIVE_WIDTH")) {
      removeDeadScans(getOperation());
    }
    getOperation()->walk(hoistWarpDistance);
    getOperation()->walk(foldWarpSum);
    getOperation()->walk(compressUniformCounter);
    getOperation()->walk(optimizeLaneSelection);
    if (std::getenv("CUDA2BANG_COOPERATIVE_WIDTH")) {
      getOperation()->walk(trimGuardedScan);
      getOperation()->walk(foldComparisonChoice);
      getOperation()->walk(cacheRowScan);
      getOperation()->walk(dropIntermediateStores);
      getOperation()->walk(specializeSmallStage);
    }
    const char *tiles = std::getenv("CUDA2BANG_VECTORIZE_AFFINE");
    if (tiles && StringRef(tiles) == "1")
      getOperation()->walk(recoverAffineMap);
    const char *decode = std::getenv("CUDA2BANG_INDEX_DIV");
    if (decode && StringRef(decode) == "1")
      getOperation()->walk(shareIndexDivision);
    LLVM_DEBUG(llvm::dbgs() << "\n\nAfter write-only buffers elimination:\n\n";
               getOperation()->print(llvm::dbgs());
               llvm::dbgs() << "End of dump.\n\n");
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPUOptimizationPass() {
  return std::make_unique<NPUOptimizationPass>();
}

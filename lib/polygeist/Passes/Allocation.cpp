#include "PassDetails.h"
#include "NPU/MyDebug.h"
#include "NPU/NPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "polygeist/Passes/Allocation.h"
#include "mlir/Analysis/Liveness.h"

#include <algorithm>
#include <list>
#include <utility>
using namespace mlir;
using namespace polygeist;

void IncrementalAllocationConstruction::solve() {
  firstAllocation();
  buildInterferenceGraph();
  do {
    finalizeMemoryLayout();
    buildInterferenceGraph();
  } while (!InterferenceGraph.empty());
}

/* Build Interference Graph */
void IncrementalAllocationConstruction::buildInterferenceGraph() {
  InterferenceGraph.clear();
  // for (auto Ele : Triples)
  //   InterferenceGraph[Ele] = set<Triple *>();
  for (auto x : Triples) {
    for (auto y : Triples) {
      if (x == y)
        continue;
      auto xSizeRange = Interval(x->offset, x->offset + x->size);
      auto ySizeRange = Interval(y->offset, y->offset + y->size);
      if (x->LiveRange.intersects(y->LiveRange) &&
          xSizeRange.intersects(ySizeRange))
        InterferenceGraph[x].push_back(y);
    }
  }
}

void IncrementalAllocationConstruction::firstAllocation() {
  std::multimap<size_t, Interval<size_t>> RestIntervals;
  RestIntervals.insert(std::make_pair(0, Interval<size_t>()));

  auto PendingTriples = std::list<Triple *>();
  for (auto Ele : Triples)
    PendingTriples.push_back(Ele);

  while (!RestIntervals.empty()) {
    auto CurIt = RestIntervals.begin();
    auto [CurSize, CurInterval] = *CurIt;
    RestIntervals.erase(CurIt);
    auto It = std::find_if(PendingTriples.begin(), PendingTriples.end(),
                           [&CurInterval, &RestIntervals](Triple *ElePtr) {
                             auto &Ele = *ElePtr;
                             bool cond =
                                 (Ele.LiveRange.intersects(CurInterval));
                             for (auto [Size, Interval] : RestIntervals)
                               cond &= !(Ele.LiveRange.intersects(Interval));
                             return cond;
                           });
    if (It != PendingTriples.end()) {
      auto &Ele = **It;
      auto &LiveRange = Ele.LiveRange;
      auto &Size = Ele.size;
      Ele.offset = CurSize; /* alignment not considered */

      RestIntervals.insert(
          {Size + CurSize,
           Interval(std::max(CurInterval.start(), LiveRange.start()),
                    std::min(CurInterval.end(), LiveRange.end()))});
      if (CurInterval.start() < LiveRange.start())
        RestIntervals.insert(
            {CurSize, Interval{CurInterval.start(), LiveRange.end()}});
      if (LiveRange.end() < CurInterval.end())
        RestIntervals.insert(
            {CurSize, Interval{LiveRange.start(), CurInterval.end()}});

      PendingTriples.erase(It);
    }
  }
}

void IncrementalAllocationConstruction::finalizeMemoryLayout() {
  /* Coloring by First Fit */
  std::unordered_map<Triple *, uint32_t> Color;
  auto Size = Triples.size();
  for (auto x : Triples) {
    std::vector<bool> AvailableColor(Size, true);
    for (auto y : InterferenceGraph[x])
      if (Color.find(y) != Color.end())
        AvailableColor[Color[y]] = false;
    auto It = find(AvailableColor.begin(), AvailableColor.end(), true);
    Color[x] = distance(AvailableColor.begin(), It);
  }

  /* Finalize Memory Layout */
  for (auto x : Triples) {
    /* Triton 的实现 addr 会在运行中改变，why? */
    size_t newOffset = 0;
    for (auto y : InterferenceGraph[x]) {
      // auto xSizeRange=Interval(x->startAddr,x->startAddr+x->size);
      // auto ySizeRange=Interval(y->startAddr,y->startAddr+y->size);
      if (y->LiveRange.intersects(x->LiveRange)
          // &&xSizeRange.intersects(ySizeRange)
      )
        newOffset = std::max(newOffset, y->offset + y->size);
    }
    if (Color[x] != 0)
      x->offset = newOffset;
  }
}

void Allocation::addValue(Value value) {
  auto type = value.getType();
  auto bytes = getVectorTypeSize(type);
  valueBuffer[value] = BufferT(bytes);
}

void Allocation::getValueSize(Operation *op) {
  for (Value result : op->getResults()) {
    auto ValueType = result.getType();
    if (ValueType.isa<VectorType>()) {
      // value -> bufferT LiveRange, Size
      addValue(result);
    }
  }
}

void Allocation::getValuesAndSizes() {
  gpuFunc.walk([&](Operation *op) { getValueSize(op); });
  /// @todo Should we do some alias analysis here?
}

void Allocation::resolveLiveness() {
  // Mark the index of each operation

  DenseMap<Operation *, size_t> operationId;
  gpuFunc->walk<WalkOrder::PostOrder>([&](Operation *op) {
    operationId[op] = operationId.size();
    // op->dump();
    // ICT_DEBUG("ID: " << operationId[op]);
  });

  // Analyze liveness of explicit buffers
  Liveness liveness(gpuFunc);
  auto getValueLivenessRange = [&](Value value) {
    auto liveOperations = liveness.resolveLiveness(value);
    auto minId = std::numeric_limits<size_t>::max();
    auto maxId = std::numeric_limits<size_t>::min();
    std::for_each(liveOperations.begin(), liveOperations.end(),
                  [&](Operation *liveOp) {
                    if (operationId[liveOp] < minId) {
                      minId = operationId[liveOp];
                    }
                    if ((operationId[liveOp] + 1) > maxId) {
                      maxId = operationId[liveOp] + 1;
                    }
                  });
    return Interval(minId, maxId);
  };

  for (auto &[value, bufferT] : valueBuffer)
    bufferT.LiveRange = getValueLivenessRange(value);
}

void Allocation::computeOffsets() {
  auto IACProblemBuilder = [&](std::vector<Allocation::BufferT *> &Triples) {
    for (auto &[value, bufferT] : valueBuffer)
      Triples.push_back(&bufferT);
  };
  IncrementalAllocationConstruction IACProblem(IACProblemBuilder);
  IACProblem.solve();
}

void Allocation::dumpInfo() {
  ICT_DEBUG("Dumping Allocation Result:");

  for (auto &[value, bufferT] : valueBuffer) {
    auto range = bufferT.LiveRange;
    value.dump();
    ICT_DEBUG(range.start() << " " << range.end() << " " << bufferT.offset
                            << " " << bufferT.offset + bufferT.size);
  }

  ICT_DEBUG("Dumping Allocation Result End:");
}

void Allocation::placeStaticAllocations() {
  // Place all static allocation in the beginning of the function given that
  // ccec will do some optimization afterwards.;
  auto builder = OpBuilder::atBlockBegin(&gpuFunc.getBlocks().front());
  int cnt = 0;
  for (auto &[value, bufferT] : valueBuffer) {
    auto AllocaOp = builder.create<npu::AllocaAddr>(
        gpuFunc.getLoc(), value.getType(), bufferT.offset, bufferT.size);
    AllocaOp.getOperation()->setAttr("ub-allocation-index",
                                     builder.getI32IntegerAttr(cnt));
    auto Op = value.getDefiningOp();
    assert(Op && "Value should have a defining operation.");
    Op->setAttr("ub-allocation-index", builder.getI32IntegerAttr(cnt++));
  }
}

bool Allocation::run() {
  getValuesAndSizes();
  resolveLiveness();
  computeOffsets();
  dumpInfo();
  placeStaticAllocations();
  return true;
}

namespace{
class UBAllocationWrapper : public UBAllocationBase<UBAllocationWrapper> {
public:
  void runOnOperation() override {
    ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): Before Memmory "
              "Allocation:\n");
    getOperation()->dump();
    ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): Before Memmory "
              "Allocation: end\n");

    {
      getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
        auto UBAllocation = Allocation(gpuFunc);
        if (!UBAllocation.run()) {
          ICT_ERROR(
              "ConvertPolygeistToNPU:runOnOperation(): UBAllocation failed!\n");
          exit(-1);
        }
      });
    }

    ICT_DEBUG(
        "ConvertPolygeistToNPUPass::runOnOperation(): After convert to NPU:\n");
    getOperation()->dump();
    ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After convert to "
              "NPU: end\n");
  }
};
}

std::unique_ptr<Pass> mlir::polygeist::createUBAllocationPass() {
  return std::make_unique<UBAllocationWrapper>();
}

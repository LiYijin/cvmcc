// triton/include/triton/Analysis/Allocation.h

/// Computes the shared memory offsets for all related values.
/// Paper: Algorithms for Compile-Time Memory Optimization
/// (https://dl.acm.org/doi/pdf/10.5555/314500.315082)

#ifndef ALLOCATION_H
#define ALLCOATION_H

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"

#include "NPU/NPUDialect.h"

static size_t getVectorTypeSize(mlir::Type type) {
  if (auto vecType = type.dyn_cast<mlir::VectorType>()) {
    return vecType.getNumElements() *
           getVectorTypeSize(vecType.getElementType());
  }
  return type.getIntOrFloatBitWidth() / 8;
}

namespace mlir {

template <typename T> class Interval {
public:
  Interval() {}
  Interval(T S, T E) : Start(S), End(E) { assert(Start <= End); }
  T start() const { return Start; }
  T end() const { return End; }
  T size() const { return End - Start; }
  bool contains(T Addr) const { return Start <= Addr && Addr < End; }
  bool intersects(const Interval &R) const {
    return Start < R.End && R.Start < End;
  }
  bool operator==(const Interval &R) const {
    return Start == R.Start && End == R.End;
  }
  bool operator!=(const Interval &R) const { return !(*this == R); }
  bool operator<(const Interval &R) const {
    return std::make_pair(Start, End) < std::make_pair(R.Start, R.End);
  }

private:
  T Start = std::numeric_limits<T>::min();
  T End = std::numeric_limits<T>::max();
};

template <class T> Interval(T, T) -> Interval<T>;

class Allocation {
public:
  struct BufferT {
    size_t offset = 0;
    size_t size = 0;
    Interval<size_t> LiveRange;
    BufferT(size_t _size) : size(_size){};
    BufferT(){};
  };

private:
  mlir::gpu::GPUFuncOp &gpuFunc;

  DenseMap<Value, BufferT> valueBuffer;

  void addValue(Value);

  void getValueSize(Operation *);
  void getValuesAndSizes();

  void resolveLiveness();

  void computeOffsets();

  void dumpInfo();

  void placeStaticAllocations();

public:
  Allocation(gpu::GPUFuncOp &_gpuFunc) : gpuFunc(_gpuFunc){};
  /// @brief Return ture if the allocation is successful, false otherwise.
  bool run();
};

class IncrementalAllocationConstruction {
  using Triple = Allocation::BufferT;

private:
  std::vector<Triple *> Triples;

protected:
  std::unordered_map<Triple *, std::vector<Triple *>> InterferenceGraph;
  void firstAllocation();
  void buildInterferenceGraph();
  void finalizeMemoryLayout();

public:
  IncrementalAllocationConstruction(
      function_ref<void(std::vector<Triple *> &)> builder) {
    builder(Triples);
  }
  void solve();
};

} // namespace mlir

#endif // ALLOCATION_H
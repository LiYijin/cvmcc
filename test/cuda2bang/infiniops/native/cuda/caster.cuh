#pragma once

// Use Clang's scalar types for the CUDA storage formats so device casts
// lower to arith.extf/truncf without importing the NVIDIA runtime wrappers.
namespace infini::ops {
struct Device {
  enum class Type { kNvidia };
};

template <Device::Type> struct Caster {
  template <class D, class S> __device__ static D Cast(S x) {
    return static_cast<D>(x);
  }
};
} // namespace infini::ops

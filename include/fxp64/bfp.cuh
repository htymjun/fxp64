// Block floating point: exact 128-bit sums of the absolute values of int64 numbers, and their bit length.
// The bits of the result do not depend on the order.
//
// Used to choose the exponent of a block: bitlen128(sum) bounds every partial sum of the sequence
#pragma once
#include "fixed_point.cuh"

namespace fxp64 {
// Bit length of x >= 0 (0 for 0)
__device__ __forceinline__ int bitlen128(i128 x) {
  unsigned long long hi = (unsigned long long)((unsigned __int128)x >> 64), lo = (unsigned long long)x;
  return hi ? 128 - __clzll((long long)hi) : (lo ? 64 - __clzll((long long)lo) : 0);
}

// Condition: x is not INT64_MIN
__device__ __forceinline__ unsigned __int128 abs128(i64 x) { return (unsigned __int128)(x < 0 ? -x : x); }

// Sum over the 32 lanes of a warp (every lane receives it). All 32 lanes must be active
__device__ __forceinline__ unsigned __int128 warp_sum128(unsigned __int128 v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long lo = __shfl_xor_sync(0xffffffffu, (unsigned long long)v, o);
    const unsigned long long hi = __shfl_xor_sync(0xffffffffu, (unsigned long long)(v >> 64), o);
    v += ((unsigned __int128)hi << 64) | lo;
  }
  return v;
}
// (p[0]: low, p[1]: high) += v. The two words are updated separately, so read them only after all additions have finished
__device__ __forceinline__ void atomic_add128(unsigned long long* p, unsigned __int128 v) {
  const unsigned long long lo = (unsigned long long)v, hi = (unsigned long long)(v >> 64);
  const unsigned long long old = atomicAdd(p, lo);
  const unsigned long long c = hi + (old + lo < old ? 1ull : 0ull);
  if (c) atomicAdd(p + 1, c);
}

}  // namespace fxp64

// Accumulator acc<F> for sums of products of fxp<F>: s = a1 b1 + a2 b2 + ... + c1 + c2 + ...
//
// The products are added exactly in 128 bits (the value times 2^(2F)), and to_fxp rounds once at the end: the result
// is the exact sum rounded to nearest, so no other int64 result is closer, and the error is at most 1/2 LSB whatever
// the number of terms. Written out by hand as s = s + a * b, every product rounds and the error grows to N/2 LSB for
// N products; acc also saves that rounding and the shift of each product (about 27 -> 22.5 SASS instructions per
// term, nvcc 12.5, sm_89). The result does not depend on the order of the terms or of the threads.
// Conditions: the sum, and every partial sum, must stay below 2^(127-2F) in magnitude, and the result below 2^(63-F).
// No operation checks for overflow.
#pragma once
#include "fxp.cuh"

namespace fxp64 {
template <int F> struct acc {
  i128 v = 0;   // the sum times 2^(2F)
  // s += c, exact. The shift goes through the unsigned type, so it is also defined for negative c
  __device__ __forceinline__ acc& operator+=(const fxp<F>& c) { v += (i128)((unsigned __int128)(i128)c.v << F); return *this; }
  __device__ __forceinline__ acc& operator-=(const fxp<F>& c) { v -= (i128)((unsigned __int128)(i128)c.v << F); return *this; }
};

// s += a b, exact
template <int F> __device__ __forceinline__ void fma(acc<F>& s, const fxp<F>& a, const fxp<F>& b) { s.v += (i128)a.v * b.v; }
// s -= a b, exact
template <int F> __device__ __forceinline__ void fms(acc<F>& s, const fxp<F>& a, const fxp<F>& b) { s.v -= (i128)a.v * b.v; }

// The sum as fxp<F>: one rounding to nearest, ties toward +inf (rshift_rnd)
template <int F> __device__ __forceinline__ fxp<F> to_fxp(const acc<F>& s) { return {(i64)rshift_rnd(s.v, F)}; }
}  // namespace fxp64

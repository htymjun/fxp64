// int64 fixed point with the number of fraction bits in the type: fxp<F> holds the value v as the integer v 2^F.
//
// F is a template argument, so only the 64-bit integer exists at run time, and the shift after a product is a
// constant. In every kernel compared, the operators compiled to the same SASS as the functions of fixed_point.cuh
// written out by hand (nvcc 12.9, sm_89 to sm_120).
// Values with different F cannot be mixed. To choose F at run time, instantiate the code for each F that is needed
// and select one with a switch.
// The operands are taken by const reference. Taken by value, the SASS of one loop differed from the hand-written form
// in the assignment of registers (nvcc 12.5 and 12.9, sm_89 and sm_90).
// Rounding happens only in the products with another fxp<F> or with a coef. A product rounds once, so a * b * c rounds
// twice and its bits depend on the order of the factors. No operation checks for overflow.
#pragma once
#include "fixed_point.cuh"

template <int F> struct fxp {
  static_assert(F >= 1 && F <= 62, "fxp<F>: 1 <= F <= 62");
  i64 v;   // the value times 2^F
};
// Coefficient m 2^-e, with m and e from quant (coef_quant.cuh)
struct coef { long long m; int e; };

// Exact, also on the host
template <int F> __host__ __device__ __forceinline__ fxp<F> operator+(const fxp<F>& a, const fxp<F>& b) { return {a.v + b.v}; }
template <int F> __host__ __device__ __forceinline__ fxp<F> operator-(const fxp<F>& a, const fxp<F>& b) { return {a.v - b.v}; }
template <int F> __host__ __device__ __forceinline__ fxp<F> operator-(const fxp<F>& a) { return {-a.v}; }
template <int F> __host__ __device__ __forceinline__ fxp<F> operator*(long long k, const fxp<F>& a) { return {k * a.v}; }
template <int F> __host__ __device__ __forceinline__ fxp<F> operator*(const fxp<F>& a, long long k) { return {a.v * k}; }
// One rounding to nearest, ties toward +inf (rshift_rnd)
template <int F> __device__ __forceinline__ fxp<F> operator*(const fxp<F>& a, const fxp<F>& b) {
  return {(i64)rshift_rnd((i128)a.v * b.v, F)};
}
template <int F> __device__ __forceinline__ fxp<F> operator*(const fxp<F>& a, const coef& c) {
  return {(i64)rshift_rnd((i128)a.v * c.m, c.e)};
}
template <int F> __device__ __forceinline__ fxp<F> operator*(const coef& c, const fxp<F>& a) { return a * c; }

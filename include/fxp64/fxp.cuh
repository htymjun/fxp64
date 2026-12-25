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
#include <cmath>
#include "fixed_point.cuh"

namespace fxp64 {
template <int F> struct fxp {
  static_assert(F >= 1 && F <= 62, "fxp<F>: 1 <= F <= 62");
  i64 v;   // the value times 2^F
};
// Coefficient m 2^-e, with m and e from quant
struct coef { long long m; int e; };
// Rounds c to m 2^-e (m < 2^31) and returns the integer m and the exponent e (host)
static inline void quant(double c, long long& m, int& e) {
  int e2;
  (void)frexp(c, &e2);   // only the exponent e2 is used; the mantissa is discarded
  e = 31 - e2;
  m = llrint(ldexp(c, e));
  // If the rounding carried m up to exactly 2^31 (32 bits), halve m and decrease e by 1: m 2^-e keeps its value and m
  // fits in 31 bits again. Nothing is lost, since the lowest bit of 2^31 is 0
  if (m >= (1LL << 31)) { m >>= 1; e -= 1; }
}

// Conversions, on the host and on the device. Both round to nearest, ties to even (on the host, in the default
// rounding mode).
// to_fxp<F>(v): v 2^F rounded to an integer; |v| < 2^(63-F), otherwise the result is undefined
template <int F> __host__ __device__ __forceinline__ fxp<F> to_fxp(double v) { return {llrint(ldexp(v, F))}; }
// to_dble(a): exact if |a.v| < 2^53, otherwise rounded to 53 bits
template <int F> __host__ __device__ __forceinline__ double to_dble(const fxp<F>& a) { return ldexp((double)a.v, -F); }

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

}  // namespace fxp64

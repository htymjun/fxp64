// Rounding right shifts of int64 and int128 fixed-point numbers.
//
// Values are held as integers. Additions, and difference sums with integer coefficients, are exact; rounding
// happens only in the shift after a multiplication by a coefficient. The rounding points are fixed, so the result
// does not depend on the order of the sums or of the threads.
#pragma once
#include <cuda_runtime.h>

namespace fxp64 {
typedef long long i64;
typedef __int128 i128;

// To nearest, ties toward +inf. For s <= 0 this is a left shift, without rounding (mod 2^128 or 2^64; the shift goes
// through the unsigned type, so it is also defined for negative x)
__device__ __forceinline__ i128 rshift_rnd(i128 x, int s) {
  if (s <= 0) return (i128)((unsigned __int128)x << (-s));
  return (x + ((i128)1 << (s - 1))) >> s;
}
__device__ __forceinline__ i64 rshift_rnd64(i64 x, int s) {
  if (s <= 0) return (i64)((unsigned long long)x << (-s));
  return (x + (1LL << (s - 1))) >> s;
}
// Ties to even. With a 1-bit shift half of the values are ties, so rounding them always up would add a bias of
// 1/4 LSB on average with the same sign everywhere; use this form where such a bias would accumulate, as in the
// scaling of an FFT
__device__ __forceinline__ i64 rshift_rne64(i64 x, int s) {
  if (s <= 0) return (i64)((unsigned long long)x << (-s));
  const i64 h = 1LL << (s - 1), y = x + h, r = y >> s;
  return r - ((y & (2 * h - 1)) == 0 ? (r & 1) : 0);
}
}  // namespace fxp64

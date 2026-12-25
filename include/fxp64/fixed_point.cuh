// Fixed-point (int64) arithmetic: rounding right shifts, 64 x 32 bit products, division by 6 with rounding.
//
// Values are held as int64 integers. Additions, and difference sums with integer coefficients, are exact; rounding
// happens only in the shift after a multiplication by a coefficient. The rounding points are fixed, so the result
// does not depend on the order of the sums or of the threads.
#pragma once
#include <cuda_runtime.h>

namespace fxp64 {
typedef long long i64;
typedef __int128 i128;

// ---------------------------------------------------------------- rounding right shifts
// To nearest, ties toward +inf. For s <= 0 this is a left shift, without rounding.
__device__ __forceinline__ i128 rshift_rnd(i128 x, int s) {
  if (s <= 0) return x << (-s);
  return (x + ((i128)1 << (s - 1))) >> s;
}
__device__ __forceinline__ i64 rshift_rnd64(i64 x, int s) {
  if (s <= 0) return x << (-s);
  return (x + (1LL << (s - 1))) >> s;
}
// Ties to even. With a 1-bit shift half of the values are ties, so rounding them always up would add a bias of
// 1/4 LSB on average with the same sign everywhere; use this form where such a bias would accumulate, as in the
// scaling of an FFT
__device__ __forceinline__ i64 rshift_rne64(i64 x, int s) {
  if (s <= 0) return x << (-s);
  const i64 h = 1LL << (s - 1), y = x + h, r = y >> s;
  return r - ((y & (2 * h - 1)) == 0 ? (r & 1) : 0);
}
// Left shift that is also defined for negative values
__device__ __forceinline__ long long shl64(long long x, int s) { return (long long)((unsigned long long)x << s); }

// Bit length of x >= 0 (0 for 0). Used to choose the exponent in block floating point
__device__ __forceinline__ int bitlen128(i128 x) {
  unsigned long long hi = (unsigned long long)((unsigned __int128)x >> 64), lo = (unsigned long long)x;
  return hi ? 128 - __clzll((long long)hi) : (lo ? 64 - __clzll((long long)lo) : 0);
}

// ---------------------------------------------------------------- 64 x 32 bit product
// floor(x k / 2^32), 0 <= k < 2^31. With coefficients rounded to 31 bits (coef_quant.cuh) this takes fewer
// instructions than the high word of a 64 x 64 bit product (__mul64hi): IMAD.WIDE (signed high word) + IMAD.HI.U32
// + one addition
__device__ __forceinline__ long long mul6432(long long x, unsigned k) {
  const int xh = (int)(x >> 32);
  const unsigned xl = (unsigned)x;
  return (long long)xh * (long long)(int)k + (long long)__umulhi(xl, k);
}

// ---------------------------------------------------------------- s / 6 to nearest, ties to even
// Takes floor((s + 3) / 6) and steps back to the even side only for an exact tie. Used in the last stage of RK4
__device__ __forceinline__ long long div6_rne(long long s) {
  const long long t = s + 3;
  long long qd = t / 6, rm = t - qd * 6;
  if (rm < 0) { qd -= 1; rm += 6; }
  if (rm == 0 && (qd & 1)) qd -= 1;
  return qd;
}

}  // namespace fxp64

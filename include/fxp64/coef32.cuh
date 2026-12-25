// Coefficients of at most 31 bits: the 64 x 32 bit product mul6432 and the left shift shl64 that scales its operands
// (device), and the rounding of the coefficients with the integer that mul6432 takes (host).
//
// The inputs themselves (a time step, a viscosity, ...) are moved slightly so that the coefficients that appear in
// the scheme are represented exactly by m 2^-e. If every number format uses the same rounded coefficients, the
// formats differ only by the rounding of the arithmetic. The caller should always report how far the inputs moved
// (the rounding step).
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace fxp64 {
// floor(x k / 2^32), 0 <= k < 2^31. With coefficients rounded to 31 bits this takes fewer instructions than the
// high word of a 64 x 64 bit product (__mul64hi): IMAD.WIDE (signed high word) + IMAD.HI.U32 + one addition
__device__ __forceinline__ long long mul6432(long long x, unsigned k) {
  const int xh = (int)(x >> 32);
  const unsigned xl = (unsigned)x;
  return (long long)xh * (long long)(int)k + (long long)__umulhi(xl, k);
}
// x 2^s (mod 2^64), 0 <= s <= 63. The shift goes through the unsigned type, so it is also defined for negative x
__device__ __forceinline__ long long shl64(long long x, int s) { return (long long)((unsigned long long)x << s); }

// Rounds x to a significand of at most qb bits. step receives the rounding step 2^e
static inline double quant(double x, int qb, double& step) {
  int e = ilogb(x) - (qb - 1);
  double m = nearbyint(ldexp(x, -e));
  if (m >= ldexp(1.0, qb)) { m *= 0.5; ++e; }
  step = ldexp(1.0, e);
  return ldexp(m, e);
}
// For c with a significand of at most 31 bits: j and k such that k = c 2^j is an integer in [2^30, 2^31)
// (the coefficient of mul6432)
static inline int kexp(double c) { return 30 - ilogb(c); }
static inline unsigned kval(double c, int j) {
  const double k = ldexp(c, j);
  if (k != floor(k) || k < ldexp(1.0, 30) || k >= ldexp(1.0, 31)) {
    printf("  coefficient %.17g: k = %.17g not an integer in [2^30, 2^31)\n", c, k);
    exit(1);
  }
  return (unsigned)k;
}

}  // namespace fxp64

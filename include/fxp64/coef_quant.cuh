// Rounding of coefficients to "an integer of at most 31 bits x a power of two" (host side).
//
// The inputs themselves (a time step, a viscosity, ...) are moved slightly so that the coefficients that appear in
// the scheme are represented exactly by m 2^-e. If every number format uses the same rounded coefficients, the
// formats differ only by the rounding of the arithmetic. The caller should always report how far the inputs moved
// (the rounding step).
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace fxp64 {
// Rounds c to m 2^-e (m < 2^31) and returns the integer m and the exponent e
static inline void quant(double c, long long& m, int& e) {
  int e2; frexp(c, &e2);
  e = 31 - e2;
  m = llrint(ldexp(c, e));
  if (m >= (1LL << 31)) { m >>= 1; e -= 1; }
}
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

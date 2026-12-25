// FFT: products of a Q62 factor (value w 2^-62, |w| <= 1 in value; a twiddle factor) and an int64, built from
// 32-bit multiply-adds. For the scaling between stages, use rshift_rne64 (fixed_point.cuh).
//
// Each operand is split as x = xh 2^32 + xl with a signed xl, and only the term xl wl is dropped. The dropped term is
// signed, so it adds no bias. The difference from the exact 128-bit product, in LSB of the result, is at most 1.5 for
// the real product (q62_mul) and 2.5 per component for the complex product (q62_cmul).
// Conditions: |x| < 2^62. For the complex product the factor must have absolute value 1, and the low word of its
// imaginary part must not be -2^31 (check with q62_ok)
#pragma once
#include <cuda_runtime.h>

namespace fxp64 {
namespace detail {
// a b + c (signed 32 x 32 -> 64 bit multiply-add, IMAD.WIDE)
__device__ __forceinline__ long long mad_wide(int a, int b, long long c) {
  long long r;
  asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
  return r;
}
// v = h 2^32 + l (l is signed)
__device__ __forceinline__ void split32(long long v, int& h, int& l) { l = (int)v; h = (int)((v + 0x80000000LL) >> 32); }
}  // namespace detail

// Real product w x 2^-62
__device__ __forceinline__ long long q62_mul(long long w, long long x) {
  using namespace detail;
  int wh, wl, xh, xl;
  split32(w, wh, wl); split32(x, xh, xl);
  const long long m = mad_wide(xh, wl, mad_wide(xl, wh, 1LL << 29)), h = mad_wide(xh, wh, 0);
  return (h << 2) + (m >> 30);
}
// Complex product (wr + i wi)(xr + i xi) 2^-62.
// Only words of the factor are negated. The low word of the data can be -2^31 (a value ending in zeros), and negating
// that as an int would overflow
__device__ __forceinline__ void q62_cmul(long long wr, long long wi, long long xr, long long xi, long long& yr, long long& yi) {
  using namespace detail;
  int ch, cl, sh, sl, ah, al, bh, bl;
  split32(wr, ch, cl); split32(wi, sh, sl); split32(xr, ah, al); split32(xi, bh, bl);
  const long long half = 1LL << 29;
  const long long m1 = mad_wide(ah, cl, mad_wide(al, ch, mad_wide(bh, -sl, mad_wide(bl, -sh, half))));
  const long long h1 = mad_wide(ah, ch, mad_wide(bh, -sh, 0));
  const long long m2 = mad_wide(ah, sl, mad_wide(al, sh, mad_wide(bh, cl, mad_wide(bl, ch, half))));
  const long long h2 = mad_wide(ah, sh, mad_wide(bh, ch, 0));
  yr = (h1 << 2) + (m1 >> 30);
  yi = (h2 << 2) + (m2 >> 30);
}
// Host check for a table of factors: if false, w cannot be the imaginary part of the factor in q62_cmul
static inline bool q62_ok(long long w) { return (unsigned)w != 0x80000000u; }

}  // namespace fxp64

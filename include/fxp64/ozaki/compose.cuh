// Step 4 for the FP16 instructions, recombination: the exact int64 sum of d_p 2^(10 p) from the sums d_p of the digits (FP32, including 1.5 2^23).
//
// The bit patterns of d_p are added as they are, mod 2^64, and those of 1.5 2^23 are subtracted once at the end. Condition: the true sum
// fits in int64. Three forms:
//   comp_add        adds each digit to a 64-bit sum
//   comp_split_add  adds digits 4 and 5 separately to a 32-bit high word, which is widened once at the end
//   PairSum         first adds neighbouring digits in 32 bits, so that fewer additions are widened to 64 bits
#pragma once
#include "mma.cuh"
#include "split.cuh"

namespace fxp64::ozaki {
__host__ __device__ constexpr unsigned long long acc_bias_sum(int D) { return D == 0 ? 0ULL : acc_bias_sum(D - 1) + ((unsigned long long)ACC_BITS << (10 * (D - 1))); }

// One digit: s += bits(d) 2^(10P) mod 2^64. P <= 3 is a 32 x 32 -> 64 bit multiply-add (IMAD.WIDE.U32),
// P = 4 and 5 change only the high word
template <int P> __device__ __forceinline__ void comp_add(unsigned long long& s, float d) {
  const uint32_t b = __float_as_uint(d);
  if constexpr (P <= 3) s += (unsigned long long)b * (uint32_t)(1u << (10 * P));
  else s += (unsigned long long)(uint32_t)(b << (10 * P - 32)) << 32;
}
template <int P> __device__ __forceinline__ void comp_add4(unsigned long long (&s)[4], const float (&d)[4]) {
#pragma unroll
  for (int r = 0; r < 4; ++r) comp_add<P>(s[r], d[r]);
}
// The end: subtracts the initial values of the accumulators. CS: sum of the coefficients; if not 0, the same constant also removes the offset of the digits
template <int D = NPL, long long CS = 0> __device__ __forceinline__ long long comp_end(unsigned long long s) {
  constexpr unsigned long long C = acc_bias_sum(D) + (unsigned long long)CS * digit_offset(D);
  return (long long)(s - C);
}

// Takes the digit number p as a loop variable and recombines two sums obtained from the same digits side by side; the second is unused
// unless TWO. p = 4 and 5 affect only the high word, so they are added to the 32-bit h1 and h2, which comp_split_join widens once.
// Start with h1 = h2 = 0 and call in order from p = 0, which assigns s1 and s2.
// One function per sum, or s and h in a struct, would change the instructions of the kernels that use this
template <bool TWO>
__device__ __forceinline__ void comp_split_add(int p, unsigned long long& s1, uint32_t& h1, float d1, unsigned long long& s2, uint32_t& h2, float d2) {
  const uint32_t b1 = __float_as_uint(d1), b2 = TWO ? __float_as_uint(d2) : 0u;
  if (p == 0) { s1 = b1; s2 = b2; }
  else if (p <= 3) {
    s1 = (unsigned long long)b1 * (1ULL << (10 * p)) + s1;
    if constexpr (TWO) s2 = (unsigned long long)b2 * (1ULL << (10 * p)) + s2;
  } else {
    h1 += b1 << (10 * p - 32);
    if constexpr (TWO) h2 += b2 << (10 * p - 32);
  }
}
__device__ __forceinline__ void comp_split_join(unsigned long long& s, uint32_t h) { s += (unsigned long long)h << 32; }   // then call comp_end

// Recombines the 4 sums of one lane. Call add<P> in order from P = 0, then get<CS>(r) for the int64 sum. D: number of digits,
// CS: sum of the coefficients (default 0)
template <int D> struct WideSum {
  unsigned long long s[4] = {0, 0, 0, 0};
  template <int P> __device__ __forceinline__ void add(const float (&d)[4]) { comp_add4<P>(s, d); }
  template <long long CS = 0> __device__ __forceinline__ long long get(int r) const { return comp_end<D, CS>(s[r]); }
};
// b_p: the bit pattern of d_p, S_p: the sum of digit p. 2^10 times the bit pattern of 1.5 2^23 is 0 mod 2^32, so
// b_0 + 2^10 b_1 = ACC_BITS + S_0 + 2^10 S_1, which fits in 32 bits if |S_0 + 2^10 S_1| < ACC_BITS = 1.262e9.
// Condition, with P and N as in mma.cuh:
//   sum of the coefficients = 0   |S_p| <= 1023 max(P, N), so max(P, N) <= 1204
//   otherwise                     |S_p| <= 2047 max(P, N), so max(P, N) <= 601
// WideSum needs only the condition of mma.cuh
template <int D> struct PairSum {
  static_assert(D == 5 || D == 6, "PairSum: 5 or 6 digits");
  uint32_t q[3][4];
  template <int P> __device__ __forceinline__ void add(const float (&d)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t b = __float_as_uint(d[r]);
      if constexpr (P & 1) q[P >> 1][r] += b << 10; else q[P >> 1][r] = b;
    }
  }
  template <long long CS = 0> __device__ __forceinline__ long long get(int r) const {
    constexpr unsigned long long C = (unsigned long long)ACC_BITS * (1ULL + (1ULL << 20) + (1ULL << 40)) + (unsigned long long)CS * digit_offset(D);
    const unsigned long long s = (unsigned long long)q[1][r] * (1u << 20) + q[0][r];
    return (long long)(s + ((unsigned long long)(q[2][r] << 8) << 32) - C);
  }
};
}  // namespace fxp64::ozaki

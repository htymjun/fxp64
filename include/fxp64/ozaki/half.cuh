// Parts for the forms that split a value into its four 16-bit halves (tc::int8_half and tc::fp16_byte). Experimental, not timed.
//
// Step 1 packs half h (h = 0 .. 3) of two values into one word with one PRMT, so a value costs 2 PRMT.
//
// tc::int8_half (IMMA): both bytes of a half go to the Tensor Core, as two consecutive entries of the inner dimension, which becomes 2 K.
// The coefficients, c = lo + 2^8 hi with s8 parts, select the bytes. Three coefficient matrices are used, given here for (low, high byte):
//     E = (lo, 0)   weight 2^(16 h)
//     O = (hi, lo)  weight 2^(16 h + 8)    hi times the low byte and lo times the high byte have the same weight: one instruction
//     G = (0, hi)   weight 2^(16 h + 16)   only if |c| > 127, not needed for h = 3 (weight 2^64), added to E of half h + 1
// With m16n8k32 for up to 16 inputs this takes 8 IMMA (|c| <= 127) or 11 (|c| <= 32639).
// All bytes are taken as u8. For the top byte of a negative value this differs from the signed byte by 2^8 2^56 = 2^64, which vanishes
// mod 2^64: no offset, no condition on the values nor on the sum of the coefficients. Exception: with digits<5> and |c| <= 127 the product
// of the top byte is left out and byte 6 is taken as s8 (7 IMMA), which needs -2^55 <= v < 2^55.
// The sums are those of ByteSum (int8.cuh), with the same bounds.
//
// tc::fp16_byte (HMMA): the digits are the bytes u, held as the FP16 numbers 1024 + u (bit pattern 0x6400 | u). Taking them from the
// halves needs no 64-bit shift. digits<5> means 7 digits (-2^55 <= v < 2^55; the sign bit is flipped as in split.cuh), digits<6> means 8
// (no condition on the values, mod 2^64). Conditions on the coefficients: |c| <= 2048, the sum of each output is CS, and
// 1279 max(P, N) < 2^22, that is max(P, N) <= 3279 (P, N: see mma.cuh)
#pragma once
#include "int8.cuh"
#include "mma.cuh"

namespace fxp64::ozaki {
// The halves of 2 values per word: w[h][i] = (half h of value 2 i, half h of value 2 i + 1)
template <int WV> struct halves {
  uint32_t w[4][WV];
  __device__ __forceinline__ void set(int i, unsigned long long a, unsigned long long b) {
    const uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32), bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    w[0][i] = __byte_perm(al, bl, 0x5410); w[1][i] = __byte_perm(al, bl, 0x7632);
    w[2][i] = __byte_perm(ah, bh, 0x5410); w[3][i] = __byte_perm(ah, bh, 0x7632);
  }
};
// tc::int8_half: the words for weight 2^(8P), half P / 2 (for E or O) and, for even P, half P / 2 - 1 (for G)
template <int WV> struct half_type : halves<WV> {
  typedef void half_tag;                                      // identifies tc::int8_half
  template <int P> __device__ __forceinline__ void digit(uint32_t (&a)[2 * WV]) const {
#pragma unroll
    for (int i = 0; i < WV; ++i) { a[i] = this->w[P >> 1][i]; a[WV + i] = (P & 1) == 0 && P > 0 ? this->w[P > 0 ? (P >> 1) - 1 : 0][i] : 0u; }
  }
};
// tc::fp16_byte: digit P of two values as a pair of FP16. D: number of digits (7 or 8)
template <int WV, int D> struct fbyte_type : halves<WV> {
  template <int P> __device__ __forceinline__ void digit(uint32_t (&a)[WV]) const {
#pragma unroll
    for (int i = 0; i < WV; ++i) {
      a[i] = __byte_perm(this->w[P >> 1][i], 0x64u, P & 1 ? 0x4341 : 0x4240);
      if constexpr (D == 7 && P == 6) a[i] ^= 0x00800080u;    // adds 2^55 to the value
    }
  }
};

// tc::fp16_byte, step 4. b_p: bit pattern of d_p, S_p: sum of digit p. b_p + 2^8 b_(p+1) = 0x8B400000 + S_p + 2^8 S_(p+1) mod 2^32, and the
// right-hand side stays in [0, 2^32) because |S_p + 2^8 S_(p+1)| <= 257 1279 3279 = 1.08e9. The initial values of the
// accumulators and, if CS is not 0, the offsets of the digits are subtracted at the end as one constant
template <int D> struct FByteSum {
  static_assert(D == 7 || D == 8, "FByteSum: 7 or 8 digits");
  __host__ __device__ static constexpr unsigned long long offset() {              // what the digits hold in excess of the value, mod 2^64
    unsigned long long s = D == 7 ? 1ULL << 55 : 0ULL;
    for (int p = 0; p < D; ++p) s += 1024ULL << (8 * p);
    return s;
  }
  uint32_t q[4][4];
  template <int P> __device__ __forceinline__ void add(const float (&d)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t b = __float_as_uint(d[r]);
      if constexpr (P & 1) q[P >> 1][r] += b << 8; else q[P >> 1][r] = b;
    }
  }
  template <long long CS = 0> __device__ __forceinline__ long long get(int r) const {
    // the constant of q[3] has the weight 2^48 and is 0 mod 2^64, with 7 digits as well
    constexpr unsigned long long C = 0x8B400000ULL * (1ULL + (1ULL << 16) + (1ULL << 32)) + (unsigned long long)CS * offset();
    const unsigned long long s = (unsigned long long)q[1][r] * 65536u + q[0][r];
    const uint32_t h = q[2][r] + (q[3][r] << 16);
    return (long long)(s + ((unsigned long long)h << 32) - C);
  }
};
}  // namespace fxp64::ozaki

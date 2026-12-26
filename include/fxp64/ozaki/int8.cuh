// Parts for the INT8 Tensor Core instructions (IMMA). The steps are those of the FP16 form (split, coef, mma, compose), except:
//
//   Step 1  the digits are the bytes of the int64 value. Permuting the bytes of 4 values with PRMT is enough: no shift and no mask.
//           The top byte is multiplied as signed (s8) and the others as unsigned (u8), so there is no offset, and no condition on the
//           sum of the coefficients
//   Step 2  the coefficients are s8: one number if |c| <= 127, otherwise two, c = lo + 2^8 hi (|c| <= 32639)
//   Step 3  the sums of products are exact in int32. hi times byte P-1 has the same weight as lo times byte P, so both are added in the
//           same accumulator
//   Step 4  the 8 sums of weight 2^(8P) (P = 0 .. 7) are first added in pairs in 32 bits, then in int64
//
// Condition on the values with B bytes: -2^(8B - 1) <= v < 2^(8B - 1); none for B = 8, where the result is right mod 2^64.
// Each sum is at most 255 Σ(|lo| + |hi|) in magnitude, and the pairs fit in int32 while Σ(|lo| + |hi|) <= 32767. Two products of 24
// inputs always satisfy this (2 24 (128 + 128) = 12288)
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace fxp64::ozaki {
// ---------------------------------------------------------------- step 1
// Transposes the bytes of 4 words: o[p] = (byte p of x[0], byte p of x[1], byte p of x[2], byte p of x[3]). 8 PRMT
__device__ __forceinline__ void transpose_bytes(uint32_t (&o)[4], const uint32_t (&x)[4]) {
  const uint32_t a = __byte_perm(x[0], x[1], 0x5140), b = __byte_perm(x[2], x[3], 0x5140);
  const uint32_t c = __byte_perm(x[0], x[1], 0x7362), d = __byte_perm(x[2], x[3], 0x7362);
  o[0] = __byte_perm(a, b, 0x5410); o[1] = __byte_perm(a, b, 0x7632);
  o[2] = __byte_perm(c, d, 0x5410); o[3] = __byte_perm(c, d, 0x7632);
}

// ---------------------------------------------------------------- step 2
__host__ __device__ constexpr int coef_lo(int c) { return ((c + 128) & 255) - 128; }     // -128 .. 127
__host__ __device__ constexpr int coef_hi(int c) { return (c - coef_lo(c)) / 256; }
__host__ __device__ constexpr uint32_t pack4(int a, int b, int c, int d) {
  return (uint32_t)(a & 255) | (uint32_t)(b & 255) << 8 | (uint32_t)(c & 255) << 16 | (uint32_t)(d & 255) << 24;
}

// ---------------------------------------------------------------- step 3
// D += A B (A: 16 x K, B: K x 8, K = 16 or 32). SA, SB: whether A, B are signed (the coefficients always are)
template <int K, bool SA, bool SB> __device__ __forceinline__ void imma_acc(int (&d)[4], const uint32_t* a, const uint32_t* b) {
  static_assert((K == 16 || K == 32) && (SA || SB));
#define FXP64_IMMA16(TA, TB) \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32." TA "." TB ".s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n" \
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]))
#define FXP64_IMMA32(TA, TB) \
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." TA "." TB ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
  if constexpr (K == 16) {
    if constexpr (SA && SB) FXP64_IMMA16("s8", "s8"); else if constexpr (SA) FXP64_IMMA16("s8", "u8"); else FXP64_IMMA16("u8", "s8");
  } else {
    if constexpr (SA && SB) FXP64_IMMA32("s8", "s8"); else if constexpr (SA) FXP64_IMMA32("s8", "u8"); else FXP64_IMMA32("u8", "s8");
  }
#undef FXP64_IMMA16
#undef FXP64_IMMA32
}

// ---------------------------------------------------------------- step 4
// Call add<P> in order for P = 0 .. 7, then get(r) for the int64 sum (mod 2^64). CS is unused; it is there so that the calls match the FP16 form
struct ByteSum {
  int q[4][4];
  template <int P> __device__ __forceinline__ void add(const int (&d)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
      if constexpr (P & 1) q[P >> 1][r] += d[r] * 256; else q[P >> 1][r] = d[r];
  }
  template <long long CS = 0> __device__ __forceinline__ long long get(int r) const {
    const long long s = (long long)q[1][r] * 65536 + q[0][r];
    const uint32_t h = (uint32_t)q[2][r] + ((uint32_t)q[3][r] << 16);
    return (long long)((unsigned long long)s + ((unsigned long long)h << 32));
  }
};
}  // namespace fxp64::ozaki

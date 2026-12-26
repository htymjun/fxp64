// Step 1 for the FP16 instructions, digit splitting: an int64 value becomes D digits of 10 bits, each held as the FP16 number 1024 + u.
//
// Condition: -2^(10 D - 1) <= v < 2^(10 D - 1), that is 2^59 for D = 6 and 2^49 for D = 5.
// The value is made nonnegative by adding 2^(10 D - 1), then cut into the digits u_p (p = 0 .. D-1). 0x6400 | u_p is the bit pattern of the
// FP16 number 1024 + u_p, so no conversion instruction is needed.
//
// 2^(10 D - 1) is not actually added. In the low 10 D bits, adding it is the same as flipping the top bit, so the top digit is
// XORed with 0x6400 ^ 0x200 = 0x6600 instead of 0x6400. dpair therefore takes the signed value as it is
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace fxp64::ozaki {
constexpr int NPL = 6;                                        // default number of digits
__host__ __device__ constexpr long long digit_bias(int D) { return 1LL << (10 * D - 1); }   // makes the value nonnegative (done by the XOR of the top digit in dpair)
// The number that the D digits hold in excess of the value (mod 2^64): 2^(10 D - 1), and the 1024 of every digit at its weight.
// A sum of products contains it times the sum of the coefficients. That vanishes if the coefficients sum to 0, and is otherwise
// subtracted at the end of the recombination (compose.cuh)
__host__ __device__ constexpr unsigned long long digit_offset(int D) {
  unsigned long long s = (unsigned long long)digit_bias(D);
  for (int p = 0; p < D; ++p) s += 1024ULL << (10 * p);
  return s;
}

// Calls f(std::integral_constant<int, p>) for p = 0 .. D-1
template <int D = NPL, class F> __device__ __forceinline__ void each_digit(F f) {
  [&]<int... P>(std::integer_sequence<int, P...>) { (f(std::integral_constant<int, P>{}), ...); }(std::make_integer_sequence<int, D>{});
}
// How a digit is extracted. The result is the same, only the instructions differ:
//   mask (default)  mask each value, then pack the two into one word
//   perm            pack the low 16 bits of the two values with PRMT, then mask once. Fewer instructions, but its speed has not been measured
enum class pick { mask, perm };
// Digit P of two signed values as a half2: (1024 + u_P(a), 1024 + u_P(b)). D: number of digits
template <int P, int D, pick X = pick::mask>
__device__ __forceinline__ uint32_t dpair(unsigned long long a, unsigned long long b) {
  if constexpr (X == pick::perm) {
    const uint32_t w = __byte_perm((uint32_t)(a >> (10 * P)), (uint32_t)(b >> (10 * P)), 0x5410);
    return (w & 0x03FF03FFu) ^ (P == D - 1 ? 0x66006600u : 0x64006400u);
  } else {
    const uint32_t da = (uint32_t)(a >> (10 * P)) & 0x3FFu, db = (uint32_t)(b >> (10 * P)) & 0x3FFu;
    return (da | (db << 16)) ^ (P == D - 1 ? 0x66006600u : 0x64006400u);
  }
}
}  // namespace fxp64::ozaki

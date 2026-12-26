// Step 2 for the FP16 instructions, coefficients: small integers packed as FP16. One FP16 number holds a coefficient, so they are not split.
//
// Conditions: every coefficient is an integer that FP16 holds exactly (|c| <= 2048), and the coefficients of each output sum to the same
// compile-time constant CS.
//   CS = 0 (default)  the offsets of the digits cancel in the sum
//   CS != 0           write coefficient<side, CS>. The remaining CS digit_offset(D) becomes part of the constant that the recombination
//                     subtracts anyway, so it costs no instruction
// The kernel does not check the sum: a wrong CS gives wrong results without any error. coef_ok (gemm.cuh) checks it on the host
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace fxp64::ozaki {
// Packs two integer coefficients as FP16. pack2 is for kernels, hpair_h for the host (when a table is built there)
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
static inline uint32_t hpair_h(int lo, int hi) {
  auto h = [](int v) { __half x = __float2half_rn((float)v); unsigned short b; memcpy(&b, &x, 2); return (uint32_t)b; };
  return h(lo) | (h(hi) << 16);
}
}  // namespace fxp64::ozaki

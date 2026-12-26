// Step 3 for the FP16 instructions, sums of products of one digit: the Tensor Core instruction (HMMA) and the load from shared memory.
//
// The accumulator starts at 1.5 2^23. While |sum| < 2^22, the bit pattern of the FP32 result minus that of 1.5 2^23 is the integer sum,
// so no conversion instruction is needed, and every product and sum is exact.
// Condition: 2047 max(P, N) < 2^22, that is max(P, N) <= 2049, where P is the sum of the positive coefficients of one output and N that of
// the magnitudes of the negative ones. It bounds every partial sum, in any order
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fxp64::ozaki {
constexpr float ACC_INIT = 12582912.f;                        // 1.5 2^23 (bit pattern 0x4B400000)
constexpr uint32_t ACC_BITS = 0x4B400000u;

// Loads four 8 x 8 blocks of FP16 from shared memory, transposed (ldmatrix)
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&a)[4], const __half* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

// D = A B + 1.5 2^23 (A: 16 x 16, B: 16 x 8)
__device__ __forceinline__ void hmma_m(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(ACC_INIT));
}
// D += A B (A: 16 x 16, B: 16 x 8). The accumulator keeps its 1.5 2^23
__device__ __forceinline__ void hmma_acc(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// D += A B (A: 16 x 8, B: 8 x 8)
__device__ __forceinline__ void hmma8acc(float (&d)[4], const uint32_t (&a)[2], uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b));
}
}  // namespace fxp64::ozaki

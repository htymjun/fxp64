# Exact products on the Tensor Cores (`ozaki/`, experimental)

English | [日本語](ozaki.ja.md)

`fxp64/ozaki/gemm.cuh` computes C = A B on the Tensor Cores, where one matrix holds `fxp<F>` values and the other small integer coefficients. The result equals, bit for bit, the sum of the products computed in int64. The functions are called inside your own kernel: one warp computes one 16 × 8 product with 9 to 24 inputs and receives it in registers.

It is not a general GEMM and it does not emulate FP64. Whether it is faster than the plain int64 sum depends on the GPU and on the kernel around it; the INT8 form has not been timed yet, and no speedup is claimed. Measure it in your kernel. The interface may change.

## Method

This is a special case of the Ozaki scheme [1]: the values are split into digits, the products of the digits are exact in low precision, and their sums are recombined at their weights. The coefficients are small, so they need no splitting (or two INT8 numbers). The techniques are known: INT8 digits of int64 values times a constant integer matrix [3], unsigned lower digits [4, 5], splitting into INT8 for the Tensor Cores [2], and digits written directly as FP16 bit patterns, accumulators read as integers and the choice of the instruction by GPU [6].

| `engine` | Instruction | Digits |
|---|---|---|
| none, `tc::fp16` | HMMA | 5 or 6 of 10 bits |
| `tc::int8` | IMMA | 7 or 8 bytes |
| `tc::by_gpu` | INT8 on sm_89, sm_100 and sm_120, otherwise FP16 | as above |
| `tc::int8_half` | IMMA | 4 halves of 16 bits, both bytes of a half in one instruction |
| `tc::fp16_byte` | HMMA | 7 or 8 digits of 8 bits |

`tc::by_gpu` follows measured instruction rates, not timings of complete kernels.

## Example

```cpp
#include <fxp64/ozaki/gemm.cuh>
using namespace fxp64;
typedef fxp<48> X;
using MM = decltype(ozaki::size<16, 8, 16>() + ozaki::precision<X>() + ozaki::coefficient<ozaki::side::b>() + ozaki::digits<6>() +
                    ozaki::composition<ozaki::sum::wide>() + ozaki::function::mm() + ozaki::level::warp());
struct Coef { __host__ __device__ int operator()(int n, int k) const { return k == n ? -2 : k == n + 1 || k == n + 2 ? 1 : 0; } };   // c(output, input)

__global__ void k_product(const X* a, X* out) {                       // a[16][16], out[16][8]
  const int lane = threadIdx.x;
  const auto x = MM::split(lane, ozaki::make_tensor(a, {16, 1}));     // a(m, k) = a[16 m + k]
  X c[1][4];
  MM().execute({MM::make_coef(lane, ozaki::pack2, Coef())}, x, c);
  for (int r = 0; r < 4; ++r) out[8 * MM::row(lane, r) + MM::col(lane, r)] = c[0][r];
}
// host: if (!ozaki::coef_ok<MM>(Coef())) return 1;   k_product<<<1, 32>>>(a, out);
```

`lane` must run over all 32 lanes of the warp, all active. The descriptor parts are joined with `+`, as in cuBLASDx:

| Part | Meaning |
|---|---|
| `size<16, 8, K>` | C is 16 × 8, with K inputs, 8 < K ≤ 24 |
| `precision<fxp<F>>` | type of the values and of the result |
| `coefficient<side, CS, CMAX>` | `side::a` or `side::b` holds the coefficients. CS: the sum of the coefficients of each output (default 0). CMAX: bound of their magnitude, used by INT8 (default 2048; up to 127 halves the number of IMMA) |
| `digits<D>` | 5 or 6 |
| `composition<sum::wide>`, `<sum::pair>` | form of the recombination; `pair` needs fewer 64-bit additions but has a tighter limit |
| `engine<X>` | optional, last: the instruction |

`execute` takes several sets of coefficients for the same values. `execute_sum<M1, M2>(c1, x1, c2, x2, o)` computes A1 B1 + A2 B2 with one recombination.

## Conditions

**The kernel does not check them, and a violation gives wrong results without any error.** The true sum must fit in int64. P is the sum of the positive coefficients of one output, N that of the magnitudes of the negative ones; for `execute_sum`, both products count together.

| | FP16 | INT8 |
|---|---|---|
| Values, as the integer v · 2^F | in [−2^49, 2^49) for `digits<5>`, [−2^59, 2^59) for `digits<6>` | in [−2^55, 2^55) for `digits<5>`, any for `digits<6>` |
| Coefficients | integers, magnitude ≤ 2048 | integers, magnitude ≤ CMAX ≤ 32639 |
| Sum of the coefficients | exactly CS for every output | any |
| P and N | ≤ 2049; with `sum::pair` ≤ 1204 if CS = 0, otherwise ≤ 601 | no further limit |

With `tc::by_gpu`, satisfy the FP16 column.

`tc::int8_half` has the conditions of INT8, except that `digits<5>` with CMAX > 127 accepts any value. `tc::fp16_byte` has the conditions of FP16 on the coefficients, but with P and N ≤ 3279 for both compositions, and those of INT8 on the values. Placing the bytes of a value along the inner dimension, with the bytes of the constant in a Toeplitz matrix, is known [7]. Neither form has been timed.

- `coef_ok<M>(c)`, or `coef_ok<M1, M2>(c1, c2)` for `execute_sum`, checks the coefficients on the host.
- `#define FXP64_OZAKI_CHECK` before the include makes `split` print the value and stop the kernel if a value is out of range. For debugging only.

## Tested on

`tests/test_ozaki.cu` compares every form with int64 sums. It has been run on an RTX 4060 Laptop GPU (sm_89) only; for sm_100 and sm_103 the code compiles but this test has not been run. It needs sm_80 or later.

## References

1. K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications, Numerical Algorithms 59 (2012), 95–118, [doi:10.1007/s11075-011-9478-1](https://doi.org/10.1007/s11075-011-9478-1).
2. H. Ootomo, K. Ozaki, R. Yokota, DGEMM on Integer Matrix Multiplication Unit, [arXiv:2306.11975](https://arxiv.org/abs/2306.11975).
3. T. Ichimura, K. Fujita, M. Hori, M. Lalith, Low-ordered Orthogonal Voxel Finite Element with INT8 Tensor Cores for GPU-based Explicit Elastic Wave Propagation Analysis, [arXiv:2404.13683](https://arxiv.org/abs/2404.13683).
4. A. Schwarz et al., Guaranteed DGEMM Accuracy While Using Reduced Precision Tensor Cores Through Extensions of the Ozaki Scheme, [arXiv:2511.13778](https://arxiv.org/abs/2511.13778).
5. D. Lu, A. Maeder, M. Luisier, A. N. Ziogas, EmuGEMM: Fused Tensor Core Kernels for Precision Emulation in Matrix Multiplication, [arXiv:2606.25453](https://arxiv.org/abs/2606.25453).
6. S. Jayashankar et al., Celeritas: Architecture-Aware FHE Kernel Generation Across Diverse GPUs, [arXiv:2612.06132](https://arxiv.org/abs/2612.06132).
7. J. Tong et al., CROSS: Leveraging ASIC AI Chips for Homomorphic Encryption, [arXiv:2501.07047](https://arxiv.org/abs/2501.07047).

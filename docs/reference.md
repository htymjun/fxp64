# Function reference

English | [日本語](reference.ja.md)

A value v is held as the integer V = v · 2^F, where F is the number of fraction bits. One LSB is the integer 1, that is, 2^-F in value. No function checks for overflow. Every name is in the namespace `fxp64`.

`fxp64.cuh` includes the type `fxp<F>`, its accumulator `acc<F>` and the shifts. The tools for particular schemes are included separately.

| Header | Contents |
|---|---|
| `fxp64.cuh` | `fxp<F>` (`fxp.cuh`), `acc<F>` (`acc.cuh`) and the shifts (`fixed_point.cuh`) |
| `fft.cuh` | products with twiddle factors |
| `bfp.cuh` | exact 128-bit sums for the exponent of block floating point |
| `coef32.cuh` | products with coefficients of at most 31 bits, and `shl64` |
| `ozaki/gemm.cuh` | experimental: exact products on the Tensor Cores, described in [ozaki.md](ozaki.md) |

## Fraction bits in the type (`fxp.cuh`, included by `fxp64.cuh`)

`fxp<F>` holds the integer `v` = v · 2^F (1 ≤ F ≤ 62). F is a template argument, so the shift after a product is a constant and values with different F cannot be mixed. In every kernel compared, the operators compiled to the same SASS as the shifts below written out by hand (nvcc 12.9, sm_89 to sm_120). To choose F at run time, instantiate the code for each F and select one with a `switch`.

| Expression | Computes | Rounding |
|---|---|---|
| `to_fxp<F>(v)` (v: `double`) | v 2^F rounded to an integer, \|v\| < 2^(63-F) | nearest, ties to even (host and device) |
| `to_dble(a)` | a.v 2^-F as a `double` | exact if \|a.v\| < 2^53, otherwise nearest, ties to even (host and device) |
| `a + b`, `a - b`, `-a` | sum, difference, negation | exact (also on the host) |
| `k * a`, `a * k` (k: integer) | product with an integer | exact (also on the host) |
| `a * b` | `rshift_rnd((i128)a.v * b.v, F)` | to nearest, ties toward +∞ |
| `a * c`, `c * a` (c: `coef{m, e}`) | `rshift_rnd((i128)a.v * m, e)` | same |
| `quant(c, m, e)` | c rounded to m 2^-e, m a 31-bit integer (the `coef` of c) | host, c > 0 |

Each product rounds once, so `a * b * c` rounds twice and its bits depend on the order of the factors.

## Sums of products (`acc.cuh`, included by `fxp64.cuh`)

`acc<F>` holds s = a1 b1 + a2 b2 + ... + c1 + c2 + ... (a, b, c: `fxp<F>`). The products are added exactly in 128 bits (the value times 2^(2F)), and `to_fxp(s)` rounds once. The result is the exact sum rounded to nearest, so no other int64 result is closer; the error is at most 1/2 LSB whatever the number of terms, where `s = s + a * b` written out by hand rounds every product and its error grows to N/2 LSB for N products. The result does not depend on the order of the terms or of the threads. Every partial sum must stay below 2^(127-2F) in magnitude, and the result below 2^(63-F).

| Expression | Computes |
|---|---|
| `acc<F> s;` | s = 0 |
| `fma(s, a, b)`, `fms(s, a, b)` | s += a b, s -= a b |
| `s += c`, `s -= c` | s += c, s -= c (exact) |
| `to_fxp(s)` | s as `fxp<F>`, rounded to nearest, ties toward +∞ (`rshift_rnd`) |

`acc` saves the rounding and the shift of each product: about 27 → 22.5 SASS instructions per term (nvcc 12.5, sm_89, F = 40). On an RTX 4060 Laptop GPU (`bench/bench_acc.cu` of commit 1e28970, since removed; F = 40, two runs) it took 0.77 to 0.89 times the time of `s = s + a * b` in sums of values held in registers, and 0.86 times in a 17-point stencil; a stencil of up to 9 points over global memory was limited by memory and took the same time with both.

## Shifts (`fixed_point.cuh`, included by `fxp64.cuh`)

| Function | Computes | Conditions |
|---|---|---|
| `rshift_rnd(x, s)`, `rshift_rnd64(x, s)` | x / 2^s to nearest (ties toward +∞), in 128 and 64 bits | a left shift if `s <= 0` (mod 2^128 or 2^64, also for negative x) |
| `rshift_rne64(x, s)` | x / 2^s to nearest (ties to even) | same |

## FFT (`fft.cuh`)

| Function | Computes | Conditions |
|---|---|---|
| `q62_mul(w, x)` | w x / 2^62, with an error of at most 1.5 LSB | \|w\| ≤ 2^62, \|x\| < 2^62 |
| `q62_cmul(wr, wi, xr, xi, yr, yi)` | complex product / 2^62, with an error of at most 2.5 LSB per component | \|w\| = 2^62, `q62_ok(wi)`, \|xr\|, \|xi\| < 2^62 |
| `q62_ok(w)` | whether w can be the imaginary part of a factor in `q62_cmul` | host |

For the scaling between stages, use `rshift_rne64`: with a 1-bit shift half of the values are ties, and rounding them always up would add a bias.

## Block floating point (`bfp.cuh`)

| Function | Computes | Conditions |
|---|---|---|
| `abs128(x)` | \|x\| in 128 bits | x ≠ INT64_MIN |
| `warp_sum128(v)` | sum over the 32 lanes of a warp (exact) | all 32 lanes active |
| `atomic_add128(p, v)` | addition to a 128-bit number in global memory (exact) | read the result only after all additions have finished |
| `bitlen128(x)` | bit length of x | x ≥ 0 |

## Coefficients of at most 31 bits (`coef32.cuh`)

| Function | Computes | Conditions |
|---|---|---|
| `mul6432(x, k)` | floor(x k / 2^32) | 0 ≤ k < 2^31 |
| `shl64(x, s)` | x · 2^s (mod 2^64), also for negative x; scales the operands of `mul6432` | 0 ≤ s ≤ 63 |
| `quant(x, qb, step)` | x rounded to a significand of at most qb bits; `step` receives the rounding step | host, x > 0 |
| `kexp(c)`, `kval(c, j)` | j and k = c 2^j in [2^30, 2^31), the coefficient of `mul6432` | host; `kval` stops the program if k is not such an integer |

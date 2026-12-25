# Function reference

English | [日本語](reference.ja.md)

A value v is held as the integer V = v · 2^F, where F is the number of fraction bits. One LSB is the integer 1, that is, 2^-F in value. No function checks for overflow. Every name is in the namespace `fxp64`.

## Arithmetic (`fxp64.cuh`)

| Function | Computes | Conditions |
|---|---|---|
| `rshift_rnd(x, s)`, `rshift_rnd64(x, s)` | x / 2^s to nearest (ties toward +∞) | a left shift if `s <= 0` |
| `rshift_rne64(x, s)` | x / 2^s to nearest (ties to even) | same |
| `shl64(x, s)` | x · 2^s (mod 2^64) | 0 ≤ s ≤ 63 |
| `mul6432(x, k)` | floor(x k / 2^32) | 0 ≤ k < 2^31 |
| `div6_rne(s)` | s / 6 to nearest (ties to even) | |
| `bitlen128(x)` | bit length of x | x ≥ 0 |
| `q62_mul(w, x)` | w x / 2^62, with an error of at most 1.5 LSB | \|w\| ≤ 2^62, \|x\| < 2^62 |
| `q62_cmul(wr, wi, xr, xi, yr, yi)` | complex product / 2^62, with an error of at most 2.5 LSB per component | \|w\| = 2^62, `q62_ok(wi)`, \|xr\|, \|xi\| < 2^62 |
| `abs128`, `warp_sum128`, `atomic_add128` | absolute value, sum over a warp, addition to global memory (128 bits, exact) | read the result of `atomic_add128` only after all additions have finished |
| `quant`, `kexp`, `kval` | rounding of coefficients, and the integer passed to `mul6432` | host, coefficient > 0 |

There are two forms of `quant`. `quant(c, m, e)` rounds c to m 2^-e, where m is a 31-bit integer. `quant(x, qb, step)` returns x rounded to a significand of at most qb bits and stores the rounding step in `step`. From such a value, `j = kexp(c)` and `k = kval(c, j)` give the coefficient k = c 2^j of `mul6432`.

## Fraction bits in the type (`fxp.cuh`, included by `fxp64.cuh`)

`fxp<F>` holds the integer `v` = v · 2^F (1 ≤ F ≤ 62). F is a template argument, so the shift after a product is a constant and values with different F cannot be mixed. In every kernel compared, the operators compiled to the same SASS as the functions above written out by hand (nvcc 12.9, sm_89 to sm_120). To choose F at run time, instantiate the code for each F and select one with a `switch`.

| Expression | Computes | Rounding |
|---|---|---|
| `to_fxp<F>(v)` (v: `double`) | v 2^F rounded to an integer, \|v\| < 2^(63-F) | nearest, ties to even (host and device) |
| `to_dble(a)` | a.v 2^-F as a `double` | exact if \|a.v\| < 2^53, otherwise nearest, ties to even (host and device) |
| `a + b`, `a - b`, `-a` | sum, difference, negation | exact (also on the host) |
| `k * a`, `a * k` (k: integer) | product with an integer | exact (also on the host) |
| `a * b` | `rshift_rnd((i128)a.v * b.v, F)` | to nearest, ties toward +∞ |
| `a * c`, `c * a` (c: `coef{m, e}`, from `quant`) | `rshift_rnd((i128)a.v * m, e)` | same |

Each product rounds once, so `a * b * c` rounds twice and its bits depend on the order of the factors.

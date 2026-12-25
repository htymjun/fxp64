# Function reference

English | [日本語](reference.ja.md)

A value v is held as the integer V = v · 2^F, where F is the number of fraction bits. One LSB is the integer 1, that is, 2^-F in value. No function checks for overflow.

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

## Exponent in the type (`scaled_cnl.cuh`)

This form uses CNL's `scaled_integer`. The value is rep 2^E, with E fixed at compile time. Link the CMake target `fxp64::cnl`, which adds C++20 and `--expt-relaxed-constexpr`.

| Name | Meaning |
|---|---|
| `fx::s64<E>` | the one-word type; `+`, `-` and products with small integers are CNL's operators |
| `fx::wrap<E>(r)`, `fx::rep(x)` | from an integer to the type, and back |
| `fx::mulhi(a, b)` | a b 2^-64, rounded down; the exponent becomes Ea + Eb + 64 |
| `fx::round_shr<S>(x)` | right shift by S bits to nearest (ties toward +∞, S ≥ 1); the exponent becomes E + S |

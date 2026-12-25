# Tutorial: the diffusion equation in int64

English | [日本語](README.ja.md)

This tutorial solves the 1-D diffusion equation ∂q/∂t = ν ∂²q/∂x² (periodic boundaries) in int64 fixed point. The code is [heat.cu](heat.cu), and the difference scheme is

```
f_{i+1/2} = c (q_{i+1} - q_i),  c = ν Δt / h²
q_i <- q_i + f_{i+1/2} - f_{i-1/2}
```

## 1. Choose the number of fraction bits

A value v is held as the integer V = v · 2^F. With F = 48 the range is |v| < 2^15 and the step (LSB) is 2^-48 ≈ 3.6e-15. Overflow is not checked, so choose F such that |V| < 2^63 holds for every value, including intermediate sums.

```cpp
h[i] = llrint(ldexp(v, F));      // value to integer
v = ldexp((double)h[i], -F);     // integer to value
```

## 2. Round the coefficient

The coefficient c is rounded to m 2^-e, a 31-bit integer m times a power of two.

```cpp
long long m; int e;
quant(0.2, m, e);                // 0.2 -> 1717986918 x 2^-33
```

This moves c slightly (by at most 2^-31 in relative terms). Use the rounded c when comparing with an exact solution.

## 3. Subtract, multiply, and round once

```cpp
i64 flux(i64 a, i64 b, long long m, int e) { return (i64)rshift_rnd((i128)(b - a) * m, e); }
```

`b - a` is an integer subtraction, so it is exact. The product of a 64-bit value and the 31-bit m fits exactly in 128 bits. The only rounding is the final `rshift_rnd`.

If the 128-bit product is too expensive, `mul6432` can be used instead (see the [function reference](../docs/reference.md)), but it rounds down.

## 4. Check conservation

The flux f through a face is rounded first, and then the same integer is added on one side and subtracted on the other. The rounding errors therefore always cancel in the total, and the sum of q does not change by a single bit. In floating point this does not hold in general, because every addition rounds.

## 5. Run it

```bash
build/tutorial_heat
```

```
c = 1717986918 x 2^-33 = 0.19999999995343387
amplitude after 10000 steps: 0.149876
max error: 2.68e-14 (LSB = 3.55e-15)
sum of q: unchanged, bit for bit
```

`max error` is the difference from the exact solution of the difference scheme: the rounding accumulated over 10000 steps.

## Things to try

- Change F to 40. The error grows, but the sum still does not change.
- Instead of `flux`, round `c (q_{i+1} - 2 q_i + q_{i-1})` at each point. The accuracy is about the same, but the sum is no longer conserved.

# Tutorial: the basics

English | [日本語](README.ja.md)

This tutorial converts numbers to int64 fixed point, adds them, multiplies them and sums them, with the type `fxp<F>`. The code is [basics.cu](basics.cu).

## 1. Convert

Fixed point stores a value v as the integer v · 2^F. Here F = 48. `fxp<F>` holds that integer in its member `v`; F is part of the type, so the program cannot mix values with different F.

```cpp
using namespace fxp64;   // every name of the library is in fxp64
constexpr int F = 48;
typedef fxp<F> X;
const X a = to_fxp<F>(1.5);    // v 2^F, rounded to the nearest integer (ties to even)
double v = to_dble(a);       // back to a double
```

`to_dble` is exact as long as |`a.v`| < 2^53; beyond that it rounds to the 53 bits of a `double`. Both functions work on the host and on the GPU.

1.5 becomes 1.5 · 2^48 = 422212465065984. The smallest step is 2^-48 ≈ 3.6e-15, and the range is |v| < 2^15 = 32768. Overflow is not checked, so keep every value inside the range.

## 2. Add

`+` adds the integers. There is no rounding.

```cpp
a + b
```

## 3. Multiply two values

```cpp
a * b
```

The product of the two integers has 2F = 96 fraction bits. The operator computes it in 128 bits, then shifts it right by F bits to return to F fraction bits, rounding to nearest. This is the only rounding. Written out, it is `(i64)rshift_rnd((i128)a.v * b.v, F)`, and in every kernel compared it compiled to the same instructions.

## 4. Multiply by a coefficient

`quant` turns a constant into a 31-bit integer m times 2^-e, held in a `coef`. The product multiplies by m, then shifts by e with rounding.

```cpp
coef c;
quant(0.1, c.m, c.e);   // on the host
a * c                   // on the GPU
```

m has only 31 bits, so 0.1 becomes 0.0999999999767. The relative change is at most 2^-31. Where this matters, multiply by `to_fxp<F>(0.1)` as in step 3.

## 5. Sum in any order

The program adds the same one million numbers forward, backward, and on the GPU, where the order of the threads is not fixed. The `double` sums differ in the last digits. The fixed-point sums are identical, because integer addition does not round. `atomicAdd` takes integers, so the GPU adds the member `v`.

## Run it

Build as described in the [README](../README.md), then run:

```bash
build/tutorial_basics
```

```
1.5  -> 422212465065984
0.25 -> 70368744177664
1.5 + 0.25 = 1.75
1.5 * 0.25 = 0.375
0.1 -> 1717986918 x 2^-34 = 0.0999999999767169
1.5 * 0.1  = 0.149999999965075
double, forward   14.392726722864989
double, backward  14.392726722865772
int64,  forward   4051192419121482
int64,  backward  4051192419121482
int64,  GPU       4051192419121482
```

The other functions are listed in the [function reference](../docs/reference.md).

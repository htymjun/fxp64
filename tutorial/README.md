# Tutorial: the basics

English | [日本語](README.ja.md)

This tutorial converts numbers to int64 fixed point, adds them, multiplies them and sums them. The code is [basics.cu](basics.cu).

## 1. Convert

Fixed point stores a value v as the integer v · 2^F. Here F = 48.

```cpp
i64 to_fixed(double v) { return llrint(ldexp(v, F)); }
double to_value(i64 V) { return ldexp((double)V, -F); }
```

1.5 becomes 1.5 · 2^48 = 422212465065984. The smallest step is 2^-48 ≈ 3.6e-15, and the range is |v| < 2^15 = 32768. Overflow is not checked, so keep every value inside the range.

## 2. Add

Add the integers. There is no rounding.

```cpp
a + b
```

## 3. Multiply two values

The product of two integers has 2F = 96 fraction bits. Compute it in 128 bits, then shift right by F bits to return to F fraction bits. `rshift_rnd` shifts and rounds to nearest.

```cpp
(i64)rshift_rnd((i128)a * b, F)
```

## 4. Multiply by a coefficient

`quant` turns a constant into a 31-bit integer m times 2^-e. Multiply by m, then shift by e.

```cpp
long long m; int e;
quant(0.1, m, e);                 // on the host
(i64)rshift_rnd((i128)a * m, e)   // on the GPU
```

m has only 31 bits, so 0.1 becomes 0.0999999999767. The relative change is at most 2^-31. Where this matters, multiply by `to_fixed(0.1)` as in step 3.

## 5. Sum in any order

The program adds the same one million numbers forward, backward, and on the GPU, where the order of the threads is not fixed. The `double` sums differ in the last digits. The int64 sums are identical, because integer addition does not round.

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

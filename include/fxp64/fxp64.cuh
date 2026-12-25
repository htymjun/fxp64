// The type fxp<F>, its accumulator acc<F> and the shifts they use. Every name is in the namespace fxp64.
// The tools for particular schemes are included separately: fft.cuh (FFT), bfp.cuh (block floating point),
// coef32.cuh (products with 31-bit coefficients and shl64).
#pragma once
#include "fixed_point.cuh"
#include "fxp.cuh"
#include "acc.cuh"

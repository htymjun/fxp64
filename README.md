# fxp64

English | [日本語](README.ja.md)

A header-only CUDA C++ library for int64 fixed-point arithmetic.

A value v is held as the integer V = v · 2^F. Integer additions, and sums with integer coefficients, are exact as long as they do not overflow; rounding happens only at fixed places (shifts and high-word products). The result is therefore the same, bit for bit, whatever the order of the sums or of the threads. Overflow is not checked.

| Path | Contents |
|---|---|
| `include/fxp64/` | The implementation. Include `fxp64.cuh`; `fft.cuh`, `bfp.cuh` and `coef32.cuh` separately when needed |
| `include/fxp64/ozaki/` | Experimental: exact products with small integer coefficients on the Tensor Cores ([docs/ozaki.md](docs/ozaki.md)) |
| [docs/reference.md](docs/reference.md) | List of functions and their conditions |
| [tutorial/](tutorial/README.md) | The very basics: convert, add, multiply, sum |
| `tests/` | Tests against exact results from `__int128` |

## Dependencies

The library needs only CUDA (C++17; C++20 for `ozaki/`). It has no other dependency.

## Usage

```cmake
add_subdirectory(submodules/fxp64)
target_link_libraries(app PRIVATE fxp64::fxp64)
```

Every name of the library is in the namespace `fxp64`. Operators and `to_dble` are found without the prefix (argument-dependent lookup); write `fxp64::fxp<F>`, `fxp64::quant` and so on, or `using namespace fxp64;` in a `.cu` file.

## Running the tests and the tutorial

CUDA 12.9 or later, cmake 3.24 or later and a GPU are required.

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

## Comparison with cuDF

[RAPIDS cuDF](https://github.com/rapidsai/cudf) also has an integer fixed-point type for device code, `numeric::fixed_point` (`decimal32`, `decimal64`, `decimal128`). Both store an integer, so additions are exact and do not depend on the order, and neither checks overflow in release builds. They differ in what the exponent is and in how products round.

| | cuDF `fixed_point` | fxp64 `fxp<F>` |
|---|---|---|
| Purpose | decimal columns of data frames (SQL `DECIMAL`) | numerical kernels whose results must be the same bit for bit |
| Base | 10 (2 is also available) | 2 |
| Exponent | a run-time member `scale`: value = rep · 10^scale | a template argument F: value = v · 2^-F |
| Exponent of a product | the sum of the operands' scales | F, unchanged |
| Product | in the same integer type, without rounding; can overflow | in 128 bits, rounded once back to F |
| Rounding (rescaling, division) | toward zero | to nearest, ties toward +∞ (`rshift_rne64` rounds ties to even) |

In a time-stepping loop, each cuDF product adds up the fraction digits of its operands, so the integer overflows within a few steps unless the value is rescaled, and each rescaling truncates toward zero, a bias with the same sign at every step. fxp64 keeps F fixed and rounds to nearest. The cuDF column is based on `cpp/include/cudf/fixed_point/fixed_point.hpp` (branch-25.02).

# fxp64

English | [日本語](README.ja.md)

A header-only CUDA C++ library for int64 fixed-point arithmetic.

A value v is held as the integer V = v · 2^F. Integer additions, and sums with integer coefficients, are exact as long as they do not overflow; rounding happens only at fixed places (shifts and high-word products). The result is therefore the same, bit for bit, whatever the order of the sums or of the threads. Overflow is not checked.

| Path | Contents |
|---|---|
| `include/fxp64/` | The implementation. Include `fxp64.cuh`; only the form that uses the CNL type is separate, in `scaled_cnl.cuh` |
| [docs/reference.md](docs/reference.md) | List of functions and their conditions |
| [tutorial/](tutorial/README.md) | Learn the library by solving the 1-D diffusion equation |
| `tests/` | Tests against exact results from `__int128` |
| `submodules/cnl/` | [CNL](https://github.com/johnmcfarlane/cnl) (git submodule), used only by `scaled_cnl.cuh` |

## Usage

```cmake
add_subdirectory(submodules/fxp64)
target_link_libraries(app PRIVATE fxp64::fxp64)   # fxp64::cnl to use scaled_cnl.cuh as well (C++20)
```

## Running the tests and the tutorial

CUDA 12.9 or later, cmake 3.24 or later and a GPU are required.

```bash
git submodule update --init
```

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

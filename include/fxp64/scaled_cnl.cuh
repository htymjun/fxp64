// int64 fixed point with the exponent in the type (optional; uses CNL's scaled_integer).
//
// The value is rep 2^E. E is a template argument, so only the 64-bit rep exists at run time.
// CNL (submodules/cnl, Boost Software License 1.0) has no __device__ annotations, but it is constexpr throughout and
// works with nvcc's --expt-relaxed-constexpr and C++20 (the CMake target fxp64::cnl adds both).
// The operators (+, -, negation, product with a small integer) are CNL's own. Two operations are added as functions:
//   mulhi(a, b)            a b 2^-64, rounded down: power<Ea> x power<Eb> -> power<Ea + Eb + 64>
//   round_shr<S>(x)        (x + 2^(S-1)) >> S: power<E> -> power<E + S> (ties toward +inf, S >= 1)
#pragma once
#include <cuda_runtime.h>
#include <cnl/scaled_integer.h>

namespace fx {
template <int E> using s64 = cnl::scaled_integer<long long, cnl::power<E>>;

template <int E> __device__ __forceinline__ s64<E> wrap(long long r) { return cnl::from_rep<s64<E>, long long>{}(r); }
template <int E> __device__ __forceinline__ long long rep(s64<E> x) { return cnl::_impl::to_rep(x); }

template <int Ea, int Eb>
__device__ __forceinline__ s64<Ea + Eb + 64> mulhi(s64<Ea> a, s64<Eb> b) { return wrap<Ea + Eb + 64>(__mul64hi(rep(a), rep(b))); }

template <int S, int E>
__device__ __forceinline__ s64<E + S> round_shr(s64<E> x) { return wrap<E + S>((rep(x) + (1LL << (S - 1))) >> S); }
}  // namespace fx

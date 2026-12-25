// 指数を型に持つ int64 の固定小数点（CNL の scaled_integer を使う．任意）．
//
// 値は rep 2^E で，指数 E はテンプレート引数なので，実行時に持つのは 64 bit の rep だけである．
// CNL（submodules/cnl，Boost Software License 1.0）には __device__ の指定がないが，すべて constexpr なので，
// nvcc の --expt-relaxed-constexpr と C++20 で使える（CMake の fxp64::cnl がこの指定を加える）．
// 演算子（+，-，符号の反転，小さい整数との積）は CNL のものをそのまま使い，CNL にない演算を関数で足す：
//   mulhi(a, b)            a b 2^-64 の切り捨て：power<Ea> x power<Eb> -> power<Ea + Eb + 64>
//   round_shr<S>(x)        (x + 2^(S-1)) >> S：power<E> -> power<E + S>（半分は +∞ 方向，S >= 1）
//   rdiv4(x)，rdiv3(x)     x / 4，x / 3 の最近接（単位は同じ．rdiv4 は半分を +∞ 方向へ丸める）
//   mulhi_shl<E>(u, e, k)  (u << e) k 2^-64．e は実行時のシフトで，結果の指数が E になるように選ぶ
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

template <int E> __device__ __forceinline__ s64<E> rdiv4(s64<E> x) { return wrap<E>((rep(x) + 2) >> 2); }

template <int E> __device__ __forceinline__ s64<E> rdiv3(s64<E> x) {
  const long long a = rep(x);
  return wrap<E>((a + (a >= 0 ? 1 : -1)) / 3);
}

template <int E, int Eu, int Ek>
__device__ __forceinline__ s64<E> mulhi_shl(s64<Eu> u, int e, s64<Ek> k) { return wrap<E>(__mul64hi(rep(u) << e, rep(k))); }
}  // namespace fx

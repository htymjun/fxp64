// 固定小数点（int64）の演算：丸めつきの右シフト，64 x 32 bit の積，6 で割る丸め．
//
// 状態は int64 の整数で持つ．足し算と整数係数の差分の和は厳密で，丸めは係数を掛けたあとの
// シフトだけで起きる．丸めの位置を固定しているので，結果は和の順序やスレッドの実行順によらない．
#pragma once
#include <cuda_runtime.h>

typedef long long i64;
typedef __int128 i128;

// ---------------------------------------------------------------- 丸めつきの右シフト
// 最近接への丸め（ちょうど半分は +∞ 方向）．s <= 0 のときは左シフトで，丸めは起きない．
__device__ __forceinline__ i128 rshift_rnd(i128 x, int s) {
  if (s <= 0) return x << (-s);
  return (x + ((i128)1 << (s - 1))) >> s;
}
__device__ __forceinline__ i64 rshift_rnd64(i64 x, int s) {
  if (s <= 0) return x << (-s);
  return (x + (1LL << (s - 1))) >> s;
}
// ちょうど半分を偶数へ丸める版．FFT の桁合わせに使う．1 bit のシフトでは値の半分がちょうど半分になるので，常に上へ
// 丸めると平均 1/4 LSB の偏りが全成分に同じ符号で入り，逆変換で原点の 1 点に集まる
__device__ __forceinline__ i64 rshift_rne64(i64 x, int s) {
  if (s <= 0) return x << (-s);
  const i64 h = 1LL << (s - 1), y = x + h, r = y >> s;
  return r - ((y & (2 * h - 1)) == 0 ? (r & 1) : 0);
}
// 負の値も未定義動作なしで左へずらす
__device__ __forceinline__ long long shl64(long long x, int s) { return (long long)((unsigned long long)x << s); }

// |x| の bit 長（0 なら 0）．ブロック浮動小数点の指数を決めるのに使う
__device__ __forceinline__ int bitlen128(i128 x) {
  unsigned long long hi = (unsigned long long)((unsigned __int128)x >> 64), lo = (unsigned long long)x;
  return hi ? 128 - __clzll((long long)hi) : (lo ? 64 - __clzll((long long)lo) : 0);
}

// ---------------------------------------------------------------- 64 x 32 bit の積
// floor(x k / 2^32)，0 <= k < 2^31．係数を 31 bit に丸めてある（coef_quant.cuh）ので，64 x 64 bit の
// 上位積（__mul64hi）より少ない命令で済む：IMAD.WIDE（上位語は符号つき） + IMAD.HI.U32 + 加算
__device__ __forceinline__ long long mul6432(long long x, unsigned k) {
  const int xh = (int)(x >> 32);
  const unsigned xl = (unsigned)x;
  return (long long)xh * (long long)(int)k + (long long)__umulhi(xl, k);
}

// ---------------------------------------------------------------- s / 6 の最近接整数（半分は偶数へ）
// floor((s + 3) / 6) を求め，ちょうど半分だったときだけ偶数の側へ戻す．RK4 の最後の段で使う
__device__ __forceinline__ long long div6_rne(long long s) {
  const long long t = s + 3;
  long long qd = t / 6, rm = t - qd * 6;
  if (rm < 0) { qd -= 1; rm += 6; }
  if (rm == 0 && (qd & 1)) qd -= 1;
  return qd;
}

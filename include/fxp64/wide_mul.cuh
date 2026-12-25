// 回転因子（Q62，値は w 2^-62，|w| <= 1）と int64 の積．32 bit ずつの積和で求める．
//
// x = xh 2^32 + xl（xl も符号つき）と分け，xl wl の項だけ捨てる．捨てる項は符号つきなので偏らない．
// 厳密な積（128 bit）との差は，結果の LSB で，実数の積（q62_mul）が 1.5 以下，複素数の積（q62_cmul）が 2.5 以下．
// 前提：|x| < 2^62．複素数では，回転因子の絶対値が 1 で，回転因子の虚部の下位の語が -2^31 でないこと（q62_ok で確かめる）
#pragma once
#include <cuda_runtime.h>

// a b + c（32 x 32 -> 64 bit の符号つきの積和．IMAD.WIDE）
__device__ __forceinline__ long long mad_wide(int a, int b, long long c) {
  long long r;
  asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
  return r;
}
// v = h 2^32 + l（l は符号つき）
__device__ __forceinline__ void split32(long long v, int& h, int& l) { l = (int)v; h = (int)((v + 0x80000000LL) >> 32); }

// 実数の積 w x 2^-62
__device__ __forceinline__ long long q62_mul(long long w, long long x) {
  int wh, wl, xh, xl;
  split32(w, wh, wl); split32(x, xh, xl);
  const long long m = mad_wide(xh, wl, mad_wide(xl, wh, 1LL << 29)), h = mad_wide(xh, wh, 0);
  return (h << 2) + (m >> 30);
}
// 複素数の積 (wr + i wi)(xr + i xi) 2^-62．
// 符号を変えるのは回転因子の側だけにする．データの下位の語は -2^31 になりうるので（末尾に 0 が並ぶ値），int のまま
// 符号を変えるとあふれる
__device__ __forceinline__ void q62_cmul(long long wr, long long wi, long long xr, long long xi, long long& yr, long long& yi) {
  int ch, cl, sh, sl, ah, al, bh, bl;
  split32(wr, ch, cl); split32(wi, sh, sl); split32(xr, ah, al); split32(xi, bh, bl);
  const long long half = 1LL << 29;
  const long long m1 = mad_wide(ah, cl, mad_wide(al, ch, mad_wide(bh, -sl, mad_wide(bl, -sh, half))));
  const long long h1 = mad_wide(ah, ch, mad_wide(bh, -sh, 0));
  const long long m2 = mad_wide(ah, sl, mad_wide(al, sh, mad_wide(bh, cl, mad_wide(bl, ch, half))));
  const long long h2 = mad_wide(ah, sh, mad_wide(bh, ch, 0));
  yr = (h1 << 2) + (m1 >> 30);
  yi = (h2 << 2) + (m2 >> 30);
}
// 回転因子の表を作るときの検査（ホスト）．偽なら q62_cmul の虚部には使えない
static inline bool q62_ok(long long w) { return (unsigned)w != 0x80000000u; }

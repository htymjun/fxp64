// 係数を「31 bit 以下の整数 x 2 の冪」に丸める（ホスト側）．
//
// Δt，ν，c^2 そのものをわずかに動かし，差分式に現れる係数（例：Δt / 60h）を m 2^-e で厳密に表せる値に
// する．どの数の形式も同じ丸めた係数を使うので，形式どうしの差は演算の丸めだけになる．
// 入力を動かした幅（刻み）は，使う側が必ず印字する．
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>

// c を m 2^-e（m < 2^31）に丸める．整数 m と指数 e を返す
static inline void quant(double c, long long& m, int& e) {
  int e2; frexp(c, &e2);
  e = 31 - e2;
  m = llrint(ldexp(c, e));
  if (m >= (1LL << 31)) { m >>= 1; e -= 1; }
}
// x を仮数 qb bit 以下の値に丸める．step には丸めの刻み 2^e を返す
static inline double quant(double x, int qb, double& step) {
  int e = ilogb(x) - (qb - 1);
  double m = nearbyint(ldexp(x, -e));
  if (m >= ldexp(1.0, qb)) { m *= 0.5; ++e; }
  step = ldexp(1.0, e);
  return ldexp(m, e);
}
// 仮数 31 bit 以下の c について，k = c 2^j が [2^30, 2^31) の整数になる j と k（mul6432 の係数）
static inline int kexp(double c) { return 30 - ilogb(c); }
static inline unsigned kval(double c, int j) {
  const double k = ldexp(c, j);
  if (k != floor(k) || k < ldexp(1.0, 30) || k >= ldexp(1.0, 31)) {
    printf("  coefficient %.17g: k = %.17g not an integer in [2^30, 2^31)\n", c, k);
    exit(1);
  }
  return (unsigned)k;
}

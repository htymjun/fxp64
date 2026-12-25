# 関数の一覧

[English](reference.md) | 日本語

値 v を整数 V = v · 2^F で持つ（F：小数部の bit 数）．LSB は整数の 1，つまり値の 2^-F である．どの関数もあふれを検査しない．

## 演算（`fxp64.cuh`）

| 関数 | 計算するもの | 条件 |
|---|---|---|
| `rshift_rnd(x, s)`，`rshift_rnd64(x, s)` | x / 2^s の最近接（半分は +∞ の方向） | `s <= 0` なら左シフト |
| `rshift_rne64(x, s)` | x / 2^s の最近接（半分は偶数へ） | 同上 |
| `shl64(x, s)` | x · 2^s（mod 2^64） | 0 ≤ s ≤ 63 |
| `mul6432(x, k)` | floor(x k / 2^32) | 0 ≤ k < 2^31 |
| `div6_rne(s)` | s / 6 の最近接（半分は偶数へ） | |
| `bitlen128(x)` | x の bit 長 | x ≥ 0 |
| `q62_mul(w, x)` | w x / 2^62．誤差は 1.5 LSB 以下 | \|w\| ≤ 2^62，\|x\| < 2^62 |
| `q62_cmul(wr, wi, xr, xi, yr, yi)` | 複素数の積 / 2^62．1 成分の誤差は 2.5 LSB 以下 | \|w\| = 2^62，`q62_ok(wi)`，\|xr\|，\|xi\| < 2^62 |
| `abs128`，`warp_sum128`，`atomic_add128` | 絶対値，warp の中の和，大域メモリへの加算（128 bit，厳密） | `atomic_add128` の結果は，全部の加算が終わってから読む |
| `quant`，`kexp`，`kval` | 係数の丸めと，`mul6432` に渡す整数 | ホスト，係数 > 0 |

`quant` は 2 つある．`quant(c, m, e)` は c を m 2^-e（m は 31 bit の整数）に丸める．`quant(x, qb, step)` は x を仮数 qb bit 以下の値に丸めて返し，`step` に丸めの刻みを入れる．後者の値から，`j = kexp(c)`，`k = kval(c, j)` で `mul6432` の係数 k = c 2^j を作る．

## 指数を型に持つ形（`scaled_cnl.cuh`）

CNL の `scaled_integer` を使う．値は rep 2^E で，E はコンパイル時に決まる．CMake の `fxp64::cnl` をリンクする（C++20 と `--expt-relaxed-constexpr` が付く）．

| 名前 | 内容 |
|---|---|
| `fx::s64<E>` | 1 語の型．`+`，`-`，小さい整数との積は CNL の演算子 |
| `fx::wrap<E>(r)`，`fx::rep(x)` | 整数から型へ，型から整数へ |
| `fx::mulhi(a, b)` | a b 2^-64 の切り捨て．指数は Ea + Eb + 64 |
| `fx::round_shr<S>(x)` | S bit 右へずらす最近接の丸め（半分は +∞ の方向，S ≥ 1）．指数は E + S |

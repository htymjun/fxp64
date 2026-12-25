# fxp64

int64 の固定小数点の演算を集めた，CUDA C++ のヘッダだけのライブラリである．

値 v を整数 V = v · 2^F で持つ．整数の足し算と，整数の係数の積和は，あふれないかぎり厳密で，丸めは決まった位置（シフトと上位の積）でだけ起きる．したがって，結果は和の順序やスレッドの実行順によらず，bit まで決まる．あふれの検査はしない．

## 構成

| パス | 内容 |
|---|---|
| `include/fxp64/fixed_point.cuh` | 丸めつきのシフト，64 × 32 bit の積，6 で割る丸め，bit 長 |
| `include/fxp64/wide_mul.cuh` | Q62 の回転因子と int64 の積（実数，複素数） |
| `include/fxp64/wide_sum.cuh` | 絶対値の和を 128 bit で求める部品（ブロック浮動小数点の桁合わせ用） |
| `include/fxp64/coef_quant.cuh` | 係数を「31 bit 以下の整数 × 2 の冪」に丸める（ホスト） |
| `include/fxp64/fxp64.cuh` | 上の 4 つをまとめて取り込む |
| `include/fxp64/scaled_cnl.cuh` | 指数を型に持つ形（`fx::s64<E>`）．CNL を使う |
| `tests/` | `__int128` の正解と比べる検査 |
| `submodules/cnl/` | [CNL](https://github.com/johnmcfarlane/cnl)（git submodule．Boost Software License 1.0）．書き換えない |

CNL が要るのは `scaled_cnl.cuh` だけである．

## 関数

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

## 使い方

```bash
git submodule update --init submodules/cnl
```

CMake では `add_subdirectory` で取り込む．

```cmake
add_subdirectory(submodules/fxp64)
target_link_libraries(app PRIVATE fxp64::fxp64)   # CNL の型も使うなら fxp64::cnl（C++20）
```

```cpp
#include <fxp64/fxp64.cuh>

// ホスト：係数 c を m 2^-e に丸める
long long m; int e;
quant(c, m, e);
// デバイス：q += c s（s は整数の係数の差分の和．最後に 1 回だけ丸める）
q += (i64)rshift_rnd((i128)s * m, e);
```

## 検査

CUDA 12.9 以上（HPC SDK 25.5 以上），cmake 3.24 以上と GPU が要る．計時はしない．

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

## 由来

非圧縮流れのベンチマーク laplacian_tc から，2026-12-25 に演算の部分を切り出した．元にしたのは，コミット `6eb42ce` に，未コミットだった第 35 ラウンドの変更を加えた版である．

| このリポジトリ | 元のファイル | 変えた所 |
|---|---|---|
| `fixed_point.cuh`，`coef_quant.cuh` | `incomp/src/common/` の同名のファイル | コメントだけ |
| `wide_mul.cuh` | `incomp/src/proj/fast_arith.cuh`，`y_recur.cuh` | FFT の型 `Cx<F1>` をやめ，`long long` を受け取る関数にした |
| `wide_sum.cuh` | `incomp/src/proj/fx_normalize.cuh`，`fft_fused.cuh` | コメントだけ |
| `scaled_cnl.cuh` | `incomp/legacy/src/fx_cnl.cuh` | コメントと `#include` だけ |

`fxp64.cuh` の関数を呼ぶ小さなカーネル 2 つで，元のヘッダを使ったものと SASS が一致することを sm_89，100，103 で確かめた（nvcc 12.9）．

RK4 の更新，差分，FFT，Tensor Core での和は，解法の側の部品なので含めていない．

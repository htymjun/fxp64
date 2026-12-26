# fxp64

[English](README.md) | 日本語

int64 の固定小数点の演算を集めた，CUDA C++ のヘッダだけのライブラリである．

値 v を整数 V = v · 2^F で持つ．整数の足し算と，整数の係数の積和は，あふれないかぎり厳密で，丸めは決まった位置（シフトと上位の積）でだけ起きる．したがって，結果は和の順序やスレッドの実行順によらず，bit まで決まる．あふれの検査はしない．

| パス | 内容 |
|---|---|
| `include/fxp64/` | 実装．`fxp64.cuh` を include する．`fft.cuh`，`bfp.cuh`，`coef32.cuh` は必要なときに別に include する |
| `include/fxp64/ozaki/` | 試験的な部品：小さな整数の係数との厳密な積を Tensor Core で求める（[docs/ozaki.md](docs/ozaki.ja.md)） |
| [docs/reference.md](docs/reference.ja.md) | 関数の一覧と条件 |
| [tutorial/](tutorial/README.ja.md) | 初歩の使い方：変換，足し算，掛け算，総和 |
| `tests/` | `__int128` の正解と比べる検査 |

## 依存するもの

ライブラリが要るのは CUDA（C++17．`ozaki/` だけは C++20）だけで，ほかには何にも依存しない．

## 使い方

```cmake
add_subdirectory(submodules/fxp64)
target_link_libraries(app PRIVATE fxp64::fxp64)
```

ライブラリの名前はすべて名前空間 `fxp64` にある．演算子と `to_dble` は接頭辞なしで見つかる（実引数依存の名前探索）．ほかは `fxp64::fxp<F>`，`fxp64::quant` のように書くか，`.cu` ファイルで `using namespace fxp64;` とする．

## 検査とチュートリアルの実行

CUDA 12.9 以上，cmake 3.24 以上と GPU が要る．

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

## cuDF との違い

[RAPIDS cuDF](https://github.com/rapidsai/cudf) にも，デバイスのコードで使える整数の固定小数点の型 `numeric::fixed_point`（`decimal32`，`decimal64`，`decimal128`）がある．どちらも整数を持つので，足し算は厳密で順序によらず，どちらもリリースビルドではあふれを検査しない．違うのは，指数が何であるかと，積の丸め方である．

| | cuDF `fixed_point` | fxp64 `fxp<F>` |
|---|---|---|
| 目的 | データフレームの 10 進の列（SQL の `DECIMAL`） | 結果が bit まで一致しなければならない数値計算のカーネル |
| 底 | 10（2 も選べる） | 2 |
| 指数 | 実行時のメンバ `scale`：値 = rep · 10^scale | テンプレート引数 F：値 = v · 2^-F |
| 積の指数 | 2 つの scale の和 | F のまま |
| 積 | 同じ幅の整数で計算し，丸めない．あふれうる | 128 bit で計算し，1 回だけ丸めて F に戻す |
| 丸め（scale の変更，割り算） | 0 の方向へ切り捨て | 最近接，半分は +∞ の方向（`rshift_rne64` は半分を偶数へ） |

時間発展のループでは，cuDF の積は 2 つの値の小数部の桁数を足し合わせるので，scale を戻さなければ数ステップで整数があふれる．戻すたびに 0 の方向へ切り捨てるので，毎ステップ同じ符号の偏りが入る．fxp64 は F を固定し，最近接に丸める．cuDF の欄は `cpp/include/cudf/fixed_point/fixed_point.hpp`（branch-25.02）による．

# fxp64

[English](README.md) | 日本語

int64 の固定小数点の演算を集めた，CUDA C++ のヘッダだけのライブラリである．

値 v を整数 V = v · 2^F で持つ．整数の足し算と，整数の係数の積和は，あふれないかぎり厳密で，丸めは決まった位置（シフトと上位の積）でだけ起きる．したがって，結果は和の順序やスレッドの実行順によらず，bit まで決まる．あふれの検査はしない．

| パス | 内容 |
|---|---|
| `include/fxp64/` | 実装．`fxp64.cuh` を include する．CNL の型を使う形だけは `scaled_cnl.cuh` |
| [docs/reference.md](docs/reference.ja.md) | 関数の一覧と条件 |
| [tutorial/](tutorial/README.ja.md) | 1 次元の拡散方程式を解きながら使い方を学ぶ |
| `tests/` | `__int128` の正解と比べる検査 |
| `submodules/cnl/` | [CNL](https://github.com/johnmcfarlane/cnl)（git submodule）．`scaled_cnl.cuh` だけが使う |

## 使い方

```cmake
add_subdirectory(submodules/fxp64)
target_link_libraries(app PRIVATE fxp64::fxp64)   # scaled_cnl.cuh も使うなら fxp64::cnl（C++20）
```

## 検査とチュートリアルの実行

CUDA 12.9 以上，cmake 3.24 以上と GPU が要る．

```bash
git submodule update --init
```

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

# Tensor Core による厳密な積（`ozaki/`，試験的な部品）

[English](ozaki.md) | 日本語

`fxp64/ozaki/gemm.cuh` は，片方が `fxp<F>` の値，もう片方が小さな整数の係数である行列の積 C = A B を，Tensor Core で求める．結果は，積の和を int64 で計算したものと bit まで一致する．自分のカーネルの中から呼び，1 つの warp が，入力 9〜24 個の 16 × 8 の積を 1 つ計算してレジスタに受け取る．

一般の GEMM ではなく，FP64 の模擬でもない．int64 のままの和より速いかどうかは，GPU と前後のカーネルによる．INT8 の形はまだ計時しておらず，速くなるとは主張しない．使うカーネルで測ること．呼び方は変わることがある．

## 方法

Ozaki scheme [1] の特別な場合である．値を桁に分け，桁の積を低い精度で厳密に求め，その和を位に戻して足す．係数は小さいので，分けないか，INT8 2 つで足りる．使っている手法は既知のものである：int64 の値の INT8 の桁と定数の整数行列の積 [3]，符号なしの下位の桁 [4, 5]，Tensor Core のための INT8 への分解 [2]，桁を FP16 の bit 列として直接書くこと，累積器を整数として読むこと，GPU による命令の選択 [6]．

| `engine` | 命令 | 桁 |
|---|---|---|
| なし，`tc::fp16` | HMMA | 10 bit が 5 個か 6 個 |
| `tc::int8` | IMMA | 7 か 8 バイト |
| `tc::by_gpu` | sm_89，sm_100，sm_120 では INT8，ほかは FP16 | 同上 |
| `tc::int8_half` | IMMA | 16 bit の半分 4 つ．半分の 2 バイトを 1 つの命令に渡す |
| `tc::fp16_byte` | HMMA | 8 bit の桁 7 か 8 個 |

`tc::by_gpu` の選び方は命令の速さの実測によるもので，カーネル全体の計時にはよらない．

## 例

```cpp
#include <fxp64/ozaki/gemm.cuh>
using namespace fxp64;
typedef fxp<48> X;
using MM = decltype(ozaki::size<16, 8, 16>() + ozaki::precision<X>() + ozaki::coefficient<ozaki::side::b>() + ozaki::digits<6>() +
                    ozaki::composition<ozaki::sum::wide>() + ozaki::function::mm() + ozaki::level::warp());
struct Coef { __host__ __device__ int operator()(int n, int k) const { return k == n ? -2 : k == n + 1 || k == n + 2 ? 1 : 0; } };   // c(output, input)

__global__ void k_product(const X* a, X* out) {                       // a[16][16], out[16][8]
  const int lane = threadIdx.x;
  const auto x = MM::split(lane, ozaki::make_tensor(a, {16, 1}));     // a(m, k) = a[16 m + k]
  X c[1][4];
  MM().execute({MM::make_coef(lane, ozaki::pack2, Coef())}, x, c);
  for (int r = 0; r < 4; ++r) out[8 * MM::row(lane, r) + MM::col(lane, r)] = c[0][r];
}
// host: if (!ozaki::coef_ok<MM>(Coef())) return 1;   k_product<<<1, 32>>>(a, out);
```

`lane` は warp の 32 レーンのすべてで，全部が有効であること．記述子の部品は，cuBLASDx と同じく `+` でつなぐ．

| 部品 | 意味 |
|---|---|
| `size<16, 8, K>` | C は 16 × 8，入力は K 個（8 < K ≤ 24） |
| `precision<fxp<F>>` | 値と結果の型 |
| `coefficient<side, CS, CMAX>` | 係数を持つ側（`side::a` か `side::b`）．CS：1 つの出力についての係数の和（既定値 0）．CMAX：係数の絶対値の上限で，INT8 が使う（既定値 2048．127 以下なら IMMA が半分になる） |
| `digits<D>` | 5 か 6 |
| `composition<sum::wide>`，`<sum::pair>` | 合成の形．`pair` は 64 bit の足し算が少ないが，条件が厳しい |
| `engine<X>` | 省略できる．最後に足す．命令の選択 |

`execute` には，同じ値に掛ける係数を何組か渡せる．`execute_sum<M1, M2>(c1, x1, c2, x2, o)` は，A1 B1 + A2 B2 を 1 回の合成で求める．

## 条件

**カーネルは条件を検査せず，満たさないと，エラーなしに誤った値を返す．** 真の和が int64 に入ること．P は 1 つの出力についての正の係数の和，N は負の係数の絶対値の和で，`execute_sum` では 2 つの積を合わせて数える．

| | FP16 | INT8 |
|---|---|---|
| 値（整数 v · 2^F） | `digits<5>` は [−2^49, 2^49)，`digits<6>` は [−2^59, 2^59) | `digits<5>` は [−2^55, 2^55)，`digits<6>` は条件なし |
| 係数 | 絶対値が 2048 以下の整数 | 絶対値が CMAX（≤ 32639）以下の整数 |
| 係数の和 | どの出力でもちょうど CS | 条件なし |
| P と N | 2049 以下．`sum::pair` では，CS = 0 なら 1204 以下，そうでなければ 601 以下 | ほかの条件なし |

`tc::by_gpu` では FP16 の列を満たすこと．

`tc::int8_half` の条件は INT8 と同じである．ただし `digits<5>` で CMAX > 127 のときは，値の条件がない．`tc::fp16_byte` は，係数の条件が FP16 と同じ（ただし P と N はどちらの合成でも 3279 以下），値の条件が INT8 と同じである．値のバイトを K の向きに並べ，定数のバイトを Toeplitz 行列にすることは既知である [7]．どちらの形も計時していない．

- `coef_ok<M>(c)`（`execute_sum` には `coef_ok<M1, M2>(c1, c2)`）は，係数の条件をホストで検査する．
- include の前に `#define FXP64_OZAKI_CHECK` と書くと，範囲外の値があったとき，`split` が値を表示してカーネルを止める．デバッグ用である．

## 検査した GPU

`tests/test_ozaki.cu` は，すべての形を int64 の和と比べる．実行したのは RTX 4060 Laptop（sm_89）だけである．sm_100 と sm_103 では，コンパイルはできるが，この検査は実行していない．sm_80 以上が要る．

## 参考文献

1. K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications, Numerical Algorithms 59 (2012), 95–118, [doi:10.1007/s11075-011-9478-1](https://doi.org/10.1007/s11075-011-9478-1).
2. H. Ootomo, K. Ozaki, R. Yokota, DGEMM on Integer Matrix Multiplication Unit, [arXiv:2306.11975](https://arxiv.org/abs/2306.11975).
3. T. Ichimura, K. Fujita, M. Hori, M. Lalith, Low-ordered Orthogonal Voxel Finite Element with INT8 Tensor Cores for GPU-based Explicit Elastic Wave Propagation Analysis, [arXiv:2404.13683](https://arxiv.org/abs/2404.13683).
4. A. Schwarz et al., Guaranteed DGEMM Accuracy While Using Reduced Precision Tensor Cores Through Extensions of the Ozaki Scheme, [arXiv:2511.13778](https://arxiv.org/abs/2511.13778).
5. D. Lu, A. Maeder, M. Luisier, A. N. Ziogas, EmuGEMM: Fused Tensor Core Kernels for Precision Emulation in Matrix Multiplication, [arXiv:2606.25453](https://arxiv.org/abs/2606.25453).
6. S. Jayashankar et al., Celeritas: Architecture-Aware FHE Kernel Generation Across Diverse GPUs, [arXiv:2612.06132](https://arxiv.org/abs/2612.06132).
7. J. Tong et al., CROSS: Leveraging ASIC AI Chips for Homomorphic Encryption, [arXiv:2501.07047](https://arxiv.org/abs/2501.07047).

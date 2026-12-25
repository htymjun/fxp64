// チュートリアル：1 次元の拡散方程式 ∂q/∂t = ν ∂²q/∂x² を int64 の固定小数点で解く（周期境界）．説明は README.md．
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fxp64/fxp64.cuh>

constexpr int F = 48;             // 小数部の bit 数：LSB は 2^-48
constexpr int N = 256;            // 格子点の数
constexpr int STEPS = 10000;

#define CHECK(x) do { if ((x) != cudaSuccess) { fprintf(stderr, "CUDA error at line %d\n", __LINE__); exit(1); } } while (0)

// 面 i+1/2 を通る量：c (q[i+1] - q[i]) を，1 回だけ LSB へ丸める
__device__ __forceinline__ i64 flux(i64 a, i64 b, long long m, int e) { return (i64)rshift_rnd((i128)(b - a) * m, e); }

__global__ void k_step(const i64* __restrict__ q, i64* __restrict__ out, long long m, int e) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const i64 c = q[i], l = q[(i + N - 1) % N], r = q[(i + 1) % N];
  out[i] = c + flux(c, r, m, e) - flux(l, c, m, e);
}

static i128 total(const std::vector<i64>& q) { i128 s = 0; for (i64 v : q) s += v; return s; }

int main() {
  // 1. 係数 c = ν Δt / h² を m 2^-e に丸める
  long long m; int e;
  quant(0.2, m, e);
  const double c = ldexp((double)m, -e);
  printf("c = %lld x 2^-%d = %.17g\n", m, e, c);

  // 2. 初期値を整数にする：V = v 2^F
  std::vector<i64> h(N);
  for (int i = 0; i < N; ++i) h[i] = llrint(ldexp(0.5 + 0.5 * sin(2 * M_PI * i / N), F));
  const i128 before = total(h);

  // 3. 時間を進める
  i64 *q, *out;
  CHECK(cudaMalloc(&q, N * sizeof(i64)));
  CHECK(cudaMalloc(&out, N * sizeof(i64)));
  CHECK(cudaMemcpy(q, h.data(), N * sizeof(i64), cudaMemcpyHostToDevice));
  for (int s = 0; s < STEPS; ++s) {
    k_step<<<(N + 63) / 64, 64>>>(q, out, m, e);
    std::swap(q, out);
  }
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(h.data(), q, N * sizeof(i64), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(q)); CHECK(cudaFree(out));

  // 4. 差分式の厳密解と比べる：sin の振幅は 1 ステップで 1 - 4 c sin²(π/N) 倍になる
  const double amp = 0.5 * pow(1 - 4 * c * pow(sin(M_PI / N), 2), STEPS);
  double err = 0;
  for (int i = 0; i < N; ++i) err = fmax(err, fabs(ldexp((double)h[i], -F) - (0.5 + amp * sin(2 * M_PI * i / N))));
  const bool same = total(h) == before;
  printf("amplitude after %d steps: %.6f\n", STEPS, amp);
  printf("max error: %.2e (LSB = %.2e)\n", err, ldexp(1.0, -F));
  printf("sum of q: %s\n", same ? "unchanged, bit for bit" : "CHANGED");
  return same && err < 1e-11 ? 0 : 1;
}

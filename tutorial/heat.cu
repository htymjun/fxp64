// Tutorial: the 1-D diffusion equation ∂q/∂t = ν ∂²q/∂x² in int64 fixed point (periodic boundaries).  See README.md.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fxp64/fxp64.cuh>

constexpr int F = 48;             // fraction bits: one LSB is 2^-48
constexpr int N = 256;            // number of grid points
constexpr int STEPS = 10000;

#define CHECK(x) do { if ((x) != cudaSuccess) { fprintf(stderr, "CUDA error at line %d\n", __LINE__); exit(1); } } while (0)

// Flux through the face i+1/2: c (q[i+1] - q[i]), rounded to the LSB once
__device__ __forceinline__ i64 flux(i64 a, i64 b, long long m, int e) { return (i64)rshift_rnd((i128)(b - a) * m, e); }

__global__ void k_step(const i64* __restrict__ q, i64* __restrict__ out, long long m, int e) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const i64 c = q[i], l = q[(i + N - 1) % N], r = q[(i + 1) % N];
  out[i] = c + flux(c, r, m, e) - flux(l, c, m, e);
}

static i128 total(const std::vector<i64>& q) { i128 s = 0; for (i64 v : q) s += v; return s; }

int main() {
  // 1. Round the coefficient c = ν Δt / h² to m 2^-e
  long long m; int e;
  quant(0.2, m, e);
  const double c = ldexp((double)m, -e);
  printf("c = %lld x 2^-%d = %.17g\n", m, e, c);

  // 2. Convert the initial values to integers: V = v 2^F
  std::vector<i64> h(N);
  for (int i = 0; i < N; ++i) h[i] = llrint(ldexp(0.5 + 0.5 * sin(2 * M_PI * i / N), F));
  const i128 before = total(h);

  // 3. Advance in time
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

  // 4. Compare with the exact solution of the scheme: each step scales the sine by 1 - 4 c sin²(π/N)
  const double amp = 0.5 * pow(1 - 4 * c * pow(sin(M_PI / N), 2), STEPS);
  double err = 0;
  for (int i = 0; i < N; ++i) err = fmax(err, fabs(ldexp((double)h[i], -F) - (0.5 + amp * sin(2 * M_PI * i / N))));
  const bool same = total(h) == before;
  printf("amplitude after %d steps: %.6f\n", STEPS, amp);
  printf("max error: %.2e (LSB = %.2e)\n", err, ldexp(1.0, -F));
  printf("sum of q: %s\n", same ? "unchanged, bit for bit" : "CHANGED");
  return same && err < 1e-11 ? 0 : 1;
}

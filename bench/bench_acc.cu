// Run time of sums of products of fxp<F>: s = s + a * b written out by hand, and acc<F>.
//   stencil  out[i] = w[0] u[i] + ... + w[N-1] u[i+N-1] over a large array (reads global memory)
//   chain    N-term sums of values held in registers, repeated (no memory traffic: the arithmetic alone)
// The two variants run in turn in each repetition, starting from a different one each time, and the median over the repetitions is reported.
// Usage: bench_acc [log2 of the array size, default 25]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fxp64/fxp64.cuh>
using namespace fxp64;

#define CHECK(x)                                                                                              \
  do {                                                                                                        \
    cudaError_t e_ = (x);                                                                                     \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
  } while (0)

constexpr int F = 40;
constexpr int NMAX = 17;
struct W { fxp<F> w[NMAX]; };
enum Var { HAND, ACC };
constexpr int NV = 2;
static const char* name[] = {"hand", "acc"};

// N-term sum of w[k] x[k], in the variant V
template <Var V, int N, class X> __device__ __forceinline__ fxp<F> dot(const W& w, X x) {
  if constexpr (V == HAND) {
    fxp<F> s{0};
#pragma unroll
    for (int k = 0; k < N; ++k) s = s + w.w[k] * x(k);
    return s;
  } else {
    acc<F> s;
#pragma unroll
    for (int k = 0; k < N; ++k) fma(s, w.w[k], x(k));
    return to_fxp(s);
  }
}

template <Var V, int N> __global__ void k_stencil(const fxp<F>* __restrict__ u, fxp<F>* __restrict__ out, long n, W w) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
    out[i] = dot<V, N>(w, [&](int k) { return u[i + k]; });
}
// Ring of N values per thread: each step replaces the oldest with the sum of all N weighted by w
template <Var V, int N> __global__ void k_chain(const fxp<F>* __restrict__ u, fxp<F>* __restrict__ out, int steps, W w) {
  const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  fxp<F> x[N];
#pragma unroll
  for (int k = 0; k < N; ++k) x[k] = u[i * N + k];
  for (int t = 0; t < steps; t += N) {
#pragma unroll
    for (int r = 0; r < N; ++r) x[r] = dot<V, N>(w, [&](int k) { return x[(r + k) % N]; });
  }
  fxp<F> s{0};
#pragma unroll
  for (int k = 0; k < N; ++k) s = s + x[k];
  out[i] = s;
}

static double median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// Weights that are not powers of 2, so the products round. stencil: alternating signs, sum |w| <= 1. chain: positive
// with a sum of 1, so the values tend to a constant that is not 0 instead of decaying
static W weights(int N, bool positive) {
  W w{};
  double v[NMAX], sum = 0;
  for (int k = 0; k < N; ++k) { v[k] = (positive ? 1.0 : (k & 1 ? -0.7 : 0.9)) * (1.0 + 0.1 * std::sin(1.0 + k)); sum += std::fabs(v[k]); }
  for (int k = 0; k < N; ++k) w.w[k] = to_fxp<F>(v[k] / sum);
  return w;
}

struct Result { double ms[NV]; long maxdiff; };
// Times launch(v) for v = HAND, ACC and compares the outputs
template <class L> static Result time_all(L launch, fxp<F>* dout, long nout, int reps) {
  cudaEvent_t e0, e1;
  CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
  std::vector<float> t[NV];
  std::vector<long long> out[NV];
  for (int v = 0; v < NV; ++v) {   // warm-up, and the outputs
    launch(v); CHECK(cudaGetLastError());
    out[v].resize(nout);
    CHECK(cudaMemcpy(out[v].data(), dout, nout * 8, cudaMemcpyDeviceToHost));
  }
  for (int r = 0; r < reps; ++r)
    for (int j = 0; j < NV; ++j) {   // the variant that runs first changes with r
      const int v = (r + j) % NV;
      CHECK(cudaEventRecord(e0)); launch(v); CHECK(cudaEventRecord(e1)); CHECK(cudaEventSynchronize(e1));
      float ms; CHECK(cudaEventElapsedTime(&ms, e0, e1)); t[v].push_back(ms);
    }
  CHECK(cudaEventDestroy(e0)); CHECK(cudaEventDestroy(e1));
  Result res{{median(t[HAND]), median(t[ACC])}, 0};
  for (long i = 0; i < nout; ++i) res.maxdiff = std::max(res.maxdiff, std::labs(out[ACC][i] - out[HAND][i]));
  return res;
}
static void print(const char* kind, int N, double terms, const Result& r) {
  printf("%-8s N=%2d", kind, N);
  for (int v = 0; v < NV; ++v) printf("  %s %8.3f ms (%6.1f Gterm/s)", name[v], r.ms[v], terms / r.ms[v] * 1e-6);
  printf("  acc/hand %.3f  max|acc-hand| %ld LSB\n", r.ms[ACC] / r.ms[HAND], r.maxdiff);
}

template <int N> static void run_stencil(const fxp<F>* du, fxp<F>* dout, long n, int reps) {
  const W w = weights(N, false);
  const int sms = [] { int d, s; cudaGetDevice(&d); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d); return s; }();
  const int grid = sms * 16, block = 256;
  auto launch = [&](int v) {
    if (v == HAND) k_stencil<HAND, N><<<grid, block>>>(du, dout, n, w);
    if (v == ACC) k_stencil<ACC, N><<<grid, block>>>(du, dout, n, w);
  };
  print("stencil", N, (double)n * N, time_all(launch, dout, n, reps));
}
template <int N> static void run_chain(const fxp<F>* du, fxp<F>* dout, long threads, int steps, int reps) {
  const W w = weights(N, true);
  const int block = 256, grid = (int)(threads / block);
  auto launch = [&](int v) {
    if (v == HAND) k_chain<HAND, N><<<grid, block>>>(du, dout, steps, w);
    if (v == ACC) k_chain<ACC, N><<<grid, block>>>(du, dout, steps, w);
  };
  print("chain", N, (double)threads * (steps / N * N) * N, time_all(launch, dout, threads, reps));
}

int main(int argc, char** argv) {
  const int lg = argc > 1 ? atoi(argv[1]) : 25;
  const long n = 1L << lg;
  const int reps = 30;
  std::vector<fxp<F>> u(n + NMAX);
  for (long i = 0; i < n + NMAX; ++i) u[i] = to_fxp<F>(std::sin(0.001 * i) + 0.3 * std::sin(0.37 * i));
  fxp<F> *du, *dout;
  CHECK(cudaMalloc(&du, (n + NMAX) * 8)); CHECK(cudaMalloc(&dout, n * 8));
  CHECK(cudaMemcpy(du, u.data(), (n + NMAX) * 8, cudaMemcpyHostToDevice));
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("%s, F = %d, array of 2^%d, median of %d runs\n", p.name, F, lg, reps);
  run_stencil<3>(du, dout, n, reps);
  run_stencil<5>(du, dout, n, reps);
  run_stencil<9>(du, dout, n, reps);
  run_stencil<17>(du, dout, n, reps);
  // 2^18 threads; u holds at least 17 values per thread for lg >= 23
  const long threads = std::min(1L << 18, n / NMAX / 256 * 256);
  run_chain<3>(du, dout, threads, 3 * 340, reps);
  run_chain<5>(du, dout, threads, 5 * 200, reps);
  run_chain<9>(du, dout, threads, 9 * 110, reps);
  run_chain<17>(du, dout, threads, 17 * 60, reps);
  CHECK(cudaFree(du)); CHECK(cudaFree(dout));
  return 0;
}

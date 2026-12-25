// Common parts of the tests: random numbers, evaluation on the device, exact results with __int128.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                             \
  do {                                                                                       \
    cudaError_t e_ = (x);                                                                    \
    if (e_ != cudaSuccess) {                                                                 \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(1);                                                                               \
    }                                                                                        \
  } while (0)

typedef __int128 I;
typedef unsigned __int128 U;
struct In { I x; long long a, b, c, d; int s; };   // one set of inputs; each test uses some of them
struct Out { I v, w; };

template <class F> __global__ void k_map(const In* in, Out* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = F::f(in[i]);
}
template <class F> std::vector<Out> run(const std::vector<In>& in) {
  const int n = (int)in.size();
  In* di; Out* dout;
  std::vector<Out> out(n);
  CHECK(cudaMalloc(&di, n * sizeof(In)));
  CHECK(cudaMalloc(&dout, n * sizeof(Out)));
  CHECK(cudaMemcpy(di, in.data(), n * sizeof(In), cudaMemcpyHostToDevice));
  k_map<F><<<(n + 255) / 256, 256>>>(di, dout, n);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out.data(), dout, n * sizeof(Out), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(di)); CHECK(cudaFree(dout));
  return out;
}

static unsigned long long g_seed = 0x9E3779B97F4A7C15ull;
static unsigned long long rnd() { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17; return g_seed; }
static int rint_in(int lo, int hi) { return lo + (int)(rnd() % (unsigned)(hi - lo + 1)); }
// Random x with |x| < 2^bits, with magnitudes spread over 2^0 to 2^bits
static I rnd_i(int bits) {
  const int b = rint_in(0, bits);
  const U u = (((U)rnd() << 64) | rnd()) & (((U)1 << b) - 1);
  return (rnd() & 1) ? -(I)u : (I)u;
}
// Floor division, and rounding to nearest (ties to even if even is set, otherwise toward +inf)
static I floor_div(I x, I d) { const I q = x / d; return q - (x - q * d < 0 ? 1 : 0); }
static I round_div(I x, I d, bool even) {
  const I q = floor_div(x, d), r2 = 2 * (x - q * d);
  if (r2 > d) return q + 1;
  if (r2 == d) return even ? q + (q & 1) : q + 1;
  return q;
}

static int g_fail = 0;
static void report(const char* name, size_t n, long bad) {
  printf("%-14s %8zu cases, %ld wrong%s\n", name, n, bad, bad ? "   FAILED" : "");
  if (bad) g_fail = 1;
}

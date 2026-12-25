// Tutorial: the basics of int64 fixed point.  See README.md.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fxp64/fxp64.cuh>

#define CHECK(x) do { if ((x) != cudaSuccess) { fprintf(stderr, "CUDA error at line %d\n", __LINE__); exit(1); } } while (0)

constexpr int F = 48;                                           // number of fraction bits
i64 to_fixed(double v) { return llrint(ldexp(v, F)); }          // value -> integer
double to_value(i64 V) { return ldexp((double)V, -F); }         // integer -> value

// Steps 2 to 4: add, multiply two values, multiply by a coefficient m 2^-e
__global__ void k_basics(i64 a, i64 b, long long m, int e, i64* out) {
  out[0] = a + b;
  out[1] = (i64)rshift_rnd((i128)a * b, F);
  out[2] = (i64)rshift_rnd((i128)a * m, e);
}
// Step 5: every thread adds one number; the order of the threads is not fixed
__global__ void k_sum(const i64* x, int n, unsigned long long* sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(sum, (unsigned long long)x[i]);
}

int main() {
  // 1. Convert
  const i64 a = to_fixed(1.5), b = to_fixed(0.25);
  printf("1.5  -> %lld\n0.25 -> %lld\n", a, b);

  // 2-4. Add and multiply on the GPU
  long long m; int e;
  quant(0.1, m, e);
  i64 r[3], *dr;
  CHECK(cudaMalloc(&dr, sizeof(r)));
  k_basics<<<1, 1>>>(a, b, m, e, dr);
  CHECK(cudaMemcpy(r, dr, sizeof(r), cudaMemcpyDeviceToHost));
  printf("1.5 + 0.25 = %.15g\n", to_value(r[0]));
  printf("1.5 * 0.25 = %.15g\n", to_value(r[1]));
  printf("0.1 -> %lld x 2^-%d = %.15g\n", m, e, ldexp((double)m, -e));
  printf("1.5 * 0.1  = %.15g\n", to_value(r[2]));

  // 5. Add the same numbers in different orders
  const int n = 1000000;
  std::vector<double> v(n);
  std::vector<i64> x(n);
  for (int i = 0; i < n; ++i) { v[i] = 1.0 / (i + 1); x[i] = to_fixed(v[i]); }
  double df = 0, db = 0;
  i64 xf = 0, xb = 0, xg = 0;
  for (int i = 0; i < n; ++i) { df += v[i]; xf += x[i]; }
  for (int i = n - 1; i >= 0; --i) { db += v[i]; xb += x[i]; }
  i64* dx; unsigned long long* ds;
  CHECK(cudaMalloc(&dx, n * sizeof(i64)));
  CHECK(cudaMalloc(&ds, sizeof(*ds)));
  CHECK(cudaMemset(ds, 0, sizeof(*ds)));
  CHECK(cudaMemcpy(dx, x.data(), n * sizeof(i64), cudaMemcpyHostToDevice));
  k_sum<<<(n + 255) / 256, 256>>>(dx, n, ds);
  CHECK(cudaMemcpy(&xg, ds, sizeof(xg), cudaMemcpyDeviceToHost));
  printf("double, forward   %.17g\ndouble, backward  %.17g\n", df, db);
  printf("int64,  forward   %lld\nint64,  backward  %lld\nint64,  GPU       %lld\n", xf, xb, xg);
  CHECK(cudaFree(dr)); CHECK(cudaFree(dx)); CHECK(cudaFree(ds));

  const bool ok = r[0] == to_fixed(1.75) && r[1] == to_fixed(0.375) && fabs(to_value(r[2]) - 0.15) < 1e-9 && xf == xb && xf == xg;
  return ok ? 0 : 1;
}

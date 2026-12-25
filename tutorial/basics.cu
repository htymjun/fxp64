// Tutorial: the basics of int64 fixed point with fxp<F>.  See README.md.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fxp64/fxp64.cuh>

#define CHECK(x) do { if ((x) != cudaSuccess) { fprintf(stderr, "CUDA error at line %d\n", __LINE__); exit(1); } } while (0)

constexpr int F = 48;                                           // number of fraction bits
typedef fxp<F> X;                                               // a value v, held as the integer v 2^F
X to_fixed(double v) { return {llrint(ldexp(v, F))}; }          // value -> fixed point
double to_value(X x) { return ldexp((double)x.v, -F); }         // fixed point -> value

// Steps 2 to 4: add, multiply two values, multiply by a coefficient m 2^-e
__global__ void k_basics(X a, X b, coef c, X* out) {
  out[0] = a + b;
  out[1] = a * b;
  out[2] = a * c;
}
// Step 5: every thread adds one number; the order of the threads is not fixed
__global__ void k_sum(const X* x, int n, unsigned long long* sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(sum, (unsigned long long)x[i].v);
}

int main() {
  // 1. Convert
  const X a = to_fixed(1.5), b = to_fixed(0.25);
  printf("1.5  -> %lld\n0.25 -> %lld\n", a.v, b.v);

  // 2-4. Add and multiply on the GPU
  coef c;
  quant(0.1, c.m, c.e);
  X r[3], *dr;
  CHECK(cudaMalloc(&dr, sizeof(r)));
  k_basics<<<1, 1>>>(a, b, c, dr);
  CHECK(cudaMemcpy(r, dr, sizeof(r), cudaMemcpyDeviceToHost));
  printf("1.5 + 0.25 = %.15g\n", to_value(r[0]));
  printf("1.5 * 0.25 = %.15g\n", to_value(r[1]));
  printf("0.1 -> %lld x 2^-%d = %.15g\n", c.m, c.e, ldexp((double)c.m, -c.e));
  printf("1.5 * 0.1  = %.15g\n", to_value(r[2]));

  // 5. Add the same numbers in different orders
  const int n = 1000000;
  std::vector<double> v(n);
  std::vector<X> x(n);
  for (int i = 0; i < n; ++i) { v[i] = 1.0 / (i + 1); x[i] = to_fixed(v[i]); }
  double df = 0, db = 0;
  X xf{0}, xb{0}, xg{0};
  for (int i = 0; i < n; ++i) { df += v[i]; xf = xf + x[i]; }
  for (int i = n - 1; i >= 0; --i) { db += v[i]; xb = xb + x[i]; }
  X* dx; unsigned long long* ds;
  CHECK(cudaMalloc(&dx, n * sizeof(X)));
  CHECK(cudaMalloc(&ds, sizeof(*ds)));
  CHECK(cudaMemset(ds, 0, sizeof(*ds)));
  CHECK(cudaMemcpy(dx, x.data(), n * sizeof(X), cudaMemcpyHostToDevice));
  k_sum<<<(n + 255) / 256, 256>>>(dx, n, ds);
  CHECK(cudaMemcpy(&xg.v, ds, sizeof(xg.v), cudaMemcpyDeviceToHost));
  printf("double, forward   %.17g\ndouble, backward  %.17g\n", df, db);
  printf("int64,  forward   %lld\nint64,  backward  %lld\nint64,  GPU       %lld\n", xf.v, xb.v, xg.v);
  CHECK(cudaFree(dr)); CHECK(cudaFree(dx)); CHECK(cudaFree(ds));

  const bool ok = r[0].v == to_fixed(1.75).v && r[1].v == to_fixed(0.375).v && fabs(to_value(r[2]) - 0.15) < 1e-9 &&
                  xf.v == xb.v && xf.v == xg.v;
  return ok ? 0 : 1;
}

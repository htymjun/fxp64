// Compares the arithmetic of fxp64 with exact results from __int128 on the host. Returns 1 on any failure.
#include <climits>
#include <cmath>
#include <cstring>
#include <fxp64/fxp64.cuh>
#include <fxp64/bfp.cuh>
#include <fxp64/coef32.cuh>
#include <fxp64/fft.cuh>
#include "test_util.cuh"
using namespace fxp64;

constexpr int N = 1 << 20;
struct Rshift128 { static __device__ Out f(const In& t) { return {rshift_rnd(t.x, t.s), 0}; } };
struct Rshift64 { static __device__ Out f(const In& t) { return {rshift_rnd64(t.a, t.s), rshift_rne64(t.a, t.s)}; } };
struct Shl { static __device__ Out f(const In& t) { return {shl64(t.a, t.s), 0}; } };
struct BitLen { static __device__ Out f(const In& t) { return {bitlen128(t.x), 0}; } };
struct Mul6432 { static __device__ Out f(const In& t) { return {mul6432(t.a, (unsigned)t.b), 0}; } };
struct Q62Mul { static __device__ Out f(const In& t) { return {q62_mul(t.a, t.c), 0}; } };
// fxp<F> operators: products with fxp<F> and coef (rounded), and the exact operations
struct FxpMul {
  static __device__ Out f(const In& t) { const fxp<48> a{t.a}, b{t.c}; return {(a * b).v, (coef{t.b, t.s} * a).v}; }
};
struct FxpMul20 { static __device__ Out f(const In& t) { return {(fxp<20>{t.a} * fxp<20>{t.c}).v, 0}; } };
struct FxpLin {
  static __device__ Out f(const In& t) { const fxp<48> a{t.a}, b{t.c}; return {(3 * a - b * 5 + (-a)).v, (-(a + b)).v}; }
};
// Conversions: to_fxp of the double whose bits are in a, and the bits of to_dble of c
static long long dbits(double d) { long long b; memcpy(&b, &d, 8); return b; }
static double bitsd(long long b) { double d; memcpy(&d, &b, 8); return d; }
struct FxpConv {
  static __device__ Out f(const In& t) {
    return {to_fxp<48>(__longlong_as_double(t.a)).v, __double_as_longlong(to_dble(fxp<48>{t.c}))};
  }
};
struct Q62Cmul {
  static __device__ Out f(const In& t) { long long r, i; q62_cmul(t.a, t.b, t.c, t.d, r, i); return {r, i}; }
};

// make(t, i) fills the input and ok(t, o) checks the result
template <class F, class MK, class OK> void test(const char* name, MK make, OK ok) {
  std::vector<In> in(N);
  for (int i = 0; i < N; ++i) { in[i] = In{}; make(in[i], i); }
  const std::vector<Out> out = run<F>(in);
  long bad = 0;
  for (int i = 0; i < N; ++i) bad += !ok(in[i], out[i]);
  report(name, N, bad);
}
static I absi(I x) { return x < 0 ? -x : x; }

// ---------------------------------------------------------------- 128-bit sums: 128 threads (4 warps) per block
__global__ void k_sum(const long long* x, unsigned long long* p, unsigned long long* lane) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  const U w = warp_sum128(abs128(x[i]));
  lane[2 * i] = (unsigned long long)w; lane[2 * i + 1] = (unsigned long long)(w >> 64);
  atomic_add128(p, abs128(x[i]));
}
static void test_sum() {
  const int n = 1 << 16;
  std::vector<long long> x(n);
  for (long long& v : x) v = (rnd() & 1) ? (long long)(rnd() >> 1) : -(long long)(rnd() >> 1);   // large enough to carry
  long long* dx; unsigned long long *dp, *dl;
  CHECK(cudaMalloc(&dx, n * 8)); CHECK(cudaMalloc(&dp, 16)); CHECK(cudaMalloc(&dl, n * 16));
  CHECK(cudaMemset(dp, 0, 16));
  CHECK(cudaMemcpy(dx, x.data(), n * 8, cudaMemcpyHostToDevice));
  k_sum<<<n / 128, 128>>>(dx, dp, dl);
  CHECK(cudaGetLastError());
  unsigned long long p[2];
  std::vector<unsigned long long> l(2 * n);
  CHECK(cudaMemcpy(p, dp, 16, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(l.data(), dl, n * 16, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(dx)); CHECK(cudaFree(dp)); CHECK(cudaFree(dl));
  U total = 0;
  long bad = 0;
  for (int w = 0; w < n; w += 32) {
    U s = 0;
    for (int i = w; i < w + 32; ++i) s += (U)absi(x[i]);
    for (int i = w; i < w + 32; ++i) bad += ((((U)l[2 * i + 1]) << 64) | l[2 * i]) != s;
    total += s;
  }
  report("warp_sum128", n, bad);
  report("atomic_add128", 1, ((((U)p[1]) << 64) | p[0]) != total);
}

// ---------------------------------------------------------------- acc<48>: sums of up to K products and one fxp
// Case i has n[i] terms. A term with sg = 1 is subtracted (fms), and so is c if sg of the case is set
constexpr int K = 16;
struct AccIn { long long a[K], b[K], c; int n, sg; };
__global__ void k_acc(const AccIn* in, long long* out, int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const AccIn& t = in[i];
  acc<48> s;
  for (int k = 0; k < t.n; ++k) {
    if ((t.sg >> k) & 1) fms(s, fxp<48>{t.a[k]}, fxp<48>{t.b[k]}); else fma(s, fxp<48>{t.a[k]}, fxp<48>{t.b[k]});
  }
  if ((t.sg >> K) & 1) s -= fxp<48>{t.c}; else s += fxp<48>{t.c};
  out[i] = to_fxp(s).v;
}
static std::vector<long long> run_acc(const std::vector<AccIn>& in) {
  const int m = (int)in.size();
  AccIn* di; long long* dout;
  std::vector<long long> out(m);
  CHECK(cudaMalloc(&di, m * sizeof(AccIn))); CHECK(cudaMalloc(&dout, m * 8));
  CHECK(cudaMemcpy(di, in.data(), m * sizeof(AccIn), cudaMemcpyHostToDevice));
  k_acc<<<(m + 255) / 256, 256>>>(di, dout, m);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out.data(), dout, m * 8, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(di)); CHECK(cudaFree(dout));
  return out;
}
// |a|, |b| < 2^53 and |c| < 2^57 keep the sums within int64. In a quarter of the cases every product is an odd
// multiple of 2^47 (a: odd times 2^24, b: odd times 2^23), so the exact sum is a tie whenever the number of terms is odd
static void test_acc() {
  const int m = 1 << 18;
  std::vector<AccIn> in(m);
  for (int i = 0; i < m; ++i) {
    AccIn& t = in[i];
    t = AccIn{};
    t.n = rint_in(0, K); t.sg = (int)(rnd() & ((2u << K) - 1));
    t.c = (i & 3) == 1 ? 0 : (long long)rnd_i(57);
    for (int k = 0; k < t.n; ++k) {
      t.a[k] = (long long)rnd_i(53); t.b[k] = (long long)rnd_i(53);
      if ((i & 3) == 1) { t.a[k] = (long long)((rnd_i(28) | 1) * ((I)1 << 24)); t.b[k] = (long long)((rnd_i(28) | 1) * ((I)1 << 23)); }
    }
  }
  const std::vector<long long> out = run_acc(in);
  long bad = 0;
  for (int i = 0; i < m; ++i) {
    const AccIn& t = in[i];
    I exact = 0;   // the sum times 2^96
    for (int k = 0; k < t.n; ++k) {
      const I p = (I)t.a[k] * t.b[k];
      if ((t.sg >> k) & 1) exact -= p; else exact += p;
    }
    const I c = ((t.sg >> K) & 1) ? -(I)t.c : (I)t.c;
    bad += out[i] != round_div(exact + c * ((I)1 << 48), (I)1 << 48, false);
  }
  report("acc<48>", m, bad);
}

// ---------------------------------------------------------------- rounding of coefficients (host)
static void test_quant() {
  long bad = 0, bad2 = 0;
  const int n = 100000;
  for (int i = 0; i < n; ++i) {
    const double c = ldexp(1.0 + (rnd() >> 12) * 0x1p-52, rint_in(-60, 20));
    long long m; int e;
    quant(c, m, e);
    bad += !(m >= (1LL << 30) && m < (1LL << 31) && fabs(ldexp((double)m, -e) - c) <= 0x1p-31 * c);
    const int qb = rint_in(8, 31);
    double step;
    const double q = quant(c, qb, step);
    const int j = kexp(q);
    bad2 += !(fabs(q - c) <= 0.5 * step && ldexp((double)kval(q, j), -j) == q);
  }
  report("quant(m, e)", n, bad);
  report("quant, kval", n, bad2);
}

int main() {
  test<Rshift128>("rshift_rnd", [](In& t, int) { t.s = rint_in(-20, 120); t.x = rnd_i(t.s < 0 ? 100 : 125); },
    [](const In& t, const Out& o) { return o.v == (t.s <= 0 ? t.x * ((I)1 << -t.s) : round_div(t.x, (I)1 << t.s, false)); });
  // Mix in small shifts so that exact ties are frequent
  test<Rshift64>("rshift_*64", [](In& t, int i) { t.s = (i & 1) ? rint_in(1, 4) : rint_in(-20, 61); t.a = (long long)rnd_i(t.s < 0 ? 42 : 62); },
    [](const In& t, const Out& o) {
      if (t.s <= 0) return o.v == (I)t.a * ((I)1 << -t.s) && o.w == o.v;
      return o.v == round_div(t.a, (I)1 << t.s, false) && o.w == round_div(t.a, (I)1 << t.s, true);
    });
  test<Shl>("shl64", [](In& t, int) { t.s = rint_in(0, 63); t.a = (long long)rnd(); },
    [](const In& t, const Out& o) { return o.v == (I)(long long)((unsigned long long)t.a << t.s); });
  test<BitLen>("bitlen128", [](In& t, int i) { t.x = i < 127 ? ((I)1 << i) : i < 254 ? ((I)1 << (i - 127)) - 1 : absi(rnd_i(126)); },
    [](const In& t, const Out& o) { int b = 0; for (I x = t.x; x; x >>= 1) ++b; return o.v == b; });
  test<Mul6432>("mul6432", [](In& t, int i) {
      t.a = (i & 1) ? (long long)rnd() : (long long)rnd_i(63); t.b = (long long)(rnd() >> 33);
      if (i < 8) { t.a = (i & 1) ? LLONG_MIN : LLONG_MAX; t.b = (i & 2) ? 0x7FFFFFFF : (i & 4) ? 0 : 1; }   // extreme values
    }, [](const In& t, const Out& o) { return o.v == floor_div((I)t.a * t.b, (I)1 << 32); });

  // Factors on the unit circle. A quarter of the data have a low word of -2^31
  auto data = [](int i) { long long v = (long long)rnd_i(62); if ((i & 3) == 0) v = (v & ~0xFFFFFFFFLL) | 0x80000000LL; return v; };
  auto twiddle = [&](In& t, int i) {
    do {
      const long double th = 6.283185307179586476925286766559L * (i < 4 ? i * 0.25L : (rnd() >> 1) * 0x1p-63L);
      t.a = llrintl(ldexpl(cosl(th), 62)); t.b = llrintl(ldexpl(sinl(th), 62));
    } while (!q62_ok(t.b));
    t.c = data(i); t.d = data(i >> 2);
  };
  // Bounds are compared in integers after doubling: |2 (r 2^62 - exact)| <= 3 2^62 (real), 5 2^62 (complex)
  auto near62 = [](I r, I exact, int twice) { return 2 * absi(r * ((I)1 << 62) - exact) <= (I)twice << 62; };
  test<Q62Mul>("q62_mul", twiddle, [&](const In& t, const Out& o) { return near62(o.v, (I)t.a * t.c, 3); });
  test<Q62Cmul>("q62_cmul", twiddle, [&](const In& t, const Out& o) {
    return near62(o.v, (I)t.a * t.c - (I)t.b * t.d, 5) && near62(o.w, (I)t.a * t.d + (I)t.b * t.c, 5);
  });
  test_sum();
  test_acc();
  test_quant();
  // |a|, |c| < 2^55 and e >= 24 keep the results within int64. Exact ties are made on purpose: for a b, two odd numbers
  // times 2^24 and 2^23 (the product is an odd multiple of 2^47); for the coefficient, a small a with e of 1 to 4
  test<FxpMul>("fxp<48> *", [](In& t, int i) {
      t.a = (long long)rnd_i(55); t.c = (long long)rnd_i(55); t.b = (long long)(rnd() >> 33); t.s = rint_in(24, 62);
      if ((i & 3) == 1) { t.a = (long long)((rnd_i(30) | 1) * ((I)1 << 24)); t.c = (long long)((rnd_i(30) | 1) * ((I)1 << 23)); }
      if ((i & 3) == 2) { t.a = (long long)rnd_i(30); t.s = rint_in(1, 4); }
    }, [](const In& t, const Out& o) {
      return o.v == round_div((I)t.a * t.c, (I)1 << 48, false) && o.w == round_div((I)t.a * t.b, (I)1 << t.s, false);
    });
  test<FxpMul20>("fxp<20> *", [](In& t, int) { t.a = (long long)rnd_i(40); t.c = (long long)rnd_i(40); },
    [](const In& t, const Out& o) { return o.v == round_div((I)t.a * t.c, (I)1 << 20, false); });
  test<FxpLin>("fxp<48> + - k", [](In& t, int) { t.a = (long long)rnd_i(55); t.c = (long long)rnd_i(55); },
    [](const In& t, const Out& o) { return o.v == 2 * (I)t.a - 5 * (I)t.c && o.w == -((I)t.a + t.c); });
  // to_fxp: |d| < 2^14, with exact ties (odd multiples of 2^-49) in a quarter of the cases. to_dble: |c| < 2^63,
  // with exact ties at 53 bits (an odd number of 54 bits times 2^s) in a quarter of the cases
  test<FxpConv>("fxp<48> conv", [](In& t, int i) {
      double d = ldexp(1.0 + (rnd() >> 12) * 0x1p-52, rint_in(-60, 13));
      if ((i & 3) == 1) d = ldexp((double)(rnd_i(52) | 1), -49);
      t.a = dbits((rnd() & 1) ? -d : d);
      t.c = (long long)rnd_i(63);
      if ((i & 3) == 2) { const I m = ((I)1 << 53) | (I)(rnd() >> 11) | 1; t.c = (long long)(m << rint_in(0, 9)); if (rnd() & 1) t.c = -t.c; }
    }, [](const In& t, const Out& o) {
      // to_fxp: d = M 2^k with an integer M, so d 2^48 = M 2^(k+48)
      const double d = bitsd(t.a);
      int e2; const double fr = frexp(d, &e2);
      const I M = (I)llrint(ldexp(fr, 53)); const int k = e2 - 53 + 48;
      const I want = k >= 0 ? M * ((I)1 << k) : round_div(M, (I)1 << -k, true);
      // to_dble: c rounded to 53 bits, then scaled by 2^-48
      int b = 0; for (I x = absi(t.c); x; x >>= 1) ++b;
      const int s = b > 53 ? b - 53 : 0;
      const double wantd = ldexp(ldexp((double)(long long)round_div(t.c, (I)1 << s, true), s), -48);
      return o.v == want && to_fxp<48>(d).v == want && o.w == dbits(wantd) && to_dble(fxp<48>{t.c}) == wantd;
    });
  printf(g_fail ? "FAILED\n" : "all passed\n");
  return g_fail;
}

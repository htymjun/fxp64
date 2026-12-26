// Checks the Tensor Core products of fxp64/ozaki: random int64 values times small integer coefficients, compared bit for bit with the
// sums computed in int64. Covers execute (number of digits, form of the recombination, coefficients on either side), execute_sum,
// comp_split_add, the transposed load, coefficients whose sum is not 0, all forms of engine, and coef_ok. Returns 1 on any failure.
#include <fxp64/ozaki/gemm.cuh>
#include <cstdio>
#include <random>
using namespace fxp64;

constexpr int NB = 4096;                      // number of pairs of matrices
struct Mat { long long v[16][16]; int c[8][16]; };   // v[row][input], c[output][input]

typedef fxp<48> Q;
template <ozaki::side X, int K, int D, ozaki::sum C, long long CS = 0, ozaki::pick PK = ozaki::pick::mask> using MM = decltype(ozaki::size<16, 8, K>() + ozaki::precision<Q>() + ozaki::coefficient<X, CS>() +
    ozaki::digits<D, PK>() + ozaki::composition<C>() + ozaki::function::mm() + ozaki::level::warp());

constexpr int NF = 10;                        // number of forms compared
typedef long long Out[NF][16][8];
template <class M> __device__ void put(long long (&o)[16][8], const Q (&c)[4]) {
  const int lane = threadIdx.x;
  for (int r = 0; r < 4; ++r) o[M::row(lane, r)][M::col(lane, r)] = c[r].v;
}
// Values in A, coefficients in B. v is divided by 2^SH first, to satisfy |v| < 2^49 for 5 digits
template <int D, ozaki::sum C, int SH, ozaki::pick PK = ozaki::pick::mask> __device__ void test_b(const Mat& M, long long (&o)[16][8]) {
  typedef MM<ozaki::side::b, 16, D, C, 0, PK> G;
  const int lane = threadIdx.x;
  Q c[1][4];
  G().execute({G::make_coef(lane, ozaki::pack2, [&](int n, int k) { return (float)M.c[n][k]; })}, G::split(lane, [&](int m, int k) { return Q{M.v[m][k] >> SH}; }), c);
  put<G>(o, c[0]);
}
__global__ void k_mul(const Mat* in, Out* out) {
  const Mat& M = in[blockIdx.x];
  Out& o = out[blockIdx.x];
  const int lane = threadIdx.x;
  test_b<6, ozaki::sum::wide, 0>(M, o[0]);
  test_b<6, ozaki::sum::pair, 0>(M, o[1]);
  test_b<5, ozaki::sum::wide, 3>(M, o[2]);
  test_b<5, ozaki::sum::pair, 3>(M, o[3]);
  test_b<6, ozaki::sum::pair, 0, ozaki::pick::perm>(M, o[8]);   // digits extracted with PRMT
  test_b<5, ozaki::sum::pair, 3, ozaki::pick::perm>(M, o[9]);
  auto cf = [&](int m, int k) { return k < 16 ? (float)M.c[m & 7][k] : k < 22 ? 0.f : 99.f; };   // 99: must not be used, K = 22
  auto vl = [&](int k, int n) { return Q{k < 16 ? M.v[n][k] : 0}; };
  {  // coefficients in A: C[m][n] = sum over k of c[m & 7][k] v[n][k]. 22 inputs, of which 16 to 21 have the coefficient 0
    typedef MM<ozaki::side::a, 22, 6, ozaki::sum::pair> G;
    Q c[1][4];
    G().execute({G::make_coef(lane, ozaki::pack2, cf)}, G::split(lane, vl), c);
    put<G>(o[4], c[0]);
  }
  {  // sum of two products: the form above plus the first one
    typedef MM<ozaki::side::a, 22, 6, ozaki::sum::pair> G;
    typedef MM<ozaki::side::b, 16, 6, ozaki::sum::pair> H;
    Q c[4];
    ozaki::execute_sum<G, H>(G::make_coef(lane, ozaki::pack2, cf), G::split(lane, vl), H::make_coef(lane, ozaki::pack2, [&](int n, int k) { return (float)M.c[n][k]; }),
                             H::split(lane, [&](int m, int k) { return Q{M.v[m][k]}; }), c);
    put<G>(o[5], c);
  }
  // digits stored in shared memory and loaded transposed, and comp_split_add
  typedef MM<ozaki::side::b, 16, 6, ozaki::sum::wide> G;
  __shared__ __align__(16) __half dt[ozaki::NPL][16][16];    // digits [input][row]
  ozaki::each_digit([&](auto pc) {
    constexpr int P = decltype(pc)::value;
    for (int i = lane; i < 128; i += 32) {
      const int k = i >> 3, m = (i & 7) * 2;
      *reinterpret_cast<uint32_t*>(&dt[P][k][m]) = ozaki::dpair<P, ozaki::NPL>((unsigned long long)M.v[m][k], (unsigned long long)M.v[m + 1][k]);
    }
  });
  __syncthreads();
  const auto B = G::make_coef(lane, ozaki::pack2, [&](int n, int k) { return (float)M.c[n][k]; });
  const auto x = G::split(lane, [&](int m, int k) { return Q{M.v[m][k]}; });
  unsigned long long q[4], qt[4];
  uint32_t qh[4] = {0, 0, 0, 0}, qth[4] = {0, 0, 0, 0};
  ozaki::each_digit([&](auto pc) {
    constexpr int P = decltype(pc)::value;
    uint32_t A[4], T[4];
    x.template digit<P>(A);
    // order of the 8 x 8 blocks: (inputs 0-7, rows 0-7), (inputs 0-7, rows 8-15), (inputs 8-15, rows 0-7), (inputs 8-15, rows 8-15)
    ozaki::ldsm_x4_trans(T, &dt[P][(lane & 7) + 8 * (lane >> 4)][8 * ((lane >> 3) & 1)]);
    float d[4], e[4];
    G::mul(d, B, A);
    G::mul(e, B, T);
    for (int r = 0; r < 4; ++r) ozaki::comp_split_add<true>(P, q[r], qh[r], d[r], qt[r], qth[r], e[r]);
  });
  Q a[4], b[4];
  for (int r = 0; r < 4; ++r) {
    ozaki::comp_split_join(q[r], qh[r]); ozaki::comp_split_join(qt[r], qth[r]);
    a[r] = {ozaki::comp_end(q[r])}; b[r] = {ozaki::comp_end(qt[r])};
  }
  put<G>(o[6], a);
  put<G>(o[7], b);
}
// Coefficients with the sum CS. execute_sum uses WideSum, because two products together exceed the limit of PairSum at CS = 601
constexpr int NS = 6;
template <long long CS> __global__ void k_sum(const Mat* in, Out* out) {
  const Mat& M = in[blockIdx.x];
  Out& o = out[blockIdx.x];
  const int lane = threadIdx.x;
  auto cb = [&](int n, int k) { return (float)M.c[n][k]; };
  auto vb = [&](int m, int k) { return Q{M.v[m][k]}; };
  auto v5 = [&](int m, int k) { return Q{M.v[m][k] >> 3}; };
  auto cf = [&](int m, int k) { return k < 16 ? (float)M.c[m & 7][k] : k < 22 ? 0.f : 99.f; };   // 99: must not be used, K = 22
  auto vl = [&](int k, int n) { return Q{k < 16 ? M.v[n][k] : 0}; };
  Q c[1][4];
  { typedef MM<ozaki::side::b, 16, 6, ozaki::sum::wide, CS> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, vb), c); put<G>(o[0], c[0]); }
  { typedef MM<ozaki::side::b, 16, 6, ozaki::sum::pair, CS> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, vb), c); put<G>(o[1], c[0]); }
  { typedef MM<ozaki::side::b, 16, 5, ozaki::sum::wide, CS> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, v5), c); put<G>(o[2], c[0]); }
  { typedef MM<ozaki::side::b, 16, 5, ozaki::sum::pair, CS> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, v5), c); put<G>(o[3], c[0]); }
  { typedef MM<ozaki::side::a, 22, 6, ozaki::sum::pair, CS> G; G().execute({G::make_coef(lane, ozaki::pack2, cf)}, G::split(lane, vl), c); put<G>(o[4], c[0]); }
  {
    typedef MM<ozaki::side::a, 22, 6, ozaki::sum::wide, CS> G;
    typedef MM<ozaki::side::b, 16, 6, ozaki::sum::wide, CS> H;
    ozaki::execute_sum<G, H>(G::make_coef(lane, ozaki::pack2, cf), G::split(lane, vl), H::make_coef(lane, ozaki::pack2, cb), H::split(lane, vb), c[0]);
    put<G>(o[5], c[0]);
  }
}
// The forms with engine: INT8 with coefficients in one and in two numbers, on either side, 7 and 8 bytes, 16 and 22 inputs.
// The values cover the full range of int64: with 8 bytes the INT8 form is right mod 2^64 without any condition on them
constexpr int NE = 9;
template <ozaki::side X, int K, int D, int CMAX, ozaki::tc E> using ME = decltype(ozaki::size<16, 8, K>() + ozaki::precision<Q>() + ozaki::coefficient<X, 0, CMAX>() +
    ozaki::digits<D>() + ozaki::composition<ozaki::sum::pair>() + ozaki::function::mm() + ozaki::level::warp() + ozaki::engine<E>());
template <int CMAX> __global__ void k_engine(const Mat* in, Out* out, int* used) {
  const Mat& M = in[blockIdx.x];
  Out& o = out[blockIdx.x];
  const int lane = threadIdx.x;
  constexpr ozaki::tc I = ozaki::tc::int8;
  auto cb = [&](int n, int k) { return k < 16 ? (float)M.c[n][k] : k < 22 ? 0.f : 99.f; };
  auto cf = [&](int m, int k) { return k < 16 ? (float)M.c[m & 7][k] : k < 22 ? 0.f : 99.f; };   // 99: must not be used, K = 22
  auto vb = [&](int m, int k) { return Q{k < 16 ? M.v[m][k] : 0}; };
  auto v5 = [&](int m, int k) { return Q{M.v[m][k] >> 9}; };
  auto vl = [&](int k, int n) { return Q{k < 16 ? M.v[n][k] : 0}; };
  Q c[1][4];
  { typedef ME<ozaki::side::b, 16, 6, CMAX, I> G; G().execute({G::make_coef(lane, 0, cb)}, G::split(lane, vb), c); put<G>(o[0], c[0]); }
  { typedef ME<ozaki::side::b, 16, 5, CMAX, I> G; G().execute({G::make_coef(lane, 0, cb)}, G::split(lane, v5), c); put<G>(o[1], c[0]); }
  { typedef ME<ozaki::side::b, 22, 6, CMAX, I> G; G().execute({G::make_coef(lane, 0, cb)}, G::split(lane, vb), c); put<G>(o[2], c[0]); }
  { typedef ME<ozaki::side::a, 16, 6, CMAX, I> G; G().execute({G::make_coef(lane, 0, cf)}, G::split(lane, vl), c); put<G>(o[3], c[0]); }
  { typedef ME<ozaki::side::a, 22, 5, CMAX, I> G; G().execute({G::make_coef(lane, 0, cf)}, G::split(lane, [&](int k, int n) { return Q{k < 16 ? M.v[n][k] >> 9 : 0}; }), c); put<G>(o[4], c[0]); }
  { typedef ME<ozaki::side::a, 22, 6, CMAX, I> G; G().execute({G::make_coef(lane, 0, cf)}, G::split(lane, vl), c); put<G>(o[5], c[0]); }
  {
    typedef ME<ozaki::side::a, 22, 6, CMAX, I> G; typedef ME<ozaki::side::b, 16, 6, CMAX, I> H;
    ozaki::execute_sum<G, H>(G::make_coef(lane, 0, cf), G::split(lane, vl), H::make_coef(lane, 0, cb), H::split(lane, vb), c[0]);
    put<G>(o[6], c[0]);
  }
  // fp16 and by_gpu, with values that satisfy the condition of the FP16 form (|v| < 2^49)
  { typedef ME<ozaki::side::b, 16, 5, CMAX, ozaki::tc::fp16> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, [&](int m, int k) { return Q{M.v[m][k] >> 15}; }), c); put<G>(o[7], c[0]); }
  { typedef ME<ozaki::side::b, 16, 5, CMAX, ozaki::tc::by_gpu> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, [&](int m, int k) { return Q{M.v[m][k] >> 15}; }), c); put<G>(o[8], c[0]);
    if (blockIdx.x == 0 && lane == 0) *used = std::is_same<typename G::acc_type, int>::value; }
}
// Random coefficients in [-CMAX, CMAX]. zero: their sum is made 0 (the FP16 forms are compared too); otherwise the sum is free and some
// matrices hold only the extreme values
template <int CMAX> bool check_engine(Mat* in, Out* o, std::mt19937_64& rng, bool zero) {
  const int lim = zero ? 40 : CMAX;
  for (int b = 0; b < NB; ++b) {
    for (auto& r : in[b].v) for (auto& x : r) x = b % 4 == 0 ? ((rng() & 1) ? INT64_MAX : INT64_MIN) : (long long)rng();
    for (auto& r : in[b].c) {
      int sum = 0;
      for (auto& x : r) { x = !zero && b % 8 < 2 ? (b % 8 ? lim : -lim) : (int)(rng() % (2 * lim + 1)) - lim; sum += x; }
      if (zero) for (int k = 0; sum != 0; k = (k + 1) & 15) { const int d = sum > 0 ? -1 : 1; r[k] += d; sum += d; }
    }
  }
  int* used;
  if (cudaMallocManaged(&used, sizeof(int))) { printf("allocation failed\n"); return false; }
  k_engine<CMAX><<<NB, 32>>>(in, o, used);
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); return false; }
  typedef unsigned long long U;
  long bad[NE] = {};
  for (int b = 0; b < NB; ++b) for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    U s = 0, s9 = 0, s15 = 0, sa = 0, sa9 = 0;
    for (int k = 0; k < 16; ++k) {
      const long long v = in[b].v[m][k], a = in[b].v[n][k];
      const U c = (U)(long long)in[b].c[n][k], ca = (U)(long long)in[b].c[m & 7][k];
      s += (U)v * c; s9 += (U)(v >> 9) * c; s15 += (U)(v >> 15) * c; sa += (U)a * ca; sa9 += (U)(a >> 9) * ca;
    }
    const U want[NE] = {s, s9, s, sa, sa9, sa, sa + s, s15, s15};
    for (int f = 0; f < NE; ++f) bad[f] += (U)o[b][f][m][n] != want[f];
  }
  long t = 0;
  const bool i8 = *used;
  for (int f = 0; f < NE; ++f) if (f < 7 || zero || (f == 8 && i8)) t += bad[f];   // the FP16 forms are right only if the coefficients sum to 0
  printf("engine, |coefficient| <= %-5d sum %s: %ld sums differ from int64 (INT8 forms%s; by_gpu chose %s)\n", lim, zero ? "0  " : "any", t, zero ? ", fp16, by_gpu" : "", i8 ? "int8" : "fp16");
  cudaFree(used);
  return t == 0;
}
// The forms on 16-bit halves (half.cuh), with the same matrices as check_engine: call it right after that. The first 7 forms are int8_half,
// the next 6 fp16_byte with CMAX not used, the last 2 int8_half with the coefficients from from_odd. The fp16_byte forms are right only if the coefficients sum to 0
constexpr int NH = 15;
typedef long long OutH[NH][16][8];
template <int CMAX> __global__ void k_half(const Mat* in, OutH* out) {
  const Mat& M = in[blockIdx.x];
  OutH& o = out[blockIdx.x];
  const int lane = threadIdx.x;
  auto cb = [&](int n, int k) { return k < 16 ? (float)M.c[n][k] : k < 22 ? 0.f : 99.f; };
  auto cf = [&](int m, int k) { return k < 6 ? 0.f : k < 22 ? (float)M.c[m & 7][k - 6] : 99.f; };   // the last block of 8 inputs is used, too
  auto vb = [&](int m, int k) { return Q{k < 16 ? M.v[m][k] : 0}; };
  auto v9 = [&](int m, int k) { return Q{k < 16 ? M.v[m][k] >> 9 : 0}; };
  auto vl = [&](int k, int n) { return Q{k < 6 ? 12345 : M.v[n][k - 6]}; };
  auto vl9 = [&](int k, int n) { return Q{k < 6 ? 12345 : M.v[n][k - 6] >> 9}; };
  auto run = [&]<ozaki::tc E>(std::integral_constant<ozaki::tc, E>, int f) {
    using ozaki::side;
    Q c[1][4];
    { typedef ME<side::b, 16, 6, CMAX, E> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, vb), c); put<G>(o[f], c[0]); }
    { typedef ME<side::b, 16, 5, CMAX, E> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, v9), c); put<G>(o[f + 1], c[0]); }
    { typedef ME<side::b, 22, 6, CMAX, E> G; G().execute({G::make_coef(lane, ozaki::pack2, cb)}, G::split(lane, vb), c); put<G>(o[f + 2], c[0]); }
    { typedef ME<side::a, 22, 6, CMAX, E> G; G().execute({G::make_coef(lane, ozaki::pack2, cf)}, G::split(lane, vl), c); put<G>(o[f + 3], c[0]); }
    { typedef ME<side::a, 22, 5, CMAX, E> G; G().execute({G::make_coef(lane, ozaki::pack2, cf)}, G::split(lane, vl9), c); put<G>(o[f + 4], c[0]); }
    {
      typedef ME<side::a, 22, 6, CMAX, E> G; typedef ME<side::b, 16, 6, CMAX, E> H;
      ozaki::execute_sum<G, H>(G::make_coef(lane, ozaki::pack2, cf), G::split(lane, vl), H::make_coef(lane, ozaki::pack2, cb), H::split(lane, vb), c[0]);
      put<G>(o[f + 5], c[0]);
    }
  };
  run(std::integral_constant<ozaki::tc, ozaki::tc::int8_half>{}, 0);
  {  // coefficients in A with 16 inputs
    typedef ME<ozaki::side::a, 16, 6, CMAX, ozaki::tc::int8_half> G;
    Q c[1][4];
    G().execute({G::make_coef(lane, 0, [&](int m, int k) { return M.c[m & 7][k]; })}, G::split(lane, [&](int k, int n) { return Q{M.v[n][k]}; }), c);
    put<G>(o[6], c[0]);
  }
  run(std::integral_constant<ozaki::tc, ozaki::tc::fp16_byte>{}, 7);
  auto odd = [&]<class G>(G, auto cc, auto v, int f) {
    const auto a = G::make_coef(lane, 0, cc);
    uint32_t w[G::WC1];
    for (int i = 0; i < G::WC1; ++i) w[i] = a.w[G::WC1 + i];
    Q c[1][4];
    G().execute({G::from_odd(w)}, G::split(lane, v), c); put<G>(o[f], c[0]);
  };
  odd(ME<ozaki::side::b, 16, 6, CMAX, ozaki::tc::int8_half>{}, cb, vb, 13);
  odd(ME<ozaki::side::a, 22, 6, CMAX, ozaki::tc::int8_half>{}, cf, vl, 14);
}
template <int CMAX> bool check_half(const Mat* in, bool zero) {
  OutH* o;
  if (cudaMallocManaged(&o, NB * sizeof(OutH))) { printf("allocation failed\n"); return false; }
  k_half<CMAX><<<NB, 32>>>(in, o);
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); return false; }
  typedef unsigned long long U;
  long bad[2] = {};
  for (int b = 0; b < NB; ++b) for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    U s = 0, s9 = 0, sa = 0, sa9 = 0;
    for (int k = 0; k < 16; ++k) {
      const long long v = in[b].v[m][k], a = in[b].v[n][k];
      const U c = (U)(long long)in[b].c[n][k], ca = (U)(long long)in[b].c[m & 7][k];
      s += (U)v * c; s9 += (U)(v >> 9) * c; sa += (U)a * ca; sa9 += (U)(a >> 9) * ca;
    }
    const U want[NH] = {s, s9, s, sa, sa9, sa + s, sa, s, s9, s, sa, sa9, sa + s, s, sa};
    for (int f = 0; f < NH; ++f) bad[f >= 7 && f < 13] += (U)o[b][f][m][n] != want[f];
  }
  cudaFree(o);
  printf("halves, CMAX %-5d sum %s: int8_half %ld of %d sums differ from int64", CMAX, zero ? "0  " : "any", bad[0], 9 * NB * 128);
  if (zero) printf(", fp16_byte %ld of %d", bad[1], 6 * NB * 128);
  printf("\n");
  return bad[0] == 0 && (!zero || bad[1] == 0);
}
// fp16_byte with the coefficient sum CS and |v| up to 2^63, and at the limit max(P, N) = 3279 (values of all 0 or all 1 bits)
template <long long CS, int D> __global__ void k_fbyte(const Mat* in, Out* out) {
  const Mat& M = in[blockIdx.x];
  const int lane = threadIdx.x;
  typedef decltype(ozaki::size<16, 8, 16>() + ozaki::precision<Q>() + ozaki::coefficient<ozaki::side::b, CS>() + ozaki::digits<D>() + ozaki::composition<ozaki::sum::pair>() +
                   ozaki::function::mm() + ozaki::level::warp() + ozaki::engine<ozaki::tc::fp16_byte>()) G;
  Q c[1][4];
  G().execute({G::make_coef(lane, ozaki::pack2, [&](int n, int k) { return (float)M.c[n][k]; })}, G::split(lane, [&](int m, int k) { return Q{M.v[m][k]}; }), c);
  put<G>(out[blockIdx.x][0], c[0]);
}
template <long long CS, int D> bool check_fbyte(Mat* in, Out* o, std::mt19937_64& rng) {
  for (int b = 0; b < NB; ++b) {
    for (auto& r : in[b].v) for (int k = 0; k < 16; ++k) {
      const int e = b % 4;                                    // e = 0, 1: every byte with a positive coefficient is 255 and the others 0, or the reverse
      r[k] = e < 2 ? ((k < 2) == (e == 0) ? -1LL : 0LL) : (long long)rng();
      if (D == 5) r[k] = e < 2 ? (r[k] ? (1LL << 55) - 1 : -(1LL << 55)) : r[k] >> 8;
    }
    for (auto& r : in[b].c) {                                 // P = 3279 or less, P - N = CS
      const int p = CS < 0 ? 3279 + (int)CS : 3279, n = p - (int)CS;
      for (int& x : r) x = 0;
      r[0] = p / 2; r[1] = p - p / 2; r[2 + rng() % 7] = -(n / 2); r[9 + rng() % 7] = -(n - n / 2);
    }
  }
  k_fbyte<CS, D><<<NB, 32>>>(in, o);
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); return false; }
  long bad = 0;
  for (int b = 0; b < NB; ++b) for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    unsigned long long s = 0;
    for (int k = 0; k < 16; ++k) s += (unsigned long long)in[b].v[m][k] * (unsigned long long)(long long)in[b].c[n][k];
    bad += (unsigned long long)o[b][0][m][n] != s;
  }
  printf("fp16_byte, %d digits, coefficient sum %-4lld max(P, N) = 3279: %ld of %d sums differ from int64\n", D + 2, CS, bad, NB * 128);
  return bad == 0;
}
// Makes the coefficients sum to CS. For a large |CS| they all have the same sign, so |CS| = 601 is the limit of PairSum
template <long long CS> bool check_sum(Mat* in, Out* o, std::mt19937_64& rng) {
  for (int b = 0; b < NB; ++b) for (auto& r : in[b].c) {
    int sum = 0;
    for (auto& x : r) { x = CS > 100 || CS < -100 ? 0 : (int)(rng() % 17) - 8; sum += x; }
    while (sum != CS) { const int d = sum > CS ? -1 : 1; r[rng() & 15] += d; sum += d; }
  }
  k_sum<CS><<<NB, 32>>>(in, o);
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); return false; }
  long bad[NS] = {};
  for (int b = 0; b < NB; ++b) for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    long long s = 0, s8 = 0, sa = 0;
    for (int k = 0; k < 16; ++k) { s += in[b].v[m][k] * in[b].c[n][k]; s8 += (in[b].v[m][k] >> 3) * in[b].c[n][k]; sa += in[b].v[n][k] * in[b].c[m & 7][k]; }
    const long long want[NS] = {s, s, s8, s8, sa, sa + s};
    for (int f = 0; f < NS; ++f) bad[f] += o[b][f][m][n] != want[f];
  }
  long t = 0;
  for (long x : bad) t += x;
  printf("coefficient sum %-4lld %ld of %d sums differ from int64 (%d forms)\n", CS, t, NS * NB * 128, NS);
  return t == 0;
}
// coef_ok at and just beyond each limit
bool check_coef_ok() {
  using ozaki::side; using ozaki::sum; using ozaki::tc;
  // inputs 0 and 1 (each up to 2048), 2 and 3 hold the positive and the negative part
  auto pn = [](int p, int n) { return [=](int, int k) { return k == 0 ? p / 2 : k == 1 ? p - p / 2 : k == 2 ? -(n / 2) : k == 3 ? -(n - n / 2) : 0; }; };
  typedef MM<side::b, 16, 6, sum::wide> W; typedef MM<side::a, 22, 6, sum::pair> P; typedef MM<side::b, 16, 6, sum::pair> Q0;
  typedef MM<side::b, 16, 6, sum::pair, 601> P6; typedef MM<side::b, 16, 6, sum::pair, 602> P7;
  typedef ME<side::b, 16, 6, 490, tc::int8> I;
  typedef ME<side::b, 16, 6, 490, tc::int8_half> H; typedef ME<side::b, 16, 6, 2048, tc::fp16_byte> F;
  const bool r[] = {
    ozaki::coef_ok<W>(pn(2049, 2049)), !ozaki::coef_ok<W>(pn(2050, 2050)), !ozaki::coef_ok<W>(pn(3, 2)),
    ozaki::coef_ok<P>(pn(1204, 1204)), !ozaki::coef_ok<P>(pn(1205, 1205)),
    ozaki::coef_ok<P6>(pn(601, 0)), !ozaki::coef_ok<P6>(pn(602, 1)), !ozaki::coef_ok<P7>(pn(602, 0)),
    ozaki::coef_ok<P, Q0>(pn(602, 602), pn(602, 602)), !ozaki::coef_ok<P, Q0>(pn(602, 602), pn(603, 603)),
    !ozaki::coef_ok<W>([](int, int k) { return k == 0 ? 0.5 : k == 1 ? -0.5 : 0.; }),
    ozaki::coef_ok<I>(pn(980, 3)), !ozaki::coef_ok<I>(pn(982, 3)),
    ozaki::coef_ok<H>(pn(980, 3)), !ozaki::coef_ok<H>(pn(982, 3)),
    ozaki::coef_ok<F>(pn(3279, 3279)), !ozaki::coef_ok<F>(pn(3280, 3280)), !ozaki::coef_ok<F>(pn(3, 2)),
    !ozaki::coef_ok<W>([](int out, int k) { return out == 7 && k == 15 ? 1 : 0; })};
  int bad = 0;
  for (bool x : r) bad += !x;
  printf("coef_ok              %d of %d cases wrong\n", bad, (int)(sizeof(r) / sizeof(r[0])));
  return bad == 0;
}
int main() {
  std::mt19937_64 rng(1);
  Mat* in; Out* o;
  if (cudaMallocManaged(&in, NB * sizeof(Mat)) || cudaMallocManaged(&o, NB * sizeof(*o))) { printf("allocation failed\n"); return 1; }
  for (int b = 0; b < NB; ++b) {
    // Small random coefficients with the sum 0. In one matrix of 4 the values are +-(2^51 - 1). The true sums fit in int64
    for (auto& r : in[b].v) for (auto& x : r) {
      const long long lim = (1LL << 51) - 1;
      x = b % 4 == 0 ? ((rng() & 1) ? lim : -lim) : (long long)(rng() % (2 * lim + 1)) - lim;
    }
    for (auto& r : in[b].c) {
      int sum = 0;
      for (auto& x : r) { x = (int)(rng() % 17) - 8; sum += x; }
      for (int k = 0; sum != 0; k = (k + 1) & 15) { const int d = sum > 0 ? -1 : 1; r[k] += d; sum += d; }
    }
    // half of the matrices: a band of larger coefficients with the sum 0
    const int L[7] = {2, -27, 270, -490, 270, -27, 2};
    for (int n = 0; n < 8; ++n) if (b % 2) for (int k = 0; k < 16; ++k) in[b].c[n][k] = (k >= n && k < n + 7) ? L[k - n] : 0;
  }
  k_mul<<<NB, 32>>>(in, o);
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  long bad[NF] = {};
  for (int b = 0; b < NB; ++b)
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        long long s = 0, s8 = 0, sa = 0;          // 6 digits, 5 digits with the values divided by 8, coefficients in A
        for (int k = 0; k < 16; ++k) {
          s += in[b].v[m][k] * in[b].c[n][k];
          s8 += (in[b].v[m][k] >> 3) * in[b].c[n][k];
          sa += in[b].v[n][k] * in[b].c[m & 7][k];
        }
        const long long want[NF] = {s, s, s8, s8, sa, sa + s, s, s, s, s8};
        for (int f = 0; f < NF; ++f) bad[f] += o[b][f][m][n] != want[f];
      }
  const char* nm[NF] = {"6 digits, wide", "6 digits, pair", "5 digits, wide", "5 digits, pair", "coefficient left", "execute_sum", "comp_split_add", "ldmatrix", "6 digits, perm", "5 digits, perm"};
  bool ok = check_coef_ok();
  for (int f = 0; f < NF; ++f) { printf("%-20s %ld of %d sums differ from int64\n", nm[f], bad[f], NB * 128); ok &= bad[f] == 0; }
  ok &= check_sum<0>(in, o, rng); ok &= check_sum<3>(in, o, rng); ok &= check_sum<-5>(in, o, rng); ok &= check_sum<601>(in, o, rng); ok &= check_sum<-601>(in, o, rng);
  ok &= check_engine<127>(in, o, rng, true); ok &= check_half<127>(in, true); ok &= check_engine<2048>(in, o, rng, true); ok &= check_half<2048>(in, true);
  ok &= check_engine<127>(in, o, rng, false); ok &= check_half<127>(in, false); ok &= check_engine<490>(in, o, rng, false); ok &= check_half<490>(in, false); ok &= check_engine<32639>(in, o, rng, false); ok &= check_half<32639>(in, false);
  ok &= check_fbyte<0, 5>(in, o, rng); ok &= check_fbyte<0, 6>(in, o, rng); ok &= check_fbyte<3, 5>(in, o, rng); ok &= check_fbyte<-5, 6>(in, o, rng);
  ok &= check_fbyte<601, 5>(in, o, rng); ok &= check_fbyte<-601, 6>(in, o, rng);
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}

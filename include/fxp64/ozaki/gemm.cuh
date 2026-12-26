// Exact products of a matrix of fxp values and a matrix of small integer coefficients on the Tensor Cores.
//
// This is a special case of the Ozaki scheme (error-free splitting into digits): only the values are split, because the coefficients fit in
// one or two low-precision numbers. The result equals, bit for bit, the sum of the products computed in int64. It is not a general GEMM.
//
// The interface follows cuBLASDx: descriptors are joined with +, tensors (address and strides) are passed in, and execute is called.
//
//   using MM = decltype(ozaki::size<16, 8, 22>() + ozaki::precision<fxp<48>>() + ozaki::coefficient<ozaki::side::a>()
//                       + ozaki::digits<6>() + ozaki::composition<ozaki::sum::wide>() + ozaki::function::mm() + ozaki::level::warp());
//   const auto x = MM::split(lane, ozaki::make_tensor(ptr, {stride_k, stride_n}));   // step 1
//   fxp<48> c[2][4];
//   MM().execute(coef, x, c);                                                        // steps 3 and 4 (coef comes from step 2)
//
// C (M x N) = A (M x K) B (K x N), with M = 16, N = 8 and 8 < K <= 24. One warp computes one product, and each lane receives 4 elements of C
// in registers: element r is at (MM::row(lane, r), MM::col(lane, r)). With coefficient<side::a> A holds the coefficients and B the values,
// with side::b the other way round. If the coefficients of each output sum to a constant other than 0, write it as in
// coefficient<side::a, 3>. The coefficients are integers, so the number of fraction bits of the values does not change.
//
// Differences from cuBLASDx: the coefficients are packed beforehand (coef_type), and S products of the same values with different
// coefficients can be computed at once. execute_sum recombines A1 B1 + A2 B2 only once. For other combinations, call mul and mac inside
// each_digit.
//
// The instruction is selected by adding engine<X> as the 8th and last descriptor (FP16 if omitted):
//   tc::fp16    HMMA, digits of 10 bits
//   tc::int8    IMMA, digits of 8 bits (int8.cuh). digits<5> and digits<6> then mean 7 and 8 bytes
//   tc::int8_half, tc::fp16_byte  other ways to split the values for IMMA and HMMA (half.cuh). Same number of bytes as tc::int8. Not timed
//   tc::by_gpu  tc::fp16 or tc::int8, depending on the GPU generation the kernel is compiled for (tc_of_gpu)
// The bits of the result are the same for all of them. The number of words and the type of the accumulator differ, so code that calls mul
// directly should use digit_type, acc_type, mul<P> and ND.
//
// The caller must satisfy the conditions at the top of split.cuh, coef.cuh, mma.cuh, compose.cuh, int8.cuh and half.cuh; otherwise the result is wrong
// without any error. Two aids: coef_ok checks the coefficients on the host, and defining FXP64_OZAKI_CHECK before the include makes split
// stop the kernel at a value out of range (for debugging: it adds instructions).
//
// Not included by fxp64.cuh: include fxp64/ozaki/gemm.cuh. Needs C++20 (requires, template parameters of lambdas) and sm_80 or later
#pragma once
#include "../fxp.cuh"
#include "coef.cuh"
#include "compose.cuh"
#include "half.cuh"
#include "int8.cuh"
#include "mma.cuh"
#include "split.cuh"
#ifdef FXP64_OZAKI_CHECK
#include <cstdio>
#endif

namespace fxp64::ozaki {
// ---------------------------------------------------------------- descriptors
enum class side { a, b };
enum class sum { wide, pair };                                // form of the recombination (WideSum, PairSum in compose.cuh)
template <int M_, int N_, int K_> struct size { static constexpr bool ozaki_op = true; static constexpr int M = M_, N = N_, K = K_; };
template <class V> struct precision { static constexpr bool ozaki_op = true; typedef V value_type; };
// CS: sum of the coefficients of each output. CMAX: upper bound of |coefficient|, used only by the INT8 form (up to 127 the coefficients
// are not split, which halves the number of IMMA)
template <side X, long long CS = 0, int CMAX = 2048> struct coefficient {
  static constexpr bool ozaki_op = true; static constexpr side coef_side = X; static constexpr long long coef_sum = CS; static constexpr int coef_max = CMAX;
};
template <int D, pick X = pick::mask> struct digits { static constexpr bool ozaki_op = true; static constexpr int ND = D; static constexpr pick PK = X; };   // X: how digits are extracted (split.cuh)
template <sum X> struct composition { static constexpr bool ozaki_op = true; template <int D> using sum_type = typename std::conditional<X == sum::pair, PairSum<D>, WideSum<D>>::type; };
namespace function { struct mm { static constexpr bool ozaki_op = true, is_mm = true; }; }
namespace level { struct warp { static constexpr bool ozaki_op = true, is_warp = true; }; }
enum class tc { fp16, int8, by_gpu, int8_half, fp16_byte };                         // Tensor Core instruction
template <tc X> struct engine { static constexpr tc TC = X; };
// The choice of by_gpu: the INT8 form needs fewer instructions for splitting, so it is used where IMMA is at least as fast as HMMA.
// This rests only on measured instruction rates (instructions/s of the whole GPU), not on timings of complete kernels:
//   sm_89  (RTX 4060 Laptop)               HMMA m16n8k16 7.97e9, IMMA m16n8k32 1.58e10  -> INT8
//   sm_100 (GB200)                         HMMA 1.39e11, IMMA 1.46e11                   -> INT8
//   sm_103 (GB300)                         HMMA 1.40e11, IMMA 1.93e10 (about 1/7)       -> FP16
//   sm_120 (RTX PRO 6000 Blackwell Max-Q)  HMMA 1.07e11, IMMA 1.08e11                   -> INT8
//   others                                 not measured                                 -> FP16
// __CUDA_ARCH__ is undefined on the host, where by_gpu therefore means FP16: do not use the size or the coefficients of a by_gpu type on the
// host, nor put such a type in the arguments of a kernel. To build tables on the host, build them for both tc::fp16 and tc::int8.
// If the two forms need different kernel arguments or shared memory, choose the kernel at run time with tc_of_arch instead
__host__ __device__ constexpr tc tc_of_arch(int arch) {       // arch: compute capability, major 100 + minor 10 (as __CUDA_ARCH__)
  return arch == 890 || arch == 1000 || arch == 1200 ? tc::int8 : tc::fp16;
}
__host__ __device__ constexpr tc tc_of_gpu() {
#ifdef __CUDA_ARCH__
  return tc_of_arch(__CUDA_ARCH__);
#else
  return tc::fp16;
#endif
}

// ---------------------------------------------------------------- checks
// Stops the kernel if v is not in [-2^(BITS - 1), 2^(BITS - 1)). Does nothing unless FXP64_OZAKI_CHECK is defined
template <int BITS> __device__ __forceinline__ void check_value(unsigned long long v) {
#ifdef FXP64_OZAKI_CHECK
  if constexpr (BITS < 64) {
    if ((v + (1ULL << (BITS - 1))) >> BITS) { printf("fxp64::ozaki: value %lld does not fit in %d bits\n", (long long)v, BITS); __trap(); }
  }
#endif
}

// ---------------------------------------------------------------- tensor: element (i, j) is p[i d0 + j d1]
struct strided { int d0, d1; };
template <class T> struct tensor {
  const T* p; strided l;
  __device__ __forceinline__ T operator()(int i, int j) const { return p[i * l.d0 + j * l.d1]; }
};
template <class T> __device__ __forceinline__ tensor<T> make_tensor(const T* p, strided l) { return {p, l}; }

// ---------------------------------------------------------------- complete descriptor, FP16 form
template <class... O> struct desc {
  struct all : O... {};
  typedef typename all::value_type value_type;
  typedef typename all::template sum_type<all::ND> sum_type;
  static constexpr int M = all::M, N = all::N, K = all::K, ND = all::ND;
  static constexpr bool CA = all::coef_side == side::a;
  static constexpr long long CS = all::coef_sum;
  static constexpr pick PK = all::PK;
  static constexpr int coef_max = 2048;                       // FP16 holds the integers up to 2048 exactly; CMAX is not used here
  static_assert(all::is_mm && all::is_warp && M == 16 && N == 8, "ozaki: one warp computes a 16 x 8 product");
  static constexpr int KB = (K + 7) / 8;                      // number of blocks of 8 inputs; inputs from K on are filled with 0
  static_assert(KB == 2 || KB == 3, "ozaki: 8 < K <= 24");
  static constexpr int WC = (CA ? 2 : 1) * KB, WV = (CA ? 1 : 2) * KB;   // words per lane (two FP16 each) of the coefficients and the values
  typedef float acc_type;                                     // type of the accumulator
  typedef uint32_t digit_type[WV];                            // the words of one digit

  __host__ __device__ static constexpr int row(int lane, int r) { return (lane >> 2) + 8 * (r >> 1); }
  __host__ __device__ static constexpr int col(int lane, int r) { return 2 * (lane & 3) + (r & 1); }

  // Step 2: the coefficients of this lane. c(output, input) returns an integer and is called only for inputs below K.
  // pack turns two integers into a pair of FP16 (hpair_h on the host, pack2 in a kernel)
  struct coef_type { uint32_t w[WC]; };
#pragma nv_exec_check_disable
  template <class PACK, class F> __host__ __device__ __forceinline__ static coef_type make_coef(int lane, PACK pack, F c) {
    const int g = lane >> 2, t = 2 * (lane & 3);
    coef_type f;
#pragma unroll
    for (int i = 0; i < WC; ++i) {
      const int out = CA ? g + 8 * (i & 1) : g, k = 8 * (CA ? i >> 1 : i) + t;
      const bool in0 = k < K, in1 = k + 1 < K;
      f.w[i] = pack(in0 ? c(out, k) : 0, in1 ? c(out, k + 1) : 0);
    }
    return f;
  }

  // Step 1: the values of this lane. They stay in 64 bits, and a digit is extracted when it is used.
  // v takes the indices of the matrix it stands for: v(input, output) if it is B, v(output, input) if it is A
  struct split_type {
    unsigned long long x[2 * WV];
    template <int P> __device__ __forceinline__ void digit(uint32_t (&a)[WV]) const {
#pragma unroll
      for (int i = 0; i < WV; ++i) a[i] = dpair<P, ND, PK>(x[2 * i], x[2 * i + 1]);
    }
  };
  template <class T> __device__ __forceinline__ static split_type split(int lane, const T& v) {
    const int g = lane >> 2, t = 2 * (lane & 3);
    split_type s;
#pragma unroll
    for (int i = 0; i < WV; ++i) {
      const int kb = CA ? i : i >> 1;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = 8 * kb + t + e;
        s.x[2 * i + e] = (8 * kb + 8 <= K || k < K) ? (unsigned long long)((CA ? v(k, g) : v(g + 8 * (i & 1), k)).v) : 0ull;
        check_value<10 * ND>(s.x[2 * i + e]);
      }
    }
    return s;
  }

  // Step 3: the sums of products of one digit. mul: D = A B + 1.5 2^23, mac: D += A B. x: pairs of FP16, from split_type::digit or loaded
  // from digits stored in shared memory
  template <bool ACC> __device__ __forceinline__ static void product(float (&d)[4], const coef_type& c, const uint32_t (&x)[WV]) {
    const uint32_t *a = CA ? c.w : x, *b = CA ? x : c.w;
    const uint32_t A[4] = {a[0], a[1], a[2], a[3]}, B[2] = {b[0], b[1]};
    if constexpr (ACC) hmma_acc(d, A, B); else hmma_m(d, A, B);
    if constexpr (KB == 3) { const uint32_t A8[2] = {a[4], a[5]}; hmma8acc(d, A8, b[2]); }
  }
  __device__ __forceinline__ static void mul(float (&d)[4], const coef_type& c, const uint32_t (&x)[WV]) { product<false>(d, c, x); }
  __device__ __forceinline__ static void mac(float (&d)[4], const coef_type& c, const uint32_t (&x)[WV]) { product<true>(d, c, x); }
  template <int P> __device__ __forceinline__ static void mul(float (&d)[4], const coef_type& c, const uint32_t (&x)[WV]) { product<false>(d, c, x); }   // same call as desc8
  template <int P> __device__ __forceinline__ static void mac(float (&d)[4], const coef_type& c, const uint32_t (&x)[WV]) { product<true>(d, c, x); }

  // Steps 3 and 4: S products of the same values with the coefficients c[i]
  template <int S> __device__ __forceinline__ void execute(const coef_type (&c)[S], const split_type& x, value_type (&o)[S][4]) const {
    sum_type s[S];
    each_digit<ND>([&](auto pc) {
      constexpr int P = decltype(pc)::value;
      uint32_t w[WV];
      x.template digit<P>(w);
#pragma unroll
      for (int i = 0; i < S; ++i) { float d[4]; mul(d, c[i], w); s[i].template add<P>(d); }
    });
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) o[i][r] = {s[i].template get<CS>(r)};
  }
};

// ---------------------------------------------------------------- complete descriptor, INT8 form. Called in the same way as desc
// A word holds 4 INT8. The coefficients are stored as [lo or hi][word]. The bytes of the values are already permuted by split, which
// completes step 1
template <int WV, int NB> struct bytes_type {
  uint32_t w[8][WV];                                          // [byte][word]
  // The words needed for weight 2^(8P): byte P (multiplied by lo) and byte P - 1 (multiplied by hi)
  template <int P> __device__ __forceinline__ void digit(uint32_t (&a)[2 * WV]) const {
#pragma unroll
    for (int i = 0; i < WV; ++i) { a[i] = P < NB ? w[P < NB ? P : 0][i] : 0u; a[WV + i] = P > 0 ? w[P > 0 ? P - 1 : 0][i] : 0u; }
  }
};
template <class... O> struct desc8 {
  struct all : O... {};
  typedef typename all::value_type value_type;
  typedef ByteSum sum_type;
  static constexpr int M = all::M, N = all::N, K = all::K;
  static constexpr int NB = (10 * all::ND + 7) / 8;           // bytes per value: 7 for digits<5>, 8 for digits<6>
  static constexpr int ND = 8;                                // number of weights for each_digit; 8 also for NB = 7, because hi goes to the next weight
  static constexpr bool CA = all::coef_side == side::a;
  static constexpr long long CS = all::coef_sum;              // unused (the digits have no offset)
  static_assert(all::is_mm && all::is_warp && M == 16 && N == 8, "ozaki: one warp computes a 16 x 8 product");
  static_assert(K > 8 && K <= 24 && (NB == 7 || NB == 8), "ozaki: 8 < K <= 24, 5 or 6 digits");
  static_assert(all::coef_max >= 1 && all::coef_max <= 32639, "ozaki: |coefficient| <= 32639");
  static constexpr int KB = (K + 15) / 16;                    // number of blocks of 16 inputs; inputs from K on are filled with 0
  static constexpr int coef_max = all::coef_max;
  static constexpr int NC = all::coef_max <= 127 ? 1 : 2;     // INT8 numbers per coefficient
  static constexpr int WC1 = (CA ? 2 : 1) * KB, WC = NC * WC1, WV = (CA ? 1 : 2) * KB;
  typedef int acc_type;
  typedef uint32_t digit_type[2 * WV];
  typedef bytes_type<WV, NB> split_type;

  __host__ __device__ static constexpr int row(int lane, int r) { return (lane >> 2) + 8 * (r >> 1); }
  __host__ __device__ static constexpr int col(int lane, int r) { return 2 * (lane & 3) + (r & 1); }

  struct coef_type { uint32_t w[WC]; };
#pragma nv_exec_check_disable
  template <class PACK, class F> __host__ __device__ __forceinline__ static coef_type make_coef(int lane, PACK, F c) {   // PACK is unused
    const int g = lane >> 2, t = 4 * (lane & 3);
    coef_type f;
#pragma unroll
    for (int i = 0; i < WC1; ++i) {
      const int out = CA ? g + 8 * (i & 1) : g, k = 16 * (CA ? i >> 1 : i) + t;
      const int e[4] = {k < K ? (int)c(out, k) : 0, k + 1 < K ? (int)c(out, k + 1) : 0, k + 2 < K ? (int)c(out, k + 2) : 0, k + 3 < K ? (int)c(out, k + 3) : 0};
      if constexpr (NC == 1) f.w[i] = pack4(e[0], e[1], e[2], e[3]);
      else {
        f.w[i] = pack4(coef_lo(e[0]), coef_lo(e[1]), coef_lo(e[2]), coef_lo(e[3]));
        f.w[WC1 + i] = pack4(coef_hi(e[0]), coef_hi(e[1]), coef_hi(e[2]), coef_hi(e[3]));
      }
    }
    return f;
  }

  template <class T> __device__ __forceinline__ static split_type split(int lane, const T& v) {
    const int g = lane >> 2, t = 4 * (lane & 3);
    split_type s;
#pragma unroll
    for (int i = 0; i < WV; ++i) {
      const int kb = CA ? i : i >> 1;
      uint32_t lo[4], hi[4], o[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int k = 16 * kb + t + e;
        const unsigned long long x = (16 * kb + 16 <= K || k < K) ? (unsigned long long)((CA ? v(k, g) : v(g + 8 * (i & 1), k)).v) : 0ull;
        check_value<8 * NB>(x);
        lo[e] = (uint32_t)x; hi[e] = (uint32_t)(x >> 32);
      }
      transpose_bytes(o, lo);
#pragma unroll
      for (int p = 0; p < 4; ++p) s.w[p][i] = o[p];
      transpose_bytes(o, hi);
#pragma unroll
      for (int p = 0; p < 4; ++p) s.w[4 + p][i] = o[p];
    }
    return s;
  }

  // Step 3: the sums of products of weight 2^(8P). mac: D +=, mul: D =. Only the top byte (NB - 1) is multiplied as signed
  template <int P> __device__ __forceinline__ static void mac(int (&d)[4], const coef_type& c, const uint32_t (&x)[2 * WV]) {
    if constexpr (P < NB) one<P == NB - 1>(d, c.w, x);
    if constexpr (NC == 2 && P > 0) one<P == NB>(d, c.w + WC1, x + WV);
  }
  template <int P> __device__ __forceinline__ static void mul(int (&d)[4], const coef_type& c, const uint32_t (&x)[2 * WV]) {
    d[0] = d[1] = d[2] = d[3] = 0;
    mac<P>(d, c, x);
  }
  template <bool S> __device__ __forceinline__ static void one(int (&d)[4], const uint32_t* c, const uint32_t* x) {   // S: whether the byte of the values is signed
    if constexpr (CA) imma_acc<16 * KB, true, S>(d, c, x); else imma_acc<16 * KB, S, true>(d, x, c);
  }

  template <int S> __device__ __forceinline__ void execute(const coef_type (&c)[S], const split_type& x, value_type (&o)[S][4]) const {
    sum_type s[S];
    each_digit<ND>([&](auto pc) {
      constexpr int P = decltype(pc)::value;
      digit_type w;
      x.template digit<P>(w);
#pragma unroll
      for (int i = 0; i < S; ++i) { int d[4]; mul<P>(d, c[i], w); s[i].template add<P>(d); }
    });
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) o[i][r] = {s[i].get(r)};
  }
};

// ---------------------------------------------------------------- complete descriptors on 16-bit halves (half.cuh). Called in the same way as desc
// Steps 3 and 4 for the descriptor G: S products of the same values with the coefficients c[i]
template <class G, int S>
__device__ __forceinline__ void execute_digits(const typename G::coef_type (&c)[S], const typename G::split_type& x, typename G::value_type (&o)[S][4]) {
  typename G::sum_type s[S];
  each_digit<G::ND>([&](auto pc) {
    constexpr int P = decltype(pc)::value;
    typename G::digit_type w;
    x.template digit<P>(w);
#pragma unroll
    for (int i = 0; i < S; ++i) { typename G::acc_type d[4]; G::template mul<P>(d, c[i], w); s[i].template add<P>(d); }
  });
#pragma unroll
  for (int i = 0; i < S; ++i)
#pragma unroll
    for (int r = 0; r < 4; ++r) o[i][r] = {s[i].template get<G::CS>(r)};
}
// The values are distributed over the lanes as in desc, two per word
template <class G, class SPLIT, int BITS, class T> __device__ __forceinline__ SPLIT split_halves(int lane, const T& v) {
  const int g = lane >> 2, t = 2 * (lane & 3);
  SPLIT s;
#pragma unroll
  for (int i = 0; i < G::WV; ++i) {
    const int kb = G::CA ? i : i >> 1;
    unsigned long long x[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int k = 8 * kb + t + e;
      x[e] = (8 * kb + 8 <= G::K || k < G::K) ? (unsigned long long)((G::CA ? v(k, g) : v(g + 8 * (i & 1), k)).v) : 0ull;
      check_value<BITS>(x[e]);
    }
    s.set(i, x[0], x[1]);
  }
  return s;
}
template <class... O> struct desc8h {
  struct all : O... {};
  typedef typename all::value_type value_type;
  typedef ByteSum sum_type;
  static constexpr int M = all::M, N = all::N, K = all::K;
  static constexpr bool CA = all::coef_side == side::a;
  static constexpr long long CS = all::coef_sum;              // unused (the digits have no offset)
  static_assert(all::is_mm && all::is_warp && M == 16 && N == 8, "ozaki: one warp computes a 16 x 8 product");
  static_assert(K > 8 && K <= 24 && (all::ND == 5 || all::ND == 6), "ozaki: 8 < K <= 24, 5 or 6 digits");
  static_assert(all::coef_max >= 1 && all::coef_max <= 32639, "ozaki: |coefficient| <= 32639");
  static constexpr int KB = (K + 7) / 8;                      // number of blocks of 8 inputs (16 bytes); inputs from K on are filled with 0
  static constexpr int coef_max = all::coef_max;
  static constexpr int NC = coef_max <= 127 ? 2 : 3;          // coefficient matrices: E, O and, if needed, G
  static constexpr bool S7 = all::ND == 5 && NC == 2;         // leave out the top byte and take byte 6 as signed
  static constexpr int ND = 8;                                // number of weights for each_digit
  static constexpr int WC1 = (CA ? 2 : 1) * KB, WC = NC * WC1, WV = (CA ? 1 : 2) * KB;
  typedef int acc_type;
  typedef uint32_t digit_type[2 * WV];
  typedef half_type<WV> split_type;

  __host__ __device__ static constexpr int row(int lane, int r) { return (lane >> 2) + 8 * (r >> 1); }
  __host__ __device__ static constexpr int col(int lane, int r) { return 2 * (lane & 3) + (r & 1); }

  struct coef_type { uint32_t w[WC]; };                       // [E, O, G][word]
#pragma nv_exec_check_disable
  template <class PACK, class F> __host__ __device__ __forceinline__ static coef_type make_coef(int lane, PACK, F c) {   // PACK is unused
    const int g = lane >> 2, t = 2 * (lane & 3);
    coef_type f;
#pragma unroll
    for (int i = 0; i < WC1; ++i) {
      const int out = CA ? g + 8 * (i & 1) : g, k = 8 * (CA ? i >> 1 : i) + t;
      const int a = k < K ? (int)c(out, k) : 0, b = k + 1 < K ? (int)c(out, k + 1) : 0;
      f.w[i] = pack4(coef_lo(a), 0, coef_lo(b), 0);
      f.w[WC1 + i] = pack4(coef_hi(a), coef_lo(a), coef_hi(b), coef_lo(b));
      if constexpr (NC == 3) f.w[2 * WC1 + i] = pack4(0, coef_hi(a), 0, coef_hi(b));
    }
    return f;
  }
  // The same from the words of O alone (coef_type::w[WC1 .. 2 WC1 - 1]), for a table that holds only O: one PRMT for each word of E and of G
  __device__ __forceinline__ static coef_type from_odd(const uint32_t (&o)[WC1]) {
    coef_type f;
#pragma unroll
    for (int i = 0; i < WC1; ++i) {
      f.w[i] = __byte_perm(o[i], 0u, 0x4341); f.w[WC1 + i] = o[i];
      if constexpr (NC == 3) f.w[2 * WC1 + i] = __byte_perm(o[i], 0u, 0x2404);
    }
    return f;
  }
  template <class T> __device__ __forceinline__ static split_type split(int lane, const T& v) { return split_halves<desc8h, split_type, S7 ? 56 : 64>(lane, v); }

  // Step 3: the sums of products of weight 2^(8P). mac: D +=, mul: D =
  template <int P> __device__ __forceinline__ static void mac(int (&d)[4], const coef_type& c, const uint32_t (&x)[2 * WV]) {
    if constexpr (P & 1) { if constexpr (!(S7 && P == 7)) one<false>(d, c.w + WC1, x); }
    else {
      one<S7 && P == 6>(d, c.w, x);
      if constexpr (NC == 3 && P > 0) one<false>(d, c.w + 2 * WC1, x + WV);
    }
  }
  template <int P> __device__ __forceinline__ static void mul(int (&d)[4], const coef_type& c, const uint32_t (&x)[2 * WV]) {
    d[0] = d[1] = d[2] = d[3] = 0;
    mac<P>(d, c, x);
  }
  template <bool S> __device__ __forceinline__ static void one(int (&d)[4], const uint32_t* c, const uint32_t* x) {   // S: whether the bytes of the values are signed
    const uint32_t *a = CA ? c : x, *b = CA ? x : c;
    imma_acc<32, CA || S, !CA || S>(d, a, b);
    if constexpr (KB == 3) imma_acc<16, CA || S, !CA || S>(d, a + 4, b + 2);
  }

  template <int S> __device__ __forceinline__ void execute(const coef_type (&c)[S], const split_type& x, value_type (&o)[S][4]) const {
    execute_digits<desc8h>(c, x, o);
  }
};
// The FP16 form with digits of 8 bits: only the digits and the recombination differ from desc
template <class... O> struct descb : desc<O...> {
  typedef desc<O...> base;
  typedef typename base::value_type value_type;
  typedef typename base::coef_type coef_type;
  static constexpr int ND = base::ND + 2;                     // 7 for digits<5>, 8 for digits<6>
  typedef FByteSum<ND> sum_type;
  typedef fbyte_type<base::WV, ND> split_type;
  template <class T> __device__ __forceinline__ static split_type split(int lane, const T& v) { return split_halves<descb, split_type, 8 * ND>(lane, v); }
  template <int S> __device__ __forceinline__ void execute(const coef_type (&c)[S], const split_type& x, value_type (&o)[S][4]) const {
    execute_digits<descb>(c, x, o);
  }
};

// C = A1 B1 + A2 B2. The two products are added in the accumulator, digit by digit, and recombined once (exact, since the digits have the same
// weight). The conditions on the coefficients apply to the two products together: P, N and the sum are those of both
template <class M1, class M2>
__device__ __forceinline__ void execute_sum(const typename M1::coef_type& c1, const typename M1::split_type& x1, const typename M2::coef_type& c2,
                                            const typename M2::split_type& x2, typename M1::value_type (&o)[4]) {
  static_assert(std::is_same<typename M1::acc_type, typename M2::acc_type>::value, "ozaki: the two products must use the same engine");
  static_assert(M1::ND == M2::ND, "ozaki: the two products must have the same digits");
  typename M1::sum_type s;
  each_digit<M1::ND>([&](auto pc) {
    constexpr int P = decltype(pc)::value;
    typename M1::digit_type w1; typename M2::digit_type w2;
    x1.template digit<P>(w1); x2.template digit<P>(w2);
    typename M1::acc_type d[4];
    M1::template mul<P>(d, c1, w1); M2::template mac<P>(d, c2, w2);
    s.template add<P>(d);
  });
#pragma unroll
  for (int r = 0; r < 4; ++r) o[r] = {s.template get<M1::CS + M2::CS>(r)};
}

// ---------------------------------------------------------------- operator +: 7 parts make a complete descriptor
template <class... O> struct partial { static constexpr bool ozaki_op = true; };
template <class X> struct ops_of { typedef partial<X> type; };
template <class... O> struct ops_of<partial<O...>> { typedef partial<O...> type; };
template <class A, class B> struct join;
template <class... A, class... B> struct join<partial<A...>, partial<B...>> {
  typedef typename std::conditional<sizeof...(A) + sizeof...(B) == 7, desc<A..., B...>, partial<A..., B...>>::type type;
};
template <class A, class B> requires (A::ozaki_op && B::ozaki_op)
__host__ __device__ constexpr auto operator+(A, B) { return typename join<typename ops_of<A>::type, typename ops_of<B>::type>::type{}; }
// Adding engine to a complete descriptor selects the instruction. The INT8 form ignores the pick of digits and the composition
template <class... O, tc X> __host__ __device__ constexpr auto operator+(desc<O...>, engine<X>) {
  constexpr tc E = X == tc::by_gpu ? tc_of_gpu() : X;
  if constexpr (E == tc::int8_half) return desc8h<O...>{};
  else if constexpr (E == tc::fp16_byte) return descb<O...>{};
  else return typename std::conditional<E == tc::int8, desc8<O...>, desc<O...>>::type{};
}

// ---------------------------------------------------------------- check of the coefficients (host)
// Whether the coefficients satisfy every condition of the descriptor M: coef_ok<M>(c), with the same function c(output, input) as make_coef.
// For execute_sum<M1, M2> pass both, coef_ok<M1, M2>(c1, c2): the limits then apply to the two products together. P and N are the largest over
// the outputs of each product, so for two products the check can reject coefficients that would still be exact
struct coef_stats { long long pos, neg; bool ok; };           // max of P and of N over the outputs; ok: integers in range, with the sum CS
template <class M, class F> coef_stats stats_of(F c) {
  constexpr bool FP16 = std::is_same<typename M::acc_type, float>::value;
  constexpr long long LIM = M::coef_max;
  coef_stats s{0, 0, true};
  for (int out = 0; out < (M::CA ? M::M : M::N); ++out) {
    long long p = 0, n = 0;
    for (int k = 0; k < M::K; ++k) {
      const auto v = c(out, k);
      const long long i = (long long)v;
      s.ok = s.ok && v == (decltype(v))i && i >= -LIM && i <= LIM;
      if (i > 0) p += i; else n -= i;
    }
    if (FP16) s.ok = s.ok && p - n == M::CS;
    if (p > s.pos) s.pos = p;
    if (n > s.neg) s.neg = n;
  }
  return s;
}
template <class M1, class... M, class F1, class... F> bool coef_ok(F1 c1, F... c) {
  static_assert(sizeof...(M) == sizeof...(F), "ozaki: one coefficient function for each descriptor");
  static_assert((std::is_same<typename M1::acc_type, typename M::acc_type>::value && ...), "ozaki: the products must use the same engine");
  const coef_stats s[] = {stats_of<M1>(c1), stats_of<M>(c)...};
  long long p = 0, n = 0;
  bool ok = true;
  for (const coef_stats& x : s) { p += x.pos; n += x.neg; ok = ok && x.ok; }
  if constexpr (std::is_same<typename M1::acc_type, float>::value) {
    constexpr long long CS = (M1::CS + ... + M::CS);
    constexpr bool PAIR = std::is_same<typename M1::sum_type, PairSum<M1::ND>>::value;
    constexpr bool BYTE = std::is_same<typename M1::sum_type, FByteSum<M1::ND>>::value;
    const long long lim = BYTE ? 3279 : !PAIR ? 2049 : CS == 0 ? 1204 : 601;                        // mma.cuh, compose.cuh, half.cuh
    ok = ok && p <= lim && n <= lim;
  }                                                           // INT8: always satisfied by up to 2 products of 24 inputs
  return ok && sizeof...(M) < 2;
}
}  // namespace fxp64::ozaki

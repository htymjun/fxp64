// Tests of the CNL layer (scaled_cnl.cuh): exponents at compile time, values against exact results from __int128.
#include <type_traits>
#include <fxp64/scaled_cnl.cuh>
#include "test_util.cuh"

using fx::s64;
static_assert(sizeof(s64<-48>) == 8, "a word is 64 bits");
static_assert(std::is_same<decltype(fx::mulhi(s64<-48>{}, s64<-66>{})), s64<-50>>::value, "exponent of mulhi");
static_assert(std::is_same<decltype(fx::round_shr<2>(s64<-50>{})), s64<-48>>::value, "exponent of round_shr");

struct Mulhi { static __device__ Out f(const In& t) { return {fx::rep(fx::mulhi(fx::wrap<-48>(t.a), fx::wrap<-66>(t.b))), 0}; } };
struct Round { static __device__ Out f(const In& t) { return {fx::rep(fx::round_shr<2>(fx::wrap<-50>(t.a))), 0}; } };
struct Ops { static __device__ Out f(const In& t) {   // CNL operators
  const auto a = fx::wrap<-48>(t.c), b = fx::wrap<-48>(t.d);
  const s64<-48> r = 45 * (a - b) + (-a);
  return {fx::rep(r), 0}; } };

template <class F, class OK> void test(const char* name, OK ok) {
  const int n = 1 << 20;
  std::vector<In> in(n);
  for (In& t : in) {
    t = In{};
    t.a = (long long)rnd_i(62); t.b = (long long)rnd_i(63); t.c = (long long)rnd_i(54); t.d = (long long)rnd_i(54);
  }
  const std::vector<Out> out = run<F>(in);
  long bad = 0;
  for (int i = 0; i < n; ++i) bad += !ok(in[i], out[i]);
  report(name, n, bad);
}
int main() {
  test<Mulhi>("mulhi", [](const In& t, const Out& o) { return o.v == floor_div((I)t.a * t.b, (I)1 << 64); });
  test<Round>("round_shr", [](const In& t, const Out& o) { return o.v == round_div(t.a, 4, false); });
  test<Ops>("operators", [](const In& t, const Out& o) { return o.v == 45 * ((I)t.c - t.d) - t.c; });
  printf(g_fail ? "FAILED\n" : "all passed\n");
  return g_fail;
}

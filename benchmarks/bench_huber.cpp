#include <sv/irls/constants.hpp>
#include <sv/irls/huber.hpp>
#include <sv/irls/huber_pspline.hpp>
#include <sv/irls/huber_tukey.hpp>
#include <sv/irls/huber_tukey_pspline.hpp>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kSigma = 0.1;
// λ = 5 corresponds to Lc = 2π λ^{1/4} ≈ 9.4 samples. The same λ is
// used for float and double. 6λ = 30 is far below 2^24, so float32
// still resolves the data term of I + λ D2^T D2.
constexpr double kLambda = 5.0;
constexpr std::size_t kKnotSpacing = 10;
constexpr int kMaxIter = 10;
constexpr unsigned kSeed = 1;
constexpr double kSanityTol = 1e-3;

/**
 * @brief Build a smooth baseline plus Gaussian noise and a few spikes.
 *
 * @detail The baseline is 1 + 0.5 sin(2 π i / N). Noise is i.i.d.
 * Gaussian with standard deviation `sigma` and a fixed seed. Five
 * spikes of height 8 σ are placed at evenly spaced interior samples so
 * IRLS has outliers to reject. Input construction is not part of the
 * timed region.
 *
 * @param[in] n      Series length.
 * @param[in] sigma  Noise standard deviation.
 *
 * @return Synthetic observations of length `n`.
 */
template <typename T>
std::vector<T> make_input(std::size_t n, T sigma) {
  std::mt19937 rng(kSeed);
  std::normal_distribution<double> noise(0.0, static_cast<double>(sigma));
  std::vector<T> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double phase =
        2.0 * 3.141592653589793 * static_cast<double>(i) / static_cast<double>(n);
    x[i] = static_cast<T>(1.0 + 0.5 * std::sin(phase) + noise(rng));
  }
  const std::size_t spikes[] = {n / 10, n / 3, n / 2, (3 * n) / 4, n - 2};
  for (const std::size_t s : spikes) {
    x[s] += T(8) * sigma;
  }
  return x;
}

/**
 * @brief Check that a float fit is finite and close to the double fit.
 *
 * @detail Runs outside the timed region so a broken float32 solve cannot
 * produce a silent timing. Uses the same λ, thresholds and iteration
 * count as the benchmark.
 *
 * @param[in] n           Series length.
 * @param[in] use_tukey   If true, check the Tukey finish.
 * @param[in] use_pspline If true, check the P-spline classes.
 */
void check_float_matches_double(std::size_t n, bool use_tukey, bool use_pspline) {
  const std::vector<float> xf = make_input(n, static_cast<float>(kSigma));
  const std::vector<double> xd = make_input(n, kSigma);
  const float sigma_f = static_cast<float>(kSigma);
  const float delta_f = static_cast<float>(sv::irls::kHuberK95) * sigma_f;
  const float c_f = static_cast<float>(sv::irls::kTukeyC95) * sigma_f;
  const double delta_d = sv::irls::kHuberK95 * kSigma;
  const double c_d = sv::irls::kTukeyC95 * kSigma;
  std::vector<float> bf;
  std::vector<double> bd;
  if (use_pspline && use_tukey) {
    bf = sv::irls::HuberTukeyPSpline<float>(static_cast<float>(kLambda), delta_f,
                                            c_f, kKnotSpacing, false, kMaxIter,
                                            0.0f)
             .fit(xf);
    bd = sv::irls::HuberTukeyPSpline<double>(kLambda, delta_d, c_d, kKnotSpacing,
                                             false, kMaxIter, 0.0)
             .fit(xd);
  } else if (use_pspline) {
    bf = sv::irls::HuberPSpline<float>(static_cast<float>(kLambda), delta_f,
                                       kKnotSpacing, false, kMaxIter, 0.0f)
             .fit(xf);
    bd = sv::irls::HuberPSpline<double>(kLambda, delta_d, kKnotSpacing, false,
                                        kMaxIter, 0.0)
             .fit(xd);
  } else if (use_tukey) {
    bf = sv::irls::HuberTukey<float>(static_cast<float>(kLambda), delta_f, c_f,
                                     false, kMaxIter, 0.0f)
             .fit(xf);
    bd = sv::irls::HuberTukey<double>(kLambda, delta_d, c_d, false, kMaxIter,
                                      0.0)
             .fit(xd);
  } else {
    bf = sv::irls::Huber<float>(static_cast<float>(kLambda), delta_f, false,
                                kMaxIter, 0.0f)
             .fit(xf);
    bd = sv::irls::Huber<double>(kLambda, delta_d, false, kMaxIter, 0.0).fit(xd);
  }
  REQUIRE(bf.size() == bd.size());
  for (std::size_t i = 0; i < bf.size(); ++i) {
    REQUIRE(std::isfinite(bf[i]));
    REQUIRE(std::abs(static_cast<double>(bf[i]) - bd[i]) < kSanityTol);
  }
}

/**
 * @brief Time `fit()` for one class, type and length at a fixed iteration count.
 *
 * @detail Builds the input once, then uses `BENCHMARK_ADVANCED` and
 * `meter.measure` so only the fit is timed. Settings: λ = 5, shared by
 * float and double; δ = 1.345 σ, c = 4.685 σ, auto_scale = false,
 * tol = 0, max_iter = 10. The IRLS loop stops only when `db < tol`, so
 * tol = 0 never fires and each stage runs exactly 10 reweighted solves.
 * A Huber fit therefore does 1 Whittaker start + 10 Huber iterations.
 * A HuberTukey fit does that Huber stage and then 10 Tukey iterations:
 * 10 Huber + 10 Tukey.
 *
 * @param[in] n           Series length.
 * @param[in] type_name   `"float"` or `"double"`, used in the benchmark name.
 * @param[in] use_tukey   If true, time the Tukey finish.
 * @param[in] use_pspline If true, time the P-spline classes with h = 10.
 */
template <typename T>
void bench_fit(std::size_t n, const char* type_name, bool use_tukey,
               bool use_pspline) {
  const T sigma = static_cast<T>(kSigma);
  const std::vector<T> x = make_input(n, sigma);
  const T lambda = static_cast<T>(kLambda);
  const T delta = static_cast<T>(sv::irls::kHuberK95) * sigma;
  const T c = static_cast<T>(sv::irls::kTukeyC95) * sigma;
  const T tol = T(0);
  const char* cls = use_pspline ? (use_tukey ? "HuberTukeyPSpline" : "HuberPSpline")
                                : (use_tukey ? "HuberTukey" : "Huber");
  const std::string name = std::string(cls) + " " + type_name + " N=" +
                           std::to_string(n) + " K=" + std::to_string(kMaxIter);

  BENCHMARK_ADVANCED(name.c_str())(Catch::Benchmark::Chronometer meter) {
    if (use_pspline && use_tukey) {
      const sv::irls::HuberTukeyPSpline<T> smoother(lambda, delta, c, kKnotSpacing,
                                                    false, kMaxIter, tol);
      meter.measure([&] { return smoother.fit(x); });
    } else if (use_pspline) {
      const sv::irls::HuberPSpline<T> smoother(lambda, delta, kKnotSpacing, false,
                                               kMaxIter, tol);
      meter.measure([&] { return smoother.fit(x); });
    } else if (use_tukey) {
      const sv::irls::HuberTukey<T> smoother(lambda, delta, c, false, kMaxIter,
                                             tol);
      meter.measure([&] { return smoother.fit(x); });
    } else {
      const sv::irls::Huber<T> smoother(lambda, delta, false, kMaxIter, tol);
      meter.measure([&] { return smoother.fit(x); });
    }
  };
}

}  // namespace

/**
 * @brief Time Whittaker and P-spline `fit()` at a fixed IRLS iteration count.
 *
 * @detail Measures mean time per fit for N in {1000, 10000, 100000,
 * 1000000}, float and double, and the four smoothers. λ = 5 for every
 * case. P-spline cases use knot spacing h = 10. tol = 0 and
 * max_iter = 10 force exactly 10 Huber iterations, or 10 Huber + 10
 * Tukey iterations. Before timing, each float fit is checked to be
 * finite and close to the matching double fit. Input generation and
 * the sanity check are excluded from the timed region.
 */
TEST_CASE("Huber and HuberTukey fixed-iteration fit benchmarks", "[benchmark]") {
  const std::size_t sizes[] = {1000, 10000, 100000, 1000000};
  for (const std::size_t n : sizes) {
    for (const bool use_pspline : {false, true}) {
      check_float_matches_double(n, false, use_pspline);
      check_float_matches_double(n, true, use_pspline);
      bench_fit<float>(n, "float", false, use_pspline);
      bench_fit<float>(n, "float", true, use_pspline);
      bench_fit<double>(n, "double", false, use_pspline);
      bench_fit<double>(n, "double", true, use_pspline);
    }
  }
}

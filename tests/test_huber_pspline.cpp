#include <sv/irls/cutoff.hpp>
#include <sv/irls/huber.hpp>
#include <sv/irls/huber_pspline.hpp>
#include <sv/irls/huber_tukey_pspline.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

/**
 * @brief Public HuberPSpline matches the detail length-4 IRLS fit.
 *
 * @detail Asserts `HuberPSpline<double>(10, 1, 1).fit([1, 2, 13, 4])`
 * equals the dense P-spline IRLS values from the detail test to 1e-10.
 * Those values are
 * [1.1328942270437774, 2.3006586594343323, 3.4491906668388794,
 *  4.566447113521915].
 */
TEST_CASE("HuberPSpline length-4 spike matches the dense IRLS fit",
          "[huber_pspline]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const std::vector<double> b =
      sv::irls::HuberPSpline<double>(10.0, 1.0, 1).fit(x);
  const std::vector<double> expect{
      1.1328942270437774, 2.3006586594343323, 3.4491906668388794,
      4.566447113521915};
  REQUIRE(b.size() == expect.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    REQUIRE_THAT(b[i], Catch::Matchers::WithinAbs(expect[i], 1e-10));
  }
}

/**
 * @brief Float32 Huber P-spline stays close to float64 at a large λ.
 *
 * @detail On a length-256 sine, λ = 10^6 makes the sample-wise float32
 * Whittaker Huber fit drift from float64. Asserts the float32 P-spline
 * fit stays within 1e-3 of the float64 P-spline fit, and that the raw
 * float32 Huber gap is larger than that P-spline gap.
 */
TEST_CASE("Float HuberPSpline stays close to double at large lambda",
          "[huber_pspline]") {
  const std::size_t n = 256;
  std::vector<float> xf(n);
  std::vector<double> xd(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double v =
        std::sin(2.0 * 3.141592653589793 * static_cast<double>(i) / 32.0);
    xf[i] = static_cast<float>(v);
    xd[i] = v;
  }
  const auto bf =
      sv::irls::HuberPSpline<float>(1.0e6f, 1.0e6f, 4).fit(xf);
  const auto bd =
      sv::irls::HuberPSpline<double>(1.0e6, 1.0e6, 4).fit(xd);
  const auto raw_f = sv::irls::Huber<float>(1.0e6f, 1.0e6f).fit(xf);
  const auto raw_d = sv::irls::Huber<double>(1.0e6, 1.0e6).fit(xd);

  double ps_gap = 0.0;
  double raw_gap = 0.0;
  REQUIRE(bf.size() == n);
  for (std::size_t i = 0; i < n; ++i) {
    REQUIRE(std::isfinite(bf[i]));
    ps_gap = std::max(ps_gap, std::abs(static_cast<double>(bf[i]) - bd[i]));
    raw_gap =
        std::max(raw_gap, std::abs(static_cast<double>(raw_f[i]) - raw_d[i]));
  }
  REQUIRE(ps_gap < 1e-3);
  REQUIRE(raw_gap > ps_gap);
}

/**
 * @brief Repeated P-spline fit() calls reuse buffers without altering outputs.
 *
 * @detail Fits three different series (length 13, empty, and length 17 with
 * an outlier) through one reused `HuberPSpline` instance and one reused
 * `HuberTukeyPSpline` instance, and asserts each output matches a fresh
 * smoother instance to 1e-12.
 *
 * Example: calling `fit({1, 2, 13, 4})` after `fit(x_17)` gives the same
 * smoothed line as a brand-new `HuberPSpline` instance.
 */
TEST_CASE("Reusing HuberPSpline and HuberTukeyPSpline matches fresh instances",
          "[huber_pspline]") {
  const std::vector<double> a{1.0, 2.0, 3.0, 15.0, 5.0, 6.0, 7.0,
                              8.0, 9.0, 10.0, 11.0, 12.0, 13.0};
  const std::vector<double> empty;
  const std::vector<double> c{2.0, 4.0, 6.0, 8.0, 10.0, 30.0, 14.0, 16.0, 18.0,
                              20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0};

  const sv::irls::HuberPSpline<double> hp_reused(25.0, 1.0, 4);
  const sv::irls::HuberTukeyPSpline<double> htp_reused(25.0, 1.0, 3.5, 4);

  for (const auto& x : {a, empty, c, a}) {
    const auto got_hp = hp_reused.fit(x);
    const auto expect_hp = sv::irls::HuberPSpline<double>(25.0, 1.0, 4).fit(x);
    REQUIRE(got_hp.size() == expect_hp.size());
    for (std::size_t i = 0; i < got_hp.size(); ++i) {
      REQUIRE_THAT(got_hp[i], Catch::Matchers::WithinAbs(expect_hp[i], 1e-12));
    }

    const auto got_htp = htp_reused.fit(x);
    const auto expect_htp =
        sv::irls::HuberTukeyPSpline<double>(25.0, 1.0, 3.5, 4).fit(x);
    REQUIRE(got_htp.size() == expect_htp.size());
    for (std::size_t i = 0; i < got_htp.size(); ++i) {
      REQUIRE_THAT(got_htp[i],
                   Catch::Matchers::WithinAbs(expect_htp[i], 1e-12));
    }
  }
}

/**
 * @brief Chunked P-spline fit with 3*Lc overlap matches full-series fit().
 *
 * @detail Builds a length-2000 smooth sinusoid with an injected -50 dip near
 * sample 510 (near a 500-sample chunk seam) and a narrow spike at 1400. With
 * Lc = 60, h = 6, and pad = 3 * Lc = 180, asserts `fit_chunked(x, 500, 180)`
 * matches full-series `fit(x)` within 1e-3 everywhere, and that chunk_size=0
 * throws `std::invalid_argument`.
 */
TEST_CASE("Chunked HuberPSpline with 3*Lc overlap matches full-series fit",
          "[huber_pspline]") {
  const std::size_t n = 2000;
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = 10.0 * std::sin(2.0 * sv::irls::kPi * static_cast<double>(i) / 400.0);
  }
  for (std::size_t i = 500; i < 525; ++i) {
    x[i] -= 50.0;
  }
  x[1400] += 30.0;

  const double lc = 60.0;
  const double lam = sv::irls::lambda_from_cutoff(lc);
  const sv::irls::HuberPSpline<double> smoother(lam, 0.5, 6, false, 80, 1e-6);
  const auto full = smoother.fit(x);
  const auto chunked = smoother.fit_chunked(x, 500, 180);

  REQUIRE(chunked.size() == full.size());
  double max_diff = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    max_diff = std::max(max_diff, std::abs(chunked[i] - full[i]));
  }
  REQUIRE(max_diff < 1e-3);
  REQUIRE_THROWS_AS(smoother.fit_chunked(x, 0, 10), std::invalid_argument);
}

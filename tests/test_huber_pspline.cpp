#include <sv/irls/huber.hpp>
#include <sv/irls/huber_pspline.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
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

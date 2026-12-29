#include <sv/irls/huber_tukey_pspline.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <vector>

/**
 * @brief HuberTukeyPSpline recovers the length-4 ramp after the spike.
 *
 * @detail On x = [1, 2, 13, 4], λ = 10, δ = 1, h = 1 and
 * c = (4.685 / 1.345) δ, the Tukey finish ignores the spike and the
 * remaining samples lie on a line. Asserts the fit matches [1, 2, 3, 4]
 * to 1e-8 absolute.
 *
 * The same record and thresholds are the ones used by the dense
 * Huber-then-Tukey P-spline iteration with those settings.
 */
TEST_CASE("HuberTukeyPSpline length-4 spike recovers the straight line",
          "[huber_tukey_pspline]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const double delta = 1.0;
  const double c = (sv::irls::kTukeyC95 / sv::irls::kHuberK95) * delta;
  const std::vector<double> b =
      sv::irls::HuberTukeyPSpline<double>(10.0, delta, c, 1).fit(x);
  const std::vector<double> expect{1.0, 2.0, 3.0, 4.0};
  REQUIRE(b.size() == expect.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    REQUIRE_THAT(b[i], Catch::Matchers::WithinAbs(expect[i], 1e-8));
  }
}

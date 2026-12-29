#include <sv/irls/huber.hpp>
#include <sv/irls/huber_tukey.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

/**
 * @brief Assert that two series agree sample-wise within an absolute margin.
 *
 * @param[in] got     Computed series.
 * @param[in] expect  Reference series of the same length.
 * @param[in] margin  Absolute tolerance passed to Catch2's WithinAbs.
 */
void require_close(const std::vector<double>& got,
                   const std::vector<double>& expect,
                   double margin) {
  REQUIRE(got.size() == expect.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    REQUIRE_THAT(got[i], Catch::Matchers::WithinAbs(expect[i], margin));
  }
}

}  // namespace

/**
 * @brief Huber IRLS on a length-4 ramp with a spike matches a dense solve.
 *
 * @detail The observations x = [1, 2, 13, 4] are the linear ramp
 * [1, 2, 3, 4] plus a spike of +10 at index 2. With λ = 10 and δ = 1,
 * Huber IRLS starts from the ordinary Whittaker fit and reweights
 * samples whose residual exceeds δ. Asserts that the C++ fit matches
 * the dense IRLS solution below to 1e-10 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * x = np.array([1.0, 2.0, 13.0, 4.0])
 * D2 = np.array([[1.0, -2.0, 1.0, 0.0],
 *                [0.0, 1.0, -2.0, 1.0]])
 * K = D2.T @ D2
 * lam, delta = 10.0, 1.0
 * b = np.linalg.solve(np.eye(4) + lam * K, x)
 * for _ in range(40):
 *     r = x - b
 *     w = np.ones(4)
 *     big = np.abs(r) > delta
 *     w[big] = delta / np.abs(r[big])
 *     b_new = np.linalg.solve(np.diag(w) + lam * K, w * x)
 *     if np.max(np.abs(b_new - b)) < 1e-12:
 *         b = b_new
 *         break
 *     b = b_new
 * # b ≈ [1.1310344827586234, 2.3034482758620762,
 * #      3.4627586206896668, 4.565517241379324]
 * @endcode
 */
TEST_CASE("Huber length-4 spike matches the dense IRLS fit", "[huber]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const sv::irls::Huber<double> smoother(10.0, 1.0);
  const std::vector<double> b = smoother.fit(x);
  const std::vector<double> expect{
      1.1310344827586234,
      2.3034482758620762,
      3.4627586206896668,
      4.565517241379324,
  };
  require_close(b, expect, 1e-10);
}

/**
 * @brief A huge Huber threshold recovers the ordinary Whittaker smoother.
 *
 * @detail With δ large enough that every residual stays inside the
 * quadratic regime, Huber IRLS is the ordinary ℓ₂ fit
 * (I + λ D₂ᵀ D₂) b = x. For x = [1, 2, 13, 4] and λ = 10, asserts that
 * the C++ fit matches the dense Whittaker solution to 1e-10 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * x = np.array([1.0, 2.0, 13.0, 4.0])
 * D2 = np.array([[1.0, -2.0, 1.0, 0.0],
 *                [0.0, 1.0, -2.0, 1.0]])
 * b = np.linalg.solve(np.eye(4) + 10.0 * (D2.T @ D2), x)
 * # b ≈ [1.895803866100897, 4.074493163602076,
 * #      6.163602074493166, 7.866100895803869]
 * @endcode
 */
TEST_CASE("Huber with a huge threshold matches ordinary Whittaker", "[huber]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const sv::irls::Huber<double> smoother(10.0, 1.0e6);
  const std::vector<double> b = smoother.fit(x);
  const std::vector<double> expect{
      1.895803866100897,
      4.074493163602076,
      6.163602074493166,
      7.866100895803869,
  };
  require_close(b, expect, 1e-10);
}

/**
 * @brief Branchless Huber weights reproduce the branched Huber fit.
 *
 * @detail Asserts that `branchless = true` and `branchless = false` give
 * the same background on the ramp-plus-spike record [1, 2, 13, 4],
 * because δ / max(|r|, δ) equals min(1, δ / |r|) with w(0) = 1.
 */
TEST_CASE("Branchless Huber weights match the branched weights", "[huber]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const sv::irls::Huber<double> branched(10.0, 1.0, false, false);
  const sv::irls::Huber<double> branchless(10.0, 1.0, false, true);
  require_close(branchless.fit(x), branched.fit(x), 1e-12);
}

/**
 * @brief A straight line is a fixed point of the Huber smoother.
 *
 * @detail The second-difference operator D₂ annihilates affine
 * backgrounds, so a line with no outliers is returned unchanged.
 * Asserts `fit({1, 2, 3, 4, 5})` equals the input.
 */
TEST_CASE("Huber leaves a straight line unchanged", "[huber]") {
  const std::vector<double> x{1.0, 2.0, 3.0, 4.0, 5.0};
  const sv::irls::Huber<double> smoother(10.0, 1.0);
  require_close(smoother.fit(x), x, 1e-12);
}

/**
 * @brief MAD auto-scaling matches a manual 95%-efficiency threshold.
 *
 * @detail For x = [1, 3, 2, 0, 4] the first-difference MAD scale is
 * σ̂ = median(|Δx|) / (Φ⁻¹(0.75) √2). Asserts that `auto_scale = true`
 * produces the same fit as passing δ = 1.345 σ̂ by hand.
 *
 * Scale from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * x = np.array([1.0, 3.0, 2.0, 0.0, 4.0])
 * mad_norm = 0.6744897501960817  # Phi^{-1}(0.75)
 * sigma = np.median(np.abs(np.diff(x))) / (mad_norm * np.sqrt(2.0))
 * # sigma ≈ 2.096716165015061
 * @endcode
 */
TEST_CASE("Huber auto_scale matches a manual MAD threshold", "[huber]") {
  const std::vector<double> x{1.0, 3.0, 2.0, 0.0, 4.0};
  const double sigma = 2.096716165015061;
  const double delta = sv::irls::kHuberK95 * sigma;
  const sv::irls::Huber<double> manual(10.0, delta, false);
  const sv::irls::Huber<double> automatic(10.0, 0.0, true);
  require_close(automatic.fit(x), manual.fit(x), 1e-10);
}

/**
 * @brief HuberTukey recovers the true line after the length-4 spike.
 *
 * @detail On x = [1, 2, 13, 4], the ramp is [1, 2, 3, 4] and the spike
 * is +10 at index 2. After Huber IRLS with λ = 10 and δ = 1, the Tukey
 * finish with c = (4.685 / 1.345) δ drives the spike weight to zero.
 * The remaining three samples lie on a line, D₂ b = 0, so the fit
 * returns [1, 2, 3, 4].
 */
TEST_CASE("HuberTukey length-4 spike recovers the straight line", "[huber_tukey]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const double delta = 1.0;
  const double c = (sv::irls::kTukeyC95 / sv::irls::kHuberK95) * delta;
  const sv::irls::HuberTukey<double> smoother(10.0, delta, c);
  const std::vector<double> expect{1.0, 2.0, 3.0, 4.0};
  require_close(smoother.fit(x), expect, 1e-9);
}

/**
 * @brief HuberTukey pulls the spike residual further out than Huber alone.
 *
 * @detail On x = [1, 2, 13, 4] the true ramp value at index 2 is 3.
 * Asserts that |b₂ − 3| after the Tukey finish is smaller than after
 * Huber, and that the Tukey residual at the spike is essentially the
 * full spike height of 10.
 */
TEST_CASE("HuberTukey reduces the spike pull relative to Huber", "[huber_tukey]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const double delta = 1.0;
  const double c = (sv::irls::kTukeyC95 / sv::irls::kHuberK95) * delta;
  const sv::irls::Huber<double> huber(10.0, delta);
  const sv::irls::HuberTukey<double> tukey(10.0, delta, c);
  const std::vector<double> b_h = huber.fit(x);
  const std::vector<double> b_t = tukey.fit(x);
  REQUIRE(std::abs(b_t[2] - 3.0) < std::abs(b_h[2] - 3.0));
  REQUIRE_THAT(x[2] - b_t[2], Catch::Matchers::WithinAbs(10.0, 1e-9));
}

/**
 * @brief Integer samples instantiate and match the double-precision fit.
 *
 * @detail Asserts that `Huber<int16_t, double, double>` on the integer
 * ramp-plus-spike record {1, 2, 13, 4} agrees with the double-precision
 * Huber IRLS values to 1e-10. Those values are the dense IRLS solution
 * of the first Huber test.
 */
TEST_CASE("Integer input Huber matches the double-precision fit", "[huber]") {
  const std::vector<std::int16_t> x{1, 2, 13, 4};
  const sv::irls::Huber<std::int16_t, double, double> smoother(10.0, 1.0);
  const std::vector<double> b = smoother.fit(x);
  const std::vector<double> expect{
      1.1310344827586234,
      2.3034482758620762,
      3.4627586206896668,
      4.565517241379324,
  };
  require_close(b, expect, 1e-10);
}

/**
 * @brief Single-precision Huber stays close to the double-precision fit.
 *
 * @detail Asserts that `Huber<float>` on [1, 2, 13, 4] agrees with the
 * double-precision Huber IRLS values to 2e-5 absolute, which is the
 * expected float32 slack on this well-scaled 4×4 system. The expected
 * values are the dense IRLS solution of the first Huber test.
 */
TEST_CASE("Float Huber stays close to the double-precision fit", "[huber]") {
  const std::vector<float> x{1.0f, 2.0f, 13.0f, 4.0f};
  const sv::irls::Huber<float> smoother(10.0f, 1.0f);
  const std::vector<float> b = smoother.fit(x);
  const std::vector<double> expect{
      1.1310344827586234,
      2.3034482758620762,
      3.4627586206896668,
      4.565517241379324,
  };
  REQUIRE(b.size() == expect.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    REQUIRE_THAT(static_cast<double>(b[i]),
                 Catch::Matchers::WithinAbs(expect[i], 2e-5));
  }
}

/**
 * @brief HuberTukey auto-scaling uses both 95%-efficiency constants.
 *
 * @detail On x = [1, 3, 2, 0, 4], σ̂ = median(|Δx|) / (Φ⁻¹(0.75) √2).
 * Asserts that auto-scaled HuberTukey matches a manual fit with
 * δ = 1.345 σ̂ and c = 4.685 σ̂.
 *
 * Scale from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * x = np.array([1.0, 3.0, 2.0, 0.0, 4.0])
 * mad_norm = 0.6744897501960817  # Phi^{-1}(0.75)
 * sigma = np.median(np.abs(np.diff(x))) / (mad_norm * np.sqrt(2.0))
 * # sigma ≈ 2.096716165015061
 * @endcode
 */
TEST_CASE("HuberTukey auto_scale matches manual MAD thresholds", "[huber_tukey]") {
  const std::vector<double> x{1.0, 3.0, 2.0, 0.0, 4.0};
  const double sigma = 2.096716165015061;
  const sv::irls::HuberTukey<double> manual(
      10.0, sv::irls::kHuberK95 * sigma, sv::irls::kTukeyC95 * sigma, false);
  const sv::irls::HuberTukey<double> automatic(10.0, 0.0, 0.0, true);
  require_close(automatic.fit(x), manual.fit(x), 1e-10);
}

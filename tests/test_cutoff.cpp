#include <sv/irls/cutoff.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

/**
 * @brief Cutoff-to-stiffness conversion matches the long-wavelength formula.
 *
 * @detail Asserts that `lambda_from_cutoff(10)` equals (10 / (2π))⁴ and
 * that converting that λ back recovers L_c = 10. Also checks the
 * identity L_c = 2π ⇒ λ = 1, and a float round trip at L_c = 20.
 *
 * Known values from this self-contained snippet:
 * @code{.py}
 * import math
 * lc = 10.0
 * lam = (lc / (2.0 * math.pi))**4
 * back = 2.0 * math.pi * lam**0.25
 * # lam ≈ 6.416238909177712
 * # back ≈ 10.0
 * # lambda_from_cutoff(2*pi) == 1
 * @endcode
 */
TEST_CASE("Cutoff wavelength and Whittaker lambda convert both ways",
          "[cutoff]") {
  const double lambda = sv::irls::lambda_from_cutoff(10.0);
  REQUIRE_THAT(lambda, Catch::Matchers::WithinAbs(6.416238909177712, 1e-12));
  REQUIRE_THAT(sv::irls::cutoff_from_lambda(lambda),
               Catch::Matchers::WithinAbs(10.0, 1e-12));
  REQUIRE_THAT(sv::irls::lambda_from_cutoff(2.0 * sv::irls::kPi),
               Catch::Matchers::WithinAbs(1.0, 1e-15));
  REQUIRE_THAT(sv::irls::cutoff_from_lambda(1.0),
               Catch::Matchers::WithinAbs(2.0 * sv::irls::kPi, 1e-15));

  const float lc_f = 20.0f;
  const float lam_f = sv::irls::lambda_from_cutoff(lc_f);
  REQUIRE_THAT(sv::irls::cutoff_from_lambda(lam_f),
               Catch::Matchers::WithinAbs(lc_f, 1e-5f));
}

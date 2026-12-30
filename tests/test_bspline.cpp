#include "sv/detail/bspline.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <vector>

/**
 * @brief Integer-h phase table matches scipy and sums to one.
 *
 * @detail For N = 13 and h = 4, asserts K = 6, that each of the four
 * phases matches `scipy.interpolate.BSpline.design_matrix` to 1e-12,
 * and that every phase sums to 1. Sample i uses interval i / h and
 * phase i mod h, so the last sample i = 12 is phase 0 of interval 3.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * from scipy.interpolate import BSpline
 * n, h, p = 13, 4, 3
 * knots = [-p * h]
 * while knots[-1] < (n - 1) + p * h:
 *     knots.append(knots[-1] + h)
 * B = BSpline.design_matrix(np.arange(n, dtype=float), knots, 3).toarray()
 * # K = 6
 * # B[0] = [1/6, 2/3, 1/6, 0, 0, 0]
 * # B[1, 0:4] ≈ [0.0703125, 0.61197917, 0.31510417, 0.00260417]
 * # B[12] = [0, 0, 0, 1/6, 2/3, 1/6]
 * # B.sum(axis=1) == 1
 * @endcode
 */
TEST_CASE("Cubic phase table matches scipy and sums to one", "[bspline]") {
  REQUIRE(sv::detail::cubic_bspline_n_coef(13, 4) == 6);

  std::vector<double> phase_v;
  sv::detail::cubic_phase_table(4, phase_v);
  REQUIRE(phase_v.size() == 16);

  const double expect[4][4] = {
      {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 0.0},
      {0.0703125, 0.6119791666666666, 0.31510416666666663, 0.0026041666666666665},
      {0.020833333333333332, 0.47916666666666663, 0.47916666666666663,
       0.020833333333333332},
      {0.0026041666666666665, 0.31510416666666663, 0.6119791666666666, 0.0703125},
  };
  for (std::size_t p = 0; p < 4; ++p) {
    double row_sum = 0.0;
    for (int a = 0; a < 4; ++a) {
      REQUIRE_THAT(phase_v[4 * p + static_cast<std::size_t>(a)],
                   Catch::Matchers::WithinAbs(expect[p][a], 1e-12));
      row_sum += phase_v[4 * p + static_cast<std::size_t>(a)];
    }
    REQUIRE_THAT(row_sum, Catch::Matchers::WithinAbs(1.0, 1e-12));
  }
}

/**
 * @brief Phase-table Gram bands, right-hand side, and B θ match dense products.
 *
 * @detail Uses N = 13, h = 4, including a partial last interval and a
 * sample on the final knot. Asserts the KD = 3 diagonal, two
 * off-diagonals, the right-hand side, and b = B θ for θ = [1, 2, 3, 4,
 * 5, 6] match the dense products to 1e-12 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * from scipy.interpolate import BSpline
 * n, h, p = 13, 4, 3
 * knots = [-p * h]
 * while knots[-1] < (n - 1) + p * h:
 *     knots.append(knots[-1] + h)
 * B = BSpline.design_matrix(np.arange(n, dtype=float), knots, 3).toarray()
 * w = np.array([1.0, 0.5, 0.8, 1.0, 0.2, 0.9, 1.1, 0.7, 1.2, 0.4, 0.6, 1.3, 0.9])
 * x = np.arange(1, n + 1, dtype=float)
 * # diag(B.T @ (w[:, None] * B)) and B.T @ (w * x); B @ arange(1, 7) is 2 + i/4
 * @endcode
 */
TEST_CASE("B-spline Gram bands and right-hand side match dense products",
          "[bspline]") {
  std::vector<double> phase_v;
  std::vector<double> phase_t;
  sv::detail::cubic_phase_table(4, phase_v);
  sv::detail::cubic_phase_products(phase_v, 4, phase_t);
  const std::vector<double> w{1.0, 0.5, 0.8, 1.0, 0.2, 0.9, 1.1,
                              0.7, 1.2, 0.4, 0.6, 1.3, 0.9};
  const std::vector<double> x{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                              8.0, 9.0, 10.0, 11.0, 12.0, 13.0};
  std::vector<double> ab;
  std::vector<double> rhs;
  sv::detail::assemble_btwb(phase_t, w, 4, ab);
  sv::detail::assemble_btwx(phase_v, w, x, 4, rhs);

  const double expect_diag[6] = {0.0306037055121528, 0.9251620822482638,
                                 1.4192220052083335, 1.5899142795138885,
                                 1.1016282823350694, 0.0316901312934028};
  const double expect_rhs[6] = {0.2973958333333334, 4.410416666666666,
                                15.764583333333334, 28.99479166666666,
                                24.138020833333332, 3.1947916666666667};
  REQUIRE(ab.size() == 24);
  REQUIRE(rhs.size() == 6);
  for (std::size_t j = 0; j < 6; ++j) {
    REQUIRE_THAT(ab[3 + j * 4], Catch::Matchers::WithinAbs(expect_diag[j], 1e-12));
    REQUIRE_THAT(rhs[j], Catch::Matchers::WithinAbs(expect_rhs[j], 1e-12));
  }
  REQUIRE_THAT(ab[2 + 1 * 4],
               Catch::Matchers::WithinAbs(0.14143269856770832, 1e-12));
  REQUIRE_THAT(ab[0 + 3 * 4],
               Catch::Matchers::WithinAbs(0.0006218804253472222, 1e-12));

  std::vector<double> ab_fused;
  std::vector<double> rhs_fused;
  sv::detail::assemble_btwb_btwx(phase_v, phase_t, w, x, 4, ab_fused, rhs_fused);
  REQUIRE(ab_fused.size() == ab.size());
  REQUIRE(rhs_fused.size() == rhs.size());
  for (std::size_t i = 0; i < ab.size(); ++i) {
    REQUIRE_THAT(ab_fused[i], Catch::Matchers::WithinAbs(ab[i], 1e-12));
  }
  for (std::size_t i = 0; i < rhs.size(); ++i) {
    REQUIRE_THAT(rhs_fused[i], Catch::Matchers::WithinAbs(rhs[i], 1e-12));
  }

  const std::vector<double> theta{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<double> b(13, 0.0);
  sv::detail::apply_bspline(phase_v, 4, theta, b);
  for (std::size_t i = 0; i < 13; ++i) {
    REQUIRE_THAT(b[i], Catch::Matchers::WithinAbs(2.0 + 0.25 * static_cast<double>(i),
                                                 1e-12));
  }
}

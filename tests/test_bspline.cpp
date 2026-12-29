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

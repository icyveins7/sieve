#include "sv/detail/pspline_irls.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <vector>

/**
 * @brief Detail Huber P-spline IRLS matches a dense length-4 solve.
 *
 * @detail x = [1, 2, 13, 4], λ = 10, δ = 1, h = 1. Asserts the detail
 * fit matches the dense IRLS solution to 1e-10 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * from scipy.interpolate import BSpline
 * x = np.array([1.0, 2.0, 13.0, 4.0])
 * n, h, p, lam, delta = 4, 1, 3, 10.0, 1.0
 * knots = [-p * h]
 * while knots[-1] < (n - 1) + p * h:
 *     knots.append(knots[-1] + h)
 * B = BSpline.design_matrix(np.arange(n, dtype=float), knots, 3).toarray()
 * K = B.shape[1]
 * D2 = np.zeros((K - 2, K))
 * for i in range(K - 2):
 *     D2[i, i:i + 3] = [1.0, -2.0, 1.0]
 * P = D2.T @ D2
 * lam_knot = lam / h**3
 * w = np.ones(n)
 * theta = np.linalg.solve(B.T @ B + lam_knot * P, B.T @ x)
 * b = B @ theta
 * for _ in range(40):
 *     r = x - b
 *     w = delta / np.maximum(np.abs(r), delta)
 *     theta = np.linalg.solve(B.T @ (w[:, None] * B) + lam_knot * P,
 *                             B.T @ (w * x))
 *     b_new = B @ theta
 *     if np.max(np.abs(b_new - b)) < 1e-12:
 *         b = b_new
 *         break
 *     b = b_new
 * # b ≈ [1.1328942270437774, 2.3006586594343323,
 * #      3.4491906668388794, 4.566447113521915]
 * @endcode
 */
TEST_CASE("Detail Huber P-spline IRLS matches the dense length-4 fit",
          "[pspline_irls]") {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  std::vector<double> theta;
  std::vector<double> b;
  sv::detail::irls_huber_pspline(x, 10.0, 1, 1.0, 40, 1e-12, theta, b);
  const std::vector<double> expect{
      1.1328942270437774, 2.3006586594343323, 3.4491906668388794,
      4.566447113521915};
  REQUIRE(b.size() == expect.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    REQUIRE_THAT(b[i], Catch::Matchers::WithinAbs(expect[i], 1e-10));
  }
}

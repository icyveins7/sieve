#include "sv/detail/robust.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <vector>

/**
 * @brief KD = 2 banded solve matches a dense pentadiagonal system.
 *
 * @detail Packs W + λ D₂ᵀ D₂ for N = 5, λ = 5 and weights
 * [1, 0.5, 0.8, 1, 0.2] into upper band storage, solves against
 * W x with x = [1, 2, 9, 4, 5], and asserts the solution matches the
 * dense reference to 1e-12 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * n, lam = 5, 5.0
 * D2 = np.zeros((n - 2, n))
 * for i in range(n - 2):
 *     D2[i, i:i + 3] = [1.0, -2.0, 1.0]
 * w = np.array([1.0, 0.5, 0.8, 1.0, 0.2])
 * x = np.array([1.0, 2.0, 9.0, 4.0, 5.0])
 * A = np.diag(w) + lam * (D2.T @ D2)
 * b = np.linalg.solve(A, w * x)
 * # b ≈ [1.7961724511643875, 3.3385847585313604, 4.721762575665455,
 * #      5.652612936480657, 6.522560862784479]
 * @endcode
 */
TEST_CASE("Banded Cholesky KD=2 matches a dense pentadiagonal solve",
          "[banded]") {
  const std::vector<double> ab{
      0.0, 0.0, 6.0, 0.0, -10.0, 25.5, 5.0, -20.0, 30.8,
      5.0, -20.0, 26.0, 5.0, -10.0, 5.2,
  };
  const std::vector<double> rhs{1.0, 1.0, 7.2, 4.0, 1.0};
  std::vector<double> got;
  sv::detail::cholesky_band_solve<double, 2>(ab, rhs, got);
  const std::vector<double> expect{
      1.7961724511643875, 3.3385847585313604, 4.721762575665455,
      5.652612936480657,  6.522560862784479,
  };
  REQUIRE(got.size() == expect.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    REQUIRE_THAT(got[i], Catch::Matchers::WithinAbs(expect[i], 1e-12));
  }
}

/**
 * @brief KD = 3 banded solve matches a dense seven-diagonal system.
 *
 * @detail Builds a 6×6 SPD matrix with half-bandwidth 3, diagonal 8,
 * and off-diagonals −1.5, −0.7, 0.4, then asserts the banded solution
 * matches the dense reference to 1e-12 absolute.
 *
 * Expected values from this self-contained snippet:
 * @code{.py}
 * import numpy as np
 * n = 6
 * A = np.zeros((n, n))
 * for i in range(n):
 *     A[i, i] = 8.0
 *     if i + 1 < n: A[i, i + 1] = A[i + 1, i] = -1.5
 *     if i + 2 < n: A[i, i + 2] = A[i + 2, i] = -0.7
 *     if i + 3 < n: A[i, i + 3] = A[i + 3, i] = 0.4
 * rhs = np.array([1.0, -2.0, 3.0, 0.5, -1.0, 4.0])
 * x = np.linalg.solve(A, rhs)
 * # x ≈ [0.1215718368678509, -0.1459645017260517, 0.3673094472274628,
 * #      0.1639879138183478, 0.0395736990605687, 0.5034035386715889]
 * @endcode
 */
TEST_CASE("Banded Cholesky KD=3 matches a dense seven-diagonal solve",
          "[banded]") {
  const std::vector<double> ab{
      0.0, 0.0, 0.0, 8.0, 0.0, 0.0, -1.5, 8.0, 0.0, -0.7, -1.5, 8.0,
      0.4, -0.7, -1.5, 8.0, 0.4, -0.7, -1.5, 8.0, 0.4, -0.7, -1.5, 8.0,
  };
  const std::vector<double> rhs{1.0, -2.0, 3.0, 0.5, -1.0, 4.0};
  std::vector<double> got;
  sv::detail::cholesky_band_solve<double, 3>(ab, rhs, got);
  const std::vector<double> expect{
      0.1215718368678509, -0.1459645017260517, 0.3673094472274628,
      0.1639879138183478, 0.0395736990605687,  0.5034035386715889,
  };
  REQUIRE(got.size() == expect.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    REQUIRE_THAT(got[i], Catch::Matchers::WithinAbs(expect[i], 1e-12));
  }
}

/**
 * @brief Dedicated KD = 3 solve matches the generic loop and the dense reference.
 *
 * @detail Uses the same 6×6 seven-diagonal system as the KD = 3 test.
 * Asserts the dedicated solve, the generic reference loop, and the
 * dense solution agree to 1e-12 absolute.
 */
TEST_CASE("KD=3 dedicated solve matches the generic loop and dense reference",
          "[banded]") {
  const std::vector<double> ab{
      0.0, 0.0, 0.0, 8.0, 0.0, 0.0, -1.5, 8.0, 0.0, -0.7, -1.5, 8.0,
      0.4, -0.7, -1.5, 8.0, 0.4, -0.7, -1.5, 8.0, 0.4, -0.7, -1.5, 8.0,
  };
  const std::vector<double> rhs{1.0, -2.0, 3.0, 0.5, -1.0, 4.0};
  const std::vector<double> expect{
      0.1215718368678509, -0.1459645017260517, 0.3673094472274628,
      0.1639879138183478, 0.0395736990605687,  0.5034035386715889,
  };
  std::vector<double> dedicated;
  std::vector<double> generic;
  std::vector<double> factor_a;
  std::vector<double> factor_b;
  std::vector<double> y_a;
  std::vector<double> y_b;
  sv::detail::cholesky_band_solve<double, 3>(ab, rhs, dedicated, factor_a, y_a);
  sv::detail::cholesky_band_solve_generic<double, 3>(ab, rhs, generic, factor_b,
                                                     y_b);
  REQUIRE(dedicated.size() == expect.size());
  REQUIRE(generic.size() == expect.size());
  for (std::size_t i = 0; i < expect.size(); ++i) {
    REQUIRE_THAT(dedicated[i], Catch::Matchers::WithinAbs(expect[i], 1e-12));
    REQUIRE_THAT(dedicated[i], Catch::Matchers::WithinAbs(generic[i], 1e-12));
  }
}

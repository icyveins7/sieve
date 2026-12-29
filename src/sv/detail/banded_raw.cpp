#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Unrolled heptadiagonal Cholesky factor and solve.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  ab      Upper band storage of A, length 4 N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length 4 N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T>
void cholesky_hepta_solve(const std::vector<T>& ab,
                          const std::vector<T>& rhs,
                          std::vector<T>& x,
                          std::vector<T>& factor,
                          std::vector<T>& y);

/**
 * @brief Banded SPD solve that reuses caller-owned factor workspace.
 *
 * @param[in]  ab      Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length (KD+1) N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x,
                         std::vector<T>& factor,
                         std::vector<T>& y) {
  const std::size_t n = rhs.size();
  if (n == 0) {
    x.clear();
    return;
  }

  if constexpr (KD == 2) {
    // Same unrolled pentadiagonal factor as the previous dedicated solver.
    std::vector<T> l0(n);
    std::vector<T> l1(n > 0 ? n - 1 : 0);
    std::vector<T> l2(n > 1 ? n - 2 : 0);
    for (std::size_t i = 0; i < n; ++i) {
      T s = ab[2 + i * 3];
      if (i >= 1) {
        s -= l1[i - 1] * l1[i - 1];
      }
      if (i >= 2) {
        s -= l2[i - 2] * l2[i - 2];
      }
      if (!(s > T(0))) {
        throw std::runtime_error("banded Cholesky failed: non-positive pivot");
      }
      l0[i] = std::sqrt(s);
      if (i + 1 < n) {
        T t = ab[1 + (i + 1) * 3];
        if (i >= 1) {
          t -= l1[i - 1] * l2[i - 1];
        }
        l1[i] = t / l0[i];
      }
      if (i + 2 < n) {
        l2[i] = ab[(i + 2) * 3] / l0[i];
      }
    }
    std::vector<T> y(n);
    for (std::size_t i = 0; i < n; ++i) {
      T s = rhs[i];
      if (i >= 1) {
        s -= l1[i - 1] * y[i - 1];
      }
      if (i >= 2) {
        s -= l2[i - 2] * y[i - 2];
      }
      y[i] = s / l0[i];
    }
    x.resize(n);
    for (std::size_t i = n; i-- > 0;) {
      T s = y[i];
      if (i + 1 < n) {
        s -= l1[i] * x[i + 1];
      }
      if (i + 2 < n) {
        s -= l2[i] * x[i + 2];
      }
      x[i] = s / l0[i];
    }
    return;
  }

  if constexpr (KD == 3) {
    cholesky_hepta_solve(ab, rhs, x, factor, y);
    return;
  }

  cholesky_band_solve_generic<T, KD>(ab, rhs, x, factor, y);
}

/**
 * @brief Unrolled heptadiagonal Cholesky factor and solve.
 *
 * @detail Writes the lower factor into `factor` in the same column
 * layout as the generic loop: `factor[d + j (KD+1)] = L[j+d, j]`.
 * `factor` and `y` are resized only when their length is wrong.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  ab      Upper band storage of A, length 4 N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length 4 N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T>
void cholesky_hepta_solve(const std::vector<T>& ab,
                          const std::vector<T>& rhs,
                          std::vector<T>& x,
                          std::vector<T>& factor,
                          std::vector<T>& y) {
  const std::size_t n = rhs.size();
  if (factor.size() != 4 * n) {
    factor.resize(4 * n);
  }
  if (y.size() != n) {
    y.resize(n);
  }

  for (std::size_t j = 0; j < n; ++j) {
    T s = ab[3 + j * 4];
    if (j >= 1) {
      const T l = factor[1 + (j - 1) * 4];
      s -= l * l;
    }
    if (j >= 2) {
      const T l = factor[2 + (j - 2) * 4];
      s -= l * l;
    }
    if (j >= 3) {
      const T l = factor[3 + (j - 3) * 4];
      s -= l * l;
    }
    if (!(s > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T ljj = std::sqrt(s);
    factor[j * 4] = ljj;
    if (j + 1 < n) {
      T t = ab[2 + (j + 1) * 4];
      if (j >= 1) {
        t -= factor[2 + (j - 1) * 4] * factor[1 + (j - 1) * 4];
      }
      if (j >= 2) {
        t -= factor[3 + (j - 2) * 4] * factor[2 + (j - 2) * 4];
      }
      factor[1 + j * 4] = t / ljj;
    }
    if (j + 2 < n) {
      T t = ab[1 + (j + 2) * 4];
      if (j >= 1) {
        t -= factor[3 + (j - 1) * 4] * factor[1 + (j - 1) * 4];
      }
      factor[2 + j * 4] = t / ljj;
    }
    if (j + 3 < n) {
      factor[3 + j * 4] = ab[(j + 3) * 4] / ljj;
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    T s = rhs[i];
    if (i >= 1) {
      s -= factor[1 + (i - 1) * 4] * y[i - 1];
    }
    if (i >= 2) {
      s -= factor[2 + (i - 2) * 4] * y[i - 2];
    }
    if (i >= 3) {
      s -= factor[3 + (i - 3) * 4] * y[i - 3];
    }
    y[i] = s / factor[i * 4];
  }

  x.resize(n);
  for (std::size_t i = n; i-- > 0;) {
    T s = y[i];
    if (i + 1 < n) {
      s -= factor[1 + i * 4] * x[i + 1];
    }
    if (i + 2 < n) {
      s -= factor[2 + i * 4] * x[i + 2];
    }
    if (i + 3 < n) {
      s -= factor[3 + i * 4] * x[i + 3];
    }
    x[i] = s / factor[i * 4];
  }
}

/**
 * @brief Solve a symmetric positive-definite banded system.
 *
 * @param[in]  ab   Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs  Right-hand side, length N.
 * @param[out] x    Solution of A x = rhs, length N. May alias `rhs`.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x) {
  std::vector<T> factor;
  std::vector<T> y;
  cholesky_band_solve<T, KD>(ab, rhs, x, factor, y);
}

template void cholesky_band_solve<float, 2>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 2>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&);
template void cholesky_band_solve<float, 3>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 3>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&);

template void cholesky_band_solve<float, 2>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 2>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&);
template void cholesky_band_solve<float, 3>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 3>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&);


}  // namespace detail
}  // namespace sv

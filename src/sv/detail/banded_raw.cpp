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
 * @detail Dedicated unrolled Cholesky paths for `KD = 2` and `KD = 3`
 * (falling back to the generic loop otherwise). Early benchmarks in
 * `benchmarks/BENCHMARKS.md` across `N` in `{10^3, 10^4, 10^5, 10^6}`
 * showed that replacing this solver with LAPACK `?pbsv` was strictly
 * slower across every tested size (~2.1–4.4× slower for `KD = 2`).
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
    // Unrolled pentadiagonal Cholesky reusing caller-owned factor (3*n) and y (n).
    if (factor.size() != 3 * n) {
      factor.resize(3 * n);
    }
    if (y.size() != n) {
      y.resize(n);
    }

    const T* ab_p = ab.data();
    T* f = factor.data();
    for (std::size_t i = 0; i < n; ++i) {
      T s = ab_p[2 + i * 3];
      if (i >= 1) {
        const T l = f[1 + (i - 1) * 3];
        s -= l * l;
      }
      if (i >= 2) {
        const T l = f[2 + (i - 2) * 3];
        s -= l * l;
      }
      if (!(s > T(0))) {
        throw std::runtime_error("banded Cholesky failed: non-positive pivot");
      }
      const T lii = std::sqrt(s);
      f[i * 3] = lii;
      if (i + 1 < n) {
        T t = ab_p[1 + (i + 1) * 3];
        if (i >= 1) {
          t -= f[1 + (i - 1) * 3] * f[2 + (i - 1) * 3];
        }
        f[1 + i * 3] = t / lii;
      }
      if (i + 2 < n) {
        f[2 + i * 3] = ab_p[(i + 2) * 3] / lii;
      }
    }

    T* yp = y.data();
    const T* rhsp = rhs.data();
    for (std::size_t i = 0; i < n; ++i) {
      T s = rhsp[i];
      if (i >= 1) {
        s -= f[1 + (i - 1) * 3] * yp[i - 1];
      }
      if (i >= 2) {
        s -= f[2 + (i - 2) * 3] * yp[i - 2];
      }
      yp[i] = s / f[i * 3];
    }

    x.resize(n);
    T* xp = x.data();
    for (std::size_t i = n; i-- > 0;) {
      T s = yp[i];
      if (i + 1 < n) {
        s -= f[1 + i * 3] * xp[i + 1];
      }
      if (i + 2 < n) {
        s -= f[2 + i * 3] * xp[i + 2];
      }
      xp[i] = s / f[i * 3];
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
 * @detail Convenience overload that allocates temporary `factor` and `y`
 * workspace and delegates to the workspace-reusing `cholesky_band_solve`
 * (kept instead of LAPACK `?pbsv`, which was strictly slower across
 * `N = 10^3..10^6` in `benchmarks/BENCHMARKS.md`).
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

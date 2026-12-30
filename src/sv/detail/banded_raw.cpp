#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Unrolled pentadiagonal LDLᵀ factor and solve (no sqrt).
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  ab      Upper band storage of A, length 3 N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length 3 N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T>
void cholesky_penta_solve(const std::vector<T>& ab,
                          const std::vector<T>& rhs,
                          std::vector<T>& x,
                          std::vector<T>& factor,
                          std::vector<T>& y);

/**
 * @brief Unrolled heptadiagonal LDLᵀ factor and solve (no sqrt).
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
 * @detail Dedicated unrolled LDLᵀ paths for `KD = 2` and `KD = 3`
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
    cholesky_penta_solve(ab, rhs, x, factor, y);
    return;
  }

  if constexpr (KD == 3) {
    cholesky_hepta_solve(ab, rhs, x, factor, y);
    return;
  }

  cholesky_band_solve_generic<T, KD>(ab, rhs, x, factor, y);
}

/**
 * @brief Unrolled pentadiagonal LDLᵀ factor and solve (no sqrt).
 *
 * @detail Solves A x = rhs by factoring A = L D Lᵀ, where L is unit
 * lower-triangular with bandwidth 2 and D = diag(d_0, ..., d_{n-1}).
 * Upper band storage `ab` uses leading dimension 3:
 * `ab[2 + j*3] = A[j, j]`, `ab[1 + (j+1)*3] = A[j, j+1]`,
 * `ab[(j+2)*3] = A[j, j+2]`.
 * Stores `[1 / d_j, L[j+1, j], L[j+2, j]]` at `factor[3*j..3*j+2]` and
 * peels the first 2 and last 2 columns so the interior loops have no
 * boundary branches.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  ab      Upper band storage of A, length 3 N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length 3 N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T>
void cholesky_penta_solve(const std::vector<T>& ab,
                          const std::vector<T>& rhs,
                          std::vector<T>& x,
                          std::vector<T>& factor,
                          std::vector<T>& y) {
  const std::size_t n = rhs.size();
  if (n == 0) {
    x.clear();
    return;
  }
  if (factor.size() != 3 * n) {
    factor.resize(3 * n);
  }
  if (y.size() != n) {
    y.resize(n);
  }
  x.resize(n);

  const T* __restrict__ ab_p = ab.data();
  const T* __restrict__ rhs_p = rhs.data();
  T* __restrict__ f = factor.data();
  T* __restrict__ yp = y.data();
  T* __restrict__ xp = x.data();

  if (n < 4) {
    // Small-N fallback (n in {1, 2, 3}) with boundary guards.
    for (std::size_t j = 0; j < n; ++j) {
      T s = ab_p[2 + j * 3];
      for (std::size_t d = 1; d <= 2 && j >= d; ++d) {
        const T l = f[d + (j - d) * 3];
        const T dj = T(1) / f[(j - d) * 3];
        s -= dj * l * l;
      }
      if (!(s > T(0))) {
        throw std::runtime_error("banded Cholesky failed: non-positive pivot");
      }
      const T inv_d = T(1) / s;
      f[j * 3] = inv_d;
      if (j + 1 < n) {
        T t = ab_p[1 + (j + 1) * 3];
        if (j >= 1) t -= (T(1) / f[(j - 1) * 3]) * f[2 + (j - 1) * 3] * f[1 + (j - 1) * 3];
        f[1 + j * 3] = t * inv_d;
      }
      if (j + 2 < n) {
        f[2 + j * 3] = ab_p[(j + 2) * 3] * inv_d;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      T s = rhs_p[i];
      for (std::size_t d = 1; d <= 2 && i >= d; ++d) {
        s -= f[d + (i - d) * 3] * yp[i - d];
      }
      yp[i] = s;
    }
    for (std::size_t i = n; i-- > 0;) {
      T s = yp[i] * f[i * 3];
      for (std::size_t d = 1; d <= 2 && i + d < n; ++d) {
        s -= f[d + i * 3] * xp[i + d];
      }
      xp[i] = s;
    }
    return;
  }

  // Rolling register state for the previous 2 columns:
  // l_{k, j-m} = L[j-m+k, j-m] and dl_{k, j-m} = d_{j-m} * l_{k, j-m}.
  T l1_m1 = T(0), l2_m1 = T(0), l2_m2 = T(0);
  T dl1_m1 = T(0), dl2_m1 = T(0), dl2_m2 = T(0);

  // Step 1a: Factor first 2 boundary columns (j = 0, 1).
  for (std::size_t j = 0; j < 2; ++j) {
    T d = ab_p[2 + j * 3];
    if (j >= 1) d -= dl1_m1 * l1_m1;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    T t1 = ab_p[1 + (j + 1) * 3];
    if (j >= 1) t1 -= dl2_m1 * l1_m1;
    const T t2 = ab_p[(j + 2) * 3];

    const T l1 = t1 * inv_d;
    const T l2 = t2 * inv_d;
    f[j * 3 + 0] = inv_d;
    f[j * 3 + 1] = l1;
    f[j * 3 + 2] = l2;

    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = t2;
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = l2;
  }

  // Step 1b: Interior LDLᵀ factorization (j = 2 .. n-3, no boundary checks):
  //   d_j = A[j, j] - d_{j-1} l_{1, j-1}^2 - d_{j-2} l_{2, j-2}^2
  //   l_{1, j} = (A[j, j+1] - d_{j-1} l_{2, j-1} l_{1, j-1}) / d_j
  //   l_{2, j} = A[j, j+2] / d_j
  for (std::size_t j = 2; j + 2 < n; ++j) {
    const T d = ab_p[2 + j * 3] - dl1_m1 * l1_m1 - dl2_m2 * l2_m2;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    const T t1 = ab_p[1 + (j + 1) * 3] - dl2_m1 * l1_m1;
    const T t2 = ab_p[(j + 2) * 3];

    const T l1 = t1 * inv_d;
    const T l2 = t2 * inv_d;
    f[j * 3 + 0] = inv_d;
    f[j * 3 + 1] = l1;
    f[j * 3 + 2] = l2;

    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = t2;
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = l2;
  }

  // Step 1c: Factor last 2 boundary columns (j = n-2, n-1).
  for (std::size_t j = n - 2; j < n; ++j) {
    const T d = ab_p[2 + j * 3] - dl1_m1 * l1_m1 - dl2_m2 * l2_m2;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    f[j * 3 + 0] = inv_d;
    T t1 = T(0), l1 = T(0);
    if (j + 1 < n) {
      t1 = ab_p[1 + (j + 1) * 3] - dl2_m1 * l1_m1;
      l1 = t1 * inv_d;
      f[j * 3 + 1] = l1;
    }
    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = T(0);
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = T(0);
  }

  // Step 2: Forward substitution L y = rhs (unit diagonal, zero divisions):
  //   y_i = rhs_i - l_{1, i-1} y_{i-1} - l_{2, i-2} y_{i-2}.
  yp[0] = rhs_p[0];
  yp[1] = rhs_p[1] - f[1] * yp[0];
  T y_m2 = yp[0], y_m1 = yp[1];
  for (std::size_t i = 2; i < n; ++i) {
    const T yi = rhs_p[i] - f[1 + (i - 1) * 3] * y_m1 - f[2 + (i - 2) * 3] * y_m2;
    yp[i] = yi;
    y_m2 = y_m1;
    y_m1 = yi;
  }

  // Step 3: Diagonal scaling + back substitution Lᵀ x = D⁻¹ y (zero divisions):
  //   x_i = y_i / d_i - l_{1, i} x_{i+1} - l_{2, i} x_{i+2}.
  xp[n - 1] = yp[n - 1] * f[(n - 1) * 3];
  xp[n - 2] = yp[n - 2] * f[(n - 2) * 3] - f[1 + (n - 2) * 3] * xp[n - 1];
  T x_p2 = xp[n - 1], x_p1 = xp[n - 2];
  for (std::size_t i = n - 2; i-- > 0;) {
    const T xi = yp[i] * f[i * 3] - f[1 + i * 3] * x_p1 - f[2 + i * 3] * x_p2;
    xp[i] = xi;
    x_p2 = x_p1;
    x_p1 = xi;
  }
}

/**
 * @brief Unrolled heptadiagonal LDLᵀ factor and solve (no sqrt).
 *
 * @detail Factors A = L D Lᵀ with unit lower-triangular L of bandwidth 3.
 * Stores `[1 / d_j, L[j+1, j], L[j+2, j], L[j+3, j]]` at `factor[4*j..4*j+3]`
 * and peels the first 3 and last 3 columns so the interior loops have no
 * boundary branches. `factor` and `y` resize only when their length differs.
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
  if (n == 0) {
    x.clear();
    return;
  }
  if (factor.size() != 4 * n) {
    factor.resize(4 * n);
  }
  if (y.size() != n) {
    y.resize(n);
  }
  x.resize(n);

  const T* __restrict__ ab_p = ab.data();
  const T* __restrict__ rhs_p = rhs.data();
  T* __restrict__ f = factor.data();
  T* __restrict__ yp = y.data();
  T* __restrict__ xp = x.data();

  if (n < 6) {
    // Small-N fallback with boundary guards.
    for (std::size_t j = 0; j < n; ++j) {
      T s = ab_p[3 + j * 4];
      for (std::size_t d = 1; d <= 3 && j >= d; ++d) {
        const T l = f[d + (j - d) * 4];
        const T dj = T(1) / f[(j - d) * 4];
        s -= dj * l * l;
      }
      if (!(s > T(0))) {
        throw std::runtime_error("banded Cholesky failed: non-positive pivot");
      }
      const T inv_d = T(1) / s;
      f[j * 4] = inv_d;
      if (j + 1 < n) {
        T t = ab_p[2 + (j + 1) * 4];
        if (j >= 1) t -= (T(1) / f[(j - 1) * 4]) * f[2 + (j - 1) * 4] * f[1 + (j - 1) * 4];
        if (j >= 2) t -= (T(1) / f[(j - 2) * 4]) * f[3 + (j - 2) * 4] * f[2 + (j - 2) * 4];
        f[1 + j * 4] = t * inv_d;
      }
      if (j + 2 < n) {
        T t = ab_p[1 + (j + 2) * 4];
        if (j >= 1) t -= (T(1) / f[(j - 1) * 4]) * f[3 + (j - 1) * 4] * f[1 + (j - 1) * 4];
        f[2 + j * 4] = t * inv_d;
      }
      if (j + 3 < n) {
        f[3 + j * 4] = ab_p[(j + 3) * 4] * inv_d;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      T s = rhs_p[i];
      for (std::size_t d = 1; d <= 3 && i >= d; ++d) {
        s -= f[d + (i - d) * 4] * yp[i - d];
      }
      yp[i] = s;
    }
    for (std::size_t i = n; i-- > 0;) {
      T s = yp[i] * f[i * 4];
      for (std::size_t d = 1; d <= 3 && i + d < n; ++d) {
        s -= f[d + i * 4] * xp[i + d];
      }
      xp[i] = s;
    }
    return;
  }

  // Rolling register state for the last 3 columns: l_{k, j-m} and dl_{k, j-m} = d_{j-m} * l_{k, j-m}.
  T l1_m1 = T(0), l2_m1 = T(0), l2_m2 = T(0);
  T dl1_m1 = T(0), dl2_m1 = T(0), dl2_m2 = T(0);
  T dl3_m1 = T(0), dl3_m2 = T(0), dl3_m3 = T(0);
  T l3_m1 = T(0), l3_m2 = T(0), l3_m3 = T(0);

  // Peel first 3 columns (j = 0, 1, 2).
  for (std::size_t j = 0; j < 3; ++j) {
    T d = ab_p[3 + j * 4];
    if (j >= 1) d -= dl1_m1 * l1_m1;
    if (j >= 2) d -= dl2_m2 * l2_m2;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    T t1 = ab_p[2 + (j + 1) * 4];
    if (j >= 1) t1 -= dl2_m1 * l1_m1;
    if (j >= 2) t1 -= dl3_m2 * l2_m2;
    T t2 = ab_p[1 + (j + 2) * 4];
    if (j >= 1) t2 -= dl3_m1 * l1_m1;
    const T t3 = ab_p[(j + 3) * 4];

    const T l1 = t1 * inv_d;
    const T l2 = t2 * inv_d;
    const T l3 = t3 * inv_d;
    f[j * 4 + 0] = inv_d;
    f[j * 4 + 1] = l1;
    f[j * 4 + 2] = l2;
    f[j * 4 + 3] = l3;

    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = t2;
    dl3_m3 = dl3_m2; dl3_m2 = dl3_m1; dl3_m1 = t3;
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = l2;
    l3_m3 = l3_m2; l3_m2 = l3_m1; l3_m1 = l3;
  }

  // Interior columns (j = 3 .. n - 4): no boundary branches, all previous state in registers.
  for (std::size_t j = 3; j + 3 < n; ++j) {
    const T d = ab_p[3 + j * 4] - dl1_m1 * l1_m1 - dl2_m2 * l2_m2 - dl3_m3 * l3_m3;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    const T t1 = ab_p[2 + (j + 1) * 4] - dl2_m1 * l1_m1 - dl3_m2 * l2_m2;
    const T t2 = ab_p[1 + (j + 2) * 4] - dl3_m1 * l1_m1;
    const T t3 = ab_p[(j + 3) * 4];

    const T l1 = t1 * inv_d;
    const T l2 = t2 * inv_d;
    const T l3 = t3 * inv_d;
    f[j * 4 + 0] = inv_d;
    f[j * 4 + 1] = l1;
    f[j * 4 + 2] = l2;
    f[j * 4 + 3] = l3;

    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = t2;
    dl3_m3 = dl3_m2; dl3_m2 = dl3_m1; dl3_m1 = t3;
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = l2;
    l3_m3 = l3_m2; l3_m2 = l3_m1; l3_m1 = l3;
  }

  // Peel last 3 columns (j = n - 3, n - 2, n - 1).
  for (std::size_t j = n - 3; j < n; ++j) {
    const T d = ab_p[3 + j * 4] - dl1_m1 * l1_m1 - dl2_m2 * l2_m2 - dl3_m3 * l3_m3;
    if (!(d > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T inv_d = T(1) / d;
    f[j * 4 + 0] = inv_d;
    T t1 = T(0), t2 = T(0), l1 = T(0), l2 = T(0);
    if (j + 1 < n) {
      t1 = ab_p[2 + (j + 1) * 4] - dl2_m1 * l1_m1 - dl3_m2 * l2_m2;
      l1 = t1 * inv_d;
      f[j * 4 + 1] = l1;
    }
    if (j + 2 < n) {
      t2 = ab_p[1 + (j + 2) * 4] - dl3_m1 * l1_m1;
      l2 = t2 * inv_d;
      f[j * 4 + 2] = l2;
    }
    dl1_m1 = t1;
    dl2_m2 = dl2_m1; dl2_m1 = t2;
    dl3_m3 = dl3_m2; dl3_m2 = dl3_m1; dl3_m1 = T(0);
    l1_m1 = l1;
    l2_m2 = l2_m1; l2_m1 = l2;
    l3_m3 = l3_m2; l3_m2 = l3_m1; l3_m1 = T(0);
  }

  // Forward substitution L * y = rhs (unit diagonal, zero divisions).
  yp[0] = rhs_p[0];
  yp[1] = rhs_p[1] - f[1] * yp[0];
  yp[2] = rhs_p[2] - f[5] * yp[1] - f[2] * yp[0];
  T y_m3 = yp[0], y_m2 = yp[1], y_m1 = yp[2];
  for (std::size_t i = 3; i < n; ++i) {
    const T yi = rhs_p[i] - f[1 + (i - 1) * 4] * y_m1
                          - f[2 + (i - 2) * 4] * y_m2
                          - f[3 + (i - 3) * 4] * y_m3;
    yp[i] = yi;
    y_m3 = y_m2;
    y_m2 = y_m1;
    y_m1 = yi;
  }

  // Diagonal scaling + back substitution L^T * x = D^-1 * y (zero divisions).
  xp[n - 1] = yp[n - 1] * f[(n - 1) * 4];
  xp[n - 2] = yp[n - 2] * f[(n - 2) * 4] - f[1 + (n - 2) * 4] * xp[n - 1];
  xp[n - 3] = yp[n - 3] * f[(n - 3) * 4] - f[1 + (n - 3) * 4] * xp[n - 2]
                                         - f[2 + (n - 3) * 4] * xp[n - 1];
  T x_p3 = xp[n - 1], x_p2 = xp[n - 2], x_p1 = xp[n - 3];
  for (std::size_t i = n - 3; i-- > 0;) {
    const T xi = yp[i] * f[i * 4] - f[1 + i * 4] * x_p1
                                  - f[2 + i * 4] * x_p2
                                  - f[3 + i * 4] * x_p3;
    xp[i] = xi;
    x_p3 = x_p2;
    x_p2 = x_p1;
    x_p1 = xi;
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

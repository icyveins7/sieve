#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace sv {
namespace detail {

/**
 * @brief Median of a sample.
 *
 * @param[in,out] values  Sample to reduce. Reordered in place.
 *
 * @return Median of `values`. `values` must be non-empty.
 */
template <typename T>
T median_inplace(std::vector<T>& values) {
  const std::size_t n = values.size();
  const std::size_t mid = n / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                   values.end());
  const T hi = values[mid];
  if ((n % 2u) == 1u) {
    return hi;
  }
  // Even length: average the two central order statistics.
  const T lo = *std::max_element(values.begin(),
                                 values.begin() + static_cast<std::ptrdiff_t>(mid));
  return T(0.5) * (lo + hi);
}

/**
 * @brief Robust noise scale from the MAD of first differences.
 *
 * @param[in] x  Input series. Length must be at least 2.
 *
 * @return Estimated noise scale σ̂.
 */
template <typename T>
T mad_sigma(const std::vector<T>& x) {
  const std::size_t n = x.size();
  std::vector<T> abs_diff(n - 1);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    abs_diff[i] = std::abs(x[i + 1] - x[i]);
  }
  const T med = median_inplace(abs_diff);
  const T scale = static_cast<T>(kMadNorm) * std::sqrt(T(2));
  return med / scale;
}

/**
 * @brief Closed-form bands of K = D₂ᵀ D₂.
 *
 * @param[in]  n     Series length N.
 * @param[out] diag  Main diagonal of K, length N.
 * @param[out] od1   First superdiagonal of K, length max(N−1, 0).
 * @param[out] od2   Second superdiagonal of K, length max(N−2, 0).
 */
template <typename T>
void gram_d2_bands(std::size_t n,
                   std::vector<T>& diag,
                   std::vector<T>& od1,
                   std::vector<T>& od2) {
  diag.assign(n, T(0));
  od1.assign(n > 0 ? n - 1 : 0, T(0));
  od2.assign(n > 1 ? n - 2 : 0, T(0));
  if (n < 3) {
    // D2 has no rows, so K is the zero matrix.
    return;
  }

  // Boundary columns of D2 touch fewer rows than the interior, which
  // shortens the first two and last two rows of K.
  diag[0] = T(1);
  diag[n - 1] = T(1);
  if (n == 3) {
    diag[1] = T(4);
  } else {
    diag[1] = T(5);
    diag[n - 2] = T(5);
    for (std::size_t i = 2; i + 2 < n; ++i) {
      diag[i] = T(6);
    }
  }

  od1[0] = T(-2);
  od1[n - 2] = T(-2);
  for (std::size_t i = 1; i + 2 < n; ++i) {
    od1[i] = T(-4);
  }

  for (std::size_t i = 0; i + 2 < n; ++i) {
    od2[i] = T(1);
  }
}

/**
 * @brief Solve a symmetric positive-definite pentadiagonal system.
 *
 * @param[in]  diag  Main diagonal of A, length N.
 * @param[in]  od1   First superdiagonal of A, length N−1.
 * @param[in]  od2   Second superdiagonal of A, length N−2.
 * @param[in]  rhs   Right-hand side, length N.
 * @param[out] x     Solution of A x = rhs, length N. May alias `rhs`.
 */
template <typename T>
void cholesky_pent_solve(const std::vector<T>& diag,
                         const std::vector<T>& od1,
                         const std::vector<T>& od2,
                         const std::vector<T>& rhs,
                         std::vector<T>& x) {
  const std::size_t n = diag.size();
  std::vector<T> l0(n);
  std::vector<T> l1(n > 0 ? n - 1 : 0);
  std::vector<T> l2(n > 1 ? n - 2 : 0);

  // Factor A = L L^T. L has the main diagonal and two subdiagonals.
  for (std::size_t i = 0; i < n; ++i) {
    T s = diag[i];
    if (i >= 1) {
      s -= l1[i - 1] * l1[i - 1];
    }
    if (i >= 2) {
      s -= l2[i - 2] * l2[i - 2];
    }
    if (!(s > T(0))) {
      throw std::runtime_error("pentadiagonal Cholesky failed: non-positive pivot");
    }
    l0[i] = std::sqrt(s);
    if (i + 1 < n) {
      T t = od1[i];
      if (i >= 1) {
        t -= l1[i - 1] * l2[i - 1];
      }
      l1[i] = t / l0[i];
    }
    if (i + 2 < n) {
      l2[i] = od2[i] / l0[i];
    }
  }

  // Forward substitution L y = rhs, then back substitution L^T x = y.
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
}

/**
 * @brief Weighted Whittaker solve (diag(w) + λ D₂ᵀ D₂) b = w ⊙ x.
 *
 * @param[in]  x       Observations, length N.
 * @param[in]  w       Sample weights, length N.
 * @param[in]  lambda  Whittaker stiffness λ.
 * @param[out] b       Weighted smoother output, length N.
 */
template <typename T>
void solve_weighted(const std::vector<T>& x,
                    const std::vector<T>& w,
                    T lambda,
                    std::vector<T>& b) {
  const std::size_t n = x.size();
  if (n == 0) {
    b.clear();
    return;
  }
  if (n < 3) {
    // K = 0, so the system is diagonal: w_i b_i = w_i x_i.
    b = x;
    return;
  }

  std::vector<T> k_diag;
  std::vector<T> k_od1;
  std::vector<T> k_od2;
  gram_d2_bands(n, k_diag, k_od1, k_od2);

  std::vector<T> diag(n);
  std::vector<T> od1(n - 1);
  std::vector<T> od2(n - 2);
  std::vector<T> rhs(n);
  for (std::size_t i = 0; i < n; ++i) {
    diag[i] = w[i] + lambda * k_diag[i];
    rhs[i] = w[i] * x[i];
  }
  for (std::size_t i = 0; i + 1 < n; ++i) {
    od1[i] = lambda * k_od1[i];
  }
  for (std::size_t i = 0; i + 2 < n; ++i) {
    od2[i] = lambda * k_od2[i];
  }
  cholesky_pent_solve(diag, od1, od2, rhs, b);
}

/**
 * @brief Huber IRLS weights min(1, δ / |r|), with w(0) = 1.
 *
 * @param[in]  r           Residuals x − b, length N.
 * @param[in]  delta       Huber threshold δ > 0.
 * @param[in]  branchless  Select the branchless weight formula.
 * @param[out] w           Huber weights, length N.
 */
template <typename T>
void huber_weights(const std::vector<T>& r,
                   T delta,
                   bool branchless,
                   std::vector<T>& w) {
  const std::size_t n = r.size();
  w.resize(n);
  if (branchless) {
    for (std::size_t i = 0; i < n; ++i) {
      const T a = std::abs(r[i]);
      w[i] = delta / std::max(a, delta);
    }
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const T a = std::abs(r[i]);
    w[i] = (a > delta) ? (delta / a) : T(1);
  }
}

/**
 * @brief Tukey biweight weights, floored to keep the system SPD.
 *
 * @param[in]  r      Residuals x − b, length N.
 * @param[in]  c      Tukey cutoff c > 0.
 * @param[in]  floor  Strictly positive lower bound on every weight.
 * @param[out] w      Tukey weights, length N.
 */
template <typename T>
void tukey_weights(const std::vector<T>& r,
                   T c,
                   T floor,
                   std::vector<T>& w) {
  const std::size_t n = r.size();
  w.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const T a = std::abs(r[i]);
    T wi = T(0);
    if (a < c) {
      const T u = r[i] / c;
      const T t = T(1) - u * u;
      wi = t * t;
    }
    w[i] = std::max(wi, floor);
  }
}

namespace {

/**
 * @brief Shared IRLS loop for a weighted Whittaker smoother.
 *
 * @detail Starts from `b0` or from the ordinary Whittaker fit, then
 * repeatedly freezes weights at the current residual and solves the
 * pentadiagonal system until the infinity-norm background change is
 * below `tol` or `max_iter` is reached.
 *
 * @param[in]  x          Observations.
 * @param[in]  lambda     Whittaker stiffness λ.
 * @param[in]  b0         Warm start, or empty to start from Whittaker.
 * @param[in]  max_iter   Maximum reweighted solves.
 * @param[in]  tol        Infinity-norm stopping tolerance.
 * @param[in]  floor      Lower bound applied to every weight.
 * @param[in]  weight_fn  Callable that fills weights from residuals.
 * @param[out] b          Fitted background.
 */
template <typename T, typename WeightFn>
void irls_loop(const std::vector<T>& x,
               T lambda,
               const std::vector<T>& b0,
               int max_iter,
               T tol,
               T floor,
               WeightFn weight_fn,
               std::vector<T>& b) {
  const std::size_t n = x.size();
  std::vector<T> w(n, T(1));
  if (b0.empty()) {
    // Ordinary Whittaker start: every sample has weight 1.
    solve_weighted(x, w, lambda, b);
  } else {
    b = b0;
  }

  std::vector<T> r(n);
  std::vector<T> b_new;
  for (std::size_t i = 0; i < n; ++i) {
    r[i] = x[i] - b[i];
  }
  weight_fn(r, w);
  for (std::size_t i = 0; i < n; ++i) {
    w[i] = std::max(w[i], floor);
  }

  // Reweighted solves until the largest sample movement falls below tol.
  for (int k = 0; k < max_iter; ++k) {
    solve_weighted(x, w, lambda, b_new);
    T db = T(0);
    for (std::size_t i = 0; i < n; ++i) {
      db = std::max(db, std::abs(b_new[i] - b[i]));
    }
    b.swap(b_new);
    for (std::size_t i = 0; i < n; ++i) {
      r[i] = x[i] - b[i];
    }
    weight_fn(r, w);
    for (std::size_t i = 0; i < n; ++i) {
      w[i] = std::max(w[i], floor);
    }
    if (db < tol) {
      break;
    }
  }
}

}  // namespace

/**
 * @brief Huber IRLS Whittaker smoother.
 *
 * @param[in]  x           Observations, length N.
 * @param[in]  lambda      Whittaker stiffness λ.
 * @param[in]  delta       Huber threshold δ > 0.
 * @param[in]  branchless  Use branchless Huber weights when true.
 * @param[in]  max_iter    Maximum number of reweighted solves.
 * @param[in]  tol         Infinity-norm stopping tolerance.
 * @param[out] b           Huber background, length N.
 */
template <typename T>
void irls_huber(const std::vector<T>& x,
                T lambda,
                T delta,
                bool branchless,
                int max_iter,
                T tol,
                std::vector<T>& b) {
  const std::vector<T> empty;
  irls_loop(x, lambda, empty, max_iter, tol, T(0),
            /**
             * @brief Fill Huber weights from the current residuals.
             *
             * @param[in]  r  Residuals x − b.
             * @param[out] w  Huber sample weights.
             */
            [delta, branchless](const std::vector<T>& r, std::vector<T>& w) {
              huber_weights(r, delta, branchless, w);
            },
            b);
}

/**
 * @brief Tukey biweight IRLS Whittaker smoother.
 *
 * @param[in]  x         Observations, length N.
 * @param[in]  lambda    Whittaker stiffness λ.
 * @param[in]  c         Tukey cutoff c > 0.
 * @param[in]  b0        Warm-start background, length N.
 * @param[in]  max_iter  Maximum number of reweighted solves.
 * @param[in]  tol       Infinity-norm stopping tolerance.
 * @param[out] b         Tukey background, length N.
 */
template <typename T>
void irls_tukey(const std::vector<T>& x,
                T lambda,
                T c,
                const std::vector<T>& b0,
                int max_iter,
                T tol,
                std::vector<T>& b) {
  irls_loop(x, lambda, b0, max_iter, tol, tukey_weight_floor<T>(),
            /**
             * @brief Fill Tukey weights from the current residuals.
             *
             * @param[in]  r  Residuals x − b.
             * @param[out] w  Tukey sample weights.
             */
            [c](const std::vector<T>& r, std::vector<T>& w) {
              tukey_weights(r, c, T(0), w);
            },
            b);
}

// Explicit instantiations for the two calculation types used by sv::irls.
template float median_inplace<float>(std::vector<float>&);
template double median_inplace<double>(std::vector<double>&);

template float mad_sigma<float>(const std::vector<float>&);
template double mad_sigma<double>(const std::vector<double>&);

template void gram_d2_bands<float>(std::size_t, std::vector<float>&,
                                   std::vector<float>&, std::vector<float>&);
template void gram_d2_bands<double>(std::size_t, std::vector<double>&,
                                    std::vector<double>&, std::vector<double>&);

template void cholesky_pent_solve<float>(const std::vector<float>&,
                                         const std::vector<float>&,
                                         const std::vector<float>&,
                                         const std::vector<float>&,
                                         std::vector<float>&);
template void cholesky_pent_solve<double>(const std::vector<double>&,
                                          const std::vector<double>&,
                                          const std::vector<double>&,
                                          const std::vector<double>&,
                                          std::vector<double>&);

template void solve_weighted<float>(const std::vector<float>&,
                                    const std::vector<float>&, float,
                                    std::vector<float>&);
template void solve_weighted<double>(const std::vector<double>&,
                                     const std::vector<double>&, double,
                                     std::vector<double>&);

template void huber_weights<float>(const std::vector<float>&, float, bool,
                                   std::vector<float>&);
template void huber_weights<double>(const std::vector<double>&, double, bool,
                                    std::vector<double>&);

template void tukey_weights<float>(const std::vector<float>&, float, float,
                                   std::vector<float>&);
template void tukey_weights<double>(const std::vector<double>&, double, double,
                                    std::vector<double>&);

template void irls_huber<float>(const std::vector<float>&, float, float, bool,
                                int, float, std::vector<float>&);
template void irls_huber<double>(const std::vector<double>&, double, double, bool,
                                 int, double, std::vector<double>&);

template void irls_tukey<float>(const std::vector<float>&, float, float,
                                const std::vector<float>&, int, float,
                                std::vector<float>&);
template void irls_tukey<double>(const std::vector<double>&, double, double,
                                 const std::vector<double>&, int, double,
                                 std::vector<double>&);

}  // namespace detail
}  // namespace sv

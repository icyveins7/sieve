#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>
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
 * @brief Weighted Whittaker solve reusing precomputed penalty and solve scratch.
 *
 * @param[in]     x         Observations, length N.
 * @param[in]     w         Sample weights, length N.
 * @param[in]     lam_base  Upper band storage of λ D₂ᵀ D₂, length 3 N.
 * @param[in,out] ab        Working upper band storage, length 3 N.
 * @param[in,out] rhs       Working right-hand side, length N.
 * @param[in,out] factor    Cholesky factor workspace, length 3 N.
 * @param[in,out] y         Forward-substitution workspace, length N.
 * @param[out]    b         Weighted smoother output, length N.
 */
template <typename T>
void solve_weighted_ws(const std::vector<T>& x,
                       const std::vector<T>& w,
                       const std::vector<T>& lam_base,
                       std::vector<T>& ab,
                       std::vector<T>& rhs,
                       std::vector<T>& factor,
                       std::vector<T>& y,
                       std::vector<T>& b) {
  const std::size_t n = x.size();
  if (n == 0) {
    b.clear();
    return;
  }
  if (n < 3) {
    b = x;
    return;
  }

  ab = lam_base;
  for (std::size_t j = 0; j < n; ++j) {
    ab[2 + j * 3] += w[j];
    rhs[j] = w[j] * x[j];
  }
  cholesky_band_solve<T, 2>(ab, rhs, b, factor, y);
}

/**
 * @brief Build upper band storage of λ D₂ᵀ D₂ for length N ≥ 3.
 *
 * @param[in]  n         Series length N ≥ 3.
 * @param[in]  lambda    Whittaker stiffness λ.
 * @param[out] lam_base  Upper band storage of λ D₂ᵀ D₂, length 3 N.
 */
template <typename T>
void build_lambda_k_band(std::size_t n, T lambda, std::vector<T>& lam_base) {
  std::vector<T> k_diag;
  std::vector<T> k_od1;
  std::vector<T> k_od2;
  gram_d2_bands(n, k_diag, k_od1, k_od2);
  lam_base.assign(3 * n, T(0));
  for (std::size_t j = 0; j < n; ++j) {
    lam_base[2 + j * 3] = lambda * k_diag[j];
    if (j >= 1) {
      lam_base[1 + j * 3] = lambda * k_od1[j - 1];
    }
    if (j >= 2) {
      lam_base[j * 3] = lambda * k_od2[j - 2];
    }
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

  std::vector<T> lam_base;
  build_lambda_k_band(n, lambda, lam_base);
  std::vector<T> ab;
  std::vector<T> rhs(n);
  std::vector<T> factor;
  std::vector<T> y;
  solve_weighted_ws(x, w, lam_base, ab, rhs, factor, y, b);
}

/**
 * @brief Huber IRLS weights δ / max(|r|, δ), with w(0) = 1.
 *
 * @param[in]  r      Residuals x − b, length N.
 * @param[in]  delta  Huber threshold δ > 0.
 * @param[out] w      Huber weights, length N.
 */
template <typename T>
void huber_weights(const std::vector<T>& r,
                   T delta,
                   std::vector<T>& w) {
  const std::size_t n = r.size();
  w.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const T a = std::abs(r[i]);
    // Equivalent branching form: w[i] = (a > delta) ? (delta / a) : T(1);
    // The max form is used because it lets the compiler vectorise the loop
    // (a GCC 14 -O3 build kept the ternary as a scalar loop with a branch).
    w[i] = delta / std::max(a, delta);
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

/**
 * @brief Shared IRLS loop for a weighted Whittaker smoother.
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
  if (n == 0) {
    b.clear();
    return;
  }
  if (n < 3) {
    b = x;
    return;
  }

  // Precompute λ D₂ᵀ D₂ and allocate all solve scratch once for the entire IRLS loop.
  std::vector<T> lam_base;
  build_lambda_k_band(n, lambda, lam_base);
  std::vector<T> ab(3 * n);
  std::vector<T> rhs(n);
  std::vector<T> factor(3 * n);
  std::vector<T> y(n);

  std::vector<T> w(n, T(1));
  if (b0.empty()) {
    // Ordinary Whittaker start: every sample has weight 1.
    solve_weighted_ws(x, w, lam_base, ab, rhs, factor, y, b);
  } else {
    b = b0;
  }

  std::vector<T> r(n);
  std::vector<T> b_new(n);
  for (std::size_t i = 0; i < n; ++i) {
    r[i] = x[i] - b[i];
  }
  weight_fn(r, w);
  for (std::size_t i = 0; i < n; ++i) {
    w[i] = std::max(w[i], floor);
  }

  // Reweighted solves until the largest sample movement falls below tol.
  for (int k = 0; k < max_iter; ++k) {
    solve_weighted_ws(x, w, lam_base, ab, rhs, factor, y, b_new);
    T db = T(0);
    for (std::size_t i = 0; i < n; ++i) {
      db = std::max(db, std::abs(b_new[i] - b[i]));
    }
    b.swap(b_new);
    if (db < tol) {
      break;
    }
    for (std::size_t i = 0; i < n; ++i) {
      r[i] = x[i] - b[i];
    }
    weight_fn(r, w);
    for (std::size_t i = 0; i < n; ++i) {
      w[i] = std::max(w[i], floor);
    }
  }
}

/**
 * @brief Huber IRLS Whittaker smoother.
 *
 * @param[in]  x           Observations, length N.
 * @param[in]  lambda      Whittaker stiffness λ.
 * @param[in]  delta       Huber threshold δ > 0.
 * @param[in]  max_iter    Maximum number of reweighted solves.
 * @param[in]  tol         Infinity-norm stopping tolerance.
 * @param[out] b           Huber background, length N.
 */
template <typename T>
void irls_huber(const std::vector<T>& x,
                T lambda,
                T delta,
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
            [delta](const std::vector<T>& r, std::vector<T>& w) {
              huber_weights(r, delta, w);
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

template void solve_weighted<float>(const std::vector<float>&,
                                    const std::vector<float>&, float,
                                    std::vector<float>&);
template void solve_weighted<double>(const std::vector<double>&,
                                     const std::vector<double>&, double,
                                     std::vector<double>&);

template void huber_weights<float>(const std::vector<float>&, float,
                                   std::vector<float>&);
template void huber_weights<double>(const std::vector<double>&, double,
                                    std::vector<double>&);

template void tukey_weights<float>(const std::vector<float>&, float, float,
                                   std::vector<float>&);
template void tukey_weights<double>(const std::vector<double>&, double, double,
                                    std::vector<double>&);

template void irls_huber<float>(const std::vector<float>&, float, float,
                                int, float, std::vector<float>&);
template void irls_huber<double>(const std::vector<double>&, double, double,
                                 int, double, std::vector<double>&);

template void irls_tukey<float>(const std::vector<float>&, float, float,
                                const std::vector<float>&, int, float,
                                std::vector<float>&);
template void irls_tukey<double>(const std::vector<double>&, double, double,
                                 const std::vector<double>&, int, double,
                                 std::vector<double>&);

}  // namespace detail
}  // namespace sv

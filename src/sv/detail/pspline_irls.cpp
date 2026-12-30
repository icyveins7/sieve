#include "sv/detail/pspline_irls.hpp"

#include "sv/detail/bspline.hpp"
#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>

namespace sv {
namespace detail {

/**
 * @brief Add λ_knot D₂ᵀ D₂ to a KD = 3 Gram matrix in band storage.
 *
 * @param[in]     ws           Buffers holding the penalty bands.
 * @param[in]     lambda_knot  Coefficient-scale stiffness.
 * @param[in,out] ab           Upper band storage, length 4 K.
 */
template <typename T>
void add_pspline_penalty(const PsplineBuffers<T>& ws,
                         T lambda_knot,
                         std::vector<T>& ab) {
  const std::size_t n_coef = ws.m_n_coef;
  for (std::size_t j = 0; j < n_coef; ++j) {
    ab[3 + j * 4] += lambda_knot * ws.m_penalty_diag[j];
    if (j >= 1) {
      ab[2 + j * 4] += lambda_knot * ws.m_penalty_od1[j - 1];
    }
    if (j >= 2) {
      ab[1 + j * 4] += lambda_knot * ws.m_penalty_od2[j - 2];
    }
  }
}

/**
 * @brief Build only the cubic B-spline phase tables for knot spacing h.
 *
 * @param[in]  h   Positive integer knot spacing in samples.
 * @param[out] ws  Buffers whose phase tables are filled for h.
 */
template <typename T>
void prepare_pspline_phase(std::size_t h, PsplineBuffers<T>& ws) {
  if (ws.m_h == h) {
    return;
  }
  cubic_phase_table(h, ws.m_phase_v);
  cubic_phase_products(ws.m_phase_v, h, ws.m_phase_t);
  ws.m_h = h;
  // Invalidate N-dependent penalty and solve sizes because h changed.
  ws.m_n = 0;
  ws.m_n_coef = 0;
}

template <typename T>
void prepare_pspline_buffers(std::size_t n, std::size_t h,
                             PsplineBuffers<T>& ws) {
  const bool same_h = (ws.m_h == h);
  if (!same_h) {
    prepare_pspline_phase(h, ws);
  }
  if (same_h && ws.m_n == n) {
    return;
  }
  ws.m_n = n;
  if (n == 0) {
    ws.m_n_coef = 0;
    return;
  }
  ws.m_n_coef = cubic_bspline_n_coef(n, h);
  gram_d2_bands(ws.m_n_coef, ws.m_penalty_diag, ws.m_penalty_od1,
                ws.m_penalty_od2);
  ws.m_ab.resize(4 * ws.m_n_coef);
  ws.m_rhs.resize(ws.m_n_coef);
  ws.m_factor.resize(4 * ws.m_n_coef);
  ws.m_y.resize(ws.m_n_coef);
  ws.m_w.resize(n);
  ws.m_b_new.resize(n);
  ws.m_theta_new.resize(ws.m_n_coef);
}

template <typename T>
void solve_pspline(const std::vector<T>& x,
                   const std::vector<T>& w,
                   T lambda,
                   std::size_t h,
                   PsplineBuffers<T>& ws,
                   std::vector<T>& theta,
                   std::vector<T>& b) {
  if (ws.m_n_coef == 0) {
    theta.clear();
    b.clear();
    return;
  }

  assemble_btwb_btwx(ws.m_phase_v, ws.m_phase_t, w, x, h, ws, ws.m_ab,
                     ws.m_rhs);
  const T hf = static_cast<T>(h);
  const T lambda_knot = lambda / (hf * hf * hf);
  add_pspline_penalty(ws, lambda_knot, ws.m_ab);
  cholesky_band_solve<T, 3>(ws.m_ab, ws.m_rhs, theta, ws.m_factor, ws.m_y);
  b.resize(ws.m_n);
  apply_bspline(ws.m_phase_v, h, theta, b);
}

template <typename T>
void irls_huber_pspline(const std::vector<T>& x,
                        T lambda,
                        std::size_t h,
                        T delta,
                        int max_iter,
                        T tol,
                        PsplineBuffers<T>& ws,
                        std::vector<T>& theta,
                        std::vector<T>& b) {
  const std::size_t n = x.size();
  if (n == 0) {
    theta.clear();
    b.clear();
    return;
  }

  std::vector<T>& w = ws.m_w;
  std::fill(w.begin(), w.end(), T(1));
  solve_pspline(x, w, lambda, h, ws, theta, b);

  std::vector<T>& b_new = ws.m_b_new;
  std::vector<T>& theta_new = ws.m_theta_new;
  for (int k = 0; k < max_iter; ++k) {
    // Compute Huber weights directly from x - b without an intermediate residual array.
    for (std::size_t i = 0; i < n; ++i) {
      const T a = std::abs(x[i] - b[i]);
      w[i] = delta / std::max(a, delta);
    }
    solve_pspline(x, w, lambda, h, ws, theta_new, b_new);
    T db = T(0);
    for (std::size_t i = 0; i < n; ++i) {
      db = std::max(db, std::abs(b_new[i] - b[i]));
    }
    b.swap(b_new);
    theta.swap(theta_new);
    if (db < tol) {
      break;
    }
  }
}

template <typename T>
void irls_huber_pspline(const std::vector<T>& x,
                        T lambda,
                        std::size_t h,
                        T delta,
                        int max_iter,
                        T tol,
                        std::vector<T>& theta,
                        std::vector<T>& b) {
  PsplineBuffers<T> ws;
  prepare_pspline_buffers(x.size(), h, ws);
  irls_huber_pspline(x, lambda, h, delta, max_iter, tol, ws, theta, b);
}

template void prepare_pspline_phase<float>(std::size_t, PsplineBuffers<float>&);
template void prepare_pspline_phase<double>(std::size_t,
                                            PsplineBuffers<double>&);

template void prepare_pspline_buffers<float>(std::size_t, std::size_t,
                                             PsplineBuffers<float>&);
template void prepare_pspline_buffers<double>(std::size_t, std::size_t,
                                              PsplineBuffers<double>&);

template void solve_pspline<float>(const std::vector<float>&,
                                   const std::vector<float>&, float, std::size_t,
                                   PsplineBuffers<float>&, std::vector<float>&,
                                   std::vector<float>&);
template void solve_pspline<double>(const std::vector<double>&,
                                    const std::vector<double>&, double,
                                    std::size_t, PsplineBuffers<double>&,
                                    std::vector<double>&, std::vector<double>&);

template void irls_huber_pspline<float>(const std::vector<float>&, float,
                                        std::size_t, float, int, float,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void irls_huber_pspline<double>(const std::vector<double>&, double,
                                         std::size_t, double, int, double,
                                         std::vector<double>&,
                                         std::vector<double>&);

template void irls_huber_pspline<float>(const std::vector<float>&, float,
                                        std::size_t, float, int, float,
                                        PsplineBuffers<float>&,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void irls_huber_pspline<double>(const std::vector<double>&, double,
                                         std::size_t, double, int, double,
                                         PsplineBuffers<double>&,
                                         std::vector<double>&,
                                         std::vector<double>&);

template <typename T>
void irls_tukey_pspline(const std::vector<T>& x,
                        T lambda,
                        std::size_t h,
                        T c,
                        const std::vector<T>& b0,
                        int max_iter,
                        T tol,
                        PsplineBuffers<T>& ws,
                        std::vector<T>& theta,
                        std::vector<T>& b) {
  const std::size_t n = x.size();
  b = b0;
  std::vector<T>& w = ws.m_w;
  std::vector<T>& b_new = ws.m_b_new;
  std::vector<T>& theta_new = ws.m_theta_new;
  const T floor = tukey_weight_floor<T>();
  for (int k = 0; k < max_iter; ++k) {
    // Compute floored Tukey biweight weights directly from x - b.
    for (std::size_t i = 0; i < n; ++i) {
      const T ri = x[i] - b[i];
      const T a = std::abs(ri);
      T wi = T(0);
      if (a < c) {
        const T u = ri / c;
        const T t = T(1) - u * u;
        wi = t * t;
      }
      w[i] = std::max(wi, floor);
    }
    solve_pspline(x, w, lambda, h, ws, theta_new, b_new);
    T db = T(0);
    for (std::size_t i = 0; i < n; ++i) {
      db = std::max(db, std::abs(b_new[i] - b[i]));
    }
    b.swap(b_new);
    theta.swap(theta_new);
    if (db < tol) {
      break;
    }
  }
}

template void irls_tukey_pspline<float>(const std::vector<float>&, float,
                                        std::size_t, float,
                                        const std::vector<float>&, int, float,
                                        PsplineBuffers<float>&,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void irls_tukey_pspline<double>(const std::vector<double>&, double,
                                         std::size_t, double,
                                         const std::vector<double>&, int, double,
                                         PsplineBuffers<double>&,
                                         std::vector<double>&,
                                         std::vector<double>&);

}  // namespace detail
}  // namespace sv

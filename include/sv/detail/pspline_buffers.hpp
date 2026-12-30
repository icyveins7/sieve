#pragma once

#include <cstddef>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Phase tables and solve buffers reused across P-spline fits.
 *
 * @detail The cubic phase tables depend only on h, so they are built
 * once for a knot spacing. The penalty bands, band matrix, right-hand
 * side, Cholesky workspace, and IRLS scratch vectors resize only when N
 * or h changes.
 *
 * @tparam T  Floating-point calculation type.
 */
template <typename T>
struct PsplineBuffers {
  std::vector<T> m_phase_v;
  std::vector<T> m_phase_t;
  std::size_t m_h = 0;
  std::size_t m_n = 0;
  std::size_t m_n_coef = 0;
  std::vector<T> m_penalty_diag;
  std::vector<T> m_penalty_od1;
  std::vector<T> m_penalty_od2;
  std::vector<T> m_ab;
  std::vector<T> m_rhs;
  std::vector<T> m_factor;
  std::vector<T> m_y;
  std::vector<T> m_w;
  std::vector<T> m_b_new;
  std::vector<T> m_theta_new;
  // Scratch buffers used by the BLAS P-spline assembly backend.
  std::vector<T> m_g_buf;
  std::vector<T> m_r_buf;
  std::vector<T> m_wx_buf;
};

}  // namespace detail
}  // namespace sv

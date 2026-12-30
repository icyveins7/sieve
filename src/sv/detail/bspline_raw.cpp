#include "sv/detail/bspline.hpp"

#include <algorithm>

namespace sv {
namespace detail {

/**
 * @brief Raw pointer kernel assembling Bᵀ W B and Bᵀ W x without BLAS.
 *
 * @detail Expects 4×h (`phase_v`) and 10×h (`phase_t`) layouts so every row
 * is unit-stride along phase `p`, matching `w` and `x`.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  ph_v    Phase basis values, length 4 h (`a * h + p`).
 * @param[in]  ph_t    Phase products, length 10 h (`k * h + p`).
 * @param[in]  w       Sample weights, length N.
 * @param[in]  x       Observations, length N.
 * @param[in]  n       Number of samples N.
 * @param[in]  h       Positive integer knot spacing.
 * @param[in]  n_coef  Number of B-spline coefficients K.
 * @param[out] ab      Upper band storage, length 4 K.
 * @param[out] rhs     Bᵀ W x, length K.
 */
template <typename T>
static void assemble_btwb_btwx_raw(const T* __restrict__ ph_v,
                                   const T* __restrict__ ph_t,
                                   const T* __restrict__ w,
                                   const T* __restrict__ x,
                                   std::size_t n,
                                   std::size_t h,
                                   std::size_t n_coef,
                                   T* __restrict__ ab,
                                   T* __restrict__ rhs) {
  const std::size_t n_interval = (n - 1) / h + 1;
  const T* __restrict__ pv0 = ph_v;
  const T* __restrict__ pv1 = ph_v + h;
  const T* __restrict__ pv2 = ph_v + 2 * h;
  const T* __restrict__ pv3 = ph_v + 3 * h;
  const T* __restrict__ pt0 = ph_t;
  const T* __restrict__ pt1 = ph_t + h;
  const T* __restrict__ pt2 = ph_t + 2 * h;
  const T* __restrict__ pt3 = ph_t + 3 * h;
  const T* __restrict__ pt4 = ph_t + 4 * h;
  const T* __restrict__ pt5 = ph_t + 5 * h;
  const T* __restrict__ pt6 = ph_t + 6 * h;
  const T* __restrict__ pt7 = ph_t + 7 * h;
  const T* __restrict__ pt8 = ph_t + 8 * h;
  const T* __restrict__ pt9 = ph_t + 9 * h;

  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    const T* __restrict__ wj = w + start;
    const T* __restrict__ xj = x + start;
    T g0 = T(0), g1 = T(0), g2 = T(0), g3 = T(0), g4 = T(0);
    T g5 = T(0), g6 = T(0), g7 = T(0), g8 = T(0), g9 = T(0);
    T r0 = T(0), r1 = T(0), r2 = T(0), r3 = T(0);

    // Accumulate the 10 Gram products and 4 RHS terms unit-stride over p.
    for (std::size_t p = 0; p < count; ++p) {
      const T wi = wj[p];
      const T wx = wi * xj[p];
      g0 += wi * pt0[p];
      g1 += wi * pt1[p];
      g2 += wi * pt2[p];
      g3 += wi * pt3[p];
      g4 += wi * pt4[p];
      g5 += wi * pt5[p];
      g6 += wi * pt6[p];
      g7 += wi * pt7[p];
      g8 += wi * pt8[p];
      g9 += wi * pt9[p];
      r0 += wx * pv0[p];
      r1 += wx * pv1[p];
      r2 += wx * pv2[p];
      r3 += wx * pv3[p];
    }

    if (j + 3 < n_coef) {
      // Interior interval: scatter directly into columns j..j+3 of ab.
      T* __restrict__ c0 = ab + j * 4;
      c0[3] += g0;
      c0[6] += g1;
      c0[9] += g2;
      c0[12] += g3;
      c0[7] += g4;
      c0[10] += g5;
      c0[13] += g6;
      c0[11] += g7;
      c0[14] += g8;
      c0[15] += g9;

      rhs[j] += r0;
      rhs[j + 1] += r1;
      rhs[j + 2] += r2;
      rhs[j + 3] += r3;
    } else {
      const T g[10] = {g0, g1, g2, g3, g4, g5, g6, g7, g8, g9};
      const T r_acc[4] = {r0, r1, r2, r3};
      std::size_t k = 0;
      for (int a = 0; a < 4; ++a) {
        for (int b = a; b < 4; ++b) {
          const std::size_t col = j + static_cast<std::size_t>(b);
          const std::size_t row = j + static_cast<std::size_t>(a);
          if (row < n_coef && col < n_coef) {
            const std::size_t d = static_cast<std::size_t>(b - a);
            ab[(3 - d) + col * 4] += g[k];
          }
          ++k;
        }
      }
      for (int a = 0; a < 4; ++a) {
        const std::size_t col = j + static_cast<std::size_t>(a);
        if (col < n_coef) {
          rhs[col] += r_acc[a];
        }
      }
    }
  }
}

/**
 * @brief Assemble Bᵀ W B and Bᵀ W x using the raw C++ kernel.
 *
 * @param[in]  phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]  phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]  w        Sample weights, length N.
 * @param[in]  x        Observations, length N.
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] ab       Upper band storage, length 4 K.
 * @param[out] rhs      Bᵀ W x, length K.
 */
template <typename T>
void assemble_btwb_btwx(const std::vector<T>& phase_v,
                        const std::vector<T>& phase_t,
                        const std::vector<T>& w,
                        const std::vector<T>& x,
                        std::size_t h,
                        std::vector<T>& ab,
                        std::vector<T>& rhs) {
  const std::size_t n = w.size();
  const std::size_t n_coef = cubic_bspline_n_coef(n, h);
  if (ab.size() != 4 * n_coef) {
    ab.resize(4 * n_coef);
  }
  if (rhs.size() != n_coef) {
    rhs.resize(n_coef);
  }
  std::fill(ab.begin(), ab.end(), T(0));
  std::fill(rhs.begin(), rhs.end(), T(0));
  if (n == 0) {
    return;
  }
  assemble_btwb_btwx_raw(phase_v.data(), phase_t.data(), w.data(), x.data(), n,
                         h, n_coef, ab.data(), rhs.data());
}

/**
 * @brief Assemble Bᵀ W B and Bᵀ W x (workspace overload; unused by raw kernel).
 *
 * @param[in]     phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]     phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]     w        Sample weights, length N.
 * @param[in]     x        Observations, length N.
 * @param[in]     h        Positive integer knot spacing.
 * @param[in,out] ws       Workspace buffers (unused in raw backend).
 * @param[out]    ab       Upper band storage, length 4 K.
 * @param[out]    rhs      Bᵀ W x, length K.
 */
template <typename T>
void assemble_btwb_btwx(const std::vector<T>& phase_v,
                        const std::vector<T>& phase_t,
                        const std::vector<T>& w,
                        const std::vector<T>& x,
                        std::size_t h,
                        PsplineBuffers<T>& ws,
                        std::vector<T>& ab,
                        std::vector<T>& rhs) {
  (void)ws;
  assemble_btwb_btwx(phase_v, phase_t, w, x, h, ab, rhs);
}

template void assemble_btwb_btwx<float>(const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&, std::size_t,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void assemble_btwb_btwx<double>(const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         std::size_t, std::vector<double>&,
                                         std::vector<double>&);

template void assemble_btwb_btwx<float>(const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&, std::size_t,
                                        PsplineBuffers<float>&,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void assemble_btwb_btwx<double>(const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         std::size_t, PsplineBuffers<double>&,
                                         std::vector<double>&,
                                         std::vector<double>&);

}  // namespace detail
}  // namespace sv

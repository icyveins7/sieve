#include "sv/detail/bspline.hpp"

#include <algorithm>
#include <stdexcept>

namespace sv {
namespace detail {

/**
 * @brief Number of cubic B-spline coefficients for length N and spacing h.
 *
 * @param[in] n  Series length N.
 * @param[in] h  Knot spacing in samples. Must be positive.
 *
 * @return Coefficient count K.
 */
std::size_t cubic_bspline_n_coef(std::size_t n, std::size_t h) {
  if (h == 0) {
    throw std::invalid_argument(
        "cubic B-spline knot spacing must be a positive integer");
  }
  if (n == 0) {
    return 0;
  }
  // Last sample i = N−1 sits in interval i / h. A sample on a knot
  // uses three nonzero cubics; an interior phase uses four.
  const std::size_t last = n - 1;
  return last / h + ((last % h) == 0 ? 3 : 4);
}

/**
 * @brief Fill the h×4 cubic basis table for integer knot spacing.
 *
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_v  Basis values, length 4 h.
 */
template <typename T>
void cubic_phase_table(std::size_t h, std::vector<T>& phase_v) {
  if (h == 0) {
    throw std::invalid_argument(
        "cubic B-spline knot spacing must be a positive integer");
  }
  phase_v.assign(4 * h, T(0));
  const T hf = static_cast<T>(h);
  for (std::size_t p = 0; p < h; ++p) {
    const T u = static_cast<T>(p) / hf;
    const T u2 = u * u;
    const T u3 = u2 * u;
    const T omu = T(1) - u;
    // Uniform cubic B-splines on the unit interval.
    phase_v[4 * p] = omu * omu * omu / T(6);
    phase_v[4 * p + 1] = (T(3) * u3 - T(6) * u2 + T(4)) / T(6);
    phase_v[4 * p + 2] = (T(-3) * u3 + T(3) * u2 + T(3) * u + T(1)) / T(6);
    phase_v[4 * p + 3] = u3 / T(6);
  }
}

template <typename T>
void cubic_phase_products(const std::vector<T>& phase_v,
                          std::size_t h,
                          std::vector<T>& phase_t) {
  phase_t.assign(10 * h, T(0));
  for (std::size_t p = 0; p < h; ++p) {
    std::size_t k = 0;
    for (int a = 0; a < 4; ++a) {
      for (int b = a; b < 4; ++b) {
        phase_t[10 * p + k] = phase_v[4 * p + static_cast<std::size_t>(a)] *
                              phase_v[4 * p + static_cast<std::size_t>(b)];
        ++k;
      }
    }
  }
}

/**
 * @brief Add one interval's ten Gram sums into the upper band.
 *
 * @param[in]     j       Interval index, also the first coefficient.
 * @param[in]     sums    Ten upper-triangle sums for the interval.
 * @param[in]     n_coef  Number of coefficients K.
 * @param[in,out] ab      Upper band storage, length 4 K.
 */
template <typename T>
void scatter_interval_gram(std::size_t j,
                           const T* sums,
                           std::size_t n_coef,
                           std::vector<T>& ab) {
  std::size_t k = 0;
  for (int a = 0; a < 4; ++a) {
    for (int b = a; b < 4; ++b) {
      const std::size_t col = j + static_cast<std::size_t>(b);
      const std::size_t row = j + static_cast<std::size_t>(a);
      if (row < n_coef && col < n_coef) {
        const std::size_t d = static_cast<std::size_t>(b - a);
        ab[(3 - d) + col * 4] += sums[k];
      }
      ++k;
    }
  }
}

template <typename T>
void assemble_btwb(const std::vector<T>& phase_t,
                   const std::vector<T>& w,
                   std::size_t h,
                   std::vector<T>& ab) {
  const std::size_t n = w.size();
  const std::size_t n_coef = cubic_bspline_n_coef(n, h);
  ab.assign(4 * n_coef, T(0));
  if (n == 0) {
    return;
  }
  const std::size_t n_interval = (n - 1) / h + 1;
  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    T sums[10] = {};
    for (std::size_t p = 0; p < count; ++p) {
      const T wi = w[start + p];
      for (std::size_t k = 0; k < 10; ++k) {
        sums[k] += wi * phase_t[10 * p + k];
      }
    }
    scatter_interval_gram(j, sums, n_coef, ab);
  }
}

template <typename T>
void assemble_btwx(const std::vector<T>& phase_v,
                   const std::vector<T>& w,
                   const std::vector<T>& x,
                   std::size_t h,
                   std::vector<T>& rhs) {
  const std::size_t n = w.size();
  const std::size_t n_coef = cubic_bspline_n_coef(n, h);
  rhs.assign(n_coef, T(0));
  if (n == 0) {
    return;
  }
  const std::size_t n_interval = (n - 1) / h + 1;
  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    T sums[4] = {};
    for (std::size_t p = 0; p < count; ++p) {
      const T wx = w[start + p] * x[start + p];
      for (int a = 0; a < 4; ++a) {
        sums[a] += wx * phase_v[4 * p + static_cast<std::size_t>(a)];
      }
    }
    for (int a = 0; a < 4; ++a) {
      const std::size_t col = j + static_cast<std::size_t>(a);
      if (col < n_coef) {
        rhs[col] += sums[a];
      }
    }
  }
}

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

  const std::size_t n_interval = (n - 1) / h + 1;
  const T* ph_v = phase_v.data();
  const T* ph_t = phase_t.data();
  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    T g[10] = {};
    T r_acc[4] = {};
    // Accumulate both the 10 Gram products and 4 RHS terms per interval in one sweep.
    for (std::size_t p = 0; p < count; ++p) {
      const T wi = w[start + p];
      const T wx = wi * x[start + p];
      const T* pt = ph_t + 10 * p;
      const T* pv = ph_v + 4 * p;
      for (std::size_t k = 0; k < 10; ++k) {
        g[k] += wi * pt[k];
      }
      r_acc[0] += wx * pv[0];
      r_acc[1] += wx * pv[1];
      r_acc[2] += wx * pv[2];
      r_acc[3] += wx * pv[3];
    }

    if (j + 3 < n_coef) {
      // Interior interval: all four knot columns j..j+3 lie inside [0, n_coef).
      T* c0 = ab.data() + j * 4;
      T* c1 = c0 + 4;
      T* c2 = c0 + 8;
      T* c3 = c0 + 12;
      c0[3] += g[0];
      c1[2] += g[1];
      c2[1] += g[2];
      c3[0] += g[3];
      c1[3] += g[4];
      c2[2] += g[5];
      c3[1] += g[6];
      c2[3] += g[7];
      c3[2] += g[8];
      c3[3] += g[9];

      rhs[j] += r_acc[0];
      rhs[j + 1] += r_acc[1];
      rhs[j + 2] += r_acc[2];
      rhs[j + 3] += r_acc[3];
    } else {
      scatter_interval_gram(j, g, n_coef, ab);
      for (int a = 0; a < 4; ++a) {
        const std::size_t col = j + static_cast<std::size_t>(a);
        if (col < n_coef) {
          rhs[col] += r_acc[a];
        }
      }
    }
  }
}

template <typename T>
void apply_bspline(const std::vector<T>& phase_v,
                   std::size_t h,
                   const std::vector<T>& theta,
                   std::vector<T>& b) {
  const std::size_t n = b.size();
  const std::size_t n_coef = theta.size();
  if (n == 0 || h == 0) {
    return;
  }
  const std::size_t n_interval = (n - 1) / h + 1;
  const T* ph_v = phase_v.data();
  const T* th = theta.data();
  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    T* out = b.data() + start;
    if (j + 3 < n_coef) {
      // Interior interval: unrolled 4-term dot product with no per-sample division.
      const T t0 = th[j];
      const T t1 = th[j + 1];
      const T t2 = th[j + 2];
      const T t3 = th[j + 3];
      for (std::size_t p = 0; p < count; ++p) {
        const T* pv = ph_v + 4 * p;
        out[p] = pv[0] * t0 + pv[1] * t1 + pv[2] * t2 + pv[3] * t3;
      }
    } else {
      const std::size_t a_max = std::min<std::size_t>(4, n_coef - j);
      for (std::size_t p = 0; p < count; ++p) {
        const T* pv = ph_v + 4 * p;
        T s = T(0);
        for (std::size_t a = 0; a < a_max; ++a) {
          s += pv[a] * th[j + a];
        }
        out[p] = s;
      }
    }
  }
}

template void cubic_phase_table<float>(std::size_t, std::vector<float>&);
template void cubic_phase_table<double>(std::size_t, std::vector<double>&);

template void cubic_phase_products<float>(const std::vector<float>&, std::size_t,
                                          std::vector<float>&);
template void cubic_phase_products<double>(const std::vector<double>&,
                                           std::size_t, std::vector<double>&);

template void assemble_btwb<float>(const std::vector<float>&,
                                   const std::vector<float>&, std::size_t,
                                   std::vector<float>&);
template void assemble_btwb<double>(const std::vector<double>&,
                                    const std::vector<double>&, std::size_t,
                                    std::vector<double>&);

template void assemble_btwx<float>(const std::vector<float>&,
                                   const std::vector<float>&,
                                   const std::vector<float>&, std::size_t,
                                   std::vector<float>&);
template void assemble_btwx<double>(const std::vector<double>&,
                                    const std::vector<double>&,
                                    const std::vector<double>&, std::size_t,
                                    std::vector<double>&);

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

template void apply_bspline<float>(const std::vector<float>&, std::size_t,
                                   const std::vector<float>&,
                                   std::vector<float>&);
template void apply_bspline<double>(const std::vector<double>&, std::size_t,
                                    const std::vector<double>&,
                                    std::vector<double>&);

}  // namespace detail
}  // namespace sv

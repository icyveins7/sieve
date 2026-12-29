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
void apply_bspline(const std::vector<T>& phase_v,
                   std::size_t h,
                   const std::vector<T>& theta,
                   std::vector<T>& b) {
  const std::size_t n = b.size();
  const std::size_t n_coef = theta.size();
  if (n == 0 || h == 0) {
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t j = i / h;
    const std::size_t p = i % h;
    T s = T(0);
    for (int a = 0; a < 4; ++a) {
      const std::size_t col = j + static_cast<std::size_t>(a);
      if (col < n_coef) {
        s += phase_v[4 * p + static_cast<std::size_t>(a)] * theta[col];
      }
    }
    b[i] = s;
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

template void apply_bspline<float>(const std::vector<float>&, std::size_t,
                                   const std::vector<float>&,
                                   std::vector<float>&);
template void apply_bspline<double>(const std::vector<double>&, std::size_t,
                                    const std::vector<double>&,
                                    std::vector<double>&);

}  // namespace detail
}  // namespace sv

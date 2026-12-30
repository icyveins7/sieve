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
 * @brief Fill the 4×h cubic basis table for integer knot spacing.
 *
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_v  Basis values, length 4 h (`a * h + p`).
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
    // Uniform cubic B-splines on [0, 1), stored unit-stride in phase p.
    phase_v[p] = omu * omu * omu / T(6);
    phase_v[h + p] = (T(3) * u3 - T(6) * u2 + T(4)) / T(6);
    phase_v[2 * h + p] = (T(-3) * u3 + T(3) * u2 + T(3) * u + T(1)) / T(6);
    phase_v[3 * h + p] = u3 / T(6);
  }
}

/**
 * @brief Fill the 10×h upper-triangle products of the phase table.
 *
 * @param[in]  phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_t  Upper-triangle products, length 10 h (`k * h + p`).
 */
template <typename T>
void cubic_phase_products(const std::vector<T>& phase_v,
                          std::size_t h,
                          std::vector<T>& phase_t) {
  phase_t.assign(10 * h, T(0));
  std::size_t k = 0;
  for (int a = 0; a < 4; ++a) {
    for (int b = a; b < 4; ++b) {
      const T* pa = phase_v.data() + static_cast<std::size_t>(a) * h;
      const T* pb = phase_v.data() + static_cast<std::size_t>(b) * h;
      T* dst = phase_t.data() + k * h;
      for (std::size_t p = 0; p < h; ++p) {
        dst[p] = pa[p] * pb[p];
      }
      ++k;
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

/**
 * @brief Evaluate b = B θ from the 4×h phase table.
 *
 * @param[in]  phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]  h        Positive integer knot spacing.
 * @param[in]  theta    Coefficient vector, length K.
 * @param[out] b        Background on the N samples.
 */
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
  const T* __restrict__ pv0 = phase_v.data();
  const T* __restrict__ pv1 = pv0 + h;
  const T* __restrict__ pv2 = pv0 + 2 * h;
  const T* __restrict__ pv3 = pv0 + 3 * h;
  const T* __restrict__ th = theta.data();
  for (std::size_t j = 0; j < n_interval; ++j) {
    const std::size_t start = j * h;
    const std::size_t count = std::min(h, n - start);
    T* __restrict__ out = b.data() + start;
    if (j + 3 < n_coef) {
      // Interior interval: unit-stride SIMD evaluation over p.
      const T t0 = th[j];
      const T t1 = th[j + 1];
      const T t2 = th[j + 2];
      const T t3 = th[j + 3];
      for (std::size_t p = 0; p < count; ++p) {
        out[p] = pv0[p] * t0 + pv1[p] * t1 + pv2[p] * t2 + pv3[p] * t3;
      }
    } else {
      const std::size_t a_max = std::min<std::size_t>(4, n_coef - j);
      for (std::size_t p = 0; p < count; ++p) {
        T s = T(0);
        for (std::size_t a = 0; a < a_max; ++a) {
          s += pv0[a * h + p] * th[j + a];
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

template void scatter_interval_gram<float>(std::size_t, const float*,
                                           std::size_t, std::vector<float>&);
template void scatter_interval_gram<double>(std::size_t, const double*,
                                            std::size_t, std::vector<double>&);

template void apply_bspline<float>(const std::vector<float>&, std::size_t,
                                   const std::vector<float>&,
                                   std::vector<float>&);
template void apply_bspline<double>(const std::vector<double>&, std::size_t,
                                    const std::vector<double>&,
                                    std::vector<double>&);

}  // namespace detail
}  // namespace sv

#include "sv/detail/bspline.hpp"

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

template void cubic_phase_table<float>(std::size_t, std::vector<float>&);
template void cubic_phase_table<double>(std::size_t, std::vector<double>&);

}  // namespace detail
}  // namespace sv

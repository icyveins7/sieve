#pragma once

#include <cstddef>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Number of cubic B-spline coefficients for length N and spacing h.
 *
 * @detail Samples sit on a regular grid. Knots are spaced by the integer
 * `h` and continue three intervals past each end of `[0, N−1]`. The
 * coefficient count is the padded knot count minus 4.
 *
 * @param[in] n  Series length N.
 * @param[in] h  Knot spacing in samples. Must be positive.
 *
 * @return Coefficient count K.
 */
std::size_t cubic_bspline_n_coef(std::size_t n, std::size_t h);

/**
 * @brief Fill the h×4 cubic basis table for integer knot spacing.
 *
 * @detail Sample `i` has interval `i / h` and phase `p = i mod h`.
 * `phase_v[4 p + a]` is the value of basis function `a` at that phase.
 * The four values are the uniform cubic B-splines on `[0, 1)`, filled
 * once from the closed form. The dense N×K matrix is never formed.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_v  Basis values, length 4 h.
 */
template <typename T>
void cubic_phase_table(std::size_t h, std::vector<T>& phase_v);

}  // namespace detail
}  // namespace sv

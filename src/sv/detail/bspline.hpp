#pragma once

#include <sv/detail/pspline_buffers.hpp>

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
 * @brief Fill the 4×h cubic basis table for integer knot spacing.
 *
 * @detail Sample `i` has interval `i / h` and phase `p = i mod h`.
 * `phase_v[a * h + p]` is the value of basis function `a` at phase `p`
 * (stored unit-stride in `p`). The four values are the uniform cubic
 * B-splines on `[0, 1)`, filled once from the closed form. The dense
 * N×K matrix is never formed.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_v  Basis values, length 4 h.
 */
template <typename T>
void cubic_phase_table(std::size_t h, std::vector<T>& phase_v);

/**
 * @brief Fill the 10×h upper-triangle products of the phase table.
 *
 * @detail `phase_t[k * h + p]` is `v[a] v[b]` for pair `k` at phase `p`
 * (unit-stride in `p`).
 * The pairs are `(0,0), (0,1), (0,2), (0,3), (1,1), (1,2), (1,3),
 * (2,2), (2,3), (3,3)`.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  phase_v  Phase basis values, length 4 h.
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] phase_t  Upper-triangle products, length 10 h.
 */
template <typename T>
void cubic_phase_products(const std::vector<T>& phase_v,
                          std::size_t h,
                          std::vector<T>& phase_t);

/**
 * @brief Add one interval's ten Gram sums into the upper band.
 *
 * @tparam T  Floating-point calculation type.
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
                           std::vector<T>& ab);

/**
 * @brief Assemble both Bᵀ W B and Bᵀ W x in a single pass over the samples.
 *
 * @detail Convenience overload that allocates temporary scratch when a BLAS
 * backend is active.
 *
 * @tparam T  Floating-point calculation type.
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
                        std::vector<T>& rhs);

/**
 * @brief Assemble both Bᵀ W B and Bᵀ W x reusing caller workspace buffers.
 *
 * @detail Cubic B-splines overlap only when |i − j| ≤ 3, so the Gram
 * matrix has half-bandwidth 3 in the `cholesky_band_solve<T, 3>` upper
 * band layout. Interval `j` starts at sample `j h`; the last interval
 * may be shorter than `h`.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]     phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]     phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]     w        Sample weights, length N.
 * @param[in]     x        Observations, length N.
 * @param[in]     h        Positive integer knot spacing.
 * @param[in,out] ws       Workspace buffers reused across iterations.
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
                        std::vector<T>& rhs);

/**
 * @brief Evaluate b = B θ from the phase table.
 *
 * @detail `b` must already have length N. Sample `i` uses interval
 * `i / h` and phase `i mod h`.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]  phase_v  Phase basis values, length 4 h.
 * @param[in]  h        Positive integer knot spacing.
 * @param[in]  theta    Coefficient vector, length K.
 * @param[out] b        Background on the N samples.
 */
template <typename T>
void apply_bspline(const std::vector<T>& phase_v,
                   std::size_t h,
                   const std::vector<T>& theta,
                   std::vector<T>& b);

}  // namespace detail
}  // namespace sv

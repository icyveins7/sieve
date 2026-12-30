#pragma once

#include <sv/detail/pspline_buffers.hpp>

#include <cstddef>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Build only the cubic B-spline phase tables for knot spacing h.
 *
 * @param[in]  h   Positive integer knot spacing in samples.
 * @param[out] ws  Buffers whose phase tables are filled for h.
 */
template <typename T>
void prepare_pspline_phase(std::size_t h, PsplineBuffers<T>& ws);

/**
 * @brief Build missing phase tables and size buffers for length N and spacing h.
 *
 * @param[in]  n   Series length N.
 * @param[in]  h   Positive integer knot spacing in samples.
 * @param[out] ws  Buffers filled for this N and h.
 */
template <typename T>
void prepare_pspline_buffers(std::size_t n, std::size_t h, PsplineBuffers<T>& ws);

/**
 * @brief One weighted cubic P-spline solve using prepared buffers.
 *
 * @param[in]     x       Observations, length N.
 * @param[in]     w       Sample weights, length N.
 * @param[in]     lambda  Sample-unit stiffness λ.
 * @param[in]     h       Positive integer knot spacing in samples.
 * @param[in,out] ws      Buffers from `prepare_pspline_buffers`.
 * @param[out]    theta   Coefficient vector.
 * @param[out]    b       Background on the N samples.
 */
template <typename T>
void solve_pspline(const std::vector<T>& x,
                   const std::vector<T>& w,
                   T lambda,
                   std::size_t h,
                   PsplineBuffers<T>& ws,
                   std::vector<T>& theta,
                   std::vector<T>& b);

/**
 * @brief Huber IRLS on a uniform cubic P-spline.
 *
 * @detail Builds the phase tables once, starts from the ordinary
 * P-spline, then reweights with Huber weights on the sample residuals.
 *
 * @param[in]  x         Observations, length N.
 * @param[in]  lambda    Sample-unit stiffness λ.
 * @param[in]  h         Positive integer knot spacing in samples.
 * @param[in]  delta     Huber threshold δ > 0.
 * @param[in]  max_iter  Maximum reweighted solves.
 * @param[in]  tol       Infinity-norm stopping tolerance on b.
 * @param[out] theta     Converged coefficients.
 * @param[out] b         Huber background, length N.
 */
template <typename T>
void irls_huber_pspline(const std::vector<T>& x,
                        T lambda,
                        std::size_t h,
                        T delta,
                        int max_iter,
                        T tol,
                        std::vector<T>& theta,
                        std::vector<T>& b);

/**
 * @brief Huber IRLS using buffers already prepared for this fit.
 *
 * @param[in]     x         Observations, length N.
 * @param[in]     lambda    Sample-unit stiffness λ.
 * @param[in]     h         Positive integer knot spacing in samples.
 * @param[in]     delta     Huber threshold δ > 0.
 * @param[in]     max_iter  Maximum reweighted solves.
 * @param[in]     tol       Infinity-norm stopping tolerance on b.
 * @param[in,out] ws        Buffers from `prepare_pspline_buffers`.
 * @param[out]    theta     Converged coefficients.
 * @param[out]    b         Huber background, length N.
 */
template <typename T>
void irls_huber_pspline(const std::vector<T>& x,
                        T lambda,
                        std::size_t h,
                        T delta,
                        int max_iter,
                        T tol,
                        PsplineBuffers<T>& ws,
                        std::vector<T>& theta,
                        std::vector<T>& b);

/**
 * @brief Tukey biweight IRLS using buffers already prepared for this fit.
 *
 * @param[in]     x         Observations, length N.
 * @param[in]     lambda    Sample-unit stiffness λ.
 * @param[in]     h         Positive integer knot spacing in samples.
 * @param[in]     c         Tukey cutoff c > 0.
 * @param[in]     b0        Warm-start background, length N.
 * @param[in]     max_iter  Maximum reweighted solves.
 * @param[in]     tol       Infinity-norm stopping tolerance on b.
 * @param[in,out] ws        Buffers from `prepare_pspline_buffers`.
 * @param[out]    theta     Converged coefficients.
 * @param[out]    b         Tukey background, length N.
 */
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
                        std::vector<T>& b);

}  // namespace detail
}  // namespace sv

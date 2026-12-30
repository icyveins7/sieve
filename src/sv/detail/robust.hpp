#pragma once

#include <cstddef>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Φ⁻¹(0.75), the Gaussian MAD-to-σ conversion constant.
 *
 * @detail For Z ~ N(0, 1), median(|Z|) = Φ⁻¹(0.75). Dividing a Gaussian
 * MAD by this constant recovers the standard deviation.
 */
inline constexpr double kMadNorm = 0.6744897501960817;

/**
 * @brief Huber 95%-efficiency threshold multiplier.
 *
 * @detail δ = 1.345 σ̂ when the threshold is set from a noise scale.
 */
inline constexpr double kHuberK95 = 1.345;

/**
 * @brief Tukey biweight 95%-efficiency cutoff multiplier.
 *
 * @detail c = 4.685 σ̂ when the cutoff is set from a noise scale.
 */
inline constexpr double kTukeyC95 = 4.685;

/**
 * @brief Median of a sample.
 *
 * @detail For an odd length the middle order statistic is returned. For an
 * even length the two central values are averaged. The input is reordered.
 *
 * Example: median of {1, 3, 2} is 2; median of {1, 4, 2, 3} is 2.5.
 *
 * @param[in,out] values  Sample to reduce. Reordered in place.
 *
 * @return Median of `values`. `values` must be non-empty.
 */
template <typename T>
T median_inplace(std::vector<T>& values);

/**
 * @brief Robust noise scale from the MAD of first differences.
 *
 * @detail σ̂ = median(|Δx|) / (Φ⁻¹(0.75) √2), with Δx_n = x_{n+1} − x_n.
 * First differences cancel a locally constant background so the median
 * still sees the noise when sparse spikes are present.
 *
 * Example: a length-4 record x = [1, 2, 13, 4] yields σ̂ ≈ 9.435 because
 * the spike dominates the three first differences.
 *
 * @param[in] x  Input series. Length must be at least 2.
 *
 * @return Estimated noise scale σ̂.
 */
template <typename T>
T mad_sigma(const std::vector<T>& x);

/**
 * @brief Closed-form bands of K = D₂ᵀ D₂.
 *
 * @detail D₂ is the (N−2)×N second-difference operator with rows [1, −2, 1].
 * K is symmetric pentadiagonal. Interior rows follow the stencil
 * [1, −4, 6, −4, 1]; the first two and last two rows are shorter.
 * No N×N matrix is formed.
 *
 * Example: for N = 4 the main diagonal is [1, 5, 5, 1], the first
 * superdiagonal is [−2, −4, −2], and the second superdiagonal is [1, 1].
 *
 * @param[in]  n     Series length N.
 * @param[out] diag  Main diagonal of K, length N.
 * @param[out] od1   First superdiagonal of K, length max(N−1, 0).
 * @param[out] od2   Second superdiagonal of K, length max(N−2, 0).
 */
template <typename T>
void gram_d2_bands(std::size_t n,
                   std::vector<T>& diag,
                   std::vector<T>& od1,
                   std::vector<T>& od2);

/**
 * @brief Solve a symmetric positive-definite banded system.
 *
 * @detail Factors A = L Lᵀ with L lower-triangular of bandwidth `KD`,
 * then forward- and back-substitutes. Cost is O(N KD²). Throws
 * `std::runtime_error` if a Cholesky pivot is not positive.
 *
 * `ab` uses LAPACK upper band storage with leading dimension `KD+1`:
 * `ab[KD + j (KD+1)] = A[j,j]` and `ab[KD − d + j (KD+1)] = A[j−d, j]`
 * for superdiagonal `d = 1 … KD`. Unused leading entries may be zero.
 *
 * Explicit instantiations: `KD = 2` (pentadiagonal Whittaker) and
 * `KD = 3` (cubic P-spline Gram matrix), each for `float` and `double`.
 * The raw solver uses a dedicated unrolled path for each of those
 * bandwidths. Early benchmarks (`benchmarks/BENCHMARKS.md`, `N` in
 * `{10^3, 10^4, 10^5, 10^6}`) showed that replacing this path with
 * LAPACK `?pbsv` was strictly slower across all tested sizes (~2.1–4.4×
 * slower for `KD = 2`).
 * The generic `KD` loop is currently unused by the library and is kept
 * as a reference and as a possible benchmark check.
 *
 * @tparam T   Floating-point calculation type.
 * @tparam KD  Number of superdiagonals.
 *
 * @param[in]  ab   Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs  Right-hand side, length N.
 * @param[out] x    Solution of A x = rhs, length N. May alias `rhs`.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x);

/**
 * @brief Banded SPD solve that reuses caller-owned factor workspace.
 *
 * @detail Same factorisation as the three-argument solve. `factor` and
 * `y` are resized only when their length is wrong, so a P-spline fit
 * can keep them across iterations.
 *
 * @tparam T   Floating-point calculation type.
 * @tparam KD  Number of superdiagonals.
 *
 * @param[in]  ab      Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length (KD+1) N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x,
                         std::vector<T>& factor,
                         std::vector<T>& y);

/**
 * @brief Generic banded Cholesky solve used as a reference.
 *
 * @detail Same upper-band layout as `cholesky_band_solve`. The library
 * does not call this for `KD = 2` or `KD = 3`. Tests compare the
 * dedicated paths against it.
 *
 * @tparam T   Floating-point calculation type.
 * @tparam KD  Number of superdiagonals.
 *
 * @param[in]  ab      Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length (KD+1) N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T, int KD>
void cholesky_band_solve_generic(const std::vector<T>& ab,
                                 const std::vector<T>& rhs,
                                 std::vector<T>& x,
                                 std::vector<T>& factor,
                                 std::vector<T>& y);

/**
 * @brief Weighted Whittaker solve (diag(w) + λ D₂ᵀ D₂) b = w ⊙ x.
 *
 * @detail Builds the pentadiagonal bands from the closed-form Gram bands
 * of K and the sample weights, then calls the banded Cholesky solver.
 * For N < 3 the second-difference penalty is empty, so b = x when every
 * weight is positive; the implementation returns a copy of `x` in that
 * case after a trivial 1×1 or 2×2 solve with K = 0.
 *
 * @param[in]  x       Observations, length N.
 * @param[in]  w       Sample weights, length N.
 * @param[in]  lambda  Whittaker stiffness λ.
 * @param[out] b       Weighted smoother output, length N.
 */
template <typename T>
void solve_weighted(const std::vector<T>& x,
                    const std::vector<T>& w,
                    T lambda,
                    std::vector<T>& b);

/**
 * @brief Huber IRLS weights δ / max(|r|, δ), with w(0) = 1.
 *
 * @detail This is the branchless form of min(1, δ / |r|).
 *
 * @param[in]  r      Residuals x − b, length N.
 * @param[in]  delta  Huber threshold δ > 0.
 * @param[out] w      Huber weights, length N.
 */
template <typename T>
void huber_weights(const std::vector<T>& r,
                   T delta,
                   std::vector<T>& w);

/**
 * @brief Tukey biweight weights, floored to keep the system SPD.
 *
 * @detail w = (1 − (r/c)²)² for |r| < c and w = 0 otherwise, then
 * w ← max(w, floor). The floor is required because a zero weight can
 * leave a two-dimensional kernel of D₂.
 *
 * @param[in]  r      Residuals x − b, length N.
 * @param[in]  c      Tukey cutoff c > 0.
 * @param[in]  floor  Strictly positive lower bound on every weight.
 * @param[out] w      Tukey weights, length N.
 */
template <typename T>
void tukey_weights(const std::vector<T>& r,
                   T c,
                   T floor,
                   std::vector<T>& w);

/**
 * @brief Tiny Tukey weight floor appropriate for the calculation type.
 *
 * @detail 10⁻¹² for IEEE-754 binary64 and wider types; 10⁻⁶ for binary32,
 * which cannot represent 10⁻¹² as a useful increment on weights of order 1.
 *
 * @return Strictly positive floor applied to Tukey weights.
 */
template <typename T>
constexpr T tukey_weight_floor() noexcept {
  return sizeof(T) <= sizeof(float) ? T(1e-6) : T(1e-12);
}

/**
 * @brief Default IRLS stopping tolerance for a calculation type.
 *
 * @detail 10⁻¹² in double and 10⁻⁶ in float. The float value sits above
 * single-precision rounding on well-scaled data.
 *
 * @return Positive infinity-norm tolerance on successive backgrounds.
 */
template <typename T>
constexpr T default_irls_tol() noexcept {
  return sizeof(T) <= sizeof(float) ? T(1e-6) : T(1e-12);
}

/**
 * @brief Shared IRLS loop for a weighted Whittaker smoother.
 *
 * @detail Starts from `b0` or from the ordinary Whittaker fit, then
 * repeatedly freezes weights at the current residual and solves the
 * pentadiagonal system until the infinity-norm background change is
 * below `tol` or `max_iter` is reached.
 *
 * @param[in]  x          Observations.
 * @param[in]  lambda     Whittaker stiffness λ.
 * @param[in]  b0         Warm start, or empty to start from Whittaker.
 * @param[in]  max_iter   Maximum reweighted solves.
 * @param[in]  tol        Infinity-norm stopping tolerance.
 * @param[in]  floor      Lower bound applied to every weight.
 * @param[in]  weight_fn  Callable that fills weights from residuals.
 * @param[out] b          Fitted background.
 */
template <typename T, typename WeightFn>
void irls_loop(const std::vector<T>& x,
               T lambda,
               const std::vector<T>& b0,
               int max_iter,
               T tol,
               T floor,
               WeightFn weight_fn,
               std::vector<T>& b);

/**
 * @brief Huber IRLS Whittaker smoother.
 *
 * @detail Starts from the ordinary Whittaker fit (all weights 1). Each
 * iteration forms Huber weights from the current residual and solves
 * (diag(w) + λ K) b_new = w ⊙ x. Stops when max_i |b_new,i − b_i| < tol
 * or `max_iter` reweighted solves have been taken.
 *
 * @param[in]  x           Observations, length N.
 * @param[in]  lambda      Whittaker stiffness λ.
 * @param[in]  delta       Huber threshold δ > 0.
 * @param[in]  max_iter    Maximum number of reweighted solves.
 * @param[in]  tol         Infinity-norm stopping tolerance.
 * @param[out] b           Huber background, length N.
 */
template <typename T>
void irls_huber(const std::vector<T>& x,
                T lambda,
                T delta,
                int max_iter,
                T tol,
                std::vector<T>& b);

/**
 * @brief Tukey biweight IRLS Whittaker smoother.
 *
 * @detail Warm-starts from `b0` (the converged Huber background in the
 * Huber-then-Tukey strategy). Tukey weights are floored so the
 * pentadiagonal matrix stays SPD. The stopping rule matches Huber IRLS.
 *
 * @param[in]  x         Observations, length N.
 * @param[in]  lambda    Whittaker stiffness λ.
 * @param[in]  c         Tukey cutoff c > 0.
 * @param[in]  b0        Warm-start background, length N.
 * @param[in]  max_iter  Maximum number of reweighted solves.
 * @param[in]  tol       Infinity-norm stopping tolerance.
 * @param[out] b         Tukey background, length N.
 */
template <typename T>
void irls_tukey(const std::vector<T>& x,
                T lambda,
                T c,
                const std::vector<T>& b0,
                int max_iter,
                T tol,
                std::vector<T>& b);

}  // namespace detail
}  // namespace sv

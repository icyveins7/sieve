#pragma once

#include <sv/irls/constants.hpp>

#include <type_traits>
#include <vector>

namespace sv {
namespace irls {

/**
 * @brief Huber IRLS robust Whittaker smoother for a 1D series.
 *
 * @detail Estimates a smooth background b by replacing the quadratic
 * Whittaker data term with Huber's loss and solving the resulting problem
 * by iteratively reweighted least squares. Each iteration is one O(N)
 * pentadiagonal Cholesky solve of (diag(w) + λ D₂ᵀ D₂) b = w ⊙ x.
 *
 * The iteration starts from the ordinary Whittaker fit (every weight 1)
 * and stops when max_i |b_new,i − b_i| falls below `tol`, or when
 * `max_iter` reweighted solves have been taken.
 *
 * `Tcalc` is the internal floating-point type. `Tin` and `Tout` are the
 * input and output element types and default to `Tin` when omitted.
 *
 * Explicit instantiations provided by the library:
 * - `(float, float, float)`, `(double, double, double)`
 * - `(float, double, double)`, `(double, float, float)`
 * - `(int16_t, float, float)`, `(int16_t, double, double)`
 * - `(uint16_t, float, float)`, `(uint16_t, double, double)`
 * - `(int32_t, float, float)`, `(int32_t, double, double)`
 *
 * @tparam Tin    Input sample type.
 * @tparam Tcalc  Internal calculation type; must be floating-point.
 * @tparam Tout   Output sample type.
 */
template <typename Tin, typename Tcalc = Tin, typename Tout = Tin>
class Huber {
  static_assert(std::is_floating_point_v<Tcalc>,
                "sv::irls::Huber: Tcalc must be a floating-point type");

 public:
  /**
   * @brief Default IRLS stopping tolerance for `Tcalc`.
   *
   * @detail 10⁻¹² when `Tcalc` is double (or wider), 10⁻⁶ when `Tcalc`
   * is float. On `float` inputs sitting on a large DC offset or when
   * rounding noise exceeds ~10⁻⁵, subtract a constant offset (such as
   * the median) before calling `fit()` and pass a looser `tol` (e.g.
   * `1e-3f`) so IRLS does not hit `max_iter` on ULP jitter.
   *
   * @return Positive infinity-norm tolerance.
   */
  static constexpr Tcalc default_tol() noexcept {
    return sizeof(Tcalc) <= sizeof(float) ? Tcalc(1e-6) : Tcalc(1e-12);
  }

  /**
   * @brief Construct a Huber smoother with fixed algorithm settings.
   *
   * @detail All later `fit()` calls reuse these settings. When
   * `auto_scale` is true, `delta` is ignored and each `fit()` estimates
   * σ̂ from the MAD of first differences of that input, then sets
   * δ = 1.345 σ̂. Huber weights always use the branchless form
   * δ / max(|r|, δ).
   *
   * @param[in] lambda      Whittaker stiffness λ. Larger λ is a stiffer
   *                        background. Must be non-negative.
   * @param[in] delta       Huber threshold δ > 0. Ignored if `auto_scale`
   *                        is true.
   * @param[in] auto_scale  If true, set δ from the MAD noise scale of
   *                        each input series.
   * @param[in] max_iter    Maximum number of reweighted solves after the
   *                        ordinary Whittaker start.
   * @param[in] tol         Stop when the infinity-norm change in b is
   *                        below this value.
   */
  Huber(Tcalc lambda,
        Tcalc delta,
        bool auto_scale = false,
        int max_iter = 40,
        Tcalc tol = default_tol());

  /**
   * @brief Destroy the smoother.
   *
   * @detail Virtual so that `HuberTukey` can be deleted through a
   * `Huber` pointer.
   */
  virtual ~Huber() = default;

  /**
   * @brief Fit a Huber background to a 1D series.
   *
   * @detail Uses only the settings stored in the constructor. The
   * residual x − b is the anomaly signal; this method returns b.
   *
   * Because D₂ annihilates constants, subtracting a constant baseline c
   * (such as median(x)) before `fit()` and adding c back afterward is
   * mathematically invariant and prevents float32 mantissa loss when
   * variations are small relative to a large DC offset.
   *
   * Example: `Huber<double>(10.0, 1.0).fit({1, 2, 13, 4})` fits the linear
   * ramp `[1, 2, 3, 4]` after a spike of `+10` at index 2.
   *
   * @param[in] x  Input series.
   *
   * @return Background estimate of the same length as `x`.
   */
  virtual std::vector<Tout> fit(const std::vector<Tin>& x) const;

 protected:
  /**
   * @brief Convert an input series to the calculation type.
   *
   * @param[in]  x    Input series.
   * @param[out] out  Converted samples, length matching `x`.
   */
  void to_calc(const std::vector<Tin>& x, std::vector<Tcalc>& out) const;

  /**
   * @brief Convert a calculation-type background to the output type.
   *
   * @param[in]  b    Background in `Tcalc`.
   * @param[out] out  Background in `Tout`.
   */
  void to_out(const std::vector<Tcalc>& b, std::vector<Tout>& out) const;

  /**
   * @brief Resolve the Huber threshold for one input series.
   *
   * @detail Returns the constructor `delta` unless `auto_scale` is set,
   * in which case the MAD scale of `x` is estimated and δ = 1.345 σ̂.
   *
   * @param[in]  x      Input series in the calculation type.
   * @param[out] delta  Threshold used for this fit.
   * @param[out] sigma  MAD noise scale when `auto_scale` is true;
   *                    otherwise left unchanged.
   */
  void resolve_delta(const std::vector<Tcalc>& x,
                     Tcalc& delta,
                     Tcalc& sigma) const;

  /**
   * @brief Run Huber IRLS in the calculation type.
   *
   * @param[in]  x  Input series in the calculation type.
   * @param[out] b  Huber background in the calculation type.
   */
  void fit_calc(const std::vector<Tcalc>& x, std::vector<Tcalc>& b) const;

  Tcalc m_lambda;
  Tcalc m_delta;
  bool m_auto_scale;
  int m_max_iter;
  Tcalc m_tol;
};

}  // namespace irls
}  // namespace sv

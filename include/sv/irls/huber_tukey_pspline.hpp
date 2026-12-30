#pragma once

#include <sv/irls/huber_pspline.hpp>

namespace sv {
namespace irls {

/**
 * @brief Huber P-spline IRLS followed by a Tukey biweight finish.
 *
 * @detail Runs `HuberPSpline` to convergence, then continues IRLS with
 * Tukey weights on the sample residuals, warm-started from that Huber
 * background. Tukey weights that would be zero are raised to a tiny
 * floor so the band system stays positive definite.
 *
 * The same explicit instantiations as `HuberPSpline` are provided.
 *
 * @tparam Tin    Input sample type.
 * @tparam Tcalc  Internal calculation type; must be floating-point.
 * @tparam Tout   Output sample type.
 */
template <typename Tin, typename Tcalc = Tin, typename Tout = Tin>
class HuberTukeyPSpline : public HuberPSpline<Tin, Tcalc, Tout> {
 public:
  /**
   * @brief Construct a Huber-then-Tukey P-spline smoother.
   *
   * @detail When `auto_scale` is true, `delta` and `c` are ignored and
   * each `fit()` sets δ = 1.345 σ̂ and c = 4.685 σ̂.
   *
   * @param[in] lambda      Sample-unit stiffness λ.
   * @param[in] delta       Huber threshold δ > 0.
   * @param[in] c           Tukey cutoff c > 0.
   * @param[in] h           Knot spacing in samples. Must be a positive integer.
   * @param[in] auto_scale  If true, set δ and c from the MAD scale.
   * @param[in] max_iter    Maximum reweighted solves for each stage.
   * @param[in] tol         Infinity-norm stopping tolerance for each stage.
   */
  HuberTukeyPSpline(Tcalc lambda,
                    Tcalc delta,
                    Tcalc c,
                    std::size_t h,
                    bool auto_scale = false,
                    int max_iter = 40,
                    Tcalc tol = HuberPSpline<Tin, Tcalc, Tout>::default_tol());

  /**
   * @brief Fit a Huber-then-Tukey P-spline background.
   *
   * @param[in] x  Input series.
   *
   * @return Background estimate of the same length as `x`.
   */
  std::vector<Tout> fit(const std::vector<Tin>& x) const override;

 private:
  /**
   * @brief Resolve the Tukey cutoff for one input series.
   *
   * @param[in]  sigma  MAD noise scale when `auto_scale` is true.
   * @param[out] c      Cutoff used for the Tukey stage.
   */
  void resolve_c(Tcalc sigma, Tcalc& c) const;

  Tcalc m_c;
  mutable std::vector<Tcalc> m_bh;
};

}  // namespace irls
}  // namespace sv

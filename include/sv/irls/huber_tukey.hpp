#pragma once

#include <sv/irls/huber.hpp>

namespace sv {
namespace irls {

/**
 * @brief Huber IRLS followed by a Tukey biweight finish.
 *
 * @detail Huber's loss is convex, so IRLS reaches the unique minimiser
 * from the ordinary Whittaker start. Tukey's biweight is redescending
 * and non-convex: a wild start can stall. This subclass therefore runs
 * `Huber::fit_calc` to convergence and then continues IRLS with Tukey
 * weights, warm-started from that Huber background.
 *
 * Tukey weights that would be exactly zero are raised to a tiny floor
 * (10⁻¹² in double, 10⁻⁶ in float) so the pentadiagonal system stays
 * positive definite.
 *
 * The same explicit instantiations as `Huber` are provided.
 *
 * @tparam Tin    Input sample type.
 * @tparam Tcalc  Internal calculation type; must be floating-point.
 * @tparam Tout   Output sample type.
 */
template <typename Tin, typename Tcalc = Tin, typename Tout = Tin>
class HuberTukey : public Huber<Tin, Tcalc, Tout> {
 public:
  /**
   * @brief Construct a Huber-then-Tukey smoother.
   *
   * @detail Huber settings are forwarded to the base constructor. When
   * `auto_scale` is true, both `delta` and `c` are ignored: each `fit()`
   * estimates σ̂ from the input and sets δ = 1.345 σ̂ and c = 4.685 σ̂.
   *
   * @param[in] lambda      Whittaker stiffness λ. Must be non-negative.
   * @param[in] delta       Huber threshold δ > 0. Ignored if `auto_scale`
   *                        is true.
   * @param[in] c           Tukey cutoff c > 0. Ignored if `auto_scale`
   *                        is true.
   * @param[in] auto_scale  If true, set δ and c from the MAD noise scale
   *                        of each input series.
   * @param[in] branchless  If true, use branchless Huber weights during
   *                        the Huber stage.
   * @param[in] max_iter    Maximum reweighted solves for each of the
   *                        Huber and Tukey stages.
   * @param[in] tol         Infinity-norm stopping tolerance for each
   *                        stage.
   */
  HuberTukey(Tcalc lambda,
             Tcalc delta,
             Tcalc c,
             bool auto_scale = false,
             bool branchless = false,
             int max_iter = 40,
             Tcalc tol = Huber<Tin, Tcalc, Tout>::default_tol());

  /**
   * @brief Fit a Huber-then-Tukey background to a 1D series.
   *
   * @detail Runs Huber IRLS to convergence, then Tukey IRLS from that
   * warm start, using the constructor settings.
   *
   * Example: on x = [1, 2, 13, 4] with λ = 10 and δ = 1, the Tukey
   * finish recovers the straight-line background [1, 2, 3, 4].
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
   * @detail Returns the constructor `c` unless `auto_scale` is set, in
   * which case c = 4.685 σ̂ using the MAD scale of `x`.
   *
   * @param[in]  sigma  MAD noise scale already computed for this fit
   *                    when `auto_scale` is true.
   * @param[out] c      Cutoff used for the Tukey stage.
   */
  void resolve_c(Tcalc sigma, Tcalc& c) const;

  Tcalc m_c;
};

}  // namespace irls
}  // namespace sv

#include <sv/irls/huber_tukey.hpp>

#include "sv/detail/robust.hpp"

#include <cstdint>

namespace sv {
namespace irls {

/**
 * @brief Construct a Huber-then-Tukey smoother.
 *
 * @param[in] lambda      Whittaker stiffness λ.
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
template <typename Tin, typename Tcalc, typename Tout>
HuberTukey<Tin, Tcalc, Tout>::HuberTukey(Tcalc lambda,
                                         Tcalc delta,
                                         Tcalc c,
                                         bool auto_scale,
                                         bool branchless,
                                         int max_iter,
                                         Tcalc tol)
    : Huber<Tin, Tcalc, Tout>(lambda, delta, auto_scale, branchless, max_iter,
                              tol),
      m_c(c) {}

/**
 * @brief Resolve the Tukey cutoff for one input series.
 *
 * @param[in]  sigma  MAD noise scale already computed for this fit
 *                    when `auto_scale` is true.
 * @param[out] c      Cutoff used for the Tukey stage.
 */
template <typename Tin, typename Tcalc, typename Tout>
void HuberTukey<Tin, Tcalc, Tout>::resolve_c(Tcalc sigma, Tcalc& c) const {
  if (!this->m_auto_scale) {
    c = m_c;
    return;
  }
  c = static_cast<Tcalc>(kTukeyC95) * sigma;
}

/**
 * @brief Fit a Huber-then-Tukey background to a 1D series.
 *
 * @param[in] x  Input series.
 *
 * @return Background estimate of the same length as `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
std::vector<Tout> HuberTukey<Tin, Tcalc, Tout>::fit(
    const std::vector<Tin>& x) const {
  std::vector<Tcalc> xc;
  std::vector<Tcalc> bh;
  std::vector<Tcalc> bt;
  std::vector<Tout> out;
  this->to_calc(x, xc);
  if (xc.empty()) {
    return out;
  }

  // Huber stage: convex IRLS from the ordinary Whittaker start.
  Tcalc delta = this->m_delta;
  Tcalc sigma = Tcalc(0);
  this->resolve_delta(xc, delta, sigma);
  detail::irls_huber(xc, this->m_lambda, delta, this->m_branchless,
                     this->m_max_iter, this->m_tol, bh);

  // Tukey finish, warm-started from the converged Huber background.
  Tcalc c = m_c;
  resolve_c(sigma, c);
  detail::irls_tukey(xc, this->m_lambda, c, bh, this->m_max_iter, this->m_tol, bt);

  this->to_out(bt, out);
  return out;
}

template class HuberTukey<float, float, float>;
template class HuberTukey<double, double, double>;
template class HuberTukey<float, double, double>;
template class HuberTukey<double, float, float>;
template class HuberTukey<std::int16_t, float, float>;
template class HuberTukey<std::int16_t, double, double>;
template class HuberTukey<std::uint16_t, float, float>;
template class HuberTukey<std::uint16_t, double, double>;
template class HuberTukey<std::int32_t, float, float>;
template class HuberTukey<std::int32_t, double, double>;

}  // namespace irls
}  // namespace sv

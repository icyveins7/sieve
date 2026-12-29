#include <sv/irls/huber_tukey_pspline.hpp>

#include "sv/detail/pspline_irls.hpp"
#include "sv/detail/robust.hpp"

#include <cstdint>

namespace sv {
namespace irls {

/**
 * @brief Construct a Huber-then-Tukey P-spline smoother.
 *
 * @param[in] lambda      Sample-unit stiffness λ.
 * @param[in] delta       Huber threshold δ > 0.
 * @param[in] c           Tukey cutoff c > 0.
 * @param[in] h           Knot spacing in samples. Must be a positive integer.
 * @param[in] auto_scale  If true, set δ and c from the MAD scale.
 * @param[in] max_iter    Maximum reweighted solves for each stage.
 * @param[in] tol         Infinity-norm stopping tolerance for each stage.
 */
template <typename Tin, typename Tcalc, typename Tout>
HuberTukeyPSpline<Tin, Tcalc, Tout>::HuberTukeyPSpline(Tcalc lambda,
                                                       Tcalc delta,
                                                       Tcalc c,
                                                       std::size_t h,
                                                       bool auto_scale,
                                                       int max_iter,
                                                       Tcalc tol)
    : HuberPSpline<Tin, Tcalc, Tout>(lambda, delta, h, auto_scale, max_iter,
                                     tol),
      m_c(c) {}

/**
 * @brief Resolve the Tukey cutoff for one input series.
 *
 * @param[in]  sigma  MAD noise scale when `auto_scale` is true.
 * @param[out] c      Cutoff used for the Tukey stage.
 */
template <typename Tin, typename Tcalc, typename Tout>
void HuberTukeyPSpline<Tin, Tcalc, Tout>::resolve_c(Tcalc sigma,
                                                    Tcalc& c) const {
  if (!this->m_auto_scale) {
    c = m_c;
    return;
  }
  c = static_cast<Tcalc>(kTukeyC95) * sigma;
}

/**
 * @brief Fit a Huber-then-Tukey P-spline background.
 *
 * @param[in] x  Input series.
 *
 * @return Background estimate of the same length as `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
std::vector<Tout> HuberTukeyPSpline<Tin, Tcalc, Tout>::fit(
    const std::vector<Tin>& x) const {
  std::vector<Tcalc> xc;
  std::vector<Tcalc> bh;
  std::vector<Tcalc> bt;
  std::vector<Tcalc> theta;
  std::vector<Tout> out;
  this->to_calc(x, xc);
  if (xc.empty()) {
    return out;
  }

  Tcalc delta = this->m_delta;
  Tcalc sigma = Tcalc(0);
  this->resolve_delta(xc, delta, sigma);

  // One set of phase tables for the ordinary start, Huber loop, and Tukey finish.
  detail::PsplineBuffers<Tcalc> ws;
  detail::prepare_pspline_buffers(xc.size(), this->m_h, ws);
  detail::irls_huber_pspline(xc, this->m_lambda, this->m_h, delta,
                             this->m_max_iter, this->m_tol, ws, theta, bh);

  Tcalc c = m_c;
  resolve_c(sigma, c);
  detail::irls_tukey_pspline(xc, this->m_lambda, this->m_h, c, bh,
                             this->m_max_iter, this->m_tol, ws, theta, bt);
  this->to_out(bt, out);
  return out;
}

template class HuberTukeyPSpline<float, float, float>;
template class HuberTukeyPSpline<double, double, double>;
template class HuberTukeyPSpline<float, double, double>;
template class HuberTukeyPSpline<double, float, float>;
template class HuberTukeyPSpline<std::int16_t, float, float>;
template class HuberTukeyPSpline<std::int16_t, double, double>;
template class HuberTukeyPSpline<std::uint16_t, float, float>;
template class HuberTukeyPSpline<std::uint16_t, double, double>;
template class HuberTukeyPSpline<std::int32_t, float, float>;
template class HuberTukeyPSpline<std::int32_t, double, double>;

}  // namespace irls
}  // namespace sv

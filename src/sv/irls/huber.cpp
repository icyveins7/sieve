#include <sv/irls/huber.hpp>

#include "sv/detail/robust.hpp"

#include <cstdint>
#include <stdexcept>

namespace sv {
namespace irls {

/**
 * @brief Construct a Huber smoother with fixed algorithm settings.
 *
 * @param[in] lambda      Whittaker stiffness λ.
 * @param[in] delta       Huber threshold δ > 0. Ignored if `auto_scale`
 *                        is true.
 * @param[in] auto_scale  If true, set δ from the MAD noise scale of
 *                        each input series.
 * @param[in] branchless  If true, use branchless Huber weights.
 * @param[in] max_iter    Maximum number of reweighted solves after the
 *                        ordinary Whittaker start.
 * @param[in] tol         Stop when the infinity-norm change in b is
 *                        below this value.
 */
template <typename Tin, typename Tcalc, typename Tout>
Huber<Tin, Tcalc, Tout>::Huber(Tcalc lambda,
                               Tcalc delta,
                               bool auto_scale,
                               bool branchless,
                               int max_iter,
                               Tcalc tol)
    : m_lambda(lambda),
      m_delta(delta),
      m_auto_scale(auto_scale),
      m_branchless(branchless),
      m_max_iter(max_iter),
      m_tol(tol) {}

/**
 * @brief Convert an input series to the calculation type.
 *
 * @param[in]  x    Input series.
 * @param[out] out  Converted samples, length matching `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
void Huber<Tin, Tcalc, Tout>::to_calc(const std::vector<Tin>& x,
                                      std::vector<Tcalc>& out) const {
  out.resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] = static_cast<Tcalc>(x[i]);
  }
}

/**
 * @brief Convert a calculation-type background to the output type.
 *
 * @param[in]  b    Background in `Tcalc`.
 * @param[out] out  Background in `Tout`.
 */
template <typename Tin, typename Tcalc, typename Tout>
void Huber<Tin, Tcalc, Tout>::to_out(const std::vector<Tcalc>& b,
                                     std::vector<Tout>& out) const {
  out.resize(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    out[i] = static_cast<Tout>(b[i]);
  }
}

/**
 * @brief Resolve the Huber threshold for one input series.
 *
 * @param[in]  x      Input series in the calculation type.
 * @param[out] delta  Threshold used for this fit.
 * @param[out] sigma  MAD noise scale when `auto_scale` is true;
 *                    otherwise left unchanged.
 */
template <typename Tin, typename Tcalc, typename Tout>
void Huber<Tin, Tcalc, Tout>::resolve_delta(const std::vector<Tcalc>& x,
                                            Tcalc& delta,
                                            Tcalc& sigma) const {
  if (!m_auto_scale) {
    delta = m_delta;
    return;
  }
  if (x.size() < 2) {
    throw std::invalid_argument(
        "sv::irls::Huber: auto_scale needs at least two samples");
  }
  sigma = detail::mad_sigma(x);
  delta = static_cast<Tcalc>(kHuberK95) * sigma;
}

/**
 * @brief Run Huber IRLS in the calculation type.
 *
 * @param[in]  x  Input series in the calculation type.
 * @param[out] b  Huber background in the calculation type.
 */
template <typename Tin, typename Tcalc, typename Tout>
void Huber<Tin, Tcalc, Tout>::fit_calc(const std::vector<Tcalc>& x,
                                       std::vector<Tcalc>& b) const {
  if (x.empty()) {
    b.clear();
    return;
  }
  Tcalc delta = m_delta;
  Tcalc sigma = Tcalc(0);
  resolve_delta(x, delta, sigma);
  detail::irls_huber(x, m_lambda, delta, m_branchless, m_max_iter, m_tol, b);
}

/**
 * @brief Fit a Huber background to a 1D series.
 *
 * @param[in] x  Input series.
 *
 * @return Background estimate of the same length as `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
std::vector<Tout> Huber<Tin, Tcalc, Tout>::fit(const std::vector<Tin>& x) const {
  std::vector<Tcalc> xc;
  std::vector<Tcalc> bc;
  std::vector<Tout> out;
  to_calc(x, xc);
  fit_calc(xc, bc);
  to_out(bc, out);
  return out;
}

// Explicit instantiations. Tcalc is always floating-point; integer Tin
// covers common ADC sample types with float or double arithmetic.
template class Huber<float, float, float>;
template class Huber<double, double, double>;
template class Huber<float, double, double>;
template class Huber<double, float, float>;
template class Huber<std::int16_t, float, float>;
template class Huber<std::int16_t, double, double>;
template class Huber<std::uint16_t, float, float>;
template class Huber<std::uint16_t, double, double>;
template class Huber<std::int32_t, float, float>;
template class Huber<std::int32_t, double, double>;

}  // namespace irls
}  // namespace sv

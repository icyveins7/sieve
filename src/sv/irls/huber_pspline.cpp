#include <sv/irls/huber_pspline.hpp>

#include "sv/detail/pspline_irls.hpp"
#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sv {
namespace irls {

/**
 * @brief Construct a Huber P-spline smoother.
 *
 * @param[in] lambda      Sample-unit stiffness λ.
 * @param[in] delta       Huber threshold δ > 0.
 * @param[in] h           Knot spacing in samples. Must be a positive integer.
 * @param[in] auto_scale  If true, set δ from the MAD noise scale.
 * @param[in] max_iter    Maximum reweighted solves after the ordinary start.
 * @param[in] tol         Infinity-norm stopping tolerance on b.
 */
template <typename Tin, typename Tcalc, typename Tout>
HuberPSpline<Tin, Tcalc, Tout>::HuberPSpline(Tcalc lambda,
                                             Tcalc delta,
                                             std::size_t h,
                                             bool auto_scale,
                                             int max_iter,
                                             Tcalc tol)
    : m_lambda(lambda),
      m_delta(delta),
      m_h(h),
      m_auto_scale(auto_scale),
      m_max_iter(max_iter),
      m_tol(tol) {
  // Precompute the h-dependent B-spline phase tables once per instance.
  detail::prepare_pspline_phase(m_h, m_ws);
}

/**
 * @brief Convert an input series to the calculation type.
 *
 * @param[in]  x    Input series.
 * @param[out] out  Converted samples, length matching `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
void HuberPSpline<Tin, Tcalc, Tout>::to_calc(const std::vector<Tin>& x,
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
void HuberPSpline<Tin, Tcalc, Tout>::to_out(const std::vector<Tcalc>& b,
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
 * @param[out] sigma  MAD noise scale when `auto_scale` is true.
 */
template <typename Tin, typename Tcalc, typename Tout>
void HuberPSpline<Tin, Tcalc, Tout>::resolve_delta(const std::vector<Tcalc>& x,
                                                   Tcalc& delta,
                                                   Tcalc& sigma) const {
  if (!m_auto_scale) {
    delta = m_delta;
    return;
  }
  if (x.size() < 2) {
    throw std::invalid_argument(
        "sv::irls::HuberPSpline: auto_scale needs at least two samples");
  }
  sigma = detail::mad_sigma(x);
  delta = static_cast<Tcalc>(kHuberK95) * sigma;
}

/**
 * @brief Run Huber P-spline IRLS in the calculation type.
 *
 * @param[in]  x      Input series in the calculation type.
 * @param[out] b      Huber background in the calculation type.
 * @param[out] theta  Converged B-spline coefficients.
 */
template <typename Tin, typename Tcalc, typename Tout>
void HuberPSpline<Tin, Tcalc, Tout>::fit_calc(const std::vector<Tcalc>& x,
                                              std::vector<Tcalc>& b,
                                              std::vector<Tcalc>& theta) const {
  if (x.empty()) {
    b.clear();
    theta.clear();
    return;
  }
  Tcalc delta = m_delta;
  Tcalc sigma = Tcalc(0);
  resolve_delta(x, delta, sigma);
  detail::prepare_pspline_buffers(x.size(), m_h, m_ws);
  detail::irls_huber_pspline(x, m_lambda, m_h, delta, m_max_iter, m_tol, m_ws,
                             theta, b);
}

/**
 * @brief Fit a Huber P-spline background to a 1D series.
 *
 * @param[in] x  Input series.
 *
 * @return Background estimate of the same length as `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
std::vector<Tout> HuberPSpline<Tin, Tcalc, Tout>::fit(
    const std::vector<Tin>& x) const {
  std::vector<Tout> out;
  to_calc(x, m_xc);
  fit_calc(m_xc, m_bc, m_theta);
  to_out(m_bc, out);
  return out;
}

/**
 * @brief Fit a Huber P-spline background in padded chunks.
 *
 * @param[in] x           Input series.
 * @param[in] chunk_size  Maximum interior samples per chunk. Must be > 0.
 * @param[in] pad         Overlap samples added to each side of a chunk.
 *
 * @return Stitched background estimate of the same length as `x`.
 */
template <typename Tin, typename Tcalc, typename Tout>
std::vector<Tout> HuberPSpline<Tin, Tcalc, Tout>::fit_chunked(
    const std::vector<Tin>& x,
    std::size_t chunk_size,
    std::size_t pad) const {
  if (chunk_size == 0) {
    throw std::invalid_argument(
        "sv::irls::HuberPSpline::fit_chunked: chunk_size must be positive");
  }
  const std::size_t n = x.size();
  if (n <= chunk_size) {
    return fit(x);
  }

  std::vector<Tout> out(n);
  for (std::size_t start = 0; start < n; start += chunk_size) {
    const std::size_t stop = std::min(n, start + chunk_size);
    const std::size_t lo = (start > pad) ? (start - pad) : 0;
    const std::size_t hi = std::min(n, stop + pad);
    const std::size_t len = hi - lo;

    // Convert only the current padded window into m_xc and stitch the interior.
    m_xc.resize(len);
    for (std::size_t i = 0; i < len; ++i) {
      m_xc[i] = static_cast<Tcalc>(x[lo + i]);
    }
    fit_calc(m_xc, m_bc, m_theta);
    const std::size_t offset = start - lo;
    const std::size_t count = stop - start;
    for (std::size_t i = 0; i < count; ++i) {
      out[start + i] = static_cast<Tout>(m_bc[offset + i]);
    }
  }
  return out;
}

template class HuberPSpline<float, float, float>;
template class HuberPSpline<double, double, double>;
template class HuberPSpline<float, double, double>;
template class HuberPSpline<double, float, float>;
template class HuberPSpline<std::int16_t, float, float>;
template class HuberPSpline<std::int16_t, double, double>;
template class HuberPSpline<std::uint16_t, float, float>;
template class HuberPSpline<std::uint16_t, double, double>;
template class HuberPSpline<std::int32_t, float, float>;
template class HuberPSpline<std::int32_t, double, double>;

}  // namespace irls
}  // namespace sv

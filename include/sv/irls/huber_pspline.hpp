#pragma once

#include <sv/detail/pspline_buffers.hpp>
#include <sv/irls/constants.hpp>

#include <cstddef>
#include <type_traits>
#include <vector>

namespace sv {
namespace irls {

/**
 * @brief Huber IRLS robust smoother on a uniform cubic P-spline.
 *
 * @detail The background is b = B θ on a cubic B-spline basis with knot
 * spacing h. Each iteration solves (Bᵀ W B + λ_knot D₂ᵀ D₂) θ = Bᵀ W x
 * with λ_knot = λ / h³, so λ keeps the same sample-unit meaning as in
 * `Huber`. The fit starts from W = I and stops when the infinity-norm
 * change in b is below `tol`, or after `max_iter` reweighted solves.
 *
 * The same explicit instantiations as `Huber` are provided.
 *
 * @tparam Tin    Input sample type.
 * @tparam Tcalc  Internal calculation type; must be floating-point.
 * @tparam Tout   Output sample type.
 */
template <typename Tin, typename Tcalc = Tin, typename Tout = Tin>
class HuberPSpline {
  static_assert(std::is_floating_point_v<Tcalc>,
                "sv::irls::HuberPSpline: Tcalc must be a floating-point type");

 public:
  /**
   * @brief Default IRLS stopping tolerance for `Tcalc`.
   *
   * @detail 10⁻¹² when `Tcalc` is double (or wider), 10⁻⁶ when `Tcalc`
   * is float. When `Tcalc` is `float`, center large-DC inputs around a
   * baseline such as median(x) before `fit()` and consider passing a
   * looser `tol` (e.g. `1e-3f`) above single-precision ULP noise.
   *
   * @return Positive infinity-norm tolerance.
   */
  static constexpr Tcalc default_tol() noexcept {
    return sizeof(Tcalc) <= sizeof(float) ? Tcalc(1e-6) : Tcalc(1e-12);
  }

  /**
   * @brief Construct a Huber P-spline smoother.
   *
   * @detail When `auto_scale` is true, `delta` is ignored and each
   * `fit()` sets δ = 1.345 σ̂ from the MAD of first differences.
   *
   * @param[in] lambda      Sample-unit stiffness λ. Must be non-negative.
   * @param[in] delta       Huber threshold δ > 0. Ignored if `auto_scale`.
   * @param[in] h           Knot spacing in samples. Must be a positive integer.
   * @param[in] auto_scale  If true, set δ from the MAD noise scale.
   * @param[in] max_iter    Maximum reweighted solves after the ordinary start.
   * @param[in] tol         Infinity-norm stopping tolerance on b.
   */
  HuberPSpline(Tcalc lambda,
               Tcalc delta,
               std::size_t h,
               bool auto_scale = false,
               int max_iter = 40,
               Tcalc tol = default_tol());

  /**
   * @brief Destroy the smoother.
   *
   * @detail Virtual so a Tukey subclass can be deleted through this type.
   */
  virtual ~HuberPSpline() = default;

  /**
   * @brief Fit a Huber P-spline background to a 1D series.
   *
   * @detail Each instance reuses internal phase tables and scratch
   * buffers across calls, so concurrent `fit()` calls must not share the
   * same `HuberPSpline` object.
   *
   * Because D₂ annihilates constants, subtracting a constant baseline c
   * (such as median(x)) before `fit()` and adding c back afterward is
   * mathematically invariant and preserves float32 precision on inputs
   * with a large DC offset.
   *
   * @param[in] x  Input series.
   *
   * @return Background estimate of the same length as `x`.
   */
  virtual std::vector<Tout> fit(const std::vector<Tin>& x) const;

  /**
   * @brief Fit a Huber P-spline background in padded chunks.
   *
   * @detail Splits `x` into contiguous output chunks of at most
   * `chunk_size` samples, extends each chunk by up to `pad` context
   * samples on each side, runs the P-spline fit on each padded window,
   * and stitches the interior slices. Quiet chunks can exit IRLS early
   * instead of waiting on distant outliers, while `pad >= 3 * L_c` keeps
   * chunk-seam differences near `tol`.
   *
   * When `auto_scale` is true, each padded chunk estimates its own δ
   * from its local MAD scale. Like `fit()`, concurrent calls must not
   * share the same `HuberPSpline` instance.
   *
   * @param[in] x           Input series.
   * @param[in] chunk_size  Maximum interior samples per chunk. Must be > 0.
   * @param[in] pad         Overlap samples added to each side of a chunk.
   *
   * @return Stitched background estimate of the same length as `x`.
   */
  std::vector<Tout> fit_chunked(const std::vector<Tin>& x,
                                std::size_t chunk_size,
                                std::size_t pad) const;

 protected:
  /**
   * @brief Convert an input series to the calculation type.
   *
   * @param[in]  x    Input series.
   * @param[out] out  Converted samples.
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
   * @param[in]  x      Input series in the calculation type.
   * @param[out] delta  Threshold used for this fit.
   * @param[out] sigma  MAD noise scale when `auto_scale` is true.
   */
  void resolve_delta(const std::vector<Tcalc>& x,
                     Tcalc& delta,
                     Tcalc& sigma) const;

  /**
   * @brief Run Huber P-spline IRLS in the calculation type.
   *
   * @param[in]  x      Input series in the calculation type.
   * @param[out] b      Huber background.
   * @param[out] theta  Converged coefficients.
   */
  void fit_calc(const std::vector<Tcalc>& x,
                std::vector<Tcalc>& b,
                std::vector<Tcalc>& theta) const;

  Tcalc m_lambda;
  Tcalc m_delta;
  std::size_t m_h;
  bool m_auto_scale;
  int m_max_iter;
  Tcalc m_tol;

  // Instance-owned phase tables and scratch buffers reused across fit() calls.
  mutable detail::PsplineBuffers<Tcalc> m_ws;
  mutable std::vector<Tcalc> m_xc;
  mutable std::vector<Tcalc> m_bc;
  mutable std::vector<Tcalc> m_theta;
};

}  // namespace irls
}  // namespace sv

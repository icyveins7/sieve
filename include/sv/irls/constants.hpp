#pragma once

namespace sv {
namespace irls {

/**
 * @brief Φ⁻¹(0.75), the Gaussian MAD-to-σ conversion constant.
 *
 * @detail Used by the first-difference MAD estimator
 * σ̂ = median(|Δx|) / (kMadNorm √2).
 */
inline constexpr double kMadNorm = 0.6744897501960817;

/**
 * @brief Huber 95%-efficiency threshold multiplier.
 *
 * @detail When thresholds are auto-scaled, δ = kHuberK95 σ̂.
 */
inline constexpr double kHuberK95 = 1.345;

/**
 * @brief Tukey biweight 95%-efficiency cutoff multiplier.
 *
 * @detail When thresholds are auto-scaled, c = kTukeyC95 σ̂.
 */
inline constexpr double kTukeyC95 = 4.685;

}  // namespace irls
}  // namespace sv

#pragma once

#include <cmath>
#include <type_traits>

namespace sv {
namespace irls {

/**
 * @brief π used by the cutoff–stiffness conversion.
 */
inline constexpr double kPi = 3.141592653589793;

/**
 * @brief Whittaker stiffness λ from a half-power cutoff wavelength.
 *
 * @detail The ordinary second-difference Whittaker smoother has frequency
 * response 1 / (1 + λ (2 sin(ω/2))⁴) at angular frequency ω. The
 * half-power cutoff is the wavelength L_c (in samples) where
 * λ (2 sin(π / L_c))⁴ ≈ 1. For L_c ≫ 1, sin(π / L_c) ≈ π / L_c, so
 * λ ≈ (L_c / (2π))⁴. This function returns that long-wavelength
 * approximation.
 *
 * @tparam T  Floating-point wavelength and stiffness type.
 *
 * @param[in] lc  Cutoff wavelength L_c in samples. Must be positive.
 *
 * @return Approximate stiffness λ in sample units.
 */
template <typename T>
constexpr T lambda_from_cutoff(T lc) {
  static_assert(std::is_floating_point_v<T>,
                "sv::irls::lambda_from_cutoff: T must be floating-point");
  const T u = lc / (T(2) * static_cast<T>(kPi));
  const T u2 = u * u;
  return u2 * u2;
}

/**
 * @brief Half-power cutoff wavelength from Whittaker stiffness λ.
 *
 * @detail Inverse of the long-wavelength approximation
 * λ ≈ (L_c / (2π))⁴, so L_c ≈ 2π λ^{1/4}. The exact half-power
 * relation is λ (2 sin(π / L_c))⁴ ≈ 1; this inverse uses the same
 * L_c ≫ 1 approximation as `lambda_from_cutoff`.
 *
 * @tparam T  Floating-point stiffness and wavelength type.
 *
 * @param[in] lambda  Whittaker stiffness λ in sample units. Must be
 *                    non-negative.
 *
 * @return Approximate cutoff wavelength L_c in samples.
 */
template <typename T>
T cutoff_from_lambda(T lambda) {
  static_assert(std::is_floating_point_v<T>,
                "sv::irls::cutoff_from_lambda: T must be floating-point");
  return T(2) * static_cast<T>(kPi) * std::pow(lambda, T(0.25));
}

}  // namespace irls
}  // namespace sv

#include <sv/irls/huber.hpp>
#include <sv/irls/huber_pspline.hpp>
#include <sv/irls/huber_tukey.hpp>
#include <sv/irls/huber_tukey_pspline.hpp>

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

/**
 * @brief Print a named series on one line.
 *
 * @param[in] name  Label written before the samples.
 * @param[in] v     Series to print.
 */
void print_series(const char* name, const std::vector<double>& v) {
  std::cout << name;
  for (const double x : v) {
    std::cout << ' ' << x;
  }
  std::cout << '\n';
}

}  // namespace

/**
 * @brief Fit a length-4 ramp with a spike using the Whittaker and P-spline smoothers.
 *
 * @detail The observations x = [1, 2, 13, 4] are the linear ramp
 * [1, 2, 3, 4] plus a spike of +10 at index 2. The ordinary second-
 * difference Whittaker smoother uses stiffness λ = 10. Huber IRLS uses
 * threshold δ = 1. The Tukey finish uses the matching 95%-efficiency
 * ratio c = (4.685 / 1.345) δ, so a residual larger than c is ignored.
 *
 * @return 0 on success.
 */
int main() {
  const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
  const double lambda = 10.0;
  const double delta = 1.0;
  const double c = (sv::irls::kTukeyC95 / sv::irls::kHuberK95) * delta;

  const std::size_t h = 1;
  const sv::irls::Huber<double> huber(lambda, delta);
  const sv::irls::HuberTukey<double> huber_tukey(lambda, delta, c);
  const sv::irls::HuberPSpline<double> huber_ps(lambda, delta, h);
  const sv::irls::HuberTukeyPSpline<double> tukey_ps(lambda, delta, c, h);

  const std::vector<double> b_huber = huber.fit(x);
  const std::vector<double> b_tukey = huber_tukey.fit(x);
  const std::vector<double> b_huber_ps = huber_ps.fit(x);
  const std::vector<double> b_tukey_ps = tukey_ps.fit(x);

  std::cout << std::setprecision(6) << std::fixed;
  print_series("x               ", x);
  print_series("Huber           ", b_huber);
  print_series("HuberTukey      ", b_tukey);
  print_series("HuberPSpline    ", b_huber_ps);
  print_series("HuberTukeyPSpline", b_tukey_ps);
  return 0;
}

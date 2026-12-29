#include "sv/detail/robust.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Generic banded Cholesky solve used as a reference.
 *
 * @param[in]  ab      Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Factor workspace, length (KD+1) N.
 * @param[out] y       Forward-substitution workspace, length N.
 */
template <typename T, int KD>
void cholesky_band_solve_generic(const std::vector<T>& ab,
                                 const std::vector<T>& rhs,
                                 std::vector<T>& x,
                                 std::vector<T>& factor,
                                 std::vector<T>& y) {
  const std::size_t n = rhs.size();
  if (n == 0) {
    x.clear();
    return;
  }

  const std::size_t ld = static_cast<std::size_t>(KD + 1);
  const std::size_t kd = static_cast<std::size_t>(KD);
  // Lower factor: column j stores L[j,j] on row 0 and L[j+d,j] on row d.
  factor.assign(ld * n, T(0));
  std::vector<T>& lf = factor;

  for (std::size_t j = 0; j < n; ++j) {
    T s = ab[kd + j * ld];
    const std::size_t k0 = (j > kd) ? (j - kd) : 0;
    for (std::size_t k = k0; k < j; ++k) {
      const T ljk = lf[(j - k) + k * ld];
      s -= ljk * ljk;
    }
    if (!(s > T(0))) {
      throw std::runtime_error("banded Cholesky failed: non-positive pivot");
    }
    const T ljj = std::sqrt(s);
    lf[j * ld] = ljj;

    const std::size_t i_max = std::min(n - 1, j + kd);
    for (std::size_t i = j + 1; i <= i_max; ++i) {
      T t = ab[kd + j - i + i * ld];
      const std::size_t k_start = (i > kd) ? (i - kd) : 0;
      for (std::size_t k = k_start; k < j; ++k) {
        t -= lf[(i - k) + k * ld] * lf[(j - k) + k * ld];
      }
      lf[(i - j) + j * ld] = t / ljj;
    }
  }

  y.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    T s = rhs[i];
    const std::size_t k0 = (i > kd) ? (i - kd) : 0;
    for (std::size_t k = k0; k < i; ++k) {
      s -= lf[(i - k) + k * ld] * y[k];
    }
    y[i] = s / lf[i * ld];
  }

  x.resize(n);
  for (std::size_t i = n; i-- > 0;) {
    T s = y[i];
    const std::size_t i_max = std::min(n - 1, i + kd);
    for (std::size_t k = i + 1; k <= i_max; ++k) {
      s -= lf[(k - i) + i * ld] * x[k];
    }
    x[i] = s / lf[i * ld];
  }
}


template void cholesky_band_solve_generic<float, 3>(const std::vector<float>&,
                                                    const std::vector<float>&,
                                                    std::vector<float>&,
                                                    std::vector<float>&,
                                                    std::vector<float>&);
template void cholesky_band_solve_generic<double, 3>(const std::vector<double>&,
                                                     const std::vector<double>&,
                                                     std::vector<double>&,
                                                     std::vector<double>&,
                                                     std::vector<double>&);

}  // namespace detail
}  // namespace sv

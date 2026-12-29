#include "sv/detail/robust.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace sv {
namespace detail {

/**
 * @brief Solve a symmetric positive-definite pentadiagonal system.
 *
 * @param[in]  diag  Main diagonal of A, length N.
 * @param[in]  od1   First superdiagonal of A, length N−1.
 * @param[in]  od2   Second superdiagonal of A, length N−2.
 * @param[in]  rhs   Right-hand side, length N.
 * @param[out] x     Solution of A x = rhs, length N. May alias `rhs`.
 */
template <typename T>
void cholesky_pent_solve(const std::vector<T>& diag,
                         const std::vector<T>& od1,
                         const std::vector<T>& od2,
                         const std::vector<T>& rhs,
                         std::vector<T>& x) {
  const std::size_t n = diag.size();
  std::vector<T> l0(n);
  std::vector<T> l1(n > 0 ? n - 1 : 0);
  std::vector<T> l2(n > 1 ? n - 2 : 0);

  // Factor A = L L^T. L has the main diagonal and two subdiagonals.
  for (std::size_t i = 0; i < n; ++i) {
    T s = diag[i];
    if (i >= 1) {
      s -= l1[i - 1] * l1[i - 1];
    }
    if (i >= 2) {
      s -= l2[i - 2] * l2[i - 2];
    }
    if (!(s > T(0))) {
      throw std::runtime_error("pentadiagonal Cholesky failed: non-positive pivot");
    }
    l0[i] = std::sqrt(s);
    if (i + 1 < n) {
      T t = od1[i];
      if (i >= 1) {
        t -= l1[i - 1] * l2[i - 1];
      }
      l1[i] = t / l0[i];
    }
    if (i + 2 < n) {
      l2[i] = od2[i] / l0[i];
    }
  }

  // Forward substitution L y = rhs, then back substitution L^T x = y.
  std::vector<T> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    T s = rhs[i];
    if (i >= 1) {
      s -= l1[i - 1] * y[i - 1];
    }
    if (i >= 2) {
      s -= l2[i - 2] * y[i - 2];
    }
    y[i] = s / l0[i];
  }

  x.resize(n);
  for (std::size_t i = n; i-- > 0;) {
    T s = y[i];
    if (i + 1 < n) {
      s -= l1[i] * x[i + 1];
    }
    if (i + 2 < n) {
      s -= l2[i] * x[i + 2];
    }
    x[i] = s / l0[i];
  }
}

template void cholesky_pent_solve<float>(const std::vector<float>&,
                                         const std::vector<float>&,
                                         const std::vector<float>&,
                                         const std::vector<float>&,
                                         std::vector<float>&);
template void cholesky_pent_solve<double>(const std::vector<double>&,
                                          const std::vector<double>&,
                                          const std::vector<double>&,
                                          const std::vector<double>&,
                                          std::vector<double>&);

}  // namespace detail
}  // namespace sv

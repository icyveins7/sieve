#include "sv/detail/robust.hpp"

#include <stdexcept>
#include <vector>

extern "C" {
/**
 * @brief LAPACK single-precision band SPD solve.
 *
 * @param[in]     uplo  `'U'` stores the upper triangle.
 * @param[in]     n     Matrix order.
 * @param[in]     kd    Number of superdiagonals.
 * @param[in]     nrhs  Number of right-hand sides.
 * @param[in,out] ab    Band storage, overwritten by the factor.
 * @param[in]     ldab  Leading dimension of `ab`.
 * @param[in,out] b     Right-hand side, overwritten by the solution.
 * @param[in]     ldb   Leading dimension of `b`.
 * @param[out]    info  0 on success, negative for a bad argument, positive
 *                      if the matrix is not positive definite.
 */
void spbsv_(const char* uplo, const int* n, const int* kd, const int* nrhs,
            float* ab, const int* ldab, float* b, const int* ldb, int* info);

/**
 * @brief LAPACK double-precision band SPD solve.
 *
 * @param[in]     uplo  `'U'` stores the upper triangle.
 * @param[in]     n     Matrix order.
 * @param[in]     kd    Number of superdiagonals.
 * @param[in]     nrhs  Number of right-hand sides.
 * @param[in,out] ab    Band storage, overwritten by the factor.
 * @param[in]     ldab  Leading dimension of `ab`.
 * @param[in,out] b     Right-hand side, overwritten by the solution.
 * @param[in]     ldb   Leading dimension of `b`.
 * @param[out]    info  0 on success, negative for a bad argument, positive
 *                      if the matrix is not positive definite.
 */
void dpbsv_(const char* uplo, const int* n, const int* kd, const int* nrhs,
            double* ab, const int* ldab, double* b, const int* ldb, int* info);
}

namespace sv {
namespace detail {

/**
 * @brief Call the matching LAPACK band SPD solve.
 *
 * @param[in]     n     Matrix order.
 * @param[in]     kd    Number of superdiagonals.
 * @param[in,out] ab    Band storage.
 * @param[in]     ldab  Leading dimension of `ab`.
 * @param[in,out] b     Right-hand side and solution.
 * @param[out]    info  LAPACK status code.
 */
void lapack_pbsv(int n, int kd, float* ab, int ldab, float* b, int* info) {
  const char uplo = 'U';
  const int nrhs = 1;
  spbsv_(&uplo, &n, &kd, &nrhs, ab, &ldab, b, &n, info);
}

/**
 * @brief Call the matching LAPACK band SPD solve.
 *
 * @param[in]     n     Matrix order.
 * @param[in]     kd    Number of superdiagonals.
 * @param[in,out] ab    Band storage.
 * @param[in]     ldab  Leading dimension of `ab`.
 * @param[in,out] b     Right-hand side and solution.
 * @param[out]    info  LAPACK status code.
 */
void lapack_pbsv(int n, int kd, double* ab, int ldab, double* b, int* info) {
  const char uplo = 'U';
  const int nrhs = 1;
  dpbsv_(&uplo, &n, &kd, &nrhs, ab, &ldab, b, &n, info);
}

/**
 * @brief Solve a symmetric positive-definite pentadiagonal system.
 *
 * @detail Same computation as `scipy.linalg.solveh_banded` (`?pbsv`) with
 * `UPLO = 'U'`.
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
  const int n = static_cast<int>(diag.size());
  if (n == 0) {
    x.clear();
    return;
  }

  // Upper band storage, column-major, leading dimension 3: two
  // superdiagonals above the diagonal.
  const int kd = 2;
  const int ldab = 3;
  std::vector<T> ab(static_cast<std::size_t>(ldab * n), T(0));
  for (int j = 0; j < n; ++j) {
    ab[static_cast<std::size_t>(2 + j * ldab)] = diag[static_cast<std::size_t>(j)];
    if (j >= 1) {
      ab[static_cast<std::size_t>(1 + j * ldab)] = od1[static_cast<std::size_t>(j - 1)];
    }
    if (j >= 2) {
      ab[static_cast<std::size_t>(j * ldab)] = od2[static_cast<std::size_t>(j - 2)];
    }
  }

  x = rhs;
  int info = 0;
  lapack_pbsv(n, kd, ab.data(), ldab, x.data(), &info);
  if (info != 0) {
    throw std::runtime_error("pentadiagonal Cholesky failed: non-positive pivot");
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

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
 * @brief Banded SPD solve that reuses caller-owned factor workspace.
 *
 * @detail Same computation as `scipy.linalg.solveh_banded` (`?pbsv`) with
 * `UPLO = 'U'`. `?pbsv` overwrites its band and right-hand side, so both
 * are copied into `factor` and `x` first.
 *
 * @param[in]  ab      Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs     Right-hand side, length N.
 * @param[out] x       Solution of A x = rhs, length N.
 * @param[out] factor  Copy of `ab`, overwritten by the LAPACK factor.
 * @param[out] y       Copy of `rhs`. LAPACK writes the solution into `x`.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x,
                         std::vector<T>& factor,
                         std::vector<T>& y) {
  const int n = static_cast<int>(rhs.size());
  if (n == 0) {
    x.clear();
    return;
  }

  factor = ab;
  y = rhs;
  x = y;
  int info = 0;
  lapack_pbsv(n, KD, factor.data(), KD + 1, x.data(), &info);
  if (info != 0) {
    throw std::runtime_error("banded Cholesky failed: non-positive pivot");
  }
}

/**
 * @brief Solve a symmetric positive-definite banded system.
 *
 * @param[in]  ab   Upper band storage of A, length (KD+1) N.
 * @param[in]  rhs  Right-hand side, length N.
 * @param[out] x    Solution of A x = rhs, length N. May alias `rhs`.
 */
template <typename T, int KD>
void cholesky_band_solve(const std::vector<T>& ab,
                         const std::vector<T>& rhs,
                         std::vector<T>& x) {
  std::vector<T> factor;
  std::vector<T> y;
  cholesky_band_solve<T, KD>(ab, rhs, x, factor, y);
}

template void cholesky_band_solve<float, 2>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 2>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&);
template void cholesky_band_solve<float, 3>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 3>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&);

template void cholesky_band_solve<float, 2>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 2>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&);
template void cholesky_band_solve<float, 3>(const std::vector<float>&,
                                            const std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&,
                                            std::vector<float>&);
template void cholesky_band_solve<double, 3>(const std::vector<double>&,
                                             const std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&,
                                             std::vector<double>&);

}  // namespace detail
}  // namespace sv

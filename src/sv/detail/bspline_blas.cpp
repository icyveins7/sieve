#include "sv/detail/bspline.hpp"

#include <algorithm>

extern "C" {
/**
 * @brief Fortran BLAS single-precision general matrix-matrix product.
 *
 * @param[in]     transa  `'N'` or `'T'` for A.
 * @param[in]     transb  `'N'` or `'T'` for B.
 * @param[in]     m       Number of rows of op(A) and C.
 * @param[in]     n       Number of columns of op(B) and C.
 * @param[in]     k       Inner contraction dimension.
 * @param[in]     alpha   Scalar multiplier on op(A) op(B).
 * @param[in]     a       Matrix A in column-major order.
 * @param[in]     lda     Leading dimension of A.
 * @param[in]     b       Matrix B in column-major order.
 * @param[in]     ldb     Leading dimension of B.
 * @param[in]     beta    Scalar multiplier on C.
 * @param[in,out] c       Output matrix C in column-major order.
 * @param[in]     ldc     Leading dimension of C.
 */
void sgemm_(const char* transa, const char* transb, const int* m,
            const int* n, const int* k, const float* alpha, const float* a,
            const int* lda, const float* b, const int* ldb, const float* beta,
            float* c, const int* ldc);

/**
 * @brief Fortran BLAS double-precision general matrix-matrix product.
 *
 * @param[in]     transa  `'N'` or `'T'` for A.
 * @param[in]     transb  `'N'` or `'T'` for B.
 * @param[in]     m       Number of rows of op(A) and C.
 * @param[in]     n       Number of columns of op(B) and C.
 * @param[in]     k       Inner contraction dimension.
 * @param[in]     alpha   Scalar multiplier on op(A) op(B).
 * @param[in]     a       Matrix A in column-major order.
 * @param[in]     lda     Leading dimension of A.
 * @param[in]     b       Matrix B in column-major order.
 * @param[in]     ldb     Leading dimension of B.
 * @param[in]     beta    Scalar multiplier on C.
 * @param[in,out] c       Output matrix C in column-major order.
 * @param[in]     ldc     Leading dimension of C.
 */
void dgemm_(const char* transa, const char* transb, const int* m,
            const int* n, const int* k, const double* alpha, const double* a,
            const int* lda, const double* b, const int* ldb, const double* beta,
            double* c, const int* ldc);
}

namespace sv {
namespace detail {

/**
 * @brief Dispatch single-precision Fortran GEMM for op(A) * B.
 *
 * @param[in]  transa  `'N'` or `'T'` for A.
 * @param[in]  m       Rows of op(A) and C.
 * @param[in]  n       Columns of B and C.
 * @param[in]  k       Inner contraction dimension.
 * @param[in]  a       Matrix A.
 * @param[in]  lda     Leading dimension of A.
 * @param[in]  b       Matrix B.
 * @param[in]  ldb     Leading dimension of B.
 * @param[out] c       Output matrix C.
 * @param[in]  ldc     Leading dimension of C.
 */
static void blas_gemm(char transa, int m, int n, int k, const float* a,
                      int lda, const float* b, int ldb, float* c, int ldc) {
  const char transb = 'N';
  const float alpha = 1.0f;
  const float beta = 0.0f;
  sgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c,
         &ldc);
}

/**
 * @brief Dispatch double-precision Fortran GEMM for op(A) * B.
 *
 * @param[in]  transa  `'N'` or `'T'` for A.
 * @param[in]  m       Rows of op(A) and C.
 * @param[in]  n       Columns of B and C.
 * @param[in]  k       Inner contraction dimension.
 * @param[in]  a       Matrix A.
 * @param[in]  lda     Leading dimension of A.
 * @param[in]  b       Matrix B.
 * @param[in]  ldb     Leading dimension of B.
 * @param[out] c       Output matrix C.
 * @param[in]  ldc     Leading dimension of C.
 */
static void blas_gemm(char transa, int m, int n, int k, const double* a,
                      int lda, const double* b, int ldb, double* c, int ldc) {
  const char transb = 'N';
  const double alpha = 1.0;
  const double beta = 0.0;
  dgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c,
         &ldc);
}

/**
 * @brief Core BLAS GEMM assembly using caller-supplied scratch buffers.
 *
 * @tparam T  Floating-point calculation type.
 *
 * @param[in]     phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]     phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]     w        Sample weights, length N.
 * @param[in]     x        Observations, length N.
 * @param[in]     h        Positive integer knot spacing.
 * @param[in,out] g_buf    Scratch for interval Gram sums, length >= 10 * n_full.
 * @param[in,out] r_buf    Scratch for interval RHS sums, length >= 4 * n_full.
 * @param[in,out] wx_buf   Scratch for w * x over full intervals.
 * @param[out]    ab       Upper band storage, length 4 K.
 * @param[out]    rhs      Bᵀ W x, length K.
 */
template <typename T>
static void assemble_btwb_btwx_blas_impl(const std::vector<T>& phase_v,
                                         const std::vector<T>& phase_t,
                                         const std::vector<T>& w,
                                         const std::vector<T>& x,
                                         std::size_t h,
                                         std::vector<T>& g_buf,
                                         std::vector<T>& r_buf,
                                         std::vector<T>& wx_buf,
                                         std::vector<T>& ab,
                                         std::vector<T>& rhs) {
  const std::size_t n = w.size();
  const std::size_t n_coef = cubic_bspline_n_coef(n, h);
  if (ab.size() != 4 * n_coef) {
    ab.resize(4 * n_coef);
  }
  if (rhs.size() != n_coef) {
    rhs.resize(n_coef);
  }
  std::fill(ab.begin(), ab.end(), T(0));
  std::fill(rhs.begin(), rhs.end(), T(0));
  if (n == 0) {
    return;
  }

  const std::size_t n_full = n / h;
  if (n_full > 0) {
    const std::size_t n_full_samples = n_full * h;
    if (g_buf.size() < 10 * n_full) {
      g_buf.resize(10 * n_full);
    }
    if (r_buf.size() < 4 * n_full) {
      r_buf.resize(4 * n_full);
    }
    if (wx_buf.size() < n_full_samples) {
      wx_buf.resize(n_full_samples);
    }

    const T* __restrict__ wp = w.data();
    const T* __restrict__ xp = x.data();
    T* __restrict__ wxp = wx_buf.data();
    for (std::size_t i = 0; i < n_full_samples; ++i) {
      wxp[i] = wp[i] * xp[i];
    }

    // phase_t is C 10×h (Fortran h×10); transA='T' produces Fortran 10×n_full (C n_full×10).
    // phase_v is C 4×h  (Fortran h×4);  transA='T' produces Fortran 4×n_full  (C n_full×4).
    const int nf = static_cast<int>(n_full);
    const int hi = static_cast<int>(h);
    blas_gemm('T', 10, nf, hi, phase_t.data(), hi, wp, hi, g_buf.data(), 10);
    blas_gemm('T', 4, nf, hi, phase_v.data(), hi, wxp, hi, r_buf.data(), 4);

    T* __restrict__ abp = ab.data();
    T* __restrict__ rhsp = rhs.data();
    for (std::size_t j = 0; j < n_full; ++j) {
      const T* __restrict__ gj = g_buf.data() + 10 * j;
      const T* __restrict__ rj = r_buf.data() + 4 * j;
      if (j + 3 < n_coef) {
        T* __restrict__ c0 = abp + j * 4;
        c0[3] += gj[0];
        c0[6] += gj[1];
        c0[9] += gj[2];
        c0[12] += gj[3];
        c0[7] += gj[4];
        c0[10] += gj[5];
        c0[13] += gj[6];
        c0[11] += gj[7];
        c0[14] += gj[8];
        c0[15] += gj[9];

        rhsp[j] += rj[0];
        rhsp[j + 1] += rj[1];
        rhsp[j + 2] += rj[2];
        rhsp[j + 3] += rj[3];
      } else {
        scatter_interval_gram(j, gj, n_coef, ab);
        for (int a = 0; a < 4; ++a) {
          const std::size_t col = j + static_cast<std::size_t>(a);
          if (col < n_coef) {
            rhsp[col] += rj[a];
          }
        }
      }
    }
  }

  // Handle the partial trailing interval (if n is not a multiple of h).
  const std::size_t rem_start = n_full * h;
  if (rem_start < n) {
    const std::size_t count = n - rem_start;
    T g[10] = {};
    T r_acc[4] = {};
    for (std::size_t p = 0; p < count; ++p) {
      const T wi = w[rem_start + p];
      const T wx = wi * x[rem_start + p];
      for (std::size_t k = 0; k < 10; ++k) {
        g[k] += wi * phase_t[k * h + p];
      }
      for (std::size_t a = 0; a < 4; ++a) {
        r_acc[a] += wx * phase_v[a * h + p];
      }
    }
    scatter_interval_gram(n_full, g, n_coef, ab);
    for (std::size_t a = 0; a < 4; ++a) {
      const std::size_t col = n_full + a;
      if (col < n_coef) {
        rhs[col] += r_acc[a];
      }
    }
  }
}

/**
 * @brief Assemble Bᵀ W B and Bᵀ W x via BLAS GEMM using caller workspace.
 *
 * @param[in]     phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]     phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]     w        Sample weights, length N.
 * @param[in]     x        Observations, length N.
 * @param[in]     h        Positive integer knot spacing.
 * @param[in,out] ws       Workspace buffers reused across iterations.
 * @param[out]    ab       Upper band storage, length 4 K.
 * @param[out]    rhs      Bᵀ W x, length K.
 */
template <typename T>
void assemble_btwb_btwx(const std::vector<T>& phase_v,
                        const std::vector<T>& phase_t,
                        const std::vector<T>& w,
                        const std::vector<T>& x,
                        std::size_t h,
                        PsplineBuffers<T>& ws,
                        std::vector<T>& ab,
                        std::vector<T>& rhs) {
  assemble_btwb_btwx_blas_impl(phase_v, phase_t, w, x, h, ws.m_g_buf,
                               ws.m_r_buf, ws.m_wx_buf, ab, rhs);
}

/**
 * @brief Assemble Bᵀ W B and Bᵀ W x via BLAS GEMM (convenience overload).
 *
 * @param[in]  phase_v  Phase basis values, length 4 h (`a * h + p`).
 * @param[in]  phase_t  Phase products, length 10 h (`k * h + p`).
 * @param[in]  w        Sample weights, length N.
 * @param[in]  x        Observations, length N.
 * @param[in]  h        Positive integer knot spacing.
 * @param[out] ab       Upper band storage, length 4 K.
 * @param[out] rhs      Bᵀ W x, length K.
 */
template <typename T>
void assemble_btwb_btwx(const std::vector<T>& phase_v,
                        const std::vector<T>& phase_t,
                        const std::vector<T>& w,
                        const std::vector<T>& x,
                        std::size_t h,
                        std::vector<T>& ab,
                        std::vector<T>& rhs) {
  std::vector<T> g_buf;
  std::vector<T> r_buf;
  std::vector<T> wx_buf;
  assemble_btwb_btwx_blas_impl(phase_v, phase_t, w, x, h, g_buf, r_buf, wx_buf,
                               ab, rhs);
}

template void assemble_btwb_btwx<float>(const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&, std::size_t,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void assemble_btwb_btwx<double>(const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         std::size_t, std::vector<double>&,
                                         std::vector<double>&);

template void assemble_btwb_btwx<float>(const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&,
                                        const std::vector<float>&, std::size_t,
                                        PsplineBuffers<float>&,
                                        std::vector<float>&,
                                        std::vector<float>&);
template void assemble_btwb_btwx<double>(const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         const std::vector<double>&,
                                         std::size_t, PsplineBuffers<double>&,
                                         std::vector<double>&,
                                         std::vector<double>&);

}  // namespace detail
}  // namespace sv

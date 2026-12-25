/*
 * curfp/_ext.cpp — pybind11 C++ extension (no torch dependency at build time)
 *
 * Tensors are passed from Python as raw int64 device pointers extracted via
 * tensor.data_ptr().  All validation (dtype, device, contiguity) is done in
 * the Python layer (curfp/__init__.py) before reaching this code.
 *
 * cudaStream_t is likewise passed as an int64 (stream.cuda_stream in Python).
 */

#include <pybind11/pybind11.h>
#include <curfp.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace py = pybind11;

/* =========================================================================
 * Error helpers
 * =========================================================================*/
static void check_status(curfpStatus_t s)
{
    if (s != CURFP_STATUS_SUCCESS)
        throw std::runtime_error("curfp error: status=" + std::to_string((int)s));
}

/* =========================================================================
 * Handle class
 * =========================================================================*/
class Handle {
    curfpHandle_t h_ = nullptr;
    std::mutex    mutex_;
public:
    std::mutex &mutex() { return mutex_; }

    Handle()  { check_status(curfpCreate(&h_)); }
    ~Handle() { if (h_) curfpDestroy(h_); }

    Handle *enter() { return this; }
    void    exit(py::object, py::object, py::object) {}

    void set_stream_ptr(int64_t ptr) {
        check_status(curfpSetStream(h_, reinterpret_cast<cudaStream_t>(ptr)));
    }

    void set_oz_mantissa_bits(int bits) { check_status(curfpOzSetMantissaBits(h_, bits)); }
    int  get_oz_mantissa_bits() { int b = 0; check_status(curfpOzGetMantissaBits(h_, &b)); return b; }
    void release_oz_cache() { check_status(curfpOzReleaseCache(h_)); }
    size_t oz_cache_size() { size_t b = 0; check_status(curfpOzGetCacheSize(h_, &b)); return b; }
    int  cublas_version() { int v = 0; check_status(curfpGetCublasVersion(h_, &v)); return v; }

    curfpHandle_t get() const { return h_; }
};

/* Binding that lets other Python threads run while the library works. cuBLAS and cuSOLVER handles
 * must not be used by two threads at once, so calls on the same Handle take turns. */
template <class R, class... Args>
static auto locked(R (*f)(Handle &, Args...))
{
    return [f](Handle &handle, Args... args) -> R {
        py::gil_scoped_release      nogil;
        std::lock_guard<std::mutex> lock(handle.mutex());
        return f(handle, args...);
    };
}
template <class R, class... Args>
static auto locked(R (Handle::*f)(Args...))
{
    return [f](Handle &handle, Args... args) -> R {
        py::gil_scoped_release      nogil;
        std::lock_guard<std::mutex> lock(handle.mutex());
        return (handle.*f)(args...);
    };
}

/* =========================================================================
 * ssfrk: symmetric rank-k update in RFP format
 *
 * A_ptr, C_ptr: raw device pointers (int64) from tensor.data_ptr()
 * =========================================================================*/
void ssfrk(Handle  &handle,
           int      transr,
           int      uplo,
           int      trans,
           int      n,
           int      k,
           float    alpha,
           int64_t  A_ptr,
           int      lda,
           float    beta,
           int64_t  C_ptr)
{
    check_status(curfpSsfrk(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpOperation_t>(trans),
        n, k,
        &alpha, reinterpret_cast<const float *>(A_ptr), lda,
        &beta,  reinterpret_cast<float *>(C_ptr)));
}

/* =========================================================================
 * spftrf: in-place Cholesky factorization in RFP format
 *
 * A_ptr: raw device pointer (int64) from tensor.data_ptr()
 * Returns info: 0 = success, >0 = not positive definite
 * =========================================================================*/
int spftrf(Handle  &handle,
           int      transr,
           int      uplo,
           int      n,
           int64_t  A_ptr)
{
    int info = 0;
    check_status(curfpSpftrf(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<float *>(A_ptr),
        &info));
    return info;
}

/* =========================================================================
 * spftrs: triangular solve using RFP Cholesky factor
 *
 * A_ptr: raw device pointer to RFP Cholesky factor (from spftrf)
 * B_ptr: raw device pointer to (n × nrhs) RHS, overwritten with solution
 * =========================================================================*/
void spftrs(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int      nrhs,
            int64_t  A_ptr,
            int64_t  B_ptr,
            int      ldb)
{
    check_status(curfpSpftrs(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n, nrhs,
        reinterpret_cast<const float *>(A_ptr),
        reinterpret_cast<float *>(B_ptr),
        ldb));
}

/* =========================================================================
 * ssfmv: symmetric matrix-vector multiply in RFP format
 *
 * y := alpha * A * x + beta * y
 * arf_ptr, x_ptr, y_ptr: raw device pointers (int64)
 * =========================================================================*/
void ssfmv(Handle        &handle,
           int             transr,
           int             uplo,
           int             n,
           float           alpha,
           int64_t         arf_ptr,
           int64_t         x_ptr,
           int             incx,
           float           beta,
           int64_t         y_ptr,
           int             incy)
{
    check_status(curfpSsfmv(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const float *>(arf_ptr),
        reinterpret_cast<const float *>(x_ptr),
        incx,
        &beta,
        reinterpret_cast<float *>(y_ptr),
        incy));
}

/* =========================================================================
 * spftri: compute inverse of SPD matrix from RFP Cholesky factor
 *
 * arf_ptr: raw device pointer to RFP Cholesky factor (from spftrf), overwritten
 * =========================================================================*/
void spftri(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int64_t  arf_ptr)
{
    check_status(curfpSpftri(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<float *>(arf_ptr)));
}

/* =========================================================================
 * strttf: full triangular matrix → RFP format
 *
 * A_ptr: raw device pointer to n×n row-major matrix (int64)
 * arf_ptr: raw device pointer to output RFP array of size n*(n+1)/2 (int64)
 * =========================================================================*/
void strttf(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int64_t  A_ptr,
            int      lda,
            int64_t  arf_ptr)
{
    check_status(curfpSstrttf(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const float *>(A_ptr),
        lda,
        reinterpret_cast<float *>(arf_ptr)));
}

/* =========================================================================
 * stfttr: RFP format → full triangular matrix
 *
 * arf_ptr: raw device pointer to RFP array of size n*(n+1)/2 (int64)
 * A_ptr: raw device pointer to n×n row-major output matrix (int64)
 * =========================================================================*/
void stfttr(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int64_t  arf_ptr,
            int64_t  A_ptr,
            int      lda)
{
    check_status(curfpSstfttr(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const float *>(arf_ptr),
        reinterpret_cast<float *>(A_ptr),
        lda));
}

/* =========================================================================
 * slansf: norm of a symmetric matrix in RFP format
 *
 * norm: 0=NORM_MAX, 1=NORM_ONE, 2=NORM_FRO
 * arf_ptr: raw device pointer (int64) from tensor.data_ptr()
 * Returns: norm value as a Python float
 * =========================================================================*/
float slansf(Handle  &handle,
             int      norm,
             int      transr,
             int      uplo,
             int      n,
             int64_t  arf_ptr)
{
    float result = 0.0f;
    check_status(curfpSlansf(
        handle.get(),
        static_cast<curfpNormType_t>(norm),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const float *>(arf_ptr),
        &result));
    return result;
}

/* =========================================================================
 * spfcon: reciprocal condition number estimate from RFP Cholesky factor
 *
 * arf_ptr: raw device pointer to RFP Cholesky factor (int64)
 * anorm:   1-norm of original matrix (before factorization)
 * Returns: rcond estimate as a Python float
 * =========================================================================*/
float spfcon(Handle  &handle,
             int      transr,
             int      uplo,
             int      n,
             int64_t  arf_ptr,
             float    anorm)
{
    float rcond = 0.0f;
    check_status(curfpSpfcon(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const float *>(arf_ptr),
        anorm,
        &rcond));
    return rcond;
}

/* =========================================================================
 * ssfr: symmetric rank-1 update in RFP format
 *
 * C := alpha * x * x^T + C
 * arf_ptr, x_ptr: raw device pointers (int64)
 * =========================================================================*/
void ssfr(Handle  &handle,
          int      transr,
          int      uplo,
          int      n,
          float    alpha,
          int64_t  x_ptr,
          int      incx,
          int64_t  arf_ptr)
{
    check_status(curfpSsfr(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const float *>(x_ptr),
        incx,
        reinterpret_cast<float *>(arf_ptr)));
}

/* =========================================================================
 * ssfr2: symmetric rank-2 update in RFP format
 *
 * C := alpha * x * y^T + alpha * y * x^T + C
 * arf_ptr, x_ptr, y_ptr: raw device pointers (int64)
 * =========================================================================*/
void ssfr2(Handle  &handle,
           int      transr,
           int      uplo,
           int      n,
           float    alpha,
           int64_t  x_ptr,
           int      incx,
           int64_t  y_ptr,
           int      incy,
           int64_t  arf_ptr)
{
    check_status(curfpSsfr2(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const float *>(x_ptr),
        incx,
        reinterpret_cast<const float *>(y_ptr),
        incy,
        reinterpret_cast<float *>(arf_ptr)));
}

/* =========================================================================
 * ssfr2k: symmetric rank-2k update in RFP format
 *
 * C := alpha*op(A)*op(B)^T + alpha*op(B)*op(A)^T + beta*C
 * A_ptr, B_ptr, C_ptr: raw device pointers (int64)
 * =========================================================================*/
void ssfr2k(Handle  &handle,
            int      transr,
            int      uplo,
            int      trans,
            int      n,
            int      k,
            float    alpha,
            int64_t  A_ptr,
            int      lda,
            int64_t  B_ptr,
            int      ldb,
            float    beta,
            int64_t  C_ptr)
{
    check_status(curfpSsfr2k(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpOperation_t>(trans),
        n, k,
        &alpha,
        reinterpret_cast<const float *>(A_ptr), lda,
        reinterpret_cast<const float *>(B_ptr), ldb,
        &beta,
        reinterpret_cast<float *>(C_ptr)));
}

/* =========================================================================
 * ssfmm: symmetric matrix-matrix multiply in RFP format
 *
 * side=LEFT:  C := alpha * A * B + beta * C
 * side=RIGHT: C := alpha * B * A + beta * C
 * arf_ptr, B_ptr, C_ptr: raw device pointers (int64)
 * =========================================================================*/
void ssfmm(Handle  &handle,
           int      transr,
           int      uplo,
           int      side,
           int      m,
           int      n,
           float    alpha,
           int64_t  arf_ptr,
           int64_t  B_ptr,
           int      ldb,
           float    beta,
           int64_t  C_ptr,
           int      ldc)
{
    check_status(curfpSsfmm(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpSideMode_t>(side),
        m, n,
        &alpha,
        reinterpret_cast<const float *>(arf_ptr),
        reinterpret_cast<const float *>(B_ptr), ldb,
        &beta,
        reinterpret_cast<float *>(C_ptr), ldc));
}

/* =========================================================================
 * Double-precision (D-prefix) wrappers
 * =========================================================================*/

void dsfrk(Handle  &handle,
           int      transr,
           int      uplo,
           int      trans,
           int      n,
           int      k,
           double   alpha,
           int64_t  A_ptr,
           int      lda,
           double   beta,
           int64_t  C_ptr)
{
    check_status(curfpDsfrk(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpOperation_t>(trans),
        n, k,
        &alpha, reinterpret_cast<const double *>(A_ptr), lda,
        &beta,  reinterpret_cast<double *>(C_ptr)));
}

int dpftrf(Handle  &handle,
           int      transr,
           int      uplo,
           int      n,
           int64_t  A_ptr)
{
    int info = 0;
    check_status(curfpDpftrf(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<double *>(A_ptr),
        &info));
    return info;
}

void dpftrs(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int      nrhs,
            int64_t  A_ptr,
            int64_t  B_ptr,
            int      ldb)
{
    check_status(curfpDpftrs(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n, nrhs,
        reinterpret_cast<const double *>(A_ptr),
        reinterpret_cast<double *>(B_ptr),
        ldb));
}

void dsfmv(Handle  &handle,
           int      transr,
           int      uplo,
           int      n,
           double   alpha,
           int64_t  arf_ptr,
           int64_t  x_ptr,
           int      incx,
           double   beta,
           int64_t  y_ptr,
           int      incy)
{
    check_status(curfpDsfmv(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const double *>(arf_ptr),
        reinterpret_cast<const double *>(x_ptr),
        incx,
        &beta,
        reinterpret_cast<double *>(y_ptr),
        incy));
}

void dpftri(Handle  &handle,
            int      transr,
            int      uplo,
            int      n,
            int64_t  arf_ptr)
{
    check_status(curfpDpftri(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<double *>(arf_ptr)));
}

void dstrttf(Handle  &handle,
             int      transr,
             int      uplo,
             int      n,
             int64_t  A_ptr,
             int      lda,
             int64_t  arf_ptr)
{
    check_status(curfpDstrttf(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const double *>(A_ptr),
        lda,
        reinterpret_cast<double *>(arf_ptr)));
}

void dstfttr(Handle  &handle,
             int      transr,
             int      uplo,
             int      n,
             int64_t  arf_ptr,
             int64_t  A_ptr,
             int      lda)
{
    check_status(curfpDstfttr(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const double *>(arf_ptr),
        reinterpret_cast<double *>(A_ptr),
        lda));
}

double dlansf(Handle  &handle,
              int      norm,
              int      transr,
              int      uplo,
              int      n,
              int64_t  arf_ptr)
{
    double result = 0.0;
    check_status(curfpDlansf(
        handle.get(),
        static_cast<curfpNormType_t>(norm),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const double *>(arf_ptr),
        &result));
    return result;
}

double dpfcon(Handle  &handle,
              int      transr,
              int      uplo,
              int      n,
              int64_t  arf_ptr,
              double   anorm)
{
    double rcond = 0.0;
    check_status(curfpDpfcon(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        reinterpret_cast<const double *>(arf_ptr),
        anorm,
        &rcond));
    return rcond;
}

void dsfr(Handle  &handle,
          int      transr,
          int      uplo,
          int      n,
          double   alpha,
          int64_t  x_ptr,
          int      incx,
          int64_t  arf_ptr)
{
    check_status(curfpDsfr(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const double *>(x_ptr),
        incx,
        reinterpret_cast<double *>(arf_ptr)));
}

void dsfr2(Handle  &handle,
           int      transr,
           int      uplo,
           int      n,
           double   alpha,
           int64_t  x_ptr,
           int      incx,
           int64_t  y_ptr,
           int      incy,
           int64_t  arf_ptr)
{
    check_status(curfpDsfr2(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        n,
        &alpha,
        reinterpret_cast<const double *>(x_ptr),
        incx,
        reinterpret_cast<const double *>(y_ptr),
        incy,
        reinterpret_cast<double *>(arf_ptr)));
}

void dsfr2k(Handle  &handle,
            int      transr,
            int      uplo,
            int      trans,
            int      n,
            int      k,
            double   alpha,
            int64_t  A_ptr,
            int      lda,
            int64_t  B_ptr,
            int      ldb,
            double   beta,
            int64_t  C_ptr)
{
    check_status(curfpDsfr2k(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpOperation_t>(trans),
        n, k,
        &alpha,
        reinterpret_cast<const double *>(A_ptr), lda,
        reinterpret_cast<const double *>(B_ptr), ldb,
        &beta,
        reinterpret_cast<double *>(C_ptr)));
}

void dsfmm(Handle  &handle,
           int      transr,
           int      uplo,
           int      side,
           int      m,
           int      n,
           double   alpha,
           int64_t  arf_ptr,
           int64_t  B_ptr,
           int      ldb,
           double   beta,
           int64_t  C_ptr,
           int      ldc)
{
    check_status(curfpDsfmm(
        handle.get(),
        static_cast<curfpOperation_t>(transr),
        static_cast<curfpFillMode_t>(uplo),
        static_cast<curfpSideMode_t>(side),
        m, n,
        &alpha,
        reinterpret_cast<const double *>(arf_ptr),
        reinterpret_cast<const double *>(B_ptr), ldb,
        &beta,
        reinterpret_cast<double *>(C_ptr), ldc));
}

/* =========================================================================
 * Module
 * =========================================================================*/
/* =========================================================================
 * FP64-emulated (Ozaki) routines. Trailing arguments of each: mantissa_bits (-1 = handle setting,
 * 0 = automatic, > 0 fixed), workspace_bytes, mem_budget_bytes (0 = automatic).
 * =========================================================================*/
static curfpOzOpts_t oz_opts(int bits, size_t ws, size_t budget, int min_rhs = -1)
{
    curfpOzOpts_t o;
    curfpOzOptsDefault(&o);
    o.mantissa_bits    = bits;
    o.workspace_bytes  = ws;
    o.mem_budget_bytes = budget;
    o.min_rhs          = min_rhs;
    return o;
}
static void check_oz(curfpStatus_t s, const char *name)
{
    if (s == CURFP_STATUS_ALLOC_FAILED)
        throw std::runtime_error(std::string(name) + ": not enough free GPU memory for the emulation workspace");
    if (s != CURFP_STATUS_SUCCESS)
        throw std::runtime_error(std::string(name) + ": curfp error: status=" + std::to_string((int)s));
}
static double *dptr(int64_t p) { return reinterpret_cast<double *>(p); }

void dsfrk_oz(Handle &handle, int transr, int uplo, int trans, int n, int k, double alpha, int64_t A_ptr, int lda,
              double beta, int64_t C_ptr, int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget);
    check_oz(curfpDsfrkOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, (curfpOperation_t)trans, n, k,
                          &alpha, dptr(A_ptr), lda, &beta, dptr(C_ptr), &o), "dsfrk_oz");
}
void dsfr2k_oz(Handle &handle, int transr, int uplo, int trans, int n, int k, double alpha, int64_t A_ptr, int lda,
               int64_t B_ptr, int ldb, double beta, int64_t C_ptr, int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget);
    check_oz(curfpDsfr2kOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, (curfpOperation_t)trans, n, k,
                           &alpha, dptr(A_ptr), lda, dptr(B_ptr), ldb, &beta, dptr(C_ptr), &o), "dsfr2k_oz");
}
void dsfmm_oz(Handle &handle, int transr, int uplo, int side, int m, int n, double alpha, int64_t arf_ptr, int64_t B_ptr,
              int ldb, double beta, int64_t C_ptr, int ldc, int min_rhs, int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget, min_rhs);
    check_oz(curfpDsfmmOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, (curfpSideMode_t)side, m, n,
                          &alpha, dptr(arf_ptr), dptr(B_ptr), ldb, &beta, dptr(C_ptr), ldc, &o), "dsfmm_oz");
}
int dpftrf_oz(Handle &handle, int transr, int uplo, int n, int64_t A_ptr, int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget);
    int info = 0;
    check_oz(curfpDpftrfOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, n, dptr(A_ptr), &info, &o), "dpftrf_oz");
    return info;
}
void dpftrs_oz(Handle &handle, int transr, int uplo, int n, int nrhs, int64_t A_ptr, int64_t B_ptr, int ldb, int min_rhs,
               int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget, min_rhs);
    check_oz(curfpDpftrsOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, n, nrhs, dptr(A_ptr), dptr(B_ptr),
                           ldb, &o), "dpftrs_oz");
}
void dpftri_oz(Handle &handle, int transr, int uplo, int n, int64_t A_ptr, int bits, size_t ws, size_t budget)
{
    curfpOzOpts_t o = oz_opts(bits, ws, budget);
    check_oz(curfpDpftriOz(handle.get(), (curfpOperation_t)transr, (curfpFillMode_t)uplo, n, dptr(A_ptr), &o), "dpftri_oz");
}

PYBIND11_MODULE(_curfp_C, m)
{
    m.doc() = "curfp: CUDA RFP format matrix operations";

    py::class_<Handle>(m, "Handle")
        .def(py::init<>())
        .def("__enter__", &Handle::enter, py::return_value_policy::reference)
        .def("__exit__",  &Handle::exit)
        .def("set_stream_ptr", locked(&Handle::set_stream_ptr),
             py::arg("ptr"),
             "Set CUDA stream from raw integer (stream.cuda_stream).")
        .def("set_oz_mantissa_bits", locked(&Handle::set_oz_mantissa_bits), py::arg("bits"),
             "Default precision of the *_oz routines: 0 = automatic, > 0 = fixed mantissa bits.")
        .def("get_oz_mantissa_bits", locked(&Handle::get_oz_mantissa_bits))
        .def("oz_cache_size", locked(&Handle::oz_cache_size),
             "Bytes of GPU memory kept by the *_oz routines between calls.")
        .def("release_oz_cache", locked(&Handle::release_oz_cache),
             "Free the workspace and scratch memory kept by the *_oz routines.")
        .def("cublas_version", locked(&Handle::cublas_version),
             "Version of the loaded cuBLAS library, e.g. 131000 for 13.10.0.");

    m.def("ssfrk",  locked(&ssfrk),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("trans"),
          py::arg("n"),      py::arg("k"),
          py::arg("alpha"),  py::arg("A_ptr"), py::arg("lda"),
          py::arg("beta"),   py::arg("C_ptr"));

    m.def("spftrf", locked(&spftrf),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("A_ptr"));

    m.def("ssfmv", locked(&ssfmv),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),  py::arg("arf_ptr"),
          py::arg("x_ptr"),  py::arg("incx"),
          py::arg("beta"),   py::arg("y_ptr"), py::arg("incy"));

    m.def("spftri", locked(&spftri),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("arf_ptr"));

    m.def("spftrs", locked(&spftrs),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("nrhs"),
          py::arg("A_ptr"),  py::arg("B_ptr"), py::arg("ldb"));

    m.def("strttf", locked(&strttf),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("A_ptr"),  py::arg("lda"),
          py::arg("arf_ptr"));

    m.def("stfttr", locked(&stfttr),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"),
          py::arg("A_ptr"),  py::arg("lda"));

    m.def("slansf", locked(&slansf),
          py::arg("handle"),
          py::arg("norm"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"));

    m.def("spfcon", locked(&spfcon),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"),
          py::arg("anorm"));

    m.def("ssfr", locked(&ssfr),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),  py::arg("x_ptr"), py::arg("incx"),
          py::arg("arf_ptr"));

    m.def("ssfr2", locked(&ssfr2),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),
          py::arg("x_ptr"),  py::arg("incx"),
          py::arg("y_ptr"),  py::arg("incy"),
          py::arg("arf_ptr"));

    m.def("ssfr2k", locked(&ssfr2k),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("trans"),
          py::arg("n"),      py::arg("k"),
          py::arg("alpha"),
          py::arg("A_ptr"),  py::arg("lda"),
          py::arg("B_ptr"),  py::arg("ldb"),
          py::arg("beta"),   py::arg("C_ptr"));

    m.def("ssfmm", locked(&ssfmm),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("side"),
          py::arg("m"),      py::arg("n"),
          py::arg("alpha"),  py::arg("arf_ptr"),
          py::arg("B_ptr"),  py::arg("ldb"),
          py::arg("beta"),   py::arg("C_ptr"), py::arg("ldc"));

    /* Double-precision bindings */
    m.def("dsfrk",  locked(&dsfrk),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("trans"),
          py::arg("n"),      py::arg("k"),
          py::arg("alpha"),  py::arg("A_ptr"), py::arg("lda"),
          py::arg("beta"),   py::arg("C_ptr"));

    m.def("dpftrf", locked(&dpftrf),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("A_ptr"));

    m.def("dpftrs", locked(&dpftrs),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("nrhs"),
          py::arg("A_ptr"),  py::arg("B_ptr"), py::arg("ldb"));

    m.def("dsfmv", locked(&dsfmv),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),  py::arg("arf_ptr"),
          py::arg("x_ptr"),  py::arg("incx"),
          py::arg("beta"),   py::arg("y_ptr"), py::arg("incy"));

    m.def("dpftri", locked(&dpftri),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),      py::arg("arf_ptr"));

    m.def("dstrttf", locked(&dstrttf),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("A_ptr"),  py::arg("lda"),
          py::arg("arf_ptr"));

    m.def("dstfttr", locked(&dstfttr),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"),
          py::arg("A_ptr"),  py::arg("lda"));

    m.def("dlansf", locked(&dlansf),
          py::arg("handle"),
          py::arg("norm"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"));

    m.def("dpfcon", locked(&dpfcon),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("arf_ptr"),
          py::arg("anorm"));

    m.def("dsfr", locked(&dsfr),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),  py::arg("x_ptr"), py::arg("incx"),
          py::arg("arf_ptr"));

    m.def("dsfr2", locked(&dsfr2),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"),
          py::arg("n"),
          py::arg("alpha"),
          py::arg("x_ptr"),  py::arg("incx"),
          py::arg("y_ptr"),  py::arg("incy"),
          py::arg("arf_ptr"));

    m.def("dsfr2k", locked(&dsfr2k),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("trans"),
          py::arg("n"),      py::arg("k"),
          py::arg("alpha"),
          py::arg("A_ptr"),  py::arg("lda"),
          py::arg("B_ptr"),  py::arg("ldb"),
          py::arg("beta"),   py::arg("C_ptr"));

    m.def("dsfmm", locked(&dsfmm),
          py::arg("handle"),
          py::arg("transr"), py::arg("uplo"), py::arg("side"),
          py::arg("m"),      py::arg("n"),
          py::arg("alpha"),  py::arg("arf_ptr"),
          py::arg("B_ptr"),  py::arg("ldb"),
          py::arg("beta"),   py::arg("C_ptr"), py::arg("ldc"));

    /* FP64-emulated (Ozaki) routines */
    m.def("dsfrk_oz", locked(&dsfrk_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("trans"), py::arg("n"), py::arg("k"),
          py::arg("alpha"), py::arg("A_ptr"), py::arg("lda"), py::arg("beta"), py::arg("C_ptr"),
          py::arg("mantissa_bits"), py::arg("workspace_bytes"), py::arg("mem_budget_bytes"));
    m.def("dsfr2k_oz", locked(&dsfr2k_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("trans"), py::arg("n"), py::arg("k"),
          py::arg("alpha"), py::arg("A_ptr"), py::arg("lda"), py::arg("B_ptr"), py::arg("ldb"),
          py::arg("beta"), py::arg("C_ptr"), py::arg("mantissa_bits"), py::arg("workspace_bytes"),
          py::arg("mem_budget_bytes"));
    m.def("dsfmm_oz", locked(&dsfmm_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("side"), py::arg("m"), py::arg("n"),
          py::arg("alpha"), py::arg("arf_ptr"), py::arg("B_ptr"), py::arg("ldb"), py::arg("beta"),
          py::arg("C_ptr"), py::arg("ldc"), py::arg("min_rhs"), py::arg("mantissa_bits"),
          py::arg("workspace_bytes"), py::arg("mem_budget_bytes"));
    m.def("dpftrf_oz", locked(&dpftrf_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("n"), py::arg("A_ptr"),
          py::arg("mantissa_bits"), py::arg("workspace_bytes"), py::arg("mem_budget_bytes"));
    m.def("dpftrs_oz", locked(&dpftrs_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("n"), py::arg("nrhs"),
          py::arg("A_ptr"), py::arg("B_ptr"), py::arg("ldb"), py::arg("min_rhs"), py::arg("mantissa_bits"),
          py::arg("workspace_bytes"), py::arg("mem_budget_bytes"));
    m.def("dpftri_oz", locked(&dpftri_oz),
          py::arg("handle"), py::arg("transr"), py::arg("uplo"), py::arg("n"), py::arg("A_ptr"),
          py::arg("mantissa_bits"), py::arg("workspace_bytes"), py::arg("mem_budget_bytes"));

    m.attr("OP_N")        = static_cast<int>(CURFP_OP_N);
    m.attr("OP_T")        = static_cast<int>(CURFP_OP_T);
    m.attr("FILL_LOWER")  = static_cast<int>(CURFP_FILL_MODE_LOWER);
    m.attr("FILL_UPPER")  = static_cast<int>(CURFP_FILL_MODE_UPPER);
    m.attr("NORM_MAX")    = static_cast<int>(CURFP_NORM_MAX);
    m.attr("NORM_ONE")    = static_cast<int>(CURFP_NORM_ONE);
    m.attr("NORM_FRO")    = static_cast<int>(CURFP_NORM_FRO);
    m.attr("SIDE_LEFT")   = static_cast<int>(CURFP_SIDE_LEFT);
    m.attr("SIDE_RIGHT")  = static_cast<int>(CURFP_SIDE_RIGHT);
}

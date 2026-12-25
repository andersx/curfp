/*
 * curfpDpftrf — Cholesky factorization in RFP format (double precision)
 *
 * Double-precision copy of curfp_spftrf.cpp: float -> double,
 * cusolverDnSpotrf -> cusolverDnDpotrf, cublasStrsm -> cublasDtrsm,
 * cublasSsyrk -> cublasDsyrk.
 */

#include <stdlib.h>
#include "curfp_internal.h"
#include "curfp_dpftrf_params.h"

curfpStatus_t curfpDpftrf(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    double          *A,
    int             *info)
{
    CURFP_CHECK_HANDLE(handle);
    if (n < 0)  return CURFP_STATUS_INVALID_VALUE;
    if (!info)  return CURFP_STATUS_INVALID_VALUE;
    *info = 0;
    if (n == 0) return CURFP_STATUS_SUCCESS;

    cublasHandle_t     cb = handle->cublas;
    cusolverDnHandle_t cs = handle->cusolver;

    const int normaltransr = (transr == CURFP_OP_N);
    const int lower        = (uplo   == CURFP_FILL_MODE_LOWER);
    const int nisodd       = (n % 2 != 0);

    int n1 = 0, n2 = 0, nk = 0;
    if (nisodd) {
        if (lower) { n2 = n / 2; n1 = n - n2; }
        else       { n1 = n / 2; n2 = n - n1; }
    } else {
        nk = n / 2; n1 = nk; n2 = nk;
    }

    dpftrf_params_t p;
    get_dpftrf_params(nisodd, normaltransr, lower, n, n1, n2, nk, &p);

    const double one  =  1.0;
    const double mone = -1.0;

    int lwork11 = 0, lwork22 = 0;
    CURFP_CHECK_CUSOLVER(cusolverDnDpotrf_bufferSize(cs, p.fill11, p.dim11,
                                                      A + p.off11, p.lda11, &lwork11));
    CURFP_CHECK_CUSOLVER(cusolverDnDpotrf_bufferSize(cs, p.fill22, p.dim22,
                                                      A + p.off22, p.lda22, &lwork22));
    int lwork = (lwork11 > lwork22) ? lwork11 : lwork22;
    if (lwork < 1) lwork = 1;

    cudaStream_t stream;
    CURFP_CHECK_CUBLAS(cublasGetStream(cb, &stream));

    double *work    = NULL;
    int    *devInfo = NULL;
    CURFP_CHECK_CUDA(cudaMallocAsync((void **)&work,    (size_t)lwork * sizeof(double), stream));
    CURFP_CHECK_CUDA(cudaMallocAsync((void **)&devInfo, 2 * sizeof(int),                    stream));

    curfpStatus_t st    = CURFP_STATUS_SUCCESS;
    int           h_info = 0;

#define CHK_CS(expr) \
    do { cusolverStatus_t _s = (expr); \
         if (_s != CUSOLVER_STATUS_SUCCESS) { \
             st = from_cusolver_status(_s); goto cleanup; } \
    } while (0)
#define CHK_CB(expr) \
    do { cublasStatus_t _s = (expr); \
         if (_s != CUBLAS_STATUS_SUCCESS) { \
             st = from_cublas_status(_s); goto cleanup; } \
    } while (0)
#define CHK_CU(expr) \
    do { cudaError_t _e = (expr); \
         if (_e != cudaSuccess) { \
             st = CURFP_STATUS_EXECUTION_FAILED; goto cleanup; } \
    } while (0)

    CHK_CU(cudaMemsetAsync(devInfo, 0, sizeof(int), stream));
    CHK_CS(cusolverDnDpotrf(cs, p.fill11, p.dim11,
                             A + p.off11, p.lda11, work, lwork, devInfo));
    st = curfp_potrf_info(p.dim11, A + p.off11, p.lda11, devInfo, &h_info, stream);
    if (st != CURFP_STATUS_SUCCESS) goto cleanup;
    if (h_info != 0) { *info = h_info; goto cleanup; }

    CHK_CB(cublasDtrsm(cb,
        p.trsm_side, p.trsm_fill, p.trsm_op, CUBLAS_DIAG_NON_UNIT,
        p.trsm_m, p.trsm_n, &one,
        A + p.trsm_a_off, p.trsm_lda,
        A + p.trsm_b_off, p.trsm_ldb));

    CHK_CB(cublasDsyrk(cb,
        p.syrk_fill, p.syrk_op,
        p.syrk_n, p.syrk_k, &mone,
        A + p.syrk_a_off, p.syrk_lda,
        &one, A + p.syrk_c_off, p.syrk_ldc));

    CHK_CU(cudaMemsetAsync(devInfo, 0, sizeof(int), stream));
    CHK_CS(cusolverDnDpotrf(cs, p.fill22, p.dim22,
                             A + p.off22, p.lda22, work, lwork, devInfo));
    st = curfp_potrf_info(p.dim22, A + p.off22, p.lda22, devInfo, &h_info, stream);
    if (st != CURFP_STATUS_SUCCESS) goto cleanup;
    if (h_info != 0) { *info = h_info + p.info22_offset; goto cleanup; }

#undef CHK_CS
#undef CHK_CB
#undef CHK_CU

cleanup:
    cudaFreeAsync(work,    stream);
    cudaFreeAsync(devInfo, stream);
    return st;
}

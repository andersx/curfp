/*
 * curfpSpftri / curfpDpftri — inverse of an SPD matrix from its RFP Cholesky factor, in place.
 *
 * With the factor split into L = [L11 0; L21 L22] and M = L^{-1}, the inverse M^T * M has the blocks
 *
 *   (1,1) = L11^{-T} * L11^{-1} + M21^T * M21      with  M21 = -L22^{-1} * L21 * L11^{-1}
 *   (2,1) = L22^{-T} * M21
 *   (2,2) = L22^{-T} * L22^{-1}
 *
 * In the right order every step overwrites its own block, so no copy of any block is needed:
 *
 *   L21 := M21 (two TRSMs), invert block 11, add M21^T * M21 (SYRK), M21 := (2,1) (TRSM), invert block 22.
 *
 * Both diagonal blocks are inverted the same way, down to blocks of at most LEAF rows, which cuSOLVER's
 * POTRI inverts; that is up to 10% faster than one POTRI per diagonal block. The two triangles and the off-diagonal block of the
 * RFP array never share an element, and TRSM, SYRK and POTRI touch only the triangle they are given.
 */
#include "curfp_internal.h"

#include <vector>

namespace {

const int LEAF = 2048;   /* 1024 to 4096 are equally fast on an RTX 5070 Ti */

/* The calls that differ between the precisions */
cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t f, cublasOperation_t o, int m, int n,
                    const float *al, const float *A, int lda, float *B, int ldb)
{ return cublasStrsm(h, s, f, o, CUBLAS_DIAG_NON_UNIT, m, n, al, A, lda, B, ldb); }
cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t f, cublasOperation_t o, int m, int n,
                    const double *al, const double *A, int lda, double *B, int ldb)
{ return cublasDtrsm(h, s, f, o, CUBLAS_DIAG_NON_UNIT, m, n, al, A, lda, B, ldb); }

cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t f, cublasOperation_t o, int n, int k, const float *al,
                    const float *A, int lda, const float *be, float *C, int ldc)
{ return cublasSsyrk(h, f, o, n, k, al, A, lda, be, C, ldc); }
cublasStatus_t syrk(cublasHandle_t h, cublasFillMode_t f, cublasOperation_t o, int n, int k, const double *al,
                    const double *A, int lda, const double *be, double *C, int ldc)
{ return cublasDsyrk(h, f, o, n, k, al, A, lda, be, C, ldc); }

cusolverStatus_t potri_size(cusolverDnHandle_t h, cublasFillMode_t f, int n, float *A, int lda, int *lw)
{ return cusolverDnSpotri_bufferSize(h, f, n, A, lda, lw); }
cusolverStatus_t potri_size(cusolverDnHandle_t h, cublasFillMode_t f, int n, double *A, int lda, int *lw)
{ return cusolverDnDpotri_bufferSize(h, f, n, A, lda, lw); }
cusolverStatus_t potri(cusolverDnHandle_t h, cublasFillMode_t f, int n, float *A, int lda, float *w, int lw, int *info)
{ return cusolverDnSpotri(h, f, n, A, lda, w, lw, info); }
cusolverStatus_t potri(cusolverDnHandle_t h, cublasFillMode_t f, int n, double *A, int lda, double *w, int lw, int *info)
{ return cusolverDnDpotri(h, f, n, A, lda, w, lw, info); }

/* Counts the zeros on the diagonal of a block. POTRI (cuSOLVER 13.11) does not report them. */
template <class T>
__global__ void k_zero_pivots(const T *D, long ld, int n, int *count)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (D[i * (ld + 1)] == (T)0) atomicAdd(count, 1);
}

/* The factor of one diagonal block: L if fill is LOWER, L^T if it is UPPER */
template <class T> struct Tri {
    T               *p;
    int              n;
    long             ld;
    cublasFillMode_t fill;

    cublasOperation_t op(bool transposed) const   /* the op that gives L, or L^T if transposed */
    { return (fill == CUBLAS_FILL_MODE_LOWER) != transposed ? CUBLAS_OP_N : CUBLAS_OP_T; }
};

template <class T> struct Pftri {
    cublasHandle_t     cb;
    cusolverDnHandle_t cs;
    cudaStream_t       stream;
    int                lwork, leaves;   /* counted by plan() */
    T                 *work;
    int               *info;            /* one entry per leaf */

    static Tri<T> first(const Tri<T> &t)  { return {t.p, t.n / 2, t.ld, t.fill}; }
    static Tri<T> second(const Tri<T> &t) { return {t.p + (t.n / 2) * (t.ld + 1), t.n - t.n / 2, t.ld, t.fill}; }

    curfpStatus_t plan(const Tri<T> &t)
    {
        if (t.n == 0) return CURFP_STATUS_SUCCESS;
        if (t.n > LEAF) {
            curfpStatus_t s = plan(first(t));
            return s != CURFP_STATUS_SUCCESS ? s : plan(second(t));
        }
        int lw = 0;
        CURFP_CHECK_CUSOLVER(potri_size(cs, t.fill, t.n, t.p, (int)t.ld, &lw));
        if (lw > lwork) lwork = lw;
        ++leaves;
        return CURFP_STATUS_SUCCESS;
    }

    curfpStatus_t count_zero_pivots(const Tri<T> &t)   /* into info[0] */
    {
        if (t.n == 0) return CURFP_STATUS_SUCCESS;
        const int blocks = t.n < 65536 ? (t.n + 255) / 256 : 256;
        k_zero_pivots<T><<<blocks, 256, 0, stream>>>(t.p, t.ld, t.n, info);
        CURFP_CHECK_CUDA(cudaGetLastError());
        return CURFP_STATUS_SUCCESS;
    }

    /* Copies the first k entries of info to the host and fails if one is not 0 */
    curfpStatus_t check_info(int k)
    {
        std::vector<int> h(k);
        CURFP_CHECK_CUDA(cudaMemcpyAsync(h.data(), info, k * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CURFP_CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int v : h) if (v != 0) return CURFP_STATUS_EXECUTION_FAILED;
        return CURFP_STATUS_SUCCESS;
    }

    /* S holds L21, or L21^T if s_trans */
    curfpStatus_t invert(const Tri<T> &a, const Tri<T> &b, T *S, long lds, bool s_trans)
    {
        const T   one = 1, mone = -1;
        const int m = s_trans ? a.n : b.n, n = s_trans ? b.n : a.n;
        const cublasSideMode_t side_a = s_trans ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT;
        const cublasSideMode_t side_b = s_trans ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT;
        curfpStatus_t s;

        CURFP_CHECK_CUBLAS(trsm(cb, side_a, a.fill, a.op(s_trans), m, n, &one, a.p, (int)a.ld, S, (int)lds));
        CURFP_CHECK_CUBLAS(trsm(cb, side_b, b.fill, b.op(s_trans), m, n, &mone, b.p, (int)b.ld, S, (int)lds));
        if ((s = invert(a)) != CURFP_STATUS_SUCCESS) return s;
        CURFP_CHECK_CUBLAS(syrk(cb, a.fill, s_trans ? CUBLAS_OP_N : CUBLAS_OP_T, a.n, b.n, &one, S, (int)lds,
                                &one, a.p, (int)a.ld));
        CURFP_CHECK_CUBLAS(trsm(cb, side_b, b.fill, b.op(!s_trans), m, n, &one, b.p, (int)b.ld, S, (int)lds));
        return invert(b);
    }

    curfpStatus_t invert(const Tri<T> &t)
    {
        if (t.n == 0) return CURFP_STATUS_SUCCESS;
        if (t.n > LEAF) {
            const bool upper = t.fill == CUBLAS_FILL_MODE_UPPER;
            const long h = t.n / 2;
            return invert(first(t), second(t), t.p + (upper ? h * t.ld : h), t.ld, upper);
        }
        CURFP_CHECK_CUSOLVER(potri(cs, t.fill, t.n, t.p, (int)t.ld, work, lwork, info + leaves));
        ++leaves;
        return CURFP_STATUS_SUCCESS;
    }

    curfpStatus_t compute(const Tri<T> &a, const Tri<T> &b, T *S, long lds, bool s_trans)
    {
        curfpStatus_t s;
        const int     total = leaves;
        CURFP_CHECK_CUDA(cudaMemsetAsync(info, 0, total * sizeof(int), stream));
        /* A singular factor is reported before anything is overwritten */
        if ((s = count_zero_pivots(a)) != CURFP_STATUS_SUCCESS) return s;
        if ((s = count_zero_pivots(b)) != CURFP_STATUS_SUCCESS) return s;
        if ((s = check_info(1)) != CURFP_STATUS_SUCCESS) return s;
        leaves = 0;
        s = a.n == 0 ? invert(b) : invert(a, b, S, lds, s_trans);
        return s == CURFP_STATUS_SUCCESS ? check_info(total) : s;
    }

    curfpStatus_t run(const Tri<T> &a, const Tri<T> &b, T *S, long lds, bool s_trans)
    {
        curfpStatus_t s;
        lwork = 1; leaves = 0;
        if ((s = plan(a)) != CURFP_STATUS_SUCCESS) return s;
        if ((s = plan(b)) != CURFP_STATUS_SUCCESS) return s;

        work = NULL; info = NULL;
        s = CURFP_STATUS_ALLOC_FAILED;
        if (cudaMallocAsync((void **)&work, (size_t)lwork * sizeof(T), stream) == cudaSuccess &&
            cudaMallocAsync((void **)&info, leaves * sizeof(int), stream) == cudaSuccess)
            s = compute(a, b, S, lds, s_trans);
        if (work) cudaFreeAsync(work, stream);
        if (info) cudaFreeAsync(info, stream);
        return s;
    }
};

template <class T>
curfpStatus_t pftri(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, T *arf)
{
    CURFP_CHECK_HANDLE(handle);
    if (n < 0) return CURFP_STATUS_INVALID_VALUE;
    if (n == 0) return CURFP_STATUS_SUCCESS;

    /* The RFP array is a dense ld x * matrix that holds both triangles and the off-diagonal block. */
    const bool normal = transr == CURFP_OP_N, lower = uplo == CURFP_FILL_MODE_LOWER;
    const long n1 = lower ? n - n / 2 : n / 2, n2 = n - n1;
    long       ld, o11, o21, o22;
    if (n % 2) {
        if (normal) { ld = n;  if (lower) { o11 = 0;       o21 = n1;      o22 = n;       }
                               else       { o11 = n2;      o21 = 0;       o22 = n1;      } }
        else if (lower) {      ld = n1;     o11 = 0;       o21 = n1 * n1; o22 = 1;       }
        else            {      ld = n2;     o11 = n2 * n2; o21 = 0;       o22 = n1 * n2; }
    } else {
        const long k = n / 2;
        if (normal) { ld = n + 1; if (lower) { o11 = 1;     o21 = k + 1;  o22 = 0;       }
                                  else       { o11 = k + 1; o21 = 0;      o22 = k;       } }
        else {        ld = k; if (lower) { o11 = k;           o21 = k * (k + 1); o22 = 0;     }
                              else       { o11 = k * (k + 1); o21 = 0;           o22 = k * k; } }
    }
    const cublasFillMode_t f11 = normal ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
    const cublasFillMode_t f22 = normal ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;

    Pftri<T> z;
    z.cb = handle->cublas;
    z.cs = handle->cusolver;
    CURFP_CHECK_CUBLAS(cublasGetStream(z.cb, &z.stream));
    return z.run({arf + o11, (int)n1, ld, f11}, {arf + o22, (int)n2, ld, f22}, arf + o21, ld, normal != lower);
}

}  // namespace

extern "C" curfpStatus_t curfpSpftri(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                                     float *arf)
{ return pftri(handle, transr, uplo, n, arf); }

extern "C" curfpStatus_t curfpDpftri(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                                     double *arf)
{ return pftri(handle, transr, uplo, n, arf); }

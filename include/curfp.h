#ifndef CURFP_H
#define CURFP_H

#include <cublas_v2.h>
#include <cusolverDn.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Status codes
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_STATUS_SUCCESS          = 0,
    CURFP_STATUS_NOT_INITIALIZED  = 1,
    CURFP_STATUS_ALLOC_FAILED     = 2,
    CURFP_STATUS_INVALID_VALUE    = 3,
    CURFP_STATUS_EXECUTION_FAILED = 4
} curfpStatus_t;

/* ---------------------------------------------------------------------------
 * Operation type (controls TRANSR and TRANS parameters)
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_OP_N = 0,  /* Non-transpose */
    CURFP_OP_T = 1   /* Transpose     */
} curfpOperation_t;

/* ---------------------------------------------------------------------------
 * Fill mode (upper or lower triangle)
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_FILL_MODE_LOWER = 0,
    CURFP_FILL_MODE_UPPER = 1
} curfpFillMode_t;

/* ---------------------------------------------------------------------------
 * Side mode (left or right) for curfpSsfmm
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_SIDE_LEFT  = 0,  /* C = alpha * A * B + beta * C */
    CURFP_SIDE_RIGHT = 1   /* C = alpha * B * A + beta * C */
} curfpSideMode_t;

/* ---------------------------------------------------------------------------
 * Norm type for curfpSlansf
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_NORM_MAX = 0,  /* max(|A[i,j]|)             */
    CURFP_NORM_ONE = 1,  /* max column sum = 1-norm   */
    CURFP_NORM_FRO = 2   /* Frobenius norm             */
} curfpNormType_t;

/* ---------------------------------------------------------------------------
 * Opaque handle
 * ---------------------------------------------------------------------------*/
typedef struct curfpContext *curfpHandle_t;

/* ---------------------------------------------------------------------------
 * Handle management
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpCreate(curfpHandle_t *handle);
curfpStatus_t curfpDestroy(curfpHandle_t handle);
curfpStatus_t curfpSetStream(curfpHandle_t handle, cudaStream_t stream);
curfpStatus_t curfpGetStream(curfpHandle_t handle, cudaStream_t *stream);

/* Enable/disable Ozaki-style FP64 fixed-point emulation on the handle's internal
 * cuBLAS and cuSOLVER handles (used by curfpDsfmm, curfpDsfrk, curfpDpftrs, etc.).
 * mantissa_bits == 0 selects dynamic precision; > 0 selects fixed mantissa bit count. */
curfpStatus_t curfpSetEmulationMode(curfpHandle_t handle, int enable, int eager, int mantissa_bits);

/* ---------------------------------------------------------------------------
 * curfpSsfrk — Symmetric Rank-K update in RFP format (single precision)
 *
 * Computes:
 *   trans == CURFP_OP_N:  C := alpha * A * A^T + beta * C   (A is N x K)
 *   trans == CURFP_OP_T:  C := alpha * A^T * A + beta * C   (A is K x N)
 *
 * C is an N x N symmetric matrix stored in RFP format (N*(N+1)/2 floats on
 * device).  transr selects the RFP storage variant (normal or transposed).
 * alpha and beta are host pointers; A and C are device pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfrk(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    curfpOperation_t trans,    /* operation on A: CURFP_OP_N or CURFP_OP_T       */
    int              n,        /* order of symmetric matrix C                    */
    int              k,        /* number of columns (trans=N) or rows (trans=T)  */
    const float     *alpha,    /* host pointer                                   */
    const float     *A,        /* device pointer, leading dimension lda          */
    int              lda,
    const float     *beta,     /* host pointer                                   */
    float           *C         /* device pointer, RFP format, N*(N+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSpftrf — Cholesky factorization in RFP format (single precision)
 *
 * Computes:
 *   uplo == CURFP_FILL_MODE_LOWER:  A = L * L^T
 *   uplo == CURFP_FILL_MODE_UPPER:  A = U^T * U
 *
 * A is an N x N symmetric positive definite matrix stored in RFP format
 * (N*(N+1)/2 floats on device).  On exit A is overwritten with the factor.
 * info is a host pointer: 0 = success, >0 = leading minor of order info is
 * not positive definite.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSpftrf(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of matrix A                              */
    float           *A,        /* device pointer, RFP format, N*(N+1)/2 floats  */
    int             *info      /* host pointer: 0 = success                     */
);

/* ---------------------------------------------------------------------------
 * curfpSpftrs — Triangular solve using RFP Cholesky factor (single precision)
 *
 * Solves A * X = B where A is the RFP Cholesky factor from curfpSpftrf.
 *   uplo=FILL_LOWER:  (L * L^T) * X = B
 *   uplo=FILL_UPPER:  (U^T * U) * X = B
 *
 * B is (n × nrhs) column-major with leading dimension ldb, overwritten with X.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSpftrs(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    int              nrhs,
    const float     *A,    /* device pointer, RFP Cholesky factor */
    float           *B,    /* device pointer, (n × nrhs), overwritten with X */
    int              ldb
);

/* ---------------------------------------------------------------------------
 * curfpSstrttf — Copy triangular matrix from full format to RFP (single prec.)
 *
 * Converts the triangle of A specified by uplo into packed RFP format ARF.
 * A is n×n row-major with leading dimension lda >= n.
 * ARF is n*(n+1)/2 floats on device.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSstrttf(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* which triangle of A to read                    */
    int              n,        /* order of matrix A                              */
    const float     *A,        /* device pointer, n×n row-major, lda=n          */
    int              lda,      /* leading dimension of A (>= n)                  */
    float           *arf       /* device pointer, RFP format, n*(n+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSsfmv — Symmetric matrix-vector multiply in RFP format (single prec.)
 *
 * Computes:  y := alpha * A * x + beta * y
 *
 * A is an n×n symmetric matrix in RFP format (n*(n+1)/2 floats on device).
 * x and y are device vectors of length n.
 * alpha and beta are host pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfmv(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of matrix A                              */
    const float     *alpha,    /* host pointer                                   */
    const float     *arf,      /* device pointer, RFP format, N*(N+1)/2 floats  */
    const float     *x,        /* device pointer, vector of length n             */
    int              incx,     /* stride for x (usually 1)                       */
    const float     *beta,     /* host pointer                                   */
    float           *y,        /* device pointer, vector of length n (in/out)    */
    int              incy      /* stride for y (usually 1)                       */
);

/* ---------------------------------------------------------------------------
 * curfpSpftri — Compute inverse of SPD matrix from RFP Cholesky factor (s.p.)
 *
 * Given the RFP Cholesky factor produced by curfpSpftrf, overwrites ARF with
 * A^{-1} in the same RFP storage (same transr/uplo convention). Works in place, with only a small
 * workspace. Returns CURFP_STATUS_EXECUTION_FAILED, and leaves arf as it was, if the factor has a zero on
 * its diagonal; after any other failure the contents of arf are undefined.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSpftri(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of matrix                                */
    float           *arf       /* device pointer, RFP format, N*(N+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSstfttr — Copy triangular matrix from RFP format to full (single prec.)
 *
 * Inverse of curfpSstrttf.  Fills the triangle of A specified by uplo.
 * The other triangle of A is not written (zero-initialize A before calling
 * if you need a full dense matrix).
 * ARF is n*(n+1)/2 floats on device.
 * A is n×n row-major with leading dimension lda >= n.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSstfttr(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* which triangle of A to write                   */
    int              n,        /* order of matrix A                              */
    const float     *arf,      /* device pointer, RFP format, n*(n+1)/2 floats  */
    float           *A,        /* device pointer, n×n row-major, lda=n          */
    int              lda       /* leading dimension of A (>= n)                  */
);

/* ---------------------------------------------------------------------------
 * curfpSlansf — Norm of a symmetric matrix in RFP format (single precision)
 *
 * Computes one of:
 *   CURFP_NORM_MAX: max(|A[i,j]|)
 *   CURFP_NORM_ONE: max column absolute sum (= 1-norm = inf-norm for symmetric)
 *   CURFP_NORM_FRO: Frobenius norm
 *
 * arf is the RFP-packed matrix (NOT a Cholesky factor — use the raw symmetric
 * matrix before calling spftrf).
 * *result is a host pointer output.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSlansf(
    curfpHandle_t    handle,
    curfpNormType_t  norm,     /* norm type: MAX, ONE, or FRO                   */
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of matrix A                              */
    const float     *arf,      /* device pointer, RFP format, n*(n+1)/2 floats  */
    float           *result    /* host pointer output: computed norm             */
);

/* ---------------------------------------------------------------------------
 * curfpSpfcon — Reciprocal condition number estimate from RFP Cholesky factor
 *               (single precision).
 *
 * Estimates rcond = 1 / ( ||A^{-1}||_1 * anorm ) using the Hager–Higham
 * iterative 1-norm estimator (LAPACK SLACN2), applied directly to the RFP
 * Cholesky factor without unpacking.
 *
 * arf must be the Cholesky factor produced by curfpSpftrf (same transr/uplo).
 * anorm must be the 1-norm of the original (pre-factorization) SPD matrix,
 * supplied by the caller.
 * *rcond is a host pointer output: 0.0 if A is singular or anorm == 0.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSpfcon(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant — must match spftrf       */
    curfpFillMode_t  uplo,     /* triangle stored — must match spftrf           */
    int              n,        /* order of matrix                               */
    const float     *arf,      /* device pointer, RFP Cholesky factor           */
    float            anorm,    /* 1-norm of original matrix before factorization */
    float           *rcond     /* host pointer output: reciprocal condition no. */
);

/* ---------------------------------------------------------------------------
 * curfpSsfr — Symmetric Rank-1 update in RFP format (single precision)
 *
 * Computes:  C := alpha * x * x^T + C
 *
 * C is an n×n symmetric matrix stored in RFP format (n*(n+1)/2 floats on
 * device).  x is a device vector of length n.
 * alpha is a host pointer; x and arf are device pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfr(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of symmetric matrix C                    */
    const float     *alpha,    /* host pointer                                   */
    const float     *x,        /* device pointer, vector of length n             */
    int              incx,     /* stride for x (usually 1)                       */
    float           *arf       /* device pointer, RFP format, n*(n+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSsfr2 — Symmetric Rank-2 update in RFP format (single precision)
 *
 * Computes:  C := alpha * x * y^T + alpha * y * x^T + C
 *
 * C is an n×n symmetric matrix stored in RFP format (n*(n+1)/2 floats on
 * device).  x and y are device vectors of length n.
 * alpha is a host pointer; x, y, and arf are device pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfr2(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    int              n,        /* order of symmetric matrix C                    */
    const float     *alpha,    /* host pointer                                   */
    const float     *x,        /* device pointer, vector of length n             */
    int              incx,     /* stride for x (usually 1)                       */
    const float     *y,        /* device pointer, vector of length n             */
    int              incy,     /* stride for y (usually 1)                       */
    float           *arf       /* device pointer, RFP format, n*(n+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSsfr2k — Symmetric Rank-2K update in RFP format (single precision)
 *
 * Computes:
 *   trans == CURFP_OP_N:  C := alpha*A*B^T + alpha*B*A^T + beta*C  (A,B are n×k)
 *   trans == CURFP_OP_T:  C := alpha*A^T*B + alpha*B^T*A + beta*C  (A,B are k×n)
 *
 * C is an n×n symmetric matrix stored in RFP format (n*(n+1)/2 floats on
 * device).  A and B are dense matrices with the same shape and leading dim.
 * alpha and beta are host pointers; A, B, and C are device pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfr2k(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    curfpOperation_t trans,    /* operation on A and B: CURFP_OP_N or CURFP_OP_T */
    int              n,        /* order of symmetric matrix C                    */
    int              k,        /* inner dimension                                */
    const float     *alpha,    /* host pointer                                   */
    const float     *A,        /* device pointer, leading dimension lda          */
    int              lda,
    const float     *B,        /* device pointer, leading dimension ldb          */
    int              ldb,
    const float     *beta,     /* host pointer                                   */
    float           *C         /* device pointer, RFP format, n*(n+1)/2 floats  */
);

/* ---------------------------------------------------------------------------
 * curfpSsfmm — Symmetric matrix-matrix multiply in RFP format (single prec.)
 *
 * Computes:
 *   side == CURFP_SIDE_LEFT:   C := alpha * A * B + beta * C
 *   side == CURFP_SIDE_RIGHT:  C := alpha * B * A + beta * C
 *
 * A is a symmetric matrix in RFP format.  B and C are dense m×n matrices
 * with leading dimensions ldb and ldc respectively.
 * If side == CURFP_SIDE_LEFT,  A is m×m (n*(n+1)/2 = m*(m+1)/2 floats).
 * If side == CURFP_SIDE_RIGHT, A is n×n (n*(n+1)/2 floats).
 * alpha and beta are host pointers; arf, B, and C are device pointers.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpSsfmm(
    curfpHandle_t    handle,
    curfpOperation_t transr,   /* RFP storage variant: CURFP_OP_N or CURFP_OP_T */
    curfpFillMode_t  uplo,     /* CURFP_FILL_MODE_LOWER or CURFP_FILL_MODE_UPPER */
    curfpSideMode_t  side,     /* CURFP_SIDE_LEFT or CURFP_SIDE_RIGHT            */
    int              m,        /* rows of B and C                                */
    int              n,        /* cols of B and C                                */
    const float     *alpha,    /* host pointer                                   */
    const float     *arf,      /* device pointer, RFP format                    */
    const float     *B,        /* device pointer, m×n column-major, ldb >= m    */
    int              ldb,
    const float     *beta,     /* host pointer                                   */
    float           *C,        /* device pointer, m×n column-major, ldc >= m    */
    int              ldc
);

/* ===========================================================================
 * Double-precision (D-prefix) variants
 * ===========================================================================*/

/* ---------------------------------------------------------------------------
 * curfpDsfrk — Symmetric Rank-K update in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfrk(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    curfpOperation_t trans,
    int              n,
    int              k,
    const double    *alpha,
    const double    *A,
    int              lda,
    const double    *beta,
    double          *C
);

/* ---------------------------------------------------------------------------
 * curfpDpftrf — Cholesky factorization in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDpftrf(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    double          *A,
    int             *info
);

/* ---------------------------------------------------------------------------
 * curfpDpftrfOz — double-blocked left-looking RFP Cholesky with Ozaki (FP64
 * fixed-point) emulated GEMMs.
 *
 * Same input/output contract as curfpDpftrf (any transr/uplo, in-place, the
 * opposite RFP triangle is never written and nothing is unpacked to dense).
 * Large updates run as emulated DGEMMs (cuBLASLt, CUBLAS_COMPUTE_64F_EMULATED_
 * FIXEDPOINT with dynamic mantissa control; Ozaki-II when cuBLAS >= 13.7 picks
 * it). Diagonal POTRF and small TRSM leaves stay in native FP64.
 * Pass opts = NULL for defaults.
 * ---------------------------------------------------------------------------*/
typedef enum {
    CURFP_OZ_DIAG_SYRK_EMU    = 0,  /* cublasDsyrk, FP64-emulated math mode          */
    CURFP_OZ_DIAG_GEMM_TRI    = 1,  /* emulated GEMM into scratch + lower-tri add    */
    CURFP_OZ_DIAG_SYRK_NATIVE = 2,  /* cublasDsyrk, native FP64                       */
    CURFP_OZ_DIAG_TILED       = 3,  /* off-diag tiles by emulated GEMM in place,
                                       diag tiles by GEMM_TRI (tile = diag_tile)      */
    CURFP_OZ_DIAG_RECURSIVE   = 4   /* recursive halving: off-diag half by emulated
                                       GEMM in place, leaves (<= diag_tile) GEMM_TRI   */
} curfpOzDiagMode_t;

typedef enum {
    CURFP_OZ_TRSM_NATIVE    = 0,  /* cublasDtrsm, native FP64                         */
    CURFP_OZ_TRSM_RECURSIVE = 1,  /* recursive split: emulated GEMM + native leaves   */
    CURFP_OZ_TRSM_INVERSE   = 2,  /* native TRTRI of diag block + emulated GEMM       */
    CURFP_OZ_TRSM_EMU       = 3,  /* cublasDtrsm in FP64-emulated math mode           */
    CURFP_OZ_TRSM_FUSED     = 4   /* INVERSE, fused with the inner panel update:
                                     X = [L_prev | A_P] * [-W L_P,prev | W]^T in one
                                     emulated GEMM (W = L_PP^-1), out of place         */
} curfpOzTrsmMode_t;

/* Routine categories for per-routine timing. */
enum {
    CURFP_OZ_T_GEMM_OUTER = 0,  /* outer left-looking update, off-diagonal part      */
    CURFP_OZ_T_DIAG_OUTER,      /* outer update of the diagonal block                */
    CURFP_OZ_T_GEMM_INNER,      /* inner panel update, off-diagonal part             */
    CURFP_OZ_T_DIAG_INNER,      /* inner panel update of the diagonal block          */
    CURFP_OZ_T_POTRF,           /* native DPOTRF on diagonal panels                  */
    CURFP_OZ_T_TRSM_GEMM,       /* GEMMs inside the TRSM decomposition               */
    CURFP_OZ_T_TRSM,            /* triangular solves (native leaves / full TRSM)     */
    CURFP_OZ_T_TRTRI,           /* native TRTRI (inverse TRSM mode)                  */
    CURFP_OZ_T_AUX,             /* copies / triangular adds                          */
    CURFP_OZ_T_COUNT
};

typedef struct {
    double seconds[CURFP_OZ_T_COUNT];  /* GPU time per category (CUDA events)       */
    double flops[CURFP_OZ_T_COUNT];    /* useful flops per category                 */
    int    calls[CURFP_OZ_T_COUNT];
    int    emu_fallbacks;              /* cuBLASLt GEMMs that reported native FP64  */
    int    gemm_splits;                /* GEMMs split because no emulated algorithm
                                          fit the workspace for their shape          */
    int    emu_slow_calls;             /* large emulated calls (>= 40 GFLOP) that ran
                                          below 1 TFLOPS, i.e. likely native fallback */
    int    emu_bits_min, emu_bits_max; /* mantissa bits chosen by dynamic control   */
    double emu_bits_avg[CURFP_OZ_T_COUNT]; /* flop-weighted mean bits per category  */
    double total_seconds;              /* wall time of the whole call               */
    size_t workspace_bytes;            /* emulation workspace actually allocated    */
    size_t scratch_bytes;              /* other temporary device memory             */
} curfpOzStats_t;

typedef struct {
    int    outer_nb;          /* outer block size k (default 4096)                     */
    int    inner_nb;          /* inner panel size b; 0 = auto (default): 512 for
                                 n <= 12288, else 1024                                */
    int    diag_mode;         /* curfpOzDiagMode_t (default SYRK_EMU)                  */
    int    diag_tile;         /* tile size for CURFP_OZ_DIAG_TILED (default 1024)     */
    int    trsm_mode;         /* curfpOzTrsmMode_t (default INVERSE)                   */
    int    trsm_leaf;         /* leaf size for recursive TRSM (default 256)            */
    int    inner_right;       /* inner level: 1 = right-looking (update the rest of the
                                 outer block after each panel; wide GEMMs, default),
                                 0 = left-looking (OSLA-style); FUSED needs 0          */
    int    emulate;           /* 1: emulated GEMMs (default), 0: native FP64           */
    int    eager;             /* 1: CUBLAS_EMULATION_STRATEGY_EAGER (default),
                                 0: PERFORMANT (library decides per call)             */
    size_t workspace_bytes;   /* cuBLASLt emulation workspace; 0 = auto (default):
                                 1 GiB for n <= 16384, else 2 GiB, or derived from
                                 mem_budget_bytes; always limited to free memory, and
                                 ALLOC_FAILED if less than 128 MiB is left for
                                 n >= 1024. GEMMs that do not fit are split.          */
    size_t mem_budget_bytes;  /* if nonzero and workspace_bytes == 0: target for all
                                 device memory beyond the matrix (workspace + scratch);
                                 the workspace is clamped to [1 GiB, 4 GiB]           */
    int    gemm_chunk_m;      /* split emulated GEMMs into balanced row chunks of at
                                 most this many rows; -1 = auto (default: 8192 when the
                                 workspace is under 2 GiB and n > 16384, else none),
                                 0 = no split                                         */
    int    gemm_chunk_k;      /* ... and inner-dimension chunks; -1 = auto (4096 under
                                 the same condition), 0 = no split                    */
    int    lookahead;         /* 1: factor the next panel's diagonal tile (native
                                 POTRF + TRTRI) on a second stream while the emulated
                                 update of the rest of the block runs; needs
                                 inner_right = 1 and trsm_mode = INVERSE. Default 0:
                                 measured 1-4% slower on an RTX 5070 Ti, because the
                                 emulated GEMMs already occupy the whole GPU          */
    int    small_n;           /* n < small_n: call the original curfpDpftrf with
                                 cuBLAS/cuSOLVER FP64 emulation switched on instead.
                                 Default 0 (off): this routine is faster at every n
                                 measured (2048 and up)                               */
    int    mantissa_bits;     /* 0: automatic precision, cuBLAS picks the bits per call;
                                 > 0: fixed precision with this many mantissa bits
                                 (faster, but accuracy depends on the data);
                                 -1 (default): the value set on the handle with
                                 curfpOzSetMantissaBits, which starts at 0            */
    int    mantissa_bit_offset; /* dynamic precision only: bias added to the bits cuBLAS
                                 picks (negative = faster, less accurate; default 0)  */
    int    syrk_chunk_k;      /* emulated DSYRK is issued in inner-dimension chunks of
                                 at most this size, which bounds the workspace cuBLAS
                                 takes for it (default 4096; 0 = no split)            */
    int    min_rhs;           /* curfpDpftrsOz and curfpDsfmmOz: with fewer right-hand
                                 sides than this, call the native routine instead;
                                 -1 = auto (default): 128 for the solve and 96 for the
                                 product, or 64 and 48 with fixed precision up to 63
                                 bits; 0 = never                                      */
    curfpOzStats_t *stats;    /* optional: per-routine timing (adds events)           */
} curfpOzOpts_t;

void curfpOzOptsDefault(curfpOzOpts_t *opts);

/* Default precision of all curfpD*Oz calls on this handle: 0 = automatic, > 0 = fixed mantissa
 * bits. A call overrides it through curfpOzOpts_t.mantissa_bits. */
curfpStatus_t curfpOzSetMantissaBits(curfpHandle_t handle, int bits);
curfpStatus_t curfpOzGetMantissaBits(curfpHandle_t handle, int *bits);

/* Version of the cuBLAS library loaded at run time, e.g. 131100 for 13.11.0. Ozaki-II needs
 * 130700 (CUDA 13.4) or later; older versions emulate with the slower Ozaki-I. */
curfpStatus_t curfpGetCublasVersion(curfpHandle_t handle, int *version);

/* The curfpD*Oz routines keep their cuBLASLt handle, algorithm choices, emulation workspace
 * (1-2 GiB) and scratch buffers in the handle between calls. This frees them; curfpDestroy also
 * does. All of them return only when the GPU work is finished. */
curfpStatus_t curfpOzReleaseCache(curfpHandle_t handle);
/* Device memory currently kept that way, in bytes. */
curfpStatus_t curfpOzGetCacheSize(curfpHandle_t handle, size_t *bytes);

curfpStatus_t curfpDpftrfOz(
    curfpHandle_t        handle,
    curfpOperation_t     transr,
    curfpFillMode_t      uplo,
    int                  n,
    double              *A,
    int                 *info,
    const curfpOzOpts_t *opts
);

/* ---------------------------------------------------------------------------
 * FP64-emulated versions of the other Level-3 routines. Same arguments and results as the
 * routine without the suffix, plus the options above (NULL = defaults). Of the options they use
 * emulate, eager, mantissa_bits, mantissa_bit_offset, workspace_bytes, mem_budget_bytes,
 * gemm_chunk_m/k, syrk_chunk_k and stats; the rank updates and the symmetric product use outer_nb
 * as their diagonal tile size, the solve and the inverse use inner_nb for theirs, and the solve uses trsm_mode (NATIVE: native DTRSM on the diagonal tiles instead of
 * their inverses). Statistics use the categories GEMM_OUTER (off-diagonal GEMMs), DIAG_* (diagonal
 * tiles), TRSM_GEMM (products with tile inverses), TRTRI and AUX.
 * curfpDpftriOz works in place with O(n * inner_nb) extra memory; on failure the contents of arf
 * are undefined.
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfrkOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                           curfpOperation_t trans, int n, int k, const double *alpha, const double *A,
                           int lda, const double *beta, double *C, const curfpOzOpts_t *opts);

curfpStatus_t curfpDsfr2kOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                            curfpOperation_t trans, int n, int k, const double *alpha, const double *A,
                            int lda, const double *B, int ldb, const double *beta, double *C,
                            const curfpOzOpts_t *opts);

curfpStatus_t curfpDsfmmOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                           curfpSideMode_t side, int m, int n, const double *alpha, const double *arf,
                           const double *B, int ldb, const double *beta, double *C, int ldc,
                           const curfpOzOpts_t *opts);

curfpStatus_t curfpDpftrsOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                            int nrhs, const double *A, double *B, int ldb, const curfpOzOpts_t *opts);

curfpStatus_t curfpDpftriOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                            double *arf, const curfpOzOpts_t *opts);

/* ---------------------------------------------------------------------------
 * curfpDpftrs — Triangular solve using RFP Cholesky factor (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDpftrs(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    int              nrhs,
    const double    *A,
    double          *B,
    int              ldb
);

/* ---------------------------------------------------------------------------
 * curfpDstrttf — Copy triangular matrix from full format to RFP (double prec.)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDstrttf(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *A,
    int              lda,
    double          *arf
);

/* ---------------------------------------------------------------------------
 * curfpDsfmv — Symmetric matrix-vector multiply in RFP format (double prec.)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfmv(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *alpha,
    const double    *arf,
    const double    *x,
    int              incx,
    const double    *beta,
    double          *y,
    int              incy
);

/* ---------------------------------------------------------------------------
 * curfpDpftri — Compute inverse of SPD matrix from RFP Cholesky factor (d.p.), see curfpSpftri
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDpftri(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    double          *arf
);

/* ---------------------------------------------------------------------------
 * curfpDstfttr — Copy triangular matrix from RFP format to full (double prec.)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDstfttr(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *arf,
    double          *A,
    int              lda
);

/* ---------------------------------------------------------------------------
 * curfpDlansf — Norm of a symmetric matrix in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDlansf(
    curfpHandle_t    handle,
    curfpNormType_t  norm,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *arf,
    double          *result
);

/* ---------------------------------------------------------------------------
 * curfpDpfcon — Reciprocal condition number estimate from RFP Cholesky factor
 *               (double precision).
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDpfcon(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *arf,
    double           anorm,
    double          *rcond
);

/* ---------------------------------------------------------------------------
 * curfpDsfr — Symmetric Rank-1 update in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfr(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *alpha,
    const double    *x,
    int              incx,
    double          *arf
);

/* ---------------------------------------------------------------------------
 * curfpDsfr2 — Symmetric Rank-2 update in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfr2(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    int              n,
    const double    *alpha,
    const double    *x,
    int              incx,
    const double    *y,
    int              incy,
    double          *arf
);

/* ---------------------------------------------------------------------------
 * curfpDsfr2k — Symmetric Rank-2K update in RFP format (double precision)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfr2k(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    curfpOperation_t trans,
    int              n,
    int              k,
    const double    *alpha,
    const double    *A,
    int              lda,
    const double    *B,
    int              ldb,
    const double    *beta,
    double          *C
);

/* ---------------------------------------------------------------------------
 * curfpDsfmm — Symmetric matrix-matrix multiply in RFP format (double prec.)
 * ---------------------------------------------------------------------------*/
curfpStatus_t curfpDsfmm(
    curfpHandle_t    handle,
    curfpOperation_t transr,
    curfpFillMode_t  uplo,
    curfpSideMode_t  side,
    int              m,
    int              n,
    const double    *alpha,
    const double    *arf,
    const double    *B,
    int              ldb,
    const double    *beta,
    double          *C,
    int              ldc
);

#ifdef __cplusplus
}
#endif

#endif /* CURFP_H */

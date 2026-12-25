/*
 * curfpDsfrkOz / curfpDsfr2kOz — symmetric rank-k and rank-2k updates in RFP format with
 * FP64-emulated (Ozaki) GEMMs. See curfp_oz_engine.h.
 *
 * The RFP array is seen as the lower triangle [C11 .; C21 C22]. C21 is one rectangular GEMM. C11 and
 * C22 are halved recursively, with every off-diagonal half a GEMM in place; only the diagonal tiles
 * need triangle-aware writes: emulated DSYRK (rank-k), or one GEMM into a scratch tile S = A * B^T
 * followed by D = beta * D + S + S^T (rank-2k, which wastes no flops).
 */
#include "curfp_oz_engine.h"

using namespace curfp_oz;

namespace {

struct OzRank : OzCore {
    explicit OzRank(OzCache &c) : OzCore(c) {}
    Layout L;

    // D = alpha * (A * B^T + B * A^T) + beta * D
    void syr2k_rec(View D, View A, View B, double alpha, double beta) {
        int c = D.c;
        if (c <= 0) return;
        if (c <= (int)diag_ld) {
            gemm(View{diag_scratch, diag_ld, c, c, false}, A, B, alpha, 0.0, CURFP_OZ_T_DIAG_OUTER);
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_tri_sym_add(D, diag_scratch, diag_ld, beta, s);
            prof.end();
            return;
        }
        int  h  = half(c);
        View A1 = A.sub(0, 0, h, A.c), A2 = A.sub(h, 0, c - h, A.c);
        View B1 = B.sub(0, 0, h, B.c), B2 = B.sub(h, 0, c - h, B.c);
        syr2k_rec(D.sub(0, 0, h, h), A1, B1, alpha, beta);
        off_diag(D.sub(h, 0, c - h, h), A1, A2, B1, B2, alpha, beta);
        syr2k_rec(D.sub(h, h, c - h, c - h), A2, B2, alpha, beta);
    }
    void off_diag(View D21, View A1, View A2, View B1, View B2, double alpha, double beta) {
        gemm(D21, A2, B1, alpha, beta, CURFP_OZ_T_GEMM_OUTER);
        gemm(D21, B2, A1, alpha, 1.0, CURFP_OZ_T_GEMM_OUTER);
    }
};

// C := beta * C for the whole RFP array
curfpStatus_t scale_rfp(curfpHandle_t handle, int n, double beta, double *C) {
    int64_t total = (int64_t)n * (n + 1) / 2;
    if (beta == 1.0) return CURFP_STATUS_SUCCESS;
    if (beta == 0.0) {
        cudaStream_t s;
        CURFP_CHECK_CUBLAS(cublasGetStream(handle->cublas, &s));
        CURFP_CHECK_CUDA(cudaMemsetAsync(C, 0, total * sizeof(double), s));
        return CURFP_STATUS_SUCCESS;
    }
    CURFP_CHECK_CUBLAS(cublasDscal_64(handle->cublas, total, &beta, C, 1));
    return CURFP_STATUS_SUCCESS;
}

}  // namespace

extern "C" curfpStatus_t curfpDsfrkOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                                      curfpOperation_t trans, int n, int k, const double *alpha, const double *A,
                                      int lda, const double *beta, double *C, const curfpOzOpts_t *opts) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || k < 0 || !alpha || !beta) return CURFP_STATUS_INVALID_VALUE;
    if (lda < std::max(1, trans == CURFP_OP_N ? n : k)) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0) return CURFP_STATUS_SUCCESS;
    if (*alpha == 0.0 || k == 0) return oz_native(handle, oo, [&] { return scale_rfp(handle, n, *beta, C); });
    if (oo.outer_nb <= 0) return CURFP_STATUS_INVALID_VALUE;
    View Av{const_cast<double *>(A), lda, n, k, trans != CURFP_OP_N};
    return oz_run<OzRank>(
        handle, oo, n, [&](OzRank &z) { z.L.init(transr, uplo, n, C); },
        [&](OzRank &z) {
            int  n1 = z.L.n1, n2 = n - n1;
            View A1 = Av.sub(0, 0, n1, k), A2 = Av.sub(n1, 0, n2, k);
            z.syrk_rec(z.L.r11, A1, *alpha, *beta, oo.outer_nb, CURFP_OZ_T_GEMM_OUTER, CURFP_OZ_T_DIAG_OUTER);
            z.gemm(z.L.r21, A2, A1, *alpha, *beta, CURFP_OZ_T_GEMM_OUTER);
            z.syrk_rec(z.L.r22, A2, *alpha, *beta, oo.outer_nb, CURFP_OZ_T_GEMM_OUTER, CURFP_OZ_T_DIAG_OUTER);
        },
        [](OzRank &) {});
}

extern "C" curfpStatus_t curfpDsfr2kOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                                       curfpOperation_t trans, int n, int k, const double *alpha, const double *A,
                                       int lda, const double *B, int ldb, const double *beta, double *C,
                                       const curfpOzOpts_t *opts) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || k < 0 || !alpha || !beta) return CURFP_STATUS_INVALID_VALUE;
    if (std::min(lda, ldb) < std::max(1, trans == CURFP_OP_N ? n : k)) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0) return CURFP_STATUS_SUCCESS;
    if (*alpha == 0.0 || k == 0) return oz_native(handle, oo, [&] { return scale_rfp(handle, n, *beta, C); });
    if (oo.outer_nb <= 0) return CURFP_STATUS_INVALID_VALUE;
    bool t = trans != CURFP_OP_N;
    View Av{const_cast<double *>(A), lda, n, k, t}, Bv{const_cast<double *>(B), ldb, n, k, t};
    return oz_run<OzRank>(
        handle, oo, n,
        [&](OzRank &z) {
            z.L.init(transr, uplo, n, C);
            z.alloc_diag(std::min(oo.outer_nb, std::max(z.L.n1, n - z.L.n1)));
        },
        [&](OzRank &z) {
            int  n1 = z.L.n1, n2 = n - n1;
            View A1 = Av.sub(0, 0, n1, k), A2 = Av.sub(n1, 0, n2, k);
            View B1 = Bv.sub(0, 0, n1, k), B2 = Bv.sub(n1, 0, n2, k);
            z.syr2k_rec(z.L.r11, A1, B1, *alpha, *beta);
            z.off_diag(z.L.r21, A1, A2, B1, B2, *alpha, *beta);
            z.syr2k_rec(z.L.r22, A2, B2, *alpha, *beta);
        },
        [](OzRank &) {});
}

/*
 * curfpDsfmmOz — symmetric matrix times rectangular matrix, C = alpha * A * B + beta * C (or B * A),
 * with A in RFP format and FP64-emulated (Ozaki) GEMMs. See curfp_oz_engine.h.
 *
 * The rectangular region of A is multiplied in place from both sides. The two triangles are halved
 * recursively (off-diagonal halves again in place), down to small diagonal tiles that are mirrored
 * into one dense scratch tile. A right-side product is the left-side one on transposed views.
 */
#include "curfp_oz_engine.h"

using namespace curfp_oz;

extern "C" curfpStatus_t curfpDsfmm(curfpHandle_t, curfpOperation_t, curfpFillMode_t, curfpSideMode_t, int, int,
                                    const double *, const double *, const double *, int, const double *, double *, int);

namespace {

struct OzSymm : OzCore {
    explicit OzSymm(OzCache &c) : OzCore(c) {}
    Layout L;
    // C = alpha * T * B + beta * C, T symmetric (lower view), B and C are T.c x nrhs
    void symm_rec(View C_, View T, View B, double alpha, double beta) {
        int d = T.c;
        if (d <= 0) return;
        if (d <= (int)diag_ld) {
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_sym_to_dense(T, diag_scratch, diag_ld, s);
            prof.end();
            gemm(C_, View{diag_scratch, diag_ld, d, d, false}, B.T(), alpha, beta, CURFP_OZ_T_DIAG_OUTER);
            return;
        }
        int  h  = half(d);
        View B1 = B.sub(0, 0, h, B.c), B2 = B.sub(h, 0, d - h, B.c);
        View C1 = C_.sub(0, 0, h, B.c), C2 = C_.sub(h, 0, d - h, B.c);
        symm_rec(C1, T.sub(0, 0, h, h), B1, alpha, beta);
        symm_rec(C2, T.sub(h, h, d - h, d - h), B2, alpha, beta);
        off_diag(C1, C2, T.sub(h, 0, d - h, h), B1, B2, alpha);
    }
    void off_diag(View C1, View C2, View T21, View B1, View B2, double alpha) {
        gemm(C1, T21.T(), B2.T(), alpha, 1.0, CURFP_OZ_T_GEMM_OUTER);
        gemm(C2, T21, B1.T(), alpha, 1.0, CURFP_OZ_T_GEMM_OUTER);
    }
};

}  // namespace

extern "C" curfpStatus_t curfpDsfmmOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo,
                                      curfpSideMode_t side, int m, int n, const double *alpha, const double *arf,
                                      const double *B, int ldb, const double *beta, double *C, int ldc,
                                      const curfpOzOpts_t *opts) {
    CURFP_CHECK_HANDLE(handle);
    if (m < 0 || n < 0 || !alpha || !beta) return CURFP_STATUS_INVALID_VALUE;
    if (std::min(ldb, ldc) < std::max(1, m)) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (m == 0 || n == 0) return CURFP_STATUS_SUCCESS;
    if (oo.outer_nb <= 0) return CURFP_STATUS_INVALID_VALUE;
    const bool left = (side == CURFP_SIDE_LEFT);
    const int  na = left ? m : n, nrhs = left ? n : m;
    if (nrhs < auto_min_rhs(oo, 96, 48) || *alpha == 0.0)
        return oz_native(handle, oo, [&] { return curfpDsfmm(handle, transr, uplo, side, m, n, alpha, arf, B, ldb, beta, C, ldc); });

    View Bv{const_cast<double *>(B), ldb, m, n, false}, Cv{C, ldc, m, n, false};
    if (!left) { Bv = Bv.T(); Cv = Cv.T(); }
    return oz_run<OzSymm>(
        handle, oo, na,
        [&](OzSymm &z) {
            z.L.init(transr, uplo, na, arf);
            z.alloc_diag(std::min(oo.outer_nb, std::max(z.L.n1, na - z.L.n1)));
        },
        [&](OzSymm &z) {
            int  n1 = z.L.n1, n2 = na - n1;
            View B1 = Bv.sub(0, 0, n1, nrhs), B2 = Bv.sub(n1, 0, n2, nrhs);
            View C1 = Cv.sub(0, 0, n1, nrhs), C2 = Cv.sub(n1, 0, n2, nrhs);
            z.symm_rec(C1, z.L.r11, B1, *alpha, *beta);
            z.symm_rec(C2, z.L.r22, B2, *alpha, *beta);
            if (n1 > 0 && n2 > 0) z.off_diag(C1, C2, z.L.r21, B1, B2, *alpha);
        },
        [](OzSymm &) {});
}

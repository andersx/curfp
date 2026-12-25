/*
 * curfpDpftrsOz / curfpDpftriOz — solve with, and invert from, an RFP Cholesky factor using
 * FP64-emulated (Ozaki) GEMMs. See OzTri in curfp_oz_engine.h.
 *
 * Solve:   L * (L^T * X) = B by recursive halving. Every off-diagonal update is a GEMM with an RFP
 *          sub-block in place; the diagonal tiles are applied through their inverses (native TRTRI),
 *          or by native DTRSM when trsm_mode is NATIVE or RECURSIVE.
 * Inverse: in place, L -> M = L^{-1} -> lower(M^T * M) = A^{-1}. Extra memory is the tile inverses
 *          (n * nb), one tile and a row-chunk buffer; the original curfpDpftri needs a second copy of
 *          the matrix.
 */
#include "curfp_oz_engine.h"

using namespace curfp_oz;

extern "C" curfpStatus_t curfpDpftrs(curfpHandle_t, curfpOperation_t, curfpFillMode_t, int, int, const double *,
                                     double *, int);

namespace {

struct OzInv : OzTri {
    explicit OzInv(OzCache &c) : OzTri(c) {}

    // L[i0:i1, i0:i1] := its inverse. Off-diagonal: M21 = -M22 * L21 * L11^{-1}, solving with the
    // not yet inverted L11 (as LAPACK's DTRTRI does).
    void trtri(int i0, int i1) {
        if (one_tile(i0, i1)) {
            int c = i1 - i0;
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_tri_set(L.block(i0, i0, c, c), winv(i0, c).p, nb, s);
            prof.end();
            return;
        }
        int m = split(i0, i1);
        trtri(m, i1);
        View L21 = L.block(m, i0, i1 - m, m - i0);
        trmm_n(m, i1, L21, -1.0);
        solve_bwd(i0, m, L21.T());
        trtri(i0, m);
    }
    // lower(M[i0:i1, i0:i1]) := lower(M^T * M)
    void lauum(int i0, int i1) {
        if (one_tile(i0, i1)) {
            int  c = i1 - i0;
            View Wt = winv(i0, c).T();
            gemm(View{diag_scratch, diag_ld, c, c, false}, Wt, Wt, 1.0, 0.0, CURFP_OZ_T_DIAG_INNER);
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_tri_set(L.block(i0, i0, c, c), diag_scratch, diag_ld, s);
            prof.end();
            return;
        }
        int m = split(i0, i1), h = m - i0;
        lauum(i0, m);
        View M21 = L.block(m, i0, i1 - m, h);
        syrk_rec(L.block(i0, i0, h, h), M21.T(), 1.0, 1.0, 4096, CURFP_OZ_T_GEMM_OUTER, CURFP_OZ_T_DIAG_OUTER);
        trmm_t(m, i1, M21);
        lauum(m, i1);
    }
};

// A zero on the diagonal of the factor: the tile inverse reports it
void check_tiles(OzTri &z) {
    if (z.native_tiles()) return;
    std::vector<int> h(z.ninfo);
    OZ_CU(cudaMemcpy(h.data(), z.dinfo, sizeof(int) * z.ninfo, cudaMemcpyDeviceToHost));
    for (int v : h) if (v != 0) throw OzError{CURFP_STATUS_EXECUTION_FAILED};
}

}  // namespace

extern "C" curfpStatus_t curfpDpftrsOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                                       int nrhs, const double *A, double *B, int ldb, const curfpOzOpts_t *opts) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || nrhs < 0 || ldb < std::max(1, n)) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0 || nrhs == 0) return CURFP_STATUS_SUCCESS;
    if (nrhs < auto_min_rhs(oo, 128, 64))
        return oz_native(handle, oo, [&] { return curfpDpftrs(handle, transr, uplo, n, nrhs, A, B, ldb); });
    if (oo.inner_nb == 0) oo.inner_nb = 512;
    if (oo.inner_nb < 0) return CURFP_STATUS_INVALID_VALUE;

    return oz_run<OzTri>(
        handle, oo, n,
        [&](OzTri &z) {
            z.L.init(transr, uplo, n, A);
            z.nb = std::min(oo.inner_nb, n);
            if (!z.native_tiles()) z.alloc_tiles();
            z.alloc_tmp(z.nb, nrhs);
        },
        [&](OzTri &z) {
            View X{B, ldb, n, nrhs, false};
            if (!z.native_tiles()) z.invert_tiles();
            z.solve_fwd(0, n, X);
            z.solve_bwd(0, n, X);
        },
        [](OzTri &z) { check_tiles(z); });
}

extern "C" curfpStatus_t curfpDpftriOz(curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n,
                                       double *arf, const curfpOzOpts_t *opts) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0) return CURFP_STATUS_SUCCESS;
    if (oo.inner_nb == 0) oo.inner_nb = n < 16384 ? 512 : 1024;
    if (oo.inner_nb < 0) return CURFP_STATUS_INVALID_VALUE;
    oo.trsm_mode = CURFP_OZ_TRSM_INVERSE;  // the tile inverses are part of the result

    return oz_run<OzInv>(
        handle, oo, n,
        [&](OzInv &z) {
            z.L.init(transr, uplo, n, arf);
            z.nb = std::min(oo.inner_nb, n);
            z.alloc_tiles();
            z.alloc_tmp(z.nb, n);
            z.alloc_diag(z.nb);
        },
        [&](OzInv &z) {
            z.invert_tiles();
            z.trtri(0, n);
            z.lauum(0, n);
        },
        [](OzInv &z) { check_tiles(z); });
}

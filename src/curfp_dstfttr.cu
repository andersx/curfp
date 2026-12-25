/*
 * curfpDstfttr — Copy triangular matrix from RFP format to standard full format
 *               (double precision)
 *
 * Double-precision copy of curfp_stfttr.cu: float -> double,
 * sizeof(float) -> sizeof(double). Index arithmetic is identical.
 */

#include "curfp_internal.h"

#define TX 32
#define TY 8

static __global__ void k_dstfttr(
    const double * __restrict__ arf,
    double       * __restrict__ A,
    int n, int lda,
    int nisodd, int normaltransr, int lower,
    int n1, int n2, int nk, long nt)
{
    int col = blockIdx.x * TX + threadIdx.x;
    int row = blockIdx.y * TY + threadIdx.y;

    if (col >= n || row >= n) return;

    if (lower) {
        if (col > row) return;
    } else {
        if (row > col) return;
    }

    long arf_idx = -1;

    if (nisodd) {
        if (normaltransr) {
            if (lower) {
                if (col >= n1 && row >= n2) {
                    arf_idx = (long)(row - n2) * n + (col - n1);
                } else {
                    arf_idx = (long)col * n + row;
                }
            } else {
                if (col >= n1) {
                    long ij0 = (long)nt - (long)(n - col) * n;
                    arf_idx = ij0 + row;
                } else {
                    long ij0 = (long)nt - (long)(n2 - row) * n;
                    arf_idx = ij0 + (long)(n1 + 1 + col);
                }
            }
        } else {
            if (lower) {
                if (col < n1) {
                    arf_idx = (long)row * n1 + col;
                } else {
                    arf_idx = (long)(col - n1) * n1 + (row - n1 + 1);
                }
            } else {
                if (col >= n1 && row <= n1) {
                    arf_idx = (long)row * n2 + (col - n1);
                } else if (col < n1) {
                    arf_idx = (long)(n1 + 1) * n2 + (long)col * (n1 + 1) + row;
                } else {
                    long ij1 = (long)(n1 + 1) * n2 + (long)(row - n2) * (n1 + 1);
                    arf_idx = ij1 + (row - n2 + 1) + (col - row);
                }
            }
        }
    } else {
        if (normaltransr) {
            if (lower) {
                if (col >= nk) {
                    arf_idx = (long)(row - nk) * (n + 1) + (col - nk);
                } else {
                    arf_idx = (long)col * (n + 1) + row + 1;
                }
            } else {
                if (col >= nk) {
                    arf_idx = (long)nt - (long)(n + 1) * (n - col) + row;
                } else {
                    arf_idx = (long)nt - (long)(n + 1) * (nk - row) + (nk + 1 + col);
                }
            }
        } else {
            if (lower) {
                if (col == nk && row >= nk) {
                    arf_idx = row - nk;
                } else if (col < nk) {
                    arf_idx = (long)nk * (row + 1) + col;
                } else {
                    arf_idx = (long)nk * (col - nk) + (row - nk);
                }
            } else {
                if (col >= nk && row <= nk) {
                    arf_idx = (long)row * nk + (col - nk);
                } else if (col < nk) {
                    arf_idx = (long)nk * (nk + 1) + (long)col * nk + row;
                } else {
                    long ij1 = (long)nk * (nk + 1) + (long)(row - nk - 1) * nk;
                    arf_idx = ij1 + (row - nk) + (col - row);
                }
            }
        }
    }

    if (arf_idx >= 0)
        A[(long)row * lda + col] = arf[arf_idx];
}

extern "C"
curfpStatus_t curfpDstfttr(curfpHandle_t    handle,
                            curfpOperation_t transr,
                            curfpFillMode_t  uplo,
                            int              n,
                            const double    *arf,
                            double          *A,
                            int              lda)
{
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || lda < n) return CURFP_STATUS_INVALID_VALUE;
    if (n == 0) return CURFP_STATUS_SUCCESS;

    cudaStream_t stream;
    CURFP_CHECK_CUBLAS(cublasGetStream(handle->cublas, &stream));

    if (n == 1) {
        CURFP_CHECK_CUDA(cudaMemcpyAsync(A, arf, sizeof(double),
                                         cudaMemcpyDeviceToDevice, stream));
        return CURFP_STATUS_SUCCESS;
    }

    int nisodd       = n % 2;
    int normaltransr = (transr == CURFP_OP_N);
    int lower        = (uplo == CURFP_FILL_MODE_LOWER);

    int n1 = 0, n2 = 0, nk = 0;
    if (lower) { n2 = n / 2; n1 = n - n2; }
    else       { n1 = n / 2; n2 = n - n1; }
    if (!nisodd) nk = n / 2;
    long nt = (long)n * (n + 1) / 2;   /* overflows int from n = 46341 */

    dim3 block(TX, TY);
    dim3 grid((n + TX - 1) / TX, (n + TY - 1) / TY);

    k_dstfttr<<<grid, block, 0, stream>>>(
        arf, A, n, lda, nisodd, normaltransr, lower, n1, n2, nk, nt);

    cudaError_t ke = cudaGetLastError();
    if (ke != cudaSuccess) return CURFP_STATUS_EXECUTION_FAILED;

    return CURFP_STATUS_SUCCESS;
}

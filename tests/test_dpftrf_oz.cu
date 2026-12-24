/*
 * test_dpftrf_oz.cu — Correctness tests for curfpDpftrfOz.
 */
// Correctness tests for curfpDpftrfOz.
//  1. RFP index model (used by the tests' generators) vs the library's curfpDstrttf, all 8 variants.
//  2. curfpDpftrfOz vs the original curfpDpftrf, all 8 variants, many n, every diag/trsm mode,
//     tiny blocks (exercise every code path / n1 boundary) and default blocks.
//  3. info for a non-SPD matrix.
#include <cstring>

#include <algorithm>
#include <cmath>
#include <vector>

#include "rfp_oz_test_util.h"

static int fails = 0;
#define EXPECT(c, ...)                                  \
  do {                                                  \
    if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); ++fails; } \
  } while (0)

__global__ void k_dense_sym(double* A, int n) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < (long)n * n; t += (long)gridDim.x * blockDim.x) {
    int i = t % n, j = t / n, r = max(i, j), c = min(i, j);
    A[t] = 100000.0 * r + c + 1;
  }
}
__global__ void k_check_map(const double* arf, RfpMap M, int* bad) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < (long)M.n * M.n; t += (long)gridDim.x * blockDim.x) {
    int i = t % M.n, j = t / M.n;
    if (i < j) continue;
    if (arf[M.idx(i, j)] != 100000.0 * i + j + 1) atomicAdd(bad, 1);
  }
}

static const char* vname(curfpOperation_t tr, curfpFillMode_t ul) {
  static char b[8];
  snprintf(b, sizeof b, "%c%c", tr == CURFP_OP_N ? 'N' : 'T', ul == CURFP_FILL_MODE_LOWER ? 'L' : 'U');
  return b;
}

int main(int argc, char** argv) {
  // test_dpftrf_oz [quick|full] [layout 0..3]: one RFP layout only, to run the suite in parallel
  bool quick = argc > 1 && !strcmp(argv[1], "quick");
  int only = argc > 2 ? atoi(argv[2]) : -1;
  curfpHandle_t h;
  if (curfpCreate(&h) != CURFP_STATUS_SUCCESS) { printf("curfpCreate failed\n"); return 1; }
  curfpOperation_t trs[2] = {CURFP_OP_N, CURFP_OP_T};
  curfpFillMode_t uls[2] = {CURFP_FILL_MODE_LOWER, CURFP_FILL_MODE_UPPER};
  int* d_bad;
  CK(cudaMalloc(&d_bad, 4));

  // ---- 1. index model ----
  int map_ns[] = {1, 2, 3, 4, 7, 8, 33, 64, 65, 200, 201};
  int map_checks = 0;
  for (auto tr : trs) for (auto ul : uls) for (int n : map_ns) {
    double *A, *arf;
    CK(cudaMalloc(&A, 8l * n * n)); CK(cudaMalloc(&arf, 8l * n * (n + 1) / 2));
    k_dense_sym<<<256, 256>>>(A, n);
    EXPECT(curfpDstrttf(h, tr, ul, n, A, n, arf) == CURFP_STATUS_SUCCESS, "strttf");
    CK(cudaMemset(d_bad, 0, 4));
    k_check_map<<<256, 256>>>(arf, RfpMap(n, tr, ul), d_bad);
    int bad; CK(cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost));
    EXPECT(bad == 0, "index model %s n=%d: %d mismatches", vname(tr, ul), n, bad);
    map_checks++;
    cudaFree(A); cudaFree(arf);
  }
  printf("index model: %d variant/n combinations checked, %s\n", map_checks, fails ? "FAILURES" : "ok");

  // ---- 2. factorization vs original ----
  struct Cfg { int NB, nb, leaf, tile; size_t ws; };
  std::vector<Cfg> cfgs = {{128, 32, 8, 16, 0}, {96, 40, 16, 24, 0}, {4096, 1024, 256, 1024, 0},
                           {4096, 512, 256, 1024, (size_t)160 << 20}};  // small workspace: GEMMs get split
  std::vector<int> ns = quick ? std::vector<int>{1, 2, 5, 64, 65, 301, 1001}
                              : std::vector<int>{1, 2, 3, 5, 64, 65, 127, 300, 301, 1000, 1001, 2049, 2500, 5001};
  double worst = 0;
  int runs = 0;
  double* X;  // kernel points
  CK(cudaMalloc(&X, 8l * KD * 6000));
  k_points<<<(6000 + 255) / 256, 256>>>(X, 6000, 7);
  for (auto tr : trs) for (auto ul : uls) for (int n : ns) {
    if (only >= 0 && only != 2 * (tr == trs[1]) + (ul == uls[1])) continue;
    RfpMap M(n, tr, ul);
    size_t sz = (size_t)n * (n + 1) / 2;
    double *a0, *aref, *aoz;
    CK(cudaMalloc(&a0, 8 * sz)); CK(cudaMalloc(&aref, 8 * sz)); CK(cudaMalloc(&aoz, 8 * sz));
    MatGen G{0, 1e-3, 1.0 / (2 * 0.3 * 0.3), X, n};  // Gaussian kernel + 1e-3 I
    k_fill_rfp<<<1024, 256>>>(a0, M, G);
    CK(cudaMemcpy(aref, a0, 8 * sz, cudaMemcpyDeviceToDevice));
    int info_ref = -1;
    EXPECT(curfpDpftrf(h, tr, ul, n, aref, &info_ref) == CURFP_STATUS_SUCCESS && info_ref == 0, "ref dpftrf n=%d", n);
    std::vector<double> href(sz), hoz(sz);
    CK(cudaMemcpy(href.data(), aref, 8 * sz, cudaMemcpyDeviceToHost));
    double lmax = 0;
    for (double v : href) lmax = std::max(lmax, fabs(v));
    for (auto& c : cfgs)
      for (int diag = 0; diag < 5; ++diag)
        for (int trsm = 0; trsm < 5; ++trsm)
          for (int emu = 0; emu < 2; ++emu)
          for (int right = 0; right < 2; ++right)
          for (int la = 0; la < 2; ++la) {
            if (la && !(right && trsm == 2)) continue;
            if (c.ws && !(emu && right && (diag == 0 || diag == 1) && trsm == 2)) continue;
            if (right && (trsm == 4 || (quick && emu && !c.ws && !la))) continue;
            if (quick && (diag != 1 && diag != 3 && diag != 4) && trsm != 1 && trsm != 4) continue;
            if (c.NB == 4096 && n < 2000 && (diag || trsm)) continue;
            curfpOzOpts_t o;
            curfpOzOptsDefault(&o);
            o.outer_nb = c.NB; o.inner_nb = c.nb; o.trsm_leaf = c.leaf; o.diag_tile = c.tile;
            o.diag_mode = diag; o.trsm_mode = trsm; o.emulate = emu; o.inner_right = right;
            o.lookahead = la; o.workspace_bytes = c.ws;
            CK(cudaMemcpy(aoz, a0, 8 * sz, cudaMemcpyDeviceToDevice));
            int info = -1;
            curfpStatus_t st = curfpDpftrfOz(h, tr, ul, n, aoz, &info, &o);
            EXPECT(st == CURFP_STATUS_SUCCESS && info == 0, "oz status=%d info=%d %s n=%d", (int)st, info, vname(tr, ul), n);
            CK(cudaMemcpy(hoz.data(), aoz, 8 * sz, cudaMemcpyDeviceToHost));
            double md = 0;
            for (size_t q = 0; q < sz; ++q) md = std::max(md, fabs(hoz[q] - href[q]));
            double rel = md / lmax;
            worst = std::max(worst, rel);
            runs++;
            // both are backward stable; factors of this (cond ~1e3..1e6) kernel agree to ~cond*u
            EXPECT(rel < 1e-8 && rel == rel, "%s n=%d NB=%d nb=%d diag=%d trsm=%d emu=%d right=%d la=%d ws=%zu: max|L_oz-L_ref|/max|L| = %.2e",
                   vname(tr, ul), n, c.NB, c.nb, diag, trsm, emu, right, la, c.ws, rel);
          }
    cudaFree(a0); cudaFree(aref); cudaFree(aoz);
  }
  printf("factorization: %d runs vs curfpDpftrf, worst max|diff|/max|L| = %.2e, %s\n", runs, worst,
         fails ? "FAILURES" : "ok");

  // ---- 3. info on a non-SPD matrix ----
  for (auto tr : trs) for (auto ul : uls) for (int n : {301, 1000}) for (int bad_at : {0, 37, 150, n - 1}) {
    RfpMap M(n, tr, ul);
    size_t sz = (size_t)n * (n + 1) / 2;
    double *a, *b;
    CK(cudaMalloc(&a, 8 * sz)); CK(cudaMalloc(&b, 8 * sz));
    MatGen G{1, 0, 0, nullptr, n};
    k_fill_rfp<<<1024, 256>>>(a, M, G);
    double neg = -1.0;
    CK(cudaMemcpy(a + M.idx(bad_at, bad_at), &neg, 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b, a, 8 * sz, cudaMemcpyDeviceToDevice));
    int i1 = -1, i2 = -1;
    curfpDpftrf(h, tr, ul, n, a, &i1);
    curfpOzOpts_t o; curfpOzOptsDefault(&o); o.outer_nb = 128; o.inner_nb = 32;
    double* c;
    CK(cudaMalloc(&c, 8 * sz));
    for (int variant = 0; variant < 3; ++variant) {  // 0: default, 1: look-ahead, 2: small-n path
      o.lookahead = variant == 1; o.small_n = variant == 2 ? n + 1 : 0;
      CK(cudaMemcpy(c, b, 8 * sz, cudaMemcpyDeviceToDevice));
      i2 = -1;
      curfpDpftrfOz(h, tr, ul, n, c, &i2, &o);
      EXPECT(i2 == bad_at + 1 && i1 == i2, "info %s n=%d bad=%d variant=%d: ref=%d oz=%d", vname(tr, ul), n, bad_at, variant, i1, i2);
    }
    cudaFree(c);
    EXPECT(curfpOzReleaseCache(h) == CURFP_STATUS_SUCCESS, "release cache");
    cudaFree(a); cudaFree(b);
  }
  printf("info: %s\n", fails ? "FAILURES" : "ok");
  printf("%s (%d failures)\n", fails ? "TESTS FAILED" : "ALL TESTS PASSED", fails);
  curfpDestroy(h);
  return fails ? 1 : 0;
}

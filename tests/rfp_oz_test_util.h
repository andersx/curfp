// Test utilities for curfpDpftrfOz: RFP index model and SPD test matrices generated in place.
#pragma once
#include <curand_kernel.h>

#include <vector>

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#ifndef CK
#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)
#endif
#include "curfp.h"
#include "curfp_dpftrf_params.h"

// Map logical lower element (i >= j) of the full symmetric matrix to its RFP array offset.
// Built from the same partition table as curfpDpftrf; validated against curfpDstrttf in tests.
struct RfpMap {
  int n, n1;
  long off11, ld11, off21, ld21, off22, ld22;
  bool t11, t21, t22;
  RfpMap(int n_, curfpOperation_t transr, curfpFillMode_t uplo) : n(n_) {
    int normaltransr = transr == CURFP_OP_N, lower = uplo == CURFP_FILL_MODE_LOWER, nisodd = n % 2;
    int a = 0, b = 0, nk = 0;
    if (nisodd) {
      if (lower) { b = n / 2; a = n - b; } else { a = n / 2; b = n - a; }
    } else { nk = n / 2; a = nk; b = nk; }
    dpftrf_params_t p;
    get_dpftrf_params(nisodd, normaltransr, lower, n, a, b, nk, &p);
    n1 = p.dim11;
    off11 = p.off11; ld11 = p.lda11; t11 = p.fill11 == CUBLAS_FILL_MODE_UPPER;
    off21 = p.trsm_b_off; ld21 = p.trsm_ldb; t21 = p.trsm_side == CUBLAS_SIDE_LEFT;
    off22 = p.off22; ld22 = p.lda22; t22 = p.fill22 == CUBLAS_FILL_MODE_UPPER;
  }
  __host__ __device__ long idx(int i, int j) const {  // requires i >= j
    if (j >= n1) { int r = i - n1, c = j - n1; return off22 + (t22 ? c + (long)r * ld22 : r + (long)c * ld22); }
    if (i >= n1) { int r = i - n1; return off21 + (t21 ? j + (long)r * ld21 : r + (long)j * ld21); }
    return off11 + (t11 ? j + (long)i * ld11 : i + (long)j * ld11);
  }
};

// ---------------------------------------------------------------------------- test matrices
// kind 0: Gaussian kernel  A_ij = exp(-|x_i - x_j|^2 / (2 s^2)) + lambda * delta_ij   (x_i in [0,1]^D)
// kind 1: random symmetric in (-0.5,0.5), diagonal n/2 (diagonally dominant, well conditioned)
// kind 2: kind 1 scaled to d_i * A_ij * d_j, d_i = 10^(lambda * u_i), u_i pseudo-random in (-0.5,0.5)
constexpr int KD = 4;
struct MatGen {
  int kind;
  double lambda, inv2s2;
  const double* X;  // n x KD points (device)
  int n;
  __host__ __device__ static double scale(double decades, int i) {
    uint32_t h = (uint32_t)i * 2654435761u;
    h ^= h >> 15;
    return exp(2.302585092994046 * decades * ((h * 2246822519u) / 4294967296.0 - 0.5));
  }
  __host__ __device__ double operator()(int i, int j) const {
    if (kind == 0) {
      double d2 = 0;
      for (int d = 0; d < KD; ++d) { double t = X[i * KD + d] - X[j * KD + d]; d2 += t * t; }
      return exp(-d2 * inv2s2) + (i == j ? lambda : 0.0);
    }
    int r = i > j ? i : j, c = i > j ? j : i;
    uint64_t x = ((uint64_t)r << 32 | (uint32_t)c) + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    double v = ((x >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
    v = i == j ? 0.5 * n + v : v;
    return kind == 2 ? v * scale(lambda, i) * scale(lambda, j) : v;
  }
};

__global__ void k_points(double* X, int n, uint64_t seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  curandStatePhilox4_32_10_t st;
  curand_init(seed, i, 0, &st);
  for (int d = 0; d < KD; ++d) X[i * KD + d] = curand_uniform_double(&st);
}
// Fill RFP array: one thread per (i, j>=...) via column-wise grid-stride
__global__ void k_fill_rfp(double* arf, RfpMap M, MatGen G) {
  long total = (long)M.n * (M.n + 1) / 2;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
    // t -> (i, j) lower, column-major packed order: column j has n - j entries
    // invert: find j with cum(j) <= t < cum(j+1), cum(j) = j*n - j*(j-1)/2
    double nn = M.n + 0.5;
    int j = (int)floor(nn - sqrt(nn * nn - 2.0 * (double)t));
    if (j < 0) j = 0;
    while (j > 0 && (long)j * M.n - (long)j * (j - 1) / 2 > t) --j;
    while ((long)(j + 1) * M.n - (long)(j + 1) * j / 2 <= t) ++j;
    long cj = (long)j * M.n - (long)j * (j - 1) / 2;
    int i = j + (int)(t - cj);
    arf[M.idx(i, j)] = G(i, j);
  }
}
__global__ void k_fill_dense(double* A, int n, MatGen G) {
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < (long)n * n; t += (long)gridDim.x * blockDim.x) {
    int i = t % n, j = t / n;
    A[t] = G(i, j);
  }
}


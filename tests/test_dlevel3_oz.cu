/*
 * test_dlevel3_oz.cu — curfpDsfrkOz, curfpDsfr2kOz, curfpDsfmmOz, curfpDpftrsOz, curfpDpftriOz against
 * the native routines, plus Cholesky on badly scaled matrices.
 *
 *   test_dlevel3_oz [routine|all] [quick]     routine: sfrk sfr2k sfmm pftrs pftri pftrf api
 *
 * Every comparison is componentwise: |difference| / (sum of the absolute values of the terms), where
 * the denominator comes from running the native routine on absolute values. Buffers have guard zones
 * and padded leading dimensions that must stay untouched.
 *
 * Fixed precision is a user's choice that is only accurate on well-scaled data: fixed 55-bit solves,
 * inverses and factorizations of matrices scaled over 8 decades are reported, not enforced (errors
 * around 1e-8 there, against 1e-16 with automatic precision, which must always pass).
 */
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "rfp_oz_test_util.h"

static int fails = 0, runs = 0;
static double worst = 0, worst_fixed = 0;
#define EXPECT(c, ...)                                                 \
  do {                                                                 \
    if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); ++fails; } \
  } while (0)
#define OK(x) do { int s_ = (int)(x); EXPECT(s_ == CURFP_STATUS_SUCCESS, "status %d from line %d: %s", s_, __LINE__, #x); } while (0)

typedef std::vector<double> Vec;
static const double GUARD = 1.2345e77;
static const size_t G = 64;  // guard doubles on both sides

struct Buf {  // device copy of a host vector, with guard zones
  double* base; size_t n;
  explicit Buf(const Vec& v) : n(v.size()) {
    Vec h(n + 2 * G, GUARD);
    std::copy(v.begin(), v.end(), h.begin() + G);
    CK(cudaMalloc(&base, 8 * h.size()));
    CK(cudaMemcpy(base, h.data(), 8 * h.size(), cudaMemcpyHostToDevice));
  }
  ~Buf() { cudaFree(base); }
  double* p() { return base + G; }
  Vec get(const char* what) {
    Vec h(n + 2 * G);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), base, 8 * h.size(), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (size_t i = 0; i < G; ++i) ok = ok && h[i] == GUARD && h[n + G + i] == GUARD;
    EXPECT(ok, "%s: guard zone overwritten", what);
    return Vec(h.begin() + G, h.end() - G);
  }
};

static uint64_t rs = 88172645463325252ull;
static double rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0) - 0.5; }
// rows x cols matrix with leading dimension ld (padding = GUARD); decades > 0 scales rows and columns
static Vec rect(int rows, int cols, int ld, double decades = 0) {
  Vec v((size_t)ld * cols, GUARD);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      v[i + (size_t)j * ld] = rnd() * MatGen::scale(decades, i) * MatGen::scale(decades, j + 7919);
  return v;
}
static Vec tri(int n) { Vec v((size_t)n * (n + 1) / 2); for (auto& x : v) x = rnd(); return v; }
static Vec absv(Vec v) { for (auto& x : v) if (x != GUARD) x = fabs(x); return v; }

// max |a-b|/d over entries (padding must match exactly)
static double cmp(const Vec& a, const Vec& b, const Vec& d) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (b[i] == GUARD) { if (a[i] != GUARD) return INFINITY; continue; }
    double e = fabs(a[i] - b[i]);
    if (!(e <= std::numeric_limits<double>::max())) return INFINITY;
    if (e > 0) m = std::max(m, d[i] > 0 ? e / d[i] : INFINITY);
  }
  return m;
}

struct Var { curfpOperation_t tr; curfpFillMode_t ul; const char* name; };
static const Var vars[4] = {{CURFP_OP_N, CURFP_FILL_MODE_LOWER, "N/L"}, {CURFP_OP_N, CURFP_FILL_MODE_UPPER, "N/U"},
                            {CURFP_OP_T, CURFP_FILL_MODE_LOWER, "T/L"}, {CURFP_OP_T, CURFP_FILL_MODE_UPPER, "T/U"}};
struct Cfg { const char* name; int tile, nb, bits; size_t ws; int emulate, trsm; };
static const Cfg cfgs[] = {
    {"default", 0, 0, -1, 0, 1, -1},
    {"tiny-tiles", 48, 40, 0, 0, 1, -1},
    {"55-bit", 512, 256, 55, 0, 1, -1},
    {"small-ws", 1024, 512, 0, (size_t)96 << 20, 1, -1},
    {"native-gemm", 200, 100, 0, 0, 0, CURFP_OZ_TRSM_NATIVE},
};
static curfpOzOpts_t opt(const Cfg& c) {
  curfpOzOpts_t o;
  curfpOzOptsDefault(&o);
  if (c.tile) o.outer_nb = c.tile;
  if (c.nb) o.inner_nb = c.nb;
  o.mantissa_bits = c.bits;
  o.workspace_bytes = c.ws;
  o.emulate = c.emulate;
  if (c.trsm >= 0) o.trsm_mode = c.trsm;
  o.min_rhs = 0;
  return o;
}
static std::vector<int> sizes(bool quick) {
  return quick ? std::vector<int>{1, 2, 3, 65, 700, 1601} : std::vector<int>{1, 2, 3, 4, 7, 64, 65, 333, 1000, 1601, 2600, 3001};
}
// Configurations differ only in tiling and precision, so large n runs a rotating subset
static bool skip(int n, int ci, int salt) { return n > 1200 && (ci + salt + n) % 5 > 1; }
static double tol(int n, int k) { return 4e-16 * (8 + sqrt((double)n + k)); }

#define CHECK(err, t, fmt, ...)                                                             \
  do {                                                                                      \
    double e_ = (err), t_ = (t);                                                            \
    runs++; worst = std::max(worst, e_);                                                    \
    EXPECT(e_ <= t_, fmt ": error %.2e > %.2e", __VA_ARGS__, e_, t_);                       \
  } while (0)

static bool unprotected(const Cfg& c, int kind) { return c.bits > 0 && kind == 2; }
#define CHECK_SCALED(cfg, kind, err, t, ...)                                                \
  do {                                                                                      \
    double q_ = (err);                                                                      \
    if (unprotected(cfg, kind)) {                                                           \
      runs++; worst_fixed = std::max(worst_fixed, q_);                                      \
      EXPECT(q_ < 1e-3, "fixed precision on scaled data: %.2e", q_);                        \
    } else CHECK(q_, t, __VA_ARGS__);                                                       \
  } while (0)

static void test_rank(curfpHandle_t h, bool quick, bool two) {
  for (int n : sizes(quick)) for (int vi = 0; vi < 4; ++vi) for (int t = 0; t < 2; ++t) {
    const Var& v = vars[vi];
    int ks[3] = {0, 37, n > 600 ? 1100 : n};
    for (int kk = 0; kk < 3; ++kk) {
      int k = ks[kk];
      if (n > 1200 && kk < 2 && vi != t) continue;
      double dec = kk == 2 && (vi + t) % 2 ? 6 : 0;
      int rows = t ? k : n, cols = t ? n : k, lda = std::max(rows, 1) + 3, ldb = std::max(rows, 1) + 5;
      double al = -0.7, be = (kk + vi) % 3 == 0 ? 0.0 : ((kk + vi) % 3 == 1 ? 1.0 : 0.3), aal = fabs(al), abe = fabs(be);
      Vec A = rect(rows, cols, lda, dec), B = rect(rows, cols, ldb, dec), C = tri(n);
      if (be == 0.0 && k > 0) for (auto& x : C) x = NAN;  // beta = 0 must not read C
      Buf dA(A), dB(B), dR(C), dDA(absv(A)), dDB(absv(B)), dD(absv(C));
      curfpOperation_t op = t ? CURFP_OP_T : CURFP_OP_N;
      if (two) {
        OK(curfpDsfr2k(h, v.tr, v.ul, op, n, k, &al, dA.p(), lda, dB.p(), ldb, &be, dR.p()));
        OK(curfpDsfr2k(h, v.tr, v.ul, op, n, k, &aal, dDA.p(), lda, dDB.p(), ldb, &abe, dD.p()));
      } else {
        OK(curfpDsfrk(h, v.tr, v.ul, op, n, k, &al, dA.p(), lda, &be, dR.p()));
        OK(curfpDsfrk(h, v.tr, v.ul, op, n, k, &aal, dDA.p(), lda, &abe, dD.p()));
      }
      Vec R = dR.get("ref"), D = dD.get("den");
      for (int ci = 0; ci < 5; ++ci) {
        if (skip(n, ci, vi + 2 * t + kk)) continue;
        if (cfgs[ci].tile == 48 && n > 1200) continue;
        curfpOzOpts_t o = opt(cfgs[ci]);
        Buf X(C);
        if (two) OK(curfpDsfr2kOz(h, v.tr, v.ul, op, n, k, &al, dA.p(), lda, dB.p(), ldb, &be, X.p(), &o));
        else     OK(curfpDsfrkOz(h, v.tr, v.ul, op, n, k, &al, dA.p(), lda, &be, X.p(), &o));
        CHECK(cmp(X.get("sfrk"), R, D), tol(n, k), "%s %s trans=%d n=%d k=%d beta=%g scaled=%g %s", two ? "sfr2k" : "sfrk",
              v.name, t, n, k, be, dec, cfgs[ci].name);
      }
      EXPECT(dA.get("A") == A && dB.get("B") == B, "input changed");
    }
  }
}

static void test_sfmm(curfpHandle_t h, bool quick) {
  for (int na : sizes(quick)) for (int vi = 0; vi < 4; ++vi) for (int left = 0; left < 2; ++left) {
    const Var& v = vars[vi];
    for (int nrhs : {1, 45, 1030}) {
      if (nrhs > 100 && na < 600) continue;
      if (na > 1200 && nrhs < 100 && vi != left) continue;
      int m = left ? na : nrhs, n = left ? nrhs : na, ldb = m + 3, ldc = m + 1;
      double dec = (vi + left) % 2 ? 6 : 0, al = 1.3, be = (vi + nrhs) % 3 == 0 ? 0.0 : -0.4, abe = fabs(be);
      Vec A = tri(na), B = rect(m, n, ldb, dec), C = rect(m, n, ldc);
      if (be == 0.0) for (auto& x : C) if (x != GUARD) x = NAN;
      Buf dA(A), dB(B), dR(C), dDA(absv(A)), dDB(absv(B)), dD(absv(C));
      curfpSideMode_t sd = left ? CURFP_SIDE_LEFT : CURFP_SIDE_RIGHT;
      OK(curfpDsfmm(h, v.tr, v.ul, sd, m, n, &al, dA.p(), dB.p(), ldb, &be, dR.p(), ldc));
      OK(curfpDsfmm(h, v.tr, v.ul, sd, m, n, &al, dDA.p(), dDB.p(), ldb, &abe, dD.p(), ldc));
      Vec R = dR.get("ref"), D = dD.get("den");
      for (int ci = 0; ci < 5; ++ci) {
        if (skip(na, ci, vi + 2 * left + nrhs)) continue;
        if (cfgs[ci].tile == 48 && na > 1200) continue;
        curfpOzOpts_t o = opt(cfgs[ci]);
        Buf X(C);
        OK(curfpDsfmmOz(h, v.tr, v.ul, sd, m, n, &al, dA.p(), dB.p(), ldb, &be, X.p(), ldc, &o));
        CHECK(cmp(X.get("sfmm"), R, D), tol(na, 0), "sfmm %s left=%d n=%d nrhs=%d beta=%g scaled=%g %s", v.name, left, na,
              nrhs, be, dec, cfgs[ci].name);
      }
      EXPECT(dA.get("A") == A && dB.get("B") == B, "input changed");
    }
  }
}

static double *g_X;
static MatGen gen(int kind, int n) { return kind ? MatGen{kind, 8.0, 0, nullptr, n} : MatGen{0, 1e-3, 1.0 / (2 * 0.3 * 0.3), g_X, n}; }
static Vec spd(const Var& v, int n, int kind) {
  Vec a((size_t)n * (n + 1) / 2);
  Buf d(a);
  if (!g_X) { CK(cudaMalloc(&g_X, 8 * 4096 * KD)); k_points<<<64, 64>>>(g_X, 4096, 42); }
  k_fill_rfp<<<256, 256>>>(d.p(), RfpMap(n, v.tr, v.ul), gen(kind, n));
  return d.get("spd");
}
// componentwise residual max |A X - B| / (|A| |X| + |B|) through the native curfpDsfmm
static double resid(curfpHandle_t h, const Var& v, int n, int nrhs, const Vec& A, const Vec& X, const Vec& B, int ld) {
  double one = 1, mone = -1;
  Buf dA(A), dX(X), R(B), aA(absv(A)), aX(absv(X)), D(absv(B));
  OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, dA.p(), dX.p(), ld, &mone, R.p(), ld));
  OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, aA.p(), aX.p(), ld, &one, D.p(), ld));
  Vec r = R.get("r"), d = D.get("d");
  double m = 0;
  for (int j = 0; j < nrhs; ++j) for (int i = 0; i < n; ++i) {
    size_t q = i + (size_t)j * ld;
    if (!(fabs(r[q]) <= std::numeric_limits<double>::max())) return INFINITY;
    if (r[q] != 0) m = std::max(m, fabs(r[q]) / d[q]);
  }
  return m;
}

static void test_pftrs(curfpHandle_t h, bool quick) {
  double ratio = 0;
  for (int n : sizes(quick)) for (int vi = 0; vi < 4; ++vi) for (int kind = 0; kind < 3; ++kind) {
    const Var& v = vars[vi];
    if (n > 1200 && kind != vi % 3 && quick) continue;
    Vec A = spd(v, n, kind);
    Buf dL(A);
    int info = -1;
    OK(curfpDpftrf(h, v.tr, v.ul, n, dL.p(), &info));
    EXPECT(info == 0, "pftrf info %d", info);
    Vec L = dL.get("L");
    for (int nrhs : {1, 45, 1030}) {
      if (nrhs > 100 && n < 600) continue;
      int ld = n + 3;
      Vec B = rect(n, nrhs, ld);
      if (kind == 2) for (int j = 0; j < nrhs; ++j) for (int i = 0; i < n; ++i) B[i + (size_t)j * ld] *= MatGen::scale(8.0, i);
      Buf R(B);
      OK(curfpDpftrs(h, v.tr, v.ul, n, nrhs, dL.p(), R.p(), ld));
      double ref = resid(h, v, n, nrhs, A, R.get("ref"), B, ld);
      for (int ci = 0; ci < 5; ++ci) {
        if (skip(n, ci, vi + nrhs + kind)) continue;
        curfpOzOpts_t o = opt(cfgs[ci]);
        Buf X(B);
        OK(curfpDpftrsOz(h, v.tr, v.ul, n, nrhs, dL.p(), X.p(), ld, &o));
        Vec x = X.get("X");
        bool pad = true;
        for (int j = 0; j < nrhs; ++j) for (int i = n; i < ld; ++i) pad = pad && x[i + (size_t)j * ld] == GUARD;
        EXPECT(pad, "pftrs padding overwritten");
        double e = resid(h, v, n, nrhs, A, x, B, ld);
        if (ref > 1e-17 && !unprotected(cfgs[ci], kind)) ratio = std::max(ratio, e / ref);
        CHECK_SCALED(cfgs[ci], kind, e, std::max(20 * ref, tol(n, 0)), "pftrs %s n=%d nrhs=%d kind=%d %s (native %.1e)", v.name, n, nrhs, kind, cfgs[ci].name, ref);
      }
    }
    EXPECT(dL.get("L") == L, "factor changed");
  }
  printf("pftrs: worst residual relative to native's: %.2f\n", ratio);
}

static void test_pftri(curfpHandle_t h, bool quick) {
  double ratio = 0;
  for (int n : sizes(quick)) for (int vi = 0; vi < 4; ++vi) for (int kind = 0; kind < 3; ++kind) {
    const Var& v = vars[vi];
    if (n > 1200 && kind != vi % 3 && quick) continue;
    Vec A = spd(v, n, kind);
    int info = -1, ld = n, nrhs = 8;
    Buf dL(A);
    OK(curfpDpftrf(h, v.tr, v.ul, n, dL.p(), &info));
    Vec L = dL.get("L"), B = rect(n, nrhs, ld);
    if (kind == 2) for (int j = 0; j < nrhs; ++j) for (int i = 0; i < n; ++i) B[i + (size_t)j * ld] *= MatGen::scale(8.0, i);
    // residual of A * (Ainv * B) - B, relative to |A| |Ainv| |B|
    auto err = [&](const Vec& Ai) {
      double one = 1, zero = 0, mone = -1;
      Buf dA(A), dI(Ai), dB(B), Y(B), R(B), aA(absv(A)), aI(absv(Ai)), aB(absv(B)), aY(B), D(absv(B));
      OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, dI.p(), dB.p(), ld, &zero, Y.p(), ld));
      OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, dA.p(), Y.p(), ld, &mone, R.p(), ld));
      OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, aI.p(), aB.p(), ld, &zero, aY.p(), ld));
      OK(curfpDsfmm(h, v.tr, v.ul, CURFP_SIDE_LEFT, n, nrhs, &one, aA.p(), aY.p(), ld, &one, D.p(), ld));
      Vec zeros(B.size(), 0.0);
      return cmp(R.get("r"), zeros, D.get("d"));
    };
    Buf R(L);
    OK(curfpDpftri(h, v.tr, v.ul, n, R.p()));
    double ref = err(R.get("ref"));
    for (int ci = 0; ci < 5; ++ci) {
      if (skip(n, ci, vi + kind)) continue;
      curfpOzOpts_t o = opt(cfgs[ci]);
      Buf X(L);
      OK(curfpDpftriOz(h, v.tr, v.ul, n, X.p(), &o));
      double e = err(X.get("X"));
      if (ref > 1e-17 && !unprotected(cfgs[ci], kind)) ratio = std::max(ratio, e / ref);
      CHECK_SCALED(cfgs[ci], kind, e, std::max(20 * ref, tol(n, 0)), "pftri %s n=%d kind=%d %s (native %.1e)", v.name, n, kind, cfgs[ci].name, ref);
    }
  }
  printf("pftri: worst residual relative to native's: %.2f\n", ratio);
}

// Cholesky of D * A * D, D spanning 8 decades: L must agree with the native factor row by row
static void test_pftrf(curfpHandle_t h, bool quick) {
  for (int n : sizes(quick)) for (int vi = 0; vi < 4; ++vi) {
    const Var& v = vars[vi];
    Vec A = spd(v, n, 2);
    RfpMap M(n, v.tr, v.ul);
    Buf R(A);
    int info = -1;
    OK(curfpDpftrf(h, v.tr, v.ul, n, R.p(), &info));
    Vec r = R.get("ref"), d(A.size());
    for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) d[M.idx(i, j)] = sqrt(A[M.idx(i, i)]);
    for (int ci = 0; ci < 5; ++ci) {
      if (skip(n, ci, vi)) continue;
      curfpOzOpts_t o = opt(cfgs[ci]);
      Buf X(A);
      OK(curfpDpftrfOz(h, v.tr, v.ul, n, X.p(), &info, &o));
      EXPECT(info == 0, "pftrf info %d", info);
      CHECK_SCALED(cfgs[ci], 2, cmp(X.get("L"), r, d), 10 * tol(n, 0), "pftrf scaled %s n=%d %s", v.name, n, cfgs[ci].name);
    }
  }
}

static void test_api(curfpHandle_t h) {
  int ver = 0, bits = -1, info;
  OK(curfpGetCublasVersion(h, &ver));
  EXPECT(ver >= 130000, "cuBLAS version %d", ver);
  const int n = 1200;
  Vec A = spd(vars[0], n, 1);
  auto used = [&](int call_bits) {
    curfpOzOpts_t o; curfpOzStats_t s;
    curfpOzOptsDefault(&o);
    o.mantissa_bits = call_bits; o.stats = &s;
    Buf X(A);
    OK(curfpDpftrfOz(h, CURFP_OP_N, CURFP_FILL_MODE_LOWER, n, X.p(), &info, &o));
    return s;
  };
  OK(curfpOzSetMantissaBits(h, 48));
  OK(curfpOzGetMantissaBits(h, &bits));
  EXPECT(bits == 48, "handle bits %d", bits);
  curfpOzStats_t a = used(-1), b = used(63), c = used(0);
  printf("api: cuBLAS %d; bits used: handle 48 -> %d, call 63 -> %d, call automatic -> %d-%d\n", ver, a.emu_bits_max,
         b.emu_bits_max, c.emu_bits_min, c.emu_bits_max);
  EXPECT(a.emu_bits_max == 48 && b.emu_bits_max == 63 && c.emu_bits_max > 48, "mantissa bits not applied");
  OK(curfpOzSetMantissaBits(h, 0));
  EXPECT(curfpOzSetMantissaBits(h, -3) == CURFP_STATUS_INVALID_VALUE, "negative bits accepted");
  // curfpSetEmulationMode's settings survive an Oz call: native results before and after are identical
  OK(curfpSetEmulationMode(h, 1, 1, 44));
  auto native = [&] {
    double one = 1, zero = 0;
    Vec v0 = tri(n), a0((size_t)n * n);
    for (size_t i = 0; i < a0.size(); ++i) a0[i] = sin((double)i);
    Buf dA(a0), C(v0);
    OK(curfpDsfrk(h, CURFP_OP_N, CURFP_FILL_MODE_LOWER, CURFP_OP_N, n, n, &one, dA.p(), n, &zero, C.p()));
    return C.get("C");
  };
  Vec x = native();
  used(63);
  EXPECT(native() == x, "an Oz call changed the handle's emulation settings");
  OK(curfpSetEmulationMode(h, 0, 0, 0));
  // singular factor
  Vec Z = A;
  Z[RfpMap(n, CURFP_OP_N, CURFP_FILL_MODE_LOWER).idx(700, 700)] = 0;
  Buf dZ(Z), dB(rect(n, 100, n));
  curfpOzOpts_t o; curfpOzOptsDefault(&o); o.min_rhs = 0;
  EXPECT(curfpDpftrsOz(h, CURFP_OP_N, CURFP_FILL_MODE_LOWER, n, 100, dZ.p(), dB.p(), n, &o) == CURFP_STATUS_EXECUTION_FAILED, "singular solve");
  EXPECT(curfpDpftriOz(h, CURFP_OP_N, CURFP_FILL_MODE_LOWER, n, dZ.p(), &o) == CURFP_STATUS_EXECUTION_FAILED, "singular inverse");
  runs += 8;
}

// Options, statistics and clean-up between calls that share a handle
static void test_options(curfpHandle_t h) {
  const int n = 1200, k = 1200;
  const double one = 1, zero = 0, two = 2;
  const auto N = CURFP_OP_N; const auto Lo = CURFP_FILL_MODE_LOWER;
  Vec a0((size_t)n * k), A = spd(vars[0], n, 1);
  for (size_t i = 0; i < a0.size(); ++i) a0[i] = sin((double)i);
  Buf dA(a0), C(tri(n));
  curfpOzOpts_t o; curfpOzStats_t s;

  // A call with statistics must not leave a pointer behind that later calls write to: fill the
  // memory freed by it with a pattern, and look for changes after a call without statistics
  curfpOzOptsDefault(&o); o.stats = &s;
  OK(curfpDsfrkOz(h, N, Lo, N, n, k, &one, dA.p(), n, &zero, C.p(), &o));
  EXPECT(s.emu_bits_max > 0, "no emulated GEMM");
  const int words = 1 << 16;  // size of the freed buffer
  std::vector<int*> bufs(128);
  for (int*& b : bufs) { CK(cudaMallocAsync((void**)&b, 4 * words, (cudaStream_t)0)); CK(cudaMemsetAsync(b, 0x5a, 4 * words, (cudaStream_t)0)); }
  curfpOzOptsDefault(&o);
  OK(curfpDsfrkOz(h, N, Lo, N, n, k, &one, dA.p(), n, &zero, C.p(), &o));
  int changed = 0;
  std::vector<int> v(words);
  for (int* b : bufs) {
    CK(cudaMemcpy(v.data(), b, 4 * words, cudaMemcpyDeviceToHost));
    for (int x : v) changed += x != 0x5a5a5a5a;
    CK(cudaFreeAsync(b, (cudaStream_t)0));
  }
  EXPECT(changed == 0, "a call without statistics overwrote %d words of foreign memory", changed);

  // Nothing to add: C is only scaled, and the statistics are still filled in
  for (int rank2 = 0; rank2 < 2; ++rank2) for (int kk : {0, k}) {
    Vec c0 = tri(n);
    Buf X(c0);
    memset(&s, 0x7f, sizeof(s));
    curfpOzOptsDefault(&o); o.stats = &s;
    const double al = kk ? 0.0 : 1.0;
    if (rank2) OK(curfpDsfr2kOz(h, N, Lo, N, n, kk, &al, dA.p(), n, dA.p(), n, &two, X.p(), &o));
    else       OK(curfpDsfrkOz(h, N, Lo, N, n, kk, &al, dA.p(), n, &two, X.p(), &o));
    for (double& x : c0) x *= 2;
    EXPECT(X.get("scaled") == c0, "k=%d alpha=%g: C not scaled", kk, al);
    EXPECT(s.calls[0] == 0 && s.total_seconds > 0 && s.total_seconds < 10, "k=%d: statistics not set", kk);
  }

  // Unknown modes and too large a workspace have their own error codes
  int info = 0;
  Buf M(A);
  for (int bad : {-1, 5}) {
    curfpOzOptsDefault(&o); o.trsm_mode = bad;
    EXPECT(curfpDpftrfOz(h, N, Lo, n, M.p(), &info, &o) == CURFP_STATUS_INVALID_VALUE, "trsm_mode %d accepted", bad);
    curfpOzOptsDefault(&o); o.diag_mode = bad;
    EXPECT(curfpDpftrfOz(h, N, Lo, n, M.p(), &info, &o) == CURFP_STATUS_INVALID_VALUE, "diag_mode %d accepted", bad);
  }
  curfpOzOptsDefault(&o); o.workspace_bytes = (size_t)1 << 42;
  EXPECT(curfpDpftrfOz(h, N, Lo, n, M.p(), &info, &o) == CURFP_STATUS_ALLOC_FAILED, "4 TiB workspace");

  // Each path uses the precision of the call, not what the handle was left with, and puts it back
  Buf R(A);
  OK(curfpDpftrf(h, N, Lo, n, R.p(), &info));
  Vec ref = R.get("native");
  auto err = [&](curfpOzOpts_t& op) {
    Buf X(A);
    OK(curfpDpftrfOz(h, N, Lo, n, X.p(), &info, &op));
    Vec x = X.get("L");
    double d = 0, m = 0;
    for (size_t i = 0; i < x.size(); ++i) { d = std::max(d, fabs(x[i] - ref[i])); m = std::max(m, fabs(ref[i])); }
    return d / m;
  };
  OK(curfpSetEmulationMode(h, 1, 0, 24));
  auto state = [&] {
    cublasMath_t m; cublasEmulationStrategy_t e; cudaEmulationMantissaControl c; int b = 0, f = 0;
    cusolverMathMode_t sm; cudaEmulationStrategy_t se; cudaEmulationMantissaControl_t sc; int sb = 0;
    OK(cublasGetMathMode(h->cublas, &m)); OK(cublasGetEmulationStrategy(h->cublas, &e));
    OK(cublasGetFixedPointEmulationMantissaControl(h->cublas, &c));
    OK(cublasGetFixedPointEmulationMaxMantissaBitCount(h->cublas, &b));
    OK(cublasGetFixedPointEmulationMantissaBitOffset(h->cublas, &f));
    OK(cusolverDnGetMathMode(h->cusolver, &sm)); OK(cusolverDnGetEmulationStrategy(h->cusolver, &se));
    OK(cusolverDnGetFixedPointEmulationMantissaControl(h->cusolver, &sc));
    OK(cusolverDnGetFixedPointEmulationMaxMantissaBitCount(h->cusolver, &sb));
    return std::vector<int>{(int)m, (int)e, (int)c, b, f, (int)sm, (int)se, (int)sc, sb};
  };
  const std::vector<int> before = state();
  for (int path = 0; path < 3; ++path) {  // 0: default, 1: emulated DTRSM, 2: the original routine
    curfpOzOptsDefault(&o);
    if (path == 1) { o.trsm_mode = CURFP_OZ_TRSM_EMU; o.diag_mode = CURFP_OZ_DIAG_GEMM_TRI; }
    if (path == 2) o.small_n = n + 1;
    o.mantissa_bits = 0;
    double e0 = err(o);
    o.mantissa_bits = 24;
    double e24 = err(o);
    printf("options: path %d, error against native: automatic %.1e, 24 bits %.1e\n", path, e0, e24);
    EXPECT(e0 < 1e-14, "path %d does not use automatic precision", path);
    EXPECT(e24 > 1e-13, "path %d ignores mantissa_bits", path);
    EXPECT(state() == before, "path %d changed the handle's emulation settings", path);
  }
  OK(curfpSetEmulationMode(h, 0, 0, 0));

  size_t bytes = 0;
  OK(curfpOzGetCacheSize(h, &bytes));
  EXPECT(bytes >= (size_t)1 << 30, "cache size %zu", bytes);
  OK(curfpOzReleaseCache(h));
  OK(curfpOzGetCacheSize(h, &bytes));
  EXPECT(bytes == 0, "cache size after release %zu", bytes);
  runs += 12;
}

int main(int argc, char** argv) {
  std::string what = argc > 1 ? argv[1] : "all";
  bool quick = argc > 2 || what == "quick";
  if (what == "quick") what = "all";
  bool all = what == "all";
  curfpHandle_t h;
  OK(curfpCreate(&h));
  if (all || what == "sfrk") test_rank(h, quick, false);
  if (all || what == "sfr2k") test_rank(h, quick, true);
  if (all || what == "sfmm") test_sfmm(h, quick);
  if (all || what == "pftrs") test_pftrs(h, quick);
  if (all || what == "pftri") test_pftri(h, quick);
  if (all || what == "pftrf") test_pftrf(h, quick);
  if (all || what == "api") test_api(h);
  if (all || what == "options") test_options(h);
  curfpDestroy(h);
  if (worst_fixed > 0) printf("fixed 55-bit on badly scaled data (not enforced): worst error %.2e\n", worst_fixed);
  printf("%s: %d runs, worst error %.2e, %s (%d failures)\n", what.c_str(), runs, worst, fails || !runs ? "TESTS FAILED" : "ALL TESTS PASSED", fails);
  return fails || !runs ? 1 : 0;
}

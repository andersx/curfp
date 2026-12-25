"""Argument checks, inferred dimensions, and use from several threads."""

import threading
import time

import pytest
import torch

import curfp

needs_oz = pytest.mark.skipif(not curfp.oz_available(), reason="cuBLAS too old for Ozaki-II")
OZ = [pytest.param(True, marks=needs_oz), False]
F64 = dict(dtype=torch.float64, device="cuda")


def rand(*shape, dtype=torch.float64, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(*shape, dtype=dtype, device="cuda", generator=g)


def fn(name, oz=False):
    return getattr(curfp, name + ("_oz" if oz else ""))


# ---------------------------------------------------------------------------
# Tensors that are too small must be refused: the C library would run past their end
# ---------------------------------------------------------------------------
N = 100
R = N * (N + 1) // 2


def cases(dt):
    t = lambda *s: torch.zeros(*s, dtype=dt, device="cuda")
    p = "s" if dt == torch.float32 else "d"
    pack, unpack = ("strttf", "stfttr") if p == "s" else ("dstrttf", "dstfttr")
    H, T, U, L = curfp._get_handle(), curfp.OP_T, curfp.FILL_UPPER, curfp.SIDE_LEFT
    yield p + "sfrk", lambda f: f(t(N // 2, 8), t(R))
    yield p + "sfrk", lambda f: f(t(N, 8), t(R - 1), n=N)
    yield p + "sfrk", lambda f: f(t(8, N // 2), t(R), trans="N")
    yield p + "sfrk_raw", lambda f: f(H, T, U, T, N, 8, 1.0, t(N - 1, 8), 8, 0.0, t(R))
    yield p + "sfr2k", lambda f: f(t(N, 8), t(N // 2, 8), t(R))
    yield p + "sfr2k_raw", lambda f: f(H, T, U, T, N, 8, 1.0, t(N, 8), 8, t(N - 1, 8), 8, 0.0, t(R))
    yield p + "pftrf", lambda f: f(t(R), n=N + 1)
    yield p + "pftrf_raw", lambda f: f(H, T, U, N + 1, t(R))
    yield p + "pftrs", lambda f: f(t(R), t(N + 1, 2), n=N + 1)
    yield p + "pftrs_raw", lambda f: f(H, T, U, N, 3, t(R), t(2, N), N)
    yield p + "pftri", lambda f: f(t(R), n=N + 1)
    yield p + "pftri_raw", lambda f: f(H, T, U, N + 1, t(R))
    yield p + "sfmm_raw", lambda f: f(H, T, U, L, N, 9, 1.0, t(R), t(8, N), N, 0.0, t(9, N), N)
    yield p + "sfmm_raw", lambda f: f(H, T, U, L, N, 9, 1.0, t(R), t(9, N), N, 0.0, t(8, N), N)
    yield p + "sfmv_raw", lambda f: f(H, T, U, N, 1.0, t(R), t(N), 2, 0.0, t(N), 1)
    yield p + "sfr_raw", lambda f: f(H, T, U, N, 1.0, t(N - 1), 1, t(R))
    yield p + "sfr2_raw", lambda f: f(H, T, U, N, 1.0, t(N), 1, t(N - 1), 1, t(R))
    yield p + "lansf", lambda f: f(t(R), n=N + 1)
    yield p + "pfcon", lambda f: f(t(R), 1.0, n=N + 1)
    yield pack + "_raw", lambda f: f(H, T, U, N, t(N, N), N + 1, t(R))
    yield unpack + "_raw", lambda f: f(H, T, U, N, t(R - 1), t(N, N), N)


SMALL = [(dt, i) for dt in (torch.float32, torch.float64) for i in range(21)]


@pytest.mark.parametrize("dt,i", SMALL)
def test_too_small(dt, i):
    name, call = list(cases(dt))[i]
    with pytest.raises(ValueError):
        call(getattr(curfp, name))


@needs_oz
@pytest.mark.parametrize("i", range(14))
def test_too_small_oz(i):
    name, call = list(cases(torch.float64))[i]
    name = name.replace("_raw", "_oz_raw") if name.endswith("_raw") else name + "_oz"
    with pytest.raises(ValueError):
        call(getattr(curfp, name))


@pytest.mark.parametrize("oz", OZ)
def test_inputs_are_not_read_when_alpha_is_zero(oz):
    H, T, U, dummy = curfp._get_handle(), curfp.OP_T, curfp.FILL_UPPER, torch.zeros(1, **F64)
    C = rand(R)
    want = 2 * C
    suffix = "_oz_raw" if oz else "_raw"
    getattr(curfp, "dsfrk" + suffix)(H, T, U, T, N, 8, 0.0, dummy, 8, 2.0, C)
    assert torch.equal(C, want)
    getattr(curfp, "dsfr2k" + suffix)(H, T, U, T, N, 8, 0.0, dummy, 8, dummy, 8, 0.5, C)
    assert torch.equal(C, want / 2)


def test_case_count():
    assert len(list(cases(torch.float32))) == 21


# ---------------------------------------------------------------------------
# trans="N" takes a row-major k×n tensor; its leading dimension is n
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(40, 16), (16, 40), (24, 24)])
@pytest.mark.parametrize("name,oz", [("ssfrk", False), ("dsfrk", False), pytest.param("dsfrk", True, marks=needs_oz)])
def test_inferred_lda(name, oz, n, k):
    dt = torch.float32 if name[0] == "s" else torch.float64
    A, B = rand(k, n, dtype=dt, seed=1), rand(k, n, dtype=dt, seed=2)
    pack = curfp.strttf if name[0] == "s" else curfp.dstrttf
    tol = 1e-4 if name[0] == "s" else 1e-12
    C = torch.empty(n * (n + 1) // 2, dtype=dt, device="cuda")
    fn(name, oz)(A, C, trans="N")
    assert (C - pack(A.T @ A)).abs().max() < tol
    fn(name.replace("rk", "r2k"), oz)(A, B, C, trans="N")
    assert (C - pack(A.T @ B + B.T @ A)).abs().max() < tol


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------
@needs_oz
def test_other_threads_run_during_a_call():
    n = 8192
    A, C = rand(n, n), torch.empty(n * (n + 1) // 2, **F64)
    curfp.dsfrk_oz(A, C)
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    th = threading.Thread(target=tick)
    th.start()
    try:
        time.sleep(0.02)
        t0 = time.perf_counter()
        curfp.dsfrk_oz(A, C)  # returns when the GPU is done, ~0.1 s
        t1 = time.perf_counter()
    finally:
        stop.set()
        th.join()
    assert sum(t0 + 0.003 < t < t1 - 0.003 for t in ticks) >= 5


@pytest.mark.parametrize("oz", OZ)
def test_threads_sharing_the_handle(oz):
    """The global handle is shared, so concurrent calls must not disturb each other."""
    n, k, errors = 1500, 600, []

    def work(seed):
        try:
            A = rand(n, k, seed=seed)
            want = curfp.dstrttf(A @ A.T)
            for i in range(8):
                C = torch.empty(n * (n + 1) // 2, **F64)
                bits = dict(mantissa_bits=[0, 55][(seed + i) % 2]) if oz else {}
                fn("dsfrk", oz)(A, C, **bits)
                err = (C - want).abs().max().item()
                if not err < 1e-10:
                    errors.append((seed, i, err))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors


# ---------------------------------------------------------------------------
# PyTorch's cache is left alone when the library's own cached workspace is enough
# ---------------------------------------------------------------------------
@needs_oz
def test_cache_kept_when_workspace_is_reused(monkeypatch):
    n = 600
    A, C = rand(n, n), torch.empty(n * (n + 1) // 2, **F64)
    curfp.dsfrk_oz(A, C)
    assert curfp._get_handle().oz_cache_size() >= 1 << 30
    tmp = rand(1000, 1000)
    del tmp  # something for empty_cache to free
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: ((3 << 30) // 2, 16 << 30))
    curfp.dsfrk_oz(A, C)
    assert not calls
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (100 << 20, 16 << 30))
    curfp.dsfmm_oz(C, A[:, :4].contiguous())  # native: too few right-hand sides
    assert not calls
    curfp.release_oz_cache()
    curfp.dsfrk_oz(A, C)
    assert calls

"""Tests for the FP64-emulated (Ozaki) routines: curfp.*_oz against PyTorch / the native routines."""

import pytest
import torch
import curfp

pytestmark = pytest.mark.skipif(not curfp.oz_available(), reason="needs cuBLAS 13.7 or later")

LAYOUTS = [(t, u) for t in "NT" for u in "LU"]
N_VALS = [1, 2, 7, 64, 65, 1100, 1501]
BITS = [None, 55]
KW = dict(dtype=torch.float64, device="cuda")


def rand(*shape, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, **KW)


def spd(n, seed=0):
    A = rand(n, n, seed=seed)
    return A @ A.T / n + torch.eye(n, **KW)


def close(X, Y, tol=1e-11):
    assert torch.isfinite(X).all()
    assert (X - Y).abs().max().item() <= tol * max(1.0, Y.abs().max().item())


def full(arf, transr, uplo):
    """RFP -> full symmetric matrix."""
    A = curfp.dstfttr(arf, transr=transr, uplo=uplo)
    T = torch.tril(A) if torch.triu(A, 1).abs().sum() == 0 else torch.triu(A)
    return T + T.T - torch.diag(torch.diag(T))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("n", N_VALS)
@pytest.mark.parametrize("transr,uplo", LAYOUTS)
@pytest.mark.parametrize("trans", ["T", "N"])
def test_rank_updates(n, transr, uplo, trans, bits):
    k = 90 if n < 1000 else 700
    A, B, C0 = rand(n, k, seed=1), rand(n, k, seed=2), spd(n, 3)
    a, b = (A, B) if trans == "T" else (A.T.contiguous(), B.T.contiguous())
    # row-major n×k with trans='T', or row-major k×n with trans='N' (column-major n×k)
    kw = dict(transr=transr, uplo=uplo, trans=trans, k=k, mantissa_bits=bits)
    ld = dict(lda=k if trans == "T" else n)
    C = curfp.dstrttf(C0, transr=transr, uplo=uplo)
    curfp.dsfrk_oz(a, C, alpha=-0.5, beta=2.0, **ld, **kw)
    close(C, curfp.dstrttf(2 * C0 - 0.5 * A @ A.T, transr=transr, uplo=uplo))
    C = curfp.dstrttf(C0, transr=transr, uplo=uplo)
    curfp.dsfr2k_oz(a, b, C, alpha=0.5, beta=0.0, ldb=ld["lda"], **ld, **kw)
    close(C, curfp.dstrttf(0.5 * (A @ B.T + B @ A.T), transr=transr, uplo=uplo))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("n", N_VALS)
@pytest.mark.parametrize("transr,uplo", LAYOUTS)
@pytest.mark.parametrize("nrhs", [1, 33, 400])
def test_product(n, transr, uplo, nrhs, bits):
    S = spd(n)
    arf = curfp.dstrttf(S, transr=transr, uplo=uplo)
    kw = dict(transr=transr, uplo=uplo, mantissa_bits=bits)
    B, C = rand(n, nrhs, seed=1), rand(n, nrhs, seed=2)
    close(curfp.dsfmm_oz(arf, B, **kw), S @ B)
    want = 0.7 * S @ B - 2 * C
    out = curfp.dsfmm_oz(arf, B, C, alpha=0.7, beta=-2.0, min_rhs=0, **kw)
    assert out is C
    close(C, want)
    close(curfp.dsfmm_oz(arf, B.T.contiguous(), side="R", min_rhs=0, **kw), B.T @ S)


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("n", N_VALS)
@pytest.mark.parametrize("transr,uplo", LAYOUTS)
def test_factor_solve_invert(n, transr, uplo, bits):
    S = spd(n)
    kw = dict(transr=transr, uplo=uplo, mantissa_bits=bits)
    L = curfp.dstrttf(S, transr=transr, uplo=uplo)
    ref = L.clone()
    curfp.dpftrf(ref, transr=transr, uplo=uplo)
    assert curfp.dpftrf_oz(L, **kw) == 0
    close(L, ref)
    for shape in [(n,), (n, 1), (n, 200)]:
        for min_rhs in (None, 0):
            B = rand(*shape, seed=5)
            X = B.clone()
            curfp.dpftrs_oz(L, X, min_rhs=min_rhs, **kw)
            close(S @ X, B)
    view = rand(200, n, seed=6).T  # non-contiguous right-hand sides, solved in place
    B = view.clone()
    curfp.dpftrs_oz(L, view, **kw)
    close(S @ view, B)
    curfp.dpftri_oz(L, **kw)
    close(full(L, transr, uplo) @ S, torch.eye(n, **KW), 1e-10)


def test_not_positive_definite():
    n = 1100
    S = spd(n)
    S[700, 700] = -1.0
    arf = curfp.dstrttf(S)
    with pytest.raises(torch.linalg.LinAlgError, match="701"):
        curfp.dpftrf_oz(arf.clone())
    assert curfp.dpftrf_oz(arf, check=False) == 701


def test_raw_and_handle_settings():
    n, k = 1200, 300
    A = rand(n, k)
    want = curfp.dstrttf(A @ A.T)
    with curfp.Handle() as h:
        C = torch.empty(n * (n + 1) // 2, **KW)
        h.set_oz_mantissa_bits(55)
        assert h.get_oz_mantissa_bits() == 55
        curfp.dsfrk_oz_raw(h, curfp.OP_T, curfp.FILL_UPPER, curfp.OP_T, n, k, 1.0, A, k, 0.0, C)
        close(C, want)
        h.release_oz_cache()
    curfp.set_oz_mantissa_bits(24)  # clearly less accurate: shows the setting is used
    try:
        C24 = torch.empty_like(C)
        curfp.dsfrk_oz(A, C24)
        C0 = torch.empty_like(C)
        curfp.dsfrk_oz(A, C0, mantissa_bits=0)
    finally:
        curfp.set_oz_mantissa_bits(0)
    assert (C24 - want).abs().max() > 100 * (C0 - want).abs().max()


def test_errors(monkeypatch):
    C = torch.zeros(10, **KW)
    with pytest.raises(ValueError):
        curfp.dpftrf_oz(C, mantissa_bits=-1)
    with pytest.raises(ValueError):
        curfp.dpftrf_oz(C.float())
    with pytest.raises(ValueError):
        curfp.dsfmm_oz(C, torch.zeros(5, 2, **KW))
    with pytest.raises(RuntimeError, match="cuBLAS 13.7 or later.*13.1 is loaded"):
        curfp._oz_check_version(130100)
    assert curfp.cublas_version() >= (13, 7, 0)


def test_makes_room_in_torch_cache():
    """Memory PyTorch only has cached must not starve the emulation workspace."""
    curfp.release_oz_cache()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    x = torch.empty(max(free - (600 << 20), 0), dtype=torch.uint8, device="cuda")
    n = 1500
    S = spd(n)
    arf = curfp.dstrttf(S)
    held = arf.clone()
    with pytest.raises(RuntimeError, match="not enough free GPU memory"):
        curfp.dpftrf_oz(held)
    del x  # still reserved by PyTorch
    curfp.dpftrf_oz(arf)
    B = rand(n, 200)
    X = B.clone()
    curfp.dpftrs_oz(arf, X)
    close(S @ X, B)

"""The native inverse at sizes where it splits the diagonal blocks, and its failure reporting."""
import pytest
import torch

import curfp

LAYOUTS = [(t, u) for t in "NT" for u in "LU"]
FN = {
    torch.float32: (curfp.strttf, curfp.stfttr, curfp.spftrf, curfp.spftri),
    torch.float64: (curfp.dstrttf, curfp.dstfttr, curfp.dpftrf, curfp.dpftri),
}


def spd(n, dtype):
    g = torch.Generator("cuda").manual_seed(n)
    X = torch.randn(n, n, dtype=dtype, device="cuda", generator=g)
    A = X @ X.T / n
    A.diagonal().add_(1)
    return A


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("transr,uplo", LAYOUTS)
@pytest.mark.parametrize("n", [4096, 4097, 4099, 4100, 8300, 8301])
def test_split_blocks(n, transr, uplo, dtype):
    to_rfp, to_full, factor, invert = FN[dtype]
    if n > 8192 and dtype == torch.float64 and transr == "N":
        pytest.skip("covered by the other cases")
    A = spd(n, dtype)
    kw = dict(transr=transr, uplo=uplo)
    arf = to_rfp(A, **kw)
    factor(arf, **kw)
    invert(arf, **kw)
    X = to_full(arf, **kw)
    X = torch.triu(X) if uplo == "U" else torch.tril(X)
    X = X + X.T - torch.diag(X.diagonal())
    R = A @ X
    R.diagonal().sub_(1)
    # the condition number is about 5
    assert R.norm(dim=0).max() < 200 * torch.finfo(dtype).eps


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("transr,uplo", LAYOUTS)
@pytest.mark.parametrize("n,row", [(1000, 0), (1000, 499), (1000, 500), (1000, 999), (4501, 17), (4501, 1200), (4501, 4500)])
def test_singular_factor_is_reported(n, row, transr, uplo, dtype):
    to_rfp, _, _, invert = FN[dtype]
    L = torch.eye(n, dtype=dtype, device="cuda")
    L[row, row] = 0
    arf = to_rfp(L, transr=transr, uplo=uplo)
    before = arf.clone()
    with pytest.raises(RuntimeError):
        invert(arf, transr=transr, uplo=uplo)
    assert torch.equal(arf, before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_needs_little_extra_memory(dtype):
    n = 12288  # 0.3 or 0.6 GB in RFP format, which is also what a copy of the off-diagonal block would take
    to_rfp, _, _, invert = FN[dtype]
    invert(to_rfp(torch.eye(4500, dtype=dtype, device="cuda")))  # let the libraries allocate what they keep
    arf = to_rfp(2 * torch.eye(n, dtype=dtype, device="cuda"))
    want = arf / 8
    curfp.release_oz_cache()
    torch.cuda.empty_cache()
    hog = torch.empty(max(torch.cuda.mem_get_info()[0] - (200 << 20), 0), dtype=torch.uint8, device="cuda")
    try:
        invert(arf)
        torch.cuda.synchronize()
    finally:
        del hog
        torch.cuda.empty_cache()
    assert torch.equal(arf, want)

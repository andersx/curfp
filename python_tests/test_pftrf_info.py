"""Failures of the Cholesky factorizations must be reported, at the right position.

cuSOLVER's POTRF (13.11, lower) reports a failure at every 64th row one position late, and reports
success, with a NaN in the factor, if it is the last row of the block it was given.
"""

import pytest
import torch
import curfp

ROUTINES = {
    "spftrf": (curfp.spftrf, curfp.strttf, torch.float32),
    "dpftrf": (curfp.dpftrf, curfp.dstrttf, torch.float64),
    "dpftrf_oz": (curfp.dpftrf_oz, curfp.dstrttf, torch.float64),
}


def _positions(n):
    half = n // 2
    p = {1, 63, 64, 65, 128, half - 1, half, half + 1, half + 2, half + 64, n - 1, n}
    return sorted(q for q in p if 1 <= q <= n)


@pytest.mark.parametrize("n", [1, 2, 64, 128, 129, 255, 256, 1024, 3000])
@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("transr", ["N", "T"])
@pytest.mark.parametrize("name", ROUTINES)
def test_failed_pivot_is_reported(name, transr, uplo, n):
    factor, pack, dtype = ROUTINES[name]
    if name == "dpftrf_oz" and not curfp.oz_available():
        pytest.skip("cuBLAS too old")
    gen = torch.Generator("cuda").manual_seed(n)
    A = torch.rand(n, n, dtype=dtype, device="cuda", generator=gen) - 0.5
    A = (A + A.T) / 2
    A.diagonal().add_(n / 2 + 1)
    kw = dict(transr=transr, uplo=uplo)

    assert factor(pack(A, **kw), check=False, **kw) == 0
    for bad in _positions(n):
        M = A.clone()
        M[bad - 1, bad - 1] = -1.0
        assert factor(pack(M, **kw), check=False, **kw) == bad, f"pivot {bad}"
        with pytest.raises(torch.linalg.LinAlgError, match=f"order {bad} "):
            factor(pack(M, **kw), **kw)

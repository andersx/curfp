"""Norms of matrices with NaN, infinite or very large elements, against LAPACK."""
import numpy as np
import pytest
import torch
from scipy.linalg import lapack

import curfp


@pytest.mark.parametrize("p", "sd")
@pytest.mark.parametrize("transr", "NT")
@pytest.mark.parametrize("uplo", "LU")
@pytest.mark.parametrize("n", [1, 64, 65])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "huge"])
def test_norms(p, transr, uplo, n, bad):
    dtype = np.float32 if p == "s" else np.float64
    M = np.random.default_rng(n).standard_normal((n, n))
    M = (M + M.T).astype(dtype)
    lansf = getattr(curfp, p + "lansf")
    to_rfp = curfp.strttf if p == "s" else curfp.dstrttf
    for i, j in {(0, 0), (n - 1, n - 1), (n // 2, n // 2), (n - 1, 0), (n // 2, n // 3)}:
        A = M.copy()
        if bad == "huge":
            A *= np.sqrt(np.finfo(dtype).max)  # the squares overflow, the norms do not
        else:
            A[i, j] = A[j, i] = bad
        arf = to_rfp(torch.tensor(A, device="cuda"), transr=transr, uplo=uplo)
        for kind in "M1F":
            got = lansf(arf, kind, transr=transr, uplo=uplo)
            want = float(getattr(lapack, p + "lange")(kind, A))
            if bad == "huge":
                assert np.isfinite(want)
            np.testing.assert_allclose(got, want, rtol=1e-5 if p == "s" else 1e-13, err_msg=f"{kind} {i, j}")

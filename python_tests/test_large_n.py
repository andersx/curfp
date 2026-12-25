"""Sizes at which n*(n+1)/2 or n*(n+1) no longer fits in 32 bits.

The largest arrays live in page-locked host memory (up to 17 GB), which the GPU can read directly, so
that the tests fit on a 16 GB card. They are skipped when there is not enough GPU or host memory.
"""
import contextlib

import pytest
import torch

import curfp
from curfp import _curfp_C as _ext  # takes addresses, so that the arrays can be in host memory

FN = {torch.float32: (_ext.strttf, _ext.stfttr), torch.float64: (_ext.dstrttf, _ext.dstfttr)}
UPLO = {"L": curfp.FILL_LOWER, "U": curfp.FILL_UPPER}
OP = {"N": curfp.OP_N, "T": curfp.OP_T}


def need(gpu_bytes, host_bytes):
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < gpu_bytes + (3 << 30):
        pytest.skip("not enough free GPU memory")
    with open("/proc/meminfo") as f:
        available = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable"))
    if available < host_bytes + (8 << 30):
        pytest.skip("not enough free host memory")


@contextlib.contextmanager
def host_tensor(shape, dtype):
    """Page-locked host tensor that is really freed at the end: PyTorch's own pin_memory=True keeps
    freed blocks cached, and a few of those at these sizes exhaust the host's memory."""
    rt = torch.cuda.cudart()
    x = torch.empty(shape, dtype=dtype)
    assert int(rt.cudaHostRegister(x.data_ptr(), x.numel() * x.element_size(), 0)) == 0
    try:
        yield x
    finally:
        torch.cuda.synchronize()
        assert int(rt.cudaHostUnregister(x.data_ptr())) == 0
        x.untyped_storage().resize_(0)  # a failed test's traceback would keep the memory alive


def value(row, col):
    """Test value of A(row, col): an integer that float32 represents exactly."""
    return (col * 40503 + row * 9973 + 7) % (1 << 23) + 1


def chunks(n, step=512):
    return [(a, min(a + step, n)) for a in range(0, n, step)]


def dense_block(n, r0, r1, uplo, other, dtype):
    """Rows r0..r1 of the test matrix (row-major, as the conversions expect)."""
    row = torch.arange(r0, r1, device="cuda")[:, None]
    col = torch.arange(n, device="cuda")[None, :]
    stored = row <= col if uplo == "U" else row >= col
    return torch.where(stored, value(row, col), other).to(dtype)


def check_rfp_normal_upper(arf, n):
    """Compares every element with the layout in the LAPACK documentation (transr = N, uplo = U)."""
    n1, lda = n // 2, n + 1 - n % 2
    seen = 0
    for j0, j1 in chunks(n - n1):
        j = torch.arange(j0, j1, device="cuda")[:, None]
        i = torch.arange(lda, device="cuda")[None, :]
        want = torch.where(i <= n1 + j, value(i, n1 + j), value(j, i - (lda - n1)))
        got = arf[j0 * lda:j1 * lda].view(j1 - j0, lda)
        assert torch.equal(got, want.to(arf.dtype)), f"columns {j0}..{j1} of the RFP array"
        seen += got.numel()
    assert seen == arf.numel()


LAYOUTS = [(t, u) for t in "NT" for u in "LU"]
F32, F64 = torch.float32, torch.float64
CASES = [(d, n, u, t) for d in (F32, F64) for n in (5, 6, 600) for t, u in LAYOUTS]
CASES += [(F32, 46341, "U", "N"), (F32, 46342, "U", "N"), (F64, 46341, "U", "N")]  # n*(n+1) > INT_MAX
CASES += [(F32, 65537, u, t) for t, u in LAYOUTS]                                  # n*(n+1)/2 > INT_MAX


@pytest.mark.parametrize("dtype,n,uplo,transr", CASES)
def test_conversions(dtype, n, uplo, transr):
    size = torch.finfo(dtype).bits // 8
    nt = n * (n + 1) // 2
    need(nt * size, n * n * size)
    to_rfp, to_full = FN[dtype]
    with host_tensor((n, n), dtype) as A:
        for r0, r1 in chunks(n):
            A[r0:r1].copy_(dense_block(n, r0, r1, uplo, -1, dtype))
        arf = torch.full((nt,), -2, dtype=dtype, device="cuda")
        h = curfp.Handle()
        to_rfp(h, OP[transr], UPLO[uplo], n, A.data_ptr(), n, arf.data_ptr())
        torch.cuda.synchronize()
        if (transr, uplo) == ("N", "U"):
            check_rfp_normal_upper(arf, n)
        A.fill_(-3)
        to_full(h, OP[transr], UPLO[uplo], n, arf.data_ptr(), A.data_ptr(), n)
        torch.cuda.synchronize()
        for r0, r1 in chunks(n):
            want = dense_block(n, r0, r1, uplo, -3, dtype)  # the other triangle must stay as it was
            assert torch.equal(A[r0:r1].cuda(), want), f"rows {r0}..{r1} of the full matrix"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [100, 65536])
def test_norms(dtype, n):
    """n = 65536 is the first size with more than INT_MAX stored elements."""
    size = torch.finfo(dtype).bits // 8
    nt = n * (n + 1) // 2
    host = nt * size > 10 << 30
    need(0 if host else nt * size, nt * size if host else 0)
    lansf = _ext.slansf if dtype == torch.float32 else _ext.dlansf
    h = curfp.Handle()

    def norm(kind):
        return lansf(h, kind, curfp.OP_N, curfp.FILL_UPPER, n, arf.data_ptr())

    on_gpu = contextlib.nullcontext(None if host else torch.empty(nt, dtype=dtype, device="cuda"))
    with host_tensor((nt,), dtype) if host else on_gpu as arf:
        arf.fill_(0.5)
        torch.cuda.synchronize()
        assert norm(curfp.NORM_FRO) == pytest.approx(0.5 * n, rel=1e-5)
        if not host:  # strided access, far too slow over PCIe
            assert norm(curfp.NORM_ONE) == pytest.approx(0.5 * n, rel=1e-5)
        arf[-1] = -7  # the last element is beyond the reach of a 32-bit index
        torch.cuda.synchronize()
        assert norm(curfp.NORM_MAX) == 7

"""Shortcuts that skip BLAS must still run on the stream chosen with set_stream."""
import pytest
import torch

import curfp


@pytest.fixture
def busy():
    """A stream with about a second of work queued on it."""
    x = torch.randn(4096, 4096, device="cuda")
    y = torch.empty_like(x)
    # Loading a kernel for the first time waits for the queued work, so use them all once here
    torch.mm(x, x, out=y)
    for dtype in (torch.float32, torch.float64):
        torch.zeros(4, dtype=dtype, device="cuda").fill_(1)
    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    curfp.set_stream(s)
    with torch.cuda.stream(s):
        for _ in range(300):
            torch.mm(x, x, out=y)
        yield s
    curfp.set_stream(None)
    s.synchronize()


def tensors(dtype, *shapes):
    t = [torch.zeros(s, dtype=dtype, device="cuda") for s in shapes]
    torch.cuda.default_stream().synchronize()
    return t


@pytest.mark.parametrize("name", ["ssfrk", "dsfrk", "ssfr2k", "dsfr2k"])
def test_zeroing(busy, name):
    n, k = 50, 8
    A, C = tensors(torch.float32 if name[0] == "s" else torch.float64, (n, k), (n * (n + 1) // 2,))
    C.fill_(1)  # queued behind the work on the stream
    assert not busy.query(), "the stream ran dry, the test proves nothing"
    args = (A, C) if name.endswith("rk") else (A, A, C)
    getattr(curfp, name)(*args, alpha=0.0, beta=0.0)
    busy.synchronize()
    assert not C.any()


@pytest.mark.parametrize("name", ["strttf", "stfttr", "dstrttf", "dstfttr"])
def test_conversion_of_a_single_element(busy, name):
    dtype = torch.float32 if name[0] == "s" else torch.float64
    X, Y = tensors(dtype, (1,), (1,))
    X.fill_(5)
    assert not busy.query(), "the stream ran dry, the test proves nothing"
    h = curfp.Handle()
    h.set_stream(busy)
    a = (X, 1, Y) if name.endswith("trttf") else (X, Y, 1)
    getattr(curfp, name + "_raw")(h, curfp.OP_N, curfp.FILL_UPPER, 1, *a)
    busy.synchronize()
    assert Y.item() == 5

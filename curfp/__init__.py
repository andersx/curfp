"""
curfp — CUDA RFP format matrix operations for PyTorch.

High-level API (preferred)::

    import torch
    import curfp

    n, k, nrhs = 4096, 128, 10
    A = torch.randn(n, k, dtype=torch.float32, device="cuda") / k**0.5
    C = torch.empty(n * (n + 1) // 2, dtype=torch.float32, device="cuda")
    B = torch.randn(n, nrhs, dtype=torch.float32, device="cuda")

    curfp.ssfrk(A, C)                        # C = A @ A.T in RFP format
    C[curfp.rfp_diag_indices(n)] += 1.0      # regularize diagonal
    curfp.spftrf(C)                          # Cholesky factorization in-place
    curfp.spftrs(C, B)                       # solve (A@A.T + I) X = B in-place

    # Equivalently, add_to_diagonal handles the regularization:
    curfp.ssfrk(A, C)
    curfp.add_to_diagonal(C, 1.0)
    curfp.spftrf(C)
    curfp.spftrs(C, B)

Low-level API (explicit handle, integer enums, all parameters)::

    with curfp.Handle() as h:
        curfp.ssfrk_raw(h, curfp.OP_T, curfp.FILL_UPPER, curfp.OP_T,
                        n, k, 1.0, A, k, 0.0, C)
        info = curfp.spftrf_raw(h, curfp.OP_T, curfp.FILL_UPPER, n, C)
        curfp.spftrs_raw(h, curfp.OP_T, curfp.FILL_UPPER, n, nrhs, C, B, n)

Stream control::

    stream = torch.cuda.Stream()
    curfp.set_stream(stream)
    curfp.ssfrk(A, C)
    ...
    curfp.set_stream(None)   # revert to default stream

Fast double precision on consumer GPUs (needs CUDA 13.4 or later)::

    curfp.dsfrk_oz(A, C)                     # same as dsfrk, with FP64-emulated GEMMs
    curfp.add_to_diagonal(C, 1.0)
    curfp.dpftrf_oz(C)
    curfp.dpftrs_oz(C, B, mantissa_bits=55)  # fixed precision: faster, well-scaled data only
    curfp.set_oz_mantissa_bits(55)           # ... or for every following *_oz call
"""

from ._curfp_C import (
    Handle as _HandleBase,
    OP_N,
    OP_T,
    FILL_LOWER,
    FILL_UPPER,
    NORM_MAX,
    NORM_ONE,
    NORM_FRO,
    SIDE_LEFT,
    SIDE_RIGHT,
    ssfrk as _ssfrk_C,
    spftrf as _spftrf_C,
    spftrs as _spftrs_C,
    spftri as _spftri_C,
    ssfmv as _ssfmv_C,
    strttf as _strttf_C,
    stfttr as _stfttr_C,
    slansf as _slansf_C,
    spfcon as _spfcon_C,
    ssfr as _ssfr_C,
    ssfr2 as _ssfr2_C,
    ssfr2k as _ssfr2k_C,
    ssfmm as _ssfmm_C,
    # Double-precision bindings
    dsfrk as _dsfrk_C,
    dpftrf as _dpftrf_C,
    dpftrs as _dpftrs_C,
    dpftri as _dpftri_C,
    dsfmv as _dsfmv_C,
    dstrttf as _dstrttf_C,
    dstfttr as _dstfttr_C,
    dlansf as _dlansf_C,
    dpfcon as _dpfcon_C,
    dsfr as _dsfr_C,
    dsfr2 as _dsfr2_C,
    dsfr2k as _dsfr2k_C,
    dsfmm as _dsfmm_C,
    # FP64-emulated (Ozaki) bindings
    dsfrk_oz as _dsfrk_oz_C,
    dsfr2k_oz as _dsfr2k_oz_C,
    dsfmm_oz as _dsfmm_oz_C,
    dpftrf_oz as _dpftrf_oz_C,
    dpftrs_oz as _dpftrs_oz_C,
    dpftri_oz as _dpftri_oz_C,
)

import math
import torch

# ---------------------------------------------------------------------------
# Global handle cache (one handle per CUDA device, lazily created)
# ---------------------------------------------------------------------------
_handles: dict = {}


def _get_handle() -> "_HandleBase":
    dev = torch.cuda.current_device()
    if dev not in _handles:
        _handles[dev] = Handle()
    return _handles[dev]


def set_stream(stream) -> None:
    """Bind all curfp operations on the current device to ``stream``.

    Pass ``None`` or a stream with ``cuda_stream == 0`` to revert to the
    default (null) CUDA stream.
    """
    h = _get_handle()
    ptr = 0 if stream is None else stream.cuda_stream
    h.set_stream_ptr(ptr)


# ---------------------------------------------------------------------------
# String → enum helpers
# ---------------------------------------------------------------------------
_OP_MAP = {"N": OP_N, "T": OP_T}
_FILL_MAP = {"L": FILL_LOWER, "U": FILL_UPPER}
_NORM_MAP = {
    "M": NORM_MAX,
    "MAX": NORM_MAX,
    "1": NORM_ONE,
    "O": NORM_ONE,
    "I": NORM_ONE,
    "F": NORM_FRO,
    "E": NORM_FRO,
    "FRO": NORM_FRO,
}


def _op(s: str) -> int:
    try:
        return _OP_MAP[s.upper()]
    except KeyError:
        raise ValueError(f"transr/trans must be 'N' or 'T', got {s!r}")


def _fill(s: str) -> int:
    try:
        return _FILL_MAP[s.upper()]
    except KeyError:
        raise ValueError(f"uplo must be 'L' or 'U', got {s!r}")


def _norm(s: str) -> int:
    try:
        return _NORM_MAP[s.upper()]
    except KeyError:
        raise ValueError(f"norm must be 'M'/'1'/'F' (or 'O'/'I'/'E'), got {s!r}")


_SIDE_MAP = {"L": SIDE_LEFT, "R": SIDE_RIGHT}


def _side(s: str) -> int:
    try:
        return _SIDE_MAP[s.upper()]
    except KeyError:
        raise ValueError(f"side must be 'L' or 'R', got {s!r}")


# ---------------------------------------------------------------------------
# Dimension inference helpers
# ---------------------------------------------------------------------------
def _n_from_rfp(numel: int) -> int:
    """Recover n from n*(n+1)//2 == numel."""
    n = int((-1.0 + math.sqrt(1.0 + 8.0 * numel)) / 2.0)
    if n * (n + 1) // 2 != numel:
        raise ValueError(
            f"Tensor has {numel} elements which is not a valid RFP size n*(n+1)//2"
        )
    return n


# ---------------------------------------------------------------------------
# Tensor validation
# ---------------------------------------------------------------------------
def _validate(t: torch.Tensor, name: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32 (got {t.dtype})")


def _validate64(t: torch.Tensor, name: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.dtype != torch.float64:
        raise ValueError(f"{name} must be float64 (got {t.dtype})")


def _ptr(t: torch.Tensor, name: str, need: int) -> int:
    """Device address of ``t``, which must hold at least ``need`` elements: the C library cannot
    check that, and would read or write past the end. Inputs that are not read because alpha is 0
    need none."""
    if t.numel() < need:
        raise ValueError(f"{name} has {t.numel()} elements, but the given sizes need {need}")
    return t.data_ptr()


def _rfp(n: int) -> int:
    """Elements of an RFP array of order n."""
    return n * (n + 1) // 2


def _dense(rows: int, cols: int, ld: int) -> int:
    """Elements spanned by a column-major rows×cols matrix."""
    return ld * (cols - 1) + rows if rows > 0 and cols > 0 else 0


def _rank(trans: int, n: int, k: int, ld: int) -> int:
    """Elements spanned by the column-major factor of a rank-k update."""
    return _dense(n, k, ld) if trans == OP_N else _dense(k, n, ld)


def _vec(n: int, inc: int) -> int:
    """Elements spanned by a vector of length n."""
    return (n - 1) * abs(inc) + 1 if n > 0 else 0


# ---------------------------------------------------------------------------
# RFP diagonal utilities
# ---------------------------------------------------------------------------
def rfp_diag_indices(
    n: int, transr: str = "T", uplo: str = "U", device=None
) -> torch.Tensor:
    """Return the flat RFP-array indices of the n diagonal elements.

    Covers all 8 RFP storage variants (even/odd n × transr N/T × uplo L/U).
    Derived from the sub-block pointer offsets in curfp_ssfrk.cpp.

    Args:
        n:      Matrix order.
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        device: Target CUDA device (default: current device).

    Returns:
        1-D int64 tensor of length n with flat indices into the RFP array.
    """
    if device is None:
        device = torch.cuda.current_device()

    transr_n = transr.upper() == "N"
    lower = uplo.upper() == "L"

    if n % 2 != 0:
        # Odd n
        if lower:
            n1, n2 = n - n // 2, n // 2  # n1 = ceil(n/2)
        else:
            n1, n2 = n // 2, n - n // 2

        if transr_n:
            # Cases 1 (L) and 2 (U): lda_rfp = n
            if lower:
                # L11 at C+0 (n1×n1), L22 at C+n (n2×n2)
                d1 = torch.arange(n1, device=device) * (n + 1)
                d2 = n + torch.arange(n2, device=device) * (n + 1)
            else:
                # U11 at C+n2 (n1×n1), U22 at C+n1 (n2×n2)
                d1 = n2 + torch.arange(n1, device=device) * (n + 1)
                d2 = n1 + torch.arange(n2, device=device) * (n + 1)
        else:
            # Cases 3 (L) and 4 (U): transr=T
            if lower:
                # lda_rfp = n1; L11 at C+0 (upper), L22 at C+1 (lower)
                d1 = torch.arange(n1, device=device) * (n1 + 1)
                d2 = 1 + torch.arange(n2, device=device) * (n1 + 1)
            else:
                # lda_rfp = n2; U11 at C+n2*n2 (upper), U22 at C+n1*n2 (lower)
                d1 = n2 * n2 + torch.arange(n1, device=device) * (n2 + 1)
                d2 = n1 * n2 + torch.arange(n2, device=device) * (n2 + 1)
    else:
        # Even n
        nk = n // 2
        if transr_n:
            # Cases 5 (L) and 6 (U): lda_rfp = n+1
            step = n + 2  # lda_rfp + 1
            if lower:
                # L11 at C+1, L22 at C+0
                d1 = 1 + torch.arange(nk, device=device) * step
                d2 = torch.arange(nk, device=device) * step
            else:
                # U11 at C+nk+1, U22 at C+nk
                d1 = (nk + 1) + torch.arange(nk, device=device) * step
                d2 = nk + torch.arange(nk, device=device) * step
        else:
            # Cases 7 (L) and 8 (U): lda_rfp = nk
            if lower:
                # L11 at C+nk (upper), L22 at C+0 (lower)
                d1 = nk + torch.arange(nk, device=device) * (nk + 1)
                d2 = torch.arange(nk, device=device) * (nk + 1)
            else:
                # U11 at C+nk*(nk+1) (upper), U22 at C+nk*nk (lower)
                d1 = nk * (nk + 1) + torch.arange(nk, device=device) * (nk + 1)
                d2 = nk * nk + torch.arange(nk, device=device) * (nk + 1)

    return torch.cat([d1, d2])


def add_to_diagonal(
    C: torch.Tensor, value: float, transr: str = "T", uplo: str = "U", n: int = None
) -> None:
    """Add a scalar to every diagonal element of an RFP-packed matrix.

    This is equivalent to ``M += value * I`` on the underlying symmetric matrix,
    and is useful for regularizing before Cholesky factorization.

    Args:
        C:      RFP-packed float32 or float64 CUDA tensor of size n*(n+1)//2.
        value:  Scalar to add to each diagonal element.
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from C.numel() if not given).
    """
    if not C.is_cuda:
        raise ValueError("C must be a CUDA tensor")
    if not C.is_contiguous():
        raise ValueError("C must be contiguous")
    if C.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"C must be float32 or float64 (got {C.dtype})")
    if n is None:
        n = _n_from_rfp(C.numel())
    idx = rfp_diag_indices(n, transr=transr, uplo=uplo, device=C.device)
    C[idx] += value


# ---------------------------------------------------------------------------
# Handle class (public, for power users who need explicit control)
# ---------------------------------------------------------------------------
class Handle(_HandleBase):
    """curfp library handle — wraps cuBLAS and cuSOLVER handles.

    For most use cases the global handle managed by curfp is sufficient.
    Use this class only if you need multiple independent handles or fine
    control over stream assignment per handle.

    Can be used as a context manager::

        with curfp.Handle() as h:
            curfp.ssfrk_raw(h, ...)
    """

    def set_stream(self, stream: torch.cuda.Stream) -> None:
        """Bind this handle to a ``torch.cuda.Stream``."""
        self.set_stream_ptr(stream.cuda_stream)


# ---------------------------------------------------------------------------
# Low-level (raw) API — explicit handle, integer enums, all parameters
# ---------------------------------------------------------------------------
def ssfrk_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    trans: int,
    n: int,
    k: int,
    alpha: float,
    A: torch.Tensor,
    lda: int,
    beta: float,
    C: torch.Tensor,
) -> None:
    """Low-level symmetric rank-k update in RFP format.

    Identical to the old ``ssfrk`` API. Use integer enum constants
    (``curfp.OP_N``, ``curfp.FILL_LOWER``, etc.) and pass an explicit handle.
    """
    _validate(A, "A")
    _validate(C, "C")
    _ssfrk_C(
        handle,
        transr,
        uplo,
        trans,
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0),
        lda,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


def spftrf_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
) -> int:
    """Low-level Cholesky factorization in RFP format.

    Returns info: 0 = success, >0 = leading minor of order info not positive definite.
    """
    _validate(A, "A")
    return _spftrf_C(handle, transr, uplo, n, _ptr(A, "A", _rfp(n)))


def spftrs_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    nrhs: int,
    A: torch.Tensor,
    B: torch.Tensor,
    ldb: int,
) -> None:
    """Low-level triangular solve using RFP Cholesky factor.

    Solves A * X = B in-place on B.
    """
    _validate(A, "A")
    _validate(B, "B")
    _spftrs_C(
        handle, transr, uplo, n, nrhs, _ptr(A, "A", _rfp(n)), _ptr(B, "B", _dense(n, nrhs, ldb)), ldb,
    )


def spftri_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
) -> None:
    """Low-level SPD matrix inversion from RFP Cholesky factor.

    Overwrites A (RFP Cholesky factor from spftrf) with the inverse A^{-1}.
    """
    _validate(A, "A")
    _spftri_C(handle, transr, uplo, n, _ptr(A, "A", _rfp(n)))


# ---------------------------------------------------------------------------
# High-level API — global handle, string params, dimension inference
# ---------------------------------------------------------------------------
def ssfrk(
    A: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
) -> None:
    """Symmetric rank-k update directly into RFP-packed storage.

    Computes::

        trans='T':  C := alpha * A @ A.T + beta * C   (A is row-major n×k)
        trans='N':  C := alpha * A.T @ A + beta * C   (A is col-major n×k, lda=n)

    Args:
        A:      float32 contiguous CUDA tensor.
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
        alpha:  Scalar for A @ A.T term (default 1.0).
        beta:   Scalar for existing C term (default 0.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T', optimal).
        uplo:   Triangle to store, 'L' or 'U' (default 'U', optimal).
        trans:  Operation on A, 'N' or 'T' (default 'T' for row-major A).
        n:      Matrix order (inferred from C.numel() if not given).
        k:      Rank of update (inferred from A.shape if not given).
        lda:    Leading dimension of A (inferred from A.shape and trans if not given).
    """
    _validate(A, "A")
    _validate(C, "C")

    if n is None:
        n = _n_from_rfp(C.numel())
    trans_upper = trans.upper()
    if k is None:
        k = A.shape[1] if trans_upper == "T" else A.shape[0]
    if lda is None:
        lda = A.shape[-1]

    _ssfrk_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        _op(trans),
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(_op(trans), n, k, lda) if alpha else 0),
        lda,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


def spftrf(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
    check: bool = True,
) -> int:
    """In-place Cholesky factorization of an RFP-packed symmetric matrix.

    Args:
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
                Overwritten with the Cholesky factor on success.
        n:      Matrix order (inferred from C.numel() if not given).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        check:  If True (default), raise ``torch.linalg.LinAlgError`` when the
                matrix is not positive definite. If False, return info silently.

    Returns:
        info (int): 0 = success, >0 = leading minor of order info not positive definite.
                    Only meaningful when ``check=False``.
    """
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())

    info = _spftrf_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    if check and info != 0:
        raise torch.linalg.LinAlgError(
            f"spftrf: matrix is not positive definite "
            f"(leading minor of order {info} is not positive definite)"
        )
    return info


def spftrs(
    C: torch.Tensor,
    B: torch.Tensor,
    *,
    n: int = None,
    nrhs: int = None,
    transr: str = "T",
    uplo: str = "U",
) -> None:
    """Solve A * X = B using the RFP Cholesky factor from ``spftrf``.

    B is overwritten with the solution X in-place.

    Args:
        C:      float32 contiguous CUDA tensor, RFP Cholesky factor from ``spftrf``.
        B:      float32 contiguous CUDA tensor of shape (n, nrhs), overwritten with X.
                For a single right-hand side, shape (n,) or (n, 1) both work.
        n:      Matrix order (inferred from C.numel() if not given).
        nrhs:   Number of right-hand sides (inferred from B.shape if not given).
        transr: RFP storage variant, 'N' or 'T' — must match what was used in ssfrk/spftrf.
        uplo:   Triangle stored, 'L' or 'U' — must match what was used in ssfrk/spftrf.
    """
    _validate(C, "C")
    _validate(B, "B")

    if n is None:
        n = _n_from_rfp(C.numel())

    # Handle 1-D B by treating it as (n, 1)
    squeezed = B.ndim == 1
    if squeezed:
        B = B.unsqueeze(1)

    if nrhs is None:
        nrhs = B.shape[1]

    if B.shape[0] != n:
        raise ValueError(f"B has {B.shape[0]} rows but n={n}")

    # cuBLAS STRSM expects column-major (n, nrhs) with ldb=n.
    # PyTorch tensors are row-major, so B[i,j] is at B + i*nrhs + j, not B + j*n + i.
    # Fix: B.t().contiguous() is (nrhs, n) C-order, which in memory is exactly
    # (n, nrhs) column-major with leading dimension n.  We solve into B_f then
    # copy the result back into B in the original row-major layout.
    B_f = B.t().contiguous()  # (nrhs, n) C-order = (n, nrhs) column-major, ldb=n

    _spftrs_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        nrhs,
        _ptr(C, "C", _rfp(n)),
        _ptr(B_f, "B", _dense(n, nrhs, n)),
        n,  # ldb = n (column-major leading dimension)
    )

    # Copy result from column-major work buffer back into the original row-major B
    B.copy_(B_f.t())

    if squeezed:
        B.squeeze_(1)


def ssfmv_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    arf: torch.Tensor,
    x: torch.Tensor,
    incx: int,
    beta: float,
    y: torch.Tensor,
    incy: int,
) -> None:
    """Low-level symmetric matrix-vector multiply in RFP format.

    Computes y := alpha * A * x + beta * y in-place on y.
    """
    _validate(arf, "arf")
    _validate(x, "x")
    _validate(y, "y")
    _ssfmv_C(
        handle,
        transr,
        uplo,
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(n) if alpha else 0),
        _ptr(x, "x", _vec(n, incx) if alpha else 0),
        incx,
        float(beta),
        _ptr(y, "y", _vec(n, incy)),
        incy,
    )


def ssfmv(
    arf: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Symmetric matrix-vector multiply in RFP format.

    Computes::

        y := alpha * A * x + beta * y

    Args:
        arf:    float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
        x:      float32 contiguous CUDA tensor of length n.
        y:      float32 contiguous CUDA tensor of length n (in/out).
                Created as a zero tensor if not given.
        alpha:  Scalar multiplier for A*x (default 1.0).
        beta:   Scalar multiplier for existing y (default 0.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from arf.numel() if not given).

    Returns:
        y tensor (same object as the ``y`` argument if provided).
    """
    _validate(arf, "arf")
    _validate(x, "x")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if y is None:
        y = torch.zeros(n, dtype=torch.float32, device=arf.device)
    _validate(y, "y")
    if x.numel() != n:
        raise ValueError(f"x has {x.numel()} elements but n={n}")
    if y.numel() != n:
        raise ValueError(f"y has {y.numel()} elements but n={n}")
    _ssfmv_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(n) if alpha else 0),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        float(beta),
        _ptr(y, "y", _vec(n, 1)),
        1,
    )
    return y


def spftri(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
) -> None:
    """Compute A^{-1} in-place from the RFP Cholesky factor produced by ``spftrf``.

    After this call C holds the inverse of the original SPD matrix, in the
    same RFP storage (same transr/uplo convention).

    Args:
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP Cholesky
                factor from ``spftrf``). Overwritten with A^{-1} on return.
        n:      Matrix order (inferred from C.numel() if not given).
        transr: RFP storage variant, 'N' or 'T' — must match spftrf.
        uplo:   Triangle stored, 'L' or 'U' — must match spftrf.
    """
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    _spftri_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))


# ---------------------------------------------------------------------------
# strttf / stfttr — RFP ↔ full triangular format conversion
# ---------------------------------------------------------------------------
def strttf_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
    lda: int,
    arf: torch.Tensor,
) -> None:
    """Low-level full triangular → RFP format conversion."""
    _validate(A, "A")
    _validate(arf, "arf")
    _strttf_C(
        handle, transr, uplo, n, _ptr(A, "A", _dense(n, n, lda)), lda, _ptr(arf, "arf", _rfp(n)),
    )


def stfttr_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    arf: torch.Tensor,
    A: torch.Tensor,
    lda: int,
) -> None:
    """Low-level RFP format → full triangular conversion."""
    _validate(arf, "arf")
    _validate(A, "A")
    _stfttr_C(
        handle, transr, uplo, n, _ptr(arf, "arf", _rfp(n)), _ptr(A, "A", _dense(n, n, lda)), lda,
    )


def strttf(
    A: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Convert a full triangular matrix to RFP packed format.

    Reads the triangle specified by ``uplo`` from the n×n tensor ``A`` and
    returns a new 1-D float32 tensor of size n*(n+1)//2 in RFP format.

    Args:
        A:      float32 contiguous CUDA tensor of shape (n, n).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle to read from A, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from A.shape[0] if not given).

    Returns:
        1-D float32 CUDA tensor of size n*(n+1)//2 in RFP format.
    """
    _validate(A, "A")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square 2-D tensor, got shape {A.shape}")
    if n is None:
        n = A.shape[0]
    nt = n * (n + 1) // 2
    arf = torch.empty(nt, dtype=torch.float32, device=A.device)
    _strttf_C(
        _get_handle(), _op(transr), _fill(uplo), n, _ptr(A, "A", _dense(n, n, n)), n,
        _ptr(arf, "arf", _rfp(n))
    )
    return arf


def stfttr(
    arf: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Convert an RFP packed format tensor to a full triangular matrix.

    Only the triangle specified by ``uplo`` is written; the other triangle
    is zero in the returned tensor.

    Args:
        arf:    float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle to write in the output, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from arf.numel() if not given).

    Returns:
        float32 CUDA tensor of shape (n, n) with one triangle filled.
    """
    _validate(arf, "arf")
    if n is None:
        n = _n_from_rfp(arf.numel())
    A = torch.zeros(n, n, dtype=torch.float32, device=arf.device)
    _stfttr_C(
        _get_handle(), _op(transr), _fill(uplo), n, _ptr(arf, "arf", _rfp(n)),
        _ptr(A, "A", _dense(n, n, n)), n
    )
    return A


def slansf_raw(
    handle: Handle,
    norm: int,
    transr: int,
    uplo: int,
    n: int,
    C: torch.Tensor,
) -> float:
    """Low-level norm of a symmetric matrix in RFP format.

    Returns the requested norm of the symmetric matrix stored in C.
    Use integer norm constants: ``curfp.NORM_MAX``, ``curfp.NORM_ONE``, ``curfp.NORM_FRO``.
    """
    _validate(C, "C")
    return float(_slansf_C(handle, norm, transr, uplo, n, _ptr(C, "C", _rfp(n))))


def slansf(
    C: torch.Tensor,
    norm: str = "1",
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> float:
    """Compute a norm of a symmetric matrix stored in RFP format.

    Supported norms:

    * ``'M'`` / ``'max'``: max(|A[i,j]|)
    * ``'1'`` / ``'O'`` / ``'I'``: 1-norm = max column absolute sum
      (equals the infinity norm for symmetric matrices)
    * ``'F'`` / ``'E'`` / ``'fro'``: Frobenius norm

    Args:
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
                Pass the **original symmetric matrix** (before ``spftrf``).
        norm:   Norm type string (default ``'1'``).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from C.numel() if not given).

    Returns:
        float: The requested norm value.

    Example::

        arf = curfp.strttf(A_tri, uplo='U')
        anorm = curfp.slansf(arf, '1')   # 1-norm before factorization
        curfp.spftrf(arf)
        rcond = curfp.spfcon(arf, anorm)
    """
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    return float(
        _slansf_C(_get_handle(), _norm(norm), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    )


def spfcon_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    C: torch.Tensor,
    anorm: float,
) -> float:
    """Low-level reciprocal condition number estimator from RFP Cholesky factor.

    Returns rcond = 1 / (||A^{-1}||_1 * anorm).
    """
    _validate(C, "C")
    return float(_spfcon_C(handle, transr, uplo, n, _ptr(C, "C", _rfp(n)), float(anorm)))


def spfcon(
    C: torch.Tensor,
    anorm: float,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> float:
    """Estimate the reciprocal condition number from an RFP Cholesky factor.

    Computes ``rcond = 1 / (||A^{-1}||_1 * anorm)`` using the Hager–Higham
    iterative 1-norm estimator (LAPACK SLACN2 algorithm), operating directly
    on the RFP Cholesky factor without unpacking.

    Args:
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2.
                Must be the RFP Cholesky factor produced by ``spftrf``.
        anorm:  1-norm of the **original** (pre-factorization) matrix.
                Use ``curfp.slansf(C, '1')`` before calling ``spftrf`` to
                compute this directly from the RFP matrix on the GPU.
                Equivalently, ``float(torch.linalg.norm(A_dense, 1))`` for
                a dense matrix.
        transr: RFP storage variant — must match previous ``spftrf`` call.
        uplo:   Triangle stored — must match previous ``spftrf`` call.
        n:      Matrix order (inferred from C.numel() if not given).

    Returns:
        float: Estimated reciprocal condition number.  0.0 if the matrix
               appears singular or anorm == 0.

    Tip:
        For a full condition-number workflow without leaving RFP format::

            arf = curfp.strttf(tri, uplo='U')
            anorm = curfp.slansf(arf, '1')
            curfp.spftrf(arf)
            rcond = curfp.spfcon(arf, anorm)

        Or use the combined convenience function::

            arf = curfp.strttf(tri, uplo='U')
            rcond = curfp.spftrf_rcond(arf)
    """
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    return float(
        _spfcon_C(
            _get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)), float(anorm)
        )
    )


def spftrf_rcond(
    C: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
    check: bool = True,
) -> float:
    """Cholesky-factorize an RFP matrix and return its reciprocal condition number.

    Combines ``slansf`` + ``spftrf`` + ``spfcon`` in a single call so that
    the caller never needs to manually compute ``anorm``::

        arf = curfp.strttf(tri, uplo='U')
        rcond = curfp.spftrf_rcond(arf)   # C is overwritten with Cholesky factor

    The 1-norm is computed **before** in-place factorization, then ``spftrf``
    is called in-place, and finally ``spfcon`` estimates the condition number.

    Args:
        C:      float32 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
                Overwritten in-place with the Cholesky factor.
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from C.numel() if not given).
        check:  If True (default), raise ``torch.linalg.LinAlgError`` if the
                matrix is not positive definite.

    Returns:
        float: Estimated reciprocal condition number (0.0 if singular).
    """
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    anorm = float(
        _slansf_C(_get_handle(), NORM_ONE, _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    )
    info = _spftrf_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    if check and info != 0:
        raise torch.linalg.LinAlgError(
            f"spftrf_rcond: matrix is not positive definite "
            f"(leading minor of order {info} is not positive definite)"
        )
    if info != 0 or anorm == 0.0:
        return 0.0
    return float(
        _spfcon_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)), anorm)
    )


# ---------------------------------------------------------------------------
# ssfr — Symmetric Rank-1 update in RFP format
# ---------------------------------------------------------------------------
def ssfr(
    arf: torch.Tensor,
    x: torch.Tensor,
    *,
    alpha: float = 1.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> None:
    """In-place symmetric rank-1 update: arf := alpha * x * x^T + arf.

    Args:
        arf:    1-D float32 CUDA tensor of size n*(n+1)//2 (RFP format, in/out).
        x:      1-D float32 CUDA tensor of length n.
        alpha:  Scalar multiplier (default 1.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from arf.numel() if not given).
    """
    _validate(arf, "arf")
    _validate(x, "x")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if x.numel() != n:
        raise ValueError(f"x must have {n} elements, got {x.numel()}")
    _ssfr_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        _ptr(arf, "arf", _rfp(n)),
    )


def ssfr_raw(
    handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    x: torch.Tensor,
    incx: int,
    arf: torch.Tensor,
) -> None:
    """Low-level ssfr: integer enum params, explicit incx."""
    _validate(x, "x")
    _validate(arf, "arf")
    _ssfr_C(
        handle, transr, uplo, n, float(alpha), _ptr(x, "x", _vec(n, incx) if alpha else 0), incx, _ptr(arf, "arf", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# ssfr2 — Symmetric Rank-2 update in RFP format
# ---------------------------------------------------------------------------
def ssfr2(
    arf: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    alpha: float = 1.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> None:
    """In-place symmetric rank-2 update:
    arf := alpha * x * y^T + alpha * y * x^T + arf.

    Args:
        arf:    1-D float32 CUDA tensor of size n*(n+1)//2 (RFP format, in/out).
        x:      1-D float32 CUDA tensor of length n.
        y:      1-D float32 CUDA tensor of length n.
        alpha:  Scalar multiplier (default 1.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from arf.numel() if not given).
    """
    _validate(arf, "arf")
    _validate(x, "x")
    _validate(y, "y")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if x.numel() != n:
        raise ValueError(f"x must have {n} elements, got {x.numel()}")
    if y.numel() != n:
        raise ValueError(f"y must have {n} elements, got {y.numel()}")
    _ssfr2_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        _ptr(y, "y", _vec(n, 1) if alpha else 0),
        1,
        _ptr(arf, "arf", _rfp(n)),
    )


def ssfr2_raw(
    handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    x: torch.Tensor,
    incx: int,
    y: torch.Tensor,
    incy: int,
    arf: torch.Tensor,
) -> None:
    """Low-level ssfr2: integer enum params, explicit incx/incy."""
    _validate(x, "x")
    _validate(y, "y")
    _validate(arf, "arf")
    _ssfr2_C(
        handle,
        transr,
        uplo,
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, incx) if alpha else 0),
        incx,
        _ptr(y, "y", _vec(n, incy) if alpha else 0),
        incy,
        _ptr(arf, "arf", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# ssfr2k — Symmetric Rank-2K update in RFP format
# ---------------------------------------------------------------------------
def ssfr2k(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
    ldb: int = None,
) -> None:
    """In-place symmetric rank-2k update:
    C := alpha*op(A)*op(B)^T + alpha*op(B)*op(A)^T + beta*C

    trans='T':  op(A)=A^T, op(B)=B^T — A and B are k×n (each row-major k×n).
    trans='N':  op(A)=A,   op(B)=B   — A and B are n×k.

    Args:
        A:      float32 CUDA matrix (2-D, contiguous).
        B:      float32 CUDA matrix, same shape and layout as A.
        C:      1-D float32 CUDA tensor of size n*(n+1)//2 (RFP format, in/out).
        alpha:  Scalar multiplier (default 1.0).
        beta:   Scalar for C (default 0.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        trans:  Operation on A and B: 'N' or 'T' (default 'T').
        n:      Matrix order (inferred from C.numel() if not given).
        k:      Inner dimension (inferred from A.shape if not given).
        lda:    Leading dimension of A (inferred from A.shape if not given).
        ldb:    Leading dimension of B (inferred from B.shape if not given).
    """
    _validate(A, "A")
    _validate(B, "B")
    _validate(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    trans_upper = trans.upper()
    if k is None:
        k = A.shape[1] if trans_upper == "T" else A.shape[0]
    if lda is None:
        lda = A.shape[-1]
    if ldb is None:
        ldb = B.shape[-1]
    _ssfr2k_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        _op(trans),
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(_op(trans), n, k, lda) if alpha else 0),
        lda,
        _ptr(B, "B", _rank(_op(trans), n, k, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


def ssfr2k_raw(
    handle,
    transr: int,
    uplo: int,
    trans: int,
    n: int,
    k: int,
    alpha: float,
    A: torch.Tensor,
    lda: int,
    B: torch.Tensor,
    ldb: int,
    beta: float,
    C: torch.Tensor,
) -> None:
    """Low-level ssfr2k: integer enum params, all dimensions explicit."""
    _validate(A, "A")
    _validate(B, "B")
    _validate(C, "C")
    _ssfr2k_C(
        handle,
        transr,
        uplo,
        trans,
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0),
        lda,
        _ptr(B, "B", _rank(trans, n, k, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# ssfmm — Symmetric matrix-matrix multiply in RFP format
# ---------------------------------------------------------------------------
def ssfmm(
    arf: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    side: str = "L",
    n_A: int = None,
) -> torch.Tensor:
    """Symmetric matrix-matrix multiply using RFP format matrix A:

    side='L':  C := alpha * A * B + beta * C   (A is m×m)
    side='R':  C := alpha * B * A + beta * C   (A is n×n)

    B and C are ordinary (row-major, contiguous) m×n float32 PyTorch tensors.

    Args:
        arf:    1-D float32 CUDA tensor, RFP-packed symmetric matrix A.
        B:      2-D float32 CUDA tensor (m×n), row-major (contiguous).
        C:      2-D float32 CUDA tensor (m×n), row-major (contiguous).
                Created as zeros if not provided.
        alpha:  Scalar multiplier (default 1.0).
        beta:   Scalar for C (default 0.0).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle stored, 'L' or 'U' (default 'U').
        side:   'L' (A on left) or 'R' (A on right) (default 'L').
        n_A:    Order of A (inferred from arf.numel() if not given).

    Returns:
        C tensor (same object if supplied, else a new zeros tensor).
    """
    _validate(arf, "arf")
    _validate(B, "B")
    if B.ndim != 2:
        raise ValueError(f"B must be a 2-D tensor, got shape {B.shape}")

    m, n = B.shape[0], B.shape[1]

    if n_A is None:
        n_A = _n_from_rfp(arf.numel())

    _side(side)  # validates
    side_upper = side.upper()
    if side_upper == "L" and n_A != m:
        raise ValueError(f"side='L': A is {n_A}×{n_A} but B has {m} rows")
    if side_upper == "R" and n_A != n:
        raise ValueError(f"side='R': A is {n_A}×{n_A} but B has {n} cols")

    if C is None:
        C = torch.zeros(m, n, dtype=torch.float32, device=arf.device)
    _validate(C, "C")
    if C.shape != (m, n):
        raise ValueError(f"C must be {m}×{n}, got {C.shape}")

    # A row-major m×n tensor is its transpose in column-major order: A @ B <-> B^T @ A,
    # so swap the side and the dimensions.
    _ssfmm_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        SIDE_RIGHT if side_upper == "L" else SIDE_LEFT,
        n,
        m,
        float(alpha),
        _ptr(arf, "arf", _rfp(n_A) if alpha else 0),
        _ptr(B, "B", _dense(n, m, max(n, 1)) if alpha else 0),
        max(n, 1),
        float(beta),
        _ptr(C, "C", _dense(n, m, max(n, 1))),
        max(n, 1),
    )
    return C


def ssfmm_raw(
    handle,
    transr: int,
    uplo: int,
    side: int,
    m: int,
    n: int,
    alpha: float,
    arf: torch.Tensor,
    B: torch.Tensor,
    ldb: int,
    beta: float,
    C: torch.Tensor,
    ldc: int,
) -> None:
    """Low-level ssfmm: integer enum params, all dimensions explicit."""
    _validate(arf, "arf")
    _validate(B, "B")
    _validate(C, "C")
    _ssfmm_C(
        handle,
        transr,
        uplo,
        side,
        m,
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(m if side == SIDE_LEFT else n) if alpha else 0),
        _ptr(B, "B", _dense(m, n, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _dense(m, n, ldc)),
        ldc,
    )


# ===========================================================================
# Double-precision (D-prefix) API
# ===========================================================================


# ---------------------------------------------------------------------------
# dstrttf / dstfttr — double RFP ↔ full triangular format conversion
# ---------------------------------------------------------------------------
def dstrttf(
    A: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Convert a full triangular double matrix to RFP packed format.

    Args:
        A:      float64 contiguous CUDA tensor of shape (n, n).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle to read from A, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from A.shape[0] if not given).

    Returns:
        1-D float64 CUDA tensor of size n*(n+1)//2 in RFP format.
    """
    _validate64(A, "A")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square 2-D tensor, got shape {A.shape}")
    if n is None:
        n = A.shape[0]
    nt = n * (n + 1) // 2
    arf = torch.empty(nt, dtype=torch.float64, device=A.device)
    _dstrttf_C(
        _get_handle(), _op(transr), _fill(uplo), n, _ptr(A, "A", _dense(n, n, n)), n,
        _ptr(arf, "arf", _rfp(n))
    )
    return arf


def dstfttr(
    arf: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Convert an RFP packed double tensor to a full triangular matrix.

    Args:
        arf:    float64 contiguous CUDA tensor of size n*(n+1)//2 (RFP format).
        transr: RFP storage variant, 'N' or 'T' (default 'T').
        uplo:   Triangle to write in the output, 'L' or 'U' (default 'U').
        n:      Matrix order (inferred from arf.numel() if not given).

    Returns:
        float64 CUDA tensor of shape (n, n) with one triangle filled.
    """
    _validate64(arf, "arf")
    if n is None:
        n = _n_from_rfp(arf.numel())
    A = torch.zeros(n, n, dtype=torch.float64, device=arf.device)
    _dstfttr_C(
        _get_handle(), _op(transr), _fill(uplo), n, _ptr(arf, "arf", _rfp(n)),
        _ptr(A, "A", _dense(n, n, n)), n
    )
    return A


def dstrttf_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
    lda: int,
    arf: torch.Tensor,
) -> None:
    """Low-level full triangular → double RFP format conversion."""
    _validate64(A, "A")
    _validate64(arf, "arf")
    _dstrttf_C(
        handle, transr, uplo, n, _ptr(A, "A", _dense(n, n, lda)), lda, _ptr(arf, "arf", _rfp(n)),
    )


def dstfttr_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    arf: torch.Tensor,
    A: torch.Tensor,
    lda: int,
) -> None:
    """Low-level double RFP format → full triangular conversion."""
    _validate64(arf, "arf")
    _validate64(A, "A")
    _dstfttr_C(
        handle, transr, uplo, n, _ptr(arf, "arf", _rfp(n)), _ptr(A, "A", _dense(n, n, lda)), lda,
    )


# ---------------------------------------------------------------------------
# dsfrk — double symmetric rank-k update
# ---------------------------------------------------------------------------
def dsfrk(
    A: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
) -> None:
    """Double-precision symmetric rank-k update into RFP-packed storage."""
    _validate64(A, "A")
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    trans_upper = trans.upper()
    if k is None:
        k = A.shape[1] if trans_upper == "T" else A.shape[0]
    if lda is None:
        lda = A.shape[-1]
    _dsfrk_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        _op(trans),
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(_op(trans), n, k, lda) if alpha else 0),
        lda,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


def dsfrk_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    trans: int,
    n: int,
    k: int,
    alpha: float,
    A: torch.Tensor,
    lda: int,
    beta: float,
    C: torch.Tensor,
) -> None:
    """Low-level dsfrk."""
    _validate64(A, "A")
    _validate64(C, "C")
    _dsfrk_C(
        handle,
        transr,
        uplo,
        trans,
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0),
        lda,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# dpftrf — double Cholesky factorization
# ---------------------------------------------------------------------------
def dpftrf(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
    check: bool = True,
) -> int:
    """Double-precision in-place Cholesky factorization of RFP-packed matrix."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    info = _dpftrf_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    if check and info != 0:
        raise torch.linalg.LinAlgError(
            f"dpftrf: matrix is not positive definite "
            f"(leading minor of order {info} is not positive definite)"
        )
    return info


def dpftrf_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
) -> int:
    """Low-level dpftrf."""
    _validate64(A, "A")
    return _dpftrf_C(handle, transr, uplo, n, _ptr(A, "A", _rfp(n)))


# ---------------------------------------------------------------------------
# dpftrs — double triangular solve
# ---------------------------------------------------------------------------
def dpftrs(
    C: torch.Tensor,
    B: torch.Tensor,
    *,
    n: int = None,
    nrhs: int = None,
    transr: str = "T",
    uplo: str = "U",
) -> None:
    """Solve A * X = B using the double RFP Cholesky factor from ``dpftrf``."""
    _validate64(C, "C")
    _validate64(B, "B")
    if n is None:
        n = _n_from_rfp(C.numel())
    squeezed = B.ndim == 1
    if squeezed:
        B = B.unsqueeze(1)
    if nrhs is None:
        nrhs = B.shape[1]
    if B.shape[0] != n:
        raise ValueError(f"B has {B.shape[0]} rows but n={n}")
    B_f = B.t().contiguous()
    _dpftrs_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        nrhs,
        _ptr(C, "C", _rfp(n)),
        _ptr(B_f, "B", _dense(n, nrhs, n)),
        n,
    )
    B.copy_(B_f.t())
    if squeezed:
        B.squeeze_(1)


def dpftrs_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    nrhs: int,
    A: torch.Tensor,
    B: torch.Tensor,
    ldb: int,
) -> None:
    """Low-level dpftrs."""
    _validate64(A, "A")
    _validate64(B, "B")
    _dpftrs_C(
        handle, transr, uplo, n, nrhs, _ptr(A, "A", _rfp(n)), _ptr(B, "B", _dense(n, nrhs, ldb)), ldb,
    )


# ---------------------------------------------------------------------------
# dpftri — double SPD matrix inversion
# ---------------------------------------------------------------------------
def dpftri(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
) -> None:
    """Compute A^{-1} in-place from the double RFP Cholesky factor."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    _dpftri_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))


def dpftri_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    A: torch.Tensor,
) -> None:
    """Low-level dpftri."""
    _validate64(A, "A")
    _dpftri_C(handle, transr, uplo, n, _ptr(A, "A", _rfp(n)))


# ---------------------------------------------------------------------------
# dsfmv — double symmetric matrix-vector multiply
# ---------------------------------------------------------------------------
def dsfmv(
    arf: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> torch.Tensor:
    """Double-precision symmetric matrix-vector multiply: y := alpha*A*x + beta*y."""
    _validate64(arf, "arf")
    _validate64(x, "x")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if y is None:
        y = torch.zeros(n, dtype=torch.float64, device=arf.device)
    _validate64(y, "y")
    if x.numel() != n:
        raise ValueError(f"x has {x.numel()} elements but n={n}")
    if y.numel() != n:
        raise ValueError(f"y has {y.numel()} elements but n={n}")
    _dsfmv_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(n) if alpha else 0),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        float(beta),
        _ptr(y, "y", _vec(n, 1)),
        1,
    )
    return y


def dsfmv_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    arf: torch.Tensor,
    x: torch.Tensor,
    incx: int,
    beta: float,
    y: torch.Tensor,
    incy: int,
) -> None:
    """Low-level dsfmv."""
    _validate64(arf, "arf")
    _validate64(x, "x")
    _validate64(y, "y")
    _dsfmv_C(
        handle,
        transr,
        uplo,
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(n) if alpha else 0),
        _ptr(x, "x", _vec(n, incx) if alpha else 0),
        incx,
        float(beta),
        _ptr(y, "y", _vec(n, incy)),
        incy,
    )


# ---------------------------------------------------------------------------
# dlansf — double matrix norm in RFP format
# ---------------------------------------------------------------------------
def dlansf(
    C: torch.Tensor,
    norm: str = "1",
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> float:
    """Compute a norm of a double symmetric matrix stored in RFP format."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    return float(
        _dlansf_C(_get_handle(), _norm(norm), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    )


def dlansf_raw(
    handle: Handle,
    norm: int,
    transr: int,
    uplo: int,
    n: int,
    C: torch.Tensor,
) -> float:
    """Low-level dlansf."""
    _validate64(C, "C")
    return float(_dlansf_C(handle, norm, transr, uplo, n, _ptr(C, "C", _rfp(n))))


# ---------------------------------------------------------------------------
# dpfcon — double reciprocal condition number estimator
# ---------------------------------------------------------------------------
def dpfcon(
    C: torch.Tensor,
    anorm: float,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> float:
    """Estimate the reciprocal condition number from a double RFP Cholesky factor."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    return float(
        _dpfcon_C(
            _get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)), float(anorm)
        )
    )


def dpfcon_raw(
    handle: Handle,
    transr: int,
    uplo: int,
    n: int,
    C: torch.Tensor,
    anorm: float,
) -> float:
    """Low-level dpfcon."""
    _validate64(C, "C")
    return float(_dpfcon_C(handle, transr, uplo, n, _ptr(C, "C", _rfp(n)), float(anorm)))


def dpftrf_rcond(
    C: torch.Tensor,
    *,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
    check: bool = True,
) -> float:
    """Double-precision Cholesky + condition number estimate (dlansf+dpftrf+dpfcon)."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    anorm = float(
        _dlansf_C(_get_handle(), NORM_ONE, _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    )
    info = _dpftrf_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)))
    if check and info != 0:
        raise torch.linalg.LinAlgError(
            f"dpftrf_rcond: matrix is not positive definite "
            f"(leading minor of order {info} is not positive definite)"
        )
    if info != 0 or anorm == 0.0:
        return 0.0
    return float(
        _dpfcon_C(_get_handle(), _op(transr), _fill(uplo), n, _ptr(C, "C", _rfp(n)), anorm)
    )


# ---------------------------------------------------------------------------
# dsfr — double symmetric rank-1 update
# ---------------------------------------------------------------------------
def dsfr(
    arf: torch.Tensor,
    x: torch.Tensor,
    *,
    alpha: float = 1.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> None:
    """Double-precision in-place symmetric rank-1 update: arf := alpha*x*x^T + arf."""
    _validate64(arf, "arf")
    _validate64(x, "x")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if x.numel() != n:
        raise ValueError(f"x must have {n} elements, got {x.numel()}")
    _dsfr_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        _ptr(arf, "arf", _rfp(n)),
    )


def dsfr_raw(
    handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    x: torch.Tensor,
    incx: int,
    arf: torch.Tensor,
) -> None:
    """Low-level dsfr."""
    _validate64(x, "x")
    _validate64(arf, "arf")
    _dsfr_C(
        handle, transr, uplo, n, float(alpha), _ptr(x, "x", _vec(n, incx) if alpha else 0), incx, _ptr(arf, "arf", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# dsfr2 — double symmetric rank-2 update
# ---------------------------------------------------------------------------
def dsfr2(
    arf: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    alpha: float = 1.0,
    transr: str = "T",
    uplo: str = "U",
    n: int = None,
) -> None:
    """Double-precision in-place symmetric rank-2 update."""
    _validate64(arf, "arf")
    _validate64(x, "x")
    _validate64(y, "y")
    if n is None:
        n = _n_from_rfp(arf.numel())
    if x.numel() != n:
        raise ValueError(f"x must have {n} elements, got {x.numel()}")
    if y.numel() != n:
        raise ValueError(f"y must have {n} elements, got {y.numel()}")
    _dsfr2_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, 1) if alpha else 0),
        1,
        _ptr(y, "y", _vec(n, 1) if alpha else 0),
        1,
        _ptr(arf, "arf", _rfp(n)),
    )


def dsfr2_raw(
    handle,
    transr: int,
    uplo: int,
    n: int,
    alpha: float,
    x: torch.Tensor,
    incx: int,
    y: torch.Tensor,
    incy: int,
    arf: torch.Tensor,
) -> None:
    """Low-level dsfr2."""
    _validate64(x, "x")
    _validate64(y, "y")
    _validate64(arf, "arf")
    _dsfr2_C(
        handle,
        transr,
        uplo,
        n,
        float(alpha),
        _ptr(x, "x", _vec(n, incx) if alpha else 0),
        incx,
        _ptr(y, "y", _vec(n, incy) if alpha else 0),
        incy,
        _ptr(arf, "arf", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# dsfr2k — double symmetric rank-2k update
# ---------------------------------------------------------------------------
def dsfr2k(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
    ldb: int = None,
) -> None:
    """Double-precision in-place symmetric rank-2k update."""
    _validate64(A, "A")
    _validate64(B, "B")
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    trans_upper = trans.upper()
    if k is None:
        k = A.shape[1] if trans_upper == "T" else A.shape[0]
    if lda is None:
        lda = A.shape[-1]
    if ldb is None:
        ldb = B.shape[-1]
    _dsfr2k_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        _op(trans),
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(_op(trans), n, k, lda) if alpha else 0),
        lda,
        _ptr(B, "B", _rank(_op(trans), n, k, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


def dsfr2k_raw(
    handle,
    transr: int,
    uplo: int,
    trans: int,
    n: int,
    k: int,
    alpha: float,
    A: torch.Tensor,
    lda: int,
    B: torch.Tensor,
    ldb: int,
    beta: float,
    C: torch.Tensor,
) -> None:
    """Low-level dsfr2k."""
    _validate64(A, "A")
    _validate64(B, "B")
    _validate64(C, "C")
    _dsfr2k_C(
        handle,
        transr,
        uplo,
        trans,
        n,
        k,
        float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0),
        lda,
        _ptr(B, "B", _rank(trans, n, k, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _rfp(n)),
    )


# ---------------------------------------------------------------------------
# dsfmm — double symmetric matrix-matrix multiply
# ---------------------------------------------------------------------------
def dsfmm(
    arf: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    side: str = "L",
    n_A: int = None,
) -> torch.Tensor:
    """Double-precision symmetric matrix-matrix multiply using RFP format matrix A.

    B and C are ordinary (row-major, contiguous) m×n float64 PyTorch tensors; see ``ssfmm``.
    """
    _validate64(arf, "arf")
    _validate64(B, "B")
    if B.ndim != 2:
        raise ValueError(f"B must be a 2-D tensor, got shape {B.shape}")
    m, n = B.shape[0], B.shape[1]
    if n_A is None:
        n_A = _n_from_rfp(arf.numel())
    _side(side)  # validates
    side_upper = side.upper()
    if side_upper == "L" and n_A != m:
        raise ValueError(f"side='L': A is {n_A}×{n_A} but B has {m} rows")
    if side_upper == "R" and n_A != n:
        raise ValueError(f"side='R': A is {n_A}×{n_A} but B has {n} cols")
    if C is None:
        C = torch.zeros(m, n, dtype=torch.float64, device=arf.device)
    _validate64(C, "C")
    if C.shape != (m, n):
        raise ValueError(f"C must be {m}×{n}, got {C.shape}")
    # A row-major m×n tensor is its transpose in column-major order: A @ B <-> B^T @ A,
    # so swap the side and the dimensions.
    _dsfmm_C(
        _get_handle(),
        _op(transr),
        _fill(uplo),
        SIDE_RIGHT if side_upper == "L" else SIDE_LEFT,
        n,
        m,
        float(alpha),
        _ptr(arf, "arf", _rfp(n_A) if alpha else 0),
        _ptr(B, "B", _dense(n, m, max(n, 1)) if alpha else 0),
        max(n, 1),
        float(beta),
        _ptr(C, "C", _dense(n, m, max(n, 1))),
        max(n, 1),
    )
    return C


def dsfmm_raw(
    handle,
    transr: int,
    uplo: int,
    side: int,
    m: int,
    n: int,
    alpha: float,
    arf: torch.Tensor,
    B: torch.Tensor,
    ldb: int,
    beta: float,
    C: torch.Tensor,
    ldc: int,
) -> None:
    """Low-level dsfmm."""
    _validate64(arf, "arf")
    _validate64(B, "B")
    _validate64(C, "C")
    _dsfmm_C(
        handle,
        transr,
        uplo,
        side,
        m,
        n,
        float(alpha),
        _ptr(arf, "arf", _rfp(m if side == SIDE_LEFT else n) if alpha else 0),
        _ptr(B, "B", _dense(m, n, ldb) if alpha else 0),
        ldb,
        float(beta),
        _ptr(C, "C", _dense(m, n, ldc)),
        ldc,
    )


# ---------------------------------------------------------------------------
# FP64-emulated (Ozaki) routines — dsfrk_oz, dsfr2k_oz, dsfmm_oz, dpftrf_oz,
# dpftrs_oz, dpftri_oz. Results match the routine without the suffix; the
# work is done by large emulated FP64 matrix products, which are many times faster
# than native FP64 on consumer GPUs.
#
# Common keyword arguments:
#   mantissa_bits     None: the value from set_oz_mantissa_bits (automatic unless
#                     changed); 0: automatic; > 0: fixed number of mantissa bits.
#                     Automatic adapts to the data. Fixed (e.g. 55 or 63) is faster but
#                     loses accuracy when values span many orders of magnitude.
#   workspace_bytes   emulation workspace; 0: automatic (1-2 GiB)
#   mem_budget_bytes  target for all temporary GPU memory; 0: no target
#
# The workspace is kept between calls; release_oz_cache() frees it.
# ---------------------------------------------------------------------------
_OZ_MIN_CUBLAS = 130700


def cublas_version() -> tuple:
    """Version of the cuBLAS library in use, e.g. ``(13, 10, 0)``."""
    v = _get_handle().cublas_version()
    return (v // 10000, v // 100 % 100, v % 100)


def oz_available() -> bool:
    """True if the loaded cuBLAS supports the Ozaki-II emulation the ``*_oz`` routines need."""
    return _get_handle().cublas_version() >= _OZ_MIN_CUBLAS


def _oz_check_version(v: int) -> None:
    if v < _OZ_MIN_CUBLAS:
        raise RuntimeError(
            f"the *_oz routines need cuBLAS 13.7 or later (CUDA 13.4), but cuBLAS "
            f"{v // 10000}.{v // 100 % 100} is loaded. PyTorch loads the cuBLAS it was "
            f"installed with (this PyTorch: CUDA {torch.version.cuda}); install a build for "
            f"CUDA 13.4 or later, e.g. "
            f"pip install torch --index-url https://download.pytorch.org/whl/cu135"
        )


# Below this many right-hand sides the library uses the native routine unless min_rhs says otherwise
_OZ_MIN_RHS = 48


def _oz_args(handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes, nrhs=None, min_rhs=None):
    """Check the library version, make room for the workspace, and return the option arguments."""
    _oz_check_version(handle.cublas_version())
    if mantissa_bits is not None and mantissa_bits < 0:
        raise ValueError(f"mantissa_bits must be None or >= 0, got {mantissa_bits}")
    if nrhs is None or nrhs >= (_OZ_MIN_RHS if min_rhs is None or min_rhs < 0 else min_rhs):
        # PyTorch keeps freed tensors cached, which the library sees as used memory. The library's
        # own workspace and scratch from earlier calls are reused.
        default = (1 << 30) if n <= 16384 else (2 << 30)
        want = max(int(workspace_bytes), int(mem_budget_bytes), default) + (1 << 30)
        have = torch.cuda.mem_get_info()[0] + handle.oz_cache_size()
        if have < want and torch.cuda.memory_reserved() > torch.cuda.memory_allocated():
            torch.cuda.empty_cache()
    bits = -1 if mantissa_bits is None else int(mantissa_bits)
    return bits, int(workspace_bytes), int(mem_budget_bytes)


def set_oz_mantissa_bits(bits: int = 0) -> None:
    """Default precision of the ``*_oz`` routines on the current device: 0 = automatic,
    > 0 = fixed number of mantissa bits. A call's ``mantissa_bits`` argument overrides it."""
    if bits < 0:
        raise ValueError(f"bits must be >= 0, got {bits}")
    _get_handle().set_oz_mantissa_bits(int(bits))


def get_oz_mantissa_bits() -> int:
    """The value set with :func:`set_oz_mantissa_bits` (0 = automatic)."""
    return _get_handle().get_oz_mantissa_bits()


def release_oz_cache() -> None:
    """Free the GPU memory the ``*_oz`` routines keep between calls on the current device."""
    _get_handle().release_oz_cache()


def dsfrk_oz(
    A: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Symmetric rank-k update into RFP storage with emulated FP64; see :func:`dsfrk`."""
    if n is None:
        n = _n_from_rfp(C.numel())
    if k is None:
        k = A.shape[1] if trans.upper() == "T" else A.shape[0]
    dsfrk_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), _op(trans), n,
        k, alpha, A, A.shape[-1] if lda is None else lda, beta, C,
        mantissa_bits=mantissa_bits, workspace_bytes=workspace_bytes,
        mem_budget_bytes=mem_budget_bytes,
    )


def dsfrk_oz_raw(
    handle: Handle, transr: int, uplo: int, trans: int, n: int, k: int, alpha: float,
    A: torch.Tensor, lda: int, beta: float, C: torch.Tensor,
    *, mantissa_bits: int = None, workspace_bytes: int = 0, mem_budget_bytes: int = 0,
) -> None:
    """Low-level dsfrk_oz."""
    _validate64(A, "A")
    _validate64(C, "C")
    _dsfrk_oz_C(
        handle, transr, uplo, trans, n, k, float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0), lda, float(beta),
        _ptr(C, "C", _rfp(n)), *_oz_args(handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes),
    )


def dsfr2k_oz(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    trans: str = "T",
    n: int = None,
    k: int = None,
    lda: int = None,
    ldb: int = None,
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Symmetric rank-2k update in RFP storage with emulated FP64; see :func:`dsfr2k`."""
    if n is None:
        n = _n_from_rfp(C.numel())
    if k is None:
        k = A.shape[1] if trans.upper() == "T" else A.shape[0]
    dsfr2k_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), _op(trans), n,
        k, alpha, A, A.shape[-1] if lda is None else lda,
        B, B.shape[-1] if ldb is None else ldb, beta, C,
        mantissa_bits=mantissa_bits, workspace_bytes=workspace_bytes,
        mem_budget_bytes=mem_budget_bytes,
    )


def dsfr2k_oz_raw(
    handle: Handle, transr: int, uplo: int, trans: int, n: int, k: int, alpha: float,
    A: torch.Tensor, lda: int, B: torch.Tensor, ldb: int, beta: float, C: torch.Tensor,
    *, mantissa_bits: int = None, workspace_bytes: int = 0, mem_budget_bytes: int = 0,
) -> None:
    """Low-level dsfr2k_oz."""
    _validate64(A, "A")
    _validate64(B, "B")
    _validate64(C, "C")
    _dsfr2k_oz_C(
        handle, transr, uplo, trans, n, k, float(alpha),
        _ptr(A, "A", _rank(trans, n, k, lda) if alpha else 0), lda, _ptr(B, "B", _rank(trans, n, k, ldb) if alpha else 0), ldb,
        float(beta), _ptr(C, "C", _rfp(n)),
        *_oz_args(handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes),
    )


def dsfmm_oz(
    arf: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    transr: str = "T",
    uplo: str = "U",
    side: str = "L",
    min_rhs: int = None,
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> torch.Tensor:
    """Symmetric matrix-matrix multiply with emulated FP64.

    ``C = alpha * A @ B + beta * C`` (``side='L'``) or ``alpha * B @ A + beta * C``
    (``side='R'``), where ``arf`` is the RFP-packed symmetric matrix A, and B and C are ordinary
    (row-major, contiguous) m×n PyTorch tensors. Returns C, which is created if not given.
    With fewer than ``min_rhs`` right-hand sides (None: measured default, 0: never) the native
    routine is used.
    """
    _validate64(B, "B")
    if B.ndim != 2:
        raise ValueError(f"B must be a 2-D tensor, got shape {tuple(B.shape)}")
    m, n = B.shape
    n_A = _n_from_rfp(arf.numel())
    left = _side(side) == SIDE_LEFT
    if n_A != (m if left else n):
        raise ValueError(f"side={side!r}: A is {n_A}×{n_A} but B is {m}×{n}")
    if C is None:
        C = torch.zeros(m, n, dtype=torch.float64, device=arf.device)
    if tuple(C.shape) != (m, n):
        raise ValueError(f"C must be {m}×{n}, got {tuple(C.shape)}")
    # A row-major m×n tensor is its transpose in column-major order: A @ B <-> B^T @ A
    dsfmm_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), SIDE_RIGHT if left else SIDE_LEFT, n, m,
        alpha, arf, B, max(n, 1), beta, C, max(n, 1), min_rhs=min_rhs,
        mantissa_bits=mantissa_bits, workspace_bytes=workspace_bytes,
        mem_budget_bytes=mem_budget_bytes,
    )
    return C


def dsfmm_oz_raw(
    handle: Handle, transr: int, uplo: int, side: int, m: int, n: int, alpha: float,
    arf: torch.Tensor, B: torch.Tensor, ldb: int, beta: float, C: torch.Tensor, ldc: int,
    *, min_rhs: int = None, mantissa_bits: int = None, workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Low-level dsfmm_oz (B and C column-major, like dsfmm_raw)."""
    _validate64(arf, "arf")
    _validate64(B, "B")
    _validate64(C, "C")
    n_A, nrhs = (m, n) if side == SIDE_LEFT else (n, m)
    _dsfmm_oz_C(
        handle, transr, uplo, side, m, n, float(alpha), _ptr(arf, "arf", _rfp(n_A) if alpha else 0),
        _ptr(B, "B", _dense(m, n, ldb) if alpha else 0), ldb,
        float(beta), _ptr(C, "C", _dense(m, n, ldc)), ldc, -1 if min_rhs is None else int(min_rhs),
        *_oz_args(
            handle, n_A, mantissa_bits, workspace_bytes, mem_budget_bytes, nrhs, min_rhs
        ),
    )


def dpftrf_oz(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
    check: bool = True,
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> int:
    """In-place Cholesky factorization in RFP storage with emulated FP64; see :func:`dpftrf`."""
    if n is None:
        n = _n_from_rfp(C.numel())
    info = dpftrf_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), n, C, mantissa_bits=mantissa_bits,
        workspace_bytes=workspace_bytes, mem_budget_bytes=mem_budget_bytes,
    )
    if check and info != 0:
        raise torch.linalg.LinAlgError(
            f"dpftrf_oz: matrix is not positive definite "
            f"(leading minor of order {info} is not positive definite)"
        )
    return info


def dpftrf_oz_raw(
    handle: Handle, transr: int, uplo: int, n: int, A: torch.Tensor,
    *, mantissa_bits: int = None, workspace_bytes: int = 0, mem_budget_bytes: int = 0,
) -> int:
    """Low-level dpftrf_oz."""
    _validate64(A, "A")
    return _dpftrf_oz_C(
        handle, transr, uplo, n, _ptr(A, "A", _rfp(n)),
        *_oz_args(handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes),
    )


def dpftrs_oz(
    C: torch.Tensor,
    B: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
    min_rhs: int = None,
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Solve A * X = B in place from the RFP Cholesky factor with emulated FP64; see
    :func:`dpftrs`. With fewer than ``min_rhs`` right-hand sides (None: measured default,
    0: never) the native routine is used."""
    _validate64(C, "C")
    if n is None:
        n = _n_from_rfp(C.numel())
    if B.dtype != torch.float64 or not B.is_cuda:
        raise ValueError("B must be a float64 CUDA tensor")
    if B.ndim not in (1, 2) or B.shape[0] != n:
        raise ValueError(f"B must have {n} rows, got shape {tuple(B.shape)}")
    B2 = B if B.ndim == 2 else B.unsqueeze(1)
    X = B2.t().contiguous()  # the library wants column-major right-hand sides
    dpftrs_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), n, B2.shape[1], C, X, n, min_rhs=min_rhs,
        mantissa_bits=mantissa_bits, workspace_bytes=workspace_bytes,
        mem_budget_bytes=mem_budget_bytes,
    )
    B2.copy_(X.t())


def dpftrs_oz_raw(
    handle: Handle, transr: int, uplo: int, n: int, nrhs: int, A: torch.Tensor, B: torch.Tensor,
    ldb: int, *, min_rhs: int = None, mantissa_bits: int = None, workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Low-level dpftrs_oz (B column-major)."""
    _validate64(A, "A")
    _validate64(B, "B")
    _dpftrs_oz_C(
        handle, transr, uplo, n, nrhs, _ptr(A, "A", _rfp(n)), _ptr(B, "B", _dense(n, nrhs, ldb)), ldb,
        -1 if min_rhs is None else int(min_rhs),
        *_oz_args(
            handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes, nrhs, min_rhs
        ),
    )


def dpftri_oz(
    C: torch.Tensor,
    *,
    n: int = None,
    transr: str = "T",
    uplo: str = "U",
    mantissa_bits: int = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Compute A^{-1} in place from the RFP Cholesky factor with emulated FP64; see
    :func:`dpftri`. Unlike dpftri it needs no second copy of the matrix."""
    if n is None:
        n = _n_from_rfp(C.numel())
    dpftri_oz_raw(
        _get_handle(), _op(transr), _fill(uplo), n, C, mantissa_bits=mantissa_bits,
        workspace_bytes=workspace_bytes, mem_budget_bytes=mem_budget_bytes,
    )


def dpftri_oz_raw(
    handle: Handle, transr: int, uplo: int, n: int, A: torch.Tensor,
    *, mantissa_bits: int = None, workspace_bytes: int = 0, mem_budget_bytes: int = 0,
) -> None:
    """Low-level dpftri_oz."""
    _validate64(A, "A")
    _dpftri_oz_C(
        handle, transr, uplo, n, _ptr(A, "A", _rfp(n)),
        *_oz_args(handle, n, mantissa_bits, workspace_bytes, mem_budget_bytes),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = [
    # High-level API — single precision
    "ssfrk",
    "ssfr",
    "ssfr2",
    "ssfr2k",
    "ssfmm",
    "spftrf",
    "spftrs",
    "spftri",
    "ssfmv",
    "slansf",
    "spfcon",
    "spftrf_rcond",
    # High-level API — double precision
    "dsfrk",
    "dsfr",
    "dsfr2",
    "dsfr2k",
    "dsfmm",
    "dpftrf",
    "dpftrs",
    "dpftri",
    "dsfmv",
    "dlansf",
    "dpfcon",
    "dpftrf_rcond",
    # High-level API — emulated double precision
    "dsfrk_oz",
    "dsfr2k_oz",
    "dsfmm_oz",
    "dpftrf_oz",
    "dpftrs_oz",
    "dpftri_oz",
    "set_oz_mantissa_bits",
    "get_oz_mantissa_bits",
    "release_oz_cache",
    "oz_available",
    "cublas_version",
    # Diagonal utilities
    "rfp_diag_indices",
    "add_to_diagonal",
    # Stream control
    "set_stream",
    # Format conversion — single precision
    "strttf",
    "stfttr",
    # Format conversion — double precision
    "dstrttf",
    "dstfttr",
    # Low-level / power-user API — single precision
    "ssfrk_raw",
    "ssfr_raw",
    "ssfr2_raw",
    "ssfr2k_raw",
    "ssfmm_raw",
    "spftrf_raw",
    "spftrs_raw",
    "spftri_raw",
    "ssfmv_raw",
    "slansf_raw",
    "strttf_raw",
    "stfttr_raw",
    "spfcon_raw",
    # Low-level / power-user API — double precision
    "dsfrk_raw",
    "dsfr_raw",
    "dsfr2_raw",
    "dsfr2k_raw",
    "dsfmm_raw",
    "dpftrf_raw",
    "dpftrs_raw",
    "dpftri_raw",
    "dsfmv_raw",
    "dlansf_raw",
    "dstrttf_raw",
    "dstfttr_raw",
    "dpfcon_raw",
    "dsfrk_oz_raw",
    "dsfr2k_oz_raw",
    "dsfmm_oz_raw",
    "dpftrf_oz_raw",
    "dpftrs_oz_raw",
    "dpftri_oz_raw",
    "Handle",
    # Integer enum constants
    "OP_N",
    "OP_T",
    "FILL_LOWER",
    "FILL_UPPER",
    "NORM_MAX",
    "NORM_ONE",
    "NORM_FRO",
    "SIDE_LEFT",
    "SIDE_RIGHT",
]

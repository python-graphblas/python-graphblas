"""Tensor conversions to and from pydata/sparse (COO, GCXS, DOK) and scipy.sparse n-d arrays.

The Tensor methods ``from_pydata_sparse`` / ``to_pydata_sparse`` and ``from_scipy_sparse`` /
``to_scipy_sparse`` call these; they follow ``graphblas.io``'s functions of the same names.
"""

import itertools

import numpy as np

from .. import binary
from ..dtypes import BOOL, lookup_dtype
from . import tensor_layout as tl
from .tensor_layout import Layout


def _gcxs_states(shape):
    """The layout states GCXS can store: both groups nonempty and in increasing order (its
    compressed axes, sorted, are the rows; the others, sorted, the columns).
    """
    ndim = len(shape)
    states = set()
    for p in range(1, ndim):
        for rows in itertools.combinations(range(ndim), p):
            seq = rows + tuple(a for a in range(ndim) if a not in rows)
            if tl._valid_split(shape, seq, p):
                states.add((seq, p))
    return frozenset(states)


# A GCXS row pointer has one int64 for each group of its compressed axes, plus one. These limits
# count groups.
#
# Up to this many, or two per entry, a pointer is not worth a move: at two per entry it costs
# what the entries' indices and values do, and filling it is cheaper than the sort or copy of
# every entry that a move to a smaller pointer takes.
_GCXS_SMALL_POINTER = 2**20
# Past this many and past two per entry, the export refuses, whoever chose the axes. The memory
# then follows the shape and not the data. 2^28 groups is 2 GiB of pointer and a peak of about
# 3 GiB (1.5 times the pointer through a Matrix, measured), safe on a small machine; a 2^31
# pointer exhausts a 16 GB CI runner.
_GCXS_MAX_POINTER = 2**28


def _gcxs_choose(shape, nvals):
    """The axes a GCXS export compresses when none are asked for: ``(rows, states)``.

    ``rows`` is the split with the fewest groups. ``states`` holds the layouts a Matrix can have
    whose row pointer is small or no longer than that of ``rows``, so a layout already fine stays
    put. It is None when there are none: every Matrix layout of ``shape`` has far more groups
    than ``rows`` because the columns of ``rows`` are past 2^60, which GCXS allows (it stores
    them raveled in int64) and a Matrix dimension does not.
    """
    ndim = len(shape)
    splits = [
        rows
        for p in range(1, ndim)
        for rows in itertools.combinations(range(ndim), p)
        if tl.prod(shape, set(range(ndim)) - set(rows)) < 2**63
    ]
    rows = min(splits, key=lambda axes: tl.prod(shape, axes))
    limit = max(_GCXS_SMALL_POINTER, 2 * nvals, tl.prod(shape, rows))
    states = frozenset(
        (seq, p) for seq, p in _gcxs_states(shape) if tl.prod(shape, seq[:p]) <= limit
    )
    return rows, states or None


def _check_gcxs_split(shape, rows, nvals, *, chosen):
    """Refuse compressed axes whose GCXS array cannot be built or would swamp the machine."""
    cols = tuple(a for a in range(len(shape)) if a not in rows)
    if tl.prod(shape, cols) >= 2**63:
        raise ValueError(
            f"compressed_axes {rows} of shape {shape} leave {tl.prod(shape, cols)} column "
            "positions, which GCXS cannot ravel into int64 indices; compress more axes"
        )
    groups = tl.prod(shape, rows)
    if groups > max(_GCXS_MAX_POINTER, 2 * nvals):
        fewest = ", the fewest of any compressed axes" if chosen else ""
        raise ValueError(
            f"a GCXS array of shape {shape} compressing axes {rows} needs a row pointer of "
            f"{groups + 1} int64s ({(groups + 1) * 8 / 2**30:.3g} GiB{fewest}) for {nvals} "
            f"entries; use format='coo'"
            + ("" if chosen else " or compressed_axes with fewer positions")
        )


def _gcxs_from_coordinates(T, rows, sparse):
    """A GCXS array compressing ``rows``, built from the entries' coordinates.

    For a split no Matrix can hold, so ``M.to_csr()`` cannot provide its arrays.
    """
    shape = T._shape
    cols = tuple(a for a in range(T.ndim) if a not in rows)
    coords, values = T.to_coo(sort=False)
    r = tl.ravel(coords, shape, rows)
    c = tl.ravel(coords, shape, cols)
    order = np.lexsort((c, r))
    indptr = np.bincount(r + 1, minlength=tl.prod(shape, rows) + 1)
    np.cumsum(indptr, out=indptr)  # (in place: this can be the largest array of the export)
    return sparse.GCXS(
        (values[order], c[order], indptr), shape=shape, compressed_axes=rows, fill_value=0
    )


def _unravel_into(idx, shape, axes, out):
    """``tl.unravel`` writing each axis of ``axes`` into its row of the 2-d array ``out``,
    with no copy past the one into ``out``.
    """
    if not axes:
        return
    if len(axes) == 1:
        out[axes[0]] = idx
        return
    inner = axes[1:]
    for i, a in enumerate(reversed(inner)):
        q = out[axes[0]] if i == len(inner) - 1 else np.empty_like(idx)
        np.divmod(idx, shape[a], out=(q, out[a]))
        idx = q


def _rows_of(indptr):
    """The row of each entry of a CSR ``indptr``. ``np.repeat`` takes its counts as intp
    only, and pydata may store ``indptr`` as uint64.
    """
    counts = np.diff(indptr).astype(np.intp, copy=False)
    return np.repeat(np.arange(counts.size, dtype=np.int64), counts)


def _with_layout(cls, M, shape, lay, layout, name):
    """The Tensor of ``M`` stored in ``lay``, moved to ``layout`` (and pinned) if one is given."""
    if layout is None:
        return cls._from_M(M, shape, lay, name=name)
    target = tl.as_layout(layout, shape)
    M, lay = tl.relayout(M, shape, lay, target)
    return cls._from_M(M, shape, lay, pinned=True, name=name)


def _fill_hint(fill):
    """How to import a pydata/sparse array whose fill value is not 0."""
    if fill != fill:  # NaN: ``s - s.fill_value`` keeps the fill NaN
        return (
            "If the unstored positions are missing data, build the Tensor from the stored "
            'entries alone: ``c = s.asformat("coo")`` and '
            "``Tensor.from_coo(c.coords, c.data, shape=c.shape)``."
        )
    return "Convert ``s - s.fill_value`` (with a fill value of 0) instead."


def from_pydata_sparse(cls, s, *, dup_op=None, layout=None, name=None):
    try:
        import sparse
    except ImportError:  # pragma: no cover (import)
        raise ImportError("sparse is required to import from pydata sparse") from None
    if not isinstance(s, sparse.SparseArray):
        raise TypeError(
            "from_pydata_sparse only accepts objects from the `sparse` library; "
            "see https://sparse.pydata.org"
        )
    if not s.fill_value == 0:
        raise ValueError(
            f"from_pydata_sparse needs a fill value of 0; got {s.fill_value!r}. A Tensor has "
            "no fill value (a missing entry has no value), so another fill value would be "
            f"lost. {_fill_hint(s.fill_value)}"
        )
    dtype = lookup_dtype(s.dtype)
    shape = tuple(int(n) for n in s.shape)
    if isinstance(s, sparse.GCXS) and s.compressed_axes is not None:
        # GCXS is a CSR Matrix of the compressed axes (sorted) by the others (sorted): exactly
        # a Tensor layout, so its arrays import as they are (one copy each).
        rows = tuple(int(a) for a in s.compressed_axes)
        lay = Layout(rows, tuple(a for a in range(len(shape)) if a not in rows))
        nrows, ncols = tl.prod(shape, lay.rows), tl.prod(shape, lay.cols)
        indptr, indices = np.asarray(s.indptr), np.asarray(s.indices)
        if dup_op is None:
            # As pydata's todense: repeated coordinates add up
            dup_op = binary.lor if dtype == BOOL else binary.plus
        if not tl._valid_split(shape, lay.seq, len(rows)):
            # More than 2^60 column positions, too many for a Matrix. Decode the arrays here:
            # past 2^63 positions in all, pydata's own tocoo raises.
            coords = [None] * len(shape)
            tl.unravel(_rows_of(indptr), shape, lay.rows, coords)
            tl.unravel(indices.astype(np.int64), shape, lay.cols, coords)
            return cls.from_coo(
                coords, s.data, dtype, shape=shape, layout=layout, dup_op=dup_op, name=name
            )
        from .matrix import Matrix

        # GCXS promises neither sorted columns nor distinct ones (pydata checks neither),
        # and SuiteSparse takes its arrays unchecked: a repeat would make an invalid
        # Matrix. Rows strictly increasing (the usual case) import as they are; others
        # are built, with repeats combined by dup_op.
        increasing = indices[1:] > indices[:-1]
        ends = indptr[1:-1]
        increasing[ends[(ends > 0) & (ends < indices.size)] - 1] = True  # (row boundaries)
        if increasing.all():
            M = Matrix.ss.import_csr(
                nrows=nrows,
                ncols=ncols,
                indptr=indptr,
                col_indices=indices,
                values=s.data,
                dtype=dtype,
                sorted_cols=True,
            )
        else:
            M = tl.from_coo(_rows_of(indptr), indices, s.data, dtype, nrows, ncols, dup_op=dup_op)
        return _with_layout(cls, M, shape, lay, layout, name)
    if not isinstance(s, sparse.COO):
        s = s.asformat("coo")
    return cls.from_coo(
        s.coords, s.data, dtype, shape=shape, layout=layout, dup_op=dup_op, name=name
    )


def to_pydata_sparse(T, format="coo", *, compressed_axes=None):
    try:
        import sparse
    except ImportError:  # pragma: no cover (import)
        raise ImportError("sparse is required to export to pydata sparse") from None
    format = format.lower()
    if format not in {"coo", "dok", "gcxs"}:
        raise ValueError(f"Invalid format: {format}")
    if compressed_axes is not None and format != "gcxs":
        raise ValueError("compressed_axes applies to the 'gcxs' format only")
    if T.dtype._is_udt and T.dtype.np_type.subdtype is not None:
        raise ValueError(
            f"pydata sparse arrays hold one value per entry; {T.dtype} holds an array "
            "(as for a Matrix, whose export raises too)"
        )
    shape = T._shape
    if format == "gcxs" and T.ndim >= 2:
        nvals = T.nvals
        if compressed_axes is None:
            rows, targets = _gcxs_choose(shape, nvals)
            _check_gcxs_split(shape, rows, nvals, chosen=True)
        else:
            from .tensor import _normalize_axis

            rows = tuple(sorted({_normalize_axis(a, T.ndim) for a in compressed_axes}))
            cols = tuple(a for a in range(T.ndim) if a not in rows)
            if not rows or not cols:
                raise ValueError(
                    f"compressed_axes must be some but not all of the {T.ndim} axes; "
                    f"got {compressed_axes!r}"
                )
            _check_gcxs_split(shape, rows, nvals, chosen=False)
            targets = Layout(rows, cols) if tl._valid_split(shape, rows + cols, len(rows)) else None
        if targets is None:
            return _gcxs_from_coordinates(T, rows, sparse)
        # No move when the layout is one of the targets; else the cheapest move to one
        M, lay = tl.relayout(T._M, shape, T._layout, targets)
        indptr, cols, values = M.to_csr()
        return sparse.GCXS(
            (values, cols, indptr), shape=shape, compressed_axes=lay.rows, fill_value=0
        )
    # pydata COO is in C order without duplicates: the sorted coordinates (a relayout when
    # the layout is not the identity axis order), unraveled into the (ndim, nvals) array
    M, lay = tl.c_order(T._M, shape, T._layout)
    r, c, values = M.to_coo()
    indices = np.empty((T.ndim, len(values)), np.int64)
    _unravel_into(r.view(np.int64), shape, lay.rows, indices)
    _unravel_into(c.view(np.int64), shape, lay.cols, indices)
    s = sparse.COO(indices, values, shape=shape, sorted=True, has_duplicates=False, fill_value=0)
    return s if format == "coo" else s.asformat(format)


def _scipy_coo_needs(ndim):
    """The oldest scipy whose ``coo_array`` supports ``ndim``-d arrays, or None if this
    scipy does: scipy.sparse has n-d COO arrays from 1.15.
    """
    import scipy

    need = (1, 15) if ndim > 2 else (0,)
    if tuple(int(v) for v in scipy.__version__.split(".")[:2]) < need:
        return ".".join(map(str, need))
    return None


def from_scipy_sparse(cls, A, *, dup_op=None, layout=None, name=None):
    import scipy.sparse as ss

    if not ss.issparse(A):
        raise TypeError(f"from_scipy_sparse needs a scipy.sparse array or matrix; got {type(A)}")
    dtype = lookup_dtype(A.dtype)
    shape = tuple(int(n) for n in A.shape)
    if A.format in {"csr", "csc"} and A.ndim == 2 and A.has_canonical_format:
        from ..io import from_scipy_sparse as matrix_from_scipy_sparse

        # (CSR or CSC imported, one copy; a CSC Matrix is stored as its transpose by row)
        M = matrix_from_scipy_sparse(A)
        if tl.is_by_row(M):
            lay = Layout((0,), (1,))
        else:
            M = tl.flip_orientation(M)
            lay = Layout((1,), (0,))
        return _with_layout(cls, M, shape, lay, layout, name)
    if A.format != "coo":
        A = A.tocoo()
    if dup_op is None:
        # As scipy: repeated coordinates add up
        dup_op = binary.lor if dtype == BOOL else binary.plus
    return cls.from_coo(
        A.coords, A.data, dtype, shape=shape, layout=layout, dup_op=dup_op, name=name
    )


def to_scipy_sparse(T, format="coo"):
    import scipy
    import scipy.sparse as ss

    format = format.lower()
    if T.ndim == 2 and format != "coo":
        from ..io import to_scipy_sparse as matrix_to_scipy_sparse

        if T._layout == Layout((0,), (1,)):
            A = T._M
        elif T._layout == Layout((1,), (0,)):
            A = T._M.T  # (its CSC is the stored CSR)
        else:
            A = T.to_matrix((0,), copy=False)
        return matrix_to_scipy_sparse(A, format)
    if T.ndim == 0:
        raise ValueError("scipy.sparse has no 0-d arrays")
    if format != "coo":
        raise ValueError(
            f"to_scipy_sparse converts a {T.ndim}-d Tensor to 'coo' only; got format {format!r}"
        )
    if need := _scipy_coo_needs(T.ndim):
        raise NotImplementedError(
            f"a {T.ndim}-d scipy.sparse array requires scipy {need} or later; "
            f"this is scipy {scipy.__version__}"
        )
    # scipy's COO accepts any order, so export the stored order without moving data; it is C
    # order (canonical) when the layout is the identity axis order
    canonical = T._layout.seq == tuple(range(T.ndim))
    coords, values = T.to_coo(sort=canonical)
    A = ss.coo_array((values, coords), shape=T._shape)
    A.has_canonical_format = canonical
    return A

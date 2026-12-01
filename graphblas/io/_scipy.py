import math
import weakref

import numpy as np

from .. import backend
from ..core import NULL, ffi, lib
from ..core.matrix import Matrix
from ..core.utils import normalize_values, output_type
from ..core.vector import Vector
from ..dtypes import lookup_dtype


def from_scipy_sparse(A, *, dup_op=None, name=None, copy=True):
    """Create a Matrix from a scipy.sparse array or matrix.

    Input data in "csr" or "csc" format will be efficient when importing with SuiteSparse:GraphBLAS.

    Parameters
    ----------
    A : scipy.sparse
        Scipy sparse array or matrix
    dup_op : BinaryOp, optional
        Aggregation function for duplicate entries, which coo allows (as do csr and csc
        not in canonical format). Duplicates without it raise ValueError.
    name : str, optional
        Name of resulting Matrix
    copy : bool or None, default True
        Whether to copy the data of ``A``. With ``copy=False``, the Matrix reads the
        arrays of ``A`` in place, which saves memory, and is read-only; ValueError is
        raised if that is not possible. With ``copy=None``, the arrays are read in place
        if possible and copied otherwise. See :ref:`scipy-zero-copy` for when it is
        possible and what such a Matrix allows.

    Returns
    -------
    :class:`~graphblas.Matrix`

    """
    nrows, ncols = A.shape
    dtype = lookup_dtype(A.dtype)
    if copy is None or not copy:
        M = _borrow(A, dtype, name, required=copy is not None)
        if M is not None:
            return M
    if A.format in {"csr", "csc"} and not A.has_canonical_format:
        # An index may repeat within a row (column), and an import takes the indices
        # unchecked: a repeat would make an invalid Matrix. Build from coo instead, where
        # dup_op combines repeats.
        A = A.tocoo()
    if backend == "suitesparse" and A.format in {"csr", "csc"}:
        data = A.data
        is_iso = data.size > 0 and _same_bits(data)
        if is_iso:
            data = data[[0]]
        if A.format == "csr":
            return Matrix.ss.import_csr(
                nrows=nrows,
                ncols=ncols,
                indptr=A.indptr,
                col_indices=A.indices,
                values=data,
                is_iso=is_iso,
                sorted_cols=getattr(A, "_has_sorted_indices", False),
                name=name,
            )
        return Matrix.ss.import_csc(
            nrows=nrows,
            ncols=ncols,
            indptr=A.indptr,
            row_indices=A.indices,
            values=data,
            is_iso=is_iso,
            sorted_rows=getattr(A, "_has_sorted_indices", False),
            name=name,
        )
    if A.format == "csr":
        return Matrix.from_csr(A.indptr, A.indices, A.data, ncols=ncols, name=name)
    if A.format == "csc":
        return Matrix.from_csc(A.indptr, A.indices, A.data, nrows=nrows, name=name)
    if A.format != "coo":
        A = A.tocoo()
    return Matrix.from_coo(
        A.row, A.col, A.data, nrows=nrows, ncols=ncols, dtype=dtype, dup_op=dup_op, name=name
    )


def _check_compressed(A):
    """Raise ValueError if the index pointers or indices of the csr or csc ``A`` are invalid.

    scipy does not check that the indices are in range, nor, once it has cached
    ``has_canonical_format``, that the index pointers never decrease. SuiteSparse's import
    takes them unchecked: either fault makes an invalid Matrix, which SuiteSparse then reads
    and writes out of bounds. A secure import would check them in about 3 ms per 1e6
    entries; this takes 0.4 ms for 5e6 int32 indices. The order of the indices within each
    row (column) is what ``has_canonical_format`` says.
    """
    indptr = A.indptr
    nmajor, nminor = A.shape[::-1] if A.format == "csc" else A.shape
    if indptr.size != nmajor + 1:
        reason = f"there are {indptr.size} index pointers, not {nmajor + 1}"
    elif indptr[0] != 0:
        reason = f"the index pointers start at {indptr[0]}, not 0"
    elif not (indptr[:-1] <= indptr[1:]).all():
        reason = "the index pointers decrease"
    elif indptr[-1] > min(A.indices.size, A.data.size):
        reason = (
            f"the index pointers count {indptr[-1]} entries, more than the {A.indices.size} "
            f"indices or {A.data.size} values"
        )
    else:
        indices = A.indices[: indptr[-1]]
        if indices.size == 0 or (indices.min() >= 0 and indices.max() < nminor):
            return
        reason = f"an index is out of range for shape {A.shape}"
    raise ValueError(f"The arrays of the scipy.sparse array are invalid: {reason}")


def _same_bits(data):
    """Return whether every value of ``data`` has the same bits as the first.

    Unlike ``==``, this tells -0.0 from 0.0 and matches a NaN with itself, so an iso value
    stands for every value.
    """
    # Compare unsigned ints of up to 8 bytes, the widest numpy has: two per complex128
    unit = np.dtype(f"u{math.gcd(data.dtype.itemsize, 8)}")
    bits = np.ascontiguousarray(data).view(unit).reshape(data.size, -1)
    return bool((bits == bits[0]).all())


_INDEX_TYPES = {np.dtype(np.int32): "GrB_INT32", np.dtype(np.int64): "GrB_INT64"}


def _borrow(A, dtype, name, *, required):
    """A read-only Matrix that reads the arrays of ``A`` in place, or None to copy them.

    If they cannot be read in place, this raises ValueError when ``required`` and returns
    None otherwise. It raises ValueError either way when the arrays are invalid.
    """
    reason = _cannot_borrow(A)
    if reason is None:
        return _load_readonly(A, dtype, name)
    if required:
        raise ValueError(f"Unable to read the scipy.sparse array without a copy: {reason}")
    return None


def _cannot_borrow(A):
    """Why the arrays of ``A`` cannot be read in place, or None if they may be.

    Apart from ``has_canonical_format``, this checks only what costs O(1); the indices
    are checked by ``_load_readonly``.
    """
    if backend != "suitesparse":
        return f"the {backend} backend always copies"
    if not hasattr(lib, "GxB_load_Matrix_from_Container"):
        return "it needs SuiteSparse:GraphBLAS 10.0 or later"
    if A.format not in {"csr", "csc"}:
        return f"only csr and csc arrays can be read in place, not {A.format}"
    for arr, what in [(A.indptr, "index pointers"), (A.indices, "indices")]:
        if arr.dtype not in _INDEX_TYPES:
            return f"its {what} have data type {arr.dtype}, not int32 or int64"
    for arr, what in [(A.indptr, "index pointers"), (A.indices, "indices"), (A.data, "data")]:
        if not (arr.flags.c_contiguous and arr.flags.aligned):
            return f"its {what} are not a contiguous, aligned array"
    # A read-only Matrix can hold neither repeats nor unsorted indices, which SuiteSparse
    # sorts in place. scipy caches this flag; when it is not cached, it takes O(nnz).
    if not A.has_canonical_format:
        major = "row" if A.format == "csr" else "column"
        return (
            f"the indices of each {major} must be sorted with no repeats "
            "(A.sum_duplicates() makes them so)"
        )
    return None


def _load_readonly(A, dtype, name):
    """A read-only Matrix that reads the arrays of the csr or csc ``A``.

    SuiteSparse stores csr as a sparse Matrix by row and csc by column, in the same three
    arrays, with int32 or int64 indices. Loaded with ``GxB_IS_READONLY``, GraphBLAS
    neither writes to the arrays nor frees them, and an operation with the Matrix as its
    output raises OutputIsReadonly. A load checks only the sizes of the arrays, so
    ``_check_compressed`` checks the indices first.
    """
    _check_compressed(A)
    nvals = int(A.indptr[-1])
    arrays = (A.indptr, A.indices[:nvals], A.data[:nvals])
    indptr, indices, data = arrays
    by_col = A.format == "csc"
    M = Matrix(dtype, *A.shape, name=name)
    # The Matrix keeps the arrays alive; freeing it does not read them. By default,
    # weakref.finalize lets go at exit, in an atexit hook that runs before any hook
    # registered earlier than the first borrow, and such a hook may still read the Matrix.
    weakref.finalize(M, _keep_alive, arrays).atexit = False
    cont = ffi.new("GxB_Container*")
    _check(lib.GxB_Container_new(cont), "GxB_Container_new")
    try:
        c = cont[0]
        c.nrows, c.ncols = A.shape
        c.nrows_nonempty = c.ncols_nonempty = -1
        c.nvals = nvals
        c.format = lib.GxB_SPARSE
        c.orientation = lib.GrB_COLMAJOR if by_col else lib.GrB_ROWMAJOR
        c.iso = False
        c.jumbled = False
        for vec, arr, gtype in [
            (c.p, indptr, getattr(lib, _INDEX_TYPES[indptr.dtype])),
            (c.i, indices, getattr(lib, _INDEX_TYPES[indices.dtype])),
            (c.x, data, dtype._carg),
        ]:
            ptr = ffi.new("void**", ffi.cast("void*", arr.ctypes.data))
            _check(
                lib.GxB_Vector_load(
                    vec, ptr, gtype, arr.size, arr.nbytes, lib.GxB_IS_READONLY, NULL
                ),
                "GxB_Vector_load",
            )
        _check(lib.GxB_load_Matrix_from_Container(M.gb_obj[0], c, NULL), "GxB_load_Matrix")
    finally:
        lib.GxB_Container_free(cont)
    return M


def _keep_alive(arrays):
    """Do nothing: ``weakref.finalize`` holds ``arrays`` until it calls this."""


def _check(info, what):
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise RuntimeError(f"{what} failed with GrB_Info {info}")


def to_scipy_sparse(A, format="csr"):
    """Create a scipy.sparse array from a GraphBLAS Matrix or Vector.

    Parameters
    ----------
    A : Matrix or Vector
        GraphBLAS object to be converted
    format : str
        {'bsr', 'csr', 'csc', 'coo', 'lil', 'dia', 'dok'}

    Returns
    -------
    scipy.sparse array

    """
    import scipy.sparse as ss

    format = format.lower()
    if format not in {"bsr", "csr", "csc", "coo", "lil", "dia", "dok"}:
        raise ValueError(f"Invalid format: {format}")
    if output_type(A) is Vector:
        indices, data = A.to_coo()
        if format == "csc":
            return ss.csc_array((data, indices, [0, len(data)]), shape=(A._size, 1))
        rv = ss.csr_array((data, indices, [0, len(data)]), shape=(1, A._size))
        if format == "csr":
            return rv
    elif backend == "suitesparse" and format in {"csr", "csc"}:
        if A._is_transposed:
            info = A.T.ss.export("csc" if format == "csr" else "csr", sort=True)
            if "col_indices" in info:
                info["row_indices"] = info["col_indices"]
            else:
                info["col_indices"] = info["row_indices"]
        else:
            info = A.ss.export(format, sort=True)
        values = normalize_values(A, info["values"], None, (A._nvals,), info["is_iso"])
        if format == "csr":
            return ss.csr_array((values, info["col_indices"], info["indptr"]), shape=A.shape)
        return ss.csc_array((values, info["row_indices"], info["indptr"]), shape=A.shape)
    elif format == "csr":
        indptr, cols, vals = A.to_csr()
        return ss.csr_array((vals, cols, indptr), shape=A.shape)
    elif format == "csc":
        indptr, rows, vals = A.to_csc()
        return ss.csc_array((vals, rows, indptr), shape=A.shape)
    else:
        rows, cols, data = A.to_coo()
        rv = ss.coo_array((data, (rows, cols)), shape=A.shape)
        if format == "coo":
            return rv
    return rv.asformat(format)

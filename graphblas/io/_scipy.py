import math
import weakref

import numpy as np

from .. import backend
from ..core import NULL, ffi, lib
from ..core.matrix import Matrix
from ..core.utils import normalize_values, output_type
from ..core.vector import Vector
from ..dtypes import lookup_dtype
from ..exceptions import check_status_carg

# Keeps the arrays that a Matrix reads in place alive for as long as the Matrix
_borrowed_arrays = weakref.WeakKeyDictionary()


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
        If False, the Matrix reads the arrays of ``A`` in place and is read-only, and
        ValueError is raised if that is not possible. If None, copy only if that is not
        possible. See :ref:`scipy-zero-copy`.

    Returns
    -------
    :class:`~graphblas.Matrix`

    """
    if A.ndim != 2:
        raise ValueError(f"A must have 2 dimensions, not {A.ndim}")
    nrows, ncols = A.shape
    dtype = lookup_dtype(A.dtype)
    if A.format in {"csr", "csc"}:
        # An import takes the arrays unchecked. An index out of range, or index pointers that
        # decrease, would make an invalid Matrix, and scipy checks for them only when asked.
        A.check_format(full_check=True)
    if not copy:
        reason = _why_copy(A)
        if reason is None:
            return _borrow(A, dtype, name)
        if copy is not None:
            raise ValueError(f"Unable to read the scipy.sparse array without a copy: {reason}")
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


def _why_copy(A):
    """Return why a Matrix cannot read the arrays of ``A`` in place, or None if it can."""
    if backend != "suitesparse":
        return f"the {backend} backend always copies"
    if not hasattr(lib, "GxB_load_Matrix_from_Container"):
        return "it needs SuiteSparse:GraphBLAS 10.0 or later"
    if A.format not in {"csr", "csc"}:
        return f"only csr and csc arrays can be read in place, not {A.format}"
    if not A.has_canonical_format:
        return "its indices are not sorted, or repeat (A.sum_duplicates() fixes both)"
    if not all(x.flags.c_contiguous and x.flags.aligned for x in (A.indptr, A.indices, A.data)):
        return "its arrays are not all contiguous and aligned"
    return None


def _borrow(A, dtype, name):
    """Return a read-only Matrix that reads the arrays of the csr or csc ``A`` in place.

    SuiteSparse neither writes to nor frees an array loaded with ``GxB_IS_READONLY``.
    """
    rv = Matrix(dtype, *A.shape, name=name)
    arrays = _borrowed_arrays[rv.gb_obj] = (A.indptr, A.indices, A.data)
    # check_format gives both index arrays the same dtype, int32 or int64
    index_type = lib.GrB_INT32 if A.indices.dtype == np.int32 else lib.GrB_INT64
    container = ffi.new("GxB_Container*")
    check_status_carg(lib.GxB_Container_new(container), "Matrix", rv.gb_obj[0])
    try:
        c = container[0]
        c.nrows, c.ncols = A.shape
        c.nvals = A.nnz
        c.format = lib.GxB_SPARSE
        c.orientation = lib.GrB_ROWMAJOR if A.format == "csr" else lib.GrB_COLMAJOR
        types = (index_type, index_type, dtype._carg)
        for v, x, type_ in zip((c.p, c.i, c.x), arrays, types, strict=True):
            data = ffi.new("void**", ffi.cast("void*", x.ctypes.data))
            info = lib.GxB_Vector_load(v, data, type_, x.size, x.nbytes, lib.GxB_IS_READONLY, NULL)
            check_status_carg(info, "Vector", v)
        info = lib.GxB_load_Matrix_from_Container(rv.gb_obj[0], c, NULL)
        check_status_carg(info, "Matrix", rv.gb_obj[0])
    finally:
        lib.GxB_Container_free(container)
    return rv


def _same_bits(data):
    """Return whether every value of ``data`` has the same bits as the first.

    Unlike ``==``, this tells -0.0 from 0.0 and matches a NaN with itself, so an iso value
    stands for every value.
    """
    # Compare unsigned ints of up to 8 bytes, the widest numpy has: two per complex128
    unit = np.dtype(f"u{math.gcd(data.dtype.itemsize, 8)}")
    bits = np.ascontiguousarray(data).view(unit).reshape(data.size, -1)
    return bool((bits == bits[0]).all())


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

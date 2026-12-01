import math

import numpy as np

from .. import backend
from ..core.matrix import Matrix
from ..core.utils import normalize_values, output_type
from ..core.vector import Vector
from ..dtypes import lookup_dtype


def from_scipy_sparse(A, *, dup_op=None, name=None):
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

    Returns
    -------
    :class:`~graphblas.Matrix`

    """
    nrows, ncols = A.shape
    dtype = lookup_dtype(A.dtype)
    if A.format in {"csr", "csc"} and not A.has_canonical_format:
        # An index may repeat within a row (column), and an import takes the indices
        # unchecked: a repeat would make an invalid Matrix. Build from coo instead, where
        # dup_op combines repeats.
        A = A.tocoo()
    if A.format in {"csr", "csc"}:
        _check_compressed(A)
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

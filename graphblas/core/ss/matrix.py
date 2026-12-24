import itertools
import math
import operator
import os
import threading
from functools import wraps
from threading import get_ident

import numpy as np
from suitesparse_graphblas.utils import claim_buffer, claim_buffer_2d

import graphblas as gb

from ... import binary, monoid
from ...dtypes import _INDEX, BOOL, INT64, UINT64, lookup_dtype
from ...exceptions import (
    IndexOutOfBound,
    InvalidValue,
    _error_code_lookup,
    check_status,
    check_status_carg,
)
from .. import NULL, ffi, lib
from ..base import _finish_pending, _sole, call
from ..descriptor import call_in_context
from ..operator import get_typed_op
from ..udt import _element_value
from ..utils import (
    _CArray,
    _distinct_buffers,
    _MatrixArray,
    _ownable,
    _ownable_copy,
    _Pointer,
    check_values_size,
    get_order,
    get_shape,
    index_or_none,
    ints_to_numpy_buffer,
    normalize_chunks,
    output_type,
    values_to_numpy_buffer,
    wrapdoc,
)
from ._utils import (
    _pack_securely,
    _resolve_serialized_dtype,
    _retype,
    _serialized_udt,
    _unclaim_taken,
    njit,
    prange,
)
from .config import BaseConfig
from .descriptor import get_descriptor
from .readonly import check_owns_arrays, freeze, thaw

ffi_new = ffi.new


def _pad_one_vector(indptr, hyperlist, nvec, nvectors):
    """Pad the arrays of an empty hypersparse Matrix that has only one row (or column).

    SuiteSparse requires two index pointers and one hyperlist entry for such a Matrix, even
    when ``nvec`` is 0 and it does not read them. An export gives ``nvec + 1`` and ``nvec``.
    """
    if nvec == 0 and nvectors == 1:
        if indptr.size == 1:
            indptr = _ownable_copy(np.repeat(indptr, 2), "C")
        if hyperlist.size == 0:
            hyperlist = _ownable_copy(np.zeros(1, np.uint64), "C")
    return indptr, hyperlist


def _iterator_value_getter(dtype):
    """Return the function that reads the value of the entry an iterator is on."""
    if not dtype._is_udt:
        return getattr(lib, f"GxB_Iterator_get_{dtype.name}")
    buf = ffi_new("char[]", dtype.np_type.itemsize)

    def get_udt(it):
        lib.GxB_Iterator_get_UDT(it, buf)
        return _element_value(dtype, buf)

    return get_udt


def _claim_values_2d(cdata, cdata_size, nrows, ncols, dtype, is_c_order):
    """Like ``claim_buffer_2d``, for values, but keep each array-UDT element contiguous.

    GraphBLAS stores an array UDT's element as one contiguous block. Given a subarray
    dtype in column order, ``claim_buffer_2d`` makes the element's own axes the
    slowest, so ``values[i, j]`` would not be the entry at ``(i, j)``. It also raises
    ValueError for a subarray dtype when the buffer has more than ``nrows * ncols``
    elements, which GraphBLAS can hand over: a full matrix resized smaller keeps its
    buffer.

    Row order with a buffer of exactly the right size still goes to ``claim_buffer_2d``,
    whose array owns the buffer, so packing the values back can take them without a copy.
    """
    if not dtype.shape or (is_c_order and cdata_size == nrows * ncols):
        return claim_buffer_2d(ffi, cdata, cdata_size, nrows, ncols, dtype, is_c_order)
    values = claim_buffer(ffi, cdata, cdata_size, dtype)[: nrows * ncols]
    if is_c_order:
        return values.reshape(nrows, ncols, *dtype.shape)
    return values.reshape(ncols, nrows, *dtype.shape).swapaxes(0, 1)


def _values_in_column_order(values, dtype, copy):
    """Return ``(values, dtype, owner, c_contiguous)`` for a fullc or bitmapc import.

    GraphBLAS takes ``owner``'s memory, which has the elements in column order: as
    ``owner`` if ``c_contiguous``, else as ``owner.T``.

    An array UDT keeps each element contiguous. Fortran order of the whole array, as
    other types use, would put the element's own axes slowest, so GraphBLAS would read
    each element from scattered numbers. Values with one element per entry
    (``values[i, j]``) have their two entry axes swapped into a copy. These are taken
    as they are: a list of elements already in column order (as ``raw=True`` exports
    them), numbers flat in that order, or one element (for an iso value).
    """
    # Converted once, to see the shape (and infer an array UDT from it). An array UDT's
    # layout is decided below; other values go straight to Fortran order.
    given = values
    if isinstance(given, np.ndarray):
        array_udt = given.ndim > 2 if dtype is None else bool(lookup_dtype(dtype).np_type.shape)
    else:
        array_udt = False
    values, dtype = values_to_numpy_buffer(
        values, dtype, order="K" if array_udt else "F", subarray_after=2
    )
    # When converting an ndarray to another dtype or order makes a new array, that array
    # needs no second copy to be safe to hand over. Any other input is copied again when
    # ``copy`` is set, since an object's ``__array__`` may return an array the object
    # keeps. An empty array is copied too, which costs nothing: ``np.may_share_memory``
    # is False for an empty array even against itself, so it cannot tell the caller's
    # array from a new one.
    if (
        copy
        and isinstance(given, np.ndarray)
        and given.size > 0
        and not np.may_share_memory(values, given)
    ):
        copy = False
    sub = dtype.np_type.shape
    if sub and values.ndim == 2 + len(sub) and values.shape[2:] == sub:
        return values, dtype, _ownable_copy(values.swapaxes(0, 1), "C"), True
    if sub and values.ndim > 1 and values.shape[1:] != sub and values.shape != sub:
        dims = ", ".join(map(str, sub))
        raise ValueError(
            f"values of {dtype} in column order must have shape (nrows, ncols, {dims}) "
            f"for an element per entry, (n, {dims}) or (n,) for a list in column order, "
            f"or {sub} for one element, not {values.shape}"
        )
    values, dtype = values_to_numpy_buffer(
        values, dtype, copy=copy, ownable=True, order="C" if sub else "F", subarray_after=2
    )
    return values, dtype, values, bool(sub)


def _drop_empty_vectors(indptr, hyperlist, nvec, nvectors, secure_import):
    """Leave the rows (or columns) without entries out of the list of a hypersparse Matrix.

    SuiteSparse uses the entries of the next row for such a row, which gives wrong sums and
    products, or a crash. ``nvec`` and ``nvectors``, the numbers of listed and of all rows, are
    computed if they are None. Lists that SuiteSparse would reject are returned as they are.
    """
    if nvec is None:
        nvec = hyperlist.size
    if nvectors is None:
        nvectors = hyperlist[-1] + np.uint64(1) if hyperlist.size else 0
    if 0 < nvec < indptr.size and nvec <= hyperlist.size:
        listed = hyperlist[:nvec]
        is_empty = indptr[:nvec] == indptr[1 : nvec + 1]
        if is_empty.any() and not (
            secure_import and (listed[-1] >= nvectors or (listed[1:] <= listed[:-1]).any())
        ):
            keep = np.flatnonzero(~is_empty)
            nvec = keep.size
            if nvec > 0:  # Otherwise, nothing in the arrays is read
                indptr = _ownable(indptr[np.append(keep, listed.size)], "C")
                hyperlist = _ownable(listed[keep], "C")
    return indptr, hyperlist, nvec, nvectors


def head(matrix, n=10, dtype=None, *, sort=False):
    """Like ``matrix.to_coo()``, but only returns the first n elements.

    If sort is True, then the results will be sorted as appropriate for the internal format,
    otherwise the order of the result is not guaranteed.  Specifically, row-oriented formats
    (fullr, bitmapr, csr, hypercsr) will sort by row index first, then by column index.
    Column-oriented formats, naturally, will sort by column index first, then by row index.
    Formats fullr, fullc, bitmapr, and bitmapc should always return in sorted order.
    """
    if matrix._nvals <= n:
        return matrix.to_coo(dtype, sort=sort)
    if sort:
        matrix.wait()
    if dtype is None:
        dtype = matrix.dtype
    else:
        dtype = lookup_dtype(dtype)
    rows, cols, vals = zip(*itertools.islice(matrix.ss.iteritems(), n), strict=True)
    # Filled from a list, since np.array reads a tuple of records as one record, and
    # adds an array UDT's shape to the shape of each value.
    values = np.empty(len(vals), dtype.np_type)
    values[...] = list(vals)
    return np.array(rows, np.uint64), np.array(cols, np.uint64), values


def _check_orderable(dtype):
    """Raise if values of ``dtype`` are arrays: numpy would sort the numbers inside each one."""
    if dtype.np_type.subdtype is not None:
        raise TypeError(
            f'"smallest" and "largest" need values with an order; those of {dtype.name} are arrays'
        )


def _concat_mn(tiles, *, is_matrix=None):
    """Argument checking for ``Matrix.ss.concat`` and returns number of tiles in each dimension."""
    from ..matrix import Matrix, TransposedMatrix
    from ..vector import Vector

    valid_types = (Matrix, TransposedMatrix, Vector, Scalar)
    if not isinstance(tiles, (list, tuple)):
        raise TypeError(f"tiles argument must be list or tuple; got: {type(tiles)}")
    if not tiles:
        raise ValueError("tiles argument must not be empty")
    dummy = object.__new__(Matrix)
    m = len(tiles)
    n = None
    new_tiles = []
    for i, row_tiles in enumerate(tiles):
        if not isinstance(row_tiles, (list, tuple)):
            if not is_matrix and output_type(row_tiles) in {Vector, Scalar}:
                new_tiles.append(
                    dummy._expect_type(
                        row_tiles, (Vector, Scalar), within="ss.concat", argname="tiles"
                    )._as_matrix()
                )
                is_matrix = False
                n = 1
                continue
            raise TypeError(f"tiles must be lists or tuples; got: {type(row_tiles)}")
        if is_matrix is False:
            raise TypeError(f"Bad tile type for concat at position {i}")
        if n is None:
            n = len(row_tiles)
            if n == 0:
                raise ValueError("tiles must not be empty")
        elif len(row_tiles) != n:
            raise ValueError(
                f"tiles must all be the same length; got tiles of length {n} and "
                f"{len(row_tiles)}"
            )
        new_tiles.append(
            [
                _as_matrix(
                    dummy._expect_type(
                        tile,
                        valid_types,
                        within="ss.concat",
                        argname="tiles",
                        extra_message=f"Bad tile type for concat at position [{i}, {j}]",
                    )
                )
                for j, tile in enumerate(row_tiles)
            ]
        )
        is_matrix = True
    return new_tiles, m, n, is_matrix


def _check_sort_op(op):
    """Raise unless ``op``, the typed comparator for ``ss.sort``, may be a strict ordering.

    SuiteSparse:GraphBLAS 10.5.3 compares with op(a, b) and op(b, a) and breaks a tie by
    index only when both are false. An op that is true for equal values (le, ge, eq) makes
    its partition run past the array, and the process crashes or hangs; one that is true
    both ways for unequal values (ne, lxor) gives an arbitrary order. Of the built-in ops
    that return BOOL, only lt and gt (numpy's less and greater, and islt and isgt, which
    return BOOL for BOOL values) order values strictly; SuiteSparse rejects an op that does
    not return BOOL itself. An op of the user's own cannot be checked, and is the user's to
    get right.
    """
    from ... import _STANDARD_OPERATOR_NAMES

    if (
        op.return_type.name == "BOOL"
        and f"binary.{op.parent.name}" in _STANDARD_OPERATOR_NAMES
        and op.name not in {"lt", "gt", "numpy.less", "numpy.greater", "islt", "isgt"}
    ):
        raise ValueError(
            f"ss.sort needs a strict ordering as op, such as binary.lt (ascending) or "
            f"binary.gt (descending); binary.{op.name} is not one, and SuiteSparse:GraphBLAS "
            "may crash or hang with it, or return an arbitrary order"
        )


def _as_matrix(x):
    return x._as_matrix() if hasattr(x, "_as_matrix") else x


# numpy's largest array size: 2**63 - 1 on 64-bit platforms, but 2**31 - 1 on 32-bit ones
# such as WebAssembly, where a Matrix may still have more positions
_MAX_INTP = np.iinfo(np.intp).max


def _reshape_dims(shape, nrows, ncols=None):
    """The shape numpy would reshape an array of ``shape`` to (``nrows`` may be a tuple)."""
    size = shape[0] * shape[1]
    if size <= _MAX_INTP or size > 2**63 - 1:
        # numpy's rules and messages; past 2**63 - 1 positions numpy raises ValueError, on
        # 64-bit platforms too
        array = np.broadcast_to(False, shape)
        return (array.reshape(nrows) if ncols is None else array.reshape(nrows, ncols)).shape
    # The same rules in Python ints (a 32-bit platform, past 2**31 - 1 positions)
    if ncols is not None:
        dims = [nrows, ncols]
    else:
        try:
            dims = [operator.index(nrows)]
        except TypeError:
            dims = list(nrows)
    given = [operator.index(dim) for dim in dims]
    unknown = [i for i, dim in enumerate(given) if dim < 0]
    if len(unknown) > 1:
        raise ValueError("can only specify one unknown dimension")
    known = math.prod(dim for dim in given if dim >= 0)
    dims = list(given)
    if unknown and known > 0:
        dims[unknown[0]] = size // known
    if math.prod(dims) != size:
        shown = ",".join("newaxis" if dim < 0 else str(dim) for dim in given)
        shown += "," if len(given) == 1 else ""
        raise ValueError(f"cannot reshape array of size {size} into shape ({shown})")
    return tuple(dims)


class MatrixConfig(BaseConfig):
    """Get and set configuration options for this Matrix.

    See SuiteSparse:GraphBLAS documentation for more details.

    Config parameters
    -----------------
    format : str, {"by_row", "by_col"}
        Rowwise or columnwise orientation
    hyper_switch : double
        Threshold that determines when to switch to hypersparse format
    bitmap_switch : double
        Threshold that determines when to switch to bitmap format
    sparsity_control : Set[str] from {"hypersparse", "sparse", "bitmap", "full", "auto"}
        Allowed sparsity formats.  May be set with a single string or a set of strings.
    sparsity_status : str, {"hypersparse", "sparse", "bitmap", "full"}
        Current sparsity format
    """

    _get_function = "GxB_Matrix_Option_get"
    _set_function = "GxB_Matrix_Option_set"
    _options = {
        "format": (lib.GxB_FORMAT, "GxB_Format_Value"),
        "hyper_switch": (lib.GxB_HYPER_SWITCH, "double"),
        "bitmap_switch": (lib.GxB_BITMAP_SWITCH, "double"),
        "sparsity_control": (lib.GxB_SPARSITY_CONTROL, "int"),
        # read-only
        "sparsity_status": (lib.GxB_SPARSITY_STATUS, "int"),
    }
    _bitwise = {
        "sparsity_control": {
            "hypersparse": lib.GxB_HYPERSPARSE,
            "sparse": lib.GxB_SPARSE,
            "bitmap": lib.GxB_BITMAP,
            "full": lib.GxB_FULL,
            "auto": lib.GxB_AUTO_SPARSITY,
        },
    }
    _enumerations = {
        "format": {
            "by_row": lib.GxB_BY_ROW,
            "by_col": lib.GxB_BY_COL,
            # "no_format": lib.GxB_NO_FORMAT,  # Used by iterators; not valid here
        },
        "sparsity_status": {
            "hypersparse": lib.GxB_HYPERSPARSE,
            "sparse": lib.GxB_SPARSE,
            "bitmap": lib.GxB_BITMAP,
            "full": lib.GxB_FULL,
        },
    }
    _defaults = {
        "hyper_switch": lib.GxB_HYPER_DEFAULT,
        "format": lib.GxB_FORMAT_DEFAULT,
        "sparsity_control": "auto",
    }
    _read_only = {"sparsity_status"}


class ss:
    __slots__ = "_parent", "config"

    def __init__(self, parent):
        self._parent = parent
        self.config = MatrixConfig(parent)

    @property
    def nbytes(self):
        if get_ident() != _sole[0]:
            _finish_pending((self._parent,))
        size = ffi_new("size_t*")
        check_status(lib.GxB_Matrix_memoryUsage(size, self._parent._carg), self._parent)
        return size[0]

    @property
    def is_iso(self):
        if get_ident() != _sole[0]:
            _finish_pending((self._parent,))
        is_iso = ffi_new("bool*")
        check_status(lib.GxB_Matrix_iso(is_iso, self._parent._carg), self._parent)
        return is_iso[0]

    @property
    def iso_value(self):
        """The value of every entry of an iso-valued Matrix, as a Scalar.

        SuiteSparse can mark a Matrix with no entries as iso. It then has no value,
        and the Scalar is empty, as for an empty reduction. Raises ValueError if
        the Matrix is not iso-valued.
        """
        if self.is_iso:
            parent = self._parent
            if parent.nvals == 0:
                return Scalar(parent.dtype, name="")
            # This may not be thread-safe if the parent is being modified in another thread
            return Scalar.from_value(next(self.itervalues()), dtype=parent.dtype, name="")
        raise ValueError("Matrix is not iso-valued")

    @property
    def format(self):
        # Determine current format
        if get_ident() != _sole[0]:
            _finish_pending((self._parent,))
        parent = self._parent
        format_ptr = ffi_new("int32_t*")
        sparsity_ptr = ffi_new("int32_t*")
        check_status(
            lib.GxB_Matrix_Option_get_INT32(parent._carg, lib.GxB_FORMAT, format_ptr),
            parent,
        )
        check_status(
            lib.GxB_Matrix_Option_get_INT32(parent._carg, lib.GxB_SPARSITY_STATUS, sparsity_ptr),
            parent,
        )
        sparsity_status = sparsity_ptr[0]
        if sparsity_status == lib.GxB_HYPERSPARSE:
            format = "hypercs"
        elif sparsity_status == lib.GxB_SPARSE:
            format = "cs"
        elif sparsity_status == lib.GxB_BITMAP:
            format = "bitmap"
        elif sparsity_status == lib.GxB_FULL:
            format = "full"
        else:  # pragma: no cover (sanity)
            raise NotImplementedError(f"Unknown sparsity status: {sparsity_status}")
        if format_ptr[0] == lib.GxB_BY_COL:
            format = f"{format}c"
        else:
            format = f"{format}r"
        return format

    @property
    def orientation(self):
        if get_ident() != _sole[0]:
            _finish_pending((self._parent,))
        parent = self._parent
        format_ptr = ffi_new("int32_t*")
        check_status(
            lib.GxB_Matrix_Option_get_INT32(parent._carg, lib.GxB_FORMAT, format_ptr),
            parent,
        )
        if format_ptr[0] == lib.GxB_BY_COL:
            return "columnwise"
        return "rowwise"

    def build_diag(self, vector, k=0, **opts):
        """GxB_Matrix_diag.

        Construct a diagonal Matrix from the given vector.
        Existing entries in the Matrix are discarded.

        Parameters
        ----------
        vector : Vector
            Create a diagonal from this Vector.
        k : int, default 0
            Diagonal in question.  Use ``k>0`` for diagonals above the main diagonal,
            and ``k<0`` for diagonals below the main diagonal.

        See Also
        --------
        Matrix.diag
        Vector.diag

        """
        vector = self._parent._expect_type(
            vector, gb.Vector, within="ss.build_diag", argname="vector"
        )
        call(
            "GxB_Matrix_diag",
            [self._parent, vector, _as_scalar(k, INT64, is_cscalar=True), get_descriptor(**opts)],
        )

    def split(self, chunks, *, name=None, **opts):
        """GxB_Matrix_split.

        Split a Matrix into a 2D array of sub-matrices according to ``chunks``.

        This performs the opposite operation as ``concat``.

        ``chunks`` is short for "chunksizes" and indicates the chunk sizes for each dimension.
        ``chunks`` may be a single integer, or a length 2 tuple or list.  Example chunks:

        - ``chunks=10``
            - Split each dimension into chunks of size 10 (the last chunk may be smaller).
        - ``chunks=(10, 20)``
            - Split rows into chunks of size 10 and columns into chunks of size 20.
        - ``chunks=(None, [5, 10])``
            - Don't split rows into chunks, and split columns into two chunks of size 5 and 10.
        - ``chunks=(10, [20, None])``
            - Split columns into two chunks of size 20 and ``ncols - 20``

        See Also
        --------
        Matrix.ss.concat
        graphblas.ss.concat

        """
        from ..matrix import Matrix

        tile_nrows, tile_ncols = normalize_chunks(chunks, self._parent.shape)
        m = len(tile_nrows)
        n = len(tile_ncols)
        tiles = ffi.new("GrB_Matrix[]", m * n)
        call(
            "GxB_Matrix_split",
            [
                _MatrixArray(tiles, self._parent, name="tiles"),
                _as_scalar(m, _INDEX, is_cscalar=True),
                _as_scalar(n, _INDEX, is_cscalar=True),
                _CArray(tile_nrows),
                _CArray(tile_ncols),
                self._parent,
                get_descriptor(**opts),
            ],
        )
        rv = []
        dtype = self._parent.dtype
        if name is None:
            name = self._parent.name
        index = 0
        for i, nrows in enumerate(tile_nrows):
            cur = []
            for j, ncols in enumerate(tile_ncols):
                # Copy to a new handle so we can free `tiles`
                new_matrix = ffi.new("GrB_Matrix*")
                new_matrix[0] = tiles[index]
                tile = Matrix._from_obj(new_matrix, dtype, nrows, ncols, name=f"{name}_{i}x{j}")
                cur.append(tile)
                index += 1
            rv.append(cur)
        return rv

    def _concat(self, tiles, m, n, opts):
        from ..matrix import TransposedMatrix

        if get_ident() != _sole[0]:
            _finish_pending(tile for row_tiles in tiles for tile in row_tiles)
        ctiles = ffi.new("GrB_Matrix[]", m * n)
        index = 0
        for row_tiles in tiles:
            for j, tile in enumerate(row_tiles):
                if type(tile) is TransposedMatrix:
                    tile = row_tiles[j] = tile.new()
                ctiles[index] = tile.gb_obj[0]
                index += 1
        call(
            "GxB_Matrix_concat",
            [
                self._parent,
                _MatrixArray(ctiles, name="tiles"),
                _as_scalar(m, _INDEX, is_cscalar=True),
                _as_scalar(n, _INDEX, is_cscalar=True),
                get_descriptor(**opts),
            ],
        )

    def concat(self, tiles, **opts):
        """GxB_Matrix_concat.

        Concatenate a 2D list of Matrix objects into the current Matrix.
        Any existing values in the current Matrix will be discarded.
        To concatenate into a new Matrix, use ``graphblas.ss.concat``.

        Vectors may be used as ``Nx1`` Matrix objects.

        This performs the opposite operation as ``split``.

        See Also
        --------
        Matrix.ss.split
        graphblas.ss.concat

        """
        tiles, m, n, _is_matrix = _concat_mn(tiles, is_matrix=True)
        self._concat(tiles, m, n, opts)

    def build_scalar(self, rows, columns, value):
        """GxB_Matrix_build_Scalar.

        Like ``build``, but uses a scalar for all the values.

        See Also
        --------
        Matrix.build
        Matrix.from_coo

        """
        rows = ints_to_numpy_buffer(rows, np.uint64, name="row indices")
        columns = ints_to_numpy_buffer(columns, np.uint64, name="column indices")
        if rows.size != columns.size:
            raise ValueError(
                f"`rows` and `columns` lengths must match: {rows.size}, {columns.size}"
            )
        scalar = _as_scalar(value, self._parent.dtype, is_cscalar=False)  # pragma: is_grbscalar
        call(
            "GxB_Matrix_build_Scalar",
            [
                self._parent,
                _CArray(rows),
                _CArray(columns),
                scalar,
                _as_scalar(rows.size, _INDEX, is_cscalar=True),
            ],
        )

    def _begin_iter(self, seek):
        it_ptr = ffi.new("GxB_Iterator*")
        info = lib.GxB_Iterator_new(it_ptr)
        it = it_ptr[0]
        success = lib.GrB_SUCCESS
        if get_ident() != _sole[0]:
            _finish_pending((self._parent,))
        info = lib.GxB_Matrix_Iterator_attach(it, self._parent._carg, NULL)
        if info != success:  # pragma: no cover (safety)
            lib.GxB_Iterator_free(it_ptr)
            raise _error_code_lookup[info]("Matrix iterator failed to attach")
        if seek < 0:
            seek = max(0, seek + lib.GxB_Matrix_Iterator_getpmax(it))
        info = lib.GxB_Matrix_Iterator_seek(it, seek)
        if info != success:
            lib.GxB_Iterator_free(it_ptr)
            raise _error_code_lookup[info]("Matrix iterator failed to seek")
        return it_ptr

    def iterkeys(self, seek=0):
        """Iterate over all the row and column indices of a Matrix.

        Parameters
        ----------
        seek : int, default 0
            Index of entry to seek to.  May be negative to seek backwards from the end.
            Matrix objects in bitmap format seek as if it's full format (i.e., it
            ignores the bitmap mask).

        The Matrix should not be modified during iteration; doing so will
        result in undefined behavior.

        """
        try:
            it_ptr = self._begin_iter(seek)
        except StopIteration:
            return
        it = it_ptr[0]
        info = success = lib.GrB_SUCCESS
        key_func = lib.GxB_Matrix_Iterator_getIndex
        next_func = lib.GxB_Matrix_Iterator_next
        row_ptr = ffi_new("GrB_Index*")
        col_ptr = ffi_new("GrB_Index*")
        try:
            while info == success:
                key_func(it, row_ptr, col_ptr)
                yield (row_ptr[0], col_ptr[0])
                info = next_func(it)
        except GeneratorExit:
            pass
        else:
            if info != lib.GxB_EXHAUSTED:  # pragma: no cover (safety)
                raise _error_code_lookup[info]("Matrix iterator failed")
        finally:
            lib.GxB_Iterator_free(it_ptr)

    def itervalues(self, seek=0):
        """Iterate over all the values of a Matrix.

        Parameters
        ----------
        seek : int, default 0
            Index of entry to seek to.  May be negative to seek backwards from the end.
            Matrix objects in bitmap format seek as if it's full format (i.e., it
            ignores the bitmap mask).

        The Matrix should not be modified during iteration; doing so will
        result in undefined behavior.

        """
        try:
            it_ptr = self._begin_iter(seek)
        except StopIteration:
            return
        it = it_ptr[0]
        info = success = lib.GrB_SUCCESS
        val_func = _iterator_value_getter(self._parent.dtype)
        next_func = lib.GxB_Matrix_Iterator_next
        try:
            while info == success:
                yield val_func(it)
                info = next_func(it)
        except GeneratorExit:
            pass
        else:
            if info != lib.GxB_EXHAUSTED:  # pragma: no cover (safety)
                raise _error_code_lookup[info]("Matrix iterator failed")
        finally:
            lib.GxB_Iterator_free(it_ptr)

    def iteritems(self, seek=0):
        """Iterate over all the row, column, and value triples of a Matrix.

        Parameters
        ----------
        seek : int, default 0
            Index of entry to seek to.  May be negative to seek backwards from the end.
            Matrix objects in bitmap format seek as if it's full format (i.e., it
            ignores the bitmap mask).

        The Matrix should not be modified during iteration; doing so will
        result in undefined behavior.

        """
        try:
            it_ptr = self._begin_iter(seek)
        except StopIteration:
            return
        it = it_ptr[0]
        info = success = lib.GrB_SUCCESS
        key_func = lib.GxB_Matrix_Iterator_getIndex
        val_func = _iterator_value_getter(self._parent.dtype)
        next_func = lib.GxB_Matrix_Iterator_next
        row_ptr = ffi_new("GrB_Index*")
        col_ptr = ffi_new("GrB_Index*")
        try:
            while info == success:
                key_func(it, row_ptr, col_ptr)
                yield (row_ptr[0], col_ptr[0], val_func(it))
                info = next_func(it)
        except GeneratorExit:
            pass
        else:
            if info != lib.GxB_EXHAUSTED:  # pragma: no cover (safety)
                raise _error_code_lookup[info]("Matrix iterator failed")
        finally:
            lib.GxB_Iterator_free(it_ptr)

    def export(self, format=None, *, sort=False, give_ownership=False, raw=False, **opts):
        """GxB_Matrix_export_xxx.

        Parameters
        ----------
        format : str, optional
            If ``format`` is not specified, this method exports in the currently stored format.
            To control the export format, set ``format`` to one of:
                - "csr"
                - "csc"
                - "hypercsr"
                - "hypercsc"
                - "bitmapr"
                - "bitmapc"
                - "fullr"
                - "fullc"
                - "coor"
                - "cooc"
                - "coo"
                - "rowwise"
                - "columnwise"
            The last five ("coor", "cooc", "coo", "rowwise", "columnwise") are not native
            SuiteSparse formats.  "coor", "cooc", and "coo" export in coordinate formats.
            "coor" and "cooc" will always sort the row and column indices respectively.
            "rowwise" will export to "csr", "hypercsr", "bitmapr", or "fullr".
            "columnwise" will export to "csc", "hypercsc", "bitmapc", or "fullc".
        sort : bool, default False
            Whether to sort indices if the format is "csr", "csc", "hypercsr", "hypercsc",
            "coo", "coor", or "cooc".
        give_ownership : bool, default False
            Perform a zero-copy data transfer to Python if possible.  This gives ownership of
            the underlying memory buffers to NumPy.
            ** If True, this nullifies the current object, which should no longer be used! **
        raw : bool, default False
            If True, always return 1d arrays the same size as returned by SuiteSparse.
            If False, arrays may be trimmed to be the expected size, and 2d arrays are
            returned when format is "bitmapr", "bitmapc", "fullr", or "fullc".
            It may make sense to choose ``raw=True`` if one wants to use the data to perform
            a zero-copy import back to SuiteSparse.

        Returns
        -------
        dict; keys depend on ``format`` and ``raw`` arguments (see below).

        See Also
        --------
        Matrix.to_coo
        Matrix.ss.import_any

        Return values
            - Note: for ``raw=True``, arrays may be larger than specified.
            - Note: for an array UDT, ``values`` has the element's own axes after those
              shown, so with ``raw=False`` ``values[i, j]`` is the element at ``(i, j)``.
              In "bitmapc" and "fullc" it is then not Fortran-ordered.
            - "csr" format
                - indptr : ndarray(dtype=uint64, ndim=1, size=nrows + 1)
                - col_indices : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - sorted_cols : bool
                    - True if the values in "col_indices" are sorted
                - nrows : int
                - ncols : int
            - "csc" format
                - indptr : ndarray(dtype=uint64, ndim=1, size=ncols + 1)
                - row_indices : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - sorted_rows : bool
                    - True if the values in "row_indices" are sorted
                - nrows : int
                - ncols : int
            - "hypercsr" format
                - indptr : ndarray(dtype=uint64, ndim=1, size=nvec + 1)
                - rows : ndarray(dtype=uint64, ndim=1, size=nvec)
                - col_indices : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - sorted_cols : bool
                    - True if the values in "col_indices" are sorted
                - nrows : int
                - ncols : int
                - nvec : int, only present if raw == True
                    - The number of rows present in the data structure
            - "hypercsc" format
                - indptr : ndarray(dtype=uint64, ndim=1, size=nvec + 1)
                - cols : ndarray(dtype=uint64, ndim=1, size=nvec)
                - row_indices : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - sorted_rows : bool
                    - True if the values in "row_indices" are sorted
                - nrows : int
                - ncols : int
                - nvec : int, only present if raw == True
                    - The number of cols present in the data structure
            - "bitmapr" format
                - ``raw=False``
                    - bitmap : ndarray(dtype=bool, ndim=2, shape=(nrows, ncols), order="C")
                    - values : ndarray(ndim=2, shape=(nrows, ncols), order="C")
                        - Elements where bitmap is False are undefined
                    - nvals : int
                        - The number of True elements in the bitmap
                - ``raw=True``
                    - bitmap : ndarray(dtype=bool, ndim=1, size=nrows * ncols)
                        - Stored row-oriented
                    - values : ndarray(ndim=1, size=nrows * ncols)
                        - Elements where bitmap is False are undefined
                        - Stored row-oriented
                    - nvals : int
                        - The number of True elements in the bitmap
                    - nrows : int
                    - ncols : int
            - "bitmapc" format
                - ``raw=False``
                    - bitmap : ndarray(dtype=bool, ndim=2, shape=(nrows, ncols), order="F")
                    - values : ndarray(ndim=2, shape=(nrows, ncols), order="F")
                        - Elements where bitmap is False are undefined
                    - nvals : int
                        - The number of True elements in the bitmap
                - ``raw=True``
                    - bitmap : ndarray(dtype=bool, ndim=1, size=nrows * ncols)
                        - Stored column-oriented
                    - values : ndarray(ndim=1, size=nrows * ncols)
                        - Elements where bitmap is False are undefined
                        - Stored column-oriented
                    - nvals : int
                        - The number of True elements in the bitmap
                    - nrows : int
                    - ncols : int
            - "fullr" format
                - ``raw=False``
                    - values : ndarray(ndim=2, shape=(nrows, ncols), order="C")
                - ``raw=False, is_iso=True``
                    - values : ndarray(ndim=1, size=1)
                    - nrows : int
                    - ncols : int
                - ``raw=True``
                    - values : ndarray(ndim=1, size=nrows * ncols)
                        - Stored row-oriented
                    - nrows : int
                    - ncols : int
            - "fullc" format
                - ``raw=False``
                    - values : ndarray(ndim=2, shape=(nrows, ncols), order="F")
                - ``raw=True``
                    - values : ndarray(ndim=1, size=nrows * ncols)
                        - Stored column-oriented
                    - nrows : int
                    - ncols : int
            - "coor" format
                - rows : ndarray(dtype=uint64, ndim=1, size=nvals)
                    - Always sorted
                - cols : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - nrows : int
                - ncols : int
                - sorted_rows : True
                - sorted_cols : bool
                    - True if the values in "cols" are sorted
            - "cooc" format
                - rows : ndarray(dtype=uint64, ndim=1, size=nvals)
                - cols : ndarray(dtype=uint64, ndim=1, size=nvals)
                    - Always sorted
                - values : ndarray(ndim=1, size=nvals)
                - nrows : int
                - ncols : int
                - sorted_rows : bool
                    - True if the values in "rows" are sorted
                - sorted_cols : True
            - "coo" format
                - Note: exporting "coo" will return "coor" or "cooc" format if ``sort=True``
                - rows : ndarray(dtype=uint64, ndim=1, size=nvals)
                - cols : ndarray(dtype=uint64, ndim=1, size=nvals)
                - values : ndarray(ndim=1, size=nvals)
                - nrows : int
                - ncols : int
                - sorted_rows : bool
                - sorted_cols : bool
                    - Both sorted_rows and sorted_cols may be True, which means the
                      arrays are sorted in lexicographic order, but we don't know if
                      it's by rows then columns ("coor"), or columns then rows ("cooc").

        Examples
        --------
        Simple usage:

        >>> pieces = A.ss.export()
        >>> A2 = Matrix.ss.import_any(**pieces)

        """
        return self._export(
            format,
            sort=sort,
            give_ownership=give_ownership,
            raw=raw,
            method="export",
            opts=opts,
        )

    def unpack(self, format=None, *, sort=False, raw=False, **opts):
        """GxB_Matrix_unpack_xxx.

        ``unpack`` is like ``export``, except that the Matrix remains valid but empty.
        ``pack_*`` methods are the opposite of ``unpack``.

        See ``Matrix.ss.export`` documentation for more details.
        """
        return self._export(
            format, sort=sort, raw=raw, give_ownership=True, method="unpack", opts=opts
        )

    def freeze(self, format="csr"):
        """Make the Matrix read-only, and return its arrays without a copy.

        The arrays of the Matrix become read-only NumPy arrays, which the Matrix then reads in
        place. They stay valid when the Matrix is gone, and threads may share them. A change of
        the Matrix raises :class:`~graphblas.exceptions.OutputIsReadonly`, except that ``clear``
        makes it empty and writable. Call ``freeze`` again to get the arrays again.

        To change the Matrix again, use ``thaw``, or ``dup`` for a copy that can change.

        No other thread may use the Matrix during the first call. This needs
        SuiteSparse:GraphBLAS 10.0 or later.

        Parameters
        ----------
        format : {"csr", "csc", "hypercsr", "hypercsc"}, default "csr"
            How the Matrix is stored from now on. Another format than its current one takes time
            and memory to convert it once.

        Returns
        -------
        dict, with the same keys as from ``export``. The indices are int32 or int64, as stored, but
        ``indptr`` can be uint32 if there are 2**31 entries or more.
        If the Matrix is iso, ``values`` repeats the one value without using memory for it.

        See Also
        --------
        Matrix.ss.export
        Matrix.ss.thaw

        Examples
        --------
        >>> info = A.ss.freeze()
        >>> indptr, indices, values = info["indptr"], info["col_indices"], info["values"]
        >>> scipy.sparse.csr_array((values, indices, indptr), shape=A.shape)

        """
        return freeze(self._parent, format)

    def thaw(self):
        """Make a read-only Matrix writable.

        This copies the arrays that something else still uses, such as those from ``freeze``, and
        takes back the others without a copy. It does nothing to a Matrix that can change. No other
        thread may use the Matrix during the call.
        """
        thaw(self._parent)

    def _export(self, format=None, *, sort=False, give_ownership=False, raw=False, method, opts):
        # The options apply to every GraphBLAS call of the export, such as the dup and
        # the coo extraction, not only to those given the descriptor
        desc = get_descriptor(**opts)
        return call_in_context(
            desc, self._export_with, desc, format, sort, give_ownership, raw, method
        )

    def _export_with(self, desc, format, sort, give_ownership, raw, method):
        if format is None:
            format = self.format
        else:
            format = format.lower()
            try:
                order = get_order(format)
            except ValueError:
                pass
            else:
                if order == "rowwise":
                    format = f"{self.format[:-1]}r"
                else:  # columnwise
                    format = f"{self.format[:-1]}c"
        if give_ownership or format == "coo":
            parent = self._parent
        else:
            parent = self._parent.dup(name=f"M_{method}")
        dtype = parent.dtype.np_type
        index_dtype = np.dtype(np.uint64)
        desc_obj = NULL if desc is None else desc._carg

        nrows = parent._nrows
        ncols = parent._ncols
        if format.startswith("coo"):
            if format == "coo":
                if sort:
                    # It's weird, but waiting makes values sorted (according to the
                    # storage orientation) If we don't wait, we don't know whether
                    # the values are sorted or not.
                    parent.wait()
                if self.is_iso:
                    # Should we expose a way to do `to_coo` without values?
                    # Passing NULL for values is SuiteSparse-specific.
                    nvals = parent._nvals
                    rows = _CArray(size=nvals, name="&rows_array")
                    columns = _CArray(size=nvals, name="&columns_array")
                    scalar = _scalar_index("s_nvals")
                    scalar.value = nvals
                    dtype_name = "UDT" if parent.dtype._is_udt else parent.dtype.name
                    call(
                        f"GrB_Matrix_extractTuples_{dtype_name}",
                        [rows, columns, None, _Pointer(scalar), parent],
                    )
                    values = np.zeros(1, dtype)
                    if not parent.dtype._is_udt:
                        # Not an element, which GraphBLAS may sort the whole Matrix to extract
                        values[0] = parent.reduce_scalar(monoid.any, allow_empty=False).new().value
                    elif nvals:
                        # Not a reduce, which needs Numba for a UDT
                        values[0] = parent[rows.array[0], columns.array[0]].new().value
                    rv = {
                        "format": "coo",
                        "nrows": nrows,
                        "ncols": ncols,
                        "rows": rows.array,
                        "cols": columns.array,
                        "values": values,
                        "is_iso": True,
                    }
                else:
                    rows, columns, values = parent.to_coo()
                    rv = {
                        "format": "coo",
                        "nrows": nrows,
                        "ncols": ncols,
                        "rows": rows,
                        "cols": columns,
                        "values": values,
                        "is_iso": False,
                    }

                # If rowwise, rows is probably always sorted (but I'm not 100% certain)
                rv["sorted_rows"] = sort
                rv["sorted_cols"] = sort
                if sort:
                    if self.orientation == "rowwise":
                        rv["format"] += "r"
                    else:
                        rv["format"] += "c"
                if give_ownership:
                    if method == "export":
                        parent.__del__()
                        parent.gb_obj[0] = NULL
                    else:
                        parent.clear()
            elif format == "coor":
                rv = self._export_with(desc, "csr", sort, give_ownership, False, method)
                rv["rows"] = indptr_to_indices(rv.pop("indptr"))
                rv["cols"] = rv.pop("col_indices")
                rv["sorted_rows"] = True
                rv["format"] = "coor"
            elif format == "cooc":
                rv = self._export_with(desc, "csc", sort, give_ownership, False, method)
                rv["cols"] = indptr_to_indices(rv.pop("indptr"))
                rv["rows"] = rv.pop("row_indices")
                rv["sorted_cols"] = True
                rv["format"] = "cooc"
            else:
                raise ValueError(f"Invalid format: {format}")
            if parent.dtype._is_udt:
                rv["dtype"] = parent.dtype
            return rv

        if method == "export":
            if give_ownership:
                check_owns_arrays(parent)
            # GraphBLAS frees the Matrix as it hands the arrays over, and sets this
            # handle to NULL, so an error after that cannot leave it dangling
            parent.gb_obj[0]  # see DeletedEntries
            mhandle = parent.gb_obj
            type_ = ffi_new("GrB_Type*")
            nrows_ = ffi_new("GrB_Index*")
            ncols_ = ffi_new("GrB_Index*")
            args = (type_, nrows_, ncols_)
        else:
            mhandle = parent._carg
            args = ()
        Ap = ffi_new("GrB_Index**")
        Ax = ffi_new("void**")
        Ap_size = ffi_new("GrB_Index*")
        Ax_size = ffi_new("GrB_Index*")
        if sort:
            jumbled = NULL
        else:
            jumbled = ffi_new("bool*")
        is_iso = ffi_new("bool*")
        nvals = parent._nvals
        if format == "csr":
            Aj = ffi_new("GrB_Index**")
            Aj_size = ffi_new("GrB_Index*")
            check_status(
                getattr(lib, f"GxB_Matrix_{method}_CSR")(
                    mhandle,
                    *args,
                    Ap,
                    Aj,
                    Ax,
                    Ap_size,
                    Aj_size,
                    Ax_size,
                    is_iso,
                    jumbled,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            indptr = claim_buffer(ffi, Ap[0], Ap_size[0] // index_dtype.itemsize, index_dtype)
            col_indices = claim_buffer(ffi, Aj[0], Aj_size[0] // index_dtype.itemsize, index_dtype)
            values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
            if not raw:
                if indptr.size > nrows + 1:  # pragma: no cover (suitesparse)
                    indptr = indptr[: nrows + 1]
                if col_indices.size > nvals:
                    col_indices = col_indices[:nvals]
                if is_iso:
                    if values.size > 1:  # pragma: no branch (suitesparse)
                        values = values[:1]
                elif values.size > nvals:  # pragma: no branch (suitesparse)
                    values = values[:nvals]
            # Note: nvals is also at `indptr[nrows]`
            rv = {
                "indptr": indptr,
                "col_indices": col_indices,
                "sorted_cols": True if sort else not jumbled[0],
                "nrows": nrows,
                "ncols": ncols,
            }
        elif format == "csc":
            Ai = ffi_new("GrB_Index**")
            Ai_size = ffi_new("GrB_Index*")
            check_status(
                getattr(lib, f"GxB_Matrix_{method}_CSC")(
                    mhandle,
                    *args,
                    Ap,
                    Ai,
                    Ax,
                    Ap_size,
                    Ai_size,
                    Ax_size,
                    is_iso,
                    jumbled,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            indptr = claim_buffer(ffi, Ap[0], Ap_size[0] // index_dtype.itemsize, index_dtype)
            row_indices = claim_buffer(ffi, Ai[0], Ai_size[0] // index_dtype.itemsize, index_dtype)
            values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
            if not raw:
                if indptr.size > ncols + 1:  # pragma: no cover (suitesparse)
                    indptr = indptr[: ncols + 1]
                if row_indices.size > nvals:
                    row_indices = row_indices[:nvals]
                if is_iso:
                    if values.size > 1:  # pragma: no cover (suitesparse)
                        values = values[:1]
                elif values.size > nvals:
                    values = values[:nvals]
            # Note: nvals is also at `indptr[ncols]`
            rv = {
                "indptr": indptr,
                "row_indices": row_indices,
                "sorted_rows": True if sort else not jumbled[0],
                "nrows": nrows,
                "ncols": ncols,
            }
        elif format == "hypercsr":
            nvec = ffi_new("GrB_Index*")
            Ah = ffi_new("GrB_Index**")
            Aj = ffi_new("GrB_Index**")
            Ah_size = ffi_new("GrB_Index*")
            Aj_size = ffi_new("GrB_Index*")
            check_status(
                getattr(lib, f"GxB_Matrix_{method}_HyperCSR")(
                    mhandle,
                    *args,
                    Ap,
                    Ah,
                    Aj,
                    Ax,
                    Ap_size,
                    Ah_size,
                    Aj_size,
                    Ax_size,
                    is_iso,
                    nvec,
                    jumbled,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            indptr = claim_buffer(ffi, Ap[0], Ap_size[0] // index_dtype.itemsize, index_dtype)
            rows = claim_buffer(ffi, Ah[0], Ah_size[0] // index_dtype.itemsize, index_dtype)
            col_indices = claim_buffer(ffi, Aj[0], Aj_size[0] // index_dtype.itemsize, index_dtype)
            values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
            nvec = nvec[0]
            if not raw:
                if indptr.size > nvec + 1:
                    indptr = indptr[: nvec + 1]
                if rows.size > nvec:
                    rows = rows[:nvec]
                if col_indices.size > nvals:
                    col_indices = col_indices[:nvals]
                if is_iso:
                    if values.size > 1:  # pragma: no cover (suitesparse)
                        values = values[:1]
                elif values.size > nvals:
                    values = values[:nvals]
            # Note: nvals is also at `indptr[nvec]`
            rv = {
                "indptr": indptr,
                "rows": rows,
                "col_indices": col_indices,
                "sorted_cols": True if sort else not jumbled[0],
                "nrows": nrows,
                "ncols": ncols,
            }
            if raw:
                rv["nvec"] = nvec
        elif format == "hypercsc":
            nvec = ffi_new("GrB_Index*")
            Ah = ffi_new("GrB_Index**")
            Ai = ffi_new("GrB_Index**")
            Ah_size = ffi_new("GrB_Index*")
            Ai_size = ffi_new("GrB_Index*")
            check_status(
                getattr(lib, f"GxB_Matrix_{method}_HyperCSC")(
                    mhandle,
                    *args,
                    Ap,
                    Ah,
                    Ai,
                    Ax,
                    Ap_size,
                    Ah_size,
                    Ai_size,
                    Ax_size,
                    is_iso,
                    nvec,
                    jumbled,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            indptr = claim_buffer(ffi, Ap[0], Ap_size[0] // index_dtype.itemsize, index_dtype)
            cols = claim_buffer(ffi, Ah[0], Ah_size[0] // index_dtype.itemsize, index_dtype)
            row_indices = claim_buffer(ffi, Ai[0], Ai_size[0] // index_dtype.itemsize, index_dtype)
            values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
            nvec = nvec[0]
            if not raw:
                if indptr.size > nvec + 1:
                    indptr = indptr[: nvec + 1]
                if cols.size > nvec:
                    cols = cols[:nvec]
                if row_indices.size > nvals:
                    row_indices = row_indices[:nvals]
                if is_iso:
                    if values.size > 1:  # pragma: no cover (suitesparse)
                        values = values[:1]
                elif values.size > nvals:
                    values = values[:nvals]
            # Note: nvals is also at `indptr[nvec]`
            rv = {
                "indptr": indptr,
                "cols": cols,
                "row_indices": row_indices,
                "sorted_rows": True if sort else not jumbled[0],
                "nrows": nrows,
                "ncols": ncols,
            }
            if raw:
                rv["nvec"] = nvec
        elif format in {"bitmapr", "bitmapc"}:
            if format == "bitmapr":
                cfunc = getattr(lib, f"GxB_Matrix_{method}_BitmapR")
            else:
                cfunc = getattr(lib, f"GxB_Matrix_{method}_BitmapC")
            Ab = ffi_new("int8_t**")
            Ab_size = ffi_new("GrB_Index*")
            nvals_ = ffi_new("GrB_Index*")
            check_status(
                cfunc(
                    mhandle,
                    *args,
                    Ab,
                    Ax,
                    Ab_size,
                    Ax_size,
                    is_iso,
                    nvals_,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            bool_dtype = np.dtype(np.bool_)
            if raw:
                bitmap = claim_buffer(ffi, Ab[0], Ab_size[0] // bool_dtype.itemsize, bool_dtype)
                values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
            else:
                is_c_order = format == "bitmapr"
                bitmap = claim_buffer_2d(
                    ffi,
                    Ab[0],
                    Ab_size[0] // bool_dtype.itemsize,
                    nrows,
                    ncols,
                    bool_dtype,
                    is_c_order,
                )
                if is_iso:
                    values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
                    if values.size > 1:  # pragma: no cover (suitesparse)
                        values = values[:1]
                else:
                    values = _claim_values_2d(
                        Ax[0], Ax_size[0] // dtype.itemsize, nrows, ncols, dtype, is_c_order
                    )
            rv = {"bitmap": bitmap, "nvals": nvals_[0]}
            if raw:
                rv["nrows"] = nrows
                rv["ncols"] = ncols
        elif format in {"fullr", "fullc"}:
            if parent._nvals != nrows * ncols:
                # SuiteSparse refuses with GrB_INVALID_VALUE and no message.
                raise InvalidValue(
                    f"Matrix with {parent._nvals} of {nrows * ncols} entries is not full, "
                    f"so it cannot {method} to format {format!r}"
                )
            if format == "fullr":
                cfunc = getattr(lib, f"GxB_Matrix_{method}_FullR")
            else:
                cfunc = getattr(lib, f"GxB_Matrix_{method}_FullC")
            check_status(
                cfunc(
                    mhandle,
                    *args,
                    Ax,
                    Ax_size,
                    is_iso,
                    desc_obj,
                ),
                parent,
            )
            is_iso = is_iso[0]
            if raw:
                values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
                rv = {"nrows": nrows, "ncols": ncols}
            elif is_iso:
                values = claim_buffer(ffi, Ax[0], Ax_size[0] // dtype.itemsize, dtype)
                if values.size > 1:
                    values = values[:1]
                rv = {"nrows": nrows, "ncols": ncols}
            else:
                is_c_order = format == "fullr"
                values = _claim_values_2d(
                    Ax[0], Ax_size[0] // dtype.itemsize, nrows, ncols, dtype, is_c_order
                )
                rv = {}
        else:
            raise ValueError(f"Invalid format: {format}")

        rv["is_iso"] = is_iso
        rv["format"] = format
        rv["values"] = values
        if parent.dtype._is_udt:
            rv["dtype"] = parent.dtype
        return rv

    @classmethod
    def import_csr(
        cls,
        *,
        nrows,
        ncols,
        indptr,
        values,
        col_indices,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_CSR.

        Create a new Matrix from standard CSR format.

        Parameters
        ----------
        nrows : int
        ncols : int
        indptr : array-like
        values : array-like
        col_indices : array-like
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_cols : bool, default False
            Indicate whether the values in "col_indices" are sorted.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for indptr and col_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "csr" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_csr(
            nrows=nrows,
            ncols=ncols,
            indptr=indptr,
            values=values,
            col_indices=col_indices,
            is_iso=is_iso,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_csr(
        self,
        *,
        indptr,
        values,
        col_indices,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_CSR.

        ``pack_csr`` is like ``import_csr`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("csr")``

        See ``Matrix.ss.import_csr`` documentation for more details.
        """
        return self._import_csr(
            indptr=indptr,
            values=values,
            col_indices=col_indices,
            is_iso=is_iso,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_csr(
        cls,
        *,
        nrows=None,
        ncols=None,
        indptr,
        values,
        col_indices,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "csr":
            raise ValueError(f"Invalid format: {format!r}.  Must be None or 'csr'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_csr,
                matrix,
                "csr",
                opts,
                indptr=indptr,
                values=values,
                col_indices=col_indices,
                is_iso=is_iso,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        indptr = ints_to_numpy_buffer(
            indptr, np.uint64, copy=copy, ownable=True, name="index pointers"
        )
        col_indices = ints_to_numpy_buffer(
            col_indices, np.uint64, copy=copy, ownable=True, name="column indices"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, ownable=True, subarray_after=1
        )
        indptr, col_indices, values = _distinct_buffers(indptr, col_indices, values)
        Ap = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", indptr))
        Aj = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", col_indices))
        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        n = nrows if method == "import" else matrix._nrows
        check_values_size(values, dtype, n, is_iso, indptr=indptr, indices=col_indices)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_CSR"),
            mhandle,
            *args,
            Ap,
            Aj,
            Ax,
            indptr.nbytes,
            col_indices.nbytes,
            values.nbytes,
            is_iso,
            not sorted_cols,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((indptr, Ap), (col_indices, Aj), (values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_csc(
        cls,
        *,
        nrows,
        ncols,
        indptr,
        values,
        row_indices,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_CSC.

        Create a new Matrix from standard CSC format.

        Parameters
        ----------
        nrows : int
        ncols : int
        indptr : array-like
        values : array-like
        row_indices : array-like
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_rows : bool, default False
            Indicate whether the values in "row_indices" are sorted.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for indptr and row_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "csc" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_csc(
            nrows=nrows,
            ncols=ncols,
            indptr=indptr,
            values=values,
            row_indices=row_indices,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_csc(
        self,
        *,
        indptr,
        values,
        row_indices,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_CSC.

        ``pack_csc`` is like ``import_csc`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("csc")``

        See ``Matrix.ss.import_csc`` documentation for more details.
        """
        return self._import_csc(
            indptr=indptr,
            values=values,
            row_indices=row_indices,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_csc(
        cls,
        *,
        nrows=None,
        ncols=None,
        indptr,
        values,
        row_indices,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "csc":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'csc'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_csc,
                matrix,
                "csc",
                opts,
                indptr=indptr,
                values=values,
                row_indices=row_indices,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        indptr = ints_to_numpy_buffer(
            indptr, np.uint64, copy=copy, ownable=True, name="index pointers"
        )
        row_indices = ints_to_numpy_buffer(
            row_indices, np.uint64, copy=copy, ownable=True, name="row indices"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, ownable=True, subarray_after=1
        )
        indptr, row_indices, values = _distinct_buffers(indptr, row_indices, values)
        Ap = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", indptr))
        Ai = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", row_indices))
        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        n = ncols if method == "import" else matrix._ncols
        check_values_size(values, dtype, n, is_iso, indptr=indptr, indices=row_indices)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_CSC"),
            mhandle,
            *args,
            Ap,
            Ai,
            Ax,
            indptr.nbytes,
            row_indices.nbytes,
            values.nbytes,
            is_iso,
            not sorted_rows,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((indptr, Ap), (row_indices, Ai), (values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_hypercsr(
        cls,
        *,
        nrows,
        ncols,
        rows,
        indptr,
        values,
        col_indices,
        nvec=None,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_HyperCSR.

        Create a new Matrix from standard HyperCSR format.

        Parameters
        ----------
        nrows : int
        ncols : int
        rows : array-like
        indptr : array-like
        values : array-like
        col_indices : array-like
        nvec : int, optional
            The number of elements in "rows" to use.
            If not specified, will be set to ``len(rows)``.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_cols : bool, default False
            Indicate whether the values in "col_indices" are sorted.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for rows, indptr, col_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "hypercsr" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_hypercsr(
            nrows=nrows,
            ncols=ncols,
            rows=rows,
            indptr=indptr,
            values=values,
            col_indices=col_indices,
            nvec=nvec,
            is_iso=is_iso,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_hypercsr(
        self,
        *,
        rows,
        indptr,
        values,
        col_indices,
        nvec=None,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_HyperCSR.

        ``pack_hypercsr`` is like ``import_hypercsr`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("hypercsr")``

        See ``Matrix.ss.import_hypercsr`` documentation for more details.
        """
        return self._import_hypercsr(
            rows=rows,
            indptr=indptr,
            values=values,
            col_indices=col_indices,
            nvec=nvec,
            is_iso=is_iso,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_hypercsr(
        cls,
        *,
        nrows=None,
        ncols=None,
        rows,
        indptr,
        values,
        col_indices,
        nvec=None,
        is_iso=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "hypercsr":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'hypercsr'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_hypercsr,
                matrix,
                "hypercsr",
                opts,
                rows=rows,
                indptr=indptr,
                values=values,
                col_indices=col_indices,
                nvec=nvec,
                is_iso=is_iso,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        indptr = ints_to_numpy_buffer(
            indptr, np.uint64, copy=copy, ownable=True, name="index pointers"
        )
        rows = ints_to_numpy_buffer(rows, np.uint64, copy=copy, ownable=True, name="rows")
        if method == "pack":
            nrows = matrix._nrows
        indptr, rows, nvec, nrows = _drop_empty_vectors(indptr, rows, nvec, nrows, secure_import)
        col_indices = ints_to_numpy_buffer(
            col_indices, np.uint64, copy=copy, ownable=True, name="column indices"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, ownable=True, subarray_after=1
        )
        if not is_iso and values.ndim == 0:
            is_iso = True
        indptr, rows, col_indices, values = _distinct_buffers(indptr, rows, col_indices, values)
        if nvec is None:
            nvec = rows.size
        nvectors = matrix._nrows if method == "pack" else nrows
        indptr, rows = _pad_one_vector(indptr, rows, nvec, nvectors)
        Ap = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", indptr))
        Ah = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", rows))
        Aj = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", col_indices))
        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            if ncols is None:
                if col_indices.size == 0:
                    ncols = 0
                else:
                    ncols = col_indices.max() + np.uint64(1)
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nvec, is_iso, indptr=indptr, indices=col_indices)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_HyperCSR"),
            mhandle,
            *args,
            Ap,
            Ah,
            Aj,
            Ax,
            indptr.nbytes,
            rows.nbytes,
            col_indices.nbytes,
            values.nbytes,
            is_iso,
            nvec,
            not sorted_cols,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((indptr, Ap), (rows, Ah), (col_indices, Aj), (values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_hypercsc(
        cls,
        *,
        nrows,
        ncols,
        cols,
        indptr,
        values,
        row_indices,
        nvec=None,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_HyperCSC.

        Create a new Matrix from standard HyperCSC format.

        Parameters
        ----------
        nrows : int
        ncols : int
        cols : array-like
        indptr : array-like
        values : array-like
        row_indices : array-like
        nvec : int, optional
            The number of elements in "cols" to use.
            If not specified, will be set to ``len(cols)``.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_rows : bool, default False
            Indicate whether the values in "row_indices" are sorted.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for indptr and row_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "hypercsc" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_hypercsc(
            nrows=nrows,
            ncols=ncols,
            cols=cols,
            indptr=indptr,
            values=values,
            row_indices=row_indices,
            nvec=nvec,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_hypercsc(
        self,
        *,
        cols,
        indptr,
        values,
        row_indices,
        nvec=None,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_HyperCSC.

        ``pack_hypercsc`` is like ``import_hypercsc`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("hypercsc")``

        See ``Matrix.ss.import_hypercsc`` documentation for more details.
        """
        return self._import_hypercsc(
            cols=cols,
            indptr=indptr,
            values=values,
            row_indices=row_indices,
            nvec=nvec,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_hypercsc(
        cls,
        *,
        nrows=None,
        ncols=None,
        cols,
        indptr,
        values,
        row_indices,
        nvec=None,
        is_iso=False,
        sorted_rows=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "hypercsc":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'hypercsc'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_hypercsc,
                matrix,
                "hypercsc",
                opts,
                cols=cols,
                indptr=indptr,
                values=values,
                row_indices=row_indices,
                nvec=nvec,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        indptr = ints_to_numpy_buffer(
            indptr, np.uint64, copy=copy, ownable=True, name="index pointers"
        )
        cols = ints_to_numpy_buffer(cols, np.uint64, copy=copy, ownable=True, name="columns")
        if method == "pack":
            ncols = matrix._ncols
        indptr, cols, nvec, ncols = _drop_empty_vectors(indptr, cols, nvec, ncols, secure_import)
        row_indices = ints_to_numpy_buffer(
            row_indices, np.uint64, copy=copy, ownable=True, name="row indices"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, ownable=True, subarray_after=1
        )
        indptr, cols, row_indices, values = _distinct_buffers(indptr, cols, row_indices, values)
        if not is_iso and values.ndim == 0:
            is_iso = True
        if nvec is None:
            nvec = cols.size
        nvectors = matrix._ncols if method == "pack" else ncols
        indptr, cols = _pad_one_vector(indptr, cols, nvec, nvectors)
        Ap = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", indptr))
        Ah = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", cols))
        Ai = ffi_new("GrB_Index**", ffi.from_buffer("GrB_Index*", row_indices))
        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            if nrows is None:
                if row_indices.size == 0:
                    nrows = 0
                else:
                    nrows = row_indices.max() + np.uint64(1)
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nvec, is_iso, indptr=indptr, indices=row_indices)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_HyperCSC"),
            mhandle,
            *args,
            Ap,
            Ah,
            Ai,
            Ax,
            indptr.nbytes,
            cols.nbytes,
            row_indices.nbytes,
            values.nbytes,
            is_iso,
            nvec,
            not sorted_rows,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((indptr, Ap), (cols, Ah), (row_indices, Ai), (values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_bitmapr(
        cls,
        *,
        bitmap,
        values,
        nvals=None,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_BitmapR.

        Create a new Matrix from values and bitmap (as mask) arrays.

        Parameters
        ----------
        bitmap : array-like
            True elements indicate where there are values in "values".
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        values : array-like
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        nvals : int, optional
            The number of True elements in the bitmap for this Matrix.
        nrows : int, optional
            The number of rows for the Matrix.
            If not provided, will be inferred from values or bitmap if either is 2d.
        ncols : int
            The number of columns for the Matrix.
            If not provided, will be inferred from values or bitmap if either is 2d.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (bool for bitmap)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "bitmapr" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_bitmapr(
            bitmap=bitmap,
            values=values,
            nvals=nvals,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_bitmapr(
        self,
        *,
        bitmap,
        values,
        nvals=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_BitmapR.

        ``pack_bitmapr`` is like ``import_bitmapr`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("bitmapr")``

        See ``Matrix.ss.import_bitmapr`` documentation for more details.
        """
        return self._import_bitmapr(
            bitmap=bitmap,
            values=values,
            nvals=nvals,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_bitmapr(
        cls,
        *,
        bitmap,
        values,
        nvals=None,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "bitmapr":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'bitmapr'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_bitmapr,
                matrix,
                "bitmapr",
                opts,
                bitmap=bitmap,
                values=values,
                nvals=nvals,
                is_iso=is_iso,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        bitmap = ints_to_numpy_buffer(
            bitmap, np.bool_, copy=copy, ownable=True, order="C", name="bitmap"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, ownable=True, order="C", subarray_after=2
        )
        bitmap, values = _distinct_buffers(bitmap, values)
        if method == "import":
            nrows, ncols = get_shape(nrows, ncols, dtype, bitmap=bitmap, values=values)
        else:
            nrows, ncols = matrix.shape
        Ab = ffi_new("int8_t**", ffi.from_buffer("int8_t*", bitmap))
        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if nvals is None:
            if bitmap.size == nrows * ncols:
                nvals = np.count_nonzero(bitmap)
            else:
                nvals = np.count_nonzero(bitmap.ravel()[: nrows * ncols])
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nrows * ncols, is_iso)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_BitmapR"),
            mhandle,
            *args,
            Ab,
            Ax,
            bitmap.nbytes,
            values.nbytes,
            is_iso,
            nvals,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((bitmap, Ab), (values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_bitmapc(
        cls,
        *,
        bitmap,
        values,
        nvals=None,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_BitmapC.

        Create a new Matrix from values and bitmap (as mask) arrays.

        Parameters
        ----------
        bitmap : array-like
            True elements indicate where there are values in "values".
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        values : array-like
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        nvals : int, optional
            The number of True elements in the bitmap for this Matrix.
        nrows : int, optional
            The number of rows for the Matrix.
            If not provided, will be inferred from values or bitmap if either is 2d.
        ncols : int
            The number of columns for the Matrix.
            If not provided, will be inferred from values or bitmap if either is 2d.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be FORTRAN contiguous, or for an array UDT, be a C-contiguous list
                  of elements in column order, as ``raw=True`` exports them (values
                  of shape ``(nrows, ncols, *element)`` are always copied)
                - have the correct dtype (bool for bitmap)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "bitmapc" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_bitmapc(
            bitmap=bitmap,
            values=values,
            nvals=nvals,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_bitmapc(
        self,
        *,
        bitmap,
        values,
        nvals=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_BitmapC.

        ``pack_bitmapc`` is like ``import_bitmapc`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("bitmapc")``

        See ``Matrix.ss.import_bitmapc`` documentation for more details.
        """
        return self._import_bitmapc(
            bitmap=bitmap,
            values=values,
            nvals=nvals,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_bitmapc(
        cls,
        *,
        bitmap,
        values,
        nvals=None,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "bitmapc":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'bitmapc'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_bitmapc,
                matrix,
                "bitmapc",
                opts,
                bitmap=bitmap,
                values=values,
                nvals=nvals,
                is_iso=is_iso,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        bitmap = ints_to_numpy_buffer(
            bitmap, np.bool_, copy=copy, ownable=True, order="F", name="bitmap"
        )
        if method == "pack":
            dtype = matrix.dtype
        values, dtype, owner, c_contiguous = _values_in_column_order(values, dtype, copy)
        bitmap, owner = _distinct_buffers(bitmap, owner)
        if method == "import":
            nrows, ncols = get_shape(nrows, ncols, dtype, bitmap=bitmap, values=values)
        else:
            nrows, ncols = matrix.shape
        Ab = ffi_new("int8_t**", ffi.from_buffer("int8_t*", bitmap.T))
        Ax = ffi_new("void**", ffi.from_buffer("void*", owner if c_contiguous else owner.T))
        if nvals is None:
            if bitmap.size == nrows * ncols:
                nvals = np.count_nonzero(bitmap)
            else:
                nvals = np.count_nonzero(bitmap.ravel("F")[: nrows * ncols])
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nrows * ncols, is_iso)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_BitmapC"),
            mhandle,
            *args,
            Ab,
            Ax,
            bitmap.nbytes,
            owner.nbytes,
            is_iso,
            nvals,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((bitmap, Ab), (owner, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_fullr(
        cls,
        values,
        *,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_FullR.

        Create a new Matrix from values.

        Parameters
        ----------
        values : array-like
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        nrows : int, optional
            The number of rows for the Matrix.
            If not provided, will be inferred from values if it is 2d.
        ncols : int
            The number of columns for the Matrix.
            If not provided, will be inferred from values if it is 2d.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "fullr" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_fullr(
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_fullr(
        self,
        values,
        *,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_FullR.

        ``pack_fullr`` is like ``import_fullr`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("fullr")``

        See ``Matrix.ss.import_fullr`` documentation for more details.
        """
        return self._import_fullr(
            values=values,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_fullr(
        cls,
        *,
        values,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "fullr":
            raise ValueError(f"Invalid format: {format!r}  Must be None or 'fullr'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_fullr,
                matrix,
                "fullr",
                opts,
                values=values,
                is_iso=is_iso,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(
            values, dtype, copy=copy, order="C", ownable=True, subarray_after=2
        )
        if method == "import":
            nrows, ncols = get_shape(nrows, ncols, dtype, values=values)
        else:
            nrows, ncols = matrix.shape

        Ax = ffi_new("void**", ffi.from_buffer("void*", values))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nrows * ncols, is_iso)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_FullR"),
            mhandle,
            *args,
            Ax,
            values.nbytes,
            is_iso,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((values, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_fullc(
        cls,
        values,
        *,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_FullC.

        Create a new Matrix from values.

        Parameters
        ----------
        values : array-like
            May be 1d or 2d, but there need to have at least ``nrows*ncols`` elements.
        nrows : int, optional
            The number of rows for the Matrix.
            If not provided, will be inferred from values if it is 2d.
        ncols : int
            The number of columns for the Matrix.
            If not provided, will be inferred from values if it is 2d.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be FORTRAN contiguous, or for an array UDT, be a C-contiguous list
                  of elements in column order, as ``raw=True`` exports them (values
                  of shape ``(nrows, ncols, *element)`` are always copied)
                - have the correct dtype
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "fullc" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_fullc(
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_fullc(
        self,
        values,
        *,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_FullC.

        ``pack_fullc`` is like ``import_fullc`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("fullc")``

        See ``Matrix.ss.import_fullc`` documentation for more details.
        """
        return self._import_fullc(
            values=values,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_fullc(
        cls,
        *,
        values,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "fullc":
            raise ValueError(f"Invalid format: {format!r}.  Must be None or 'fullc'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if method == "pack" and secure_import:
            return _pack_securely(
                cls._import_fullc,
                matrix,
                "fullc",
                opts,
                values=values,
                is_iso=is_iso,
                take_ownership=take_ownership,
            )
        copy = not take_ownership or secure_import
        if method == "pack":
            dtype = matrix.dtype
        values, dtype, owner, c_contiguous = _values_in_column_order(values, dtype, copy)
        if method == "import":
            nrows, ncols = get_shape(nrows, ncols, dtype, values=values)
        else:
            nrows, ncols = matrix.shape
        Ax = ffi_new("void**", ffi.from_buffer("void*", owner if c_contiguous else owner.T))
        if method == "import":
            mhandle = ffi_new("GrB_Matrix*")
            args = (dtype._carg, nrows, ncols)
        else:
            mhandle = matrix._carg
            args = ()
        check_values_size(values, dtype, nrows * ncols, is_iso)
        desc = get_descriptor(secure_import=secure_import, **opts)
        status = call_in_context(
            desc,
            getattr(lib, f"GxB_Matrix_{method}_FullC"),
            mhandle,
            *args,
            Ax,
            owner.nbytes,
            is_iso,
            NULL if desc is None else desc._carg,
        )
        _unclaim_taken((owner, Ax))
        if method == "import":
            check_status_carg(
                status,
                "Matrix",
                mhandle[0],
            )
            matrix = gb.Matrix._from_obj(mhandle, dtype, nrows, ncols, name=name)
        else:
            check_status(status, matrix)
        return matrix

    @classmethod
    def import_coo(
        cls,
        rows,
        cols,
        values,
        *,
        nrows,
        ncols,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GrB_Matrix_build_XXX and GxB_Matrix_build_Scalar.

        Create a new Matrix from indices and values in coordinate format.

        Parameters
        ----------
        rows : array-like
        cols : array-like
        values : array-like
        nrows : int
            The number of rows for the Matrix.
        ncols : int
            The number of columns for the Matrix.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_rows : bool, default False
            True if rows are sorted or when (cols, rows) are sorted lexicographically
        sorted_cols : bool, default False
            True if cols are sorted or when (rows, cols) are sorted lexicographically
        take_ownership : bool, default False
            Ignored.  Zero-copy is not possible for "coo" format.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "coo" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_coo(
            rows=rows,
            cols=cols,
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_coo(
        self,
        rows,
        cols,
        values,
        *,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GrB_Matrix_build_XXX and GxB_Matrix_build_Scalar.

        ``pack_coo`` is like ``import_coo`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("coo")``

        See ``Matrix.ss.import_coo`` documentation for more details.
        """
        return self._import_coo(
            nrows=self._parent._nrows,
            ncols=self._parent._ncols,
            rows=rows,
            cols=cols,
            values=values,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_coo(
        cls,
        rows,
        cols,
        values,
        *,
        nrows=None,
        ncols=None,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "coo":
            raise ValueError(f"Invalid format: {format!r}.  Must be None or 'coo'.")
        if sorted_rows and (not sorted_cols or issorted(rows)):
            return cls._import_coor(
                rows=rows,
                cols=cols,
                values=values,
                nrows=nrows,
                ncols=ncols,
                is_iso=is_iso,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                method=method,
                matrix=matrix,
                opts=opts,
            )
        if sorted_cols and (not sorted_rows or issorted(cols)):
            return cls._import_cooc(
                rows=rows,
                cols=cols,
                values=values,
                nrows=nrows,
                ncols=ncols,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                method=method,
                matrix=matrix,
                opts=opts,
            )

        if method == "pack":
            dtype = matrix.dtype
        values, dtype = values_to_numpy_buffer(values, dtype, subarray_after=1)
        if method == "import":
            matrix = gb.Matrix(dtype, nrows=nrows, ncols=ncols, name=name)
        if is_iso:
            matrix.ss.build_scalar(rows, cols, values[0])
        else:
            matrix.build(rows, cols, values)
        return matrix

    @classmethod
    def import_coor(
        cls,
        rows,
        cols,
        values,
        *,
        nrows,
        ncols,
        is_iso=False,
        sorted_rows=True,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_CSR.

        Create a new Matrix from indices and values in coordinate format.
        Rows must be sorted.

        Parameters
        ----------
        rows : array-like
        cols : array-like
        values : array-like
        nrows : int
            The number of rows for the Matrix.
        ncols : int
            The number of columns for the Matrix.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_cols : bool, default False
            True indicates indices are sorted by column, then row.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for indptr and row_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
            For "coor", ownership of "rows" will never change.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "coor" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_coor(
            rows=rows,
            cols=cols,
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_coor(
        self,
        rows,
        cols,
        values,
        *,
        is_iso=False,
        sorted_rows=True,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_CSR.

        ``pack_coor`` is like ``import_coor`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("coor")``

        See ``Matrix.ss.import_coor`` documentation for more details.
        """
        return self._import_coor(
            rows=rows,
            cols=cols,
            nrows=self._parent._nrows,
            values=values,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_coor(
        cls,
        rows,
        cols,
        values,
        *,
        nrows,
        ncols=None,
        is_iso=False,
        sorted_rows=True,
        sorted_cols=False,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "coor":
            raise ValueError(f"Invalid format: {format!r}.  Must be None or 'coor'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if not sorted_rows:
            raise ValueError("sorted_rows must be True when importing 'coor' format")
        indptr = _coo_indptr(rows, nrows, "rows", "nrows")
        return cls._import_csr(
            nrows=nrows,
            ncols=ncols,
            indptr=indptr,
            values=values,
            col_indices=cols,
            is_iso=is_iso,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            name=name,
            method=method,
            matrix=matrix,
            opts=opts,
        )

    @classmethod
    def import_cooc(
        cls,
        rows,
        cols,
        values,
        *,
        nrows,
        ncols,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=True,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_import_CSC.

        Create a new Matrix from indices and values in coordinate format.
        Rows must be sorted.

        Parameters
        ----------
        rows : array-like
        cols : array-like
        values : array-like
        nrows : int
            The number of rows for the Matrix.
        ncols : int
            The number of columns for the Matrix.
        is_iso : bool, default False
            Is the Matrix iso-valued (meaning all the same value)?
            If true, then ``values`` should be a length 1 array.
        sorted_rows : bool, default False
            True indicates indices are sorted by column, then row.
        take_ownership : bool, default False
            If True, perform a zero-copy data transfer from input numpy arrays
            to GraphBLAS if possible.  To give ownership of the underlying
            memory buffers to GraphBLAS, the arrays must:
                - be C contiguous
                - have the correct dtype (uint64 for indptr and row_indices)
                - own its own data, allocated by GraphBLAS (arrays from ``export``,
                  ``unpack`` and ``suitesparse_graphblas.utils.empty``) or by NumPy's
                  default allocator (unless suitesparse-graphblas was initialized
                  with ``memory_manager="c"``)
                - be writeable
            If any of these conditions is not met, then the data will be
            copied and the original array will be unmodified.  If zero copy
            to GraphBLAS is successful, then the array will be modified to be
            read-only and will no longer own the data.
            With ``secure_import=True`` the data is always copied, so the
            arrays stay valid if the check fails.
            For "cooc", ownership of "cols" will never change.
        dtype : dtype, optional
            dtype of the new Matrix.
            If not specified, this will be inferred from ``values``.
        format : str, optional
            Must be "cooc" or None.  This is included to be compatible with
            the dict returned from exporting.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix

        """
        return cls._import_cooc(
            rows=rows,
            cols=cols,
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            format=format,
            name=name,
            method="import",
            opts=opts,
        )

    def pack_cooc(
        self,
        rows,
        cols,
        values,
        *,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=True,
        take_ownership=False,
        secure_import=False,
        format=None,
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_CSC.

        ``pack_cooc`` is like ``import_cooc`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack("cooc")``

        See ``Matrix.ss.import_cooc`` documentation for more details.
        """
        return self._import_cooc(
            ncols=self._parent._ncols,
            rows=rows,
            cols=cols,
            values=values,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            sorted_cols=sorted_cols,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_cooc(
        cls,
        rows,
        cols,
        values,
        *,
        ncols,
        nrows=None,
        is_iso=False,
        sorted_rows=False,
        sorted_cols=True,
        take_ownership=False,
        secure_import=False,
        dtype=None,
        format=None,
        name=None,
        method,
        matrix=None,
        opts,
    ):
        if format is not None and format.lower() != "cooc":
            raise ValueError(f"Invalid format: {format!r}.  Must be None or 'cooc'.")
        nrows, ncols = index_or_none(nrows), index_or_none(ncols)
        if not sorted_cols:
            raise ValueError("sorted_cols must be True when importing 'cooc' format")
        indptr = _coo_indptr(cols, ncols, "cols", "ncols")
        return cls._import_csc(
            nrows=nrows,
            ncols=ncols,
            indptr=indptr,
            values=values,
            row_indices=rows,
            is_iso=is_iso,
            sorted_rows=sorted_rows,
            take_ownership=take_ownership,
            secure_import=secure_import,
            dtype=dtype,
            name=name,
            method=method,
            matrix=matrix,
            opts=opts,
        )

    @classmethod
    def import_any(
        cls,
        *,
        # All
        values,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        dtype=None,
        name=None,
        # CSR/CSC/HyperCSR/HyperCSC
        indptr=None,
        # CSR/HyperCSR
        col_indices=None,
        # CSR/HyperCSR/COO
        sorted_cols=False,
        # HyperCSR/COO
        rows=None,
        # CSC/HyperCSC
        row_indices=None,
        # CSC/HyperCSC/COO
        sorted_rows=False,
        # HyperCSC/COO
        cols=None,
        # HyperCSR/HyperCSC
        nvec=None,  # optional
        # BitmapR/BitmapC
        bitmap=None,
        nvals=None,  # optional
        **opts,
    ):
        """GxB_Matrix_import_xxx.

        Dispatch to appropriate import method inferred from inputs.
        See the other import functions and ``Matrix.ss.export`` for details.

        Returns
        -------
        Matrix

        See Also
        --------
        Matrix.from_coo
        Matrix.ss.export
        Matrix.ss.import_csr
        Matrix.ss.import_csc
        Matrix.ss.import_hypercsr
        Matrix.ss.import_hypercsc
        Matrix.ss.import_bitmapr
        Matrix.ss.import_bitmapc
        Matrix.ss.import_fullr
        Matrix.ss.import_fullc

        Examples
        --------
        Simple usage:

        >>> pieces = A.ss.export()
        >>> A2 = Matrix.ss.import_any(**pieces)

        """
        return cls._import_any(
            values=values,
            nrows=nrows,
            ncols=ncols,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            dtype=dtype,
            name=name,
            # CSR/CSC/HyperCSR/HyperCSC
            indptr=indptr,
            # CSR/HyperCSR
            col_indices=col_indices,
            # CSR/HyperCSR/COO
            sorted_cols=sorted_cols,
            # HyperCSR/COO
            rows=rows,
            # CSC/HyperCSC
            row_indices=row_indices,
            # CSC/HyperCSC/COO
            sorted_rows=sorted_rows,
            # HyperCSC/COO
            cols=cols,
            # HyperCSR/HyperCSC
            nvec=nvec,
            # BitmapR/BitmapC
            bitmap=bitmap,
            nvals=nvals,
            method="import",
            opts=opts,
        )

    def pack_any(
        self,
        *,
        # All
        values,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        # CSR/CSC/HyperCSR/HyperCSC
        indptr=None,
        # CSR/HyperCSR
        col_indices=None,
        # CSR/HyperCSR/COO
        sorted_cols=False,
        # HyperCSR/COO
        rows=None,
        # CSC/HyperCSC
        row_indices=None,
        # CSC/HyperCSC/COO
        sorted_rows=False,
        # HyperCSC/COO
        cols=None,
        # HyperCSR/HyperCSC
        nvec=None,  # optional
        # BitmapR/BitmapC
        bitmap=None,
        nvals=None,  # optional
        # Unused for pack, ignored
        nrows=None,
        ncols=None,
        dtype=None,
        name=None,
        **opts,
    ):
        """GxB_Matrix_pack_xxx.

        ``pack_any`` is like ``import_any`` except it "packs" data into an
        existing Matrix.  This is the opposite of ``unpack()``

        See ``Matrix.ss.import_any`` documentation for more details.
        """
        return self._import_any(
            values=values,
            is_iso=is_iso,
            take_ownership=take_ownership,
            secure_import=secure_import,
            format=format,
            # CSR/CSC/HyperCSR/HyperCSC
            indptr=indptr,
            # CSR/HyperCSR
            col_indices=col_indices,
            # CSR/HyperCSR/COO
            sorted_cols=sorted_cols,
            # HyperCSR/COO
            rows=rows,
            # CSC/HyperCSC
            row_indices=row_indices,
            # CSC/HyperCSC/COO
            sorted_rows=sorted_rows,
            # HyperCSC/COO
            cols=cols,
            # HyperCSR/HyperCSC
            nvec=nvec,
            # BitmapR/BitmapC
            bitmap=bitmap,
            nvals=nvals,
            method="pack",
            matrix=self._parent,
            opts=opts,
        )

    @classmethod
    def _import_any(
        cls,
        *,
        # All
        values,
        nrows=None,
        ncols=None,
        is_iso=False,
        take_ownership=False,
        secure_import=False,
        format=None,
        dtype=None,
        name=None,
        # CSR/CSC/HyperCSR/HyperCSC
        indptr=None,
        # CSR/HyperCSR
        col_indices=None,
        # CSR/HyperCSR/COO
        sorted_cols=False,
        # HyperCSR/COO
        rows=None,
        # CSC/HyperCSC
        row_indices=None,
        # CSC/HyperCSC/COO
        sorted_rows=False,
        # HyperCSC/COO
        cols=None,
        # HyperCSR/HyperCSC
        nvec=None,  # optional
        # BitmapR/BitmapC
        bitmap=None,
        nvals=None,  # optional
        method,
        matrix=None,
        opts,
    ):
        if format is None:
            # Determine format based on provided inputs
            if indptr is not None:
                if bitmap is not None:
                    raise TypeError("Cannot provide both `indptr` and `bitmap`")
                if row_indices is None and col_indices is None:
                    raise TypeError("Must provide either `row_indices` or `col_indices`")
                if row_indices is not None and col_indices is not None:
                    raise TypeError("Cannot provide both `row_indices` and `col_indices`")
                if rows is not None and cols is not None:
                    raise TypeError("Cannot provide both `rows` and `cols`")
                if rows is None and cols is None:
                    if row_indices is None:
                        format = "csr"
                    else:
                        format = "csc"
                elif rows is not None:
                    if col_indices is None:
                        raise TypeError("HyperCSR requires col_indices, not row_indices")
                    format = "hypercsr"
                else:
                    if row_indices is None:
                        raise TypeError("HyperCSC requires row_indices, not col_indices")
                    format = "hypercsc"
            elif bitmap is not None:
                if col_indices is not None:
                    raise TypeError("Cannot provide both `bitmap` and `col_indices`")
                if row_indices is not None:
                    raise TypeError("Cannot provide both `bitmap` and `row_indices`")
                if cols is not None:
                    raise TypeError("Cannot provide both `bitmap` and `cols`")
                if rows is not None:
                    raise TypeError("Cannot provide both `bitmap` and `rows`")

                # Choose format based on contiguousness of values fist
                if isinstance(values, np.ndarray) and values.ndim == 2:
                    if values.flags.f_contiguous:
                        format = "bitmapc"
                    elif values.flags.c_contiguous:
                        format = "bitmapr"
                # Then consider bitmap contiguousness if necessary
                if format is None and isinstance(bitmap, np.ndarray) and bitmap.ndim == 2:
                    if bitmap.flags.f_contiguous:
                        format = "bitmapc"
                    elif bitmap.flags.c_contiguous:
                        format = "bitmapr"
                # Then default to row-oriented
                if format is None:
                    format = "bitmapr"
            elif rows is not None or cols is not None:
                if rows is None or cols is None:
                    raise ValueError("coo requires both `rows` and `cols`")
                if sorted_rows:
                    if sorted_cols:
                        format = "coo"  # can't tell yet
                    else:
                        format = "coor"
                elif sorted_cols:
                    format = "cooc"
                else:
                    format = "coo"
            elif isinstance(values, np.ndarray) and values.ndim == 2 and values.flags.f_contiguous:
                format = "fullc"
            else:
                format = "fullr"
        else:
            format = format.lower()
        if method == "pack":
            obj = matrix.ss
        else:
            obj = cls
        if format == "csr":
            return getattr(obj, f"{method}_csr")(
                nrows=nrows,
                ncols=ncols,
                indptr=indptr,
                values=values,
                col_indices=col_indices,
                is_iso=is_iso,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "csc":
            return getattr(obj, f"{method}_csc")(
                nrows=nrows,
                ncols=ncols,
                indptr=indptr,
                values=values,
                row_indices=row_indices,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "hypercsr":
            return getattr(obj, f"{method}_hypercsr")(
                nrows=nrows,
                ncols=ncols,
                nvec=nvec,
                rows=rows,
                indptr=indptr,
                values=values,
                col_indices=col_indices,
                is_iso=is_iso,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "hypercsc":
            return getattr(obj, f"{method}_hypercsc")(
                nrows=nrows,
                ncols=ncols,
                nvec=nvec,
                cols=cols,
                indptr=indptr,
                values=values,
                row_indices=row_indices,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "bitmapr":
            return getattr(obj, f"{method}_bitmapr")(
                nrows=nrows,
                ncols=ncols,
                values=values,
                nvals=nvals,
                bitmap=bitmap,
                is_iso=is_iso,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "bitmapc":
            return getattr(obj, f"{method}_bitmapc")(
                nrows=nrows,
                ncols=ncols,
                values=values,
                nvals=nvals,
                bitmap=bitmap,
                is_iso=is_iso,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "fullr":
            return getattr(obj, f"{method}_fullr")(
                nrows=nrows,
                ncols=ncols,
                values=values,
                is_iso=is_iso,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "fullc":
            return getattr(obj, f"{method}_fullc")(
                nrows=nrows,
                ncols=ncols,
                values=values,
                is_iso=is_iso,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "coo":
            return getattr(obj, f"{method}_coo")(
                nrows=nrows,
                ncols=ncols,
                rows=rows,
                cols=cols,
                values=values,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "coor":
            return getattr(obj, f"{method}_coor")(
                nrows=nrows,
                ncols=ncols,
                rows=rows,
                cols=cols,
                values=values,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        if format == "cooc":
            return getattr(obj, f"{method}_cooc")(
                nrows=nrows,
                ncols=ncols,
                rows=rows,
                cols=cols,
                values=values,
                is_iso=is_iso,
                sorted_rows=sorted_rows,
                sorted_cols=sorted_cols,
                take_ownership=take_ownership,
                secure_import=secure_import,
                dtype=dtype,
                name=name,
                **opts,
            )
        raise ValueError(f"Invalid format: {format}")

    def unpack_hyperhash(self, *, compute=False, name=None, **opts):
        """Unpacks the hyper_hash of a hypersparse matrix if possible.

        Will return None if the matrix is not hypersparse, if the hash is not computed,
        or if the hash is not needed. Use ``compute=True`` to try to compute the hyper_hash
        if the input is hypersparse. The hyper_hash is optional in SuiteSparse:GraphBLAS,
        so it may not be computed even with ``compute=True``.

        Use ``pack_hyperhash`` to move a hyper_hash matrix that was previously unpacked
        back into a matrix.

        This may be used before unpacking a HyperCSR or HyperCSC matrix to preserve the
        full underlying data structure that can be packed back into an empty matrix.
        """
        from ..matrix import Matrix

        if compute and self.format.startswith("hypercs"):
            self._parent.wait()
        rv = Matrix._from_obj(ffi_new("GrB_Matrix*"), INT64, 0, 0, name=name)
        call("GxB_unpack_HyperHash", [self._parent, _Pointer(rv), get_descriptor(**opts)])
        if rv.gb_obj[0] == NULL:
            return
        rv._nrows = rv.nrows
        rv._ncols = rv.ncols
        return rv

    def pack_hyperhash(self, Y, **opts):
        """Pack a hyper_hash matrix Y into the current hypersparse matrix.

        The hyper_hash matrix Y should be from ``unpack_hyperhash`` and unmodified.

        This uses move semantics. Y will become an invalid matrix.
        """
        call("GxB_pack_HyperHash", [self._parent, _Pointer(Y), get_descriptor(**opts)])

    @wrapdoc(head)
    def head(self, n=10, dtype=None, *, sort=False):
        return head(self._parent, n, dtype, sort=sort)

    def scan(self, op=monoid.plus, order="rowwise", *, name=None, **opts):
        """Perform a prefix scan across rows (default) or columns with the given monoid.

        For example, use ``monoid.plus`` (the default) to perform a cumulative sum,
        and ``monoid.times`` for cumulative product.  Works with any monoid.

        Returns
        -------
        Matrix

        """
        order = get_order(order)
        parent = self._parent
        if order == "columnwise":
            parent = parent.T
        return prefix_scan(parent, op, name=name, within="scan", **opts)

    def flatten(self, order="rowwise", *, name=None, **opts):
        """Return a copy of the Matrix collapsed into a Vector.

        Parameters
        ----------
        order : {"rowwise", "columnwise"}, optional
            "rowwise" means to flatten in row-major (C-style) order.
            Aliases of "rowwise" also accepted: "row", "rows", "C".
            "columnwise" means to flatten in column-major (F-style) order.
            Aliases of "rowwise" also accepted: "col", "cols", "column", "columns", "F".
            The default is "rowwise".
        name : str, optional
            Name of the new Vector.

        Returns
        -------
        Vector

        See Also
        --------
        Vector.ss.reshape : copy a Vector to a Matrix.

        """
        rv = self.reshape(-1, 1, order=order, name=name, **opts)
        return rv._as_vector()

    def reshape(self, nrows, ncols=None, order="rowwise", *, inplace=False, name=None, **opts):
        """Return a copy of Matrix with a new shape without changing its data.

        The shape of the Matrix must be compatible with the original shape.
        That is, the number of elements must be equal:
        ``nrows * ncols == old_nrows * old_ncols``.
        One of the dimensions may be -1, which will infer the correct size.

        Parameters
        ----------
        nrows : int or tuple of ints
        ncols : int or None
        order : {"rowwise", "columnwise"}, optional
            "rowwise" means to traverse and fill the Matrix in row-major (C-style) order.
            Aliases of "rowwise" also accepted: "row", "rows", "C".
            "columnwise" means to traverse and fill the Matrix in column-major (F-style) order.
            Aliases of "columnwise" also accepted: "col", "cols", "column", "columns", "F".
            The default is "rowwise".
        inplace : bool, default=False
            If True, perform operation in-place.
        name : str, optional
            Name of the new Matrix.

        Returns
        -------
        Matrix or None
            Reshaped Matrix or None if ``inplace=True``.

        See Also
        --------
        Matrix.ss.flatten : flatten a Matrix into a Vector.
        Vector.ss.reshape : copy a Vector to a Matrix.

        """
        from ..matrix import Matrix

        order = get_order(order)
        parent = self._parent
        dims = _reshape_dims(parent.shape, nrows, ncols)
        if len(dims) != 2:
            raise ValueError(f"Shape tuple must be of length 2, not {len(dims)}")
        nrows, ncols = dims
        if inplace:
            call(
                "GxB_Matrix_reshape",
                [
                    parent,
                    _as_scalar(order == "columnwise", BOOL, is_cscalar=True),
                    _as_scalar(nrows, _INDEX, is_cscalar=True),
                    _as_scalar(ncols, _INDEX, is_cscalar=True),
                    get_descriptor(**opts),
                ],
            )
            parent._nrows = nrows
            parent._ncols = ncols
            return
        rv = Matrix._from_obj(ffi_new("GrB_Matrix*"), parent.dtype, nrows, ncols, name=name)
        call(
            "GxB_Matrix_reshapeDup",
            [
                _Pointer(rv),
                parent,
                _as_scalar(order == "columnwise", BOOL, is_cscalar=True),
                _as_scalar(nrows, _INDEX, is_cscalar=True),
                _as_scalar(ncols, _INDEX, is_cscalar=True),
                get_descriptor(**opts),
            ],
        )
        return rv

    def selectk(self, how, k, order="rowwise", *, name=None):
        """Select (up to) k elements from each row (default) or column.

        For the k largest or smallest values in each row, use ``compactify`` with
        ``how="largest"`` or ``how="smallest"``, as the user guide recipe "Keep the k
        largest values in each row" shows.

        Parameters
        ----------
        how : str
            "random": choose k elements with equal probability
            "first": choose the first k elements
            "last": choose the last k elements
        k : int
            The number of elements to choose from each row

        **THIS API IS EXPERIMENTAL AND MAY CHANGE**

        """
        # TODO: largest, smallest, random_weighted
        order = get_order(order)
        how = how.lower()
        if order == "rowwise":
            fmt = "hypercsr"
            indices = "col_indices"
            sort_axis = "sorted_cols"
        else:
            fmt = "hypercsc"
            indices = "row_indices"
            sort_axis = "sorted_rows"
        if how == "random":
            choose_func = choose_random
            is_random = True
            do_sort = False
        elif how == "first":
            choose_func = choose_first
            is_random = False
            do_sort = True
        elif how == "last":
            choose_func = choose_last
            is_random = False
            do_sort = True
        else:
            raise ValueError('`how` argument must be one of: "random", "first", "last"')
        return self._select_random(
            k, fmt, indices, sort_axis, choose_func, is_random, do_sort, name
        )

    def _select_random(self, k, fmt, indices, sort_axis, choose_func, is_random, do_sort, name):
        if k < 0:
            raise ValueError("negative k is not allowed")
        info = self._parent.ss.export(fmt, sort=do_sort)
        choices, indptr = choose_func(info["indptr"], k)
        newinfo = dict(info, indptr=indptr)
        newinfo[indices] = info[indices][choices]
        if not info["is_iso"]:
            newinfo["values"] = info["values"][choices]
        if k == 1:
            newinfo[sort_axis] = True
        elif is_random:
            newinfo[sort_axis] = False
        return self.import_any(
            **newinfo,
            take_ownership=True,
            name=name,
        )

    def compactify(
        self, how="first", k=None, order="rowwise", *, reverse=False, asindex=False, name=None
    ):
        """Shift all values to the left (or up) so all values in a row (or column) are contiguous.

        This returns a new Matrix. With ``how="largest"`` and ``k``, it is a per-row top-k:
        the k largest values in each row, largest first, or with ``asindex=True`` their
        columns. Ties are broken arbitrarily. The user guide recipe "Keep the k largest
        values in each row" breaks them by column with ``Matrix.ss.sort`` instead, and
        keeps the values in place.

        Parameters
        ----------
        how : {"first", "last", "smallest", "largest", "random"}, optional
            How to compress the values:
            - first : take the values furthest to the left (or top)
            - last : take the values furthest to the right (or bottom)
            - smallest : take the smallest values (if tied, those with the smallest index)
            - largest : take the largest values (if tied, those with the smallest index)
            - random : take values randomly with equal probability and without replacement
              Chosen values may not be ordered randomly
        k : int, optional
            The number of columns (or rows) of the returned Matrix.  If not specified,
            then the Matrix will be "compacted" to the smallest ncols (or nrows) that
            doesn't lose values.
        order : {"rowwise", "columnwise"}, optional
            Whether to compactify rowwise or columnwise. Rowwise shifts all values
            to the left, and columnwise shifts all values to the top.
            The default is "rowwise".
        reverse : bool, default False
            Reverse the values in each row (or column) when True
        asindex : bool, default False
            Return the column (or row) index of the value when True.  For "smallest" and
            "largest", tied values give their indices in ascending order (or in descending
            order if ``reverse`` is True).  The indices are UINT64.

        **THIS API IS EXPERIMENTAL AND MAY CHANGE**

        """
        order = get_order(order)
        if order == "rowwise":
            fmt = "hypercsr"
            dimname = "ncols"
            indices = "col_indices"
        else:
            fmt = "hypercsc"
            dimname = "nrows"
            indices = "row_indices"
        return self._compactify(how, reverse, asindex, dimname, k, fmt, indices, name)

    def _compactify(self, how, reverse, asindex, nkey, nval, fmt, indices_name, name):
        how = how.lower()
        if how not in {"first", "last", "smallest", "largest", "random"}:
            raise ValueError(
                '`how` argument must be one of: "first", "last", "smallest", "largest", "random"'
            )
        dtype = self._parent.dtype
        if how in {"smallest", "largest"}:
            _check_orderable(dtype)
        info = self.export(fmt, sort=True)
        values = info["values"]
        orig_indptr = info["indptr"]
        new_indptr, new_indices, N = compact_indices(orig_indptr, nval)
        values_need_trimmed = nval is not None and new_indices.size < info[indices_name].size
        if nval is None:
            nval = N
        if info["is_iso"]:
            if how in {"smallest", "largest"} or how == "random" and not asindex:
                how = "first"
            if not asindex:
                how = "finished"
                values_need_trimmed = False
                reverse = False
            else:
                info["is_iso"] = False

        if how == "random":
            # Random without replacement
            reverse = False
            # Should we shuffle the values if values_need_trimmed is True?
            values_need_trimmed = False
            # This recalculates new_indptr unnecessarily
            choices, new_indptr = choose_random(orig_indptr, nval)
            if asindex:
                values = info[indices_name][choices]
            else:
                values = values[choices]
        elif how in {"first", "last"}:
            if asindex:
                values = info[indices_name]
            if how == "last":
                if values_need_trimmed:
                    # Optimization: don't call `reverse_values` twice when reverse is True
                    values = reverse_values(orig_indptr, values)
                else:
                    reverse = not reverse
        elif how in {"smallest", "largest"}:
            # Sort from smallest to largest. For "largest", this is reversed below, so sort
            # ties by descending index.
            if dtype._is_udt:
                # Numba cannot sort records or text, so sort in numpy by row, then by rank
                step = -1 if how == "largest" else 1
                ranks = np.argsort(np.argsort(values[::step], kind="stable"))[::step]
                positions = np.lexsort([ranks, indptr_to_indices(orig_indptr)])
                values = (info[indices_name] if asindex else values)[positions]
            elif asindex:
                values = argsort_values(orig_indptr, info[indices_name], values, how == "largest")
            else:
                values = sort_values(orig_indptr, values)
            if how == "largest":
                if values_need_trimmed:
                    values = reverse_values(orig_indptr, values)
                else:
                    reverse = not reverse
        if values_need_trimmed:
            values = compact_values(orig_indptr, new_indptr, values)
        if reverse:
            values = reverse_values(new_indptr, values)
        newinfo = dict(info, indptr=new_indptr)
        if asindex:
            newinfo["dtype"] = UINT64  # the info of a UDT has its dtype
        newinfo["values"] = values
        newinfo[indices_name] = new_indices
        newinfo[nkey] = nval
        return self.import_any(
            **newinfo,
            take_ownership=True,
            name=name,
        )

    def sort(self, op=binary.lt, order="rowwise", *, values=True, permutation=True, **opts):
        """GxB_Matrix_sort to sort values along the rows (default) or columns of the Matrix.

        Sorting moves all the elements to the left (if rowwise) or top (if columnwise) just
        like ``compactify``. The returned matrices will be the same shape as the input Matrix.

        Parameters
        ----------
        op : :class:`~graphblas.core.operator.BinaryOp`, optional
            Binary operator with a bool return type used to sort the values.
            For example, ``binary.lt`` (the default) sorts the smallest elements first.
            Ties are broken according to indices (smaller first). It must be a strict
            ordering (false for equal values): of the built-in ops, ``binary.lt`` or
            ``binary.gt``.
        order : {"rowwise", "columnwise"}, optional
            Whether to sort rowwise or columnwise. Rowwise shifts all values to the left,
            and columnwise shifts all values to the top. The default is "rowwise".
        values : bool, default=True
            Whether to return values; will return ``None`` for values if ``False``.
        permutation : bool, default=True
            Whether to compute the permutation Matrix that has the original column
            indices (if rowwise) or row indices (if columnwise) of the sorted values.
            Will return None if ``False``.
        nthreads : int, optional
            The maximum number of threads to use for this operation.
            None, 0 or negative nthreads means to use the default number of threads.

        Returns
        -------
        Matrix : Values
        Matrix[dtype=UINT64] : Permutation

        See Also
        --------
        Matrix.ss.compactify

        """
        from ..matrix import Matrix

        order = get_order(order)
        parent = self._parent
        op = get_typed_op(op, parent.dtype, kind="binary")
        if op.opclass == "Monoid":
            op = op.binaryop
        else:
            parent._expect_op(op, "BinaryOp", within="sort", argname="op")
        _check_sort_op(op)
        if values:
            C = Matrix(parent.dtype, parent._nrows, parent._ncols, name="Values")
        elif not permutation:
            return None, None
        else:
            C = None
        if permutation:
            P = Matrix(UINT64, parent._nrows, parent._ncols, name="Permutation")
        else:
            P = None
        desc = get_descriptor(transpose_first=order == "columnwise", **opts)
        # GxB_sort ignores pending insertions and deletions (SuiteSparse:GraphBLAS 10.5.3)
        call_in_context(desc, parent.wait)
        check_status(
            call_in_context(
                desc,
                lib.GxB_Matrix_sort,
                NULL if C is None else C._carg,
                NULL if P is None else P._carg,
                op._carg,
                parent._carg,
                NULL if desc is None else desc._carg,
            ),
            parent,
        )
        return C, P

    def serialize(self, compression="default", level=None, **opts):
        """Serialize a Matrix to bytes (as numpy array) using SuiteSparse GxB_Matrix_serialize.

        Parameters
        ----------
        compression : {"default", "lz4", "lz4hc", "zstd", "none", None}, optional
            Whether and how to compress the data.
            - "default": the default in SuiteSparse:GraphBLAS, which is currently ZSTD
            - "lz4": the default LZ4 compression
            - "lz4hc": LZ4 compression that allows the compression level (1-9) to be set.
              Low compression level (1) is faster, high (9) is more compact.  Default is 9.
            - "zstd": ZSTD compression, which allows compression level (1-19) to be set.
              Low compression level (1) is faster, high (19) is more compact.  Default is 1.
            - "none" or None: no compression
        level : int, optional
            The compression level to use with "lz4hc" (1-9) and "zstd" (1-19) compression.
            Level 1 is the fastest and largest, and is the default for "zstd" compression.
            Level 9 is the default when using "lz4hc" compression.
        nthreads : int, optional
            The maximum number of threads to use when serializing the Matrix.
            None, 0 or negative nthreads means to use the default number of threads.

        For best performance, this function returns a numpy array with uint8 dtype.
        Use ``Matrix.ss.deserialize(blob)`` to create a Matrix from the result of serialization

        This method is intended to support all serialization options from SuiteSparse:GraphBLAS.

        *Warning*: Behavior of serializing UDTs is experimental and may change in a future release.

        """
        desc = get_descriptor(compression=compression, compression_level=level, **opts)
        blob_handle = ffi_new("void**")
        blob_size_handle = ffi_new("GrB_Index*")
        parent = self._parent
        if parent.dtype._is_udt:
            # Get the name from the dtype and set it to the name of the matrix so we can
            # recreate the UDT. This is a bit hacky and we should restore the original name.
            # First get the size of name.
            dtype_size = ffi_new("size_t*")
            status = lib.GrB_Type_get_SIZE(parent.dtype.gb_obj[0], dtype_size, lib.GrB_NAME)
            check_status_carg(status, "Type", parent.dtype.gb_obj[0])
            if dtype_size[0] >= lib.GxB_MAX_NAME_LEN:
                # The dtype name is too long to store in the blob (GxB_Serialized_get_SIZE
                # crashes on a name of GxB_MAX_NAME_LEN or more). For named UDTs, use the short
                # registered name instead; anonymous UDTs cannot round-trip without dtype=.
                if not parent.dtype._is_anonymous:
                    val_obj = ffi.new("char[]", parent.dtype.name.encode())
                    status = lib.GrB_Matrix_set_String(parent._carg, val_obj, lib.GrB_NAME)
                    check_status_carg(status, "Matrix", parent._carg)
            else:
                # Then get the name
                dtype_char = ffi_new(f"char[{dtype_size[0]}]")
                status = lib.GrB_Type_get_String(parent.dtype.gb_obj[0], dtype_char, lib.GrB_NAME)
                check_status_carg(status, "Type", parent.dtype.gb_obj[0])
                # Then set the name
                status = lib.GrB_Matrix_set_String(parent._carg, dtype_char, lib.GrB_NAME)
                check_status_carg(status, "Matrix", parent._carg)

        if get_ident() != _sole[0]:
            call_in_context(desc, _finish_pending, (parent,))
        check_status(
            call_in_context(
                desc,
                lib.GxB_Matrix_serialize,
                blob_handle,
                blob_size_handle,
                parent._carg,
                NULL if desc is None else desc._carg,
            ),
            parent,
        )
        return claim_buffer(ffi, blob_handle[0], blob_size_handle[0], np.dtype(np.uint8))

    @classmethod
    def deserialize(cls, data, dtype=None, *, name=None, **opts):
        """Deserialize a Matrix from bytes, buffer, or numpy array using GxB_Matrix_deserialize.

        The data should have been previously serialized with a compatible version of
        SuiteSparse:GraphBLAS.  For example, from the result of ``data = matrix.ss.serialize()``.

        Examples
        --------
        >>> data = matrix.serialize()
        >>> new_matrix = Matrix.ss.deserialize(data)
        >>> new_matrix.isequal(matrix)
        True

        Parameters
        ----------
        dtype : DataType, optional
            If given, this should specify the dtype of the object.  This is usually unnecessary.
            If the dtype doesn't match what is in the serialized metadata, deserialize will fail.
            You may need to specify the dtype to load user-defined types.
        nthreads : int, optional
            The maximum number of threads to use when deserializing.
            None, 0 or negative nthreads means to use the default number of threads.

        """
        if isinstance(data, np.ndarray):
            data = ints_to_numpy_buffer(data, np.uint8)
        else:
            data = np.frombuffer(data, np.uint8)
        data_obj = ffi.from_buffer("void*", data)
        if dtype is None:
            dtype = _resolve_serialized_dtype(data_obj, data.nbytes, "Matrix")
        else:
            dtype = lookup_dtype(dtype)
        type_carg = dtype._carg
        if dtype._is_udt:
            gb_type = _serialized_udt(dtype, data_obj, data.nbytes, "Matrix")
            type_carg = gb_type[0]
        desc = get_descriptor(**opts)
        gb_obj = ffi_new("GrB_Matrix*")
        check_status_carg(
            call_in_context(
                desc,
                lib.GxB_Matrix_deserialize,
                gb_obj,
                type_carg,
                data_obj,
                data.nbytes,
                NULL if desc is None else desc._carg,
            ),
            "Matrix",
            gb_obj[0],
        )
        rv = gb.Matrix._from_obj(gb_obj, dtype, -1, -1, name=name)
        rv._nrows = rv.nrows
        rv._ncols = rv.ncols
        if type_carg != dtype._carg:
            rv = _retype(rv, name)
        return rv


_kernel_lock = threading.Lock()
if hasattr(os, "register_at_fork"):  # pragma: no branch (not on Windows)
    os.register_at_fork(after_in_child=_kernel_lock._at_fork_reinit)


def one_at_a_time(kernel):
    """Let only one thread at a time run ``kernel`` or another function decorated with this.

    Use it on each function that Numba runs in parallel and Python calls. With its "workqueue"
    threading layer, Numba aborts the process if two threads run parallel code at once.
    """

    @wraps(kernel)
    def inner(*args):
        with _kernel_lock:
            return kernel(*args)

    return inner


@one_at_a_time
@njit(parallel=True)
def argsort_values(indptr, indices, values, reverse_ties):  # pragma: no cover (numba)
    rv = np.empty(indptr[-1], dtype=np.uint64)
    for i in prange(indptr.size - 1):
        row = values[indptr[i] : indptr[i + 1]]
        if reverse_ties:
            order = row.size - 1 - np.argsort(row[::-1], kind="mergesort")
        else:
            order = np.argsort(row, kind="mergesort")
        rv[indptr[i] : indptr[i + 1]] = indices[np.int64(indptr[i]) + order]
    return rv


@one_at_a_time
@njit(parallel=True)
def sort_values(indptr, values):  # pragma: no cover (numba)
    rv = np.empty(indptr[-1], dtype=values.dtype)
    for i in prange(indptr.size - 1):
        rv[indptr[i] : indptr[i + 1]] = np.sort(values[indptr[i] : indptr[i + 1]])
    return rv


def _per_entry(per_row, indptr):
    """Repeat ``per_row[i]`` once for each entry of row ``i`` in ``indptr``."""
    # np.repeat raises TypeError for counts that do not cast safely to intp, which is int32 on
    # 32-bit platforms such as WebAssembly. On other platforms, nothing is copied here.
    counts = np.diff(indptr).view(np.int64).astype(np.intp, copy=False)
    return np.repeat(per_row, counts)


def compact_values(old_indptr, new_indptr, values):
    """Return the first values of each row, as many as ``new_indptr`` keeps."""
    offsets = old_indptr[:-1] - new_indptr[:-1]
    return values[np.arange(new_indptr[-1], dtype=np.uint64) + _per_entry(offsets, new_indptr)]


def reverse_values(indptr, values):
    """Return the values with those of each row in reverse order."""
    # Position j in a row from start to end takes the value at start + end - 1 - j
    offsets = indptr[:-1] + indptr[1:] - np.uint64(1)
    return values[_per_entry(offsets, indptr) - np.arange(indptr[-1], dtype=np.uint64)]


def compact_indices(indptr, k):
    """Given indptr from hypercsr, create a new col_indices array that is compact.

    That is, for each row with degree N, the column indices will be 0..N-1. If ``k`` is given,
    each row keeps at most ``k`` entries. Return the indptr, the column indices, and the
    largest degree.
    """
    degrees = np.diff(indptr)
    if k is not None:
        if k < 0:
            raise ValueError("negative k is not allowed")
        degrees = np.minimum(degrees, np.uint64(k))
        indptr = np.zeros_like(indptr)
        np.cumsum(degrees, out=indptr[1:])
    col_indices = np.arange(indptr[-1], dtype=np.uint64) - _per_entry(indptr[:-1], indptr)
    return indptr, col_indices, int(degrees.max(initial=0))


@njit(parallel=True)
def choose_random1(indptr):  # pragma: no cover (numba)
    choices = np.empty(indptr.size - 1, dtype=indptr.dtype)
    new_indptr = np.arange(indptr.size, dtype=indptr.dtype)
    for i in prange(indptr.size - 1):
        idx = np.int64(indptr[i])
        deg = np.int64(indptr[i + 1]) - idx
        if deg == 1:
            choices[i] = idx
        else:
            choices[i] = np.random.randint(idx, idx + deg)
    return choices, new_indptr


@njit
def create_indptr(indptr, k):  # pragma: no cover (numba)
    new_indptr = np.empty(indptr.size, dtype=indptr.dtype)
    new_indptr[0] = 0
    prev = np.int64(indptr[0])
    count = 0
    for i in range(1, indptr.size):
        idx = np.int64(indptr[i])
        deg = idx - prev
        prev = idx
        if k < deg:
            deg = k
        count += deg
        new_indptr[i] = count
    return new_indptr


# Assume we are HyperCSR or HyperCSC
@one_at_a_time
@njit(parallel=True)
def choose_random(indptr, k):  # pragma: no cover (numba)
    if k == 1:
        return choose_random1(indptr)

    # The results in choices don't need to be random.  In fact, it may
    # be nice to have them sorted if convenient to do so.
    new_indptr = create_indptr(indptr, k)
    choices = np.empty(new_indptr[-1], dtype=indptr.dtype)
    for i in prange(indptr.size - 1):
        idx = np.int64(indptr[i])
        deg = np.int64(indptr[i + 1]) - idx
        if k < deg:
            curk = k
        else:
            curk = deg
        index = np.int64(new_indptr[i])
        # We call np.random.randint `min(curk, deg - curk)` times
        if 2 * curk <= deg:
            if curk == 1:
                # Select a single edge
                choices[index] = np.random.randint(idx, idx + deg)
            elif curk == 2:
                # Select two edges
                choices[index] = np.random.randint(idx, deg + idx)
                choices[index + 1] = np.random.randint(idx, deg + idx - 1)
                if choices[index] <= choices[index + 1]:
                    choices[index + 1] += 1
            else:
                # Move the ones we want to keep to the front of `a`
                a = np.arange(idx, idx + deg)
                for j in range(curk):
                    jj = np.random.randint(j, deg)
                    a[j], a[jj] = a[jj], a[j]
                    choices[index + j] = a[j]
        elif curk == deg:
            # Select all edges
            j = index
            for jj in range(idx, idx + deg):
                choices[j] = jj
                j += 1
        elif curk == deg - 1:
            # Select all but one edge
            curk = np.random.randint(idx, idx + deg)
            j = index
            for jj in range(idx, curk):
                choices[j] = jj
                j += 1
            for jj in range(curk + 1, idx + deg):
                choices[j] = jj
                j += 1
        elif curk == deg - 2:
            # Select all but two edges
            curk = np.random.randint(idx, idx + deg)
            count = np.random.randint(idx, idx + deg - 1)
            if curk <= count:
                count += 1
                curk, count = count, curk
            j = index
            for jj in range(idx, count):
                choices[j] = jj
                j += 1
            for jj in range(count + 1, curk):
                choices[j] = jj
                j += 1
            for jj in range(curk + 1, idx + deg):
                choices[j] = jj
                j += 1
        else:
            # Move the ones we don't want to keep to the front of `a`
            a = np.arange(idx, idx + deg)
            for j in range(deg - curk):
                jj = np.random.randint(j, deg)
                a[j], a[jj] = a[jj], a[j]
            deg -= curk
            for j in range(curk):
                choices[index + j] = a[deg + j]
    return choices, new_indptr


# Assume we are HyperCSR or HyperCSC
@one_at_a_time
@njit(parallel=True)
def choose_first(indptr, k):  # pragma: no cover (numba)
    if k == 1:
        choices = indptr[:-1]
        new_indptr = np.arange(indptr.size, dtype=indptr.dtype)
        return choices, new_indptr

    new_indptr = create_indptr(indptr, k)
    choices = np.empty(new_indptr[-1], dtype=indptr.dtype)
    for i in prange(indptr.size - 1):
        idx = np.int64(indptr[i])
        deg = np.int64(indptr[i + 1]) - idx
        if k < deg:
            curk = k
        else:
            curk = deg
        j = np.int64(new_indptr[i])
        for jj in range(idx, idx + curk):
            choices[j] = jj
            j += 1
    return choices, new_indptr


# Assume we are HyperCSR or HyperCSC
@one_at_a_time
@njit(parallel=True)
def choose_last(indptr, k):  # pragma: no cover (numba)
    if k == 1:
        choices = (indptr[1:].astype(np.int64) - 1).astype(indptr.dtype)
        new_indptr = np.arange(indptr.size, dtype=indptr.dtype)
        return choices, new_indptr

    new_indptr = create_indptr(indptr, k)
    choices = np.empty(new_indptr[-1], dtype=indptr.dtype)
    for i in prange(indptr.size - 1):
        idx = np.int64(indptr[i])
        deg = np.int64(indptr[i + 1]) - idx
        if k < deg:
            curk = k
        else:
            curk = deg
        j = np.int64(new_indptr[i])
        for jj in range(idx + deg - curk, idx + deg):
            choices[j] = jj
            j += 1
    return choices, new_indptr


def issorted(arr):
    """Return whether the indices in ``arr`` never decrease."""
    arr = np.ravel(arr)  # 2-D indices are read flat, as other imports do
    return bool((arr[1:] >= arr[:-1]).all())


def _coo_indptr(indices, size, name, size_name):
    """Return the CSR (or CSC) indptr, of length ``size + 1``, for sorted COO rows (or columns)."""
    # Read 2-D indices as a flat buffer, as other imports do
    indices = ints_to_numpy_buffer(indices, np.uint64, name=name).ravel()
    if indices.size > 0 and (biggest := indices.max()) >= size:
        raise IndexOutOfBound(f"{name} must be less than {size_name}, {size}; got {biggest}")
    # Every index is below size, so it reads the same as int64; counts are never negative
    counts = np.bincount(indices.view(np.int64), minlength=size)
    indptr = np.zeros(size + 1, np.uint64)
    # bincount counts in intp, which is int32 on 32-bit platforms such as WebAssembly, so
    # view the counts unsigned at that width; cumsum sums them in the dtype of `out`
    np.cumsum(counts.view(np.uintp), out=indptr[1:])
    return indptr


def indptr_to_indices(indptr):
    """Return the row (or column) of each entry, from the indptr of CSR (or CSC)."""
    return _per_entry(np.arange(indptr.size - 1, dtype=indptr.dtype), indptr)


# Imported last, so this module can be the first one imported: each leads back here
# for names defined above (core.scalar through core.vector and vector.py).
from ..scalar import Scalar, _as_scalar, _scalar_index  # noqa: E402 isort:skip
from .prefix_scan import prefix_scan  # noqa: E402 isort:skip

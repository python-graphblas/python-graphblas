"""The operations of GraphBLAS on the storage of the reference backend.

These functions are what a backend has to provide, whatever its interface: about twenty
operations on its own objects. capi.py puts the names of the C API on top. They follow the
sections of the GraphBLAS C API 2.1 closely, for correctness and not for speed:

1. Compute T, the result of the operation proper, in the output type of the operator.
2. ``Z = accum(C, T)`` for the entries in both, and the union of the others. Without an accumulator,
   Z is T.
3. Copy the entries of Z that the mask selects to C. The others of C stay, or go with REPLACE.

A call that fails leaves its output as it was, because ``write`` is the last step.
"""

import numpy as np

from .info import (
    DimensionMismatch,
    DomainMismatch,
    EmptyObject,
    IndexOutOfBounds,
    InsufficientSpace,
    InvalidIndex,
    InvalidValue,
    OutOfMemory,
    OutputNotEmpty,
)
from .operators import Monoid, Semiring
from .storage import (
    Collection,
    Entries,
    combine,
    concatenate,
    find,
    no_entries,
    number,
    sort,
    transpose,
)
from .types import BOOL, cast, check_cast

ALL = None  # as indices: every index, in order
_MAX_ENTRIES = 2**28  # a scalar may not fill more than this; it would use gigabytes
_MAX_PRODUCTS = 2**24  # each needs about 170 bytes, and mxm holds them all at once


class Descriptor:
    __slots__ = "replace", "complement", "structure", "transpose0", "transpose1", "error"

    def __init__(
        self,
        replace=False,
        complement=False,
        structure=False,
        transpose0=False,
        transpose1=False,
    ):
        self.replace = replace
        self.complement = complement
        self.structure = structure
        self.transpose0 = transpose0
        self.transpose1 = transpose1
        self.error = ""


DEFAULT = Descriptor()


# Checks


def _check_shape(have, want, what):
    if have != want:
        raise DimensionMismatch(f"{what} has shape {have}, but {want} is needed")


def _check_output(C, mask, accum, type_, shape, desc):
    """Check that a result with ``type_`` and ``shape`` can be written to ``C(mask, accum)``."""
    if accum is None:
        check_cast(type_, C.type, "the result")
    else:
        _check_no_indices(accum, "an accumulator")
        _check_operands(accum, C.type, type_)
        check_cast(type_, C.type, "the result")  # where C has no entry
        check_cast(accum.ztype, C.type, "what the accumulator returns")
    if mask is not None:
        if not desc.structure and not mask.type.is_builtin:
            raise DomainMismatch(f"a mask of type {mask.type} cannot be typecast to boolean")
        _check_shape(mask.shape, C.shape, "the mask")
    if shape is not None and shape != C.shape:
        output, result = (f"{nrows}-by-{ncols}" for nrows, ncols in (C.shape, shape))
        raise DimensionMismatch(f"output is {output}, but the result is {result}")


def _check_indices(indices, size):
    if indices is not ALL and len(indices) and indices.max() >= size:
        raise IndexOutOfBounds(f"index {indices.max()} is out of range for size {size}")


def _check_operands(op, x_type, y_type):
    if "x" not in op.ignores:
        check_cast(x_type, op.xtype, "the first operand")
    if "y" not in op.ignores:
        check_cast(y_type, op.ytype, "the second operand")


def _call(op, x, x_type, y, y_type, positions=None):
    """Return ``op(x, y)`` for arrays of any types, which ``_check_operands`` has checked.

    ``positions`` has the rows and columns of x and those of y.
    """
    x = np.zeros(len(x), op.xtype.np_type) if "x" in op.ignores else cast(x, x_type, op.xtype)
    y = np.zeros(len(y), op.ytype.np_type) if "y" in op.ignores else cast(y, y_type, op.ytype)
    return op(x, y, positions) if op.needs_indices else op(x, y)


def _check_no_indices(op, what):
    if op.needs_indices:
        raise DomainMismatch(f"{op.name} depends on indices, so it cannot be {what}")


def _at(a, in_a, b, in_b):
    """The positions of pairs of entries of a and b."""
    return a.rows[in_a], a.cols[in_a], b.rows[in_b], b.cols[in_b]


def check_one_type(op):
    """Raise unless a BinaryOp has the same type for its inputs and output, as a Monoid needs."""
    _check_no_indices(op, "a Monoid")
    if op.ztype is not op.xtype or op.ztype is not op.ytype:
        raise DomainMismatch(f"{op.name} does not have the same type for its inputs and output")


def _binary_op(op):
    """The BinaryOp of an element-wise operator, which may be given as a Monoid or Semiring."""
    if type(op) is Semiring:
        return op.multiply
    return op.op if type(op) is Monoid else op


def _input(A, is_transposed):
    """Return the shape and entries of an input."""
    if is_transposed:
        return (A.ncols, A.nrows), transpose(A.entries)
    return A.shape, A.entries


# Steps 2 and 3


def _union(op, a, b, type_):
    """Return ``op(a, b)`` where both have an entry, and otherwise the entry, all as ``type_``."""
    a_numbers, b_numbers = number((a.rows, a.cols), (b.rows, b.cols))
    _, in_a, in_b = np.intersect1d(a_numbers, b_numbers, assume_unique=True, return_indices=True)
    only_a = np.ones(len(a_numbers), bool)
    only_a[in_a] = False
    only_b = np.ones(len(b_numbers), bool)
    only_b[in_b] = False
    both = _call(op, a.values[in_a], a.type, b.values[in_b], b.type, _at(a, in_a, b, in_b))
    return concatenate(
        type_,
        Entries(op.ztype, a.rows[in_a], a.cols[in_a], both).to(type_),
        a.take(only_a).to(type_),
        b.take(only_b).to(type_),
    )


def _accumulate(accum, c, t):
    return t.to(c.type) if accum is None else _union(accum, c, t, c.type)


def _select_by_mask(mask, desc, *coordinates):
    """For each pair of coordinates, return which index pairs the mask selects."""
    if mask is None:
        return [np.full(len(rows), not desc.complement) for rows, _ in coordinates]
    m = mask.entries
    if not desc.structure:
        m = m.take(cast(m.values, m.type, BOOL))
    in_mask, *numbers = number((m.rows, m.cols), *coordinates)
    return [np.isin(n, in_mask) != desc.complement for n in numbers]


def _write(C, mask, z, desc, is_outside=None):
    """Replace the entries of C with those of z where the mask allows it.

    ``is_outside`` marks entries of C that the operation does not reach, for GrB_Row_assign and
    GrB_Col_assign. They stay, even with REPLACE.
    """
    c = C.entries
    if mask is None and not desc.complement and is_outside is None:
        C.entries = z
        return
    in_c, in_z = _select_by_mask(mask, desc, (c.rows, c.cols), (z.rows, z.cols))
    keep = np.zeros(len(in_c), bool) if desc.replace else ~in_c
    if is_outside is not None:
        keep |= is_outside
    C.entries = concatenate(c.type, c.take(keep), z.take(in_z))


def _finish(C, mask, accum, t, desc):
    _write(C, mask, _accumulate(accum, C.entries, t), desc)


# Operations


def mxm(C, mask, accum, semiring, A, B, desc, *, is_first_a_row=False):
    """``C(mask, accum) << semiring(A @ B)``, and mxv.

    For vxm, A is a Vector to use as a row, and so is the result.
    """
    add, multiply = semiring.add.op, semiring.multiply
    _check_operands(multiply, A.type, B.type)
    a_shape, a = _input(A, desc.transpose0 or is_first_a_row)
    b_shape, b = _input(B, desc.transpose1)
    if a_shape[1] != b_shape[0]:
        raise DimensionMismatch(f"shapes {a_shape} and {b_shape} cannot be multiplied")
    shape = (a_shape[0], b_shape[1])
    _check_output(C, mask, accum, add.ztype, shape[::-1] if is_first_a_row else shape, desc)
    # Pair each entry of A with the row of B that has the number of its column
    starts = np.searchsorted(b.rows, a.cols, side="left")
    counts = np.searchsorted(b.rows, a.cols, side="right") - starts
    if counts.sum() > _MAX_PRODUCTS:
        raise OutOfMemory("too many elements to multiply")
    in_a = np.repeat(np.arange(len(counts)), counts)
    in_b = np.arange(counts.sum()) + np.repeat(starts - np.cumsum(counts) + counts, counts)
    products = _call(
        multiply, a.values[in_a], a.type, b.values[in_b], b.type, _at(a, in_a, b, in_b)
    )
    t = _sum(add, a.rows[in_a], b.cols[in_b], products)
    if is_first_a_row:
        t = transpose(t)
    _finish(C, mask, accum, t, desc)


def _sum(op, rows, cols, values, *, in_order=False):
    """Combine the values that have the same index pair."""
    [numbers] = number((rows, cols))
    order = np.argsort(numbers, kind="stable")
    _, first = np.unique(numbers[order], return_index=True)
    values = combine(op, values[order], numbers[order], in_order=in_order)
    return Entries(op.ztype, rows[order][first], cols[order][first], values)


def ewise_add(C, mask, accum, op, A, B, desc):
    op = _binary_op(op)
    _check_operands(op, A.type, B.type)
    # An entry that only one of them has goes to the result as it is
    check_cast(A.type, op.ztype, "the first input")
    check_cast(B.type, op.ztype, "the second input")
    a_shape, a = _input(A, desc.transpose0)
    b_shape, b = _input(B, desc.transpose1)
    _check_shape(b_shape, a_shape, "the second input")
    _check_output(C, mask, accum, op.ztype, a_shape, desc)
    _finish(C, mask, accum, _union(op, a, b, op.ztype), desc)


def ewise_mult(C, mask, accum, op, A, B, desc):
    op = _binary_op(op)
    _check_operands(op, A.type, B.type)
    a_shape, a = _input(A, desc.transpose0)
    b_shape, b = _input(B, desc.transpose1)
    _check_shape(b_shape, a_shape, "the second input")
    _check_output(C, mask, accum, op.ztype, a_shape, desc)
    a_numbers, b_numbers = number((a.rows, a.cols), (b.rows, b.cols))
    _, in_a, in_b = np.intersect1d(a_numbers, b_numbers, assume_unique=True, return_indices=True)
    values = _call(op, a.values[in_a], a.type, b.values[in_b], b.type, _at(a, in_a, b, in_b))
    _finish(C, mask, accum, Entries(op.ztype, a.rows[in_a], a.cols[in_a], values), desc)


def kronecker(C, mask, accum, op, A, B, desc):
    op = _binary_op(op)
    _check_operands(op, A.type, B.type)
    a_shape, a = _input(A, desc.transpose0)
    b_shape, b = _input(B, desc.transpose1)
    shape = (a_shape[0] * b_shape[0], a_shape[1] * b_shape[1])
    _check_output(C, mask, accum, op.ztype, shape, desc)
    if len(a.rows) * len(b.rows) > _MAX_PRODUCTS:
        raise OutOfMemory("too many elements to multiply")
    in_a = np.repeat(np.arange(len(a.rows)), len(b.rows))
    in_b = np.tile(np.arange(len(b.rows)), len(a.rows))
    values = _call(op, a.values[in_a], a.type, b.values[in_b], b.type, _at(a, in_a, b, in_b))
    t = sort(
        op.ztype,
        a.rows[in_a] * np.uint64(b_shape[0]) + b.rows[in_b],
        a.cols[in_a] * np.uint64(b_shape[1]) + b.cols[in_b],
        values,
    )
    _finish(C, mask, accum, t, desc)


def apply(C, mask, accum, op, A, desc):
    check_cast(A.type, op.xtype, "the input")
    shape, a = _input(A, desc.transpose0)
    _check_output(C, mask, accum, op.ztype, shape, desc)
    t = Entries(op.ztype, a.rows, a.cols, op(cast(a.values, a.type, op.xtype)))
    _finish(C, mask, accum, t, desc)


def apply_bind_first(C, mask, accum, op, scalar, A, desc):
    """``C(mask, accum) << op(scalar, A)``. A scalar is a pair of its type and an array of it."""
    _check_no_indices(op, "used in apply")
    _check_operands(op, scalar[0], A.type)
    # Unlike in the other functions, INP1 is the Matrix here
    shape, a = _input(A, desc.transpose1)
    _check_output(C, mask, accum, op.ztype, shape, desc)
    x = np.repeat(scalar[1], len(a.rows))
    t = Entries(op.ztype, a.rows, a.cols, _call(op, x, scalar[0], a.values, a.type))
    _finish(C, mask, accum, t, desc)


def apply_bind_second(C, mask, accum, op, A, scalar, desc):
    _check_no_indices(op, "used in apply")
    _check_operands(op, A.type, scalar[0])
    shape, a = _input(A, desc.transpose0)
    _check_output(C, mask, accum, op.ztype, shape, desc)
    y = np.repeat(scalar[1], len(a.rows))
    t = Entries(op.ztype, a.rows, a.cols, _call(op, a.values, a.type, y, scalar[0]))
    _finish(C, mask, accum, t, desc)


def _apply_index_op(op, a, scalar):
    if op.xtype is not None:
        check_cast(a.type, op.xtype, "the input")
    check_cast(scalar[0], op.ytype, "the scalar")
    x = a.values if op.xtype is None else cast(a.values, a.type, op.xtype)
    return op(x, a.rows, a.cols, cast(scalar[1], scalar[0], op.ytype))


def apply_index(C, mask, accum, op, A, scalar, desc):
    shape, a = _input(A, desc.transpose0)
    _check_output(C, mask, accum, op.ztype, shape, desc)
    t = Entries(op.ztype, a.rows, a.cols, _apply_index_op(op, a, scalar))
    _finish(C, mask, accum, t, desc)


def select(C, mask, accum, op, A, scalar, desc):
    shape, a = _input(A, desc.transpose0)
    check_cast(op.ztype, BOOL, "what the operator returns")
    _check_output(C, mask, accum, a.type, shape, desc)
    keep = cast(_apply_index_op(op, a, scalar), op.ztype, BOOL)
    _finish(C, mask, accum, a.take(keep), desc)


def reduce_rows(w, mask, accum, op, A, desc):
    """Reduce each row to an entry of a Vector. ``op`` is a Monoid, or a BinaryOp used as one."""
    op = _binary_op(op)
    check_one_type(op)
    check_cast(A.type, op.ztype, "the input")
    shape, a = _input(A, desc.transpose0)
    _check_output(w, mask, accum, op.ztype, (shape[0], 1), desc)
    t = _sum(op, a.rows, np.zeros_like(a.cols), cast(a.values, a.type, op.ztype))
    _finish(w, mask, accum, t, desc)


def reduce_all(monoid, A):
    """Reduce all values. Return an array with one value, or none if A is empty."""
    op = _binary_op(monoid)
    check_cast(A.type, op.ztype, "the input")
    values = cast(A.entries.values, A.type, op.ztype)
    return combine(op, values, np.zeros(len(values), np.int8))


def accumulate_scalar(accum, old, new, type_):
    """Return ``accum(old, new)`` as ``type_``, for pairs of a type and an array with one value."""
    if accum is None:
        return cast(new[1], new[0], type_)
    z = _call(accum, old[1], old[0], new[1], new[0])
    return cast(z, accum.ztype, type_)


def transpose_to(C, mask, accum, A, desc):
    shape, a = _input(A, not desc.transpose0)
    _check_output(C, mask, accum, a.type, shape, desc)
    _finish(C, mask, accum, a, desc)


def diag(v, k):
    n = v.nrows + abs(k)
    rv = Collection("Matrix", v.type, n, n)
    rows, _, values = v.entries[1:]
    rv.entries = Entries(v.type, rows + np.uint64(max(-k, 0)), rows + np.uint64(max(k, 0)), values)
    return rv


# Extract and assign


def _positions(indices, wanted):
    """Find the places ``p`` where ``wanted[p]`` is one of ``indices``.

    Return ``(which, places)``: the entry ``which[k]`` of ``indices`` goes to ``places[k]``. An
    index that ``wanted`` has twice goes to two places.
    """
    if wanted is ALL:
        return np.arange(len(indices)), indices
    order = np.argsort(wanted, kind="stable")
    in_order = wanted[order]
    starts = np.searchsorted(in_order, indices, side="left")
    counts = np.searchsorted(in_order, indices, side="right") - starts
    which = np.repeat(np.arange(len(indices)), counts)
    places = np.arange(counts.sum()) + np.repeat(starts - np.cumsum(counts) + counts, counts)
    return which, order[places].astype(np.uint64)


def _size(indices, size):
    return size if indices is ALL else len(indices)


def _extract(a, rows, cols):
    which, new_rows = _positions(a.rows, rows)
    a = a.take(which)._replace(rows=new_rows)
    which, new_cols = _positions(a.cols, cols)
    a = a.take(which)._replace(cols=new_cols)
    return sort(*a)


def extract(C, mask, accum, A, rows, cols, desc):
    a_shape, a = _input(A, desc.transpose0)
    shape = (_size(rows, a_shape[0]), _size(cols, a_shape[1]))
    _check_output(C, mask, accum, a.type, shape, desc)
    _check_indices(rows, a_shape[0])
    _check_indices(cols, a_shape[1])
    _finish(C, mask, accum, _extract(a, rows, cols), desc)


def extract_col(w, mask, accum, A, rows, col, desc):
    a_shape, a = _input(A, desc.transpose0)
    if not 0 <= col < a_shape[1]:
        raise InvalidIndex(f"column {col} is out of range for {a_shape[1]} columns")
    _check_output(w, mask, accum, a.type, (_size(rows, a_shape[0]), 1), desc)
    _check_indices(rows, a_shape[0])
    _finish(w, mask, accum, _extract(a, rows, np.array([col], np.uint64)), desc)


def _is_in(indices, wanted):
    return np.ones(len(indices), bool) if wanted is ALL else np.isin(indices, wanted)


def _assign(C, mask, accum, t, rows, cols, desc, is_outside=None):
    """Write t, whose indices are those of C, to the part of C that rows and cols select."""
    c = C.entries
    if accum is None:
        # Entries of C in that part go if t has none for them
        stay = ~(_is_in(c.rows, rows) & _is_in(c.cols, cols))
        z = concatenate(c.type, c.take(stay), t.to(c.type))
    else:
        z = _union(accum, c, t, c.type)
    if is_outside is not None:
        # Only a row or column of C takes part in this assign
        numbers = number((z.rows, z.cols), (c.rows[is_outside], c.cols[is_outside]))
        z = z.take(~np.isin(*numbers))
    _write(C, mask, z, desc, is_outside)


def _place(a, rows, cols):
    """Move the entries of a to the indices they have in the output of an assign."""
    new_rows = a.rows if rows is ALL else rows[a.rows.astype(np.int64)]
    new_cols = a.cols if cols is ALL else cols[a.cols.astype(np.int64)]
    t = sort(a.type, new_rows, new_cols, a.values)
    if rows is not ALL or cols is not ALL:
        # The C API leaves it open what an index that is given twice does. Here the last one wins
        is_last = np.ones(len(t.rows), bool)
        is_last[:-1] = (t.rows[1:] != t.rows[:-1]) | (t.cols[1:] != t.cols[:-1])
        t = t.take(is_last)
    return t


def assign(C, mask, accum, A, rows, cols, desc):
    """``C(mask, accum)[rows, cols] << A``, where the mask has the shape of C."""
    a_shape, a = _input(A, desc.transpose0)
    _check_output(C, mask, accum, a.type, None, desc)
    _check_shape(a_shape, (_size(rows, C.nrows), _size(cols, C.ncols)), "the input")
    _check_indices(rows, C.nrows)
    _check_indices(cols, C.ncols)
    _assign(C, mask, accum, _place(a, rows, cols), rows, cols, desc)


def assign_line(C, mask, accum, u, rows, cols, desc, *, is_row):
    """``C[i, cols] << u`` or ``C[rows, j] << u``: the mask is a Vector for that row or column.

    ``rows`` or ``cols`` is an array with the one index.
    """
    size = _size(cols, C.ncols) if is_row else _size(rows, C.nrows)
    _check_shape(u.shape, (size, 1), "the input")
    u = u.entries
    if is_row:
        u = u._replace(rows=u.cols, cols=u.rows)
    line, line_size = (rows, C.nrows) if is_row else (cols, C.ncols)
    if line[0] >= line_size:
        raise InvalidIndex(f"index {line[0]} is out of range for size {line_size}")
    if mask is not None:
        _check_shape(mask.shape, (C.ncols if is_row else C.nrows, 1), "the mask")
        full = Collection("Matrix", mask.type, C.nrows, C.ncols)
        m = mask.entries
        at = np.full(len(m.rows), line[0], np.uint64)
        full.entries = Entries(m.type, at if is_row else m.rows, m.rows if is_row else at, m.values)
        mask = full
    _check_output(C, mask, accum, u.type, None, desc)
    _check_indices(rows, C.nrows)
    _check_indices(cols, C.ncols)
    c = C.entries
    is_outside = (c.rows if is_row else c.cols) != line[0]
    _assign(C, mask, accum, _place(u, rows, cols), rows, cols, desc, is_outside)


def assign_scalar(C, mask, accum, scalar, rows, cols, desc):
    """Assign a scalar to each element that rows and cols select. An empty one removes them."""
    _check_output(C, mask, accum, scalar[0], None, desc)
    _check_indices(rows, C.nrows)
    _check_indices(cols, C.ncols)
    if len(scalar[1]) == 0:
        t = no_entries(scalar[0])
    else:
        if mask is not None and not desc.complement:
            # Only these elements matter, and C may be far too large to fill
            m = mask.entries
            if not desc.structure:
                m = m.take(cast(m.values, m.type, BOOL))
            m = m.take(_is_in(m.rows, rows) & _is_in(m.cols, cols))
            t_rows, t_cols = m.rows, m.cols
        else:
            t_rows = _distinct(rows, C.nrows)
            t_cols = _distinct(cols, C.ncols)
            if len(t_rows) * len(t_cols) > _MAX_ENTRIES:
                raise OutOfMemory("too many elements to fill")
            t_rows, t_cols = np.repeat(t_rows, len(t_cols)), np.tile(t_cols, len(t_rows))
        t = Entries(scalar[0], t_rows, t_cols, np.repeat(scalar[1], len(t_rows)))
    _assign(C, mask, accum, t, rows, cols, desc)


def _distinct(indices, size):
    if indices is not ALL:
        return np.unique(indices)
    if size > _MAX_ENTRIES:
        raise OutOfMemory("too many elements to fill")
    return np.arange(size, dtype=np.uint64)


# Elements, and conversions


def build(C, rows, cols, values, type_, dup):
    if C.nvals:
        raise OutputNotEmpty("the output already has entries")
    check_cast(type_, C.type if dup is None else dup.xtype, "the values")
    if dup is not None:
        check_one_type(dup)
        check_cast(dup.ztype, C.type, "what the operator returns")
    _check_indices(rows, C.nrows)
    _check_indices(cols, C.ncols)
    if dup is not None:
        t = _sum(dup, rows, cols, cast(values, type_, dup.xtype), in_order=True)
    else:
        t = sort(type_, rows, cols, values)
        if ((t.rows[1:] == t.rows[:-1]) & (t.cols[1:] == t.cols[:-1])).any():
            raise InvalidValue("an index is there twice, which needs an operator")
    C.entries = t.to(C.type)


def _check_element(C, row, col):
    if not (0 <= row < C.nrows and 0 <= col < C.ncols):
        raise InvalidIndex(f"index ({row}, {col}) is out of range for shape {C.shape}")


def get_element(A, row, col):
    """Return an array with the value, or an empty one if there is no entry."""
    _check_element(A, row, col)
    i = find(A.entries, row, col)
    return A.entries.values[0:0] if i is None else A.entries.values[i : i + 1]


def remove_element(C, row, col):
    _check_element(C, row, col)
    if (i := find(C.entries, row, col)) is not None:
        C.entries = C.entries.take(np.arange(C.nvals) != i)


def set_element(C, value, type_, row, col):
    check_cast(type_, C.type)
    remove_element(C, row, col)
    c = C.entries
    i = np.searchsorted(c.rows, np.uint64(row), side="left")
    i += np.searchsorted(
        c.cols[i : np.searchsorted(c.rows, np.uint64(row), side="right")], np.uint64(col)
    )
    C.entries = Entries(
        c.type,
        np.insert(c.rows, i, np.uint64(row)),
        np.insert(c.cols, i, np.uint64(col)),
        np.concatenate([c.values[:i], cast(value, type_, c.type), c.values[i:]]),
    )


def resize(C, nrows, ncols):
    c = C.entries
    C.entries = c.take((c.rows < nrows) & (c.cols < ncols))
    C.nrows, C.ncols = nrows, ncols


def clear(C):
    C.entries = no_entries(C.type)


def get_tuples(A, type_, space):
    """Return the rows, columns and values, given the space there is for them."""
    check_cast(A.type, type_)
    if space < A.nvals:
        raise InsufficientSpace(f"there is space for {space} entries of {A.nvals}")
    a = A.entries
    return a.rows, a.cols, cast(a.values, a.type, type_)


def import_compressed(type_, nrows, ncols, indptr, indices, values, *, is_by_row):
    """Make a Matrix from CSR or CSC arrays."""
    size, other = (nrows, ncols) if is_by_row else (ncols, nrows)
    if len(indptr) < size + 1:
        raise InvalidValue(f"{len(indptr)} index pointers are too few for size {size}")
    indptr = indptr[: size + 1].astype(np.int64)
    if indptr[0] != 0 or (np.diff(indptr) < 0).any():
        raise InvalidValue("the index pointers must start at 0 and may not decrease")
    if indptr[-1] > min(len(indices), len(values)):
        raise InvalidValue("there are fewer indices or values than entries")
    indices = indices[: indptr[-1]]
    values = values[: indptr[-1]]
    if len(indices) and indices.max() >= other:
        raise IndexOutOfBounds(f"index {indices.max()} is out of range for size {other}")
    counts = np.diff(indptr).astype(np.intp)  # np.repeat needs this on 32-bit platforms
    major = np.repeat(np.arange(size, dtype=np.uint64), counts)
    rv = Collection("Matrix", type_, nrows, ncols)
    rv.is_by_row = is_by_row
    rv.entries = sort(type_, *((major, indices) if is_by_row else (indices, major)), values)
    return rv


def export_compressed(A, type_, *, is_by_row):
    a = A.entries.to(type_) if is_by_row else transpose(A.entries.to(type_))
    size = A.nrows if is_by_row else A.ncols
    if size > _MAX_ENTRIES:
        raise OutOfMemory("too many rows or columns for this format")
    indptr = np.zeros(size + 1, np.uint64)
    np.add.at(indptr, a.rows.astype(np.int64) + 1, np.uint64(1))
    return np.cumsum(indptr, dtype=np.uint64), a.cols, a.values


def get_scalar(s):
    """Return ``(type, array)`` for a GrB_Scalar that must have a value."""
    if s.nvals == 0:
        raise EmptyObject("the scalar has no value")
    return s.type, s.entries.values

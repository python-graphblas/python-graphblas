"""How the reference backend stores a Matrix, Vector or Scalar, and what it does with entries.

All three are the same thing here: sorted coordinates and an array of values. A Vector is a Matrix
with one column, and a Scalar has one row too. So an operation is written once, for a Matrix.
"""

from typing import NamedTuple

import numpy as np

from .types import cast

_NO_INDICES = np.empty(0, np.uint64)


class Entries(NamedTuple):
    """The result of an operation: entries sorted by row and then column, each index pair once."""

    type: object
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray

    def to(self, type_):
        return Entries(type_, self.rows, self.cols, cast(self.values, self.type, type_))

    def take(self, which):
        return Entries(self.type, self.rows[which], self.cols[which], self.values[which])


def no_entries(type_):
    return Entries(type_, _NO_INDICES, _NO_INDICES, np.empty(0, type_.np_type))


class Collection:
    """A Matrix, Vector or Scalar. Operations replace ``entries``, and never change the arrays."""

    __slots__ = "kind", "nrows", "ncols", "entries", "is_by_row", "error"

    def __init__(self, kind, type_, nrows=1, ncols=1):
        self.kind = kind
        self.nrows = nrows
        self.ncols = ncols
        self.entries = no_entries(type_)
        self.is_by_row = True  # only a hint of the user, for GrB_STORAGE_ORIENTATION_HINT
        self.error = ""  # the text of the last error, for GrB_Matrix_error

    @property
    def type(self):
        return self.entries.type

    @property
    def shape(self):
        return self.nrows, self.ncols

    @property
    def nvals(self):
        return len(self.entries.rows)

    def dup(self):
        rv = Collection(self.kind, self.type, self.nrows, self.ncols)
        rv.entries = self.entries
        rv.is_by_row = self.is_by_row
        return rv


def sort(type_, rows, cols, values):
    """Return Entries from coordinates in any order. No index pair may be there twice."""
    order = np.lexsort((cols, rows))
    return Entries(type_, rows[order], cols[order], values[order])


def transpose(entries):
    return sort(entries.type, entries.cols, entries.rows, entries.values)


def number(*coordinates):
    """Give each index pair a number, the same for the same pair, in the order of row and column.

    ``coordinates`` are pairs of arrays (rows, cols). Row and column cannot simply be combined into
    one integer, since a Matrix may have 2**60 of each. So the rows and columns that occur are
    counted first.
    """
    sizes = [len(rows) for rows, _ in coordinates]
    _, rows = np.unique(np.concatenate([rows for rows, _ in coordinates]), return_inverse=True)
    cols, col = np.unique(np.concatenate([cols for _, cols in coordinates]), return_inverse=True)
    numbers = rows.astype(np.int64) * len(cols) + col
    return np.split(numbers, np.cumsum(sizes)[:-1])


def concatenate(type_, *parts):
    """Combine Entries of one type that have no index pair in common."""
    return sort(
        type_,
        np.concatenate([part.rows for part in parts]),
        np.concatenate([part.cols for part in parts]),
        np.concatenate([part.values for part in parts]),
    )


def find(entries, row, col):
    """Return the position of an entry, or None if there is none."""
    start, stop = np.searchsorted(entries.rows, np.array([row, row + 1], np.uint64))
    i = start + np.searchsorted(entries.cols[start:stop], np.uint64(col))
    return int(i) if i < stop and entries.cols[i] == col else None


def combine(op, values, groups, *, in_order=False):
    """Reduce the values of each group with ``op``, a BinaryOp whose three types are the same.

    ``groups`` gives the group of each value, and is sorted. Neighbors are combined first, then the
    results of that, and so on, which needs few calls of ``op``. This gives any associative operator
    its operands in the right order. With ``in_order``, combine from left to right instead, for an
    operator that is not associative.
    """
    if len(values) == 0:
        return values
    is_first = np.concatenate([[True], groups[1:] != groups[:-1]])
    starts = np.flatnonzero(is_first)
    if in_order:
        counts = np.diff(np.append(starts, len(values)))
        rv = values[starts]
        for k in range(1, counts.max()):
            has = np.flatnonzero(counts > k)
            rv[has] = op(rv[has], values[starts[has] + k])
        return rv
    values = values.copy()
    while len(starts) < len(values):
        position = np.arange(len(values)) - np.repeat(
            starts, np.diff(np.append(starts, len(values)))
        )
        is_right = position % 2 == 1
        right = np.flatnonzero(is_right)
        values[right - 1] = op(values[right - 1], values[right])
        values = values[~is_right]
        is_first = is_first[~is_right]
        starts = np.flatnonzero(is_first)
    return values

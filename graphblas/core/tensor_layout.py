"""How a Tensor's axes map to the rows and columns of its stored Matrix.

Private: used by ``graphblas.core.tensor``. These functions work on a Matrix, a shape and a
``Layout``, and return a new Matrix or the one given. They never change the one given.
"""

import math
from typing import NamedTuple

import numpy as np

from .. import backend
from .matrix import Matrix

_MAX_DIM = 2**60  # GrB_INDEX_MAX + 1, the largest Matrix dimension


class Layout(NamedTuple):
    """The axes that the rows and the columns of the stored Matrix hold, each in C order.

    With ``Layout((0, 2), (1,))`` and shape ``(2, 3, 4)``, the entry at ``(i, j, k)`` is at row
    ``i * 4 + k`` and column ``j``.
    """

    rows: tuple
    cols: tuple

    def __str__(self):
        return f"({','.join(map(str, self.rows))}|{','.join(map(str, self.cols))})"


def size(shape, axes):
    return math.prod(shape[a] for a in axes)


def fits(shape, *groups):
    return all(size(shape, axes) <= _MAX_DIM for axes in groups)


def default_layout(shape):
    """The axes in order, split where the larger of the two groups is smallest.

    If two splits are equal, as for a cube, the columns get fewer axes. Then an operation over the
    last axis, which is the most common one, need not move the entries.
    """
    axes = tuple(range(len(shape)))
    splits = range(len(shape) - 1, 0, -1) if len(shape) > 1 else [0]
    k = min(splits, key=lambda k: max(size(shape, axes[:k]), size(shape, axes[k:])))
    if not fits(shape, axes[:k], axes[k:]):
        raise ValueError(
            f"A Tensor of shape {shape} is too large: a Matrix that holds it would have a "
            "dimension larger than 2**60"
        )
    return Layout(axes[:k], axes[k:])


def ravel(coords, shape, axes, nvals):
    """The C-order index over ``axes`` of each entry, from its coordinate along every axis."""
    index = np.zeros(nvals, np.int64)
    for a in axes:
        index = index * shape[a] + coords[a]
    return index


def unravel(M, shape, layout):
    """``(coords, values)`` of the entries: one int64 array per axis, and the values.

    The entries are in the order of their rows, then of their columns.
    """
    rows, cols, values = M.to_coo()
    if backend == "suitesparse" and M.ss.orientation == "columnwise":
        order = np.lexsort((cols, rows))
        rows, cols, values = rows[order], cols[order], values[order]
    coords = [None] * len(shape)
    for index, axes in zip((rows, cols), layout, strict=True):
        index = index.astype(np.int64)
        for a in reversed(axes):
            index, coords[a] = np.divmod(index, shape[a])
    return coords, values


def from_coords(coords, values, dtype, shape, layout, nvals, dup_op=None):
    """The Matrix in ``layout`` of the entries at ``coords``."""
    return Matrix.from_coo(
        ravel(coords, shape, layout.rows, nvals),
        ravel(coords, shape, layout.cols, nvals),
        values,
        dtype,
        nrows=size(shape, layout.rows),
        ncols=size(shape, layout.cols),
        dup_op=dup_op,
    )

"""How a Tensor's axes map to the rows and columns of its stored Matrix.

Private: used by ``graphblas.core.tensor``. These functions work on a Matrix, a shape and a
``Layout``, and return a new Matrix or the one given. They never change the one given.
"""

import math
from itertools import groupby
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


def _reshape(M, nrows, ncols):
    """The entries of ``M`` in the same C order, in a Matrix of another shape."""
    if M.shape == (nrows, ncols):
        return M
    if M.ss.orientation == "columnwise":
        # Before 10.5.2, SuiteSparse:GraphBLAS fails to reshape a large Matrix that is stored in
        # the other order, or gives wrong values.
        M = M.dup()
        M.ss.config["format"] = "by_row"
    return M.ss.reshape(nrows, ncols)


def move(M, shape, layout, rows, cols):
    """``(M, layout)`` with the axes ``rows`` in the rows and ``cols`` in the columns.

    A tuple of axes must be in that order. The order of the axes in a set does not matter, and
    ``move`` uses one that costs least. An axis may be in both groups, as in ``contract``: then
    an entry at ``i`` along this axis is at ``i`` in the rows and in the columns.

    There are two ways to move the entries:

    - Rotate the order of the axes. ``(0|1,2)`` becomes ``(1|2,0)`` by a transpose to
      ``(1,2|0)`` and a reshape. A reshape may also come before the transpose. One transpose
      is enough for any rotation of any number of axes.
    - Build a new Matrix from the coordinates, for any other order. The vanilla backend cannot
      reshape, and SuiteSparse:GraphBLAS cannot reshape a Matrix with 2**60 positions or more.
      Then ``move`` builds a new Matrix unless a transpose alone is enough.
    """
    if not fits(shape, rows, cols):
        raise ValueError(
            f"A Tensor of shape {shape} cannot be stored as {Layout(tuple(rows), tuple(cols))}: "
            "a dimension of its Matrix would be larger than 2**60"
        )
    # Axes of size 1 can be anywhere, since they do not change the stored Matrix
    old = [tuple(a for a in axes if shape[a] != 1) for axes in layout]
    new = [type(axes)(a for a in axes if shape[a] != 1) for axes in (rows, cols)]
    order = old[0] + old[1]
    # A Tensor with an axis of size 0 has no entries, so building a new Matrix costs nothing
    can_reshape = backend == "suitesparse" and 0 < size(shape, order) < 2**60
    best = None
    for k in range(max(len(order), 1)):
        rotated = order[k:] + order[:k]
        groups = rotated[: len(new[0])], rotated[len(new[0]) :]
        if any(type(want)(got) != want for got, want in zip(groups, new, strict=True)):
            continue
        if k == 0:
            n_reshapes = int(len(old[0]) != len(new[0]))
        else:
            n_reshapes = (k != len(old[0])) + (len(order) - k != len(new[0]))
        if n_reshapes and not can_reshape:
            continue
        if best is None or (k > 0, n_reshapes) < best[0]:
            best = (k > 0, n_reshapes), k, groups
    if best is None:
        # Keep the order of the axes where it is free, so that the entries stay in order if they can
        groups = [
            axes if type(axes) is tuple else tuple(a for a in order if a in axes) for axes in new
        ]
        coords, values = unravel(M, shape, layout)
        M = from_coords(coords, values, M.dtype, shape, Layout(*groups), len(values))
    else:
        _, k, groups = best
        if k:
            M = _reshape(M, size(shape, order[:k]), size(shape, order[k:])).T.new()
        M = _reshape(M, size(shape, groups[0]), size(shape, groups[1]))
    groups = [
        want if type(want) is tuple else got + tuple(a for a in want if shape[a] == 1)
        for got, want in zip(groups, (rows, cols), strict=True)
    ]
    return M, Layout(*groups)


def c_order(M, shape, layout):
    """``(M, layout)`` with the axes in order."""
    if layout.rows + layout.cols == tuple(range(len(shape))):
        return M, layout
    return move(M, shape, layout, *default_layout(shape))


def reshape_layouts(shape, layout, new_shape):
    """The layouts of ``shape`` and of ``new_shape`` that one stored Matrix can have.

    Both have their axes in order, split at a place where the leading axes of both shapes have
    the same size. If ``layout`` is split at such a place, no entry has to move.
    """
    sizes, new_sizes = (
        {math.prod(shape[:n]): n for n in range(len(shape) + 1)} for shape in (shape, new_shape)
    )
    # {size of the rows: (number of old axes, number of new axes)}
    splits = {x: (n, new_sizes[x]) for x, n in sizes.items() if x in new_sizes}
    total = math.prod(shape)
    nrows = size(shape, layout.rows)
    order = [a for a in layout.rows + layout.cols if shape[a] != 1]
    if nrows not in splits or order != sorted(order):
        nrows = min(splits, key=lambda x: max(x, total // x))
    n, new_n = splits[nrows]
    axes, new_axes = tuple(range(len(shape))), tuple(range(len(new_shape)))
    return Layout(axes[:n], axes[n:]), Layout(new_axes[:new_n], new_axes[new_n:])


def renumber(layout, axes):
    """The layout in which the axis ``axes[i]`` has number ``i``."""
    new = {a: i for i, a in enumerate(axes)}
    return Layout(*(tuple(new[a] for a in group) for group in layout))


def reduce(M, shape, layout, axes, op, opts, *, by_position=False):
    """``(M, layout)`` of the Tensor reduced over ``axes`` with a monoid or an aggregator.

    ``by_position`` says that the result depends on the order of the entries, as for
    ``agg.first`` and ``agg.argmin``. They must then be in C order along ``axes``.
    """
    order = layout.rows + layout.cols
    kept = {a for a in order if a not in axes}
    if by_position:
        axes = tuple(sorted(axes))
    elif not kept:
        result = Matrix(op.return_type, 1, 1)
        result[0, 0] = M.reduce_scalar(op).new(**opts)
        return result, Layout((), ())
    else:
        axes = set(axes)
        long = [a for a in order if shape[a] != 1]
        runs = [tuple(run) for reduced, run in groupby(long, axes.__contains__) if reduced]
        if not fits(shape, axes):
            runs = [(a,) for a in long if a in axes]
        if len(runs) > 1 and op.opclass == "Monoid":
            # A monoid can reduce in steps. ``move`` can bring any run of neighboring axes to
            # the columns without a new build. The runs at the ends cost least, so they go first.
            first = min(runs, key=lambda run: run[0] != long[0] and run[-1] != long[-1])
            if fits(shape, set(order).difference(first)):
                M, layout = reduce(M, shape, layout, first, op, opts)
                return reduce(M, shape, layout, axes.difference(first), op, opts)
        if len(runs) == 1 and runs[0][0] == long[0] and fits(shape, kept):
            M, layout = move(M, shape, layout, axes, kept)
            result = M.reduce_columnwise(op).new(**opts)
            return result._as_matrix().dup(), Layout(layout.cols, ())
    M, layout = move(M, shape, layout, kept, axes)
    result = M.reduce_rowwise(op).new(**opts)
    return result._as_matrix().dup(), Layout(layout.rows, ())


def contract(A, a_layout, B, b_layout, shape, output, op):
    """``(expr, layout)`` of the product of two Tensors with a semiring.

    The operands share one numbering of axes, and ``shape`` has the size of each axis. An axis of
    both operands that is not in ``output`` is summed. The result has every other axis, also
    those of one operand that are not in ``output``.
    """
    a_axes, b_axes = set(a_layout.rows + a_layout.cols), set(b_layout.rows + b_layout.cols)
    shared, a_only, b_only = a_axes & b_axes, a_axes - b_axes, b_axes - a_axes
    if not a_only and not b_only:
        B, _ = move(B, shape, b_layout, *a_layout)
        return A.ewise_mult(B, op.binaryop), a_layout
    # One Matrix product. A shared axis that stays in the output is a batch axis: it is among
    # the summed axes, so that entries meet only at the same index, and once more on the other
    # side of one operand, so that it is in the result. That operand is built again, in the axis
    # order of the other. It is the one with fewer entries. But if only one operand can stay as it
    # is, the other one is built again, so that one build is enough.
    batch = shared & output
    a_first = A.nvals >= B.nvals
    if batch:
        # An operand can stay as it is, or needs only a reshape, if the axes of its rows come first
        a_order, b_order = a_layout.rows + a_layout.cols, b_layout.rows + b_layout.cols
        a_stays = set(a_order[: len(a_only)]) == a_only and fits(shape, b_only | batch)
        b_stays = set(b_order[: len(shared)]) == shared and fits(shape, a_only | batch)
        if a_stays != b_stays:
            a_first = a_stays
    if a_first:
        A, a_layout = move(A, shape, a_layout, a_only, shared)
        B, b_layout = move(B, shape, b_layout, a_layout.cols, b_only | batch)
    else:
        B, b_layout = move(B, shape, b_layout, shared, b_only)
        A, a_layout = move(A, shape, a_layout, a_only | batch, b_layout.rows)
    return A.mxm(B, op), Layout(a_layout.rows, b_layout.cols)

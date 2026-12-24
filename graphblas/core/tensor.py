"""The ``Tensor``: a sparse array with any number of dimensions.

A Tensor is a Matrix, a shape, and a ``Layout`` that says which axes the rows and the columns of
the Matrix hold (see ``tensor_layout``).

A Tensor never changes its stored Matrix: an update computes a new Matrix and puts it in the
place of the old one. So Tensors can share a Matrix without copying it, as ``T`` and ``T.T`` do,
and several threads can read one Tensor.
"""

import itertools
import math
import operator
from html import escape

import numpy as np

from .. import monoid
from ..dtypes import FP64, lookup_dtype
from ..exceptions import DimensionMismatch, IndexOutOfBound
from . import automethods
from . import tensor_layout as tl
from .base import BaseExpression, BaseType, _literal_store_dtype
from .expr import Updater
from .mask import StructuralMask, ValueMask, _check_mask
from .matrix import Matrix, TransposedMatrix
from .operator.indexbinary import _BoundIndexBinaryOp
from .scalar import Scalar
from .tensor_layout import Layout
from .utils import _output_types
from .vector import Vector


def _as_shape(shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    try:
        shape = tuple(operator.index(n) for n in shape)
    except TypeError:
        raise TypeError(f"shape must be ints or a tuple of ints; got {shape!r}") from None
    if any(n < 0 for n in shape):
        raise ValueError(f"shape may not have negative sizes; got {shape}")
    return shape


def _normalize_axes(axes, ndim):
    """The axes, an int or a tuple of ints that may be negative, as a tuple."""
    axes = axes if isinstance(axes, (tuple, list)) else (axes,)
    try:
        rv = tuple(operator.index(a) for a in axes)
    except TypeError:
        raise TypeError(f"an axis must be an int; got {axes}") from None
    if any(not -ndim <= a < ndim for a in rv):
        raise ValueError(f"an axis of {axes} is out of bounds for {ndim} axes")
    rv = tuple(a % ndim for a in rv)
    if len(set(rv)) != len(rv):
        raise ValueError(f"repeated axis in {axes}")
    return rv


# Aggregators whose result depends on the order of the entries, and is an index or a value
_INDEX_AGGS = {"argmin", "argmax", "first_index", "last_index"}
_ORDERED_AGGS = {"first", "last"}


class Tensor(BaseType):
    """A sparse array with any number of dimensions. EXPERIMENTAL: it may change at any time.

    See :ref:`the user guide <tensor>`.

    Parameters
    ----------
    dtype : DataType, default FP64
        Data type of the elements.
    *shape : int, or one tuple of ints
        ``Tensor(FP64, 3, 4, 5)`` or ``Tensor(FP64, (3, 4, 5))``.
    name : str, optional
        Name to give the Tensor.
    """

    __slots__ = "_M", "_layout", "_shape"
    _name_counter = itertools.count()

    def __new__(cls, dtype=FP64, *shape, name=None):
        shape = _as_shape(shape)
        layout = tl.default_layout(shape)
        M = Matrix(dtype, tl.size(shape, layout.rows), tl.size(shape, layout.cols))
        return cls._from_matrix(M, shape, layout, name=name)

    @classmethod
    def _from_matrix(cls, M, shape, layout, *, name=None):
        """A Tensor stored in ``M``, which no one may change from now on."""
        self = object.__new__(cls)
        self.dtype = M.dtype
        self.name = f"T_{next(Tensor._name_counter)}" if name is None else name
        self._M = M
        self._shape = shape
        self._layout = layout
        return self

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        """The number of positions, as for a numpy array. ``nvals`` counts the entries."""
        return math.prod(self._shape)

    @property
    def nvals(self):
        return self._M.nvals

    @property
    def layout(self):
        """Which axes the rows and the columns of the stored Matrix hold."""
        return self._layout

    def __repr__(self, mask=None):
        nvals = self._M.nvals
        name = self.name if mask is None else mask.name
        lines = [f'gb.Tensor  "{name}"  nvals {nvals}  shape {self._shape}  dtype {self.dtype}']
        if nvals <= 10:
            coords, values = self.to_coo()
            coords = zip(*(c.tolist() for c in coords), strict=True) if coords else [()]
            lines += [f"  {i}: {x}" for i, x in zip(coords, values, strict=False)]
        return "\n".join(lines)

    def _repr_html_(self, mask=None):
        return f"<pre>{escape(self.__repr__(mask))}</pre>"

    def __reduce__(self):
        return _unpickle, (self._M, self._shape, tuple(self._layout), self.name)

    def __eq__(self, other):
        raise TypeError("A Tensor does not support `==`; perhaps use `isequal`")

    __hash__ = None

    def dup(self, dtype=None, *, name=None):
        """Return a copy, optionally with another dtype."""
        M = self._M
        if dtype is not None and lookup_dtype(dtype) != self.dtype:
            M = M.dup(dtype)
        return Tensor._from_matrix(M, self._shape, self._layout, name=name)

    def wait(self, how="materialize"):
        """Finish the work that GraphBLAS deferred, as ``Matrix.wait`` does."""
        self._M.wait(how)
        return self

    def clear(self):
        """Remove all entries."""
        self._M = Matrix(self.dtype, *self._M.shape)

    # Updates: T << expr, T(mask, accum, replace) << expr
    def __call__(self, *args, **kwargs):
        updater = super().__call__(*args, **kwargs)
        return TensorUpdater(self, opts=updater.opts, **updater.kwargs)

    def _update(self, expr, mask=None, accum=None, replace=False, input_mask=None, *, opts):
        if input_mask is not None:
            raise TypeError("`input_mask` argument may only be used for extract")
        if accum is not None:
            _check_not_positional(accum)
        if type(expr) in {Matrix, TransposedMatrix, Vector}:
            expr = _as_tensor(expr, "update")
        shape, layout = self._shape, self._layout
        if type(expr) in {Tensor, TensorExpression} and expr._shape != shape:
            raise DimensionMismatch(f"cannot store shape {expr._shape} in a Tensor of {shape}")
        if type(expr) is Tensor:
            M, layout = expr._M, expr._layout
        elif type(expr) is TensorExpression:
            M, layout = expr._compute(opts)
        else:
            try:
                M = Scalar.from_value(expr, _literal_store_dtype(self.dtype, expr), name="")
            except TypeError:
                raise TypeError(
                    f"cannot store {type(expr)} in a Tensor; it needs a Tensor, a "
                    "TensorExpression, a Matrix, a Vector or a scalar"
                ) from None
        # Give the old entries and the mask the layout of the result. The Matrix does the rest.
        if accum is None and (mask is None or replace):
            C = Matrix(self.dtype, tl.size(shape, layout.rows), tl.size(shape, layout.cols))
        else:
            C, _ = tl.move(self._M, shape, self._layout, *layout)
            if mask is None and type(M) is Matrix and M.dtype == self.dtype:
                # The old entries are copied in any case. One elementwise add does both, but its
                # result has the dtype that the operator returns.
                added = C.ewise_add(M, accum)
                if added.dtype == self.dtype:
                    self._M, self._layout = added.new(**opts), layout
                    return
            C = C.dup() if C is self._M else C
        if mask is not None:
            mask = _mask_in_layout(mask, shape, layout)
        C(mask=mask, accum=accum, replace=replace, **opts) << M
        self._M, self._layout = C, layout

    @property
    def S(self):
        """The mask of the positions that have an entry. ``~T.S`` is the other positions."""
        return StructuralMask(self)

    @property
    def V(self):
        """The mask of the entries that are true, or not 0."""
        return ValueMask(self)

    # Conversions
    @classmethod
    def from_coo(cls, indices, values=1.0, dtype=None, *, shape=None, dup_op=None, name=None):
        """Create a Tensor from coordinates and values.

        Parameters
        ----------
        indices : sequence of integer arrays, or an (ndim, nvals) integer array
            The coordinates along each axis, as ``np.nonzero`` returns them.
        values : array or scalar, default 1.0
            A scalar is the value of every entry.
        dtype : DataType, optional
            If not provided, the values are inspected to choose a dtype.
        shape : tuple of ints, optional
            If not provided, it is computed from the largest coordinate along each axis.
        dup_op : BinaryOp, optional
            Combines the values given for the same coordinates. Without it, they raise, unless
            ``values`` is a scalar, which is then kept once.
        name : str, optional
            Name to give the Tensor.
        """
        coords = [np.asarray(x) for x in indices]
        if any(x.ndim != 1 for x in coords):
            raise ValueError("indices must be a sequence of 1-d arrays, one for each axis")
        if any(x.size and x.dtype.kind not in "iu" for x in coords):
            raise TypeError("indices must be integers")
        nvals = coords[0].size if coords else 1 if np.ndim(values) == 0 else len(values)
        if any(x.size != nvals for x in coords):
            raise ValueError("the arrays in indices must have the same length")
        if shape is None:
            if nvals == 0:
                raise ValueError("No indices provided. Unable to infer shape.")
            shape = [int(x.max()) + 1 for x in coords]
        shape = _as_shape((tuple(shape),))
        if len(shape) != len(coords):
            raise ValueError(f"shape {shape} has {len(shape)} axes, but indices {len(coords)}")
        for axis, (x, n) in enumerate(zip(coords, shape, strict=True)):
            if nvals and (x.min() < 0 or x.max() >= n):
                raise IndexOutOfBound(f"an index along axis {axis} is not in [0, {n})")
        coords = [x.astype(np.int64, copy=False) for x in coords]
        layout = tl.default_layout(shape)
        M = tl.from_coords(coords, values, dtype, shape, layout, nvals, dup_op=dup_op)
        return cls._from_matrix(M, shape, layout, name=name)

    def to_coo(self, dtype=None, *, sort=True):
        """Return ``(indices, values)``: a tuple with one int64 array for each axis, and an array.

        The entries are in C order of their indices, unless ``sort=False``.
        """
        T = self if dtype is None else self.dup(dtype)
        try:
            M, layout = tl.c_order(T._M, T._shape, T._layout) if sort else (T._M, T._layout)
        except ValueError:  # no Matrix is large enough to hold the axes in order
            coords, values = tl.unravel(T._M, T._shape, T._layout)
            order = np.lexsort(coords[::-1])
            return tuple(x[order] for x in coords), values[order]
        coords, values = tl.unravel(M, T._shape, layout)
        return tuple(coords), values

    @classmethod
    def from_dense(cls, values, missing_value=None, *, dtype=None, name=None):
        """Create a Tensor from a numpy array or nested lists.

        Values equal to ``missing_value``, if it is given, do not become entries.
        """
        values = np.asarray(values)
        # A dtype such as "INT64[3]" takes the last axes of the values, as for a Matrix
        element = () if dtype is None else lookup_dtype(dtype).np_type.shape
        shape = values.shape[: values.ndim - len(element)]
        layout = tl.default_layout(shape)
        nrows, ncols = tl.size(shape, layout.rows), tl.size(shape, layout.cols)
        values = values.reshape(nrows, ncols, *values.shape[len(shape) :])
        M = Matrix.from_dense(values, missing_value, dtype=dtype)
        return cls._from_matrix(M, shape, layout, name=name)

    def to_dense(self, fill_value=None, dtype=None):
        """Return a numpy array, with ``fill_value`` where there is no entry.

        It raises if an entry is missing and there is no ``fill_value``.
        """
        M, _ = tl.c_order(self._M, self._shape, self._layout)
        values = M.to_dense(fill_value, dtype)
        return values.reshape(self._shape + values.shape[2:])

    @classmethod
    def from_matrix(cls, A, *, name=None):
        """Create a 2-d Tensor from a Matrix."""
        if type(A) not in {Matrix, TransposedMatrix}:
            raise TypeError(f"from_matrix needs a Matrix; got {type(A)}")
        return cls._from_matrix(A.dup(), A.shape, Layout((0,), (1,)), name=name)

    def to_matrix(self, rows=None):
        """Return a Matrix. A Tensor that is not 2-d needs ``rows``.

        Parameters
        ----------
        rows : tuple of ints, optional
            The axes that become the rows, in C order. The other axes become the columns, in
            order. So ``T.to_matrix(rows=(0, 1))`` of a Tensor of shape (2, 3, 4) has shape
            (6, 4), and its row ``i * 3 + j`` has the entries ``T[i, j, :]``.
        """
        if rows is None and self.ndim != 2:
            raise ValueError(f"rows is needed for a Tensor of shape {self._shape}")
        rows = _normalize_axes((0,) if rows is None else rows, self.ndim)
        cols = tuple(a for a in range(self.ndim) if a not in rows)
        return tl.move(self._M, self._shape, self._layout, rows, cols)[0].dup()

    @classmethod
    def from_vector(cls, v, *, name=None):
        """Create a 1-d Tensor from a Vector."""
        if type(v) is not Vector:
            raise TypeError(f"from_vector needs a Vector; got {type(v)}")
        return cls._from_matrix(v._as_matrix().T.new(), v.shape, Layout((), (0,)), name=name)

    def to_vector(self):
        """Return a 1-d Tensor as a Vector."""
        if self.ndim != 1:
            raise ValueError(f"to_vector needs a 1-d Tensor; this one has shape {self._shape}")
        return self._M[0, :].new() if self._layout.cols else self._M[:, 0].new()

    @classmethod
    def from_scalar(cls, value, dtype=None, *, name=None):
        """Create a 0-d Tensor from a value or a Scalar."""
        s = Scalar.from_value(value, dtype) if type(value) is not Scalar else value.dup(dtype)
        M = Matrix(s.dtype, 1, 1)
        M[0, 0] = s
        return cls._from_matrix(M, (), Layout((), ()), name=name)

    def to_scalar(self):
        """Return a 0-d Tensor as a Scalar."""
        if self.ndim != 0:
            raise ValueError(f"to_scalar needs a 0-d Tensor; this one has shape {self._shape}")
        return self._M[0, 0].new()

    # Reductions
    def reduce(self, op=monoid.plus, axis=None, *, keepdims=False):
        """Reduce over some of the axes, as ``Matrix.reduce_rowwise`` does over the columns.

        The result has no entry where there was none to reduce.

        Parameters
        ----------
        op : Monoid or Aggregator, default monoid.plus
            ``agg.argmin``, ``agg.argmax``, ``agg.first_index`` and ``agg.last_index`` return an
            index along one axis, so they need one ``axis``.
        axis : int or tuple of ints, optional
            The axes to reduce over. The default is all of them.
        keepdims : bool, default False
            Whether to keep the reduced axes, with size 1.
        """
        axes = _normalize_axes(tuple(range(self.ndim)) if axis is None else axis, self.ndim)
        expr = self._M.reduce_rowwise(op)  # checks the operator and types it
        op, dtype = expr.op, expr.dtype
        name = op.name if op.opclass == "Aggregator" else None
        if name in _INDEX_AGGS and len(axes) != 1:
            raise ValueError(f"agg.{name} returns an index along one axis; got axis={axis}")
        kept = [a for a in range(self.ndim) if a not in axes]
        by_position = name in _INDEX_AGGS or name in _ORDERED_AGGS
        # agg.sum and others are only a monoid, and a monoid can reduce in steps
        simple = name is not None and op.parent._monoid is not None
        reducer = op.parent._monoid[op.type] if simple else op

        def compute(opts):
            M, layout = tl.reduce(
                self._M, self._shape, self._layout, axes, reducer, opts, by_position=by_position
            )
            if keepdims:
                return M, Layout(layout.rows, axes)
            return M, tl.renumber(layout, kept)

        shape = [1 if a in axes else n for a, n in enumerate(self._shape)]
        if not keepdims:
            shape = [shape[a] for a in kept]
        return TensorExpression(
            "reduce", compute, [self], dtype=dtype, shape=tuple(shape), op=op,
            expr_repr=f"{{0.name}}.reduce({{op}}, axis={axis})",
        )  # fmt: skip

    # Comparisons
    def isequal(self, other, *, check_dtype=False):
        """Whether ``other`` has the same shape and the same entries, as ``Matrix.isequal``."""
        return self._compare("isequal", other, check_dtype=check_dtype)

    def isclose(self, other, *, rel_tol=1e-7, abs_tol=0.0, check_dtype=False):
        """Whether ``other`` has the same shape and close entries, as ``Matrix.isclose``."""
        return self._compare(
            "isclose", other, rel_tol=rel_tol, abs_tol=abs_tol, check_dtype=check_dtype
        )

    def _compare(self, method, other, **kwargs):
        other = _as_tensor(other, method)
        if self._shape != other._shape:
            return False
        M, _ = tl.move(other._M, self._shape, other._layout, *self._layout)
        return getattr(self._M, method)(M, **kwargs)

    # Shape. The result shares the stored Matrix, except where the entries have to move.
    def permute_dims(self, axes):
        """Reorder the axes: axis ``i`` of the result is axis ``axes[i]`` of this Tensor."""
        axes = _normalize_axes(axes, self.ndim)
        if len(axes) != self.ndim:
            raise ValueError(f"axes must name each of the {self.ndim} axes once; got {axes}")
        return self._renumbered(tuple(self._shape[a] for a in axes), axes)

    def _renumbered(self, shape, axes):
        """A view whose axis ``i`` is axis ``axes[i]`` of this Tensor, or has size 1 if None."""
        new = {a: i for i, a in enumerate(axes)}
        rows, cols = ([new[a] for a in group if a in new] for group in self._layout)
        cols += [i for i, a in enumerate(axes) if a is None]
        return Tensor._from_matrix(self._M, shape, Layout(tuple(rows), tuple(cols)))

    @property
    def T(self):
        """The Tensor with its axes in reverse order, as numpy's ``T``."""
        return self.permute_dims(tuple(reversed(range(self.ndim))))

    @property
    def mT(self):
        """The Tensor with its last two axes swapped: the transpose of each matrix in a stack."""
        if self.ndim < 2:
            raise ValueError(f"mT needs a Tensor with at least 2 axes; got shape {self._shape}")
        *axes, i, j = range(self.ndim)
        return self.permute_dims((*axes, j, i))

    def expand_dims(self, axis=0):
        """Insert axes of size 1 at the positions ``axis``, an int or a tuple, of the result."""
        n = self.ndim + (len(axis) if isinstance(axis, (tuple, list)) else 1)
        new = _normalize_axes(axis, n)
        old = iter(range(self.ndim))
        axes = [None if i in new else next(old) for i in range(n)]
        return self._renumbered(tuple(1 if a is None else self._shape[a] for a in axes), axes)

    def squeeze(self, axis=None):
        """Remove the axes ``axis``, an int or a tuple, or all axes of size 1."""
        if axis is None:
            axis = tuple(a for a, n in enumerate(self._shape) if n == 1)
        drop = _normalize_axes(axis, self.ndim)
        if any(self._shape[a] != 1 for a in drop):
            raise ValueError(f"cannot squeeze an axis of size other than 1 of {self._shape}")
        axes = [a for a in range(self.ndim) if a not in drop]
        return self._renumbered(tuple(self._shape[a] for a in axes), axes)

    def reshape(self, *shape):
        """The same entries in a new shape, in C order, as numpy's ``reshape``.

        One size may be -1: ``T.reshape(6, -1)``.
        """
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if (n_unknown := shape.count(-1)) > 1:
            raise ValueError("only one size may be -1")
        if n_unknown:
            known = math.prod(n for n in shape if n != -1)
            unknown = self.size // known if known else 0
            shape = tuple(unknown if n == -1 else n for n in shape)
        shape = _as_shape((shape,))
        if math.prod(shape) != self.size or (n_unknown and not known):
            raise ValueError(f"cannot reshape a Tensor of size {self.size} into shape {shape}")
        if self.size == 0:
            return Tensor(self.dtype, shape)
        layout, new_layout = tl.reshape_layouts(self._shape, self._layout, shape)
        M, _ = tl.move(self._M, self._shape, self._layout, *layout)
        return Tensor._from_matrix(M, shape, new_layout)

    def relayout(self, layout):
        """Return the Tensor stored in another layout.

        ``layout`` is a pair of tuples, the axes for the rows and the columns of the stored
        Matrix. Operations move the entries when they need another layout. In a loop, it can be
        faster to move them once, before the loop.
        """
        rows, cols = (tuple(axes) for axes in layout)
        if sorted(rows + cols) != list(range(self.ndim)):
            raise ValueError(f"layout must name each of the {self.ndim} axes once; got {layout}")
        M, layout = tl.move(self._M, self._shape, self._layout, rows, cols)
        return Tensor._from_matrix(M, self._shape, layout)


class TensorUpdater(Updater):
    __slots__ = ()

    def __getitem__(self, *args):
        raise TypeError("A Tensor does not support assignment to an index")

    __setitem__ = __delitem__ = __getitem__


class TensorExpression(BaseExpression):
    """A Tensor to compute, with ``.new()``.

    ``compute(opts)`` returns the result as a Matrix, or a MatrixExpression, and its layout.
    """

    __slots__ = "_compute", "_shape"
    output_type = Tensor
    shape = Tensor.shape
    ndim = Tensor.ndim
    size = Tensor.size
    __bool__ = Tensor.__bool__

    def __init__(self, method_name, compute, args, *, dtype, shape, op, expr_repr):
        super().__init__(method_name, None, args, op=op, dtype=dtype, expr_repr=expr_repr)
        self._compute = compute
        self._shape = shape

    def new(self, dtype=None, *, mask=None, name=None, **opts):
        """Compute the result as a new Tensor, only where ``mask`` allows if it is given."""
        if self._value is not None and dtype in {None, self.dtype} and mask is None:
            return self._value.dup(name=name)  # autocompute has computed it
        M, layout = self._compute(opts)
        dtype = self.dtype if dtype is None else lookup_dtype(dtype)
        if mask is not None:
            mask = _mask_in_layout(mask, self._shape, layout)
        if type(M) is not Matrix:
            M = M.new(dtype, mask=mask, **opts)
        elif mask is not None or M.dtype != dtype:
            M = M.dup(dtype, mask=mask, **opts)
        return Tensor._from_matrix(M, self._shape, layout, name=name)

    dup = new

    def _format_expr(self):
        return self.expr_repr.format(*self.args, method_name=self.method_name, op=self.op)

    def __repr__(self):
        return (
            f"gb.TensorExpression  shape {self._shape}  dtype {self.dtype}\n{self._format_expr()}"
        )

    # With autocompute, an expression has the attributes of its result
    _get_value = automethods._get_value

    def __getattr__(self, name):
        if name.startswith("__") or not hasattr(Tensor, name):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return self._get_value(name)


_output_types[Tensor] = Tensor
_output_types[TensorExpression] = Tensor


def _check_not_positional(op):
    if op.is_positional or isinstance(getattr(op, "binaryop", op), _BoundIndexBinaryOp):
        raise NotImplementedError(
            f"A Tensor does not support {op}: it would use row and column numbers of the stored "
            "Matrix, not indices of the Tensor"
        )


def _mask_in_layout(mask, shape, layout):
    """The mask of a Tensor as a mask for a Matrix that holds ``shape`` in ``layout``."""
    mask = _check_mask(mask)
    T = _as_tensor(mask.parent, "a mask")
    if T._shape != shape:
        raise DimensionMismatch(f"a mask of shape {T._shape} is not for a result of {shape}")
    M, _ = tl.move(T._M, shape, T._layout, *layout)
    return type(mask)(M)


def _unpickle(M, shape, layout, name):
    return Tensor._from_matrix(M, shape, Layout(*layout), name=name)


def _as_tensor(x, within):
    """The Tensor, or a Matrix, Vector or numpy array as a Tensor. A Matrix is copied."""
    if type(x) is Tensor:
        return x
    if type(x) is TensorExpression:
        return x._get_value()  # raises without autocompute
    if type(x) in {Matrix, TransposedMatrix}:
        return Tensor.from_matrix(x)
    if type(x) is Vector:
        return Tensor.from_vector(x)
    if isinstance(x, np.ndarray):
        return Tensor.from_dense(x)
    raise TypeError(f"{within} needs a Tensor, a Matrix, a Vector or an array; got {type(x)}")

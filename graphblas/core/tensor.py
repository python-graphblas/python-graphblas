"""Tensor: an n-dimensional sparse array on one SuiteSparse Matrix (experimental).

Semantics follow GraphBLAS for missing values (no fill value) and numpy / the Array API for
shapes and axes. Operations are lazy, as for Matrix: they return a ``TensorExpression``
that computes on ``.new()`` or ``T(mask, accum, replace) << expr``.

A Tensor stores its entries in one Matrix stored by row (``T.ss.matrix``) plus a ``Layout``:
which axes are raveled (C order) into the rows and which into the columns. ``permute_dims``,
``.T``, ``.mT``, ``expand_dims``, ``squeeze``, and a ``reshape`` that the layout represents
as it is, change only the layout, in O(1). The data moves inside an operation when that
operation needs it (``tensor_layout.relayout``).
Tensors that share a stored Matrix copy it before one of them is changed in place
(copy-on-write), so a Tensor never sees another's writes.

**THIS API IS EXPERIMENTAL AND MAY CHANGE.** It needs SuiteSparse:GraphBLAS 10 or later and
the suitesparse backend. The public names are ``gb.Tensor`` and ``gb.einsum``; the user
guide's "Tensors" page covers the model, the operations and the engines.

The operation families live in their own modules (tensor_shape, tensor_ewise, tensor_reduce,
tensor_contract, tensor_engines, tensor_einsum, tensor_index), which this module imports at
its end.

Timings in the comments of these modules were measured on an Apple M5 Pro (6 performance and
12 efficiency cores) with SuiteSparse:GraphBLAS 10.5.1, at 8 and 1 threads, written
"8 / 1". The data they name: u6 and u7 are uniform random 1000^3 tensors with 1e6 and 1e7
entries; skew is uniform (100000, 1000, 10) with 1e7; hyper is uniform (2^19)^3 with 1e6;
Zipf is 100000^3 with 1e7 entries whose coordinates are Zipf-distributed (a = 1.5); NELL-2
(77M entries), Uber (3.3M), NIPS (3.1M) and Enron (54M) are FROSTT tensors (frostt.io).
"""

import contextlib
import itertools
import math
import operator
import weakref

import numpy as np

from .. import _config_bool, backend, binary, monoid, semiring
from ..dtypes import BOOL, FP64, lookup_dtype, unify
from ..exceptions import DimensionMismatch, IndexOutOfBound
from . import _has_numba, automethods, infixmethods, lib  # noqa: F401 (_has_numba: a knob)
from . import tensor_census as census
from . import tensor_layout as tl
from . import utils
from .base import BaseExpression, BaseType
from .expr import InfixExprBase, Updater
from .mask import Mask, StructuralMask, ValueMask
from .matrix import Matrix, TransposedMatrix
from .operator.indexunary import TypedBuiltinIndexUnaryOp
from .operator.select import TypedBuiltinSelectOp
from .scalar import Scalar, ScalarExpression
from .tensor_layout import Layout
from .utils import output_type
from .vector import Vector, _select_by_comparison

__all__ = ["Layout", "Tensor", "TensorExpression", "einsum"]


def _has_container():
    """Whether this SuiteSparse has the Container API (SuiteSparse:GraphBLAS 10), which the
    Tensor is built on.
    """
    return hasattr(lib, "GxB_Container_new")


def _check_backend():
    """Every public way to make a Tensor calls this first (einsum makes its operands Tensors),
    so another backend, or a SuiteSparse without the Container API, fails at once with one
    message.
    """
    if backend != "suitesparse":
        raise NotImplementedError("Tensor requires the suitesparse backend")
    if not _has_container():
        raise NotImplementedError("Tensor requires SuiteSparse:GraphBLAS 10 or later")


def _as_shape(shape):
    try:
        shape = tuple(operator.index(n) for n in shape)
    except TypeError:
        raise TypeError(f"shape must be a sequence of ints; got {shape!r}") from None
    if any(n < 0 for n in shape):
        raise ValueError(f"shape may not have negative sizes; got {shape}")
    return shape


def _normalize_axis(axis, n):
    try:
        axis = operator.index(axis)
    except TypeError:
        raise TypeError(f"axis must be an int; got {axis!r}") from None
    if not -n <= axis < n:
        raise ValueError(f"axis {axis} is out of bounds for {n} axes")
    return axis + n if axis < 0 else axis


def _normalize_axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, (tuple, list)):
        axes = tuple(_normalize_axis(a, ndim) for a in axis)
        if len(set(axes)) != len(axes):
            raise ValueError(f"repeated axis in {axis}")
        return tuple(sorted(axes))
    return (_normalize_axis(axis, ndim),)


def _renumber(layout, mapping):
    return Layout(tuple(mapping[a] for a in layout.rows), tuple(mapping[a] for a in layout.cols))


def _insert_unit_axes(layout, unit_axes):
    """Add size-1 axes to a layout. They do not change the stored Matrix, so they may go
    anywhere; put each before the next larger axis so an identity sequence stays one.
    """
    rows, cols = list(layout.rows), list(layout.cols)
    for u in sorted(unit_axes):
        for group in (rows, cols):
            pos = next((i for i, a in enumerate(group) if a > u), None)
            if pos is not None:
                group.insert(pos, u)
                break
        else:
            cols.append(u)
    return Layout(tuple(rows), tuple(cols))


def _nthreads(updater):
    nthreads = updater.opts.get("nthreads")
    return tl._nthreads() if nthreads is None else nthreads


def _is_nan(x):
    """Whether ``x`` is a float or complex NaN: a Python or numpy scalar, a 0-d array, or a
    Scalar holding one.
    """
    if type(x) is Scalar:
        x = x.value
    elif isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    return isinstance(x, (float, complex, np.floating, np.complexfloating)) and bool(np.isnan(x))


def _is_scalar_like(x):
    return isinstance(x, (bool, int, float, complex, np.generic)) or output_type(x) is Scalar


def _compute(x, within):
    """The Tensor of an expression operand (with autocompute), else a TypeError with a hint."""
    if isinstance(x, _TensorInfixExpr):
        x = x._to_expr()  # (`X | Y` of other dtypes than BOOL raises, as for Matrix)
    if isinstance(x, TensorExpression):  # (an extraction too: TensorIndexExpr)
        if not _config_bool("autocompute"):
            raise TypeError(
                f"{within} needs a Tensor, not a TensorExpression; use `.new()` first.\n\n"
                "Hint: use `graphblas.config.set(autocompute=True)` to enable "
                "automatic computation of expressions."
            )
        return x._get_value()
    return x


def _as_tensor(x, within):
    """``x`` as a Tensor when it is Tensor-like: a Tensor, a Matrix (2-d) or Vector (1-d), an
    expression of one (computed with autocompute), or a numpy array (full). None otherwise.

    A Matrix stored by row is used without a copy; a Vector, a Matrix stored by column and an
    ndarray are copied once. The operation never takes the arrays out of the caller's Matrix
    (``_unloadable``, ``tensor_layout.handed_out``), so another thread may read it meanwhile,
    and a result that would share it takes a copy (``Tensor._share``).

    Called when an expression is built, so the copies are read then and a shared Matrix when
    the expression is computed (the user guide says so). Reading every operand at compute
    would take each builder twice, once on placeholders for the shape and dtype and once at
    compute: the builders read the data at build (``_check_expansion`` counts entries, einsum
    makes views of its operands), and five places run a recipe.
    """
    typ = output_type(x)
    if typ is Tensor:
        return _compute(x, within)
    if typ in {Matrix, Vector, TransposedMatrix}:
        if type(x) not in {Matrix, Vector, TransposedMatrix}:
            if not _config_bool("autocompute"):
                raise TypeError(
                    f"{within} needs a {typ.__name__}, not an expression; use `.new()` "
                    "first.\n\nHint: use `graphblas.config.set(autocompute=True)` to enable "
                    "automatic computation of expressions."
                )
            x = x.new()
        if type(x) is Vector:
            return Tensor.from_vector(x)
        return Tensor.from_matrix(x, copy=False)
    if typ is np.ndarray:
        return Tensor.from_dense(x)
    return None


def _exported_copy(t):
    """A copy of the Matrix of ``t``, whose store was handed out (``_Store.exported``), for a
    Tensor that would share it (a ``dup()``, a result): the caller holds that Matrix and may
    change it, and the copy keeps the new Tensor apart. It is copied as it is now, which the
    caller may have changed since ``t`` was made: stored by column, the copy is stored by row
    again; resized, it no longer fits ``t``, which raises.
    """
    rows, cols = t._layout
    nrows, ncols = tl.prod(t._shape, rows), tl.prod(t._shape, cols)
    if (t._M._nrows, t._M._ncols) != (nrows, ncols):
        raise DimensionMismatch(
            f"the shared Matrix is {t._M._nrows} x {t._M._ncols} now, not {nrows} x {ncols} "
            "as when the Tensor was made"
        )
    M = t._M.dup()
    if not tl.is_by_row(M):
        M.ss.config["format"] = "by_row"
    return M


def _selects_several(i):
    """Whether ``i`` indexes an axis by several positions (a slice, a range, or a 1-d list or
    array of integers, an empty array included), which ``get`` refuses with ValueError, as
    Matrix.get does; Matrix raises TypeError for other bad indices (a nested tuple, a 2-d
    array, an empty list, whose numpy dtype is float), and so does ``get``.
    """
    if isinstance(i, (slice, range)):
        return True
    if not isinstance(i, (list, np.ndarray)):
        return False
    a = np.asarray(i)  # (a ragged list raises numpy's ValueError, as in Matrix.get)
    return a.ndim == 1 and a.dtype.kind in "iu"


# The built-in index unary and select ops that read an entry's value alone
_VALUE_OPS = frozenset({"valueeq", "valuene", "valuegt", "valuege", "valuelt", "valuele"})


def _is_value_op(op):
    """Whether the typed index unary or select op ``op`` reads an entry's value alone: one of
    the built-in value* ops. A user's op gets the entry's indices, whatever its name.
    """
    return op.name in _VALUE_OPS and isinstance(
        op, (TypedBuiltinIndexUnaryOp, TypedBuiltinSelectOp)
    )


def _refuse_positional(op, within):
    """Raise for an operator that reads an entry's indices (``indexunary.rowindex``,
    ``binary.ss.firsti``, ``semiring.ss.min_secondi``, ...): on a Tensor it would read the
    stored Matrix's, which depend on the layout, not the Tensor's coordinates. (diagindex
    does not say it is positional; every index unary op but the built-in value* ops reads
    indices.)
    """
    if getattr(op, "is_positional", False) or (
        getattr(op, "opclass", None) in {"IndexUnaryOp", "SelectOp"} and not _is_value_op(op)
    ):
        raise NotImplementedError(
            f"{within} does not take positional operators ({op.name}): they would read the "
            f"stored Matrix's indices, not the Tensor's coordinates"
        )


def _as_scalar_operand(x):
    """A 0-d Tensor (a full reduction's result) as the Scalar that ``select`` and ``apply``
    accept; anything else unchanged.
    """
    if output_type(x) is Tensor:
        x = _compute(x, "a scalar operand")
        if x.ndim == 0:
            return x.to_scalar()
    return x


def _mask_arg(x):
    """A bare BOOL Tensor used as a mask means its values (as for Matrix)."""
    x = _compute(x, "mask")
    if type(x) is Tensor:
        if x.dtype != BOOL:
            raise TypeError(
                f"Mask must be boolean objects (got {x.dtype}) "
                "or indicate values (T.V) or structure (T.S)"
            )
        return x.V
    return x


class _Owners:
    """The Tensors that share one stored Matrix. Held weakly, so no ``__del__`` bookkeeping
    is needed (see "Copy-on-write views" in ai-notes/tensor/design.md). Keyed by ``id``
    because a WeakSet compares its members with ``==``, which for Tensors builds an
    expression.
    """

    __slots__ = "_refs", "__weakref__"

    def __init__(self, owner):
        self._refs = weakref.WeakValueDictionary({id(owner): owner})

    def add(self, obj):
        self._refs[id(obj)] = obj

    def discard(self, obj):
        # (a live obj is the only one with its id)
        self._refs.pop(id(obj), None)

    def __contains__(self, obj):
        return self._refs.get(id(obj)) is obj

    def __len__(self):
        return len(self._refs)


class _Store:
    # `exported`: the Matrix was handed out (`to_matrix(copy=False)`, `ss.matrix`,
    # `from_matrix(copy=False)`, a Matrix operand), so the next in-place change must copy
    # first, and a Tensor that would share it (a `dup()`, a result) takes a copy instead.
    __slots__ = "owners", "exported", "__weakref__"

    def __init__(self, owner):
        self.owners = _Owners(owner)
        self.exported = False


class Tensor(BaseType):
    """An n-dimensional sparse array.

    **THIS API IS EXPERIMENTAL AND MAY CHANGE.** See the user guide's "Tensors" page.

    Parameters
    ----------
    dtype :
        Data type of the elements.
    *shape : ints, or one tuple of ints
        ``Tensor(FP64, 3, 4, 5)`` or ``Tensor(FP64, (3, 4, 5))``.
    layout : Layout or (rows, cols), optional
        Which axes are raveled into the rows and the columns of the stored Matrix. A layout
        given here is kept by later ``<<`` updates (it is "pinned"); otherwise an update
        adopts whatever layout its result has.
    name : str, optional
    """

    __slots__ = "_M", "_shape", "_layout", "_store", "_pinned"
    _is_tensor = True
    _is_transposed = False
    _name_counter = itertools.count()

    def __new__(cls, dtype=FP64, *shape, layout=None, name=None):
        _check_backend()
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = _as_shape(shape)
        dtype = lookup_dtype(dtype)
        if layout is None:
            lay = tl.default_layout(shape)
        else:
            lay = tl.as_layout(layout, shape)
        M = tl.new_matrix(dtype, tl.prod(shape, lay.rows), tl.prod(shape, lay.cols))
        return cls._from_M(M, shape, lay, pinned=layout is not None, name=name)

    @classmethod
    def _from_M(cls, M, shape, layout, *, pinned=False, name=None, store=None):
        self = object.__new__(cls)
        self.dtype = M.dtype
        self.name = f"T_{next(Tensor._name_counter)}" if name is None else name
        self._M = M
        self._shape = shape
        self._layout = layout
        self._pinned = pinned
        if store is None:
            self._store = _Store(self)
        else:
            store.owners.add(self)
            self._store = store
        return self

    def _view(self, shape, layout):
        """A Tensor sharing this one's Matrix with another shape or layout, in O(1)."""
        return Tensor._from_M(self._M, shape, layout, pinned=self._pinned, store=self._store)

    # Copy-on-write. Every path that changes ``_M`` calls one of these first.
    def _shared(self):
        store = self._store
        return store.exported or len(store.owners) > 1

    def _own(self):
        """Before changing ``_M`` in place: copy it if anyone else holds it."""
        if self._shared():
            self._store.owners.discard(self)
            self._store = _Store(self)
            self._M = self._M.dup()

    def _set_M(self, M, layout):
        """Replace ``_M``; others that held the old one keep it unchanged."""
        if self._shared():
            self._store.owners.discard(self)
            self._store = _Store(self)
        self._M = M
        self._layout = layout

    def _share(self, other):
        if other._store.exported:
            self._set_M(_exported_copy(other), other._layout)
            return
        if other._store is not self._store:
            self._store.owners.discard(self)
            self._store = other._store
            self._store.owners.add(self)
        # Even when the store is already ours: a permuted view of it (``T << T.T``) shares the
        # Matrix in another layout
        self._M = other._M
        self._layout = other._layout

    def _check_invariants(self):
        """Raise AssertionError if the stored Matrix does not match the shape and layout."""
        M = self._M
        shape, (rows, cols) = self._shape, self._layout
        checks = [
            (sorted(rows + cols) == list(range(len(shape))), "layout is not a partition"),
            (M._nrows == tl.prod(shape, rows) == M.nrows, "nrows does not match the rows"),
            (M._ncols == tl.prod(shape, cols) == M.ncols, "ncols does not match the cols"),
            (tl.is_by_row(M), f"stored Matrix is not stored by row ({M.ss.format})"),
            (M.dtype == self.dtype, f"dtype {M.dtype} != {self.dtype}"),
            (self in self._store.owners, "not an owner of its store"),
        ]
        for ok, msg in checks:
            if not ok:
                raise AssertionError(f"{msg}: shape {shape}, layout {self._layout}, {M.shape}")

    # Properties
    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        """Number of positions, ``prod(shape)`` (numpy's meaning); ``nvals`` counts entries."""
        return math.prod(self._shape)

    @property
    def nvals(self):
        return self._M.nvals

    @property
    def _nvals(self):
        # As Matrix and Vector have it: mask combination (mask.py) compares sizes with it
        return self._M._nvals

    @property
    def layout(self):
        return self._layout

    @property
    def layout_pinned(self):
        """Whether ``<<`` keeps this layout (it was set explicitly) or adopts the result's."""
        return self._pinned

    @property
    def ss(self):
        return _TensorSS(self)

    @property
    def S(self):
        return StructuralMask(self)

    @property
    def V(self):
        return ValueMask(self)

    def __call__(self, *optional_mask_accum_replace, mask=None, accum=None, replace=False, **opts):
        from .tensor_index import TensorUpdater

        args = [_mask_arg(arg) for arg in optional_mask_accum_replace]
        if mask is not None:
            mask = _mask_arg(mask)
        u = super().__call__(*args, mask=mask, accum=accum, replace=replace, **opts)
        _refuse_positional(u.kwargs.get("accum"), "a Tensor's accumulator")
        return TensorUpdater(self, opts=u.opts, **u.kwargs)

    def __contains__(self, index):
        """Whether an entry is stored at ``index``, a tuple of ``ndim`` ints, as ``(i, j) in A``
        for a Matrix. A 1-d Tensor takes an int, as a Vector does, or a 1-tuple. An index may
        be an integer Scalar, as for Matrix.
        """
        if self.ndim == 1 and not isinstance(index, tuple):
            index = (index,)
        index = self._element_index(index, "contains")
        shape = self._shape
        if not any(output_type(i) is Scalar for i in index) and all(
            -n <= i < n for i, n in zip(index, shape, strict=True)
        ):
            # The stored Matrix's (row, col), whose `in` asks GraphBLAS for the one element
            index = [int(i) % n for i, n in zip(index, shape, strict=True)]
            row = col = 0
            for a in self._layout.rows:
                row = row * shape[a] + index[a]
            for a in self._layout.cols:
                col = col * shape[a] + index[a]
            return (row, col) in self._M
        # (Scalars, and the IndexError of an index out of range, as for Matrix)
        return self[index].new()._nvals == 1

    def get(self, *index, default=None):
        """The value stored at ``index`` as a Python scalar, or ``default`` where none is:
        ``T.get(i, j, k)`` or ``T.get((i, j, k))``, as ``Matrix.get(row, col)``.

        ``default`` is keyword-only (``T.get(i, j, default=0)``), since the index takes every
        positional argument; ``Matrix.get(row, col, default)`` also takes it positionally. As
        for Matrix, an index may be an integer Scalar (or, with autocompute, a Scalar
        expression), and an index that selects more than one
        element (a slice, list or array) raises ValueError; extract those with ``T[...]``.
        """
        if len(index) == 1 and isinstance(index[0], tuple):
            index = index[0]
        if any(_selects_several(i) for i in index):
            raise ValueError(
                "Bad index arguments in Tensor.get(...). The index should select a single "
                "element, which is returned as a Python scalar; extract more with T[...]."
            )
        return self[self._element_index(index, "get")].new().to_scalar().get(default)

    def _element_index(self, index, name):
        if (
            not isinstance(index, tuple)
            or len(index) != self.ndim
            or not all(
                output_type(i) is Scalar
                or (isinstance(i, (int, np.integer)) and not isinstance(i, bool))
                for i in index
            )
        ):
            raise TypeError(
                f"Invalid index to Tensor {name}: {index!r}. A tuple of {self.ndim} ints is "
                f"expected."
            )
        return index

    def __iter__(self):
        """The coordinates of the stored entries, as tuples of ints in C order, as iterating
        over a Matrix gives the (row, col) of its entries. A 1-d Tensor gives 1-tuples, where a
        Vector gives ints.
        """
        if self.ndim == 0:
            return iter([()] * self._M._nvals)
        coords, _ = self.to_coo(values=False)
        return zip(*coords, strict=True)

    def __getitem__(self, keys):
        """Extract with outer (orthogonal) indexing, as GraphBLAS extract does.

        Ints drop their axis; slices, lists and integer arrays keep it, so ``T[[0, 1], [0, 1]]``
        is 2 x 2, not numpy's two elements. ``...`` stands for full slices. A key of all ints
        gives a 0-d Tensor.

        Returns a lazy expression, which can also be assigned to: ``T[idx] << value``, or
        ``T[idx](mask, accum, replace) << value`` with a mask of the region's shape
        (GxB_subassign).
        """
        return _extract_expr(self, keys)

    def __setitem__(self, keys, value):
        """Assign ``value`` to the region ``T[idx]`` selects, as Matrix assignment does.

        The value broadcasts to the region's shape by numpy's rules, and a scalar fills the
        region. Without ``accum`` the region takes the value's structure.
        ``T(mask, accum, replace)[idx] = value`` applies a mask of the Tensor's shape to the
        whole Tensor (GrB_assign).
        """
        self()._assign(keys, value, is_submask=False)

    def __delitem__(self, keys):
        """``del T[idx]``: delete the region's entries."""
        del self()[keys]

    @classmethod
    def from_matrices(cls, mats, axis=0, *, name=None):
        """Stack Matrices of one shape along a new ``axis`` (0, 1 or 2) into a 3-d Tensor.

        The result's dtype unifies the Matrices' dtypes. It costs one concatenation
        (``ss.concat``) for any ``axis``, which only sets the layout.
        """
        _check_backend()
        mats = [
            m.new() if type(m) is TransposedMatrix else _compute(m, "from_matrices") for m in mats
        ]
        mats = [m.to_matrix() if type(m) is Tensor else m for m in mats]
        if not mats or any(type(m) is not Matrix for m in mats):
            raise TypeError("from_matrices needs a non-empty sequence of Matrices")
        nrows, ncols = mats[0].shape
        if any(m.shape != (nrows, ncols) for m in mats):
            raise DimensionMismatch("from_matrices: the Matrices must have the same shape")
        axis = _normalize_axis(axis, 3)
        dtype = mats[0].dtype
        for m in mats[1:]:
            dtype = unify(dtype, m.dtype)
        M = tl.new_matrix(dtype, len(mats) * nrows, ncols)
        M.ss.concat([[m] for m in mats])
        r_ax, c_ax = (a for a in range(3) if a != axis)
        shape = [0, 0, 0]
        shape[axis], shape[r_ax], shape[c_ax] = len(mats), nrows, ncols
        return cls._from_M(M, tuple(shape), Layout((axis, r_ax), (c_ax,)), name=name)

    def to_matrices(self, axis=0):
        """Split a 3-d Tensor along ``axis`` into a list of Matrices.

        Each Matrix has the other two axes, in order, as its rows and columns.
        """
        if self.ndim != 3:
            raise ValueError(f"to_matrices needs a 3-d Tensor; this one has shape {self._shape}")
        axis = _normalize_axis(axis, 3)
        r_ax, c_ax = (a for a in range(3) if a != axis)
        target = tl.as_layout(((axis, r_ax), (c_ax,)), self._shape)
        M, _ = tl.relayout(self._M, self._shape, self._layout, target)
        n, nrows = self._shape[axis], self._shape[r_ax]
        if n == 0:
            return []
        if nrows == 0 or M._ncols == 0:
            return [Matrix(self.dtype, nrows, M._ncols) for _ in range(n)]
        return [row[0] for row in M.ss.split((nrows, M._ncols))]

    def __repr__(self, mask=None):
        return _format_tensor(self, mask)

    # Construction and conversion
    @classmethod
    def from_coo(
        cls, indices, values=1.0, dtype=None, *, shape=None, layout=None, dup_op=None, name=None
    ):
        """Create a Tensor from coordinates and values.

        Parameters
        ----------
        indices : sequence of 1-d integer arrays, or an (ndim, nvals) integer array
            ``indices[a]`` has the coordinates along axis ``a`` (the form ``np.nonzero``
            returns).
        values : array or scalar, default 1.0
            A scalar stores one value for every entry (iso).
        dtype : optional
            Inferred from ``values`` if not given.
        shape : tuple of ints, optional
            Inferred from the largest index along each axis if not given.
        layout : Layout or (rows, cols), optional
            The stored layout, which later updates keep (it is pinned). The default is the
            identity axis order, split so that the rows have enough entries each.
        dup_op : BinaryOp, optional
            Combines values at repeated coordinates; repeated coordinates raise without it.
        name : str, optional
        """
        _check_backend()
        if isinstance(dtype, (tuple, list)) and all(
            isinstance(n, (int, np.integer)) for n in dtype
        ):
            # pydata/sparse's COO accepts the shape third; without this check lookup_dtype
            # would say only "Unknown dtype"
            raise TypeError(
                f"from_coo's third argument is dtype, not the shape {dtype!r}; pass the shape "
                f"as shape={tuple(dtype)!r}"
            )
        if isinstance(indices, np.ndarray):
            if indices.ndim != 2:
                raise ValueError(
                    f"indices must be a sequence of 1-d arrays or an (ndim, nvals) array; "
                    f"got an array with {indices.ndim} dimensions"
                )
            coords = list(indices)
        else:
            coords = [np.asarray(idx) for idx in indices]
        ndim = len(coords)
        for idx in coords:
            if idx.ndim != 1:
                raise ValueError("each array in indices must be 1-d")
            if idx.size and not np.issubdtype(idx.dtype, np.integer):
                raise TypeError(f"indices must be integers; got dtype {idx.dtype}")
        coords = [idx.astype(np.int64, copy=False) for idx in coords]
        if ndim == 0:
            n = 1 if np.ndim(values) == 0 else len(values)
        else:
            n = coords[0].size
            if any(idx.size != n for idx in coords):
                raise ValueError("all arrays in indices must have the same length")
        if shape is None:
            if n == 0 and ndim > 0:
                raise ValueError("No indices provided. Unable to infer shape.")
            shape = tuple(int(idx.max()) + 1 for idx in coords)
        shape = _as_shape(shape)
        if len(shape) != ndim:
            raise ValueError(f"shape {shape} has {len(shape)} axes; indices have {ndim}")
        for axis, idx in enumerate(coords):
            # Check each axis: once raveled, an index past its axis would land in the next row
            if n and (idx.min() < 0 or idx.max() >= shape[axis]):
                raise IndexOutOfBound(
                    f"index out of bounds along axis {axis} of size {shape[axis]}: "
                    f"min {idx.min()}, max {idx.max()}"
                )
        rows = settle = None
        if layout is None and ndim >= 3 and n > 0:
            lay, rows, settle = _data_split_layout(coords, shape, n)
        elif layout is None:
            lay = tl.default_layout(shape, n)
            if census.on:
                census.note("layout.default", "shape rule", ndim=ndim, nvals=n)
        else:
            lay = tl.as_layout(layout, shape)
        if rows is None:
            rows = tl.ravel(coords, shape, lay.rows, n=n)
        cols = tl.ravel(coords, shape, lay.cols, n=n)
        M = tl.from_coo(
            rows,
            cols,
            values,
            dtype,
            tl.prod(shape, lay.rows),
            tl.prod(shape, lay.cols),
            dup_op=dup_op,
        )
        if settle:
            before = lay
            M, lay = _settle_split(M, shape, lay)
            if census.on:
                census.note("layout.settle", "moved" if lay != before else "kept", nvals=n)
        return cls._from_M(M, shape, lay, pinned=layout is not None, name=name)

    @classmethod
    def from_matrix(cls, A, *, copy=True, name=None):
        """Create a 2-d Tensor from a Matrix (or ``A.T``).

        With ``copy=False`` and A stored by row, the Tensor uses A's data without a copy, so
        changing A changes the Tensor and its views; use it read-only. Its ``dup()`` and a
        Tensor assigned from it take their own copy. A Matrix stored by column is always
        copied, without a transpose: the Tensor stores it in layout ``(1|0)``.
        """
        _check_backend()
        if type(A) is TransposedMatrix:
            T = cls.from_matrix(A._matrix, copy=copy)
            return T._view((A._nrows, A._ncols), _renumber(T._layout, {0: 1, 1: 0}))._named(name)
        if type(A) is not Matrix:
            raise TypeError(f"from_matrix needs a Matrix; got {type(A)}")
        shape = (A._nrows, A._ncols)
        if tl.is_by_row(A):
            M = A.dup() if copy else A
            T = cls._from_M(M, shape, Layout((0,), (1,)), name=name)
            if M is A:
                T._store.exported = True
                tl.mark_handed_out(A)
            return T
        M = tl.flip_orientation(A.dup())
        return cls._from_M(M, shape, Layout((1,), (0,)), name=name)

    @classmethod
    def from_vector(cls, v, *, name=None):
        """Create a 1-d Tensor from a Vector (a copy)."""
        _check_backend()
        if type(v) is not Vector:
            raise TypeError(f"from_vector needs a Vector; got {type(v)}")
        M = tl.steal_vector_as_row(v.dup())
        return cls._from_M(M, (v._size,), Layout((), (0,)), name=name)

    @classmethod
    def from_dense(cls, values, missing_value=None, *, dtype=None, layout=None, name=None):
        """Create a Tensor from a numpy array or array-like.

        Every position becomes an entry, except those equal to ``missing_value`` when it is
        given, as in ``Matrix.from_dense``. A NaN ``missing_value`` leaves the NaN positions
        missing.
        """
        _check_backend()
        values = np.asarray(values)
        # An array UDT's element takes the last axes of the values, as for Matrix.from_dense
        sub = () if dtype is None else _element_shape(lookup_dtype(dtype))
        shape = values.shape[: values.ndim - len(sub)]
        if values.shape[len(shape) :] != sub:
            raise ValueError(
                f"the last axes of values of shape {values.shape} must be the element shape "
                f"{sub} of {dtype}"
            )
        if layout is None:
            lay = tl.default_layout(shape, math.prod(shape))
        else:
            lay = tl.as_layout(layout, shape)
        nrows, ncols = tl.prod(shape, lay.rows), tl.prod(shape, lay.cols)
        element_axes = tuple(range(len(shape), values.ndim))
        arr = np.transpose(values, lay.rows + lay.cols + element_axes).reshape(nrows, ncols, *sub)
        if sub or not _is_nan(missing_value):
            # An array UDT's elements go to Matrix.from_dense with their missing_value as given
            M = Matrix.from_dense(arr, missing_value, dtype=dtype)  # stored by row, as fullr
        elif arr.dtype.kind in "fc":
            # NaN never equals NaN, so Matrix.from_dense's comparison would keep them all
            r, c = np.nonzero(~np.isnan(arr))
            M = tl.from_coo(r, c, arr[r, c], dtype, nrows, ncols)
        else:
            M = Matrix.from_dense(arr, dtype=dtype)  # a non-float value cannot be NaN
        return cls._from_M(M, shape, lay, pinned=layout is not None, name=name)

    def __array__(self, dtype=None, *, copy=None):
        # A dense algorithm (an SVD, a solve) usually wants the missing entries as zeros
        raise TypeError(
            f"Tensor can't be directly converted to a numpy array; perhaps use "
            f"`{self.name}.to_coo()` method instead, or `{self.name}.to_dense(fill_value=0)` "
            f"(missing entries as 0) for a Tensor small enough to hold densely."
        )

    def to_dense(self, fill_value=None, dtype=None):
        """Return the values as a numpy array.

        Missing entries take ``fill_value``; without one, a missing entry raises.
        """
        M, _ = tl.c_order(self._M, self._shape, self._layout)
        dense = M.to_dense(fill_value, dtype)
        # An array UDT's element adds its own axes, as for Matrix.to_dense
        return dense.reshape(self._shape + dense.shape[2:])

    def _named(self, name):
        if name is not None:
            self.name = name
        return self

    def to_coo(self, dtype=None, *, indices=True, values=True, sort=True):
        """Return ``(indices, values)``: a tuple of int64 index arrays (one per axis) and the
        values.

        With ``sort=True`` the entries come in C order of their indices, which moves the data
        first when the layout is not the identity axis order. ``sort=False`` returns the
        stored order without moving data.
        """
        M, lay = self._M, self._layout
        if sort:
            M, lay = tl.c_order(M, self._shape, lay)
        r, c, v = M.to_coo(dtype, rows=indices, columns=indices, values=values, sort=sort)
        if not indices:
            return None, v
        coords = [None] * self.ndim
        tl.unravel(r.view(np.int64), self._shape, lay.rows, coords)
        tl.unravel(c.view(np.int64), self._shape, lay.cols, coords)
        return tuple(coords), v

    @classmethod
    def from_pydata_sparse(cls, s, *, dup_op=None, layout=None, name=None):
        """Create a Tensor from a pydata/sparse array (COO, GCXS or DOK) of any rank.

        Explicit zeros stay entries. The array's fill value must be 0, since a Tensor has no
        fill value. Values are copied once. A GCXS array (ndim >= 2) imports its arrays with
        one copy each, and the Tensor takes its layout: the compressed axes as rows and the
        others as columns. When the other axes have more than 2^60 positions, too many for a
        Matrix, the entries are decoded and the Tensor gets a layout of its own.

        Parameters
        ----------
        s : sparse.SparseArray
            See https://sparse.pydata.org
        dup_op : BinaryOp, optional
            Combines values at repeated coordinates, which only a GCXS array can have
            (pydata's COO sums them). By default they are summed, as pydata's ``todense``
            does.
        layout : Layout or (rows, cols), optional
            The stored layout (pinned), as in ``from_coo``.
        name : str, optional
        """
        _check_backend()
        from .tensor_io import from_pydata_sparse

        return from_pydata_sparse(cls, s, dup_op=dup_op, layout=layout, name=name)

    def to_pydata_sparse(self, format="coo", *, compressed_axes=None):
        """Create a pydata/sparse array with fill value 0.

        Parameters
        ----------
        format : {"coo", "gcxs", "dok"}, default "coo"
            "coo" is in C order, which moves the data first when the layout is not the
            identity axis order. "gcxs" uses the Tensor's layout when GCXS can store it and
            its row pointer is small; see below.
        compressed_axes : sequence of ints, optional
            For "gcxs", the axes to compress (the rows of a layout).

        A "coo" array, and a "dok" array built from it, takes memory in proportion to the
        entries. A "gcxs" array also has a row pointer with one int64 per position of its
        compressed axes (the product of their lengths, plus one), so its memory grows with
        that product whatever the entries: two compressed axes of length 2^20 make a row
        pointer of 2^40 slots.

        Without ``compressed_axes``, the export compresses the Tensor's own row axes when GCXS
        can store its layout (both groups nonempty and in increasing order) and the pointer
        has at most 2^20 slots or two per entry. Otherwise it takes the cheapest layout whose
        pointer is that small, or failing that the compressed axes with the shortest pointer.
        Those may leave more than 2^60 positions in the other axes, too many for a Matrix;
        GCXS stores them in int64 indices (below 2^63), and ``from_pydata_sparse`` reads such
        an array back. Past 2^63 positions in all, pydata's own ``tocoo``, ``sum``, indexing
        and ``transpose`` raise on it.

        A pointer with more than 2^28 slots and more than two per entry (2 GiB, out of
        proportion to the data) raises ``ValueError``, with or without ``compressed_axes``;
        use "coo" for such an array.
        """
        from .tensor_io import to_pydata_sparse

        return to_pydata_sparse(self, format, compressed_axes=compressed_axes)

    @classmethod
    def from_scipy_sparse(cls, A, *, dup_op=None, layout=None, name=None):
        """Create a Tensor from a scipy.sparse array: an n-d ``coo_array``, or any 2-d format.

        Explicit zeros stay entries, and repeated coordinates are summed as in scipy unless
        ``dup_op`` says otherwise. A COO array's values are copied once. A 2-d CSR or CSC
        array in canonical format imports its arrays with one copy each, into layout
        ``(0|1)`` or ``(1|0)``.

        Parameters
        ----------
        A : scipy.sparse array or matrix
        dup_op : BinaryOp, optional
            Combines values at repeated coordinates; default ``plus`` (``lor`` for BOOL).
        layout : Layout or (rows, cols), optional
            The stored layout (pinned), as in ``from_coo``.
        name : str, optional
        """
        _check_backend()
        from .tensor_io import from_scipy_sparse

        return from_scipy_sparse(cls, A, dup_op=dup_op, layout=layout, name=name)

    def to_scipy_sparse(self, format="coo"):
        """Create a scipy.sparse array, by default a ``coo_array``.

        A Tensor with more than 2 dimensions needs scipy 1.15 or later, which added n-d COO
        arrays; with an older scipy it raises ``NotImplementedError``. A 0-d Tensor raises
        ``ValueError``, since scipy.sparse has no 0-d arrays.

        The COO array comes in the stored order, without moving data. It is in C order, and
        marked canonical, when the layout is the identity axis order. A 2-d Tensor also
        converts to the other formats of ``graphblas.io.to_scipy_sparse``: "csr" from layout
        ``(0|1)`` and "csc" from ``(1|0)`` copy the stored arrays once. Other Tensors convert
        to "coo" only (a 1-d one too, though scipy also has 1-d "csr" and "dok" arrays).
        """
        from .tensor_io import to_scipy_sparse

        return to_scipy_sparse(self, format)

    def to_matrix(self, rows=None, *, copy=True):
        """Return a Matrix whose rows ravel the axes ``rows``, in that order, and whose
        columns ravel the other axes in increasing order (both in C order).

        By default a 2-d Tensor gives the plain Matrix (``rows=(0,)``), and a Tensor of
        another rank gives its stored Matrix, without moving data. With ``copy=False`` the
        result may be the stored Matrix itself; use it read-only.
        """
        if rows is None and self.ndim != 2:
            M = self._M
        else:
            if rows is None:
                rows = (0,)
            rows = tuple(_normalize_axis(a, self.ndim) for a in rows)
            cols = tuple(a for a in range(self.ndim) if a not in rows)
            target = tl.as_layout((rows, cols), self._shape)
            M, _ = tl.relayout(self._M, self._shape, self._layout, target)
        if M is self._M:
            if copy:
                return M.dup()
            self._store.exported = True
            tl.mark_handed_out(M)
        return M

    def to_vector(self):
        """Return a 1-d Tensor as a Vector."""
        if self.ndim != 1:
            raise ValueError(f"to_vector needs a 1-d Tensor; this one has shape {self._shape}")
        if self._layout.rows:
            return self._M[:, 0].new()
        return tl.steal_row_as_vector(self._M.dup())

    def to_scalar(self):
        """Return a 0-d Tensor as a Scalar."""
        if self.ndim != 0:
            raise ValueError(f"to_scalar needs a 0-d Tensor; this one has shape {self._shape}")
        return self._M[0, 0].new()

    def __reduce__(self):
        # The stored Matrix pickles itself, as a Matrix does, with the shape and layout
        rows, cols = self._layout
        return _tensor_from_pickle, (self._M, self._shape, rows, cols, self._pinned, self.name)

    def __copy__(self):
        # Not through __reduce__, which would share the Matrix outside the copy-on-write
        return self.dup(name=self.name)

    def __deepcopy__(self, memo):
        return self.dup(name=self.name)

    def dup(self, dtype=None, *, layout=None, clear=False, name=None):
        """Return a copy, optionally with another dtype or layout, or empty (``clear=True``).

        When the dtype and layout stay the same, the copy shares the data until one of them
        changes (copy-on-write), unless the data was handed out (``ss.matrix``,
        ``to_matrix(copy=False)``, ``from_matrix(copy=False)``): then it is copied, so that a
        change made through that Matrix does not reach the copy.
        """
        dtype = self.dtype if dtype is None else lookup_dtype(dtype)
        if clear:
            return Tensor(dtype, self._shape, layout=layout, name=name)
        M, lay = self._M, self._layout
        if layout is not None:
            M, lay = tl.relayout(M, self._shape, lay, tl.as_layout(layout, self._shape))
        if dtype != self.dtype:
            # (Matrix.dup with a dtype stores an n x 1 result by column, as SuiteSparse stores a
            # Vector; the Tensor keeps its Matrix by row)
            D = tl.new_matrix(dtype, M._nrows, M._ncols)
            D << M
            M = D
        if M is self._M and not self._store.exported:
            T = Tensor._from_M(M, self._shape, lay, name=name, store=self._store)
        else:
            if M is self._M:
                M = _exported_copy(self)
            T = Tensor._from_M(M, self._shape, lay, name=name)
        T._pinned = self._pinned if layout is None else True
        return T

    def relayout(self, layout, *, inplace=False):
        """Return a Tensor with the same entries stored in ``layout``.

        With ``inplace=True``, change this Tensor instead and return None. The layout is then
        pinned: later ``<<`` updates keep it.
        """
        target = tl.as_layout(layout, self._shape)
        M, lay = tl.relayout(self._M, self._shape, self._layout, target)
        if inplace:
            if M is not self._M:
                self._set_M(M, lay)
            self._pinned = True
            return None
        if M is self._M:
            T = self._view(self._shape, lay)
        else:
            T = Tensor._from_M(M, self._shape, lay)
        T._pinned = True
        return T

    def clear(self):
        """Remove all entries; the shape and layout stay."""
        rows, cols = self._layout
        self._set_M(
            tl.new_matrix(self.dtype, tl.prod(self._shape, rows), tl.prod(self._shape, cols)),
            self._layout,
        )

    def wait(self, how="materialize"):
        """Wait for a computation to complete or establish a "happens-before" relation, as
        ``Matrix.wait`` does for the stored Matrix.

        Parameters
        ----------
        how : {"materialize", "complete"}
            "materialize" fully computes an object.
            "complete" establishes a "happens-before" relation useful with multi-threading.
            See GraphBLAS documentation for more details.

        "materialize" can take time. Besides finishing pending work, it builds the hash of
        rows that row lookups use when the stored Matrix is hypersparse with more nonempty
        rows than SuiteSparse's ``GxB_HYPER_HASH`` setting (1024 by default). For a TTM of a
        large tensor, building that hash can take about half the time of the TTM. "complete"
        does no work, and the next operation on the Tensor does that work instead. A result
        the Numba engines build from arrays has no hash until it is materialized, so this can
        take time in blocking mode too.

        Returns the Tensor, as ``Matrix.wait`` returns the Matrix.
        """
        self._M.wait(how)
        return self

    def _comparand(self, other, within):
        """``other`` for ``isequal`` / ``isclose``: a Tensor, or a Matrix, Vector or Scalar as
        the Tensor of its shape (2-d, 1-d, 0-d).
        """
        if type(other) is Scalar:
            if other._is_empty:
                return Tensor(other.dtype, ())
            return Tensor.from_coo((), [other.value], other.dtype, shape=())
        if output_type(other) in {Matrix, Vector, TransposedMatrix}:
            return _as_tensor(other, within)
        return self._expect_type(other, Tensor, within=within, argname="other")

    def isequal(self, other, *, check_dtype=False):
        """Whether ``other`` has the same shape, the same entries and equal values.

        ``other`` is a Tensor, or a Matrix, Vector or Scalar, compared as a 2-, 1- or 0-d
        Tensor.
        """
        other = self._comparand(other, "isequal")
        if check_dtype and self.dtype != other.dtype:
            return False
        if self._shape != other._shape or self._M.nvals != other._M.nvals:
            return False
        A, B = _same_layout(self, other)
        return A.isequal(B, check_dtype=check_dtype)

    def isclose(self, other, *, rel_tol=1e-7, abs_tol=0.0, check_dtype=False):
        """Whether ``other`` has the same shape, the same entries and close values.

        ``other`` is a Tensor, Matrix, Vector or Scalar, as for ``isequal``.
        """
        other = self._comparand(other, "isclose")
        if check_dtype and self.dtype != other.dtype:
            return False
        if self._shape != other._shape or self._M.nvals != other._M.nvals:
            return False
        A, B = _same_layout(self, other)
        return A.isclose(B, rel_tol=rel_tol, abs_tol=abs_tol, check_dtype=check_dtype)

    # Shape operations: metadata only, sharing the stored Matrix (copy-on-write)
    def permute_dims(self, axes):
        """Reorder the axes: axis ``i`` of the result is axis ``axes[i]`` of this Tensor."""
        axes = tuple(_normalize_axis(a, self.ndim) for a in axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError(f"axes {axes} must be a permutation of range({self.ndim})")
        new = {old: i for i, old in enumerate(axes)}
        shape = tuple(self._shape[a] for a in axes)
        return self._view(shape, _renumber(self._layout, new))

    @property
    def T(self):
        """The Tensor with all axes reversed (numpy's ``.T``), sharing this one's data."""
        return self.permute_dims(tuple(range(self.ndim - 1, -1, -1)))

    @property
    def mT(self):
        """The Tensor with the last two axes swapped (the Array API's matrix transpose)."""
        if self.ndim < 2:
            raise ValueError("mT needs at least 2 dimensions")
        axes = list(range(self.ndim))
        axes[-2], axes[-1] = axes[-1], axes[-2]
        return self.permute_dims(axes)

    def expand_dims(self, axis=0):
        """Insert a size-1 axis at position ``axis`` (an int or a tuple of ints)."""
        axes = axis if isinstance(axis, (tuple, list)) else (axis,)
        ndim = self.ndim + len(axes)
        axes = sorted(_normalize_axis(a, ndim) for a in axes)
        if len(set(axes)) != len(axes):
            raise ValueError(f"repeated axis in {axis}")
        old = [a for a in range(ndim) if a not in axes]
        new = dict(zip(range(self.ndim), old, strict=True))
        shape = [1] * ndim
        for i, a in enumerate(old):
            shape[a] = self._shape[i]
        layout = _insert_unit_axes(_renumber(self._layout, new), axes)
        return self._view(tuple(shape), layout)

    def squeeze(self, axis=None):
        """Remove size-1 axes (all of them, or the ones in ``axis``)."""
        if axis is None:
            axes = [a for a, n in enumerate(self._shape) if n == 1]
        else:
            axes = _normalize_axes(axis, self.ndim)
            for a in axes:
                if self._shape[a] != 1:
                    raise ValueError(f"cannot squeeze axis {a} of size {self._shape[a]}")
        keep = [a for a in range(self.ndim) if a not in axes]
        new = {a: i for i, a in enumerate(keep)}
        rows = tuple(new[a] for a in self._layout.rows if a in new)
        cols = tuple(new[a] for a in self._layout.cols if a in new)
        return self._view(tuple(self._shape[a] for a in keep), Layout(rows, cols))

    def reshape(self, *shape, copy=None):
        """The same entries in a new shape, in C order, as numpy's and the Array API's
        ``reshape``: ``T.reshape(2, -1)`` or ``T.reshape((2, -1))``. One size may be -1.

        A reshape splits and fuses runs of axes. When each run lies within one group of the
        layout, in order, the stored Matrix already represents the result: the result is a
        view, in O(1), sharing the data copy-on-write as ``permute_dims`` does (size-1 axes
        never matter). Otherwise the data moves once, to a layout where that is so, and the
        result has data of its own.

        Parameters
        ----------
        shape : ints, or a tuple of ints
        copy : bool, optional
            True: the result has data of its own, copied now. False: raise ValueError where
            the data would have to move. None (default): a view where possible. A view
            behaves as a copy either way, since changing it, or this Tensor, copies the data
            first.
        """
        if len(shape) == 1 and not isinstance(shape[0], (int, np.integer)):
            shape = shape[0]
        shape = _reshape_shape(shape, self._shape)
        if (
            copy is False
            and math.prod(shape) > 0
            and not _reshape_layout(self._shape, self._layout, shape)
        ):
            raise ValueError(
                f"reshape from {self._shape} to {shape} with copy=False: the layout "
                f"{self._layout._short()} does not hold the result, so the data would move"
            )
        T = _reshape(self, shape)
        if copy and T._M is self._M:
            # (a copy of the stored Matrix: a view already behaves as one, copy-on-write)
            T = Tensor._from_M(T._M.dup(), T._shape, T._layout, pinned=T._pinned)
        return T

    def take(self, indices, axis=None, *, mode="raise", wraparound=True):
        """Numpy's ``take``: the entries at ``indices`` (of any shape) along ``axis``.

        With ``axis=None`` it indexes the flattened Tensor, in C order. The result's shape
        has ``indices.shape`` in place of the axis, and a position that lands on a missing
        entry is missing. Negative indices count from the end, or with ``wraparound=False``
        raise IndexError. ``mode`` is numpy's: an index out of range raises IndexError
        (``"raise"``), wraps (``"wrap"``) or clips (``"clip"``, where a negative index clips
        to 0).

        Unlike most Tensor methods, it computes at once and returns a Tensor.
        """
        from .tensor_index import take

        return take(self, indices, axis, mode=mode, wraparound=wraparound)

    def take_along_axis(self, indices, axis=-1, *, wraparound=True):
        """Numpy's ``take_along_axis``: ``out[..., i, ...] = T[..., indices[..., i, ...], ...]``.

        ``indices`` has the Tensor's ndim and broadcasts against it except along ``axis``.
        The result is missing where the Tensor is, and negative indices work as for ``take``.
        It computes at once and returns a Tensor.
        """
        from .tensor_index import take_along_axis

        return take_along_axis(self, indices, axis, wraparound=wraparound)

    @property
    def vindex(self):
        """Vectorized (pointwise) integer indexing, as in numpy's advanced indexing and in
        dask's and zarr's ``vindex``.

        ``T.vindex[i0, i1, ...]`` takes one int, Scalar or integer array per axis, broadcast
        together. The result has their broadcast shape and is missing where the Tensor is.
        ``T[...]`` stays outer indexing. ``T.vindex(wraparound=False)[...]`` raises
        IndexError for negative indices.
        """
        from .tensor_index import VIndexer

        return VIndexer(self)

    def ravel(self):
        """The 1-d Tensor of all positions in C order (numpy's ``ravel``).

        This is ``reshape(-1)``, a view where possible.
        """
        return self.reshape(-1)

    def flatten(self):
        """The 1-d Tensor of all positions in C order, with data of its own (numpy's
        ``flatten``).

        This is ``reshape(-1, copy=True)``.
        """
        return self.reshape(-1, copy=True)

    def pad(self, pad_width, mode="constant"):
        """A copy with each axis grown by ``pad_width`` positions before and after its own, as
        ``numpy.pad``; the entries keep their values and the new positions are missing.

        ``pad_width`` is numpy's: ``((before_0, after_0), (before_1, after_1), ...)``, one
        ``(before, after)`` pair for every axis, or one int for both sides of every axis. Only
        ``mode="constant"`` is supported, and the constant is "missing", since a Tensor has no
        fill value (pydata/sparse's ``pad`` likewise pads with its fill value only); numpy's
        other modes raise NotImplementedError, and a mode numpy does not have ValueError. The
        copy keeps this Tensor's layout.
        """
        return _pad(self, pad_width, mode)

    # Element-wise operations
    def ewise_add(self, other, op=monoid.plus, *, allow_expansion=False):
        """Element-wise ``op`` on the union of entries.

        Shapes broadcast as in numpy. A position present in only one operand takes its value,
        so a broadcast operand is replicated over the broadcast axes. That raises ValueError
        when it would replicate more than ``graphblas.config["tensor_max_expansion"]``
        entries, unless ``allow_expansion=True``.
        """
        return _ewise_expr(self, "ewise_add", other, op, allow_expansion=allow_expansion)

    def ewise_mult(self, other, op=binary.times):
        """Element-wise ``op`` on the intersection of entries (numpy broadcasting).

        When one operand has the result's shape, the other is not replicated over the
        broadcast axes.
        """
        return _ewise_expr(self, "ewise_mult", other, op)

    def ewise_union(self, other, op, left_default, right_default, *, allow_expansion=False):
        """Element-wise ``op`` on the union of entries, with defaults for a missing side.

        Shapes broadcast as in numpy, and a broadcast operand is replicated as for
        ``ewise_add``.
        """
        return _ewise_expr(
            self,
            "ewise_union",
            other,
            op,
            left_default,
            right_default,
            allow_expansion=allow_expansion,
        )

    # Hooks for `op(X | Y)`, `op(X & Y)` and `semiring(X @ Y)` (operator._call_op)
    def _ewise_add(self, other, op=monoid.plus, is_infix=False):
        return self.ewise_add(other, op)

    def _ewise_mult(self, other, op=binary.times, is_infix=False):
        return self.ewise_mult(other, op)

    def _ewise_union(self, other, op, left_default, right_default, is_infix=False):
        return self.ewise_union(other, op, left_default, right_default)

    def select(self, op, thunk=None):
        """Keep the entries whose values pass ``op``.

        ``op`` is a built-in value selector, as an operator (``select.valuegt``) or a string
        as for Matrix (``">"``, ``"valuegt"``), or a mask (``U.S``, ``~U.V``, a Matrix's) or a
        BOOL object or expression, whose values are the mask (``T.select(T > 0)``), as for
        Matrix. Index-based selectors and user-defined ones (which get the indices) raise
        NotImplementedError. ``thunk`` may be a 0-d Tensor.
        """
        if isinstance(op, Mask) or (
            not isinstance(op, str) and output_type(op) in {Tensor, Matrix, Vector}
        ):
            return self._select_mask(op, thunk)
        # Matrix.select resolves the op, strings included, and the thunk: in the values' own
        # type, adjusted to select the same entries (_value_select_in_own_type). Its expression
        # is never computed; the recipe runs its op and thunk on the stored Matrix.
        probe = self._M.select(op, _as_scalar_operand(thunk))
        if probe.op is None:
            if probe.args[-2] is not _select_by_comparison:
                raise NotImplementedError(f"Tensor.select does not take this form: {op!r}")
            # A UDT (masks were taken above): no select op lifts to it, so Matrix keeps the
            # values ``==`` or ``!=`` finds (vector._select_by_comparison), and so does the
            # recipe
            comparison = probe.args[-1][1].op
            return TensorExpression(
                "select",
                _select_by_comparison_recipe,
                [self],
                (self, comparison, probe.args[1]),
                dtype=self.dtype,
                shape=self._shape,
                op=comparison,
                expr_repr="{0.name}.select({op})",
            )
        if not _is_value_op(probe.op):
            raise NotImplementedError(
                "Tensor.select supports the built-in value selectors (select.value*) only; "
                "index-based selectors would need logical coordinates"
            )
        thunk = probe.args[1]
        return TensorExpression(
            "select",
            _select_recipe,
            [self],
            (self, probe.op, thunk),
            dtype=probe.dtype,
            shape=self._shape,
            op=probe.op,
            expr_repr="{0.name}.select({op})",
        )

    def _select_mask(self, mask, thunk):
        """``select`` by a mask, or by the values of a BOOL object, as Matrix's."""
        if thunk is not None:
            raise TypeError(
                "thunk argument not None when calling select with mask or boolean object"
            )
        if not isinstance(mask, Mask):
            if mask.dtype != BOOL:
                raise TypeError(
                    f"Mask must be boolean objects (got {mask.dtype}) "
                    "or indicate values (M.V) or structure (M.S)"
                )
            # The values, computed now with autocompute (as Matrix's ``mask.V``)
            mask = (_as_tensor(mask, "select") if output_type(mask) is Tensor else mask).V
        return TensorExpression(
            "select",
            _select_mask_recipe,
            [self],
            (self, mask),
            dtype=self.dtype,
            shape=self._shape,
            op=None,
            expr_repr="{0.name}.select(mask)",
        )

    def apply(self, op, right=None, *, left=None):
        """Apply ``op`` to every stored value.

        A BinaryOp needs a scalar ``left`` or ``right``, which may be a 0-d Tensor.
        Positional operators (``indexunary.rowindex``, ``binary.ss.firsti``, ...) raise
        NotImplementedError, here and wherever a Tensor takes an operator.
        """
        right, left = _as_scalar_operand(right), _as_scalar_operand(left)
        probe = self._M.apply(op, right=right, left=left)
        _refuse_positional(probe.op, "Tensor.apply")
        return TensorExpression(
            "apply",
            _apply_recipe,
            [self],
            (self, probe.op, right, left),
            dtype=probe.dtype,
            shape=self._shape,
            op=probe.op,
            expr_repr="{0.name}.apply({op})",
        )

    def _map_values(self, func, others=(), dtype=None):
        """A Tensor with this Tensor's pattern whose values are ``func(*arrays)``, of ``dtype``
        (default: this Tensor's).

        ``arrays`` are the stored values of this Tensor and of ``others``, which have the same
        shape and pattern, as numpy arrays aligned entry by entry.

        Private, for ``graphblas.array_api``, which maps numpy over the values where GraphBLAS
        has no operator. The pattern is copied in GraphBLAS, and ``func``'s output is written
        into the copy's value array through a GxB_Container, so nothing is rebuilt from
        coordinates. The input arrays are views, not copies.
        """
        tensors = [self, *others]
        gbdt = self.dtype if dtype is None else lookup_dtype(dtype)
        shape, layout = self._shape, self._layout
        Ms = [T._M for T in tensors]
        if self._M._nvals == 0:
            return Tensor._from_M(tl.new_matrix(gbdt, Ms[0]._nrows, Ms[0]._ncols), shape, layout)
        if any(T._layout != layout for T in others):
            Ms = [Ms[0]] + [tl.relayout(T._M, shape, T._layout, layout)[0] for T in others]
        # An iso Matrix stores one value. Copy the pattern from a Matrix that is not iso, if
        # there is one, so that the copy's value array has the length of func's output.
        isos = [M.ss.is_iso for M in Ms]
        template = Ms[isos.index(False)] if False in isos else Ms[0]
        W = tl.new_matrix(gbdt, template._nrows, template._ncols)
        W << template
        with contextlib.ExitStack() as stack:
            # (a Matrix that several tensors share, copy-on-write, is unloaded once)
            unique = {id(M): M for M in Ms}
            conts = {key: stack.enter_context(tl._Unloaded(M)) for key, M in unique.items()}
            wcont = stack.enter_context(tl._Unloaded(W))
            formats = {c.format for c in conts.values()} | {wcont.format}
            nvals = {c.nvals for c in conts.values()} | {wcont.nvals}
            if len(formats) == 1 and len(nvals) == 1:
                values = {
                    key: _value_array(conts[key], M.dtype, stack) for key, M in unique.items()
                }
                arrays = [values[id(M)] for M in Ms]
                out = _value_array(wcont, gbdt, stack)
                with np.errstate(all="ignore"):
                    result = np.asarray(func(*arrays))
                if out is not None and result.shape == out.shape:
                    out[...] = result
                    return Tensor._from_M(W, shape, layout)
        # (when the formats or entry counts differ, align the values through coordinates)
        return _map_values_coo(func, tensors, gbdt)  # pragma: no cover (safety)

    @classmethod
    def _concat(cls, tensors, axis):
        """``tensors`` joined along ``axis`` by one GxB_Matrix_concat of their stored Matrices.

        The tensors have one dtype, and the same shape except along ``axis``. When ``axis``
        leads the row group of the first tensor's layout, the Matrices are joined as row
        blocks in that layout, and as column blocks when it leads the column group. The other
        tensors move to that layout if needed. Otherwise every tensor first moves to a layout
        whose rows start with ``axis``. Private, for ``graphblas.array_api``.
        """
        T0 = tensors[0]
        shape = list(T0._shape)
        shape[axis] = sum(T._shape[axis] for T in tensors)
        shape = tuple(shape)
        rows, cols = T0._layout
        if rows[:1] == (axis,) or cols[:1] == (axis,):
            layout = T0._layout
        else:
            layout = Layout(
                (axis, *(a for a in rows if a != axis)), tuple(a for a in cols if a != axis)
            )
        by_rows = layout.rows[:1] == (axis,)
        Ms = [
            T._M if T._layout == layout else tl.relayout(T._M, T._shape, T._layout, layout)[0]
            for T in tensors
            if T._shape[axis]  # (a part of size 0 along the axis adds nothing)
        ]
        R = tl.new_matrix(T0.dtype, tl.prod(shape, layout.rows), tl.prod(shape, layout.cols))
        if Ms:
            R.ss.concat([[M] for M in Ms] if by_rows else [Ms])
        return cls._from_M(R, shape, layout)

    # Reductions
    def reduce(self, op=monoid.plus, axis=None, *, keepdims=False):
        """Reduce over ``axis`` with the monoid ``op`` or an aggregator.

        ``axis=None`` reduces over all axes and returns a 0-d Tensor. An aggregator may be
        made of a monoid (``agg.sum``, ``agg.max``, ...), of a semiring (``agg.count``,
        ``agg.count_nonzero``, ``agg.sum_of_squares``, ``agg.hypot``, ...), or of several of
        those (``agg.mean``, ``agg.varp``, ``agg.stds``, ...); the result has the type Matrix
        gives it, and integer and BOOL values are summed in that float type, as numpy sums
        them for a mean. For complex values the variances and standard deviations are
        Matrix's, from the complex square (``E[x**2] - E[x]**2``), not numpy's real variance.

        Aggregators of positions work along one axis as for the rows of a Matrix:
        ``agg.argmin`` and ``agg.argmax`` return the index of the first minimum or maximum,
        ``agg.first_index`` and ``agg.last_index`` the index of the first or last entry, and
        ``agg.first`` and ``agg.last`` its value. ``first`` and ``last`` also take several
        axes, in C order over them. ``argmin`` and ``argmax`` skip NaN, unlike numpy's: the
        index is that of the first value equal to the fiber's minimum (or maximum), which a
        NaN never equals, and a fiber of NaN only stays missing.

        A position whose fiber has no entries stays missing (it is not 0).
        """
        from .operator.agg import Aggregator, TypedAggregator

        if isinstance(op, (Aggregator, TypedAggregator)):
            return _reduce_aggregator(self, op, axis, keepdims)
        return _reduce_expr(self, op, axis, keepdims)

    # Contractions
    def matmul(self, other, op=semiring.plus_times):
        """Matrix product with numpy's ``matmul`` rules (also ``X @ Y``).

        The last two axes multiply as matrices, and leading (batch) axes broadcast. A 1-d
        operand is promoted to a matrix (a row on the left, a column on the right), and the
        added axis is removed from the result. Batch axes that both operands have run as one
        product over a block-diagonal embedding.
        """
        return _matmul_expr(self, other, op)

    def _matmul(self, other, op=semiring.plus_times, is_infix=False):
        return _matmul_expr(self, other, op)

    def tensordot(self, other, axes=2, op=semiring.plus_times):
        """Contract ``axes`` of this Tensor with ``axes`` of ``other`` (numpy.tensordot).

        ``axes`` is an int N (the last N axes of this Tensor with the first N of ``other``)
        or a pair of axis sequences. The result has this Tensor's free axes, then those of
        ``other``. ``op`` is the semiring; a result position has an entry when at least one
        pair of entries contributes to it. ``other`` may be a Tensor, Matrix, Vector or
        ndarray.

        A contraction of one axis with a 1-d operand (TTV) can run on the stored layout
        without moving the data: one mxv or vxm when the axis is a whole group of the
        layout, or a weighted selector when it lies inside one.
        """
        return _tensordot_expr(self, other, axes, op)

    def mttkrp(self, factors, mode, op=semiring.plus_times):
        """Matricized tensor times Khatri-Rao product for ``mode``: an (I_mode x R) Tensor.

        ``factors`` has one (I_n x R) factor per axis, a Matrix or ndarray; the one for
        ``mode`` is ignored. For a 3-d Tensor and mode 0 this is
        ``einsum("ijk,jr,kr->ir", X, B, C)``. It never forms the Khatri-Rao product: it
        computes one TTM, then one product per remaining axis with an (I_n R x R) embedding
        of that axis's factor.

        With Numba installed, a kernel over the stored arrays runs instead for a Tensor of 3
        or more axes and at least 2^16 entries, with bool, integer, FP32 or FP64 values, full
        FP64 factors and ``plus_times`` (an FP64 result).

        Both ways sum over one axis before multiplying by the next factor, which needs a
        semiring whose multiply commutes and distributes over its monoid (see ``einsum``).
        With other semirings each term multiplies its operands in axis order, as ``einsum``
        does: ``mult(mult(X, F_0), F_1)`` and so on.
        """
        return _mttkrp_expr(self, factors, mode, op)

    def unfold(self, mode, traversal_order="C"):
        """The mode-``mode`` unfolding as a Matrix of shape (I_mode, prod(other sizes)).

        ``traversal_order`` is the order in which the columns traverse the other axes. With
        "C" (as in numpy and TensorLy) the last of them varies fastest, as
        ``np.moveaxis(X, mode, 0).reshape(I_mode, -1)``. With "F" (as in Kolda and Bader) the
        first of them varies fastest. "c", "f" and "fortran" are accepted too.
        """
        mode = _normalize_axis(mode, self.ndim)
        others = tuple(a for a in range(self.ndim) if a != mode)
        if traversal_order in {"F", "f", "fortran"}:
            others = others[::-1]
        elif traversal_order not in {"C", "c"}:
            raise ValueError(f"traversal_order must be 'C' or 'F', not {traversal_order!r}")
        target = tl.as_layout(((mode,), others), self._shape)
        M, _ = tl.relayout(self._M, self._shape, self._layout, target)
        return M.dup() if M is self._M else M

    def reduce_scalar(self, op=monoid.plus, *, allow_empty=True):
        """Reduce all entries to a Scalar with the monoid ``op`` or an aggregator.

        An aggregator gives the value ``reduce(op)`` has over every axis (``first`` and
        ``last`` in C order) and, as for Matrix, needs ``allow_empty=True`` unless it is made
        of a monoid alone.
        """
        probe = self._M.reduce_scalar(op, allow_empty=allow_empty)
        if probe.op.opclass == "Aggregator" and probe.op.parent._monoid is None:
            # An aggregator as an expression's op would compute the expression itself, from
            # the stored Matrix, so this one has none: its recipe reduces the Tensor
            return ScalarExpression(
                "reduce_scalar",
                None,
                [self, _reduce_scalar_aggregator_recipe, (self, probe.op)],
                op=None,
                dtype=probe.dtype,
                expr_repr=f"{{0.name}}.reduce_scalar({probe.op})",
                is_cscalar=False,  # (allow_empty=False raised above, as for Matrix)
            )
        return ScalarExpression(
            "reduce_scalar",
            None,
            [self, _reduce_scalar_recipe, (self, probe.op, allow_empty)],
            op=probe.op,
            dtype=probe.dtype,
            expr_repr="{0.name}.reduce_scalar({op})",
            is_cscalar=not allow_empty,
        )

    def sum(self, axis=None, *, keepdims=False):
        return _reduce_expr(self, monoid.plus, axis, keepdims, name="sum")

    def prod(self, axis=None, *, keepdims=False):
        return _reduce_expr(self, monoid.times, axis, keepdims, name="prod")

    def min(self, axis=None, *, keepdims=False):
        return _reduce_expr(self, monoid.min, axis, keepdims, name="min")

    def max(self, axis=None, *, keepdims=False):
        return _reduce_expr(self, monoid.max, axis, keepdims, name="max")

    def any(self, axis=None, *, keepdims=False):
        """Whether any stored value along ``axis`` is true (nonzero); missing stays missing."""
        return _reduce_expr(self, monoid.lor[BOOL], axis, keepdims, name="any", cast=BOOL)

    def all(self, axis=None, *, keepdims=False):
        """Whether every stored value along ``axis`` is true (nonzero)."""
        return _reduce_expr(self, monoid.land[BOOL], axis, keepdims, name="all", cast=BOOL)

    # Updates
    def _update(self, expr, mask=None, accum=None, replace=False, input_mask=None, *, opts):
        if input_mask is not None:
            raise TypeError("input_mask is not supported for Tensor")
        if isinstance(expr, _TensorInfixExpr):
            # C << (X | Y), (X & Y) or (X @ Y) resolve as for Matrix: lor, land or the
            # default semiring. | and & on dtypes other than BOOL need an operator and raise
            expr = expr._to_expr()
        updater = Updater(self, mask=mask, accum=accum, replace=replace, opts=opts)
        if isinstance(expr, TensorExpression):  # (an extraction too, as for Matrix)
            expr.args[-2](updater, *expr.args[-1])
        elif type(expr) is Tensor:
            _store(updater, expr._M, expr._shape, expr._layout, share=expr)
        elif _is_scalar_like(expr):
            _fill(updater, expr)
        else:
            hint = ""
            if output_type(expr) in {Matrix, Vector, TransposedMatrix}:
                hint = " Use Tensor.from_matrix or Tensor.from_vector first."
            raise TypeError(
                f"Assignment value must be a Tensor, TensorExpression or scalar, not "
                f"{type(expr)}.{hint}"
            )


def _value_array(cont, dtype, stack):
    """The value array of an unloaded Container as a numpy view, valid until ``stack`` closes
    (None when it is empty).
    """
    return stack.enter_context(tl._VectorArray(cont.x, np.dtype(dtype.np_type))).array


def _map_values_coo(func, tensors, dtype):
    coords = None
    arrays = []
    for T in tensors:
        idx, vals = T.to_coo()
        if coords is None:
            coords = idx
        arrays.append(vals)
    with np.errstate(all="ignore"):
        result = np.asarray(func(*arrays), dtype=dtype.np_type)
    if result.ndim == 0:
        result = np.broadcast_to(result, coords[0].shape if coords else (1,))
    return Tensor.from_coo(coords, result, dtype, shape=tensors[0]._shape)


def _ewise_infix(left, right, op, kind):
    ltensor = _as_tensor(left, "infix operator")
    rtensor = _as_tensor(right, "infix operator")
    if ltensor is not None and rtensor is not None:
        if kind == "add":
            return ltensor.ewise_add(rtensor, op)
        if kind == "union":
            return ltensor.ewise_union(rtensor, op, False, False)
        return ltensor.ewise_mult(rtensor, op)
    if ltensor is not None and _is_scalar_like(right):
        return ltensor.apply(op, right=right)
    if _is_scalar_like(left) and rtensor is not None:
        return rtensor.apply(op, left=left)
    return NotImplemented


def _binary_op(name):
    # Looked up when used: without Numba some (floordiv) are UDFs and cannot be compiled
    if name.startswith("numpy."):
        return getattr(binary.numpy, name[6:])
    return getattr(binary, name)


def _make_infix(name, kind):
    def forward(self, other):
        return _ewise_infix(self, other, _binary_op(name), kind)

    def reflected(self, other):
        return _ewise_infix(other, self, _binary_op(name), kind)

    def inplace(self, other):
        if name == "plus" and _accumulate(self, other, binary.plus):
            return self
        expr = _ewise_infix(self, other, _binary_op(name), kind)
        if expr is NotImplemented:
            raise TypeError(f"unsupported operand type for in-place op: {type(other)}")
        self << expr
        return self

    return forward, reflected, inplace


def _accumulate(self, other, op, name=None):
    """``self(op) << other``, as Matrix's ``+=``, ``|=`` and ``^=`` update with an operand of
    its kind, so an expression operand (an infix one too) needs no autocompute; ``name`` (the
    method) makes it BOOL only. False for an operand that is not a Tensor value of this
    Tensor's shape (a Matrix, a scalar, a shape that broadcasts), which the caller computes.
    """
    if output_type(other) is not Tensor or other.shape != self._shape:
        return False
    if name is not None:
        _require_bool(other.dtype, name)
    self(op) << other
    return True


def _require_bool(dtype, name):
    # Matrix's messages for `^=`, `|=` and `&=` of other dtypes
    sym, how = {
        "__ixor__": ("^=", "ewise_add, the union"),
        "__ior__": ("|=", "ewise_add, the union"),
        "__iand__": ("&=", "ewise_mult, the intersection"),
    }[name]
    if dtype != BOOL:
        raise TypeError(
            f"The {name} infix operator, `x {sym} y`, is not supported for {dtype.name} dtype.  "
            f"It is only supported for BOOL dtype (and it uses {how})."
        )


# As for Matrix: `+` is the union, `-` the union with 0 for a missing side, and the others
# (comparisons included) the intersection. (`^` is below: BOOL only.)
_INFIX = {
    "add": ("plus", "add"),
    "sub": ("minus", "union"),
    "mul": ("times", "mult"),
    "truediv": ("truediv", "mult"),
    "floordiv": ("floordiv", "mult"),
    "mod": ("numpy.mod", "mult"),
    "pow": ("pow", "mult"),
}
_COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")


def _element_shape(dtype):
    """The shape of one element: an array UDT's subarray shape, else ``()``."""
    if dtype._is_udt and (sub := dtype.np_type.subdtype) is not None:
        return sub[1]
    return ()


def _tensor_from_pickle(M, shape, rows, cols, pinned, name):
    """The Tensor that ``Tensor.__reduce__`` pickled, over its unpickled Matrix."""
    if not tl.is_by_row(M):
        # A guard: Matrix.__reduce__ keeps the orientation (even under a global by_col
        # format), so this does not run today
        M.ss.config["format"] = "by_row"
    return Tensor._from_M(M, shape, Layout(rows, cols), pinned=pinned, name=name)


class TensorExpression(BaseExpression):
    """A lazy Tensor result. Compute it with ``.new()`` or ``T(...) << expr``."""

    __slots__ = ("_shape",)
    output_type = Tensor
    _is_tensor = True
    # As for a Tensor and Matrix expressions: `assert X == Y` must raise, not pass on an object
    __bool__ = Tensor.__bool__

    def __init__(self, method_name, func, expr_args, func_args, *, dtype, shape, op, expr_repr):
        super().__init__(
            method_name,
            None,
            [*expr_args, func, func_args],
            op=op,
            dtype=dtype,
            expr_repr=expr_repr,
        )
        self._shape = shape

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return math.prod(self._shape)

    def construct_output(self, dtype=None, *, layout=None, name=None):
        return Tensor(self.dtype if dtype is None else dtype, self._shape, layout=layout, name=name)

    def new(self, dtype=None, *, mask=None, layout=None, name=None, **opts):
        """Compute into a new Tensor (in ``layout`` if given, which is then pinned)."""
        if (
            mask is None
            and layout is None
            and self._value is not None
            and (dtype is None or self._value.dtype == dtype)
        ):
            rv = self._value
            if name is not None:
                rv.name = name
            self._value = None
            return rv
        output = self.construct_output(dtype, layout=layout, name=name)
        if mask is None:
            updater = output(**opts)
        else:
            # The output starts empty, so masking with replace gives the same result and
            # lets the output take the result's layout; a replace given is taken in its place
            opts.pop("replace", None)
            updater = output(mask=mask, replace=True, **opts)
        self.args[-2](updater, *self.args[-1])
        return output

    dup = new

    def __repr__(self):
        return (
            f"gb.TensorExpression  shape {self._shape}  dtype {self.dtype}\n"
            f"{self._format_expr()}"
        )

    _get_value = automethods._get_value

    @property
    def nvals(self):
        return self._get_value("nvals")

    @property
    def layout(self):
        return self._get_value("layout")

    def to_coo(self, dtype=None, *, indices=True, values=True, sort=True):
        return self._get_value().to_coo(dtype, indices=indices, values=values, sort=sort)

    def isequal(self, other, *, check_dtype=False):
        return self._get_value().isequal(other, check_dtype=check_dtype)

    @property
    def T(self):
        return self._get_value("T")

    @property
    def mT(self):
        return self._get_value("mT")

    def __getitem__(self, keys):
        return self._get_value("__getitem__")(keys)


class TensorIndexExpr(TensorExpression):
    """``T[idx]``: an extraction (``.new()``, or an operand), or the target of an assignment.

    It receives ``T[idx] << value`` and ``T[idx](mask, accum, replace) << value``, with a mask
    of the region's shape (GxB_subassign).
    """

    __slots__ = ("_parent", "_keys")

    def __lshift__(self, value):
        self._parent()._assign(self._keys, value, is_submask=False)

    def update(self, value):
        self._parent()._assign(self._keys, value, is_submask=False)

    def __call__(self, *args, **kwargs):
        from .tensor_index import TensorAssigner

        updater = self._parent(*args, **kwargs)
        return TensorAssigner(
            updater, self._keys, is_submask=updater.kwargs.get("mask") is not None
        )


def _computed(name):
    """``TensorExpression.name``: the Tensor method on the computed value, as Matrix
    expressions have their Matrix's methods: with ``gb.config.set(autocompute=True)``,
    ``(X * X).sum()``; otherwise a TypeError that says to call ``.new()`` first.
    """

    def method(self, *args, **kwargs):
        return self._get_value(name)(*args, **kwargs)

    method.__name__ = method.__qualname__ = name
    method.__doc__ = getattr(Tensor, name).__doc__
    return method


# (not ``dup``: an expression's ``dup`` is ``new``)
for _name in (
    # conversions
    "to_dense", "to_matrix", "to_vector", "to_scalar", "to_matrices", "to_pydata_sparse",
    "to_scipy_sparse", "isclose",
    "__contains__", "__iter__", "get",
    # shape operations
    "permute_dims", "expand_dims", "squeeze", "reshape", "ravel", "flatten", "pad",
    # operations
    "ewise_add", "ewise_mult", "ewise_union", "apply", "select", "reduce", "reduce_scalar",
    "sum", "prod", "min", "max", "any", "all", "tensordot", "matmul", "mttkrp", "unfold",
):  # fmt: skip
    setattr(TensorExpression, _name, _computed(_name))
del _name


class _TensorInfixExpr(InfixExprBase):
    """``X | Y``, ``X & Y`` or ``X @ Y`` waiting for an operator, as in ``binary.plus(X | Y)``
    or ``semiring.min_plus(X @ Y)``. Used on its own (``.new()``, ``C << ...``, an operand),
    as for Matrix: ``X | Y`` and ``X & Y`` are lor and land of BOOL Tensors and raise for
    other dtypes, and ``X @ Y`` uses the default semiring.
    """

    __slots__ = ()
    output_type = TensorExpression
    __bool__ = Tensor.__bool__  # (as Matrix infix expressions: `assert (X | Y) == A` raises)

    def __init__(self, left, right):
        # A Matrix, Vector or ndarray operand of a Tensor follows Tensor rules
        left = self._operand(left)
        right = self._operand(right)
        if left is None or right is None:
            raise TypeError(f"Bad types for `{self._infix}`: {type(left)}, {type(right)}")
        super().__init__(left, right)
        # Mismatched shapes raise here, as for Matrix
        self._validate()

    def _operand(self, x):
        return _as_tensor(x, self._infix)

    def _validate(self):
        self._to_expr()

    @property
    def shape(self):
        return self._to_expr().shape

    @property
    def ndim(self):
        return len(self.shape)

    def new(self, dtype=None, *, mask=None, layout=None, name=None, **opts):
        return self._to_expr().new(dtype, mask=mask, layout=layout, name=name, **opts)

    def __repr__(self):
        return f"gb.Tensor infix expression\n{self._format_expr()}"

    def __getattr__(self, name):
        # As for Matrix: a TensorExpression's methods (``to_dense``, ...) on the expression
        if name.startswith("_") or not hasattr(TensorExpression, name):
            raise AttributeError(name)
        return getattr(self._to_expr(), name)


class _TensorEwiseInfixExpr(_TensorInfixExpr):
    """``X | Y`` or ``X & Y``. As for Matrix, an operand of the same kind makes a chain,
    ``X | Y | Z``, which an operator folds left to right (``monoid.min(X | Y | Z)``), and the
    other kind raises (``X | Y & Z``, which Python groups as ``X | (Y & Z)``).
    """

    __slots__ = ()

    def _operand(self, x):
        if isinstance(x, _TensorEwiseInfixExpr):
            if x.method_name != self.method_name:
                raise TypeError(
                    f"Cannot mix `{self._infix}` ({self.method_name}) into an `{x._infix}` "
                    f"({x.method_name}) infix chain due to Python operator precedence. Use "
                    "explicit method calls instead."
                )
            return x
        return _as_tensor(x, self._infix)

    def _chained(self):
        return isinstance(self.left, _TensorInfixExpr) or isinstance(self.right, _TensorInfixExpr)

    def _call_left(self, method_name, *args, **kwargs):
        # op(X | Y | Z): op(op(X | Y).new() | Z), as Matrix folds a chain
        left, right = self.left, self.right
        if isinstance(left, _TensorInfixExpr):
            left = left._call_left(method_name, *args, **kwargs).new()
        if isinstance(right, _TensorInfixExpr):
            right = right._call_left(method_name, *args, **kwargs).new()
        return getattr(left, method_name)(right, *args, **kwargs)

    def _leaf_dtypes(self):
        for x in (self.left, self.right):
            yield from x._leaf_dtypes() if isinstance(x, _TensorInfixExpr) else (x.dtype,)

    def _format_expr(self):
        def name(x):
            return x._format_expr() if isinstance(x, _TensorInfixExpr) else x.name

        return f"{name(self.left)} {self._infix} {name(self.right)}"

    def _format_expr_html(self):
        def name(x):
            return x._format_expr_html() if isinstance(x, _TensorInfixExpr) else x._name_html

        return f"{name(self.left)} {self._infix} {name(self.right)}"

    def _validate(self):
        if self._chained():
            # (the operator, when given, checks the dtypes)
            try:
                self.shape  # noqa: B018
            except ValueError:
                raise DimensionMismatch(
                    f"Tensor shapes {self.left.shape} and {self.right.shape} do not broadcast "
                    f"in {self.method_name}"
                ) from None
            return
        # Check shapes and dtypes with `first`, which exists for nearly every dtype pair. The
        # default operator may not exist for these dtypes, and the caller may bring its own,
        # as `monoid.any(X | Y)` does to build a mask union
        try:
            getattr(self.left, self.method_name)(self.right, binary.first)
        except KeyError:
            pass  # (no `first` for this pair of dtypes; the operator call checks)

    @property
    def shape(self):
        # Without building the expression, which | and & refuse for dtypes other than BOOL
        return _broadcast_shapes(self.left.shape, self.right.shape)

    def _to_expr(self):
        if self._expr is None:
            dtypes = list(self._leaf_dtypes())
            if any(dtype != BOOL for dtype in dtypes):
                # As for Matrix (`infix._ewise_add_to_expr`): an operator is needed
                if self._infix == "|":
                    what, how, example = "ewise_add (union)", "LOR", "monoid.plus"
                else:
                    what, how, example = "ewise_mult (intersection)", "LAND", "monoid.times"
                raise TypeError(
                    f"Bad dtypes for `x {self._infix} y`!  Automatic computation of "
                    f"`x {self._infix} y` infix expressions is only valid for BOOL dtypes.  "
                    f"The argument dtypes are {' and '.join(map(str, dtypes))}.\n\n"
                    f"When auto-computed for boolean dtypes, `x {self._infix} y` performs "
                    f"{what} using {how}.\n\nTypical usage is to create an "
                    f"{self.method_name} expression such as `{example}(x {self._infix} y)`."
                )
            op = binary.lor if self.method_name == "ewise_add" else binary.land
            self._expr = self._call_left(self.method_name, op)
        return self._expr


class TensorEwiseAddExpr(_TensorEwiseInfixExpr):
    __slots__ = ()
    method_name = "ewise_add"
    _infix = "|"


class TensorEwiseMultExpr(_TensorEwiseInfixExpr):
    __slots__ = ()
    method_name = "ewise_mult"
    _infix = "&"


class TensorMatMulExpr(_TensorInfixExpr):
    __slots__ = ()
    method_name = "matmul"
    _infix = "@"


def _infix_or(self, other):
    return TensorEwiseAddExpr(self, other)


def _infix_ror(self, other):
    return TensorEwiseAddExpr(other, self)


def _infix_and(self, other):
    return TensorEwiseMultExpr(self, other)


def _infix_rand(self, other):
    return TensorEwiseMultExpr(other, self)


def _infix_matmul(self, other):
    return TensorMatMulExpr(self, other)


def _xor_bool(expr):
    # As for Matrix: `x ^ y` is the union with lxor, for BOOL only
    if expr is not NotImplemented and expr.dtype != BOOL:
        raise TypeError(
            f"The __xor__ infix operator, `x ^ y`, is not supported for {expr.dtype.name} dtype."
            "  It is only supported for BOOL dtype (and it uses ewise_add, the union)."
        )
    return expr


def _infix_xor(self, other):
    return _xor_bool(_ewise_infix(self, other, binary.lxor, "add"))


def _infix_rxor(self, other):
    return _xor_bool(_ewise_infix(other, self, binary.lxor, "add"))


def _infix_in_place(op, kind, name):
    # As for Matrix, `X |= Y`, `X &= Y` and `X ^= Y` update X (BOOL only); `|=` and `^=` with a
    # Tensor value of X's shape accumulate it
    def in_place(self, other):
        if kind == "add" and _accumulate(self, other, op, name):
            return self
        expr = _ewise_infix(self, other, op, kind)
        if expr is NotImplemented:
            raise TypeError(f"unsupported operand type for in-place op: {type(other)}")
        _require_bool(expr.dtype, name)
        self << expr
        return self

    return in_place


def _infix_rmatmul(self, other):
    return TensorMatMulExpr(other, self)


# On infix expressions too, as for Matrix (`(X | Y) ^ A`): a Matrix's reflected operator hands a
# Tensor operand back, so without them `(X | Y) op A` raised and `(X | Y) == A` was a bool
for _cls in (Tensor, TensorExpression, _TensorInfixExpr):
    for _name, (_op, _kind) in _INFIX.items():
        _fwd, _ref, _inp = _make_infix(_op, _kind)
        setattr(_cls, f"__{_name}__", _fwd)
        setattr(_cls, f"__r{_name}__", _ref)
        if _cls is Tensor:
            setattr(_cls, f"__i{_name}__", _inp)
    for _name in _COMPARISONS:
        # Set after the class body, as for Matrix, so Tensors stay hashable
        setattr(_cls, f"__{_name}__", _make_infix(_name, "mult")[0])
    _cls.__or__ = _infix_or
    _cls.__ror__ = _infix_ror
    _cls.__and__ = _infix_and
    _cls.__rand__ = _infix_rand
    _cls.__matmul__ = _infix_matmul
    _cls.__rmatmul__ = _infix_rmatmul
    _cls.__xor__ = _infix_xor
    _cls.__rxor__ = _infix_rxor
    # -X, abs(X) and ~X (BOOL) as for Matrix: apply ainv, abs or lnot
    _cls.__neg__ = infixmethods.__neg__
    _cls.__abs__ = infixmethods.__abs__
    _cls.__invert__ = infixmethods.__invert__
    # numpy defers `ndarray op T` to the Tensor's reflected operator
    _cls.__array_ufunc__ = None
del _name, _op, _kind, _fwd, _ref, _inp, _cls

Tensor.__ixor__ = _infix_in_place(binary.lxor, "add", "__ixor__")
Tensor.__ior__ = _infix_in_place(binary.lor, "add", "__ior__")
Tensor.__iand__ = _infix_in_place(binary.land, "mult", "__iand__")
utils._output_types[Tensor] = Tensor
utils._output_types[TensorExpression] = Tensor
utils._output_types[TensorIndexExpr] = Tensor  # (so op(T[i]) and -T[i] apply, as for Matrix)
for _cls in (TensorEwiseAddExpr, TensorEwiseMultExpr, TensorMatMulExpr):
    utils._output_types[_cls] = Tensor
del _cls
utils._tensor_types.add(Tensor)


class _TensorSS:
    __slots__ = ("_parent",)

    def __init__(self, parent):
        self._parent = parent

    @property
    def format(self):
        """The SuiteSparse format of the stored Matrix, which is always stored by row."""
        return self._parent._M.ss.format

    @property
    def is_iso(self):
        return self._parent._M.ss.is_iso

    @property
    def matrix(self):
        """The stored Matrix itself; use it read-only.

        Changes made through it reach this Tensor and its views, which share its storage (and
        a ``dup()`` taken before); a ``dup()`` or a Tensor assigned from it later takes its
        own copy. The Tensor's own next in-place change copies the data first.
        """
        parent = self._parent
        parent._store.exported = True
        tl.mark_handed_out(parent._M)
        return parent._M


# ---------------------------------------------------------------------------------------------
# Storing a result: masks, accumulators and the output layout


def _materialize(src):
    out = tl.new_matrix(src.dtype, src._nrows, src._ncols)
    out << src
    return out


def _output_mask(updater):
    """The update's mask as a mask of a Tensor.

    A mask of a Matrix or Vector with the output's shape becomes the same mask of that
    operand as a Tensor; mask combinations such as ``T.S & A.V`` make these. A mask of
    another shape raises, since masks do not broadcast.
    """
    mask = updater.kwargs.get("mask")
    if mask is None or type(mask.parent) is Tensor:
        return mask
    parent = _as_tensor(mask.parent, "mask")
    if parent is None or parent._shape != updater.parent._shape:
        raise TypeError(
            f"A Tensor needs a Tensor mask (or one of a Matrix or Vector of its shape, "
            f"{updater.parent._shape}); got a mask of {type(mask.parent).__name__}"
        )
    mask = type(mask)(parent)
    updater.kwargs["mask"] = mask
    return mask


def _mask_in_layout(mask, shape, layout, nthreads):
    parent = mask.parent  # (a Tensor: _output_mask converts a Matrix or Vector mask)
    if parent._shape != shape:
        raise DimensionMismatch(f"mask shape {parent._shape} does not match {shape}")
    M = parent._M
    if parent._layout != layout:
        M, _ = tl.relayout(M, shape, parent._layout, layout, nthreads=nthreads)
    return type(mask)(M)


def _fixed_layout(updater):
    """The layout an update must end in, or None if the target may adopt another one."""
    target = updater.parent
    kw = updater.kwargs
    if (
        target._pinned
        or kw.get("accum") is not None
        or (kw.get("mask") is not None and not kw.get("replace", False))
    ):
        # Old values can survive (accum, or a mask without replace), or the user chose it.
        return target._layout
    return None


def _store(updater, src, shape, layout, *, fresh=False, share=None):
    """Store ``src`` (a Matrix or MatrixExpression in ``layout``) into the updater's target.

    The mask and accumulator apply only here, on the last step. ``fresh`` means ``src`` is a
    temporary Matrix the target may adopt; ``share`` is a Tensor whose stored Matrix ``src``
    is, which the target may share (copy-on-write) instead of copying.
    """
    target = updater.parent
    if target._shape != shape:
        raise DimensionMismatch(f"Tensor shapes do not match: {target._shape} and {shape}")
    kw = updater.kwargs
    mask = _output_mask(updater)
    accum = kw.get("accum")
    replace = kw.get("replace", False)
    opts = updater.opts
    nthreads = opts.get("nthreads")
    L = _fixed_layout(updater)
    if L is None:
        L = layout
        if mask is not None and mask.parent._layout != layout:
            mparent = mask.parent
            # Move whichever is smaller, the result or the mask.
            if isinstance(src, Matrix) and src._nvals < mparent._M._nvals:
                L = mparent._layout
    if layout != L:
        if not isinstance(src, Matrix):
            src = _materialize(src)
        src, _ = tl.relayout(src, shape, layout, L, nthreads=nthreads)
        fresh = True
        share = None
    if mask is not None:
        mask = _mask_in_layout(mask, shape, L, nthreads)
    nrows = tl.prod(shape, L.rows)
    ncols = tl.prod(shape, L.cols)
    if mask is None and accum is None:
        if src.dtype == target.dtype:
            if share is not None:
                target._share(share)
                return
            if fresh:
                target._set_M(src, L)
                return
        if target._layout == L and not target._shared():
            target._M(**opts) << src
            return
        out = tl.new_matrix(target.dtype, nrows, ncols)
        out(**opts) << src
        target._set_M(out, L)
        return
    if target._layout != L:
        # Only with a mask and replace on an unpinned target: no old value survives.
        out = tl.new_matrix(target.dtype, nrows, ncols)
        out(mask=mask, replace=replace, **opts) << src
        target._set_M(out, L)
        return
    target._own()
    target._M(mask=mask, accum=accum, replace=replace, **opts) << src


def _fill(updater, value):
    target = updater.parent
    kw = updater.kwargs
    mask = _output_mask(updater)
    accum = kw.get("accum")
    replace = kw.get("replace", False)
    opts = updater.opts
    L = target._layout
    if mask is not None:
        mask = _mask_in_layout(mask, target._shape, L, opts.get("nthreads"))
    if mask is None and accum is None:
        out = tl.new_matrix(target.dtype, target._M._nrows, target._M._ncols)
        out(**opts) << value
        target._set_M(out, L)
        return
    target._own()
    target._M(mask=mask, accum=accum, replace=replace, **opts) << value


def _broadcast_shapes(*shapes):
    """The shape numpy's ``broadcast_shapes`` returns, in Python ints. numpy refuses a result
    of 2^63 positions or more, since its size is an intp, and a Tensor can be that large
    (FROSTT's NELL-1 has 1.6e20 positions). Raises ValueError when the shapes do not
    broadcast.
    """
    ndim = max((len(s) for s in shapes), default=0)
    out = [1] * ndim
    for s in shapes:
        for a, n in enumerate(s, ndim - len(s)):
            if n != 1:
                if out[a] not in {1, n}:
                    raise ValueError(f"shapes {shapes} do not broadcast")
                out[a] = int(n)
    return tuple(out)


def _flipped(op):
    """The typed op ``flipped`` with ``flipped(y, x) == op(x, y)``, for a product that takes
    the operands in the other order; or None. Only a flip of the same kind and result type
    computes the same values: pow's flip is rpow, a Numba UDF that wraps on integer overflow
    where GraphBLAS's pow saturates (and that returns INT8 for BOOL).
    """
    flip = getattr(op, "commutes_to", None)
    if flip is None or type(flip) is not type(op) or flip.return_type != op.return_type:
        return None
    return flip


def _same_layout(a, b):
    """The stored Matrices of ``a`` and ``b`` in ``a``'s layout. (The callers compare Tensors
    with equally many entries, so moving either one costs the same.)
    """
    if a._layout == b._layout:
        return a._M, b._M
    return a._M, tl.relayout(b._M, b._shape, b._layout, a._layout)[0]


def _choose_layout(updater, operands, result_nvals):
    """The layout to compute a same-shape op in: the candidate (an operand's layout, the
    fixed output layout, or the mask's) with the least estimated relayout cost.
    """
    fixed = _fixed_layout(updater)
    mask = _output_mask(updater)
    mlayout = None
    if mask is not None and mask.parent._shape == updater.parent._shape:
        # (a mask of another shape raises when stored)
        mlayout = mask.parent._layout
    layouts = {t._layout for t in operands}
    if fixed is not None:
        layouts.add(fixed)
    if mlayout is not None:
        layouts.add(mlayout)
    if len(layouts) == 1:
        if census.on:
            census.note("ewise.layout", "one layout")
        return layouts.pop()
    shape = operands[0]._shape
    nthreads = _nthreads(updater)
    # Ties go to the larger operand's layout.
    ops = sorted(operands, key=lambda t: -t._M._nvals)
    candidates = [t._layout for t in ops]
    if fixed is not None:
        candidates.append(fixed)
    if mlayout is not None:
        candidates.append(mlayout)
    best = None
    costs = []
    for L in candidates:
        cost = sum(tl.relayout_cost(shape, t._layout, L, t._M._nvals, nthreads) for t in ops)
        final = L if fixed is None else fixed
        if fixed is not None:
            cost += tl.relayout_cost(shape, L, fixed, result_nvals, nthreads)
        if mlayout is not None:
            cost += tl.relayout_cost(shape, mlayout, final, mask.parent._M._nvals, nthreads)
        costs.append(cost)
        if best is None or cost < best[0]:
            best = (cost, L)
    if census.on:
        labels = [f"operand {k}" for k in range(len(ops))]
        labels += ["output"] * (fixed is not None) + ["mask"] * (mlayout is not None)
        i = census.choose("ewise.layout", costs, labels, candidates.index(best[1]))
        return candidates[i]
    return best[1]


def _in_layout(t, layout, nthreads):
    if t._layout == layout:
        return t._M
    return tl.relayout(t._M, t._shape, t._layout, layout, nthreads=nthreads)[0]


def _unloadable(t, M):
    """``M``, or a copy of it if it is ``t``'s stored Matrix and that Matrix was handed out
    (``to_matrix(copy=False)``, ``ss.matrix``, ``from_matrix(copy=False)``), so the caller may
    hold it. Callers unload ``M`` into a Container while they work; until they load it back,
    ``M`` reads as empty to every other reader, in other threads too.

    Another Tensor that shares the store (a view, a ``dup``) is not a reason to copy: the user
    guide says not to use those from two threads at once, and code that takes a copy-on-write
    ``dup`` before deferred work would pay a copy on every call.
    """
    copy = M is t._M and t._store.exported
    if census.on:
        census.note("unload", "copy: handed out" if copy else "in place")
    return M.dup() if copy else M


# The default split puts as many axes in the rows as the data fills. A row group indexes only
# its nonempty rows (h), so selectors and expansions over it scale with the data, while a
# column group costs per position (NELL-2's (0|1,2) has a column group of 2.6e8 positions).
# Rows cost too: a hypersparse row costs a hash lookup in ewise and mxm, about 19 / 130 ns at
# 8 / 1 threads, and a sparse row about 3 / 16 ns. (In Zipf's (0,1|2), with 4.3 entries per
# row, X + Y took 53 ms against 9.6 in (0|1,2).) So rows must have MIN_ROW_ENTRIES entries
# each, or MIN_HYPER_ROW_ENTRIES when they would be hypersparse (NELL-2's have 228 each).
MIN_ROW_ENTRIES = 1.5
MIN_HYPER_ROW_ENTRIES = 32
FULL_ROW_ENTRIES = tl.FULL_ROW_ENTRIES
# The sampled check costs about 0.3 ms; the exact one about 1.1 ns per entry (ravel, order
# check and count), so sorted input is sampled only past 2^23 entries
_SPLIT_SAMPLE = 2**14
_SPLIT_SAMPLE_PAST = 2**23


def _rows_ok(nvals, nonempty, positions, narrower_cols):
    """Whether ``nvals`` entries in ``nonempty`` of ``positions`` rows make rows worth having.

    Thin sparse rows (under FULL_ROW_ENTRIES each) cost about 2x in ewise (u6, 1.6 per row:
    X + Y 3.9 ms vs 1.5), so they pay off only when the alternative, one axis fewer in the
    rows, has a column group of more positions than entries (2.6x then).
    """
    hyper = nonempty * 16 < positions  # SuiteSparse's default hyper switch is 1/16
    if hyper:
        return nvals >= MIN_HYPER_ROW_ENTRIES * nonempty
    if nvals >= FULL_ROW_ENTRIES * nonempty:
        return True
    return nvals >= MIN_ROW_ENTRIES * nonempty and narrower_cols > nvals


def _data_split_layout(coords, shape, n):
    """``(layout, rows, settle)`` for a layout chosen from the data: the identity axis order,
    split at the largest p whose rows each have enough entries (``_rows_ok``).

    ``rows`` is the raveled row index for the build to reuse, or None. A sample of the row
    keys rejects thin splits cheaply; its distinct count can only err low, toward rows that
    look full. The sample is used for large input, and for unsorted input, whose exact count
    would need a sort. Sorted input (C order, the common case) is judged exactly from its row
    keys. Unsorted input is built at the split the sample allows, and ``settle=True`` asks the
    caller to move the split afterwards if the rows are too thin (``_settle_split``).
    """
    ndim = len(shape)
    seq = tuple(range(ndim))
    if math.prod(shape) >= tl.MAX_GROUP:
        # SuiteSparse's reshape refuses 2^60 positions or more in total, so no split can
        # move after the build; keep the shape-based rule
        if census.on:
            census.note("layout.default", "past 2^60: shape rule", ndim=ndim, nvals=n)
        return tl.default_layout(shape, n), None, False
    sample = np.random.default_rng(0).integers(0, n, min(n, _SPLIT_SAMPLE))
    sampled_out = 0  # splits the sample rejected

    def thin_by_sample(p, positions, narrower_cols):
        nonlocal sampled_out
        low = _sampled_nonempty_rows(coords, shape, seq[:p], n, sample)
        thin = not _rows_ok(n, low, positions, narrower_cols)
        sampled_out += thin
        return thin

    def chosen(choice, p):
        if census.on:
            census.note("layout.default", choice, ndim=ndim, nvals=n, split=p,
                        sampled_out=sampled_out)  # fmt: skip

    # (Below 2^60 positions in all, every split is valid.)
    for p in range(ndim - 1, 0, -1):
        positions = tl.prod(shape, seq[:p])
        if positions * FULL_ROW_ENTRIES <= n:
            chosen("full enough by shape", p)
            return Layout(seq[:p], seq[p:]), None, False  # full enough even if all nonempty
        narrower_cols = tl.prod(shape, seq[p - 1 :])
        large = n > _SPLIT_SAMPLE_PAST
        if large and thin_by_sample(p, positions, narrower_cols):
            continue
        keys = tl.ravel(coords, shape, seq[:p], n=n)
        if not np.all(keys[1:] >= keys[:-1]):
            if not large and thin_by_sample(p, positions, narrower_cols):
                continue
            chosen("unsorted: sampled, settled after", p)
            return Layout(seq[:p], seq[p:]), keys, True
        nonempty = int(np.count_nonzero(keys[1:] != keys[:-1])) + 1
        if _rows_ok(n, nonempty, positions, narrower_cols):
            chosen("sorted: exact count", p)
            return Layout(seq[:p], seq[p:]), keys, False
    chosen("no split full enough: p = 1", 1)
    return Layout(seq[:1], seq[1:]), None, False


def _sampled_nonempty_rows(coords, shape, row_axes, n, sample):
    """A low estimate of the distinct row keys: the distinct count d in a sample of s
    entries, solving D * (1 - exp(-s / D)) = d (rows of equal size; skewed rows give less).
    """
    keys = np.sort(tl.ravel([c[sample] for c in coords], shape, row_axes))
    s = sample.size
    d = int(np.count_nonzero(keys[1:] != keys[:-1])) + 1  # np.unique is 3x slower
    if d >= s:
        return n
    lo, hi = float(d), float(n)
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid * -math.expm1(-s / mid) < d:
            lo = mid
        else:
            hi = mid
    return lo


def _settle_split(M, shape, layout):
    """Move the split left, one reshape at a time, while the rows are too thin
    (``_rows_ok``, with the nonempty rows counted through the Container).
    """
    seq, p = layout.state
    nvals = M._nvals
    while p > 1 and not _rows_ok(
        nvals, tl.count_nonempty_rows(M), tl.prod(shape, seq[:p]), tl.prod(shape, seq[p - 1 :])
    ):
        q = p - 1
        M = tl.reshape_owned(M, tl.prod(shape, seq[:q]), tl.prod(shape, seq[q:]))
        p = q
    return M, Layout(seq[:p], seq[p:])


def _healthy(M, shape, layout):
    """Move an empty column group (an n x 1 Matrix, stored as n rows of one entry at most) to
    the default split, by one reshape (see "Choosing a default layout" in
    ai-notes/tensor/design.md).

    An empty row group is left alone: one row with every entry costs 12 bytes per entry, as
    a Vector does, and SuiteSparse runs ewise, apply and selector products on it as fast as
    on a square Matrix (measured at 1e6 entries), so a reshape there would only add time.
    """
    ndim = len(shape)
    if ndim == 0 or layout.cols or math.prod(shape) >= tl.MAX_GROUP:
        return M, layout
    seq = layout.seq
    nvals = M._nvals
    p = 0 if ndim == 1 else tl.full_split(shape, seq, nvals)  # (valid below 2^60 in all)
    if census.on:
        census.note("layout.healthy", "reshaped an empty column group", ndim=ndim)
    if nvals == 0:
        M = tl.new_matrix(M.dtype, tl.prod(shape, seq[:p]), tl.prod(shape, seq[p:]))
    else:
        M = M.ss.reshape(tl.prod(shape, seq[:p]), tl.prod(shape, seq[p:]))
    return M, Layout(seq[:p], seq[p:])


# Strategy costs in ns, (8 threads, 1 thread), measured 2026-10-20 on (3000, 2000, 10000) at
# 7.7e6 entries. A shape-only selector costs per position of its group, whatever the data;
# one built from the nonempty rows of a hypersparse row group costs per nonempty row.
C_SEL_ENTRY = (0.7, 2.7)
C_SEL_POS = (2.2, 12.0)
C_SEL_BUILD = 15.0  # per position of a selector too big to cache (built with numpy per call)
C_HROW = (75.0, 255.0)  # per nonempty row: build from h, then a hash lookup per row
C_MXV = (0.66, 3.3)
C_VXM = (4.6, 11.4)
C_DIAG = (0.6, 2.1)
# Broadcast by gathering the small side's values onto the stored entries (numpy, one thread):
# per entry when only column coordinates are needed, more when row ids must be expanded; then
# a same-pattern ewise_mult, which pays per row of a hypersparse row group too.
C_GATHER = {"cols": 2.5, "rows": 4.5}
C_EWISE_SAME = (0.9, 5.0)
C_EWISE_HROW = (7.0, 48.0)


def _ti(nthreads):
    return 0 if nthreads > 1 else 1


def _shape_selector_cost(nvals, positions, ti):
    cost = C_SEL_ENTRY[ti] * nvals + C_SEL_POS[ti] * positions
    if positions > tl._matrix_cache.maxweight:
        cost += C_SEL_BUILD * positions
    return cost


def _row_selector_cost(M, positions, ti):
    """Cost of a selector over M's row group: from the nonempty rows when M is hypersparse."""
    nvals = M._nvals
    if tl.stored_format(M) == "hypercsr":
        return C_SEL_ENTRY[ti] * nvals + C_HROW[ti] * tl.nonempty_rows(M)
    return _shape_selector_cost(nvals, positions, ti)


def _rs_cost(shape, seq, q, nvals, ti):
    return tl.rs_cost(shape, seq, q, nvals, ti)


# The TTM engines compile per R on first use, so small tensors keep the products
_TTM_KERNEL_MIN_NNZ = 2**16
# The TTM engines, tried in this order where each runs (all are kept, to measure; tests and
# benchmarks set this to force some):
#   "udt"        one mxv with FP64[R] values (tensor_udt.ttm; JIT on, FP64 plus_times)
#   "numba"      the Numba kernel (tensor_numba.ttm; FP64 plus_times)
#   "products"   one product: in the stored order on hypersparse rows, on the nonempty rows
#                compacted (_ttm_compacted, any type and semiring; NELL-2 mode 2: 1.6-1.7x
#                over the plain product); else after a relayout (_contract). It runs every
#                TTM, so it is also what any list falls back to
_TTM_ENGINES = ("udt", "numba", "products")
# Where both the UDT and the Numba engine run, the UDT one is faster only in the stored order,
# with a hypersparse output (fewer nonempty fibers than SuiteSparse's hyper switch, 1/16) and
# R up to 32. NELL-2 mode 2 at R = 8 / 16 / 32: 77 / 139 / 329 ms against 92 / 174 / 354 at
# 1 thread, 14 / 24 / 55 against 18 / 31 / 62 at 8. It is slower with a bitmap output (u7 at
# R = 16: 25-86 against 27-77 ms at 1 thread, 1.4-1.8x slower at 8), at R = 64, and after a
# relayout (NELL-2 modes 0 and 1: 1.6-1.8x slower).
_TTM_UDT_MAX_R = 32


# The kernels compile per R on first use (about 0.3 s each), so small tensors keep the products
_MTTKRP_KERNEL_MIN_NNZ = 2**16


# The MTTKRP engines, tried in this order where each runs (all are kept, to measure; tests
# and benchmarks set this to force some):
#   "numba"     the Numba kernel (tensor_numba.mttkrp_nd; FP64 plus_times)
#   "udt"       the products, their first step (a TTM over the last axis) by the array-UDT
#               engine (tensor_udt.ttm; JIT on, FP64 plus_times, a full factor)
#   "products"  the GraphBLAS products (two-mxm for 3-d), which run every MTTKRP, so they
#               are also what any list falls back to
# "udt" against "products" (Numba off), R = 16: NELL-2 mode 0 702 -> 142 ms at 1
# thread and 142 -> 29 at 8; u7 82-122 -> 38-77 at 1, the same at 8; NELL-2 modes 1 and 2
# within 3% at 1 thread, 7-13% slower at 8 (load rising to 3.5).
_MTTKRP_ENGINES = ("numba", "udt", "products")


# Past this many listed positions per group, extraction filters the coordinates instead
_MAX_LISTED = 2**26


# ---------------------------------------------------------------------------------------------
# Repr


def _format_tensor(T, mask=None, max_entries=10):
    name = T.name if mask is None else mask.name
    kind = "gb.Tensor" if mask is None else type(mask).__name__
    header = (
        f'"{name}"  nvals {T._M.nvals}  shape {T._shape}  dtype {T.dtype}  '
        f"layout {T._layout._short()}  format {T._M.ss.format}"
    )
    lines = [f"{kind}  {header}"]
    if nvals := T._M.nvals:
        rows, cols, vals = T._M.ss.head(max_entries)
        coords = [None] * T.ndim
        tl.unravel(rows.astype(np.int64), T._shape, T._layout.rows, coords)
        tl.unravel(cols.astype(np.int64), T._shape, T._layout.cols, coords)
        order = "" if T._layout.seq == tuple(range(T.ndim)) else " (storage order)"
        lines.append(f"entries{order}:")
        for i in range(len(vals)):
            idx = tuple(int(c[i]) for c in coords)
            lines.append(f"  {idx}: {vals[i]}")
        if nvals > max_entries:
            lines.append("  ...")
    return "\n".join(lines)


# isort: off
# The operation families, in their own modules. Imported last: they import this module's
# names, and the functions above call theirs at run time. The private names tests and
# benchmarks use stay reachable here (graphblas.core.tensor._ttm_compacted, ...).
from .tensor_shape import (  # noqa: E402 (also re-exports)
    _pad,
    _reshape,
    _reshape_layout,
    _reshape_shape,
)
from .tensor_ewise import (  # noqa: E402, F401 (also re-exports)
    _apply_recipe,
    _bcast_mult,
    _ewise_expr,
    _expand,
    _select_by_comparison_recipe,
    _select_mask_recipe,
    _select_recipe,
)
from .tensor_reduce import (  # noqa: E402, F401 (also re-exports)
    _reduce_aggregator,
    _reduce_expr,
    _reduce_matrix,
    _reduce_scalar_aggregator_recipe,
    _reduce_scalar_recipe,
)
from .tensor_contract import (  # noqa: E402, F401 (also re-exports)
    _contract,
    _orders,
    _matmul_expr,
    _tensordot_expr,
    _ttv,
)
from .tensor_engines import (  # noqa: E402, F401 (also re-exports)
    _as_factor,
    _mttkrp_expr,
    _mttkrp_numba,
    _mttkrp_order,
    _mttkrp_recipe,
    _sampled_fibers,
    _ttm_compacted,
    _ttm_engines,
    _ttm_numba,
    _ttm_udt,
)
from .tensor_einsum import (  # noqa: E402, F401 (also re-exports)
    _einsum_plan,
    einsum,
)
from .tensor_index import (  # noqa: E402, F401 (also re-exports)
    _axis_index,
    _extract_expr,
    _extract_recipe,
    _group_index,
    _scalar_index,
)

# isort: on

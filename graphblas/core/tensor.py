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

import numpy as np

from ..dtypes import FP64, lookup_dtype
from ..exceptions import IndexOutOfBound
from . import tensor_layout as tl
from .base import BaseType
from .matrix import Matrix, TransposedMatrix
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

    def __repr__(self):
        nvals = self._M.nvals
        lines = [
            f'gb.Tensor  "{self.name}"  nvals {nvals}  shape {self._shape}  dtype {self.dtype}'
        ]
        if nvals <= 10:
            coords, values = self.to_coo()
            coords = zip(*(c.tolist() for c in coords), strict=True) if coords else [()]
            lines += [f"  {i}: {x}" for i, x in zip(coords, values, strict=False)]
        return "\n".join(lines)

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

    def to_coo(self, dtype=None):
        """Return ``(indices, values)``: a tuple with one int64 array for each axis, and an array.

        The entries are in C order of their indices.
        """
        T = self if dtype is None else self.dup(dtype)
        coords, values = tl.unravel(T._M, self._shape, self._layout)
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
        values = self._M.to_dense(fill_value, dtype)
        return values.reshape(self._shape + values.shape[2:])

    @classmethod
    def from_matrix(cls, A, *, name=None):
        """Create a 2-d Tensor from a Matrix."""
        if type(A) not in {Matrix, TransposedMatrix}:
            raise TypeError(f"from_matrix needs a Matrix; got {type(A)}")
        return cls._from_matrix(A.dup(), A.shape, Layout((0,), (1,)), name=name)

    def to_matrix(self):
        """Return a 2-d Tensor as a Matrix."""
        if self.ndim != 2:
            raise ValueError(f"to_matrix needs a 2-d Tensor; this one has shape {self._shape}")
        return self._M.dup()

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
        return getattr(self._M, method)(other._M, **kwargs)


_output_types[Tensor] = Tensor


def _unpickle(M, shape, layout, name):
    return Tensor._from_matrix(M, shape, Layout(*layout), name=name)


def _as_tensor(x, within):
    """The Tensor, or a Matrix, Vector or numpy array as a Tensor. A Matrix is copied."""
    if type(x) is Tensor:
        return x
    if type(x) in {Matrix, TransposedMatrix}:
        return Tensor.from_matrix(x)
    if type(x) is Vector:
        return Tensor.from_vector(x)
    if isinstance(x, np.ndarray):
        return Tensor.from_dense(x)
    raise TypeError(f"{within} needs a Tensor, a Matrix, a Vector or an array; got {type(x)}")

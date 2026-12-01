"""The sparse interchange extension, ``xp.sparse`` (a prototype of data-apis/array-api#912).

``from_binsparse(x)`` reads any object with ``__binsparse__`` and ``__binsparse_descriptor__``
into an Array, the binsparse ``fill_value`` included; an Array writes itself with the same
two methods (``graphblas.io._binsparse`` holds the format rules).
"""

import numpy as np

from ..core.tensor import Tensor
from ..dtypes import lookup_dtype
from ..io import _binsparse
from ._array import Array, check_device

__all__ = ["from_binsparse"]


def from_binsparse(x, /, *, descriptor=None, device=None, copy=None):
    check_device(device)
    if copy is False:
        raise BufferError("from_binsparse copies the arrays it reads; copy=False")
    shape, coords, values, fill, fmt_arrays = _binsparse.parse(x, descriptor)
    gdt = lookup_dtype(values.dtype)
    if fmt_arrays is not None:
        M = _binsparse.matrix_from_parts(shape, coords, values, fmt_arrays, values.dtype)
        T = Tensor.from_matrix(M, copy=False)
    elif len(shape) == 0:
        raise TypeError("binsparse: a 0-d array has no sparse format")
    elif len(values):
        T = Tensor.from_coo(coords, np.ascontiguousarray(values), gdt, shape=shape)
    else:
        T = Tensor(gdt, shape)
    return Array._new(T, 0 if fill is None else fill)

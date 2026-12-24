"""A workaround for a bug in SuiteSparse:GraphBLAS 10.0.0 to 10.5.3: a Vector may be built wrongly.

If several threads build a Vector, each one first checks a slice of the indices. Are they in order,
and are there duplicates? A thread should also compare its first index with the one before it, but
it reads that one from memory that another thread may not have written yet. So it can miss that the
two are out of order, or equal. GraphBLAS may then not sort, and values are at the wrong indices, as
for ``Vector.from_coo(np.roll(np.arange(n), n // 2), values)``. Duplicates can also remain.

The build of a Matrix does not have this bug, and a Vector is also a Matrix with one column. So use
that if any two indices where slices meet are out of order or equal. For indices in random order,
this is up to about 10% slower. It is not always needed, but a rule for when it is would be easy to
get wrong: another place out of order inside a slice makes GraphBLAS sort, and a duplicate does not.
"""

import numpy as np

from .. import backend
from . import ffi

if backend in {"suitesparse", "suitesparse-vanilla"}:
    from suitesparse_graphblas import lib as ss_lib

    from .ss import version_major, version_minor
    from .ss.context import threadlocal

    _HAS_BUG = (10, 0) <= (version_major, version_minor) < (10, 6)
else:  # Other backends do not share this bug
    _HAS_BUG = False


def may_build_wrongly(indices, vector_size):
    """Whether the bug may affect the build of a Vector from this array of indices.

    It does not if an index is out of range. GraphBLAS then raises, and should do so for a Vector.
    """
    if not _HAS_BUG:
        return False
    # Count the slices as GraphBLAS does. Usually there is only one, so ask for ``chunk`` first
    context = threadlocal.context._carg
    size = indices.size
    chunk = ffi.new("double*")
    ss_lib.GxB_Context_get_FP64(context, ss_lib.GxB_CONTEXT_CHUNK, chunk)
    n_slices = int(size / max(chunk[0], 1))
    if n_slices < 2:
        return False
    nthreads = ffi.new("int32_t*")
    ss_lib.GxB_Context_get_INT32(context, ss_lib.GxB_CONTEXT_NTHREADS, nthreads)
    n_slices = min(n_slices, nthreads[0])
    starts = (np.arange(1, n_slices) * float(size) / n_slices).astype(np.int64)
    indices = indices.ravel()
    return bool((indices[starts] <= indices[starts - 1]).any() and indices.max() < vector_size)


def as_column(vector):
    """Return a Matrix that is the same GraphBLAS object as ``vector``."""
    from .matrix import Matrix

    handle = ffi.cast("GrB_Matrix", vector.gb_obj[0])
    return Matrix._from_obj(
        ffi.new("GrB_Matrix*", handle),
        vector.dtype,
        vector._size,
        1,
        parent=vector,
        name=vector.name,
    )

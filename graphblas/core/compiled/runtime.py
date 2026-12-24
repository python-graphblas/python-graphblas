"""The Python functions that compiled code calls, for what is rare or not worth compiling."""

import json
import threading
from functools import lru_cache

from ...exceptions import InvalidIndex, check_status_carg
from .. import ffi
from ..base import _FINISHERS, _finish_pending, _is_recording, _sole, get_ident, record_raw
from ..dtypes import lookup_dtype
from ..matrix import Matrix
from ..vector import Vector
from .types import Op, op_from_type

error = threading.local()  # compiled code sets ``error.exception``


class Error(Exception):
    """What compiled code raises. The result is an exception like ``error.exception``.

    Compiled code can raise only what was known when it was compiled: a class and its arguments.
    Numba may create the exception more than once.
    """

    def __new__(cls, *args):
        # Its traceback would keep objects alive
        exc = error.exception = error.exception.with_traceback(None)
        return type(exc)(*exc.args)


def enter(obj):
    """Return the handle of an argument, and finish the work that GraphBLAS deferred on it.

    Compiled code reads the object later without the lock that base.py describes, and other
    threads may read it at the same time. So this finishes the work even for the only thread: a
    second one can start while the compiled function has released the GIL.
    """
    if type(obj) not in {Matrix, Vector}:
        raise TypeError(
            f"Compiled functions take a Matrix or a Vector, not a subclass ({type(obj).__name__})"
        )
    if get_ident() != _sole[0]:
        _finish_pending(())  # register this thread
    _FINISHERS[type(obj)](obj)
    if _is_recording():
        record_raw(f"/* {obj.name} is used by a compiled function, which is not recorded */")
    return int(ffi.cast("uintptr_t", obj.gb_obj[0]))


def adopt(kind, dtype_name, handle, *shape):
    """Return a new Matrix or Vector that owns this handle, which compiled code created."""
    gb_obj = ffi.new(f"GrB_{kind}*")
    cls = Matrix if kind == "Matrix" else Vector
    rv = cls._from_obj(gb_obj, lookup_dtype(dtype_name), *shape)
    handle = ffi.cast(f"GrB_{kind}", handle)
    gb_obj[0] = handle  # this is last, since compiled code keeps the handle if Ctrl-C comes before
    return rv


def raise_error(info, kind, handle):
    """Raise the exception for a GraphBLAS call that did not succeed."""
    try:
        check_status_carg(info, kind, ffi.cast(f"GrB_{kind}", handle))
    except InvalidIndex as exc:
        raise IndexError(*exc.args) from None


@lru_cache(maxsize=1024)
def _parse(spec):
    method, op, transposed, mask, accum, replace = json.loads(spec)
    op, accum = (None if x is None else op_from_type(Op(*x)) for x in (op, accum))
    return method, op, transposed, mask, accum, replace


def _combine(method, op, args):
    if method in {"mxm", "mxv", "vxm"}:
        return op(args[0] @ args[1])
    if method == "ewise_add":
        return op(args[0] | args[1])
    if method == "ewise_mult":
        return op(args[0] & args[1])
    return args[0] if op is None else op(*args)


def fallback(spec, out, mask_parent, *args):
    """Do an update as python-graphblas does it, with its workarounds (see suitesparse_bugs.py)."""
    method, op, transposed, mask_flags, accum, replace = _parse(spec)
    args = [arg.T if is_t else arg for arg, is_t in zip(args, transposed, strict=True)]
    mask = None
    if mask_flags is not None:
        complement, structure = mask_flags
        mask = mask_parent.S if structure else mask_parent.V
        if complement:
            mask = ~mask
    fallback.count += 1
    out(mask=mask, accum=accum, replace=replace) << _combine(method, op, args)


fallback.count = 0  # for tests

"""Remove the deleted entries of user-defined types (UDTs) without SuiteSparse's JIT.

SuiteSparse:GraphBLAS only marks an entry as deleted, and removes it at the end of the same call
or during a later one. For a UDT, versions before 10.6 do this with a JIT kernel whose name does
not tell the type, so the kernel of the first UDT is used for every other UDT, even by later
processes. It then copies elements of the wrong size: values are wrong, and it may write out of
bounds.

A call can delete entries only if it sets or removes an element, assigns to indices, has a mask,
or multiplies: a dot product marks the elements that it computes but does not find as deleted.
We make such a call with ``base.call_deleting``. It pauses the JIT, and leaves a
``DeletedEntries`` as the ``gb_obj`` of the output. Whatever uses the output next begins with
``gb_obj[0]``, which removes the deleted entries, also with the JIT paused.

MAINT 2026-12-22: remove this when we need SuiteSparse:GraphBLAS 10.6 or newer.
"""

import os
import threading
from contextlib import contextmanager
from weakref import ref

from .. import backend
from ..exceptions import check_status_carg
from . import ffi, lib
from .ss import version_major, version_minor

# The vanilla backend never compiles kernels
HAS_BUG = backend == "suitesparse" and (version_major, version_minor) < (10, 6)
jit_lock = threading.RLock()  # the JIT control is global
_paused = []  # the JIT controls to return to, one for each ``jit_paused`` that is active


@contextmanager
def jit_paused():
    control = ffi.new("int32_t*")
    with jit_lock:
        lib.GxB_Global_Option_get_INT32(lib.GxB_JIT_C_CONTROL, control)
        _paused.append(control[0])
        lib.GxB_Global_Option_set_INT32(lib.GxB_JIT_C_CONTROL, lib.GxB_JIT_PAUSE)
        try:
            yield
        finally:
            lib.GxB_Global_Option_set_INT32(lib.GxB_JIT_C_CONTROL, control[0])
            del _paused[-1:]


def _reinit_after_fork():
    """In a forked child, end the pause of a thread that only the parent has."""
    jit_lock._at_fork_reinit()
    if _paused:
        lib.GxB_Global_Option_set_INT32(lib.GxB_JIT_C_CONTROL, _paused[0])
        _paused.clear()


if hasattr(os, "register_at_fork"):  # pragma: no branch (not on Windows)
    os.register_at_fork(after_in_child=_reinit_after_fork)


class DeletedEntries:
    """Stands in for the ``gb_obj`` of a Matrix or Vector that may have deleted entries."""

    __slots__ = "gb_obj", "owner"

    def __init__(self, owner):
        self.gb_obj = owner.gb_obj
        self.owner = ref(owner)

    def __getitem__(self, index):
        with jit_paused():
            if (owner := self.owner()).gb_obj is self:  # else another thread was here first
                name = "Vector" if owner.ndim == 1 else "Matrix"
                err_code = getattr(lib, f"GrB_{name}_wait")(self.gb_obj[0], lib.GrB_MATERIALIZE)
                check_status_carg(err_code, name, self.gb_obj[0])
                owner.gb_obj = self.gb_obj
        return self.gb_obj[index]

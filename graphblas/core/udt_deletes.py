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

from contextlib import nullcontext
from weakref import ref

from .. import backend
from ..exceptions import check_status_carg
from . import lib

if backend == "suitesparse":
    from .ss import version_major, version_minor
    from .ss.jit_config import jit_paused

    HAS_BUG = (version_major, version_minor) < (10, 6)
else:  # Other backends never compile kernels
    jit_paused = nullcontext
    HAS_BUG = False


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

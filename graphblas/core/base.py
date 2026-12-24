import os
import sys
import threading
import time
import weakref
from contextvars import ContextVar
from threading import get_ident

from .. import _config_bool, backend
from .. import replace as replace_singleton
from ..exceptions import DomainMismatch, NotImplementedException, check_status
from . import NULL, ffi, lib
from .descriptor import Descriptor, call_in_context
from .descriptor import lookup as descriptor_lookup
from .expr import _ALL_INDICES, AmbiguousAssignOrExtract, Updater
from .literals import _literal_store_dtype
from .mask import (
    ComplementedStructuralMask,
    ComplementedValueMask,
    Mask,
    StructuralMask,
    ValueMask,
    _check_mask,
)
from .operator import UNKNOWN_OPCLASS, binary_from_string, find_opclass, get_typed_op
from .suitesparse_bugs import (
    avoid_bugs,
    lacks_c_definition,
    mask_without_floats,
    prepare_to_remove,
)
from .udt import _fused_store_expr, _scalar_accum_operand, _store_cast_op
from .udt_deletes import HAS_BUG, DeletedEntries, jit_paused
from .utils import _name_bad_index, _Pointer, libget, output_type

_recorder = ContextVar("recorder")
_prev_recorder = None


def record_raw(text):
    if (rec := _recorder.get(_prev_recorder)) is not None:
        rec.record_raw(text)


def _is_recording():
    """Whether a Recorder is active; fast paths that bypass ``call`` must check this."""
    return _recorder.get(_prev_recorder) is not None


# Thread-safe reads. SuiteSparse:GraphBLAS defers some work on an object: a result whose
# indices are left unsorted ("jumbled"), entries deleted but not yet removed ("zombies"),
# entries set but not yet inserted ("pending tuples"), and the hyper_hash of a hypersparse
# Matrix, even one straight from ``from_coo``. The next call that reads the object
# finishes that work in place. Two threads reading the same object at once would both finish
# it, and the object ends up invalid, or the process crashes. So once a second thread uses
# GraphBLAS, an object with deferred work is finished under a lock before GraphBLAS reads it;
# the threads that come later find nothing to do.
#
# ``_sole[0]`` is the thread that may read without this: the first one to use GraphBLAS, until
# another one does while the first still runs. It is 0 before the first and None after the
# second, for good. Threads that never use GraphBLAS do not count: a Jupyter kernel always runs
# several of its own.
_sole = [0]
_first_thread = None
_threads_share = False  # whether reads take the locks; set once the first thread's read ended
_sole_lock = threading.RLock()  # reentrant, for a signal handler that uses GraphBLAS


_CALL_IN_CONTEXT = {"call_in_context", "_call"}  # of descriptor.py and of ss.Context


def _wait_for_reads(ident):
    """Wait until each read that a thread has begun without a lock is over.

    The C call that reads an object is in the function that checks ``_sole``, so a read that
    has begun is in a frame of such a function. During the C call, no other frame is on top of
    it. If one is, of a tracer, a finalizer or a signal handler, the C call may be over, and
    what runs there may itself wait for this thread. So that gets a second to end. The
    functions that make the C call with the Context of a descriptor get as long as they need.
    """
    begun = None
    patience = 1000
    while patience:
        reads = set()
        frame = innermost = sys._current_frames().get(ident)
        while frame is not None:
            if "_sole" in frame.f_code.co_names and frame.f_globals.get("_sole") is _sole:
                reads.add(frame)
            frame = frame.f_back
        begun = reads if begun is None else begun & reads
        if not begun:
            return
        if innermost not in reads and innermost.f_code.co_name not in _CALL_IN_CONTEXT:
            patience -= 1
        time.sleep(0.001)


def _is_sole_thread():
    """Register a thread that is not ``_sole[0]``; return whether it is the first one.

    When the second thread comes, the first may be in a read that takes no lock. From now on it
    takes them, but that read has to end before another thread may read.
    """
    global _first_thread, _threads_share
    ident = get_ident()
    if ident == _first_thread:  # The second thread is waiting below, for an earlier read
        return False
    with _sole_lock:
        if _threads_share:
            return False
        if _first_thread not in sys._current_frames():  # None, or it has ended
            _first_thread = _sole[0] = ident
            return True
        _sole[0] = None
        _wait_for_reads(_first_thread)
        _threads_share = True
        return False


# The locks, one per stripe of handles (a Matrix, its transpose, its masks and views share a
# handle), so a thread waits out only a wait on an object of its stripe: threads that work
# on objects of their own do not serialize. ``hash`` of a cffi pointer is its address rotated
# right by 4 bits, and SuiteSparse allocates objects at regular strides, so with a power of
# two the objects made together would share a few stripes; a prime count spreads them.
_PENDING_STRIPES = 61
_pending_locks = tuple(threading.Lock() for _ in range(_PENDING_STRIPES))


def _reinit_after_fork():
    """In a forked child, which has one thread, free the locks and start anew."""
    global _first_thread, _threads_share
    for lock in (_sole_lock, *_pending_locks):
        lock._at_fork_reinit()
    _threads_share = False
    _first_thread = None
    _sole[0] = 0


if hasattr(os, "register_at_fork"):  # pragma: no branch (not on Windows)
    os.register_at_fork(after_in_child=_reinit_after_fork)
# What GraphBLAS reads when handed an object of a type, as ``finish(obj)``: a Matrix or a
# Vector (``_pending_finisher``, registered by matrix.py and vector.py), or what a
# TransposedMatrix or a mask reads. GrB_Scalar has no deferred work.
_FINISHERS = {}


def _pending_finisher(get_int32, wait):
    """Return the function that finishes the deferred work of a Matrix or a Vector.

    ``get_int32`` and ``wait`` are ``GrB_Matrix_get_INT32`` and ``GrB_Matrix_wait``, or their
    Vector versions. SuiteSparse 10 says whether ``GrB_wait`` has work to do
    (``GxB_WILL_WAIT``), so an object without deferred work costs one query and no lock.
    SuiteSparse 9 cannot say, and the vanilla backend keeps to the standard API, so there
    every read waits under the lock; a wait on a finished object returns at once.
    """
    field = getattr(lib, "GxB_WILL_WAIT", None) if backend == "suitesparse" else None
    materialize = lib.GrB_MATERIALIZE
    locks = _pending_locks
    nstripes = _PENDING_STRIPES
    if field is None:

        def finish(obj):
            carg = obj.gb_obj[0]
            if carg != NULL:  # else the call itself reports the error
                with locks[hash(carg) % nstripes]:
                    check_status(wait(carg, materialize), obj)

        return finish

    success = lib.GrB_SUCCESS
    new_int32 = ffi.new

    def finish(obj):
        carg = obj.gb_obj[0]
        lock = locks[hash(carg) % nstripes]
        val = new_int32("int32_t*")
        # A wait clears the object's pending flags before it is done (GB_wait frees the
        # pending tuples, then builds the result and moves it in), so an object can look
        # finished while another thread still waits on it. Every wait holds its object's
        # lock: after finding nothing to do, check that no wait on the stripe runs, and wait
        # it out if one does. A failed query (a NULL handle) leaves the error to the call.
        if (
            not lock.locked()
            and (get_int32(carg, val, field) != success or not val[0])
            and not lock.locked()
        ):
            return
        with lock:
            # Another thread may have finished it while this one waited for the lock
            if get_int32(carg, val, field) == success and val[0]:
                check_status(wait(carg, materialize), obj)

    return finish


def _finish_pending(objs):
    """Finish the deferred work of each object in ``objs`` that GraphBLAS is about to read.

    Call it only if ``get_ident() != _sole[0]``, in the function that makes the C call (see
    ``_wait_for_reads``).
    Objects of other types (operators, descriptors, C scalars, arrays) are skipped.
    """
    if not _threads_share and _is_sole_thread():
        return
    for obj in objs:
        if (finish := _FINISHERS.get(type(obj))) is not None:
            finish(obj)


def _finish_mask(mask):
    _finish_pending((mask.parent,))


for _mask_type in (StructuralMask, ValueMask, ComplementedStructuralMask, ComplementedValueMask):
    _FINISHERS[_mask_type] = _finish_mask
del _mask_type


# The calls whose first argument is an object they read. In the others, it is the output
# (``C`` of ``GrB_mxm``) or a pointer to one: the calling thread writes it, and SuiteSparse
# finishes its deferred work as needed. Finishing it here would also undo the reason for
# deferring: ``M[i, j] = x`` in a loop would insert each entry at once.
_READS_FIRST_ARG = frozenset({"GrB_Matrix_wait", "GrB_Vector_wait"})
# Dimensions never change with deferred work, and a loop such as ``if k < A.nrows:
# A[k, k] = x`` would otherwise insert each entry at once
_DIMENSIONS = frozenset({"GrB_Matrix_nrows", "GrB_Matrix_ncols", "GrB_Vector_size"})


def call(cfunc_name, args):
    # A GraphBLAS function takes its descriptor last (see descriptor.call_in_context)
    context = args[-1]._context if args and type(args[-1]) is Descriptor else None
    if get_ident() != _sole[0] and cfunc_name not in _DIMENSIONS:
        objs = args if cfunc_name in _READS_FIRST_ARG else args[1:]
        if context is None:
            _finish_pending(objs)
        else:
            context._call(_finish_pending, objs)
    call_args = [getattr(x, "_carg", x) if x is not None else NULL for x in args]
    cfunc = libget(cfunc_name)
    try:
        if context is None:
            err_code = cfunc(*call_args)
        else:
            err_code = context._call(cfunc, *call_args)
    except TypeError as exc:
        # We should strive to not encounter this during normal usage
        from .recorder import gbstr

        callstr = f'{cfunc.__name__}({", ".join(gbstr(x) for x in args)})'
        # calltypes = f'{cfunc.__name__}({", ".join(str(x) for x in call_args)})'
        lines = cfunc.__doc__.splitlines()
        sig = lines[0] if lines else ""
        raise TypeError(
            f"Error calling {cfunc.__name__}:\n"
            f" - Call objects: {callstr}\n"
            # f" - Call types: {calltypes}\n"  # Useful during development
            f" - C signature: {sig}\n"
            f" - Error: {exc}"
        ) from None
    try:
        rv = check_status(err_code, args)
    except Exception as exc:
        # Record calls that fail for easier debugging
        rec = _recorder.get(_prev_recorder)
        if rec is not None:
            rec.record(cfunc_name, args, exc=exc)
        if "_build_" in cfunc_name:
            _name_bad_index(exc, args)
        raise
    rec = _recorder.get(_prev_recorder)
    if rec is not None:
        rec.record(cfunc_name, args)
    return rv


# The dtype of a Python number, as ``lookup_dtype`` gives it
_LITERAL_DTYPE_NAMES = {bool: "BOOL", int: "INT64", float: "FP64"}


def _assign_literal(output, value, mask, accum, replace, opts):
    """Compute ``output(mask, accum, replace) << value`` for a Python bool, int or float.

    This makes the same GraphBLAS call as ``output(mask, accum, replace)[...] = value``
    without resolving the indices and creating a Scalar and an expression, which take
    most of the time when ``output`` is small. An algorithm such as BFS does this once
    per iteration.
    """
    if mask is not None:
        mask = _check_mask(mask, output, strict_kind=True)
    if accum is None and (mask is None or mask.complement and mask.value):
        # When every element is assigned, SuiteSparse:GraphBLAS 10.5.3 subtracts unfinished
        # deletions from the new nvals. A complemented value mask may select every element.
        output.wait()
    desc = descriptor_lookup(
        mask_complement=mask is not None and mask.complement,
        mask_structure=mask is not None and mask.structure,
        output_replace=replace,
        **opts,
    )
    if mask is not None:
        mask = call_in_context(desc, mask_without_floats, mask)
    args = [output, mask, accum, value]
    for size in output.shape:
        args += [_ALL_INDICES, size]
    args.append(desc)
    kind = "Vector" if output.ndim == 1 else "Matrix"
    if accum is not None and accum._owns_gb_obj:
        _keep_accum(output, accum)
    is_safe = accum is None or not lacks_c_definition(output, accum)
    make_call = call if is_safe else _call_without_jit
    make_call(f"GrB_{kind}_assign_{_LITERAL_DTYPE_NAMES[type(value)]}", args)


def _call_without_jit(cfunc_name, args):
    """``call`` while the JIT is paused; see ``lacks_c_definition``."""
    if get_ident() != _sole[0]:
        _finish_pending(())  # as in ``_call_deleting``
    with jit_paused():
        call(cfunc_name, args)


def _call_deleting(cfunc_name, args):
    """``call`` that may delete entries of ``args[0]``, which has a UDT; see udt_deletes.py."""
    output = args[0]
    if get_ident() != _sole[0]:
        # Here, a new thread waits for a read of the first thread, which may itself wait for
        # the lock of ``jit_paused``
        _finish_pending(())
    if type(output.gb_obj) is DeletedEntries:
        output.gb_obj = output.gb_obj.gb_obj  # no need to remove them yet
    try:
        with jit_paused():
            if cfunc_name.endswith("_removeElement"):
                prepare_to_remove(output, *(index.value for index in args[1:]))
            call(cfunc_name, args)
    finally:
        output.gb_obj = DeletedEntries(output)
        if output._parent is not None:
            output.gb_obj[0]  # the parent has the same entries, but not this DeletedEntries


call_deleting = _call_deleting if HAS_BUG else call


# The accumulator of the entries that may wait in each output, if ``TypedOpBase.__del__`` would
# free it. The key is the ``gb_obj`` of the output, which lives as long as the GraphBLAS object.
_kept_accums = weakref.WeakKeyDictionary()


def _owned_gb_obj(obj):
    """The ``gb_obj`` of ``obj`` or, for a view such as a Vector as a Matrix, of what it views."""
    while not obj._is_scalar and obj._parent is not None:
        obj = obj._parent
    gb_obj = obj.gb_obj
    # A DeletedEntries stands in for the real one, and has it as ``gb_obj``
    return getattr(gb_obj, "gb_obj", gb_obj)


def _keep_accum(output, accum):
    """Keep ``accum`` alive with ``output``, which is about to be updated with it.

    In nonblocking mode, GraphBLAS may insert the new entries later, such as in ``output.wait()``.
    It reads the accumulator then, even if there are no duplicates to combine.
    """
    gb_obj = _owned_gb_obj(output)
    prev = _kept_accums.get(gb_obj)
    if prev is accum:
        return
    if prev is not None:
        # The entries of one object all wait for the same operator, so GraphBLAS too inserts them
        # before it adds others with ``accum``. But a call that fails or has nothing to do may
        # leave them, and then ``prev`` would still be needed.
        output.wait()
    _kept_accums[gb_obj] = accum


def _copy_kept_accum(output, x):
    """Keep the accumulator of ``x`` alive with ``output`` too, which is a copy made by GraphBLAS.

    SuiteSparse:GraphBLAS 10.3 and later copy the entries that wait, and their operator.
    """
    if _kept_accums and (accum := _kept_accums.get(_owned_gb_obj(x))) is not None:
        _kept_accums[output.gb_obj] = accum


def _expect_type_message(
    self, x, types, *, within, argname=None, keyword_name=None, op=None, extra_message=""
):
    if type(types) is tuple:
        if type(x) in types:
            return x, None
        if output_type(x) in types:
            if _config_bool("autocompute"):
                return x.new(), None
            extra_message = f"{extra_message}\n\n" if extra_message else ""
            extra_message += (
                "Hint: use `graphblas.config.set(autocompute=True)` to automatically "
                "compute arguments that are expressions."
            )
    elif type(x) is types:
        return x, None
    elif output_type(x) is types:
        if _config_bool("autocompute"):
            return x.new(), None
        extra_message = f"{extra_message}\n\n" if extra_message else ""
        extra_message += (
            "Hint: use `graphblas.config.set(autocompute=True)` to automatically "
            "compute arguments that are expressions."
        )
    if argname:
        argmsg = f"for argument `{argname}` "
    elif keyword_name:
        argmsg = f"for keyword argument `{keyword_name}=` "
    else:
        argmsg = ""
    if type(types) is tuple:
        expected = ", ".join(typ.__name__ for typ in types)
    else:
        expected = types.__name__
    if extra_message:
        extra_message = f"\n{extra_message}"
    op, opclass = find_opclass(op)
    if opclass == UNKNOWN_OPCLASS:
        argstr = "..."
    else:
        argstr = f"op={op}"
    return x, (
        f"Bad type {argmsg}in {type(self).__name__}.{within}({argstr}).\n"
        f"    - Expected type: {expected}.\n"
        f"    - Got: {type(x)}."
        f"{extra_message}"
    )


def _expect_type(self, x, types, **kwargs):
    x, message = _expect_type_message(self, x, types, **kwargs)
    if message is not None:
        raise TypeError(message) from None
    return x


def _expect_op_message(
    self, op, values, *, within, argname=None, keyword_name=None, extra_message=""
):
    if type(values) is tuple:
        if op.opclass in values:
            return
    elif op.opclass == values:
        return
    if argname:
        argmsg = f"for argument `{argname}` "
    elif keyword_name:
        argmsg = f"for keyword argument `{keyword_name}=` "
    else:  # pragma: no cover (safety)
        argmsg = ""
    if type(values) is tuple:
        expected = ", ".join(values)
    else:
        expected = values
    special_message = ""
    if op.opclass == "Semiring":
        if "BinaryOp" in values:
            if "Monoid" in values:
                special_message = (
                    f"\nYou may do `{op.name}.binaryop` or `{op.name}.monoid` "
                    "to get the BinaryOp or Monoid."
                )
            else:
                special_message = f"\nYou may do `{op.name}.binaryop` to get the BinaryOp."
        elif "Monoid" in values:
            special_message = f"\nYou may do `{op.name}.monoid` to get the Monoid."
    elif op.opclass == "BinaryOp" and op.monoid is None and "Monoid" in values:
        special_message = f"\nThe BinaryOp {op.name} is not known to be part of a Monoid"
        if op.parent.monoid is not None:
            special_message += f" for {op.type} datatype."
        else:
            special_message += "."
    if extra_message:
        extra_message = f"\n{extra_message}"
    return (
        f"Bad type {argmsg}in {type(self).__name__}.{within}(...).\n"
        f"    - Expected type: {expected}.\n"
        f"    - Got: {op.opclass} ({op})."
        f"{extra_message}"
        f"{special_message}"
    )


def _expect_op(self, op, values, *, within, **kwargs):
    if (message := _expect_op_message(self, op, values, within=within, **kwargs)) is not None:
        raise TypeError(message) from None


AmbiguousAssignOrExtract._expect_op = _expect_op
AmbiguousAssignOrExtract._expect_type = _expect_type


# Hints for common attribute mistakes on Vector, Matrix and Scalar; see BaseType.__getattr__.
_INSTANCE_ATTR_HINTS = {
    "new": (
        "`.new()` resolves an expression (e.g. `A.mxm(B).new()`); a concrete "
        "object has no `.new()`. Use `.dup()` to copy this object."
    ),
    "transpose": "transpose is the `.T` property, e.g. `A.T` (not a method call).",
}


def _update_descriptor(expr, mask, replace, opts):
    """Return the descriptor for the GraphBLAS call of an update."""
    return descriptor_lookup(
        transpose_first=expr.at,
        transpose_second=expr.bt,
        mask_complement=mask is not None and mask.complement,
        mask_structure=mask is not None and mask.structure,
        output_replace=replace,
        **opts,
    )


class BaseType:
    # pylint: disable=assigning-non-slot
    __slots__ = "gb_obj", "dtype", "name", "__weakref__"
    # Flag for operations which depend on scalar vs vector/matrix
    _is_scalar = False
    # numpy's operators return NotImplemented for an operand of higher priority than theirs
    # (ndarray's is 0, np.matrix's 10). So with a numpy scalar or array on the left, Python
    # calls our reflected method: `np.int16(2) - s` is an expression, as `s - np.int16(2)` is,
    # not numpy's result from `s.__array__()`. Ufuncs such as `np.sin(s)` still use
    # __array__. Expressions, TransposedMatrix and the index expressions set it too.
    __array_priority__ = 1000

    def __init_subclass__(cls, **kwargs):
        # The guard looks up the exact type, so give a user's subclass what its base class has
        super().__init_subclass__(**kwargs)
        for base in cls.__mro__:
            if base in _FINISHERS:
                _FINISHERS[cls] = _FINISHERS[base]
                break

    def __getattr__(self, name):
        # Python calls this only after normal lookup fails (slots and methods resolve
        # first), so it is free on the hot path. Lookup fails both for a missing name and
        # for a property that raises AttributeError, such as ``v.ss`` on the vanilla
        # backend or ``__index__`` on a float Scalar. Add hints for common mistakes,
        # and otherwise look the name up again, so a property raises its own message.
        if (hint := _INSTANCE_ATTR_HINTS.get(name)) is not None:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}; {hint}"
            )
        return object.__getattribute__(self, name)

    def __call__(
        self,
        *optional_mask_accum_replace,
        mask=None,
        accum=None,
        replace=False,
        input_mask=None,
        **opts,
    ):
        # Pick out mask and accum from positional arguments
        mask_arg = None
        accum_arg = None
        for arg in optional_mask_accum_replace:
            if arg is replace_singleton:
                replace = True
            elif isinstance(arg, (BaseType, Mask)) or output_type(arg).__name__ in {
                "Vector",
                "Matrix",
                "TransposedMatrix",  # Included here so we can give a better error message
            }:
                if self._is_scalar:
                    raise TypeError("Mask not allowed for Scalars")
                if mask_arg is not None:
                    raise TypeError("Got multiple values for argument 'mask'")
                mask_arg = arg
            else:
                if accum_arg is not None:
                    raise TypeError("Got multiple values for argument 'accum'")
                accum_arg, opclass = find_opclass(arg)
                if opclass == UNKNOWN_OPCLASS:
                    if isinstance(accum_arg, str):
                        accum_arg = binary_from_string(accum_arg)
                    else:
                        raise TypeError(f"Invalid item found in output params: {type(arg)}")
        # Merge positional and keyword arguments
        if mask_arg is not None and mask is not None:
            raise TypeError("Got multiple values for argument 'mask'")
        if mask_arg is not None:
            mask = mask_arg
        if mask is None:
            if input_mask is None:
                if replace:
                    if self._is_scalar:
                        raise TypeError(
                            "'replace' argument may not be True for Scalar (replace may only be "
                            "True when a mask is provided, and masks aren't allowed for Scalars)."
                        )
                    raise TypeError("'replace' argument may only be True if a mask is provided")
            elif self._is_scalar:
                raise TypeError("input_mask not allowed for Scalars")
            else:
                input_mask = _check_mask(input_mask)
        elif self._is_scalar:
            raise TypeError("Mask not allowed for Scalars")
        elif input_mask is not None:
            raise TypeError("mask and input_mask arguments cannot both be given")
        else:
            mask = _check_mask(mask)
        if accum_arg is not None:
            if accum is not None:
                raise TypeError("Got multiple values for argument 'accum'")
            accum = accum_arg
        if accum is not None:
            # Normalize accumulator
            accum = get_typed_op(accum, self.dtype, kind="binary")
            if accum.opclass == "Monoid":
                accum = accum.binaryop
            else:
                self._expect_op(accum, "BinaryOp", within="__call__", keyword_name="accum")
        return Updater(
            self, mask=mask, accum=accum, replace=replace, input_mask=input_mask, opts=opts
        )

    def __or__(self, other):
        from .infix import _ewise_infix_expr, _ewise_mult_expr_types

        if isinstance(other, _ewise_mult_expr_types):
            raise TypeError(
                "Cannot mix `|` (ewise_add) with `&` (ewise_mult) expressions due to Python"
                " operator precedence. Use explicit method calls instead."
            )
        return _ewise_infix_expr(self, other, method="ewise_add", within="__or__")

    def __ror__(self, other):
        from .infix import _ewise_infix_expr, _ewise_mult_expr_types

        if isinstance(other, _ewise_mult_expr_types):
            raise TypeError(
                "Cannot mix `|` (ewise_add) with `&` (ewise_mult) expressions due to Python"
                " operator precedence. Use explicit method calls instead."
            )
        return _ewise_infix_expr(other, self, method="ewise_add", within="__ror__")

    def __and__(self, other):
        from .infix import _ewise_add_expr_types, _ewise_infix_expr

        if isinstance(other, _ewise_add_expr_types):
            raise TypeError(
                "Cannot mix `&` (ewise_mult) with `|` (ewise_add) expressions due to Python"
                " operator precedence. Use explicit method calls instead."
            )
        return _ewise_infix_expr(self, other, method="ewise_mult", within="__and__")

    def __rand__(self, other):
        from .infix import _ewise_add_expr_types, _ewise_infix_expr

        if isinstance(other, _ewise_add_expr_types):
            raise TypeError(
                "Cannot mix `&` (ewise_mult) with `|` (ewise_add) expressions due to Python"
                " operator precedence. Use explicit method calls instead."
            )
        return _ewise_infix_expr(other, self, method="ewise_mult", within="__rand__")

    def __matmul__(self, other):
        if self._is_scalar:
            return NotImplemented
        from .infix import _matmul_infix_expr

        return _matmul_infix_expr(self, other, within="__matmul__")

    def __rmatmul__(self, other):
        if self._is_scalar:
            return NotImplemented
        from .infix import _matmul_infix_expr

        return _matmul_infix_expr(other, self, within="__rmatmul__")

    def __imatmul__(self, other):
        if self._is_scalar:
            raise TypeError("'__imatmul__' not supported for Scalar")
        self << self @ other
        return self

    def __bool__(self):
        raise TypeError(
            f"__bool__ not defined for objects of type {type(self)}.  "
            "Perhaps use .nvals attribute instead."
        )

    def __lshift__(self, expr, **opts):
        return self._update(expr, opts=opts)

    def update(self, expr, **opts):
        """Convenience function when no output arguments (mask, accum, replace) are used."""
        return self._update(expr, opts=opts)

    def _update(self, expr, mask=None, accum=None, replace=False, input_mask=None, *, opts):
        if (
            type(expr) in _LITERAL_DTYPE_NAMES
            and not self._is_scalar
            and input_mask is None
            and _literal_store_dtype(self.dtype, expr) is None
        ):
            _assign_literal(self, expr, mask, accum, replace, opts)
            return
        if not isinstance(expr, BaseExpression):
            if isinstance(expr, AmbiguousAssignOrExtract):
                if expr._is_scalar and self._is_scalar:
                    # Extract element (s << v[1])
                    if accum is not None:
                        expr = _scalar_accum_operand(self, expr)
                        self(**opts) << self.ewise_add(expr, accum)
                        return
                    expr.parent._extract_element(
                        expr.resolved_indexes,
                        self.dtype,
                        opts,
                        is_cscalar=self._is_cscalar,
                        result=self,
                    )
                    return

                # Extract (C << A[rows, cols])
                if input_mask is not None:
                    if mask is not None:  # pragma: no cover (can this be covered?!)
                        raise TypeError("mask and input_mask arguments cannot both be given")
                    input_mask = _check_mask(input_mask, expr.parent)
                    mask = expr._input_mask_to_mask(input_mask)
                    input_mask = None
                expr = expr._extract_delayed()
            elif type(expr) is type(self):
                # Simple assignment (w << v)
                if (cast_op := _store_cast_op(expr.dtype, self.dtype, is_value=True)) is not None:
                    expr = expr.apply(cast_op)
                    self._update(expr, mask, accum, replace, input_mask, opts=opts)
                    return
                if self._is_scalar:
                    if accum is not None:
                        self(**opts) << self.ewise_add(expr, accum)
                        return
                    if opts:
                        descriptor_lookup(**opts)  # Check opts
                    self.value = expr
                    return

                # Two choices here: apply identity `expr = expr.apply(identity)`, or assign.
                # Choose assign for now, since it works better for iso-valued objects.
                # Perhaps we should benchmark to see which is faster and has less Python overhead.
                self(mask=mask, accum=accum, replace=replace, input_mask=input_mask, **opts)[
                    ...
                ] = expr
                return
            elif self._is_scalar:
                from .infix import InfixExprBase

                if isinstance(expr, InfixExprBase):
                    # s << (v @ v)
                    expr = expr._to_expr()
                elif accum is not None:
                    expr = _scalar_accum_operand(self, expr)
                    self(**opts) << self.ewise_add(expr, accum)
                    return
                else:
                    if opts:
                        descriptor_lookup(**opts)  # Check opts
                    self.value = expr
                    return
            else:
                from .infix import InfixExprBase
                from .matrix import Matrix, MatrixExpression, TransposedMatrix

                if type(expr) is TransposedMatrix and type(self) is Matrix:
                    if (
                        cast_op := _store_cast_op(expr.dtype, self.dtype, is_value=True)
                    ) is not None:
                        # C << A.T of another UDT type: the cast reads A transposed.
                        expr = expr.apply(cast_op)
                    else:
                        # Transpose (C << A.T)
                        expr = MatrixExpression(
                            "transpose",
                            "GrB_transpose",
                            [expr],
                            expr_repr="{0}",
                            dtype=expr.dtype,
                            nrows=expr._nrows,
                            ncols=expr._ncols,
                        )
                elif isinstance(expr, InfixExprBase):
                    # w << (v & v)
                    expr = expr._to_expr()
                else:
                    from .scalar import Scalar

                    if type(expr) is Scalar:
                        scalar = expr
                    else:
                        dtype = _literal_store_dtype(self.dtype, expr)
                        try:
                            scalar = Scalar.from_value(expr, dtype, is_cscalar=None, name="")
                        except TypeError:
                            raise TypeError(
                                "Assignment value must be a valid expression type, not "
                                f"{type(expr)}.\n\nValid expression types include "
                                f"{type(self).__name__}, {type(self).__name__}Expression, "
                                "AmbiguousAssignOrExtract, and scalars."
                            ) from None
                    updater = self(
                        mask=mask, accum=accum, replace=replace, input_mask=input_mask, **opts
                    )
                    updater[...] = scalar
                    return

        if type(self) is not expr.output_type:
            if expr.output_type._is_scalar and _config_bool("autocompute"):
                self._update(expr.new(), mask, accum, replace, input_mask, opts=opts)
                return
            from .scalar import Scalar

            valid = (Scalar, type(self), type(type(self).__name__ + "Expression", (), {}))
            valid = valid[1:] if self._is_scalar else valid
            self._expect_type(expr, valid, within="update")

        if input_mask is not None:
            raise TypeError("`input_mask` argument may only be used for extract")
        # Cast a result of another type for the store, with an accumulator too, which
        # is typed on this object's dtype. This comes before the Aggregator branch,
        # which gives GraphBLAS the output as it is, so that agg.first on another UDT
        # does not read its bytes as this object's type.
        if (cast_op := _store_cast_op(expr.dtype, self.dtype)) is not None:
            if self._is_scalar:
                # One element: compute it in its own type, then cast it as it is
                # stored, so the accumulator applies to the cast value.
                result = expr.new(name="s_result", **opts)
                self._update(result.apply(cast_op), mask, accum, replace, opts=opts)
                return
            if expr.cfunc_name is not None:
                # A recipe (cfunc_name None) stores through ``<<`` itself, and
                # each of its stores is checked there.
                expr = _fused_store_expr(expr, self.dtype)
        if expr.op is not None and expr.op.opclass == "Aggregator":
            updater = self(mask=mask, accum=accum, replace=replace, **opts)
            expr.op._new(updater, expr)
            return
        if expr.cfunc_name is None:  # Custom recipe
            updater = self(mask=mask, accum=accum, replace=replace, **opts)
            expr.args[-2](updater, *expr.args[-1])
            return
        if expr.method_name in {"inner", "outer"}:
            # Entries may have been deleted after the expression took views of the Vectors
            for arg in expr.args:
                if arg._parent is not None:
                    arg._parent.gb_obj[0]  # see DeletedEntries

        # Normalize mask and separate out complement and structural flags
        if mask is not None:
            # Assignment (`method_name == "__setitem__"`) may target a Matrix
            # row/column with a Vector mask, so only enforce the strict
            # mask-kind match for full-tensor operations.
            strict_kind = expr.method_name != "__setitem__"
            mask = _check_mask(mask, self, strict_kind=strict_kind)
        desc = _update_descriptor(expr, mask, replace, opts)
        # A workaround may finish deferred work or multiply; this uses the options too
        expr_args, safe_mask, safe_opts = call_in_context(
            desc, avoid_bugs, self, expr, mask, accum, replace, opts
        )
        if expr_args is None:
            return
        if safe_mask is not mask or safe_opts is not opts:
            mask = safe_mask
            desc = _update_descriptor(expr, mask, replace, safe_opts)
        if self._is_scalar:
            if expr._scalar_as_vector:
                fake_self = self._as_vector()
                cfunc_name = expr.cfunc_name
                args = [fake_self, mask, accum]
            else:
                is_temp_scalar = expr._is_cscalar != self._is_cscalar
                if is_temp_scalar:
                    temp_scalar = expr.construct_output(self.dtype, name="s_temp")
                    if accum is not None and not self._is_empty:
                        temp_scalar.value = self
                else:
                    temp_scalar = self
                if expr._is_cscalar:
                    cfunc_name = expr.cfunc_name.format(output_dtype=self.dtype)
                    args = [_Pointer(temp_scalar), accum]
                else:
                    cfunc_name = expr.cfunc_name
                    args = [temp_scalar, accum]
        else:
            args = [self, mask, accum]
            cfunc_name = expr.cfunc_name
        if expr.op is not None:
            args.append(expr.op)
        args.extend(expr_args)
        args.append(desc)
        # A GrB_Scalar never has entries that wait for an accumulator
        if accum is not None and accum._owns_gb_obj and not self._is_scalar:
            _keep_accum(self, accum)
        make_call = call
        if self.dtype._is_udt and (
            mask is not None
            or expr.method_name == "__setitem__"
            or cfunc_name in {"GrB_mxm", "GrB_mxv", "GrB_vxm"}
        ):
            make_call = call_deleting  # this pauses the JIT too, unless it is ``call``
        if (
            (accum is not None or expr.method_name == "kronecker")
            and make_call is call
            and lacks_c_definition(self, accum, expr)
        ):
            make_call = _call_without_jit
        # Make the GraphBLAS call
        try:
            make_call(cfunc_name, args)
        except (DomainMismatch, NotImplementedException) as exc:
            if cfunc_name != "GrB_Matrix_reduce_BinaryOp" or str(exc):
                raise
            # SuiteSparse 10 gives no error text for a BinaryOp it cannot use as a Monoid. It
            # can use some that have no ``op.monoid`` (such as BOOL iseq), so this is checked
            # here and not when the expression is built.
            raise type(exc)(
                f"{expr.method_name} does not work with {expr.op}: SuiteSparse:GraphBLAS needs a "
                "Monoid, or a BinaryOp that it can use as one. Use a Monoid, such as "
                "monoid.plus, or an Aggregator, such as agg.first."
            ) from None
        if self._is_scalar:
            if expr._scalar_as_vector:
                if self._is_cscalar or backend != "suitesparse":
                    self.value = fake_self[0].new(is_cscalar=True, name="")
                # SS: this assumes GrB_Scalar was cast to Vector
            elif is_temp_scalar:
                if temp_scalar._is_cscalar:
                    temp_scalar._empty = False
                self.value = temp_scalar
            elif self._is_cscalar:
                self._empty = False

    @property
    def _name_html(self):
        """Treat characters after _ as subscript."""
        split = self.name.split("_", 1)
        if len(split) == 1:
            return self.name
        return f"{split[0]}<sub>{split[1]}</sub>"

    _expect_type = _expect_type
    _expect_op = _expect_op

    # Don't let non-scalars be coerced to numpy arrays
    def __array__(self, dtype=None, *, copy=None):
        raise TypeError(
            f"{type(self).__name__} can't be directly converted to a numpy array; "
            f"perhaps use `{self.name}.to_coo()` method instead."
        )


class BaseExpression:
    __slots__ = (
        "method_name",
        "cfunc_name",
        "args",
        "at",
        "bt",
        "op",
        "expr_repr",
        "dtype",
        "_value",
        "_right_literal",
        "__weakref__",
    )
    output_type = None
    _is_scalar = False
    __array_priority__ = BaseType.__array_priority__  # numpy's operators defer to ours

    def __init__(
        self,
        method_name,
        cfunc_name,
        args,
        *,
        at=False,
        bt=False,
        op=None,
        dtype=None,
        expr_repr=None,
    ):
        self.method_name = method_name
        self.cfunc_name = cfunc_name
        self.args = args
        self.at = at
        self.bt = bt
        self.op = op
        if expr_repr is None:
            if len(args) == 1 or cfunc_name is None and len(args) == 3:
                expr_repr = "{0.name}.{method_name}({op})"
            elif len(args) == 2 or cfunc_name is None and len(args) == 4:
                expr_repr = "{0.name}.{method_name}({1.name}, op={op})"
            else:  # pragma: no cover (sanity)
                raise ValueError(f"No default expr_repr for len(args) == {len(args)}")
        self.expr_repr = expr_repr
        if dtype is None:
            self.dtype = op.return_type
        else:
            self.dtype = dtype
        # The literal right operand of a comparison, as the caller gave it, before it
        # was typed to match the values. select._resolve_expr bounds indices with it,
        # since the typed value can differ (see select._index_bound).
        self._right_literal = None
        self._value = None

    def new(self, dtype=None, *, mask=None, name=None, **opts):
        return self._new(dtype, mask, name, **opts)

    def _new(self, dtype, mask, name, is_cscalar=None, **opts):
        if (
            mask is None
            and self._value is not None
            and (dtype is None or self._value.dtype == dtype)
        ):
            if opts:
                descriptor_lookup(**opts)  # Check opts; the value is already computed
            if self._is_scalar and self._value._is_cscalar != is_cscalar:
                return self._value.dup(is_cscalar=is_cscalar, name=name)
            rv = self._value
            if name is not None:
                rv.name = name
            self._value = None
            return rv
        if is_cscalar is None:
            output = self.construct_output(dtype, name=name)
        else:
            output = self.construct_output(dtype, name=name, is_cscalar=is_cscalar)
        if self.op is not None and self.op.opclass == "Aggregator":
            updater = output(mask=mask, **opts)
            self.op._new(updater, self)
        elif self.cfunc_name is None:  # Custom recipe
            self.args[-2](output(mask=mask, **opts), *self.args[-1])
        elif mask is None:
            output.update(self, **opts)
        else:
            # `.new()` always builds a full output matching this expression, so
            # the mask kind must match the output dimensions.
            mask = _check_mask(mask, output, strict_kind=True)
            output(mask=mask, **opts).update(self)
        return output

    def _format_expr(self):
        args = self.args[:-2] if self.cfunc_name is None else self.args
        return self.expr_repr.format(*args, method_name=self.method_name, op=self.op)

    def _format_expr_html(self):
        expr_repr = self.expr_repr.replace(".name", "._name_html").replace(
            "._expr_name", "._expr_name_html"
        )
        args = self.args[:-2] if self.cfunc_name is None else self.args
        return expr_repr.format(*args, method_name=self.method_name, op=self.op)

    _expect_type = _expect_type
    _expect_op = _expect_op

    def _new_scalar(self, dtype, *, is_cscalar=False, name=None):
        """Create a new empty Scalar.

        This is useful for supporting other graphblas-compatible APIs in recipes.
        """
        from .scalar import Scalar

        return Scalar(dtype, is_cscalar=is_cscalar, name=name)

    def _new_vector(self, dtype, size=0, *, name=None):
        """Create a new empty Vector.

        This is useful for supporting other graphblas-compatible APIs in recipes.
        """
        from .vector import Vector

        return Vector(dtype, size, name=name)

    def _new_matrix(self, dtype, nrows=0, ncols=0, *, name=None):
        """Create a new empty Matrix.

        This is useful for supporting other graphblas-compatible APIs in recipes.
        """
        from .matrix import Matrix

        return Matrix(dtype, nrows, ncols, name=name)

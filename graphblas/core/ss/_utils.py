import hashlib
import re
import threading

from suitesparse_graphblas.utils import unclaim_buffer

from ...exceptions import DomainMismatch, _error_code_lookup, check_status_carg
from .. import _has_numba, ffi, lib
from ..dtypes import _dtype_to_string, _string_to_dtype


def _unclaim_taken(*arrays_and_pointers):
    """Unclaim each array whose pointer GraphBLAS cleared, as it does when it takes the data.

    Call it right after an import or pack, before checking the status. GraphBLAS
    moves the arrays into the object first and only then runs a secure import's
    check; when that fails, it frees the object and the arrays with it, so NumPy
    must stop owning them although the call failed. A call that fails before the
    move leaves every pointer as it was, and the arrays stay the caller's.
    """
    for array, ptr in arrays_and_pointers:
        if ptr[0] == ffi.NULL:
            unclaim_buffer(array)


def _pack_securely(import_, obj, format, opts, **kwargs):
    """Pack ``kwargs`` (data in ``format``, for ``import_``) into ``obj`` with a secure check.

    A secure pack whose check fails frees ``obj``'s GraphBLAS object itself
    (SuiteSparse:GraphBLAS 10.5.3 and earlier), and the Python object keeps the
    freed handle. A secure import that fails frees only the new object it made.
    So the data is imported securely into a new object, and its content moves
    into ``obj`` with an unpack and a fast pack, which take its arrays as they
    are. A failure leaves ``obj`` unchanged.
    """
    if obj.ndim == 1:
        shape = {"size": obj._size}
    else:
        shape = {"nrows": obj._nrows, "ncols": obj._ncols}
    new = import_(
        **kwargs, **shape, dtype=obj.dtype, secure_import=True, method="import", opts=opts
    )
    obj.ss.pack_any(**new.ss.unpack(format, **opts), take_ownership=True, **opts)
    return obj


# The C names of built-in types that do not name the right dtype to ``lookup_dtype``, which
# reads "float" as Python's float (FP64)
_DTYPE_OF_C_NAME = {"float": "FP32", "GxB_FC32_t": "FC32", "GxB_FC64_t": "FC64"}


def _resolve_serialized_dtype(data_obj, data_nbytes, obj_kind):
    """Return the dtype of a serialized Matrix or Vector.

    ``GxB_deserialize_type_name`` gives the type's C name: ``'int64_t'`` for a
    built-in type, the ``jit_c_name`` for a UDT. A UDT's C name usually names
    no dtype (``gbudt_Edge``), so this falls back to the object's ``GrB_NAME``,
    where ``serialize`` stores the UDT's numpy dtype as a string.

    ``obj_kind`` is ``"Matrix"`` or ``"Vector"``, for error messages.
    """
    if dtype_name := ffi.string(_serialized_c_name(data_obj, data_nbytes, obj_kind)).decode():
        try:
            return _string_to_dtype(_DTYPE_OF_C_NAME.get(dtype_name, dtype_name))
        except (ValueError, TypeError, SyntaxError):
            pass
    try:
        return _string_to_dtype(_serialized_name(data_obj, data_nbytes, obj_kind))
    except (ValueError, TypeError, SyntaxError) as exc:
        # serialize stores no name for an anonymous UDT whose dtype string is too long
        raise ValueError(
            f"{obj_kind} deserialize cannot tell the dtype of this user-defined type; "
            "pass it as `dtype=`"
        ) from exc


def _serialized_c_name(data_obj, data_nbytes, obj_kind):
    """Return the C name of a serialized Matrix's or Vector's type, as a ``char[]``."""
    cname = ffi.new(f"char[{lib.GxB_MAX_NAME_LEN}]")
    info = lib.GxB_deserialize_type_name(cname, data_obj, data_nbytes)
    if info != lib.GrB_SUCCESS:
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the dtype name")
    return cname


def _serialized_name(data_obj, data_nbytes, obj_kind):
    """Return the ``GrB_NAME`` of a serialized object, where ``serialize`` describes a UDT."""
    dtype_size = ffi.new("size_t*")
    info = lib.GxB_Serialized_get_SIZE(data_obj, dtype_size, lib.GrB_NAME, data_nbytes)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the size of name")
    dtype_char = ffi.new(f"char[{dtype_size[0]}]")
    info = lib.GxB_Serialized_get_String(data_obj, dtype_char, lib.GrB_NAME, data_nbytes)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the name")
    return ffi.string(dtype_char).decode()


def _serialized_udt(dtype, data_obj, data_nbytes, obj_kind):
    """Return the ``GrB_Type*`` to deserialize a UDT into: that of ``dtype``, or a temporary one.

    SuiteSparse deserializes a UDT only into a type of the C name in the data. ``dtype`` can
    have another C name here than it had in the process that serialized the object. Then this
    returns a new type of that name, which is freed when collected, and the caller must pass
    the object to :func:`_retype`.

    SuiteSparse checks nothing else but the size, so this raises DomainMismatch if the data
    names another dtype. The data has only a registered name, or none, for a UDT whose string
    is too long to store.
    """
    name = _serialized_name(data_obj, data_nbytes, obj_kind)
    if name and name != _dtype_to_string(dtype):
        # Another string can still name this dtype: an aligned record equals a plain one
        try:
            data_dtype = _string_to_dtype(name)
        except (ValueError, TypeError, SyntaxError):
            data_dtype = dtype  # A name not registered here, so trust the caller's dtype
        if data_dtype is not dtype:
            raise DomainMismatch(
                f"{obj_kind} deserialize: the data holds {name}, not {dtype} ({dtype.np_type})"
            )
    c_name = _serialized_c_name(data_obj, data_nbytes, obj_kind)
    if ffi.string(c_name).decode() == (dtype.jit_c_name or ""):
        return dtype.gb_obj
    gb_type = ffi.new("GrB_Type*")
    info = lib.GxB_Type_new(gb_type, dtype.np_type.itemsize, c_name, ffi.NULL)
    check_status_carg(info, "Type", gb_type[0])
    return ffi.gc(gb_type, lib.GrB_Type_free)


def _retype(x, name):
    """Move the arrays and settings of ``x`` to a new object whose GrB_Type is ``x.dtype``'s."""
    settings = {key: val for key, val in x.ss.config.items() if key != "sparsity_status"}
    info = x.ss.export(give_ownership=True, raw=True)
    rv = type(x).ss.import_any(take_ownership=True, name=name, **info)
    rv.ss.config.update(settings)
    return rv


def _jit_c_source(name, funcname, jit_c_definition, types=()):
    """Return the C name and definition to give SuiteSparse for an op registered from C.

    SuiteSparse finds a compiled kernel in memory by its op's name (and the types in the
    kernel's encoding), and checks an op's definition only when it loads a kernel from disk.
    So two ops with one C name and different definitions would run each other's kernels: an
    op defined again under its name, or two with one last name in two namespaces (``ss.f``
    and ``ss.nested.f``).

    The C name is therefore ``funcname``, then ``_{len(t)}_{t}`` for each of ``types``
    (built-in types by name, UDTs by their C name), then a digest of these, the full dotted
    ``name`` and the definition: ``f_3a1c...``. SuiteSparse keeps a name of at most 127
    characters, so a longer one becomes the start of ``funcname`` and a longer digest. The
    same name and definition always give the same C name, so registering them again reuses
    the kernel compiled for them.

    The function is renamed wherever the definition names it, so a recursive call follows,
    but a struct member of the same name (after ``.`` or ``->``) is left alone.
    """
    parts = [re.sub(r"\W", "_", t.jit_c_name or t.name) for t in types]
    readable = funcname + "".join(f"_{len(part)}_{part}" for part in parts)
    digest = hashlib.sha256(f"{readable}\0{name}\0{jit_c_definition}".encode()).hexdigest()
    c_name = f"{readable}_{digest[:12]}"
    if len(c_name) >= lib.GxB_MAX_NAME_LEN:
        c_name = f"{funcname[:100]}_{digest[:16]}"

    def rename(match):
        if jit_c_definition[: match.start()].rstrip().endswith((".", "->")):
            return match.group()
        return c_name

    return c_name, re.sub(rf"\b{re.escape(funcname)}\b", rename, jit_c_definition)


_name_lock = threading.Lock()


def _set_object_name(obj, name):
    """Set the ``GrB_NAME`` of a Matrix or Vector to ``name``, a C string, if it is not that yet.

    Setting it frees the old name, which another thread that serializes ``obj`` may be reading.
    """
    kind = "Vector" if obj.ndim == 1 else "Matrix"
    carg = obj._carg
    size = ffi.new("size_t*")
    with _name_lock:
        status = getattr(lib, f"GrB_{kind}_get_SIZE")(carg, size, lib.GrB_NAME)
        check_status_carg(status, kind, carg)
        old = ffi.new("char[]", size[0])
        status = getattr(lib, f"GrB_{kind}_get_String")(carg, old, lib.GrB_NAME)
        check_status_carg(status, kind, carg)
        if ffi.string(old) != ffi.string(name):
            status = getattr(lib, f"GrB_{kind}_set_String")(carg, name, lib.GrB_NAME)
            check_status_carg(status, kind, carg)


# Here rather than in matrix.py, so vector.py can decorate with njit before it imports
# matrix.py (see the end of vector.py)
if _has_numba:
    from numba import njit, prange
else:

    def njit(func=None, **kwargs):
        if func is not None:
            return func
        return njit

    prange = range

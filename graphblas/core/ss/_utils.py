import hashlib
import itertools
import re

from suitesparse_graphblas.utils import unclaim_buffer

from ...exceptions import _error_code_lookup
from .. import _has_numba, ffi, lib
from ..dtypes import _string_to_dtype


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
    (SuiteSparse:GraphBLAS 10.5.2 and earlier), and the Python object keeps the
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


def _resolve_serialized_dtype(data_obj, data_nbytes, obj_kind):
    """Return the dtype of a serialized Matrix or Vector.

    ``GxB_deserialize_type_name`` gives the type's C name: ``'int64_t'`` for a
    built-in type, the ``jit_c_name`` for a UDT. A UDT's C name usually names
    no dtype (``gbudt_Edge``), so this falls back to the object's ``GrB_NAME``,
    where ``serialize`` stores the UDT's numpy dtype as a string.

    ``obj_kind`` is ``"Matrix"`` or ``"Vector"``, for error messages.
    """
    cname = ffi.new(f"char[{lib.GxB_MAX_NAME_LEN}]")
    info = lib.GxB_deserialize_type_name(cname, data_obj, data_nbytes)
    if info != lib.GrB_SUCCESS:
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the dtype name")
    if dtype_name := b"".join(itertools.takewhile(b"\x00".__ne__, cname)).decode():
        try:
            return _string_to_dtype(dtype_name)
        except (ValueError, TypeError, SyntaxError):
            pass
    dtype_size = ffi.new("size_t*")
    info = lib.GxB_Serialized_get_SIZE(data_obj, dtype_size, lib.GrB_NAME, data_nbytes)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the size of name")
    dtype_char = ffi.new(f"char[{dtype_size[0]}]")
    info = lib.GxB_Serialized_get_String(data_obj, dtype_char, lib.GrB_NAME, data_nbytes)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the name")
    return _string_to_dtype(ffi.string(dtype_char).decode())


def _serialized_udt_stand_in(dtype, data_obj, data_nbytes, obj_kind):
    """Return a stand-in GrB_Type to deserialize a UDT into, or None if ``dtype`` itself will do.

    SuiteSparse deserializes a UDT only into a type of the C name the blob records: the
    writer's ``jit_c_name``, such as ``_gbudt_2`` or ``gbudt_Pt``. Another process may give
    the same layout another name, by registering other UDTs first or by ``register_new``,
    and then SuiteSparse refuses ``dtype`` with an empty DomainMismatch. So when the names
    differ, this makes a type of ``dtype``'s size under the blob's name; the caller
    deserializes into it, moves the arrays to an object of ``dtype``, and frees it with
    ``GrB_Type_free``.
    """
    if not dtype._is_udt:
        return None
    blob_name = ffi.new(f"char[{lib.GxB_MAX_NAME_LEN}]")
    info = lib.GxB_deserialize_type_name(blob_name, data_obj, data_nbytes)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety: _resolve_serialized_dtype read it)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to get the dtype name")
    own_name = ffi.new(f"char[{lib.GxB_MAX_NAME_LEN}]")
    info = lib.GrB_Type_get_String(dtype._carg, own_name, lib.GxB_JIT_C_NAME)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](
            f"{obj_kind} deserialize failed to get the C name of {dtype}"
        )
    if ffi.string(blob_name) == ffi.string(own_name):
        return None
    stand_in = ffi.new("GrB_Type*")
    info = lib.GxB_Type_new(stand_in, dtype.np_type.itemsize, blob_name, ffi.NULL)
    if info != lib.GrB_SUCCESS:  # pragma: no cover (safety)
        raise _error_code_lookup[info](f"{obj_kind} deserialize failed to make a type")
    return stand_in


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

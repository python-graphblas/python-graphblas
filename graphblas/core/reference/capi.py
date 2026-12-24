"""The names of the GraphBLAS C API for the reference backend, as python-graphblas calls them.

There is no C library. cffi knows the C types from the declarations below, which is enough to
make handles, output arguments and arrays, and to call the C function of a user-defined operator.
A handle is a pointer that only means something here: it is a key of ``_objects``.

Each function has a C signature, such as ``GrB_mxv(Vector w, Vector? mask, ...)``. From it, ``_api``
makes a function that turns the handles into objects, and exceptions into a GrB_Info. ``?`` marks an
argument that may be NULL, ``*`` an output, and ``raw`` one that the function looks at itself.
"""

import functools
import itertools

import cffi
import numpy as np

from . import info, operations, types
from .extensions import add_complex, add_extensions, add_positional
from .info import DomainMismatch, Error, InvalidObject, InvalidValue, NullPointer
from .operations import ALL, Descriptor
from .operators import (
    BinaryOp,
    IndexBinaryOp,
    IndexUnaryOp,
    Monoid,
    PositionalOp,
    Semiring,
    UnaryOp,
    predefined,
)
from .storage import Collection
from .types import Type, check_cast

_HANDLES = {
    "Type": Type,
    "UnaryOp": UnaryOp,
    "BinaryOp": BinaryOp,
    "IndexBinaryOp": IndexBinaryOp,
    "IndexUnaryOp": IndexUnaryOp,
    "Monoid": Monoid,
    "Semiring": Semiring,
    "Descriptor": Descriptor,
    "Scalar": Collection,
    "Vector": Collection,
    "Matrix": Collection,
}

ffi = cffi.FFI()
_C_NAMES = {name: f"GrB_{name}" for name in _HANDLES} | {"IndexBinaryOp": "GxB_IndexBinaryOp"}
_info_codes = ", ".join(f"{name} = {code}" for name, code in info.CODES.items())
_opaque_types = "".join(
    f"typedef struct GB_{name}_opaque *{c_name};" for name, c_name in _C_NAMES.items()
)
ffi.cdef(f"""
    typedef uint64_t GrB_Index;
    typedef float _Complex GxB_FC32_t;
    typedef double _Complex GxB_FC64_t;
    typedef enum {{{_info_codes}}} GrB_Info;
    {_opaque_types}
""")
NULL = ffi.NULL
_C_TYPES = {
    "BOOL": "_Bool",
    "FP32": "float",
    "FP64": "double",
    "FC32": "GxB_FC32_t",
    "FC64": "GxB_FC64_t",
    **{t.name: f"{t.name.lower()}_t" for t in types.INTEGERS},
}
_INDEX_MAX = 2**60 - 1

lib = {}  # {C name: value}; __init__.py makes an object of it


# Handles

_objects = {}
_addresses = itertools.count(2**12, 2**6)
_ctypes = {name: ffi.typeof(c_name) for name, c_name in _C_NAMES.items()}
_NO_ERROR = ffi.new("char[]", b"")
_last_error = [_NO_ERROR]  # for a call that made no object, so it cannot have the text


def _new_handle(name, obj):
    address = next(_addresses)
    _objects[address] = obj
    return ffi.cast(_ctypes[name], address)


def _get(name, handle):
    """Return the object of a handle, or None for NULL."""
    if handle == NULL:
        return None
    if ffi.typeof(handle) is not _ctypes[name]:  # typeof raises TypeError if it is no cdata
        raise TypeError(f"a {_C_NAMES[name]} is needed, not {handle}")
    try:
        return _objects[int(ffi.cast("uintptr_t", handle))]
    except KeyError:
        raise InvalidObject(f"this {_C_NAMES[name]} was freed") from None


def _put_handle(out, name, obj):
    out[0] = _new_handle(name, obj)


# Values and arrays in C memory


def _bytes(pointer, size):
    return ffi.buffer(ffi.cast("char*", pointer), size)


def _check_pointer(type_, pointer):
    """Raise TypeError, as a C library would, for a pointer to another built-in type."""
    if pointer == NULL:
        raise NullPointer("an array or output is NULL")
    if type_.is_builtin and ffi.typeof(pointer) is not ffi.typeof(f"{_C_TYPES[type_.name]}*"):
        raise TypeError(f"a pointer to {type_} is needed, not {pointer}")


def _read_array(type_, pointer, n):
    if n == 0:
        return np.empty(0, type_.np_type)
    _check_pointer(type_, pointer)
    return np.frombuffer(_bytes(pointer, n * type_.size), type_.np_type).copy()


def _write_array(type_, pointer, values):
    if len(values):
        _check_pointer(type_, pointer)
        _bytes(pointer, values.nbytes)[:] = np.ascontiguousarray(values).tobytes()


def _read_indices(pointer, n, size=None):
    """Return an array of indices, or ALL. With the size of the dimension, check n for ALL."""
    if pointer == NULL:
        raise NullPointer("the indices are NULL")
    if pointer == lib["GrB_ALL"]:
        return ALL
    return _read_array(types.UINT64, pointer, n)


def _user_type(type_):
    """Return the type of a value given to a function that ends in ``_UDT``."""
    if type_.is_builtin:
        raise DomainMismatch(f"this function is for user-defined types, not {type_}")
    return type_


def _read_value(type_, value, user_type):
    """Return ``(type, array with the value)`` for a scalar argument.

    ``type_`` is None in the functions for user-defined types. Then ``value`` is a pointer, and it
    has the type that the function works on.
    """
    if type_ is None:
        type_ = _user_type(user_type)
        return type_, _read_array(type_, value, 1)
    # Let cffi convert the number, with the errors it would raise
    return type_, _read_array(type_, ffi.new(f"{_C_TYPES[type_.name]}*", value), 1)


# Functions


def _api(signature, **bound):
    """Return a decorator that adds a function to ``lib`` under its C name."""
    name, params = signature.rstrip(")").split("(")
    kinds = [param.split()[0] for param in params.split(", ")]

    def convert(kind, arg):
        if kind in {"raw", "Index"}:
            return arg
        if kind[-1] == "*":
            if arg == NULL:
                raise NullPointer("an output is NULL")
            return arg
        rv = _get(kind.rstrip("?"), arg)
        if rv is None and kind[-1] != "?":
            raise NullPointer(f"a GrB_{kind} is NULL")
        return rv

    def decorator(func):
        @functools.wraps(func)
        def c_function(*args):
            if len(args) != len(kinds):
                raise TypeError(f"{name} needs {len(kinds)} arguments, not {len(args)}")
            owner = None
            try:
                converted = []
                for kind, arg in zip(kinds, args, strict=True):
                    converted.append(convert(kind, arg))
                    if owner is None:
                        owner = converted[0]
                rv = func(*converted, **bound)
                if hasattr(owner, "error"):
                    owner.error = ""  # a text stays until the next call for the object
            except Error as exc:
                text = ffi.new("char[]", str(exc).encode())
                _last_error[0] = text
                if hasattr(owner, "error"):
                    owner.error = text
                return exc.code
            return info.SUCCESS if rv is None else rv

        c_function.__name__ = c_function.__qualname__ = name
        c_function.__doc__ = f"GrB_Info {signature}"
        lib[name] = c_function
        return func

    return decorator


def _typed(signature):
    """``_api`` for a family of functions: ``{T}`` in the name stands for each type, or UDT.

    The names of those for complex numbers start with GxB, since the C API has no complex type.
    """

    def decorator(func):
        for type_ in [*_types.values(), None]:
            t = "UDT" if type_ is None else type_.name
            text = signature.replace("{T}", t)
            if type_ in types.COMPLEX:
                text = text.replace("GrB_", "GxB_", 1)
            _api(text, type_=type_)(func)
        return func

    return decorator


_types = types.BUILTINS
try:
    ffi.typeof("GxB_FC64_t")
except KeyError:  # pragma: no cover (cffi 1.17 in Pyodide 0.29 has no complex types)
    _types = {t.name: t for t in types.REALS}


def _desc(desc):
    return operations.DEFAULT if desc is None else desc


# Types and operators


def _pointer_to(values):
    return ffi.cast("char*", values.ctypes.data)


def _user_index_function(pointer, ztype, xtype, ytype, theta_type):
    """Like ``_user_function``, for the C function of an IndexBinaryOp."""
    if pointer == NULL:
        raise NullPointer("the function is NULL")
    index = "GrB_Index, GrB_Index"
    function = ffi.cast(
        f"void(*)(void*, void*, {index}, void*, {index}, void*)", ffi.cast("uintptr_t", pointer)
    )

    def on_arrays(x, ix, jx, y, iy, jy, theta):
        z = np.zeros(len(x), ztype.np_type)
        x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        zp, xp, yp, tp = (_pointer_to(array) for array in (z, x, y, theta))
        for k, (i, j, p, q) in enumerate(
            zip(ix.tolist(), jx.tolist(), iy.tolist(), jy.tolist(), strict=True)
        ):
            function(zp + k * ztype.size, xp + k * xtype.size, i, j, yp + k * ytype.size, p, q, tp)
        return z

    return on_arrays


def _user_function(pointer, ztype, *input_types, has_indices=False):
    """Return a function on arrays that calls the C function of a user for each element."""
    if pointer == NULL:
        raise NullPointer("the function is NULL")
    inputs = ["void*"] * (len(input_types) + 1)
    if has_indices:
        inputs[2:2] = ["GrB_Index", "GrB_Index"]
    function = ffi.cast(f"void(*)({', '.join(inputs)})", ffi.cast("uintptr_t", pointer))
    zsize = ztype.size
    sizes = [t.size for t in input_types]

    def on_arrays(x, *args):
        z = np.zeros(len(x), ztype.np_type)
        x = np.ascontiguousarray(x)
        zp, xp = _pointer_to(z), _pointer_to(x)
        xsize = sizes[0]
        if has_indices:
            i, j, y = args
            yp = _pointer_to(y)
            for k, (row, col) in enumerate(zip(i.tolist(), j.tolist(), strict=True)):
                function(zp + k * zsize, xp + k * xsize, row, col, yp)
        elif args:
            y = np.ascontiguousarray(args[0])
            yp, ysize = _pointer_to(y), sizes[1]
            for k in range(len(x)):
                function(zp + k * zsize, xp + k * xsize, yp + k * ysize)
        else:
            for k in range(len(x)):
                function(zp + k * zsize, xp + k * xsize)
        return z

    return on_arrays


@_api("GrB_Type_new(Type* type, raw sizeof_type)")
def _type_new(out, size):
    if size < 1:
        raise InvalidValue("the size of a type must be positive")
    _put_handle(out, "Type", types.user_type(size))


@_api("GrB_Type_set_String(Type type, raw value, raw field)")
def _type_set_string(type_, value, field):
    if type_.is_builtin or field != lib["GrB_NAME"]:
        raise InvalidValue("only the name of a user-defined type can be set")
    if field in type_.strings:
        raise info.AlreadySet("the name can be set once")
    type_.strings[field] = ffi.string(value)


@_api("GrB_Type_get_SIZE(Type type, raw* value, raw field)")
def _type_get_size(type_, out, field):
    if field != lib["GrB_NAME"]:
        raise InvalidValue(f"no such field: {field}")
    out[0] = len(_type_name(type_)) + 1


@_api("GrB_Type_get_String(Type type, raw value, raw field)")
def _type_get_string(type_, out, field):
    if field != lib["GrB_NAME"]:
        raise InvalidValue(f"no such field: {field}")
    text = _type_name(type_) + b"\0"
    ffi.memmove(out, text, len(text))


def _type_name(type_):
    if type_.is_builtin:
        return f"{'GxB' if type_ in types.COMPLEX else 'GrB'}_{type_}".encode()
    return type_.strings.get(lib["GrB_NAME"], b"")


@_api("GrB_UnaryOp_new(UnaryOp* op, raw function, Type ztype, Type xtype)")
def _unary_op_new(out, function, ztype, xtype):
    func = _user_function(function, ztype, xtype)
    _put_handle(out, "UnaryOp", UnaryOp("a user's UnaryOp", ztype, xtype, func))


@_api("GrB_BinaryOp_new(BinaryOp* op, raw function, Type ztype, Type xtype, Type ytype)")
def _binary_op_new(out, function, ztype, xtype, ytype):
    func = _user_function(function, ztype, xtype, ytype)
    _put_handle(out, "BinaryOp", BinaryOp("a user's BinaryOp", ztype, xtype, ytype, func))


@_api("GrB_IndexUnaryOp_new(IndexUnaryOp* op, raw function, Type ztype, Type xtype, Type ytype)")
def _index_unary_op_new(out, function, ztype, xtype, ytype):
    func = _user_function(function, ztype, xtype, ytype, has_indices=True)
    op = IndexUnaryOp("a user's IndexUnaryOp", ztype, xtype, ytype, func)
    _put_handle(out, "IndexUnaryOp", op)


@_api(
    "GxB_IndexBinaryOp_new(IndexBinaryOp* op, raw function, Type ztype, Type xtype, Type ytype, "
    "Type theta_type, raw name, raw definition)"
)
def _index_binary_op_new(out, function, ztype, xtype, ytype, theta_type, name, definition):
    func = _user_index_function(function, ztype, xtype, ytype, theta_type)
    op = IndexBinaryOp("a user's IndexBinaryOp", ztype, xtype, ytype, theta_type, func)
    _put_handle(out, "IndexBinaryOp", op)


@_api("GxB_BinaryOp_new_IndexOp(BinaryOp* op, IndexBinaryOp index_op, Scalar theta)")
def _binary_op_new_index_op(out, op, theta):
    type_, theta = operations.get_scalar(theta)
    check_cast(type_, op.theta_type, "theta")
    theta = types.cast(theta, type_, op.theta_type)

    def func(*args):
        return op.func(*args, theta)

    bound = PositionalOp("a user's IndexBinaryOp", op.ztype, op.xtype, op.ytype, func)
    _put_handle(out, "BinaryOp", bound)


@_typed("GrB_Monoid_new_{T}(Monoid* monoid, BinaryOp op, raw identity)")
def _monoid_new(out, op, identity, type_):
    operations.check_one_type(op)
    if type_ is not None and type_ is not op.ztype:
        raise DomainMismatch(f"the identity has type {type_}, and the operator {op.ztype}")
    _, identity = _read_value(type_, identity, op.ztype)
    _put_handle(out, "Monoid", Monoid("a user's Monoid", op, identity))


@_api("GrB_Semiring_new(Semiring* semiring, Monoid add, BinaryOp multiply)")
def _semiring_new(out, add, multiply):
    if multiply.ztype is not add.type:
        raise DomainMismatch(f"the products have type {multiply.ztype}, and the sum {add.type}")
    _put_handle(out, "Semiring", Semiring("a user's Semiring", add, multiply))


@_api("GrB_Descriptor_new(Descriptor* desc)")
def _descriptor_new(out):
    _put_handle(out, "Descriptor", Descriptor())


@_api("GrB_Descriptor_set(Descriptor desc, raw field, raw value)")
def _descriptor_set(desc, field, value):
    is_default = value == lib["GrB_DEFAULT"]
    if field == lib["GrB_OUTP"] and (is_default or value == lib["GrB_REPLACE"]):
        desc.replace = not is_default
    elif field == lib["GrB_MASK"] and (is_default or value in _MASK_FLAGS):
        if is_default:
            desc.complement = desc.structure = False
        else:
            desc.complement |= bool(value & lib["GrB_COMP"])
            desc.structure |= bool(value & lib["GrB_STRUCTURE"])
    elif field == lib["GrB_INP0"] and (is_default or value == lib["GrB_TRAN"]):
        desc.transpose0 = not is_default
    elif field == lib["GrB_INP1"] and (is_default or value == lib["GrB_TRAN"]):
        desc.transpose1 = not is_default
    else:
        raise InvalidValue(f"the descriptor cannot have the value {value} for {field}")


def _make_free(name):
    def free(out):
        if out != NULL and out[0] != NULL:
            address = int(ffi.cast("uintptr_t", out[0]))
            if address not in _predefined:
                _objects.pop(address, None)
                out[0] = NULL

    _api(f"{_C_NAMES[name]}_free(raw object)")(free)


def _make_error(name):
    def error(out, handle):
        obj = _get(name, handle)
        out[0] = getattr(obj, "error", _last_error[0]) or _NO_ERROR

    _api(f"{_C_NAMES[name]}_error(raw* error, raw object)")(error)


for _name in _HANDLES:
    _make_free(_name)
    _make_error(_name)


# Scalars


@_api("GrB_Scalar_new(Scalar* s, Type type)")
def _scalar_new(out, type_):
    _put_handle(out, "Scalar", Collection("Scalar", type_))


@_typed("GrB_Scalar_setElement_{T}(Scalar s, raw value)")
def _scalar_set_element(s, value, type_):
    type_, value = _read_value(type_, value, s.type)
    operations.set_element(s, value, type_, 0, 0)


def _write_element(out, type_, values, from_type):
    if type_ is None:
        type_ = _user_type(from_type)
    check_cast(from_type, type_)
    if len(values) == 0:
        return info.NO_VALUE
    _write_array(type_, out, types.cast(values, from_type, type_))
    return info.SUCCESS


@_typed("GrB_Scalar_extractElement_{T}(raw* value, Scalar s)")
def _scalar_extract_element(out, s, type_):
    return _write_element(out, type_, s.entries.values, s.type)


# What Matrix, Vector and Scalar share

for _name in ("Matrix", "Vector", "Scalar"):

    @_api(f"GrB_{_name}_dup({_name}* C, {_name} A)")
    def _dup(out, A):
        _put_handle(out, A.kind, A.dup())

    @_api(f"GrB_{_name}_clear({_name} A)")
    def _clear(A):
        operations.clear(A)

    @_api(f"GrB_{_name}_nvals(raw* nvals, {_name} A)")
    def _nvals(out, A):
        out[0] = A.nvals

    @_api(f"GrB_{_name}_wait({_name} A, raw mode)")
    def _wait(A, mode):
        if mode not in {lib["GrB_COMPLETE"], lib["GrB_MATERIALIZE"]}:
            raise InvalidValue(f"no such mode: {mode}")

    @_api(f"GrB_{_name}_get_INT32({_name} A, raw* value, raw field)")
    def _get_int32(A, out, field):
        if field != lib["GrB_STORAGE_ORIENTATION_HINT"]:
            raise InvalidValue(f"no such field: {field}")
        out[0] = lib["GrB_ROWMAJOR"] if A.is_by_row else lib["GrB_COLMAJOR"]


# Vectors and Matrices


def _check_dimension(*sizes):
    for size in sizes:
        if not 0 <= size <= _INDEX_MAX + 1:
            raise InvalidValue(f"a dimension must be from 0 to {_INDEX_MAX + 1}, not {size}")


@_api("GrB_Vector_new(Vector* v, Type type, Index size)")
def _vector_new(out, type_, size):
    _check_dimension(size)
    _put_handle(out, "Vector", Collection("Vector", type_, size))


@_api("GrB_Matrix_new(Matrix* A, Type type, Index nrows, Index ncols)")
def _matrix_new(out, type_, nrows, ncols):
    _check_dimension(nrows, ncols)
    _put_handle(out, "Matrix", Collection("Matrix", type_, nrows, ncols))


@_api("GrB_Vector_size(raw* size, Vector v)")
@_api("GrB_Matrix_nrows(raw* nrows, Matrix A)")
def _nrows(out, A):
    out[0] = A.nrows


@_api("GrB_Matrix_ncols(raw* ncols, Matrix A)")
def _ncols(out, A):
    out[0] = A.ncols


@_api("GrB_Vector_resize(Vector v, Index size)")
def _vector_resize(v, size):
    _check_dimension(size)
    operations.resize(v, size, 1)


@_api("GrB_Matrix_resize(Matrix A, Index nrows, Index ncols)")
def _matrix_resize(A, nrows, ncols):
    _check_dimension(nrows, ncols)
    operations.resize(A, nrows, ncols)


@_api("GrB_Matrix_diag(Matrix* A, Vector v, raw k)")
def _diag(out, v, k):
    _put_handle(out, "Matrix", operations.diag(v, k))


@_api("GrB_Vector_setElement_Scalar(Vector C, Scalar s, Index i)")
@_api("GrB_Matrix_setElement_Scalar(Matrix C, Scalar s, Index i, Index j)")
def _set_element_scalar(C, s, i, j=0):
    if s.nvals == 0:
        operations.remove_element(C, i, j)
    else:
        operations.set_element(C, s.entries.values, s.type, i, j)


@_typed("GrB_Vector_setElement_{T}(Vector C, raw value, Index i)")
@_typed("GrB_Matrix_setElement_{T}(Matrix C, raw value, Index i, Index j)")
def _set_element(C, value, i, j=0, *, type_):
    type_, value = _read_value(type_, value, C.type)
    operations.set_element(C, value, type_, i, j)


@_api("GrB_Vector_removeElement(Vector C, Index i)")
@_api("GrB_Matrix_removeElement(Matrix C, Index i, Index j)")
def _remove_element(C, i, j=0):
    operations.remove_element(C, i, j)


@_api("GrB_Vector_extractElement_Scalar(Scalar s, Vector A, Index i)")
@_api("GrB_Matrix_extractElement_Scalar(Scalar s, Matrix A, Index i, Index j)")
def _extract_element_scalar(s, A, i, j=0):
    check_cast(A.type, s.type)
    value = operations.get_element(A, i, j)
    operations.clear(s)
    if len(value):
        operations.set_element(s, value, A.type, 0, 0)


@_typed("GrB_Vector_extractElement_{T}(raw* value, Vector A, Index i)")
@_typed("GrB_Matrix_extractElement_{T}(raw* value, Matrix A, Index i, Index j)")
def _extract_element(out, A, i, j=0, *, type_):
    return _write_element(out, type_, operations.get_element(A, i, j), A.type)


@_typed("GrB_Vector_build_{T}(Vector w, raw indices, raw values, Index n, BinaryOp? dup)")
def _vector_build(w, indices, values, n, dup, type_):
    if type_ is None:
        type_ = _user_type(w.type)
    rows = _read_array(types.UINT64, indices, n)
    values = _read_array(type_, values, n)
    operations.build(w, rows, np.zeros_like(rows), values, type_, dup)


@_typed("GrB_Matrix_build_{T}(Matrix C, raw rows, raw cols, raw values, Index n, BinaryOp? dup)")
def _matrix_build(C, rows, cols, values, n, dup, type_):
    if type_ is None:
        type_ = _user_type(C.type)
    rows = _read_array(types.UINT64, rows, n)
    cols = _read_array(types.UINT64, cols, n)
    operations.build(C, rows, cols, _read_array(type_, values, n), type_, dup)


def _extract_tuples(A, pointers, values, nvals, type_):
    if type_ is None:
        type_ = _user_type(A.type)
    *indices, vals = operations.get_tuples(A, type_, nvals[0])
    for pointer, array in zip(pointers, indices, strict=False):  # a Vector has no columns
        _write_array(types.UINT64, pointer, array)
    _write_array(type_, values, vals)
    nvals[0] = A.nvals


@_typed("GrB_Vector_extractTuples_{T}(raw indices, raw values, raw* nvals, Vector v)")
def _vector_extract_tuples(indices, values, nvals, v, type_):
    _extract_tuples(v, [indices], values, nvals, type_)


@_typed("GrB_Matrix_extractTuples_{T}(raw rows, raw cols, raw values, raw* nvals, Matrix A)")
def _matrix_extract_tuples(rows, cols, values, nvals, A, type_):
    _extract_tuples(A, [rows, cols], values, nvals, type_)


def _is_by_row(format_):
    if format_ not in {lib["GrB_CSR_FORMAT"], lib["GrB_CSC_FORMAT"]}:
        raise info.NotImplementedYet("only the CSR and CSC formats are implemented")
    return format_ == lib["GrB_CSR_FORMAT"]


@_typed(
    "GrB_Matrix_import_{T}(Matrix* A, Type type, Index nrows, Index ncols, raw indptr, "
    "raw indices, raw values, Index nindptr, Index nindices, Index nvalues, raw format)"
)
def _import(out, a_type, nrows, ncols, indptr, indices, values, np_, ni, nx, format_, type_):
    _check_dimension(nrows, ncols)
    if type_ is None:
        type_ = _user_type(a_type)
    if type_ is not a_type:
        raise DomainMismatch(f"the values have type {type_}, and the Matrix {a_type}")
    rv = operations.import_compressed(
        type_,
        nrows,
        ncols,
        _read_array(types.UINT64, indptr, np_),
        _read_array(types.UINT64, indices, ni),
        _read_array(type_, values, nx),
        is_by_row=_is_by_row(format_),
    )
    _put_handle(out, "Matrix", rv)


@_api("GrB_Matrix_exportSize(raw* nindptr, raw* nindices, raw* nvalues, raw format, Matrix A)")
def _export_size(np_, ni, nx, format_, A):
    np_[0] = (A.nrows if _is_by_row(format_) else A.ncols) + 1
    ni[0] = nx[0] = A.nvals


@_typed(
    "GrB_Matrix_export_{T}(raw indptr, raw indices, raw values, raw* nindptr, raw* nindices, "
    "raw* nvalues, raw format, Matrix A)"
)
def _export(indptr, indices, values, np_, ni, nx, format_, A, type_):
    if type_ is None:
        type_ = _user_type(A.type)
    if type_ is not A.type:
        raise DomainMismatch(f"the values have type {type_}, and the Matrix {A.type}")
    arrays = operations.export_compressed(A, type_, is_by_row=_is_by_row(format_))
    sizes = [len(array) for array in arrays]
    if any(space[0] < size for space, size in zip((np_, ni, nx), sizes, strict=True)):
        raise info.InsufficientSpace("an array is too small")
    _write_array(types.UINT64, indptr, arrays[0])
    _write_array(types.UINT64, indices, arrays[1])
    _write_array(type_, values, arrays[2])
    np_[0], ni[0], nx[0] = sizes


# Operations

_OUT = "Matrix C, Matrix? mask, BinaryOp? accum"
_VECTOR_OUT = "Vector w, Vector? mask, BinaryOp? accum"


@_api(f"GrB_mxm({_OUT}, Semiring op, Matrix A, Matrix B, Descriptor? desc)")
@_api(f"GrB_mxv({_VECTOR_OUT}, Semiring op, Matrix A, Vector u, Descriptor? desc)")
def _mxm(C, mask, accum, op, A, B, desc):
    desc = _desc(desc)
    if B.kind == "Vector" and desc.transpose1:  # INP1 has no meaning for a Vector
        desc = _with(desc, transpose1=False)
    operations.mxm(C, mask, accum, op, A, B, desc)


@_api(f"GrB_vxm({_VECTOR_OUT}, Semiring op, Vector u, Matrix A, Descriptor? desc)")
def _vxm(w, mask, accum, op, u, A, desc):
    operations.mxm(w, mask, accum, op, u, A, _desc(desc), is_first_a_row=True)


def _with(desc, **changes):
    fields = ("replace", "complement", "structure", "transpose0", "transpose1")
    return Descriptor(**{**{f: getattr(desc, f) for f in fields}, **changes})


def _for_vector(desc, C):
    """Return the descriptor without its transposes, which have no meaning for Vectors."""
    desc = _desc(desc)
    if C.kind == "Vector" and (desc.transpose0 or desc.transpose1):
        return _with(desc, transpose0=False, transpose1=False)
    return desc


for _name in ("BinaryOp", "Monoid", "Semiring"):

    @_api(f"GrB_Matrix_eWiseAdd_{_name}({_OUT}, {_name} op, Matrix A, Matrix B, Descriptor? desc)")
    @_api(
        f"GrB_Vector_eWiseAdd_{_name}({_VECTOR_OUT}, {_name} op, Vector u, Vector v, "
        "Descriptor? desc)"
    )
    def _ewise_add(C, mask, accum, op, A, B, desc):
        if type(op) is Semiring:
            op = op.add  # eWiseAdd adds, and eWiseMult multiplies
        operations.ewise_add(C, mask, accum, op, A, B, _for_vector(desc, C))

    @_api(f"GrB_Matrix_eWiseMult_{_name}({_OUT}, {_name} op, Matrix A, Matrix B, Descriptor? desc)")
    @_api(
        f"GrB_Vector_eWiseMult_{_name}({_VECTOR_OUT}, {_name} op, Vector u, Vector v, "
        "Descriptor? desc)"
    )
    def _ewise_mult(C, mask, accum, op, A, B, desc):
        operations.ewise_mult(C, mask, accum, op, A, B, _for_vector(desc, C))

    @_api(f"GrB_Matrix_kronecker_{_name}({_OUT}, {_name} op, Matrix A, Matrix B, Descriptor? desc)")
    def _kronecker(C, mask, accum, op, A, B, desc):
        operations.kronecker(C, mask, accum, op, A, B, _desc(desc))


@_api(f"GrB_transpose({_OUT}, Matrix A, Descriptor? desc)")
def _transpose(C, mask, accum, A, desc):
    operations.transpose_to(C, mask, accum, A, _desc(desc))


@_api(f"GrB_Matrix_apply({_OUT}, UnaryOp op, Matrix A, Descriptor? desc)")
@_api(f"GrB_Vector_apply({_VECTOR_OUT}, UnaryOp op, Vector u, Descriptor? desc)")
def _apply(C, mask, accum, op, A, desc):
    operations.apply(C, mask, accum, op, A, _for_vector(desc, C))


def _scalar_argument(type_, value, user_type):
    """Read a scalar argument, which may be a GrB_Scalar."""
    if type(value) is Collection:
        return operations.get_scalar(value)
    return _read_value(type_, value, user_type)


def _with_scalar(signature):
    """The variants of a function for a C scalar of each type, and for a GrB_Scalar."""

    def decorator(func):
        _typed(signature.replace("{S}", "raw"))(func)
        name = signature.replace("{S}", "Scalar").replace("{T}", "Scalar")
        _api(name, type_=None)(func)
        return func

    return decorator


@_with_scalar(
    f"GrB_Matrix_apply_BinaryOp1st_{{T}}({_OUT}, BinaryOp op, {{S}} x, Matrix A, Descriptor? desc)"
)
@_with_scalar(
    f"GrB_Vector_apply_BinaryOp1st_{{T}}({_VECTOR_OUT}, BinaryOp op, {{S}} x, Vector u, "
    "Descriptor? desc)"
)
def _apply_first(C, mask, accum, op, x, A, desc, type_):
    x = _scalar_argument(type_, x, op.xtype)
    operations.apply_bind_first(C, mask, accum, op, x, A, _for_vector(desc, C))


@_with_scalar(
    f"GrB_Matrix_apply_BinaryOp2nd_{{T}}({_OUT}, BinaryOp op, Matrix A, {{S}} y, Descriptor? desc)"
)
@_with_scalar(
    f"GrB_Vector_apply_BinaryOp2nd_{{T}}({_VECTOR_OUT}, BinaryOp op, Vector u, {{S}} y, "
    "Descriptor? desc)"
)
def _apply_second(C, mask, accum, op, A, y, desc, type_):
    y = _scalar_argument(type_, y, op.ytype)
    operations.apply_bind_second(C, mask, accum, op, A, y, _for_vector(desc, C))


@_with_scalar(
    f"GrB_Matrix_apply_IndexOp_{{T}}({_OUT}, IndexUnaryOp op, Matrix A, {{S}} y, Descriptor? desc)"
)
@_with_scalar(
    f"GrB_Vector_apply_IndexOp_{{T}}({_VECTOR_OUT}, IndexUnaryOp op, Vector u, {{S}} y, "
    "Descriptor? desc)"
)
def _apply_index(C, mask, accum, op, A, y, desc, type_):
    y = _scalar_argument(type_, y, op.ytype)
    operations.apply_index(C, mask, accum, op, A, y, _for_vector(desc, C))


@_with_scalar(
    f"GrB_Matrix_select_{{T}}({_OUT}, IndexUnaryOp op, Matrix A, {{S}} y, Descriptor? desc)"
)
@_with_scalar(
    f"GrB_Vector_select_{{T}}({_VECTOR_OUT}, IndexUnaryOp op, Vector u, {{S}} y, Descriptor? desc)"
)
def _select(C, mask, accum, op, A, y, desc, type_):
    y = _scalar_argument(type_, y, op.ytype)
    operations.select(C, mask, accum, op, A, y, _for_vector(desc, C))


for _name in ("BinaryOp", "Monoid"):

    @_api(f"GrB_Matrix_reduce_{_name}({_VECTOR_OUT}, {_name} op, Matrix A, Descriptor? desc)")
    def _reduce_rows(w, mask, accum, op, A, desc):
        operations.reduce_rows(w, mask, accum, op, A, _desc(desc))

    @_api(
        f"GrB_Matrix_reduce_{_name}_Scalar(Scalar s, BinaryOp? accum, {_name} op, Matrix A, "
        "Descriptor? desc)"
    )
    @_api(
        f"GrB_Vector_reduce_{_name}_Scalar(Scalar s, BinaryOp? accum, {_name} op, Vector u, "
        "Descriptor? desc)"
    )
    def _reduce_to_scalar(s, accum, op, A, desc):
        type_ = op.type if type(op) is Monoid else op.ztype
        value = operations.reduce_all(op, A)
        operations._check_output(s, None, accum, type_, None, operations.DEFAULT)
        if len(value) == 0:  # no entries, so the result has none; with accum, s stays
            if accum is None:
                operations.clear(s)
            return
        if s.nvals == 0:
            accum = None
        value = operations.accumulate_scalar(
            accum, (s.type, s.entries.values), (type_, value), s.type
        )
        operations.set_element(s, value, s.type, 0, 0)


@_typed("GrB_Matrix_reduce_{T}(raw* value, BinaryOp? accum, Monoid op, Matrix A, Descriptor? desc)")
@_typed("GrB_Vector_reduce_{T}(raw* value, BinaryOp? accum, Monoid op, Vector u, Descriptor? desc)")
def _reduce_to_value(out, accum, monoid, A, desc, type_):
    if type_ is None:
        type_ = _user_type(monoid.type)
    check_cast(monoid.type, type_)
    value = operations.reduce_all(monoid, A)
    if len(value) == 0:
        value = monoid.identity
    old = None if accum is None else (type_, _read_array(type_, out, 1))
    value = operations.accumulate_scalar(accum, old, (monoid.type, value), type_)
    _write_array(type_, out, value)


@_api(
    f"GrB_Matrix_extract({_OUT}, Matrix A, raw rows, Index nrows, raw cols, Index ncols, "
    "Descriptor? desc)"
)
def _matrix_extract(C, mask, accum, A, rows, nrows, cols, ncols, desc):
    rows, cols = _read_indices(rows, nrows), _read_indices(cols, ncols)
    operations.extract(C, mask, accum, A, rows, cols, _desc(desc))


@_api(f"GrB_Vector_extract({_VECTOR_OUT}, Vector u, raw indices, Index n, Descriptor? desc)")
def _vector_extract(w, mask, accum, u, indices, n, desc):
    indices = _read_indices(indices, n)
    operations.extract(w, mask, accum, u, indices, ALL, _for_vector(desc, w))


@_api(f"GrB_Col_extract({_VECTOR_OUT}, Matrix A, raw rows, Index n, Index col, Descriptor? desc)")
def _col_extract(w, mask, accum, A, rows, n, col, desc):
    operations.extract_col(w, mask, accum, A, _read_indices(rows, n), col, _desc(desc))


@_api(
    f"GrB_Matrix_assign({_OUT}, Matrix A, raw rows, Index nrows, raw cols, Index ncols, "
    "Descriptor? desc)"
)
def _matrix_assign(C, mask, accum, A, rows, nrows, cols, ncols, desc):
    rows, cols = _read_indices(rows, nrows), _read_indices(cols, ncols)
    operations.assign(C, mask, accum, A, rows, cols, _desc(desc))


@_api(f"GrB_Vector_assign({_VECTOR_OUT}, Vector u, raw indices, Index n, Descriptor? desc)")
def _vector_assign(w, mask, accum, u, indices, n, desc):
    indices = _read_indices(indices, n)
    operations.assign(w, mask, accum, u, indices, ALL, _for_vector(desc, w))


@_api(
    "GrB_Row_assign(Matrix C, Vector? mask, BinaryOp? accum, Vector u, Index row, raw cols, "
    "Index ncols, Descriptor? desc)"
)
def _row_assign(C, mask, accum, u, row, cols, ncols, desc):
    cols = _read_indices(cols, ncols)
    row = np.array([row], np.uint64)
    operations.assign_line(C, mask, accum, u, row, cols, _desc(desc), is_row=True)


@_api(
    "GrB_Col_assign(Matrix C, Vector? mask, BinaryOp? accum, Vector u, raw rows, Index nrows, "
    "Index col, Descriptor? desc)"
)
def _col_assign(C, mask, accum, u, rows, nrows, col, desc):
    rows = _read_indices(rows, nrows)
    col = np.array([col], np.uint64)
    operations.assign_line(C, mask, accum, u, rows, col, _desc(desc), is_row=False)


def _assigned_scalar(type_, value, C):
    if type(value) is Collection:
        return value.type, value.entries.values  # may be empty, which removes the entries
    return _read_value(type_, value, C.type)


@_with_scalar(
    f"GrB_Matrix_assign_{{T}}({_OUT}, {{S}} value, raw rows, Index nrows, raw cols, Index ncols, "
    "Descriptor? desc)"
)
def _matrix_assign_scalar(C, mask, accum, value, rows, nrows, cols, ncols, desc, type_):
    value = _assigned_scalar(type_, value, C)
    rows, cols = _read_indices(rows, nrows), _read_indices(cols, ncols)
    operations.assign_scalar(C, mask, accum, value, rows, cols, _desc(desc))


@_with_scalar(
    f"GrB_Vector_assign_{{T}}({_VECTOR_OUT}, {{S}} value, raw indices, Index n, Descriptor? desc)"
)
def _vector_assign_scalar(w, mask, accum, value, indices, n, desc, type_):
    value = _assigned_scalar(type_, value, w)
    indices = _read_indices(indices, n)
    operations.assign_scalar(w, mask, accum, value, indices, ALL, _for_vector(desc, w))


# Constants and predefined objects

lib.update(info.CODES)
lib.update(
    GrB_VERSION=2,
    GrB_SUBVERSION=1,
    GrB_NONBLOCKING=0,
    GrB_BLOCKING=1,
    GrB_COMPLETE=0,
    GrB_MATERIALIZE=1,
    GrB_INDEX_MAX=_INDEX_MAX,
    GrB_OUTP=0,
    GrB_MASK=1,
    GrB_INP0=2,
    GrB_INP1=3,
    GrB_DEFAULT=0,
    GrB_REPLACE=1,
    GrB_COMP=2,
    GrB_TRAN=3,
    GrB_STRUCTURE=4,
    GrB_COMP_STRUCTURE=6,
    GrB_CSR_FORMAT=0,
    GrB_CSC_FORMAT=1,
    GrB_COO_FORMAT=2,
    GrB_NAME=10,
    GrB_STORAGE_ORIENTATION_HINT=100,
    GrB_ROWMAJOR=0,
    GrB_COLMAJOR=1,
    GrB_BOTH=2,
    GrB_UNKNOWN=3,
)
_MASK_FLAGS = {lib["GrB_COMP"], lib["GrB_STRUCTURE"], lib["GrB_COMP_STRUCTURE"]}
_all_indices = ffi.new("GrB_Index*")  # only its address matters
lib["GrB_ALL"] = ffi.cast("GrB_Index*", _all_indices)
for _type in _types.values():
    lib[f"{'GxB' if _type in types.COMPLEX else 'GrB'}_{_type}"] = _new_handle("Type", _type)
_operators = predefined()
add_extensions(_operators)
if "FC64" in _types:
    add_complex(_operators)
add_positional(_operators)
for _name, _op in _operators.items():
    _kind = "BinaryOp" if isinstance(_op, BinaryOp) else type(_op).__name__
    lib[_name] = _new_handle(_kind, _op)
for _flags in itertools.product([False, True], repeat=5):
    _replace, _structure, _complement, _transpose0, _transpose1 = _flags
    _suffix = "".join(
        text for text, flag in zip(["R", "S", "C", "T0", "T1"], _flags, strict=True) if flag
    )
    if _suffix:
        lib[f"GrB_DESC_{_suffix}"] = _new_handle(
            "Descriptor", Descriptor(_replace, _complement, _structure, _transpose0, _transpose1)
        )
_predefined = frozenset(_objects)

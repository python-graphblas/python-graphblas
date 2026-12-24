"""Machine code for GraphBLAS objects in functions compiled by Numba.

An object is a reference to a block of memory that Numba counts references to (a "meminfo"),
with two pointers:

- ``handle`` is the ``GrB_Matrix`` or ``GrB_Vector``.
- ``owner`` is the Python object, or null for an object that compiled code created. When such
  an object is returned to Python, a new Python object becomes its owner. So the same object is
  the same Python object, no matter how often it is returned.

The last reference releases the owner, or frees the handle if there is none.
"""

import json
import operator
from contextlib import suppress

import llvmlite.binding as ll
import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.core.datamodel import models
from numba.core.datamodel.registry import register_default
from numba.core.imputils import (
    impl_ret_borrowed,
    impl_ret_new_ref,
    lower_builtin,
    lower_constant,
    lower_getattr,
)
from numba.cpython.listobj import sequence_bool
from numba.extending import NativeValue, box, unbox
from suitesparse_graphblas import lib as ss_lib

from ... import Matrix, Vector
from .. import ffi, lib
from ..descriptor import _desc_names
from ..dtypes import lookup_dtype
from ..suitesparse_bugs import _IS_BEFORE_10_6
from . import runtime
from . import types as gt


def _address(cdata):
    return int(ffi.cast("uintptr_t", cdata))


def _add_symbols():
    """Tell LLVM the addresses of what compiled code uses: GraphBLAS and the Python functions.

    The code then has only their names, so Numba can cache it on disk. In another process, the
    names must be known before Numba loads the code, so this adds all of them.
    """
    for name in dir(ss_lib):
        with suppress(AttributeError):  # a constant has no address
            ll.add_symbol(name, _address(ffi.addressof(ss_lib, name)))
    for func in (runtime.adopt, runtime.enter, runtime.fallback, runtime.raise_error):
        ll.add_symbol(f"graphblas.runtime.{func.__name__}", id(func))
    ll.add_symbol("graphblas.runtime.error", id(runtime.error))


_add_symbols()

_ptr = cgutils.voidptr_t
_i1, _i8, _i32, _i64 = (ir.IntType(n) for n in (1, 8, 32, 64))
_double = ir.DoubleType()
_BLOCK = ir.LiteralStructType([_ptr, _ptr])
_HANDLE, _OWNER = range(2)
_NULL = ir.Constant(_ptr, None)


@register_default(gt.Object)
class _ObjectModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("meminfo", types.MemInfoPointer(types.voidptr))])

    # Numba calls at least one of these for each function that can touch an object. If another
    # decorator than ours compiles the function, Numba may have removed updates from it

    def get_argument_type(self):
        gt.check_njit()
        return super().get_argument_type()

    def get_return_type(self):
        gt.check_njit()
        return super().get_return_type()

    def traverse(self, builder):  # to count references
        gt.check_njit()
        return super().traverse(builder)


class _NodeModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, list(fe_type.fields))


for _ty in (gt.Transposed, gt.Mask, gt.Updater, gt.Expression, gt.ScalarValue):
    register_default(_ty)(_NodeModel)
for _ty in (gt.Op, gt.DType, gt.Replace):
    register_default(_ty)(models.OpaqueModel)

    @unbox(_ty)
    def _unbox_dummy(ty, obj, c):
        return NativeValue(c.context.get_dummy_value())

    @lower_constant(_ty)
    def _lower_dummy(context, builder, ty, pyval):
        return context.get_dummy_value()


def _node(context, builder, ty, *values):
    rv = cgutils.create_struct_proxy(ty)(context, builder)
    for (name, _), value in zip(ty.fields, values, strict=True):
        setattr(rv, name, value)
    return rv._getvalue()


def _parts(context, builder, ty, value):
    proxy = cgutils.create_struct_proxy(ty)(context, builder, value=value)
    return [getattr(proxy, name) for name, _ in ty.fields]


def _field(context, builder, ty, value, i):
    """The address of the handle or the owner of an object."""
    meminfo = cgutils.create_struct_proxy(ty)(context, builder, value=value).meminfo
    data = context.nrt.meminfo_data(builder, meminfo)
    return cgutils.gep_inbounds(builder, builder.bitcast(data, _BLOCK.as_pointer()), 0, i)


def _handle(context, builder, ty, value):
    if isinstance(ty, gt.Transposed):
        (value,) = _parts(context, builder, ty, value)
        ty = ty.parent
    return builder.load(_field(context, builder, ty, value, _HANDLE))


# Calls


def _call(builder, name, *args, restype=_i32, var_arg=False):
    """Call a C function, by default one of GraphBLAS, which returns a GrB_Info."""
    argtypes = [arg.type for arg in args]
    fnty = ir.FunctionType(restype, argtypes[:2] if var_arg else argtypes, var_arg=var_arg)
    return builder.call(cgutils.get_or_insert_function(builder.module, fnty, name), args)


def _global(builder, name, ty=_ptr):
    """The address of a C global variable, such as GrB_PLUS_FP64."""
    try:
        return builder.module.get_global(name)
    except KeyError:
        return cgutils.add_global_variable(builder.module, ty, name)


def _operator(context, builder, op):
    """The handle of an operator, or null for None."""
    if op is None:
        return _NULL
    if op.gb_name is not None:
        return builder.load(_global(builder, op.gb_name))
    # This marks the function as one that cannot be cached on disk
    return context.add_dynamic_addr(builder, _address(gt.op_from_type(op).gb_obj), info=op.op_name)


def _descriptor(builder, *flags):
    name = _desc_names[flags]
    return _NULL if name == "NULL" else builder.load(_global(builder, name))


def _call_runtime(context, builder, func, fmt, *args):
    """Call a function of runtime.py; return a new reference, or null with an exception set.

    ``fmt`` has the types of the arguments, as for ``PyObject_CallFunction``.
    """
    name = f"graphblas.runtime.{func.__name__}"
    obj = builder.bitcast(_global(builder, name, _i8), _ptr)
    fmt = context.insert_const_string(builder.module, fmt)
    return _call(builder, "PyObject_CallFunction", obj, fmt, *args, restype=_ptr, var_arg=True)


def _keep_exception(context, builder, pyapi):
    """Move the exception that Python has set to ``runtime.error``, for ``Error`` to raise.

    This runs no Python code, which Ctrl-C could interrupt.
    """
    parts = [cgutils.alloca_once_value(builder, _NULL) for _ in range(3)]
    pyapi.err_fetch(*parts)
    _call(builder, "PyErr_NormalizeException", *parts, restype=ir.VoidType())
    error = builder.bitcast(_global(builder, "graphblas.runtime.error", _i8), _ptr)
    pyapi.object_setattr_string(error, "exception", builder.load(parts[1]))
    for part in parts:
        pyapi.decref(builder.load(part))


def _check(context, builder, info, kind, handle, *, ok=lib.GrB_SUCCESS):
    """Raise the Python exception if a call did not succeed."""
    # GrB_SUCCESS is 0, GrB_NO_VALUE is 1, and errors are negative: large as unsigned numbers
    with cgutils.if_unlikely(builder, builder.icmp_unsigned(">", info, _i32(ok))):
        fnty = ir.FunctionType(ir.VoidType(), [_i32, _ptr])
        name = f"graphblas.raise_error.{kind}"
        fn = cgutils.get_or_insert_function(builder.module, fnty, name)
        if fn.is_declaration:
            # One function per module, so that each call of GraphBLAS adds little code
            fn.linkage = "linkonce_odr"
            fn.attributes.add("noinline")
            b = ir.IRBuilder(fn.append_basic_block())
            pyapi = context.get_python_api(b)
            gil = pyapi.gil_ensure()
            args = fn.args[0], context.insert_const_string(b.module, kind), fn.args[1]
            _call_runtime(context, b, runtime.raise_error, "isK", *args)
            _keep_exception(context, b, pyapi)
            pyapi.gil_release(gil)
            b.ret_void()
        builder.call(fn, [info, handle])
        context.call_conv.return_user_exc(builder, runtime.Error)


def _query(context, builder, name, kind, handle):
    """Call a function such as GrB_Vector_nvals, which stores a GrB_Index."""
    out = cgutils.alloca_once(builder, _i64)
    _check(context, builder, _call(builder, f"GrB_{kind}_{name}", out, handle), kind, handle)
    return builder.load(out)


# Objects


def _destructor(context, module, kind):
    fnty = ir.FunctionType(ir.VoidType(), [_ptr, context.get_value_type(types.uintp), _ptr])
    fn = cgutils.get_or_insert_function(module, fnty, f"graphblas.free.{kind}")
    if fn.is_declaration:
        fn.linkage = "linkonce_odr"
        b = ir.IRBuilder(fn.append_basic_block())
        block = b.bitcast(fn.args[0], _BLOCK.as_pointer())
        owner = b.load(cgutils.gep_inbounds(b, block, 0, _OWNER))
        with b.if_else(cgutils.is_null(b, owner)) as (then, otherwise):
            with then:
                _call(b, f"GrB_{kind}_free", cgutils.gep_inbounds(b, block, 0, _HANDLE))
            with otherwise:
                pyapi = context.get_python_api(b)
                gil = pyapi.gil_ensure()
                pyapi.decref(owner)
                pyapi.gil_release(gil)
        b.ret_void()
    return fn


def _alloc(context, builder, ty, handle=_NULL, owner=_NULL):
    size = context.get_constant(types.uintp, 2 * 8)
    dtor = _destructor(context, builder.module, ty.kind)
    # 64 bytes are too few to run out of memory, and Numba's check does not work in the wrapper
    # that Python calls
    rv = cgutils.create_struct_proxy(ty)(context, builder)
    rv.meminfo = context.nrt.meminfo_alloc_dtor_unchecked(builder, size, dtor)
    rv = rv._getvalue()
    builder.store(handle, _field(context, builder, ty, rv, _HANDLE))
    builder.store(owner, _field(context, builder, ty, rv, _OWNER))
    return rv


def _create(context, builder, ty, how, *args, source=_NULL):
    """Create an object with GrB_Vector_new, GrB_Matrix_dup, and so on."""
    rv = _alloc(context, builder, ty)
    handle_ptr = _field(context, builder, ty, rv, _HANDLE)
    info = _call(builder, f"GrB_{ty.kind}_{how}", handle_ptr, *args)
    _check(context, builder, info, ty.kind, source)
    return rv


def _new(context, builder, ty, *shape):
    dtype = builder.load(_global(builder, ty.dtype.gb_name))
    return _create(context, builder, ty, "new", dtype, *shape)


@lower_builtin(Vector, types.Any, types.Integer)
@lower_builtin(Matrix, types.Any, types.Integer, types.Integer)
def _lower_new(context, builder, sig, args):
    return _new(context, builder, sig.return_type, *args[1:])


@lower_builtin("graphblas.dup", gt.Object)
def _lower_dup(context, builder, sig, args):
    handle = _handle(context, builder, sig.args[0], args[0])
    return _create(context, builder, sig.return_type, "dup", handle, source=handle)


@unbox(gt.Object)
def _unbox_object(ty, obj, c):
    gt.check_njit()
    builder = c.builder
    rv = cgutils.alloca_once(builder, c.context.get_value_type(ty))
    address = _call_runtime(c.context, builder, runtime.enter, "O", obj)
    is_error = cgutils.is_null(builder, address)
    with builder.if_then(builder.not_(is_error), likely=True):
        handle = c.pyapi.long_as_voidptr(address)
        c.pyapi.decref(address)
        c.pyapi.incref(obj)
        builder.store(_alloc(c.context, builder, ty, handle, obj), rv)
    return NativeValue(builder.load(rv), is_error=is_error)


def _to_python(context, builder, pyapi, ty, value):
    """Return a new reference to the Python object, which is created if there is none yet."""
    owner_ptr = _field(context, builder, ty, value, _OWNER)
    with builder.if_then(cgutils.is_null(builder, builder.load(owner_ptr))):
        handle = _handle(context, builder, ty, value)
        shape = []
        for name in ["size"] if ty.ndim == 1 else ["nrows", "ncols"]:
            # Without a check: these fail only for an invalid object
            out = cgutils.alloca_once_value(builder, _i64(0))
            _call(builder, f"GrB_{ty.kind}_{name}", out, handle)
            shape.append(builder.load(out))
        names = (context.insert_const_string(builder.module, x) for x in (ty.kind, ty.dtype_name))
        fmt = "ssK" + "K" * ty.ndim
        obj = _call_runtime(context, builder, runtime.adopt, fmt, *names, handle, *shape)
        builder.store(obj, owner_ptr)
    owner = builder.load(owner_ptr)
    pyapi.incref(owner)
    return owner


@box(gt.Object)
def _box_object(ty, value, c):
    rv = _to_python(c.context, c.builder, c.pyapi, ty, value)
    c.context.nrt.decref(c.builder, ty, value)
    return rv


# Numbers


def _is_out_of_bounds(builder, ty, value, dtype):
    """Whether an int64, uint64 or float64 is too small or too large for an integer dtype."""
    info = np.iinfo(dtype.np_type)
    if ty is types.uint64:
        return builder.icmp_unsigned(">", value, _i64(info.max))
    if ty is types.int64:
        is_low = builder.icmp_signed("<", value, _i64(max(info.min, -(2**63))))
        is_high = builder.icmp_signed(">", value, _i64(min(info.max, 2**63 - 1)))
    else:
        # A float loses its fraction. Doubles have these limits exactly, except ``info.min - 1``
        # for INT64, which becomes ``info.min``
        low = float(info.min - 1)
        is_low = builder.fcmp_ordered("<" if low == info.min else "<=", value, value.type(low))
        is_high = builder.fcmp_ordered(">=", value, value.type(float(info.max + 1)))
    return builder.or_(is_low, is_high)


def check_fits(context, builder, ty, value, dtype):
    """Raise an error, as Python does, if a Python number does not fit ``dtype``.

    Numbers of other types are NumPy's, which wrap around in Python too.
    """
    if dtype.np_type.kind not in "iu" or ty not in {types.int64, types.uint64, types.float64}:
        return
    if ty is types.float64:
        with cgutils.if_unlikely(builder, builder.fcmp_unordered("uno", value, value)):
            msg = "cannot convert float NaN to integer"
            context.call_conv.return_user_exc(builder, ValueError, (msg,))
    with cgutils.if_unlikely(builder, _is_out_of_bounds(builder, ty, value, dtype)):
        msg = f"Python number out of bounds for {dtype.np_type}"
        context.call_conv.return_user_exc(builder, OverflowError, (msg,))


def _is_exact(builder, ty, value, dtype):
    """Whether ``dtype`` has exactly the value of a number. It may be False if that is so."""
    kind = dtype.np_type.kind
    is_float = isinstance(ty, types.Float)
    if kind in "iu" and ty in {types.int64, types.uint64}:
        return builder.not_(_is_out_of_bounds(builder, ty, value, dtype))
    if dtype.name == "FP32" and is_float:
        if ty is types.float32:
            return _i1(1)
        rounded = builder.fpext(builder.fptrunc(value, ir.FloatType()), _double)
        return builder.fcmp_ordered("==", rounded, value)
    if dtype.name == "FP32" and ty is types.int64:
        limit = _i64(2**24)
        return builder.icmp_unsigned("<=", builder.add(value, limit), _i64(2**25))
    return _i1(0)


def _or_default(context, builder, is_present, ty, value, default_ty, default, rv_ty):
    """``value`` as an ``rv_ty`` if it is present, else the default."""
    if rv_ty in {types.int64, types.uint64}:
        check_fits(context, builder, default_ty, default, gt.value_dtype(rv_ty))
    value = context.cast(builder, value, ty, rv_ty)
    return builder.select(is_present, value, context.cast(builder, default, default_ty, rv_ty))


def _c_value(builder, ty, value):
    """A number as C passes it: small integers fill a register."""
    if ty is types.boolean or isinstance(ty, types.Integer) and ty.bitwidth < 32:
        return (builder.sext if getattr(ty, "signed", False) else builder.zext)(value, _i32)
    return value


def _suffix(ty):
    return gt.value_dtype(ty).name


def _typed_name(kind, name, dtype):
    """The C function for values of a dtype. Those of complex numbers are GxB functions."""
    prefix, suffix = dtype.gb_name.split("_")
    return f"{prefix}_{kind}_{name}_{suffix}"


# Attributes and methods


def _lower_attributes():
    for name in ("nvals", "size", "nrows", "ncols"):

        @lower_getattr(gt.Object, name)
        def lower_query(context, builder, ty, value, name=name):
            handle = _handle(context, builder, ty, value)
            return _query(context, builder, name, ty.kind, handle)

    views = {"S": lambda x: gt.Mask(x, True), "V": lambda x: gt.Mask(x, False), "T": gt.Transposed}
    for name, make_type in views.items():

        @lower_getattr(gt.Object, name)
        def lower_view(context, builder, ty, value, make_type=make_type):
            rv = _node(context, builder, make_type(ty), value)
            return impl_ret_borrowed(context, builder, make_type(ty), rv)


_lower_attributes()


@lower_builtin("graphblas.clear", gt.Object)
def _lower_clear(context, builder, sig, args):
    (ty,) = sig.args
    handle = _handle(context, builder, ty, args[0])
    _check(context, builder, _call(builder, f"GrB_{ty.kind}_clear", handle), ty.kind, handle)
    return context.get_dummy_value()


def _indices(context, builder, ty, handle, indices):
    """The indices of an element, which count from the end if they are negative."""
    for name, index in zip(["size"] if ty.ndim == 1 else ["nrows", "ncols"], indices, strict=True):
        rv = cgutils.alloca_once_value(builder, index)
        with cgutils.if_unlikely(builder, builder.icmp_signed("<", index, _i64(0))):
            size = _query(context, builder, name, ty.kind, handle)
            builder.store(builder.add(index, size), rv)
        yield builder.load(rv)


@lower_builtin("graphblas.get", gt.Object, types.VarArg(types.Any))
def _lower_get(context, builder, sig, args):
    ty = sig.args[0]
    *indices, default = args[1:]
    handle = _handle(context, builder, ty, args[0])
    out = cgutils.alloca_once(builder, context.get_data_type(ty.dtype.numba_type))
    name = _typed_name(ty.kind, "extractElement", ty.dtype)
    indices = _indices(context, builder, ty, handle, indices)
    info = _call(builder, name, out, handle, *indices)
    _check(context, builder, info, ty.kind, handle, ok=lib.GrB_NO_VALUE)
    value_ty = ty.dtype.numba_type
    value = context.data_model_manager[value_ty].from_data(builder, builder.load(out))
    is_present = cgutils.is_null(builder, info)
    return _or_default(
        context, builder, is_present, value_ty, value, sig.args[-1], default, sig.return_type
    )


@lower_builtin(operator.setitem, gt.Object, types.Any, types.Any)
def _lower_setitem(context, builder, sig, args):
    ty, _, value_ty = sig.args
    check_fits(context, builder, value_ty, args[2], ty.dtype)
    indices = [args[1]] if ty.ndim == 1 else cgutils.unpack_tuple(builder, args[1])
    handle = _handle(context, builder, ty, args[0])
    indices = _indices(context, builder, ty, handle, indices)
    value = _c_value(builder, value_ty, args[2])
    name = f"GrB_{ty.kind}_setElement_{_suffix(value_ty)}"
    _check(context, builder, _call(builder, name, handle, value, *indices), ty.kind, handle)
    return context.get_dummy_value()


# Expressions


@lower_builtin(operator.matmul, gt.Operand, gt.Operand)
@lower_builtin(operator.or_, gt.Operand, gt.Operand)
@lower_builtin(operator.and_, gt.Operand, gt.Operand)
@lower_builtin(operator.invert, gt.Mask)
@lower_builtin(gt.Object, gt.Object, types.VarArg(types.Any))
@lower_builtin(gt.Op, types.VarArg(types.Any))
@lower_builtin("graphblas.reduce", gt.Object, types.Any)
@lower_builtin("graphblas.reduce_scalar", gt.Object, types.Any)
def _lower_node(context, builder, sig, args):
    """Make a node of the operands. Its type has the rest, such as operators and ``replace``."""
    rv_ty = sig.return_type
    if isinstance(sig.args[0], (gt.Mask, gt.Expression)):  # ``~m.S`` or ``op(A @ B)``
        values = _parts(context, builder, sig.args[0], args[0])
    else:
        fields = [ty for _, ty in rv_ty.fields]
        values = [arg for ty, arg in zip(sig.args, args, strict=True) if ty in fields]
    rv = _node(context, builder, rv_ty, *values)
    return impl_ret_borrowed(context, builder, rv_ty, rv)


@lower_builtin("graphblas.new", gt.Expression)
def _lower_expr_new(context, builder, sig, args):
    ty = sig.args[0]
    rv_ty = sig.return_type
    if isinstance(rv_ty, gt.ScalarValue):
        return _reduce_to_scalar(context, builder, ty, args[0], rv_ty)
    rv = _new(context, builder, rv_ty, *_output_shape(context, builder, ty, args[0]))
    _Update(context, builder, rv_ty, rv, ty, args[0]).emit()
    return impl_ret_new_ref(context, builder, rv_ty, rv)


def _shape(context, builder, ty, value):
    handle = _handle(context, builder, ty, value)
    if ty.ndim == 1:
        return [_query(context, builder, "size", "Vector", handle)]
    rv = [_query(context, builder, name, "Matrix", handle) for name in ("nrows", "ncols")]
    return rv[::-1] if isinstance(ty, gt.Transposed) else rv


def _output_shape(context, builder, ty, value):
    shapes = [
        _shape(context, builder, arg_ty, arg)
        for arg_ty, arg in zip(ty.args, _parts(context, builder, ty, value), strict=True)
        if isinstance(arg_ty, gt.Operand)
    ]
    if ty.method in _PRODUCTS:
        return shapes[0][:-1] + shapes[1][1:]
    return shapes[0]


def _reduce_to_scalar(context, builder, ty, value, rv_ty):
    parts = _parts(context, builder, ty, value)
    handles = [
        _handle(context, builder, arg_ty, arg) for arg_ty, arg in zip(ty.args, parts, strict=True)
    ]
    dtype = lookup_dtype(rv_ty.dtype_name)
    out = cgutils.alloca_once_value(
        builder, cgutils.get_null_value(context.get_data_type(dtype.numba_type))
    )
    op = _operator(context, builder, ty.op)
    if ty.method == "reduce":
        kind = ty.args[0].kind
        count = _query(context, builder, "nvals", kind, handles[0])
        name = _typed_name(kind, "reduce", dtype)
        info = _call(builder, name, out, _NULL, op, handles[0], _NULL)
        _check(context, builder, info, kind, handles[0])
    else:
        # In SuiteSparse, a Vector is a Matrix with one column. So ``op(u @ v)`` is ``op(u.T @ v)``
        result_ty = gt.Object("Vector", rv_ty.dtype_name)
        result = _new(context, builder, result_ty, _i64(1))
        handle = _handle(context, builder, result_ty, result)
        desc = _descriptor(builder, False, False, False, True, False)
        info = _call(builder, "GrB_mxv", handle, _NULL, _NULL, op, *handles, desc)
        _check(context, builder, info, "Vector", handle)
        name = _typed_name("Vector", "extractElement", dtype)
        info = _call(builder, name, out, handle, _i64(0))
        _check(context, builder, info, "Vector", handle, ok=lib.GrB_NO_VALUE)
        # Vectors of size 0 give an entry (see _is_empty_result in suitesparse_bugs.py)
        count = _shape(context, builder, ty.args[0], parts[0])[0]
        count = builder.select(cgutils.is_null(builder, info), count, _i64(0))
        context.nrt.decref(builder, result_ty, result)
    rv = context.data_model_manager[dtype.numba_type].from_data(builder, builder.load(out))
    rv = context.cast(builder, rv, dtype.numba_type, rv_ty.fields[0][1])
    return _node(context, builder, rv_ty, rv, cgutils.is_true(builder, count))


@lower_getattr(gt.ScalarValue, "value")
def _lower_scalar_value(context, builder, ty, value):
    x, is_present = _parts(context, builder, ty, value)
    value_ty = ty.fields[0][1]
    some = context.make_optional_value(builder, value_ty, x)
    return builder.select(is_present, some, context.make_optional_none(builder, value_ty))


@lower_builtin("graphblas.get", gt.ScalarValue, types.Any)
def _lower_scalar_get(context, builder, sig, args):
    ty, default_ty = sig.args
    value, is_present = _parts(context, builder, ty, args[0])
    value_ty = ty.fields[0][1]
    return _or_default(
        context, builder, is_present, value_ty, value, default_ty, args[1], sig.return_type
    )


# Updates


@lower_builtin(gt.keep, types.Any)
def _lower_keep(context, builder, sig, args):
    return context.get_dummy_value()


@lower_builtin(bool, types.List)
@lower_builtin(operator.truth, types.List)
def _lower_truth_of_list(context, builder, sig, args):
    if not gt.has_object(*sig.args):
        return sequence_bool(context, builder, sig, args)  # what Numba does without us
    size = context.get_function(len, types.intp(*sig.args))(builder, args)
    return cgutils.is_not_null(builder, size)


@lower_builtin(gt.update, types.Any, types.Any)
def _lower_lshift(context, builder, sig, args):
    return context.get_function(operator.lshift, sig)(builder, args)


@lower_builtin(gt.update, gt.Object, types.Any)
@lower_builtin(gt.update, gt.Updater, types.Any)
def _lower_update(context, builder, sig, args):
    _Update(context, builder, sig.args[0], args[0], sig.args[1], args[1]).emit()
    return context.get_dummy_value()


_PRODUCTS = {"mxm", "mxv", "vxm"}
_EWISE = {"ewise_add": "eWiseAdd", "ewise_mult": "eWiseMult"}


class _Update:
    """One update: ``out(mask, accum, replace) << method(op, *args)``."""

    def __init__(self, context, builder, target_ty, target, value_ty, value):
        self.context = context
        self.builder = builder
        if isinstance(target_ty, gt.Object):
            target_ty = gt.Updater(target_ty)
            target = _node(context, builder, target_ty, target)
        self.out_ty = target_ty.out
        self.accum = target_ty.accum
        self.replace = target_ty.is_replace
        self.mask_ty = target_ty.mask
        self.out_value, *masks = _parts(context, builder, target_ty, target)
        self.out = _handle(context, builder, self.out_ty, self.out_value)
        if masks:
            (self.mask_value,) = _parts(context, builder, self.mask_ty, masks[0])
            self.mask = _handle(context, builder, self.mask_ty.parent, self.mask_value)
        else:
            self.mask = _NULL
        if isinstance(value_ty, gt.Expression):
            self.method = value_ty.method
            self.op = value_ty.op
            self.arg_types = value_ty.args
            self.arg_values = _parts(context, builder, value_ty, value)
        else:
            self.method = "store" if isinstance(value_ty, gt.Operand) else "store_scalar"
            self.op = None
            self.arg_types = [value_ty]
            self.arg_values = [value]
        self.op_in_c = self.op
        self.args = [
            (
                _handle(context, builder, ty, arg)
                if isinstance(ty, gt.Operand)
                else _c_value(builder, ty, arg)
            )
            for ty, arg in zip(self.arg_types, self.arg_values, strict=True)
        ]

    def emit(self):
        b = self.builder
        self.check_numbers()
        checks = list(self.needs_python())
        if not checks:
            self.call_c()
            return
        needs_python = checks[0]
        for check in checks[1:]:
            needs_python = b.or_(needs_python, check)
        with b.if_else(needs_python, likely=False) as (then, otherwise):
            with then:
                self.call_python()
            with otherwise:
                self.call_c()

    def check_numbers(self):
        """Raise an error if a number does not fit what takes it: the output or the operator."""
        if self.method == "select":
            return  # its operator depends on the type of the number
        for i, (ty, arg) in enumerate(zip(self.arg_types, self.args, strict=True)):
            if isinstance(ty, gt.Operand):
                continue
            if self.op is None:
                dtype = self.out_ty.dtype
            else:
                op = gt.op_from_type(self.op)
                dtype = op.type if i == 0 or op._type2 is None else op._type2
            check_fits(self.context, self.builder, ty, arg, dtype)

    # The same workarounds as in suitesparse_bugs.py. What depends only on the types is decided
    # here. The rest is checked when the code runs, and what is rare is left to python-graphblas.

    def needs_python(self):
        """Yield whether python-graphblas must do this update, for each reason."""
        b = self.builder
        mask = self.mask_ty
        is_plain = mask is None and self.accum is None
        if self.method in _PRODUCTS:
            if gt.op_from_type(self.op)._returns_output_index:
                yield _i1(1)  # _avoid_dot_product
            if self.method == "mxm":
                for arg in self.args:
                    yield self.is_zero(self.nvals("Matrix", arg))  # _is_empty_result
            elif _IS_BEFORE_10_6:
                for n in _shape(self.context, b, self.arg_types[0], self.arg_values[0]):
                    yield self.is_zero(n)  # _is_empty_result
            if mask is not None and not mask.complement:
                yield self.may_never_return()
        elif self.method == "select":
            dtype = self.arg_types[0].dtype
            if (op := gt.value_select(self.op, dtype)) is not None:
                yield b.not_(_is_exact(b, self.arg_types[1], self.args[1], dtype))
                self.op_in_c = op
        elif (
            self.method == "ewise_mult"
            and self.out_ty.ndim == 2
            and (self.replace or mask is not None and self.accum is not None)
        ):
            yield _i1(1)  # _copy_output, _turn_mask
        if _IS_BEFORE_10_6:
            if mask is not None and self.accum is not None and not mask.complement:
                nvals, full = self.mask_nvals_and_size()
                yield b.icmp_unsigned("==", nvals, full)  # _without_full_mask
            if self.method in _EWISE and is_plain:
                yield self.is_iso_output()  # _clear_iso_output

    def is_zero(self, n):
        return self.builder.icmp_unsigned("==", n, _i64(0))

    def nvals(self, kind, handle):
        return _query(self.context, self.builder, "nvals", kind, handle)

    def mask_nvals_and_size(self):
        """The number of elements that the mask has, and that it could have."""
        kind = self.out_ty.kind
        shape = _shape(self.context, self.builder, self.mask_ty.parent, self.mask_value)
        size = shape[0] if len(shape) == 1 else self.builder.mul(*shape)
        return self.nvals(kind, self.mask), size

    def may_never_return(self):
        """A quick test for ``_may_never_return``, which python-graphblas then does in full."""
        b = self.builder
        is_much = _i1(0)
        for ty, arg in zip(self.arg_types, self.args, strict=True):
            is_much = b.or_(is_much, b.icmp_unsigned(">", self.nvals(ty.kind, arg), _i64(256)))
        nvals, size = self.mask_nvals_and_size()
        rv = cgutils.alloca_once_value(b, _i1(0))
        with b.if_then(b.and_(is_much, b.icmp_unsigned(">", size, _i64(257))), likely=False):
            kind = self.out_ty.kind
            self.wait(kind, self.mask)  # it may change the format
            sparsity = self.get_option(_i32, "INT32", lib.GxB_SPARSITY_STATUS)
            is_dense = b.icmp_unsigned(">=", sparsity, _i32(min(lib.GxB_BITMAP, lib.GxB_FULL)))
            if kind == "Matrix":
                # GraphBLAS may turn it, and then chooses the format anew
                switch = self.get_option(_double, "FP64", lib.GxB_BITMAP_SWITCH)
                nvals, size = (b.uitofp(n, switch.type) for n in (nvals, size))
                is_above = b.fcmp_ordered(">", nvals, b.fmul(switch, size))
                is_dense = b.or_(is_dense, is_above)
            b.store(is_dense, rv)
        return b.load(rv)

    def get_option(self, ty, suffix, option):
        """An option of the mask."""
        out = cgutils.alloca_once(self.builder, ty)
        name = f"GxB_{self.out_ty.kind}_Option_get_{suffix}"
        _call(self.builder, name, self.mask, _i32(option), out)
        return self.builder.load(out)

    def is_iso_output(self):
        b = self.builder
        flag = cgutils.alloca_once_value(b, _i8(0))
        _call(b, f"GxB_{self.out_ty.kind}_iso", flag, self.out)
        rv = cgutils.is_true(b, b.load(flag))
        for arg in self.args:
            rv = b.and_(rv, b.icmp_unsigned("!=", arg, self.out))
        return rv

    def wait(self, kind, handle):
        info = _call(self.builder, f"GrB_{kind}_wait", handle, _i32(lib.GrB_MATERIALIZE))
        _check(self.context, self.builder, info, kind, handle)

    def prepare(self):
        """Finish the work that GraphBLAS deferred, where it would go wrong in the call."""
        mask = self.mask_ty
        if self.method == "store_scalar":
            may_fill = mask is None or mask.complement and not mask.structure
            if may_fill and self.accum is None:
                self.wait(self.out_ty.kind, self.out)  # _fills_output
        elif self.method in {"store", "apply", "apply_1st", "apply_2nd"} and (
            mask is not None or self.accum is not None
        ):
            for ty, arg in zip(self.arg_types, self.args, strict=True):
                if isinstance(ty, gt.Operand):
                    self.wait(ty.kind, arg)  # _sort_indices

    def call_c(self):
        b = self.builder
        self.prepare()
        kind = self.out_ty.kind
        method = self.method
        args = self.args
        is_transposed = [isinstance(ty, gt.Transposed) for ty in self.arg_types]
        if method == "store" and is_transposed[0]:
            name = "GrB_transpose"
            is_transposed = []  # the function itself transposes
        elif self.op is None:
            name = f"GrB_{kind}_assign"
            if method == "store_scalar":
                name += f"_{_suffix(self.arg_types[0])}"
            for n in _shape(self.context, b, self.out_ty, self.out_value):
                args = [*args, b.load(_global(b, "GrB_ALL")), n]
        else:
            args = [_operator(self.context, b, self.op_in_c), *args]
            if method in _PRODUCTS:
                name = f"GrB_{method}"
            elif method in _EWISE:
                name = f"GrB_{kind}_{_EWISE[method]}_BinaryOp"
            elif method == "apply":
                name = f"GrB_{kind}_apply"
            elif method == "apply_1st":
                name = f"GrB_{kind}_apply_BinaryOp1st_{_suffix(self.arg_types[0])}"
            elif method == "apply_2nd":
                name = f"GrB_{kind}_apply_BinaryOp2nd_{_suffix(self.arg_types[1])}"
            else:
                name = f"GrB_{kind}_select_{_suffix(self.arg_types[1])}"
        mask = self.mask_ty
        desc = _descriptor(
            b,
            self.replace,
            mask is not None and mask.complement,
            mask is not None and mask.structure,
            *[*is_transposed, False, False][:2],
        )
        accum = _operator(self.context, b, self.accum)
        info = _call(b, name, self.out, self.mask, accum, *args, desc)
        _check(self.context, b, info, kind, self.out)

    def call_python(self):
        b = self.builder
        context = self.context
        mask = self.mask_ty
        spec = [
            self.method,
            None if self.op is None else self.op.spec,
            [isinstance(ty, gt.Transposed) for ty in self.arg_types],
            None if mask is None else (mask.complement, mask.structure),
            None if self.accum is None else self.accum.spec,
            self.replace,
        ]
        pyapi = context.get_python_api(b)
        gil = pyapi.gil_ensure()
        objs = [_to_python(context, b, pyapi, self.out_ty, self.out_value)]
        if mask is None:
            objs.append(pyapi.make_none())
        else:
            objs.append(_to_python(context, b, pyapi, mask.parent, self.mask_value))
        for ty, arg in zip(self.arg_types, self.arg_values, strict=True):
            if isinstance(ty, gt.Transposed):
                (arg,) = _parts(context, b, ty, arg)
                ty = ty.parent
            if isinstance(ty, gt.Object):
                objs.append(_to_python(context, b, pyapi, ty, arg))
            else:
                objs.append(pyapi.from_native_value(ty, arg))
        spec = context.insert_const_string(b.module, json.dumps(spec))
        rv = _call_runtime(context, b, runtime.fallback, "s" + "O" * len(objs), spec, *objs)
        is_error = cgutils.is_null(b, rv)
        with cgutils.if_unlikely(b, is_error):
            _keep_exception(context, b, pyapi)
        for obj in [*objs, rv]:
            pyapi.decref(obj)
        pyapi.gil_release(gil)
        with cgutils.if_unlikely(b, is_error):
            context.call_conv.return_user_exc(b, runtime.Error)

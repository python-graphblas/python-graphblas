"""The Numba types of GraphBLAS objects, expressions and operators, and how they combine."""

import operator
import zlib
from pathlib import Path

import numpy as np
from numba.core import types
from numba.core.compiler import Flags
from numba.core.errors import NumbaTypeError
from numba.core.targetconfig import ConfigStack
from numba.core.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
    bound_function,
    infer_getattr,
    infer_global,
    signature,
)
from numba.core.typing.typeof import Purpose
from numba.extending import typeof_impl

from ... import backend, binary, dtypes, indexunary, monoid, replace, select, semiring, unary
from .. import lib
from ..dtypes import USE_OUR_NJIT, DataType, lookup_dtype
from ..mask import Mask as PythonMask
from ..matrix import Matrix, TransposedMatrix
from ..operator import find_opclass, get_typed_op
from ..operator.agg import Aggregator, TypedAggregator
from ..operator.base import OpBase, TypedOpBase
from ..operator.select import _VALUE_OPS
from ..scalar import Scalar
from ..ss import version_bug, version_major, version_minor
from ..vector import Vector

IS_SUPPORTED = backend == "suitesparse" and (version_major, version_minor) >= (10, 1)


def _version():
    """What compiled code depends on: the version of SuiteSparse, and the code of this package.

    Numba does not notice it if another module changes, so its cache on disk needs this too.
    """
    paths = sorted(Path(__file__).parent.glob("*.py"))
    code = zlib.crc32(b"".join(path.read_bytes() for path in paths))
    return f"SS {version_major}.{version_minor}.{version_bug}, {code:08x}"


VERSION = _version()


class Node(types.Type):
    """A value of named parts. Compiled code passes it as a struct; it needs no memory."""

    def __init__(self, *key, fields=()):
        self.fields = tuple(fields)
        parts = ", ".join(map(str, key))
        super().__init__(name=f"graphblas.{type(self).__name__}[{parts}]")


class Operand(types.Type):
    """What can be an operand of ``@``, ``|`` and ``&``."""


class Object(types.Callable, Operand):
    """A Matrix or a Vector: a reference to a block with its handle (see lower.py)."""

    mutable = True

    def __init__(self, kind, dtype_name):
        self.kind = kind
        self.ndim = 2 if kind == "Matrix" else 1
        self.dtype_name = dtype_name
        super().__init__(name=f"graphblas.{kind}[{dtype_name}]")

    @property
    def dtype(self):
        return lookup_dtype(self.dtype_name)

    def is_precise(self):
        """Numba asks each variable of a function, and a list asks the type of its items."""
        if ConfigStack.top_or_none() is not None:
            check_njit()
        return True

    # A call, as in ``w(mask, accum, replace)``
    def get_call_type(self, context, args, kws):
        return _updater_signature(self, args, kws)

    def get_call_signatures(self):
        return (), True

    def get_impl_key(self, sig):
        return Object


class Transposed(Node, Operand):
    kind = "Matrix"
    ndim = 2

    def __init__(self, parent):
        self.parent = parent
        self.dtype = parent.dtype
        super().__init__(parent, fields=[("parent", parent)])


class Mask(Node):
    def __init__(self, parent, structure, complement=False):
        self.parent = parent
        self.structure = structure
        self.complement = complement
        super().__init__(parent, structure, complement, fields=[("parent", parent)])


class Updater(Node):
    """``out(mask, accum, replace)``, which can be on the left of ``<<``."""

    def __init__(self, out, mask=None, accum=None, is_replace=False):
        self.out = out
        self.mask = mask
        self.accum = accum
        self.is_replace = is_replace
        fields = [("out", out)]
        if mask is not None:
            fields.append(("mask", mask))
        super().__init__(out, mask, accum, is_replace, fields=fields)


class Expression(Node):
    """An operation on ``args``. ``A @ B``, ``A | B`` and ``A & B`` have no ``op`` yet."""

    def __init__(self, method, op, args, kind=None, dtype_name=None):
        self.method = method
        self.op = op
        self.args = tuple(args)
        self.kind = kind
        self.dtype_name = dtype_name
        fields = [(f"arg{i}", arg) for i, arg in enumerate(args)]
        super().__init__(method, op, *args, fields=fields)


class ScalarValue(Node):
    """A Scalar: its value, and whether it has one. It is not a GrB_Scalar."""

    def __init__(self, dtype_name):
        self.dtype_name = dtype_name
        value = python_type(lookup_dtype(dtype_name))
        super().__init__(dtype_name, fields=[("value", value), ("is_present", types.boolean)])


class Op(types.Callable, types.Opaque):
    """An operator, such as ``semiring.min_plus`` or ``semiring.min_plus["FP64"]``.

    Only the second has ``type1``, and ``type2`` if that differs. ``gb_name`` is the symbol of a
    built-in operator. One that python-graphblas or a user made has none: ``key`` finds it, and
    its address goes into the code. Numba then does not cache the function on disk, since the
    address is another one in the next process.
    """

    def __init__(self, opclass, op_name, type1=None, type2=None, gb_name=None, op_key=None):
        self.spec = opclass, op_name, type1, type2, gb_name, op_key
        self.opclass, self.op_name, self.type1, self.type2, self.gb_name, self.op_key = self.spec
        super().__init__(name=f"graphblas.{opclass}[{', '.join(map(str, self.spec[1:]))}]")

    def get_call_type(self, context, args, kws):
        return _call_op_signature(self, args, kws)

    def get_call_signatures(self):
        return (), True

    def get_impl_key(self, sig):
        return Op


class DType(types.Opaque):
    def __init__(self, dtype_name):
        self.dtype_name = dtype_name
        super().__init__(name=f"graphblas.DataType[{dtype_name}]")


class Replace(types.Opaque):
    def __init__(self):
        super().__init__(name="graphblas.replace")


def is_ours():
    """Whether our decorator compiles the present function."""
    return getattr(ConfigStack.top_or_none(), "uses_graphblas", False)


def check_njit():
    if is_ours():
        return
    if any(getattr(flags, "uses_graphblas", False) for flags in ConfigStack()._stk._stack):
        raise NumbaTypeError(
            "This gives a Matrix or a Vector to a function that Numba compiles without the step "
            "that keeps updates. Use `graphblas.compiled.njit` for your own functions, instead of "
            "another decorator such as `register_jitable`. What Numba does with functions of its "
            "own, such as `x.copy()` and `x.reverse()` for a list, is not supported"
        )
    raise NumbaTypeError(USE_OUR_NJIT)


def has_object(ty):
    """Whether a value of this type is or has an object. The key of a type names all its parts.

    Only a StructRef can have a name of its own instead, so look at its fields.
    """
    key = f"{ty.key} {ty}"
    if "graphblas.Matrix[" in key or "graphblas.Vector[" in key:
        return True
    return isinstance(ty, types.StructRef) and any(map(has_object, ty.field_dict.values()))


def hides_objects(ty, data_model_manager):
    """Whether a value of this type can hold an object without a call of ``check_njit``.

    Numba calls these two methods for each argument of a function that it compiles. Those of an
    object call ``check_njit``. A list and a tuple ask their items, but a StructRef does not.
    """
    if not has_object(ty):
        return False
    with ConfigStack().enter(Flags()):  # as if ``numba.njit`` compiled a function with it
        try:
            ty.is_precise()
            data_model_manager[ty].get_argument_type()
        except NumbaTypeError:
            return False
    return True


# From Python values to types


def check_support():
    if not IS_SUPPORTED:
        raise NumbaTypeError(
            "Functions compiled by Numba can use GraphBLAS objects only with the suitesparse "
            f"backend and SuiteSparse:GraphBLAS 10.1 or later. This is {backend} "
            f"{version_major}.{version_minor}.{version_bug}. Call this function without njit."
        )


def object_type(kind, dtype):
    """The type of a Matrix or a Vector (``kind``) of this dtype."""
    check_support()
    return Object(kind, _builtin_name(dtype))


def _builtin_name(dtype):
    """The name of a dtype. Compiled code lacks what python-graphblas does for others."""
    if dtype._is_udt:
        raise NumbaTypeError(
            f"Compiled functions cannot use a user-defined type ({dtype}). Use one object for each "
            "field"
        )
    return dtype.name


if IS_SUPPORTED:
    # Numba reads these for each argument of a call, which is faster than ``_typeof_object``
    for _dtype in vars(dtypes).values():
        if isinstance(_dtype, DataType):
            _dtype._numba_matrix = Object("Matrix", _dtype.name)
            _dtype._numba_vector = Object("Vector", _dtype.name)


_OP_MODULES = {
    "UnaryOp": unary,
    "BinaryOp": binary,
    "Monoid": monoid,
    "Semiring": semiring,
    "SelectOp": select,
    "IndexUnaryOp": indexunary,
}
_ops = {}  # operators by key; kept for good, as is the compiled code that calls them


def _find_by_name(opclass, name):
    op = _OP_MODULES.get(opclass)
    for part in name.split("."):
        op = getattr(op, part, None)
    return op


def _keep(op):
    key = f"0x{id(op):x}"
    _ops[key] = op
    return key


def op_from_type(ty):
    """The operator that a type stands for."""
    if ty.op_key is not None:
        return _ops[ty.op_key]
    op = _find_by_name(ty.opclass, ty.op_name)
    if ty.type1 is None:
        return op
    return op[ty.type1 if ty.type2 is None else (ty.type1, ty.type2)]


def _op_type(op):
    opclass = find_opclass(op)[1]
    # A name that is not there takes long to look up, so first see if this operator is known
    is_builtin = f"0x{id(op):x}" not in _ops and _find_by_name(opclass, op.name) is op
    return Op(opclass, op.name, op_key=None if is_builtin else _keep(op))


def _typed_op_type(op):
    type2 = None if op._type2 is None else op._type2.name
    is_builtin = getattr(lib, op.gb_name, None) == op.gb_obj
    how = (op.gb_name, None) if is_builtin else (None, _keep(op))
    return Op(op.opclass, op.parent.name, op.type.name, type2, *how)


_OPCLASSES = {
    "unary": ["UnaryOp"],
    "binary": ["BinaryOp", "Monoid"],
    "monoid": ["Monoid"],
    "semiring": ["Semiring"],
    "select": ["SelectOp"],
}


def _get_typed(ty, dtype, dtype2=None, *, kind):
    """The type of the operator ``ty`` for operands of these dtypes."""
    if ty.opclass not in _OPCLASSES[kind]:
        need = " or a ".join(_OPCLASSES[kind])
        raise NumbaTypeError(f"Compiled functions need a {need} here, not {ty.op_name}")
    op = op_from_type(ty)
    if ty.type1 is None:
        op = get_typed_op(op, dtype, dtype2, kind=kind)
    if kind == "binary" and op.opclass == "Monoid":
        op = op.binaryop
    return _typed_op_type(op)


def value_select(ty, dtype):
    """The type of ``select.valuegt[dtype]`` for one such as ``select.valuegt["FP64"]``, else None.

    Python compares values of ``dtype`` in their own type too: see ``_value_select_in_own_type``.
    """
    op = op_from_type(ty)
    name = op.parent.name
    if name not in _VALUE_OPS or op.parent is not getattr(select, name) or op.type is dtype:
        return None
    return _typed_op_type(op.parent[dtype])


def _return_dtype(op):
    return _builtin_name(op_from_type(op).return_type)


def _typeof_object(x, c):
    if c.purpose is Purpose.constant:
        raise NumbaTypeError(f"Pass {x.name} as an argument: it cannot be a global variable")
    return object_type("Matrix" if isinstance(x, Matrix) else "Vector", x.dtype)


def _refuse(message):
    def typeof(x, c):
        raise NumbaTypeError(message)

    return typeof


for _class, _typeof in {
    Matrix: _typeof_object,
    Vector: _typeof_object,
    OpBase: lambda op, c: _op_type(op),
    TypedOpBase: lambda op, c: _typed_op_type(op),
    DataType: lambda dtype, c: DType(_builtin_name(dtype)),
    type(replace): lambda x, c: Replace(),
    Aggregator: _refuse("Compiled functions cannot use aggregators. Use a monoid"),
    TypedAggregator: _refuse("Compiled functions cannot use aggregators. Use a monoid"),
    TransposedMatrix: _refuse("Pass the Matrix, and use `A.T` in the compiled function"),
    PythonMask: _refuse("Pass the object, and use `m.S` or `m.V` in the compiled function"),
    Scalar: _refuse("Pass the value of the Scalar, `s.value`, to the compiled function"),
}.items():
    typeof_impl.register(_class)(_typeof)


def _dtype_name(ty):
    """The name of the dtype that an argument such as ``float`` or ``"INT8"`` gives, or None."""
    if isinstance(ty, DType):
        return ty.dtype_name
    if isinstance(ty, types.StringLiteral):
        return lookup_dtype(ty.literal_value).name
    if isinstance(ty, types.Function) and ty.typing_key in {bool, int, float}:
        return lookup_dtype(ty.typing_key).name
    if isinstance(ty, types.NumberClass):
        return lookup_dtype(str(ty.instance_type)).name
    return None


def _is_number(ty):
    return isinstance(ty, (types.Integer, types.Float, types.Boolean))


def value_dtype(ty):
    """The dtype of a number, as python-graphblas types it."""
    ty = types.unliteral(ty)
    return dtypes.BOOL if ty is types.boolean else lookup_dtype(str(ty))


# How Python types the numbers that adapt to what they are combined with. Compiled code cannot tell
# a Python int from a ``np.int64``, or a float from a ``np.float64``, and takes both as the former.
_WEAK = {types.boolean: False, types.int64: 0, types.uint64: 0, types.float64: 0.0}


def _number_dtype(op, ty, operand):
    """The dtype of a number beside ``operand``: a Python number adapts to the values of that.

    It must then fit. Compiled code checks that when it runs (see ``check_fits`` in lower.py).
    """
    if op_from_type(op).is_positional:  # such as firsti, which uses no value
        return value_dtype(ty)
    dtype = operand.dtype
    ty = types.unliteral(ty)
    number = _WEAK[ty] if ty in _WEAK else value_dtype(ty).np_type
    return lookup_dtype(np.result_type(dtype.np_type, number))


def python_type(dtype):
    """The type that values of ``dtype`` have once they are Python numbers."""
    if dtype == dtypes.UINT64:
        return types.uint64
    return {
        "b": types.boolean,
        "i": types.int64,
        "u": types.int64,
        "f": types.float64,
        "c": types.complex128,
    }[dtype.np_type.kind]


_RANK = {
    types.boolean: 0,
    types.int64: 1,
    types.uint64: 1,
    types.float64: 2,
    types.complex128: 3,
}


def _get_signature(dtype, default, *indices):
    """``x.get(*indices, default)``. In Python, the default can be of another type than ``x``."""
    default = types.unliteral(default)
    if not _is_number(default) and not isinstance(default, types.Complex):
        return None
    # The first one if both are integers, and the default must then fit
    value = max(python_type(dtype), python_type(value_dtype(default)), key=_RANK.get)
    return signature(value, *indices, default)


# Calls: ``w(mask, accum, replace)`` and ``op(...)``


def _updater_signature(out, args, kws):
    mask = accum = None
    is_replace = False
    for arg in args:
        if isinstance(arg, Mask):
            mask = arg
        elif isinstance(arg, Replace):
            is_replace = True
        elif isinstance(arg, Op):
            accum = arg
        else:
            raise NumbaTypeError(f"Expected a mask, an operator or `replace`; got {arg}")
    if kws:
        raise NumbaTypeError(
            f"Compiled functions cannot use `{next(iter(kws))}=` here. Write `w(m.S, binary.plus, "
            "replace) << ...`, without what you do not need"
        )
    if is_replace and mask is None:
        raise NumbaTypeError("`replace` needs a mask")
    if mask is not None and mask.parent.kind != out.kind:
        raise NumbaTypeError(f"The mask of a {out.kind} must be a {out.kind}")
    if accum is not None:
        accum = _get_typed(accum, out.dtype, kind="binary")
    return signature(Updater(out, mask, accum, is_replace), *args).replace(recvr=out)


def _call_op_signature(op, args, kws):
    """``op(A @ B)``, ``op(A | B)``, ``op(A & B)``, ``op(A)``, ``op(A, 1)`` or ``op(1, A)``."""
    args = [types.unliteral(arg) for arg in args]
    x, y = [*args, None, None][:2]
    if kws or len(args) > 2:
        rv = None
    elif y is None and isinstance(x, Expression) and x.op is None:
        rv = _infix_type(op, x)
    elif y is None and isinstance(x, Operand):
        op = _get_typed(op, x.dtype, kind="unary")
        rv = Expression("apply", op, args, x.kind, _return_dtype(op))
    elif isinstance(x, Operand) and _is_number(y) and op.opclass == "SelectOp":
        op = _get_typed(op, x.dtype, value_dtype(y), kind="select")
        rv = Expression("select", op, args, x.kind, x.dtype.name)
    elif isinstance(x, Operand) and _is_number(y):
        op = _get_typed(op, x.dtype, _number_dtype(op, y, x), kind="binary")
        rv = Expression("apply_2nd", op, args, x.kind, _return_dtype(op))
    elif _is_number(x) and isinstance(y, Operand):
        op = _get_typed(op, _number_dtype(op, x, y), y.dtype, kind="binary")
        rv = Expression("apply_1st", op, args, y.kind, _return_dtype(op))
    else:
        rv = None
    if rv is None:
        raise NumbaTypeError(
            f"Compiled functions can call {op.op_name} as op(A @ B), op(A | B), op(A & B), op(A), "
            "op(A, number) or op(number, A), without keywords. Name each expression inside it "
            "first, with .new()"
        )
    return signature(rv, *args)


def _infix_type(op, infix):
    x, y = infix.args
    if infix.method == "matmul":
        op = _get_typed(op, x.dtype, y.dtype, kind="semiring")
        method, kind = {
            (2, 2): ("mxm", "Matrix"),
            (2, 1): ("mxv", "Vector"),
            (1, 2): ("vxm", "Vector"),
            (1, 1): ("inner", "Scalar"),
        }[x.ndim, y.ndim]
    else:
        op = _get_typed(op, x.dtype, y.dtype, kind="binary")
        method, kind = infix.method, x.kind
        if kind != y.kind:
            raise NumbaTypeError("Compiled functions cannot combine a Matrix and a Vector")
    return Expression(method, op, infix.args, kind, _return_dtype(op))


# Python's operators


def _infix_template(function, method):
    @infer_global(function)
    class Infix(AbstractTemplate):
        def generic(self, args, kws):
            if len(args) == 2 and all(isinstance(arg, Operand) for arg in args):
                return signature(Expression(method, None, args), *args)
            return None


_infix_template(operator.matmul, "matmul")
_infix_template(operator.or_, "ewise_add")
_infix_template(operator.and_, "ewise_mult")


@infer_global(operator.invert)
class _Invert(AbstractTemplate):
    def generic(self, args, kws):
        if isinstance(arg := args[0], Mask):
            return signature(Mask(arg.parent, arg.structure, not arg.complement), arg)
        return None


def update(x, y):
    """``x << y`` in a function that ``graphblas.compiled.njit`` compiles (see pipeline.py)."""
    return x << y


def keep(x):
    """Do nothing. Numba does not know this, so it keeps an assignment to ``x`` before this."""


@infer_global(keep)
class _Keep(AbstractTemplate):
    def generic(self, args, kws):
        return signature(types.none, *args)


@infer_global(update)
class _Update(AbstractTemplate):
    def generic(self, args, kws):
        target, value = args
        if not isinstance(target, (Object, Updater)):
            return self.context.resolve_function_type(operator.lshift, args, kws)
        out = target.out if isinstance(target, Updater) else target
        if _is_number(value) or isinstance(value, Operand) and value.kind == out.kind:
            return signature(types.none, target, types.unliteral(value))
        if isinstance(value, Expression) and value.op is None:
            raise NumbaTypeError("Choose an operator, such as `w << semiring.plus_times(A @ v)`")
        if isinstance(value, Expression) and value.kind == out.kind:
            return signature(types.none, target, value)
        raise NumbaTypeError(f"Compiled functions cannot store {value} in a {out.kind}")


@infer_global(operator.truth)
class _Truth(AbstractTemplate):
    """``while todo:`` for a list of objects. What Numba has for this is a function of its own."""

    def generic(self, args, kws):
        if len(args) == 1 and isinstance(args[0], types.List) and has_object(args[0]):
            return signature(types.boolean, *args)


@infer_global(operator.setitem)
class _SetItem(AbstractTemplate):
    def generic(self, args, kws):
        target, index, value = args
        if not isinstance(target, (Object, Updater)):
            return None
        indices = tuple(index) if isinstance(index, types.BaseTuple) else (index,)
        if (
            isinstance(target, Updater)
            or len(indices) != target.ndim
            or not all(isinstance(i, types.Integer) for i in indices)
            or not _is_number(value)
        ):
            raise NumbaTypeError(
                "Compiled functions can assign one number, as in `v[i] = x` and `A[i, j] = x`. "
                "To assign to all elements, use `w << x` or `w(mask) << x` instead of `w[:] = x`"
            )
        index = types.int64 if target.ndim == 1 else types.UniTuple(types.int64, 2)
        return signature(types.none, target, index, types.unliteral(value))


@infer_global(operator.getitem)
class _GetItem(AbstractTemplate):
    def generic(self, args, kws):
        if isinstance(args[0], Object):
            raise NumbaTypeError(
                "Compiled functions cannot index a Matrix or a Vector. To read an element, use "
                "`v.get(i, default)` or `A.get(i, j, default)`"
            )


def _new_object(kind, *dims):
    @infer_global({"Vector": Vector, "Matrix": Matrix}[kind])
    class New(AbstractTemplate):
        def generic(self, args, kws):
            if kws or len(args) != 1 + len(dims) or (name := _dtype_name(args[0])) is None:
                usage = f"{kind}({', '.join(['dtype', *dims])})"
                raise NumbaTypeError(f"Compiled functions can create only an empty `{usage}`")
            check_njit()
            if not all(isinstance(arg, types.Integer) for arg in args[1:]):
                raise NumbaTypeError(f"{', '.join(dims)} must be of type int")
            return signature(
                object_type(kind, lookup_dtype(name)), args[0], *[types.int64] * len(dims)
            )


_new_object("Vector", "size")
_new_object("Matrix", "nrows", "ncols")


# Attributes and methods


def _method(usage):
    """Make a method. If its arguments do not fit, the error says how to use it."""

    def decorator(func):
        @bound_function("graphblas." + func.__name__.removeprefix("resolve_"))
        def resolve(self, ty, args, kws):
            if (rv := func(self, ty, args, kws)) is None:
                raise NumbaTypeError(f"Compiled functions can use this only as `{usage}`")
            return rv

        return resolve

    return decorator


@infer_getattr
class _ObjectAttributes(AttributeTemplate):
    key = Object

    def generic_resolve(self, ty, attr):
        if attr.startswith("_"):  # Numba looks for some of its own
            return
        raise NumbaTypeError(
            f"Compiled functions cannot use `{attr}` of a {ty.kind}. Do this in Python, before or "
            "after the call, or write it with an operator, such as `semiring.plus_times(A @ v)`"
        )

    def resolve_S(self, ty):
        return Mask(ty, True)

    def resolve_V(self, ty):
        return Mask(ty, False)

    def resolve_T(self, ty):
        return Transposed(ty) if ty.ndim == 2 else None

    def resolve_nvals(self, ty):
        return types.int64

    def resolve_size(self, ty):
        return types.int64 if ty.ndim == 1 else None

    def resolve_nrows(self, ty):
        return types.int64 if ty.ndim == 2 else None

    resolve_ncols = resolve_nrows

    @_method("x.dup()")
    def resolve_dup(self, ty, args, kws):
        return None if args or kws else signature(ty)

    @_method("x.clear()")
    def resolve_clear(self, ty, args, kws):
        return None if args or kws else signature(types.none)

    @_method("v.get(i, default)` or `A.get(i, j, default)")
    def resolve_get(self, ty, args, kws):
        if kws or len(args) != ty.ndim + 1:
            return None
        return _get_signature(ty.dtype, args[-1], *[types.int64] * ty.ndim)

    @_method("v.reduce(monoid)` for a Vector `v")
    def resolve_reduce(self, ty, args, kws):
        return _reduce_signature(ty, args, kws, 1)

    @_method("A.reduce_scalar(monoid)` for a Matrix `A")
    def resolve_reduce_scalar(self, ty, args, kws):
        return _reduce_signature(ty, args, kws, 2)


def _reduce_signature(ty, args, kws, ndim):
    if kws or len(args) != 1 or ty.ndim != ndim or not isinstance(args[0], Op):
        return None
    op = _get_typed(args[0], ty.dtype, kind="monoid")
    return signature(Expression("reduce", op, (ty,), "Scalar", _return_dtype(op)), *args)


@infer_getattr
class _ExpressionAttributes(AttributeTemplate):
    key = Expression

    @_method("semiring.plus_times(A @ B).new()")
    def resolve_new(self, ty, args, kws):
        if args or kws or ty.op is None:
            return None
        if ty.kind == "Scalar":
            return signature(ScalarValue(ty.dtype_name))
        return signature(Object(ty.kind, ty.dtype_name))


@infer_getattr
class _ScalarAttributes(AttributeTemplate):
    key = ScalarValue

    def resolve_value(self, ty):
        return types.Optional(ty.fields[0][1])

    @_method("s.get(default)")
    def resolve_get(self, ty, args, kws):
        if kws or len(args) != 1:
            return None
        return _get_signature(lookup_dtype(ty.dtype_name), args[0])

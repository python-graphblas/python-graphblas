"""The optional C accelerator for small calls.

The Python code is the specification, and works alone. If the extension module ``_accel`` was
built, it changes two things:

- ``BaseType``, ``AmbiguousAssignOrExtract`` and ``Updater`` get a base class in C. It has their
  attributes, and makes the costly ones (the cffi pointer ``gb_obj``, the name,
  ``resolved_indexes``, ``kwargs``) when they are first used.
- ``install`` puts a C function in front of some methods. It handles the common case, and calls the
  Python method for everything else.

The accelerator holds no rules about operators, dtypes or workarounds. When a method gets an
operator with some dtypes for the first time, the Python method builds the expression, and
``make_plan`` tells the accelerator what it chose. The rules about workarounds are in
``suitesparse_bugs.quick_checks``.

To trace calls, use a ``Recorder``: then Python does everything. If you replace a function or method
that others call, C does not notice: ``base.call``, ``Vector._update``, or ``Vector.ewise_add`` for
``v | w``.

The C code declares the GraphBLAS functions that it calls. ``_find_functions`` compares that with
what cffi knows, and if anything differs, the accelerator stays off with a warning.

The environment variable ``PYTHON_GRAPHBLAS_PURE`` chooses, here and in ``setup.py``: ``1`` means no
accelerator, and ``0`` that it is an error not to have it. By default, it is used if it was built.
"""

import copyreg
import inspect
import os
import warnings
import zlib
from pathlib import Path

from . import ffi

# The functions that compute an expression, by their kind in ``PLAN_FUNCTIONS`` in ``_accel.c``.
# They take the output, the mask (not ToScalar), the accumulator, the operator, one operand (two
# if Binary) and the descriptor.
_FUNCTIONS = {
    "GrB_Vector_reduce_Monoid_Scalar": "ToScalar",
    "GrB_Matrix_reduce_Monoid_Scalar": "ToScalar",
    "GrB_Matrix_reduce_Monoid": "Unary",
    "GrB_Matrix_reduce_BinaryOp": "Unary",
    "GrB_Vector_apply": "Unary",
    "GrB_Matrix_apply": "Unary",
    "GrB_mxm": "Binary",
    "GrB_mxv": "Binary",
    "GrB_vxm": "Binary",
    **{
        f"GrB_{kind}_{method}_{opclass}": "Binary"
        for kind in ("Vector", "Matrix")
        for method in ("eWiseAdd", "eWiseMult")
        for opclass in ("BinaryOp", "Monoid")
    },
}


def _address(cdata):
    return int(ffi.cast("uintptr_t", cdata))


def _find_functions(accel):
    """Return the address of each GraphBLAS function that the accelerator calls, by name.

    Raise ImportError if one is missing or has other parameters than ``_accel.c`` declares, or if a
    constant differs.
    """
    from suitesparse_graphblas import lib  # both backends use its functions

    if (
        lib.GrB_SUCCESS != accel.SUCCESS
        or lib.GrB_NO_VALUE != accel.NO_VALUE
        # The first is the last API error, and the second the first execution error
        or not lib.GrB_PANIC < accel.LAST_API_ERROR <= lib.GrB_NOT_IMPLEMENTED
    ):
        raise ImportError("the return codes of GraphBLAS are not those that it was written for")
    types = {name: name for name in accel.TYPE_NAMES}
    if not hasattr(lib, "GxB_FC64") and not hasattr(lib, "GrB_FC64"):
        del types["FC32"], types["FC64"]
    int_ = ffi.typeof("int")
    parameters = {}
    names = {}
    for name, args in accel.SIGNATURES.items():
        parameters[name] = [
            "pointer" if "*" in arg else ffi.typeof(arg.strip()) for arg in args[1:-1].split(",")
        ]
        if name.endswith("_"):
            names.update((f"{name}{type_}", name) for type_ in types)
        elif name.startswith("G"):
            names[name] = name
    rv = {}
    for name, declared in (names | _FUNCTIONS).items():
        ss_name = name if hasattr(lib, name) else f"GxB_{name[4:]}"  # as ``utils.libget`` does
        if not hasattr(lib, ss_name):
            raise ImportError(f"GraphBLAS has no function {name}")
        func = ffi.addressof(lib, ss_name)
        ctype = ffi.typeof(func)
        args = [
            "pointer" if arg.kind == "pointer" else int_ if arg.kind == "enum" else arg
            for arg in ctype.args
        ]
        if args != parameters[declared]:
            raise ImportError(
                f"{ss_name} is {ctype.cname} in GraphBLAS, "
                f"but was expected to take {accel.SIGNATURES[declared]}"
            )
        rv[name] = _address(func)
    return rv


def _check_source(accel):
    """Raise ImportError if ``_accel.c`` has changed since it was compiled, as after ``git pull``.

    An installed package does not have the file, and an editable install does.
    """
    try:
        source = Path(__file__).with_name("_accel.c").read_bytes()
    except FileNotFoundError:
        return
    if zlib.crc32(source) >> 1 != accel.SOURCE_HASH:  # as in setup.py
        raise ImportError("it was compiled from another version of _accel.c. Please install again")


def _load():
    """Return the module ``_accel`` when it is ready to hold GraphBLAS objects, or None."""
    choice = os.environ.get("PYTHON_GRAPHBLAS_PURE") or None
    if choice not in {None, "0"}:
        return None
    try:
        import _cffi_backend

        import graphblas.core._accel as accel

        _check_source(accel)
        functions = _find_functions(accel)
    except ImportError as exc:
        if choice == "0":
            raise ImportError(
                f"PYTHON_GRAPHBLAS_PURE=0 requires the C accelerator, but {exc}"
            ) from exc
        if not isinstance(exc, ModuleNotFoundError):  # else it was not built
            warnings.warn(
                f"The C accelerator is off, so small calls take longer: {exc}", stacklevel=2
            )
        return None
    kinds = ("Scalar", "Vector", "Matrix")
    objects = {f"GrB_{kind}*": ffi.typeof(f"GrB_{kind}*") for kind in kinds}
    objects["void*"] = ffi.typeof("void*")
    objects["ffi_new"] = ffi.new
    objects["CData"] = ffi.CData
    objects["cffi_api"] = _cffi_backend._C_API
    accel.setup(objects, functions)
    accel.functions = functions
    return accel


_accel = _load()


def _plan_makers():
    """Return the functions that say what the accelerator may remember about an operator."""
    # The accelerator calls them at any time, also when Python exits and cannot import any more
    from .matrix import MatrixExpression
    from .operator import OpBase, TypedOpBase
    from .scalar import ScalarExpression
    from .suitesparse_bugs import quick_checks
    from .vector import VectorExpression

    n_operands = {"ToScalar": 1, "Unary": 1, "Binary": 2}

    def may_remember(op):
        """Whether the accelerator may keep ``op`` alive."""
        return isinstance(op, (OpBase, TypedOpBase)) and not getattr(op, "parent", op)._anonymous

    def make_plan(op, expr, left, right):
        """Return how to make an expression like ``expr``, which a method made for ``op``.

        The plan is used whenever that method gets the same operator, with operands of the same
        classes and dtypes (which are built in), and shapes that match. None means to ask again
        next time, and an empty Plan to leave such expressions to Python.
        """
        if not may_remember(op):
            return None
        if type(expr) not in {ScalarExpression, VectorExpression, MatrixExpression}:
            return _accel.Plan()
        operands = [left] if right is None else [left, right]
        if (
            n_operands.get(_FUNCTIONS.get(expr.cfunc_name)) != len(operands)
            or len(expr.args) != len(operands)
            or any(x is not y for x, y in zip(expr.args, operands, strict=True))
            or not isinstance(expr.op, TypedOpBase)
            or expr.dtype._is_udt
            or expr._value is not None
            or expr._right_literal is not None
            or type(expr) is ScalarExpression
            and (expr._is_cscalar or expr._scalar_as_vector)
            or (checks := quick_checks(expr, _accel)) is None
        ):
            return _accel.Plan()
        function = _accel.functions[expr.cfunc_name]
        return _accel.Plan(expr, len(operands), function, _address(expr.op._carg), checks)

    def make_accum(accum, updater):
        """Return the typed operator that ``C(accum)`` chose for its ``updater``, or None."""
        if not may_remember(accum):
            return None
        typed = updater.kwargs["accum"]
        return _accel.accum_plan(typed, _address(typed._carg))

    return make_plan, make_accum


def _resolver_maker():
    """Return a function that makes the IndexerResolver of an element.

    It gets the indexed object, and an index in range and a size for each dimension.
    """
    from ..dtypes import _INDEX
    from .expr import AxisIndex, IndexerResolver
    from .scalar import _as_scalar

    def make_resolver(parent, *index_and_size):
        rv = object.__new__(IndexerResolver)
        rv.obj = parent
        rv.indices = [
            AxisIndex(None, _as_scalar(index, _INDEX, is_cscalar=True), None, size)
            for index, size in zip(index_and_size[::2], index_and_size[1::2], strict=True)
        ]
        rv.shape = ()
        return rv

    return make_resolver


def _reducer(*slots):
    """Return ``__reduce__`` for a class whose base class in C has these ``__slots__``."""

    def __reduce__(self):
        state = {name: getattr(self, name) for name in slots if hasattr(self, name)}
        return copyreg.__newobj__, (type(self),), (getattr(self, "__dict__", None), state)

    return __reduce__


def install():
    """Put the fast functions in front of the methods, when all classes are defined."""
    if _accel is None:
        return
    import numpy as np

    from .. import backend, config, dtypes
    from . import base, expr, infix, lib, mask, operator, recorder, suitesparse_bugs
    from .descriptor import _desc_map
    from .matrix import Matrix, MatrixExpression, TransposedMatrix
    from .scalar import Scalar, ScalarExpression, ScalarIndexExpr
    from .vector import Vector, VectorExpression

    make_plan, make_accum = _plan_makers()
    is_cscalar = Scalar.from_value.__func__.__kwdefaults__["is_cscalar"]
    objects = {
        "Scalar": Scalar,
        "Vector": Vector,
        "Matrix": Matrix,
        "TransposedMatrix": TransposedMatrix,
        "ScalarIndexExpr": ScalarIndexExpr,
        "ScalarExpression": ScalarExpression,
        "Updater": expr.Updater,
        "VectorExpression": VectorExpression,
        "MatrixExpression": MatrixExpression,
        "np_integer": np.integer,
        "replace_": base.replace_singleton,
        "index_dtype": dtypes._INDEX,
        "finish_pending": base._finish_pending,
        "base_vars": vars(base),
        "get_recorder": base._recorder.get,
        "sole": base._sole,
        "config": config,
        "make_plan": make_plan,
        "make_accum": make_accum,
        "make_resolver": _resolver_maker(),
        "check_status": base.check_status,
        "numbers": (
            is_cscalar,
            Scalar(bool, is_cscalar=None, name="")._is_cscalar,
            int(suitesparse_bugs.ss_lib.GxB_SPARSITY_STATUS),
            int(suitesparse_bugs.ss_lib.GxB_FORMAT),
            _address(lib.GrB_ALL),
            int(lib.GrB_MATERIALIZE),
            suitesparse_bugs.quick_assign_checks(_accel),
        ),
        # In the order of ``descriptor_index``
        "descriptors": [
            0 if desc is None else _address(desc._carg)
            for desc in (
                _desc_map[tuple(bool(i >> bit & 1) for bit in range(5))] for i in range(32)
            )
        ],
        **{
            name: getattr(mask, name)
            for name in (
                "StructuralMask",
                "ValueMask",
                "ComplementedStructuralMask",
                "ComplementedValueMask",
            )
        },
    }
    infix_types = {
        f"{kind}{name}Expr": getattr(infix, f"{kind}{name}Expr")
        for kind in ("Vector", "Matrix")
        for name in ("EwiseAdd", "EwiseMult", "MatMul")
    }
    types = {}
    aliases = {}  # the usual ways to give a dtype
    for name in _accel.TYPE_NAMES:
        if (dtype := getattr(dtypes, name, None)) is not None:
            types[name] = dtype, ffi.typeof(f"{dtype.c_type}*"), _address(dtype._carg)
            aliases |= dict.fromkeys((name, dtype.np_type.name, dtype.np_type.type))
    aliases |= dict.fromkeys((bool, int, float, complex, "bool", "int", "float", "complex"))
    objects["dtypes_by_key"] = {
        key: dtypes.lookup_dtype(key)
        for key in aliases
        if key not in {complex, "complex"} or "FC64" in types
    }
    ss = [None, None]  # not on the vanilla backend
    if backend == "suitesparse":
        from .ss import matrix as ss_matrix
        from .ss import vector as ss_vector

        ss = [ss_vector.ss, ss_matrix.ss]
    slot_owners = {
        "expr": base.BaseExpression,
        "vexpr": VectorExpression,
        "mexpr": MatrixExpression,
        "sexpr": ScalarExpression,
        "mask": mask.Mask,
        "vss": ss[0],
        "mss": ss[1],
        "infix": infix.InfixExprBase,
        "vinfix": infix.VectorInfixExpr,
        "minfix": infix.MatrixInfixExpr,
        "vmatmul": infix.VectorMatMulExpr,
        "transposed": TransposedMatrix,
    }
    _accel.install({**objects, **infix_types}, types, slot_owners)

    where = {}  # the class and name of each fast method
    objects_of = {Vector, Matrix}  # they share functions, which take only objects of ``cls``

    def wrap(cls, name, function, arg=0, *extra):
        owner = cls if cls in objects_of and name != "__new__" else None
        method = _accel.method(function, getattr(cls, name), owner, arg, *extra)
        setattr(cls, name, staticmethod(method) if name == "__new__" else method)
        where[method] = cls, name

    def wrap_property(cls, name, function, *extra):
        owner = cls if cls in objects_of else None
        prop = _accel.property(function, vars(cls)[name], owner, *extra)
        setattr(cls, name, prop)
        where[prop] = cls, name

    def wrap_classmethod(cls, name, function, arg=0):
        setattr(cls, name, _accel.classmethod(function, vars(cls)[name], cls, arg))
        where[getattr(cls, name)] = cls, name

    def default_op(method):
        return inspect.signature(method).parameters["op"].default

    # The base class frees the handle, so there is no need for ``__del__``, but a subclass that has
    # one may call it
    finalizers = {cls: cls.__del__ for cls in (Scalar, Vector, Matrix)}
    for cls in finalizers:
        del cls.__del__
    init_subclass = base.BaseType.__init_subclass__.__func__

    def __init_subclass__(cls, **kwargs):
        init_subclass(cls, **kwargs)
        if hasattr(cls, "__del__"):
            for parent in finalizers.keys() & set(cls.__mro__):
                parent.__del__ = finalizers[parent]

    base.BaseType.__init_subclass__ = classmethod(__init_subclass__)
    for cls, n_indices in [(Vector, 1), (Matrix, 2)]:
        wrap_property(cls, "nvals", "get_nvals")
        wrap_property(cls, "_nvals", "get_nvals")
        wrap(cls, "get", "get_element", n_indices)
        wrap(cls, "__getitem__", "get_item")
        wrap(cls, "__setitem__", "set_item")
        wrap(cls, "__new__", "new_object", n_indices - 1)
        wrap(cls, "dup", "dup_object")
        wrap(cls, "__call__", "make_updater")
        wrap(cls, "__lshift__", "update")
        wrap(cls, "update", "update")
        wrap(cls, "apply", "unary_method", _accel.M_APPLY)
        for i, name in enumerate(("__or__", "__and__", "__matmul__")):
            wrap(cls, name, "infix", i)
        if ss[0] is not None:
            wrap_property(ss[n_indices - 1], "format", "ss_format", {}, n_indices - 1)
    wrap(expr.Updater, "__lshift__", "update", 1)
    wrap(expr.Updater, "update", "update", 1)
    for cls, name, arg in [
        (Vector, "reduce", _accel.M_REDUCE),
        (Matrix, "reduce_scalar", _accel.M_REDUCE),
        (Matrix, "reduce_rowwise", _accel.M_REDUCE_ROWWISE),
        (Matrix, "reduce_columnwise", _accel.M_REDUCE_COLUMNWISE),
    ]:
        wrap(cls, name, "unary_method", arg, default_op(getattr(cls, name)))
    wrap(ScalarExpression, "new", "scalar_expression_new")
    for cls in (ScalarExpression, VectorExpression, MatrixExpression):
        for name in ("get", "value", "nvals", "_nvals", "is_empty", "_is_empty"):
            if name in vars(cls):
                wrap_property(cls, name, "computed_attribute", name)
    wrap_classmethod(Scalar, "from_value", "scalar_from_value")
    wrap_property(Scalar, "value", "scalar_value")
    for name in ("nvals", "_nvals"):
        wrap_property(Scalar, name, "scalar_nvals")
    for name in ("is_empty", "_is_empty"):
        wrap_property(Scalar, name, "scalar_nvals", True)
    wrap_property(ScalarIndexExpr, "value", "index_value")
    if not is_cscalar:  # scripts/bizarro_scalars.sh changes this default as well
        wrap(ScalarIndexExpr, "new", "index_new")
    wrap(base.BaseExpression, "new", "expression_new")
    classes = [
        cls
        for module in (operator.binary, operator.monoid, operator.semiring)
        for cls in vars(module).values()
        if isinstance(cls, type)
        and issubclass(cls, (operator.OpBase, operator.TypedOpBase))
        and getattr(cls, "opclass", cls.__name__) in {"BinaryOp", "Monoid", "Semiring"}
        and "__call__" in vars(cls)
    ]
    for cls in dict.fromkeys(classes):
        wrap(cls, "__call__", "call_op")

    delitem = operator.OpBase.__delitem__

    def __delitem__(self, type_):
        delitem(self, type_)
        _accel.forget_plans()

    operator.OpBase.__delitem__ = __delitem__

    # Pickle and copy, as Python does without the accelerator. A plan is not needed to use an
    # expression, and it has addresses.
    copyreg.pickle(_accel.Method, lambda method: (getattr, where[method]))
    copyreg.pickle(_accel.Property, lambda prop: (inspect.getattr_static, where[prop]))
    copyreg.pickle(_accel.Plan, lambda plan: (type(None), ()))
    expr.AmbiguousAssignOrExtract.__reduce__ = _reducer("parent", "resolved_indexes", "_value")
    expr.Updater.__reduce__ = _reducer("parent", "kwargs", "opts")
    if recorder._recorder.get(base._prev_recorder) is not None:
        _accel.note_recorder()

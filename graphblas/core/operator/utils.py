import math
import numbers
from types import BuiltinFunctionType, FunctionType, ModuleType

from ... import (
    _STANDARD_OPERATOR_NAMES,
    _config_bool,
    backend,
    binary,
    indexbinary,
    indexunary,
    monoid,
    op,
    select,
    semiring,
    unary,
)
from ...dtypes import UINT64, lookup_dtype, unify
from ..expr import InfixExprBase
from ..udt import _monoid_pair_type
from ..utils import _Pointer
from .base import (
    _SS_OPERATORS,
    OpBase,
    OpPath,
    ParameterizedUdf,
    TypedOpBase,
    _builtin_to_op,
    _hasop,
    find_opclass,
)
from .binary import BinaryOp
from .indexbinary import IndexBinaryOp
from .indexunary import IndexUnaryOp
from .monoid import Monoid
from .select import SelectOp
from .semiring import Semiring
from .unary import UnaryOp

# Now initialize all the things!
try:
    UnaryOp._initialize()
    IndexUnaryOp._initialize()
    SelectOp._initialize()
    BinaryOp._initialize()
    Monoid._initialize()
    Semiring._initialize()
    # IndexBinaryOp has no built-ins, but must be marked initialized. Until it is,
    # ``register_new`` records a user's op name as standard, and a standard op pickles
    # by name, which a new process cannot resolve.
    IndexBinaryOp._initialize()
    # Every op in the namespaces now is python-graphblas's own, including those made
    # outside ``register_new`` (cdiv, truediv, rtruediv, the cdiv semirings) and those
    # made on first use (binom). Record them all as standard, so they pickle by name
    # and ``literals._is_builtin_op`` counts them as built-in.
    for _module in [binary, unary, monoid, semiring, indexunary, select, indexbinary]:
        _modname = _module.__name__.rsplit(".", 1)[-1]
        _STANDARD_OPERATOR_NAMES.update(f"{_modname}.{key}" for key in _module._delayed)
        for _val in list(vars(_module).values()):
            if isinstance(_val, (OpBase, ParameterizedUdf)) and not _val._anonymous:
                _STANDARD_OPERATOR_NAMES.add(f"{_modname}.{_val.name}")
    del _module, _modname, _val
except Exception:  # pragma: no cover (debug)
    # Exceptions here can often get ignored by Python
    import traceback

    traceback.print_exc()
    raise


# agg.py imports get_typed_op from this module, so this module cannot import the
# Aggregator classes when it loads. agg.py registers them here at the end of its own
# import, which importing ``core.operator`` runs. No Aggregator reaches get_typed_op
# before then, so until then get_typed_op skips its check.
_Aggregator = None
_TypedAggregator = None


def _register_aggregator_types(aggregator, typed_aggregator):
    global _Aggregator, _TypedAggregator
    _Aggregator = aggregator
    _TypedAggregator = typed_aggregator


def get_typed_op(op, dtype, dtype2=None, *, is_left_scalar=False, is_right_scalar=False, kind=None):
    if isinstance(op, OpBase):
        # UDTs always get compiled
        if op._is_udt:
            return op._compile_udt(dtype, dtype2)
        # Single dtype is simple lookup
        if dtype2 is None:
            return op[dtype]
        # Handle special cases such as first and second (may have UDTs)
        if op._custom_dtype is not None and (rv := op._custom_dtype(op, dtype, dtype2)) is not None:
            return rv
        # GraphBLAS does not cast a UDT operand, so never unify a UDT with another type:
        # numpy would promote two records to one of them (or a third), and GraphBLAS
        # would reject the operand of the other type with GrB_DOMAIN_MISMATCH. An op
        # that does not lift to UDTs raises KeyError here.
        if dtype is not dtype2 and (dtype._is_udt or dtype2._is_udt):
            if op.is_positional:
                return op[UINT64]
            if op._udt_types is None:
                raise KeyError(f"{op.name} does not work with ({dtype}, {dtype2})")
            if isinstance(op, Monoid):
                # A Monoid has one type, but used element-wise it acts as its
                # BinaryOp, which accepts the two types: ``v.ewise_mult(w, monoid.plus)``
                # works where ``v * w`` does.
                if kind == "binary":
                    return get_typed_op(op.binaryop, dtype, dtype2)
                # Indexed with two types, it has the type they promote to
                return op[_monoid_pair_type(op.binaryop.name, dtype, dtype2)]
            return op._compile_udt(dtype, dtype2)
        # Generic case: try to unify the two dtypes
        try:
            return op[
                unify(dtype, dtype2, is_left_scalar=is_left_scalar, is_right_scalar=is_right_scalar)
            ]
        # Two built-in types always unify, and a UDT beside any other type returned above.
        except (TypeError, AttributeError):  # pragma: no cover (safety)
            # Failure to unify implies a dtype is UDT; some builtin operators can handle UDTs
            if op.is_positional:
                return op[UINT64]
            if op._udt_types is None:
                raise
            return op._compile_udt(dtype, dtype2)
    if isinstance(op, ParameterizedUdf):
        op = op()  # Use default parameters of parameterized UDFs
        return get_typed_op(
            op,
            dtype,
            dtype2,
            is_left_scalar=is_left_scalar,
            is_right_scalar=is_right_scalar,
            kind=kind,
        )
    if isinstance(op, TypedOpBase):
        return op

    if _Aggregator is not None:  # pragma: no branch (safety)
        if isinstance(op, _Aggregator):
            # agg._any_dtype basically serves the same purpose as op._custom_dtype
            if op._any_dtype is not None and op._any_dtype is not True:
                return op[op._any_dtype]
            return op[dtype]
        if isinstance(op, _TypedAggregator):
            return op
    if isinstance(op, str):
        if kind == "unary":
            op = unary_from_string(op)
        elif kind == "select":
            op = select_from_string(op)
        elif kind == "binary":
            op = binary_from_string(op)
        elif kind == "monoid":
            op = monoid_from_string(op)
        elif kind == "semiring":
            op = semiring_from_string(op)
        elif kind == "binary|aggregator":
            try:
                binop = binary_from_string(op)
            except ValueError:
                binop = None
            # Reducing with a BinaryOp that has no Monoid fails, so the Aggregator of that
            # name wins: "max" is `binary.max`, but "first" is `agg.first`
            if binop is not None and binop.monoid is not None:
                op = binop
            else:
                try:
                    op = aggregator_from_string(op)
                except ValueError:
                    if binop is None:
                        hint = _ss_hint(binary, op) or "Example usage: '+[int]'"
                        raise ValueError(
                            f"Unknown binary or aggregator string: {op!r}.  {hint}"
                        ) from None
                    op = binop

        else:
            raise ValueError(
                f"Unable to get op from string {op!r}.  `kind=` argument must be provided as "
                '"unary", "binary", "monoid", "semiring", "indexunary", "select", '
                'or "binary|aggregator".'
            )
        return get_typed_op(
            op,
            dtype,
            dtype2,
            is_left_scalar=is_left_scalar,
            is_right_scalar=is_right_scalar,
            kind=kind,
        )
    if isinstance(op, FunctionType):
        if op.__module__ in {"graphblas.indexunary", "graphblas.select"}:
            # Not a UDF: a helper such as ``indexunary.value`` or a module function
            modname = op.__module__.rpartition(".")[2]
            raise TypeError(
                f"{modname}.{op.__name__} is a helper, not an operator: it takes a comparison "
                f"and returns its expression, as in {modname}.value(A > 3). To apply an op, "
                f"give one such as {modname}.valuegt."
            )
        if kind == "unary":
            op = UnaryOp.register_anonymous(op, is_udt=True)
            return op._compile_udt(dtype, dtype2)
        if kind.startswith("binary"):
            op = BinaryOp.register_anonymous(op, is_udt=True)
            return op._compile_udt(dtype, dtype2)
    if isinstance(op, BuiltinFunctionType) and op in _builtin_to_op:
        return get_typed_op(
            _builtin_to_op[op],
            dtype,
            dtype2,
            is_left_scalar=is_left_scalar,
            is_right_scalar=is_right_scalar,
            kind=kind,
        )
    raise TypeError(f"Unable to get typed operator from object with type {type(op)}")


def _get_typed_op_from_exprs(op, left, right, *, kind=None):
    if isinstance(left, InfixExprBase):
        left_op = _get_typed_op_from_exprs(op, left.left, left.right, kind=kind)
        left_dtype = left_op.type
    else:
        left_op = None
        left_dtype = left.dtype
    if isinstance(right, InfixExprBase):
        right_op = _get_typed_op_from_exprs(op, right.left, right.right, kind=kind)
        if right_op is left_op:
            return right_op
        right_dtype = right_op.type2
    else:
        right_dtype = right.dtype
    return get_typed_op(
        op,
        left_dtype,
        right_dtype,
        is_left_scalar=left._is_scalar,
        is_right_scalar=right._is_scalar,
        kind=kind,
    )


def get_semiring(monoid, binaryop, name=None):
    """Get or create a Semiring object from a monoid and binaryop.

    If either are typed, then the returned semiring will also be typed.

    See Also
    --------
    semiring.register_anonymous
    semiring.register_new
    semiring.from_string

    """
    monoid, opclass = find_opclass(monoid)
    switched = False
    if opclass == "BinaryOp" and monoid.monoid is not None:
        switched = True
        monoid = monoid.monoid
    elif opclass != "Monoid":
        raise TypeError(f"Expected a Monoid for the monoid argument.  Got type: {type(monoid)}")
    binaryop, opclass = find_opclass(binaryop)
    if opclass == "Monoid":
        if switched:
            raise TypeError(
                "Got a BinaryOp for the monoid argument and a Monoid for the binaryop argument.  "
                "Are the arguments switched?  Hint: you can do `mymonoid.binaryop` to get the "
                "binaryop from a monoid."
            )
        binaryop = binaryop.binaryop
    elif opclass != "BinaryOp":
        raise TypeError(
            f"Expected a BinaryOp for the binaryop argument.  Got type: {type(binaryop)}"
        )
    if isinstance(monoid, Monoid):
        monoid_type = None
    else:
        monoid_type = monoid.type
        monoid = monoid.parent
    if isinstance(binaryop, BinaryOp):
        binary_type = binary_type2 = None
    else:
        binary_type = binaryop.type
        binary_type2 = getattr(binaryop, "type2", binary_type)
        binaryop = binaryop.parent
    if monoid._anonymous or binaryop._anonymous:
        rv = Semiring.register_anonymous(monoid, binaryop, name=name)
    else:
        *monoid_prefix, monoid_name = monoid.name.rsplit(".", 1)
        *binary_prefix, binary_name = binaryop.name.rsplit(".", 1)
        if (
            monoid_prefix
            and binary_prefix
            and monoid_prefix == binary_prefix
            or _config_bool("mapnumpy")
            and (
                monoid_prefix == ["numpy"]
                and not binary_prefix
                or binary_prefix == ["numpy"]
                and not monoid_prefix
            )
            or backend == "suitesparse"
            and binary_name in _SS_OPERATORS
        ):
            canonical_name = (
                ".".join(monoid_prefix or binary_prefix) + f".{monoid_name}_{binary_name}"
            )
        else:
            canonical_name = f"{monoid.name}_{binaryop.name}".replace(".", "_")
        if name is None:
            name = canonical_name

        module, funcname = Semiring._remove_nesting(canonical_name, strict=False)
        rv = getattr(module, funcname) if _hasop(module, funcname) else None
        if rv is None and name != canonical_name:
            module, funcname = Semiring._remove_nesting(name, strict=False)
            rv = getattr(module, funcname) if _hasop(module, funcname) else None
        if rv is None:
            rv = Semiring.register_new(canonical_name, monoid, binaryop)
        elif rv.monoid is not monoid or rv.binaryop is not binaryop:  # pragma: no cover
            # It's not the object we expect (can this happen?)
            rv = Semiring.register_anonymous(monoid, binaryop, name=name)
        if name != canonical_name:
            module, funcname = Semiring._remove_nesting(name, strict=False)
            if not _hasop(module, funcname):  # pragma: no branch (safety)
                setattr(module, funcname, rv)

    if binary_type is not None:
        if binary_type2 is not binary_type and (binary_type._is_udt or binary_type2._is_udt):
            # A BinaryOp typed on two different UDTs gives a semiring typed on both.
            return get_typed_op(rv, binary_type, binary_type2)
        return rv[binary_type]
    if monoid_type is not None:
        return rv[monoid_type]
    return rv


def _resolve_index_expr(ns, modname, expr, callname, opname):
    """Return the select or apply that a comparison expression describes.

    The ``value``, ``row`` and ``column`` helpers of ``select`` and ``indexunary``, and
    ``select.index``, call this. ``ns`` is the namespace module's ``globals()`` and
    ``modname`` its short name, for error messages. The same comparison gives a select
    in ``select``, whose ``valuegt`` is a SelectOp, and an apply in ``indexunary``, whose
    ``valuegt`` is an IndexUnaryOp.
    """
    from ..base import BaseExpression

    if not isinstance(expr, BaseExpression):
        raise TypeError(
            f"Expected ScalarExpression, VectorExpression, or MatrixExpression; "
            f"found {type(expr)}\nTypical usage: {modname}.{callname}(x <= 5)"
        )
    _check_index_expr(modname, expr, callname, opname)
    tensor = expr.args[0]
    thunk = expr.args[1]
    if isinstance(thunk, _Pointer):  # A UDT Scalar
        thunk = thunk.val
    if expr._is_scalar:
        # Handle ScalarExpressions that change their arguments to Vector, before the
        # bound below reads the thunk's value. A comparison (an ewise_mult) has both
        # as Vectors of size 1; an apply keeps its thunk a Scalar.
        if tensor._parent is not None:  # e.g., suitesparse
            tensor = tensor._parent
            if not thunk._is_scalar:
                thunk = thunk._parent
        else:  # e.g., suitesparse-vanilla
            tensor = tensor[0].new()
            if not thunk._is_scalar:
                thunk = thunk[0].new()
    name = expr.op.name
    if opname != "value":
        if name in {"lt", "ge"} and _namespace_op(ns, f"{opname}{name}") is not None:
            # A user registered this op (``rowlt``, say): pass the caller's number unchanged
            if expr._right_literal is not None:
                thunk = expr._right_literal
        else:
            thunk, name = _index_bound(expr._right_literal, thunk, name)
    method = f"{opname}{name}"
    if _namespace_op(ns, method) is None:  # pragma: no cover (sanity)
        raise ValueError(f"Unknown or unregistered {modname} method: {method}")
    return _namespace_op(ns, method)(tensor, thunk)


def _index_bound(literal, thunk, name):
    """Return the thunk and op name that select the indices ``i`` for which ``i <name> bound``.

    ``name`` is lt, le, gt or ge. The bound is the number the caller gave (``literal``),
    or else the value of the thunk Scalar. The number is used because the comparison
    typed its thunk to match the values, which is wrong for an index: with INT8 values,
    300 becomes infinity, and with FP32 values, 2**24 + 1 rounds.

    Only le and gt ops exist (rowle, rowgt, colle, colgt, indexle, indexgt), and indices
    are whole numbers. So ``i < t`` becomes ``i <= ceil(t) - 1``, ``i >= t`` becomes
    ``i > ceil(t) - 1``, and ``i <= t`` and ``i > t`` use ``floor(t)``. GraphBLAS would
    truncate a float thunk toward zero instead, so ``i > -0.5`` would drop index 0. A
    whole number beyond the INT64 range, which contains every index, is clamped to it.
    NaN compares False with every index, so it selects none.

    An empty Scalar is passed to the op unchanged, which raises EmptyObject.
    """
    shift = name in {"lt", "ge"}
    if shift:
        name = "le" if name == "lt" else "gt"
    # A Scalar expression (``w[0]``), a 0-d array or ``np.True_`` is not a
    # ``numbers.Real``. For any of these, the thunk kept its own type, so its value is the
    # bound.
    if isinstance(literal, numbers.Real):
        bound = literal
    elif getattr(thunk, "_is_scalar", False):
        bound = thunk.value
    else:  # pragma: no cover (defensive)
        # _check_index_expr lets through only a comparison with a scalar on its right
        return thunk, name
    if not isinstance(bound, numbers.Real):
        return thunk, name
    if math.isnan(bound):
        return (-1 if name == "le" else 2**63 - 1), name  # no index is <= -1 or > INT64_MAX
    if math.isfinite(bound):
        bound = math.ceil(bound) - 1 if shift else math.floor(bound)
        bound = min(max(bound, -(2**63)), 2**63 - 1)
    return bound, name


def _namespace_op(ns, name):
    """Return the op ``name`` in the namespace globals ``ns``, or None.

    An op registered with ``lazy=True`` is in the namespace's ``_delayed`` until the
    module's ``__getattr__`` builds it, so this builds it. A lazily registered IndexUnaryOp
    makes its SelectOp only when it is built, so for ``select`` this builds it from
    ``indexunary``.
    """
    if name not in ns:
        if name in ns.get("_delayed", ()):
            ns["__getattr__"](name)
        elif ns is vars(select) and name in indexunary._delayed:
            getattr(indexunary, name)
    return ns.get(name)


# What each helper compares: indices only by order, values by order or equality.
_INDEX_COMPARISONS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_VALUE_COMPARISONS = {**_INDEX_COMPARISONS, "eq": "==", "ne": "!="}


def _check_index_expr(modname, expr, callname, opname):
    """Raise unless ``expr`` is a comparison the ``callname`` helper can resolve.

    That is ``x OP k``: a built-in comparison applied to a Vector, Matrix or
    Scalar ``x`` with a scalar ``k`` on its right, with OP one of ``<``, ``<=``,
    ``>``, ``>=`` (and ``==``, ``!=`` for ``value``). A Scalar compares as the
    ewise_mult of two Vectors of size 1.
    """
    name = getattr(expr.op, "name", None)
    if (
        expr.method_name not in ({"apply", "ewise_mult"} if expr._is_scalar else {"apply"})
        or len(expr.args) != 2
        or name not in _VALUE_COMPARISONS
        or getattr(expr.op, "parent", None) is not getattr(binary, name)
        or "left=" in expr.expr_repr
    ):
        raise TypeError(
            f"{modname}.{callname} takes a comparison of a Vector, Matrix or Scalar with a "
            f"scalar on its right, as in {modname}.{callname}(x <= 5); got {expr._format_expr()}"
        )
    if opname != "value" and name not in _INDEX_COMPARISONS:
        raise ValueError(
            f"{modname}.{callname} compares indices with <, <=, > or >=, not "
            f"{_VALUE_COMPARISONS[name]}"
        )


unary.register_new = UnaryOp.register_new
unary.register_anonymous = UnaryOp.register_anonymous
indexbinary.register_new = IndexBinaryOp.register_new
indexbinary.register_anonymous = IndexBinaryOp.register_anonymous
indexunary.register_new = IndexUnaryOp.register_new
indexunary.register_anonymous = IndexUnaryOp.register_anonymous
select.register_new = SelectOp.register_new
select.register_anonymous = SelectOp.register_anonymous
binary.register_new = BinaryOp.register_new
binary.register_anonymous = BinaryOp.register_anonymous
monoid.register_new = Monoid.register_new
monoid.register_anonymous = Monoid.register_anonymous
semiring.register_new = Semiring.register_new
semiring.register_anonymous = Semiring.register_anonymous
semiring.get_semiring = get_semiring

select._binary_to_select.update(
    {
        binary.eq: select.valueeq,
        binary.ne: select.valuene,
        binary.le: select.valuele,
        binary.lt: select.valuelt,
        binary.ge: select.valuege,
        binary.gt: select.valuegt,
        binary.iseq: select.valueeq,
        binary.isne: select.valuene,
        binary.isle: select.valuele,
        binary.islt: select.valuelt,
        binary.isge: select.valuege,
        binary.isgt: select.valuegt,
    }
)

_builtin_to_op.update(
    {
        abs: unary.abs,
        max: binary.max,
        min: binary.min,
        # Maybe someday: all, any, pow, sum
    }
)

_str_to_unary = {
    "-": unary.ainv,
    "~": unary.lnot,
}
_str_to_select = {
    "<": select.valuelt,
    ">": select.valuegt,
    "<=": select.valuele,
    ">=": select.valuege,
    "!=": select.valuene,
    "==": select.valueeq,
    "col<=": select.colle,
    "col>": select.colgt,
    "row<=": select.rowle,
    "row>": select.rowgt,
    "index<=": select.indexle,
    "index>": select.indexgt,
}
_str_to_binary = {
    "<": binary.lt,
    ">": binary.gt,
    "<=": binary.le,
    ">=": binary.ge,
    "!=": binary.ne,
    "==": binary.eq,
    "+": binary.plus,
    "-": binary.minus,
    "*": binary.times,
    "/": binary.truediv,
    "//": "floordiv",
    "%": "numpy.mod",
    "**": binary.pow,
    "&": binary.land,
    "|": binary.lor,
    "^": binary.lxor,
}
_str_to_monoid = {
    "==": monoid.eq,
    "+": monoid.plus,
    "*": monoid.times,
    "&": monoid.land,
    "|": monoid.lor,
    "^": monoid.lxor,
}


def _ss_hint(module, string):
    """Suggest the ``ss.`` name when ``string`` names an operator in ``module.ss``, else None.

    SuiteSparse-specific operators are named with ``ss.``, such as ``"ss.firsti"``.
    """
    s = string.lower().strip()
    base = s.split("[", 1)[0]
    if "." not in base and hasattr(getattr(module, "ss", None), base):
        return f"Did you mean {'ss.' + s!r}?"
    return None


def _from_string(string, module, mapping, example):
    s = string.lower().strip()
    base, *dtype = s.split("[")
    if len(dtype) > 1:
        name = module.__name__.split(".")[-1]
        raise ValueError(
            f'Bad {name} string: {string!r}.  Contains too many "[".  Example usage: {example!r}'
        )
    if dtype:
        dtype = dtype[0]
        if not dtype.endswith("]"):
            name = module.__name__.split(".")[-1]
            raise ValueError(
                f'Bad {name} string: {string!r}.  Datatype specification does not end with "]".  '
                f"Example usage: {example!r}"
            )
        dtype = lookup_dtype(dtype[:-1])
    if "]" in base:
        name = module.__name__.split(".")[-1]
        raise ValueError(
            f'Bad {name} string: {string!r}.  "]" not matched by "[".  Example usage: {example!r}'
        )
    if base in mapping:
        op = mapping[base]
        if isinstance(op, str):
            op = mapping[base] = module.from_string(op)
    elif hasattr(module, base):
        op = getattr(module, base)
    elif hasattr(module, "numpy") and hasattr(module.numpy, base):
        op = getattr(module.numpy, base)
    else:
        *paths, attr = base.split(".")
        op = None
        cur = module
        for path in paths:
            cur = getattr(cur, path, None)
            if not isinstance(cur, (OpPath, ModuleType)):
                cur = None
                break
        op = getattr(cur, attr, None)
    if not _is_operator(op):
        # A namespace also has functions (``indexunary.value``), methods and modules
        name = module.__name__.split(".")[-1]
        hint = _ss_hint(module, string) or f"Example usage: {example!r}"
        raise ValueError(f"Unknown {name} string: {string!r}.  {hint}")
    if dtype:
        op = op[dtype]
    return op


def _is_operator(obj):
    return isinstance(obj, (OpBase, TypedOpBase, ParameterizedUdf)) or (
        _Aggregator is not None and isinstance(obj, (_Aggregator, _TypedAggregator))
    )


def unary_from_string(string):
    """Look up a UnaryOp by name or symbol, optionally typed with ``"[dtype]"``.

    Backs ``gb.unary.from_string`` and the string coercion used wherever a
    UnaryOp is accepted, such as ``v.apply("abs")``.

    Parameters
    ----------
    string : str
        A name in the ``gb.unary`` namespace (``"abs"``, or a dotted path such
        as ``"numpy.negative"``) or a symbolic shorthand (``"-"`` for ``ainv``,
        ``"~"`` for ``lnot``). Append ``"[dtype]"`` to type the operator, as in
        ``"abs[int]"``.

    Returns
    -------
    UnaryOp

    See Also
    --------
    unary.register_new
    op.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.unary.from_string("abs") is gb.unary.abs
    True
    >>> gb.unary.from_string("abs[int]") is gb.unary.abs[int]
    True

    """
    return _from_string(string, unary, _str_to_unary, "abs[int]")


def indexunary_from_string(string):
    """Look up an IndexUnaryOp by name, optionally typed with ``"[dtype]"``.

    Parameters
    ----------
    string : str
        A name in the ``gb.indexunary`` namespace, such as ``"rowindex"``,
        ``"diag"``, or ``"tril"``. Append ``"[dtype]"`` to type the operator,
        as in ``"rowindex[int]"``.

    Returns
    -------
    IndexUnaryOp

    See Also
    --------
    indexunary.register_new
    select.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.indexunary.from_string("rowindex") is gb.indexunary.rowindex
    True

    """
    # "select" is a variant of IndexUnary, so the string abbreviations in
    # _str_to_select are appropriate to reuse here
    return _from_string(string, indexunary, _str_to_select, "rowindex")


def select_from_string(string):
    """Look up a SelectOp by name or comparison symbol.

    Parameters
    ----------
    string : str
        A name in the ``gb.select`` namespace (``"tril"``, ``"triu"``,
        ``"offdiag"``, ``"valuegt"``, ...) or a comparison shorthand such as
        ``">="`` (``valuege``), ``"=="`` (``valueeq``), or ``"row>"``
        (``rowgt``).

    Returns
    -------
    SelectOp

    See Also
    --------
    select.register_new
    indexunary.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.select.from_string("tril") is gb.select.tril
    True
    >>> gb.select.from_string(">=") is gb.select.valuege
    True

    """
    return _from_string(string, select, _str_to_select, "tril")


def binary_from_string(string):
    """Look up a BinaryOp by name or symbol, optionally typed with ``"[dtype]"``.

    Backs ``gb.binary.from_string`` and the string coercion used wherever a
    BinaryOp is accepted, such as ``A.ewise_mult(B, "+")``.

    Parameters
    ----------
    string : str
        A name in the ``gb.binary`` namespace (``"plus"``, or a dotted path such
        as ``"numpy.mod"``) or an arithmetic/comparison shorthand such as ``"+"``
        (``plus``), ``"*"`` (``times``), or ``">="`` (``ge``). Append
        ``"[dtype]"`` to type the operator, as in ``"plus[int]"``.

    Returns
    -------
    BinaryOp

    See Also
    --------
    binary.register_new
    op.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.binary.from_string("+") is gb.binary.plus
    True
    >>> gb.binary.from_string("minus[int]") is gb.binary.minus[int]
    True

    """
    return _from_string(string, binary, _str_to_binary, "+[int]")


def monoid_from_string(string):
    """Look up a Monoid by name or symbol, optionally typed with ``"[dtype]"``.

    Parameters
    ----------
    string : str
        A name in the ``gb.monoid`` namespace (``"plus"``, ``"times"``, ...) or a
        symbolic shorthand such as ``"+"`` (``plus``), ``"*"`` (``times``), or
        ``"|"`` (``lor``). Append ``"[dtype]"`` to type the monoid, as in
        ``"plus[float]"``.

    Returns
    -------
    Monoid

    See Also
    --------
    monoid.register_new
    semiring.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.monoid.from_string("+[float]") is gb.monoid.plus[float]
    True

    """
    return _from_string(string, monoid, _str_to_monoid, "+[int]")


def semiring_from_string(string):
    """Look up a Semiring by name, optionally typed with ``"[dtype]"``.

    Name it as in the ``gb.semiring`` namespace (``"plus_times"``), or as
    ``"monoid.binaryop"`` with names or symbols that ``monoid.from_string`` and
    ``binary.from_string`` take (``"min.+"``). With the suitesparse backend, a
    SuiteSparse-specific semiring is named like ``"ss.min_secondi"`` or
    ``"min.ss.secondi"``.

    Parameters
    ----------
    string : str
        The semiring, such as ``"plus_times"`` or ``"min.+"``. Append ``"[dtype]"`` to
        type it, as in ``"min.+[int]"``.

    Returns
    -------
    Semiring

    See Also
    --------
    semiring.register_new
    semiring.get_semiring
    op.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.semiring.from_string("min.+") is gb.semiring.min_plus
    True
    >>> gb.semiring.from_string("min_plus") is gb.semiring.min_plus
    True

    """
    split = string.split(".")
    # A semiring name, such as "plus_times" or "ss.min_secondi"
    if len(split) == 1 or (len(split) == 2 and split[0].strip().lower() == "ss"):
        try:
            return _from_string(string, semiring, {}, "min.+[int]")
        except Exception:
            if hint := _ss_hint(semiring, string):
                raise ValueError(f"Unknown semiring string: {string!r}.  {hint}") from None
    # A monoid and a SuiteSparse-specific binary op, such as "min.ss.firsti"
    if len(split) == 3 and split[1].strip().lower() == "ss":
        split = [split[0], f"{split[1]}.{split[2]}"]
    if len(split) != 2:
        raise ValueError(
            f"Bad semiring string: {string!r}.  "
            'The monoid and binaryop should be separated by exactly one period, ".".  '
            "Example usage: min.+[int]"
        )
    cur_monoid = monoid_from_string(split[0])
    cur_binary = binary_from_string(split[1])
    return get_semiring(cur_monoid, cur_binary)


def op_from_string(string):
    """Look up an operator of any kind by string.

    Each operator type is tried in turn (unary, binary, monoid, semiring,
    indexunary, select, then aggregator) and the first match is returned, so an
    unqualified name resolves to whichever kind defines it first. Use a
    type-specific ``from_string`` (e.g. ``gb.binary.from_string``) when the kind
    is known and matters.

    Parameters
    ----------
    string : str
        An operator name or symbol accepted by any of the type-specific
        ``from_string`` functions, optionally typed with ``"[dtype]"``.

    Returns
    -------
    UnaryOp, BinaryOp, Monoid, Semiring, IndexUnaryOp, SelectOp, or Aggregator

    See Also
    --------
    unary.from_string
    binary.from_string
    semiring.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.op.from_string("+") is gb.binary.plus
    True
    >>> gb.op.from_string("min.plus") is gb.semiring.min_plus
    True

    """
    for func in [
        # Note: order matters here
        unary_from_string,
        binary_from_string,
        monoid_from_string,
        semiring_from_string,
        indexunary_from_string,
        select_from_string,
        aggregator_from_string,
    ]:
        try:
            return func(string)
        except Exception:
            pass
    raise ValueError(f"Unknown op string: {string!r}.  Example usage: 'abs[int]'")


unary.from_string = unary_from_string
indexunary.from_string = indexunary_from_string
select.from_string = select_from_string
binary.from_string = binary_from_string
monoid.from_string = monoid_from_string
semiring.from_string = semiring_from_string
op.from_string = op_from_string

_str_to_agg = {
    "+": "sum",
    "*": "prod",
    "&": "all",
    "|": "any",
}


def aggregator_from_string(string):
    """Look up an Aggregator by name or symbol, optionally typed with ``"[dtype]"``.

    Parameters
    ----------
    string : str
        A name in the ``gb.agg`` namespace (``"sum"``, ``"count"``, ``"any"``,
        ...) or a symbolic shorthand such as ``"+"`` (``sum``), ``"*"``
        (``prod``), ``"&"`` (``all``), or ``"|"`` (``any``). Append ``"[dtype]"``
        to type the aggregator, as in ``"sum[int]"``.

    Returns
    -------
    Aggregator

    See Also
    --------
    op.from_string

    Examples
    --------
    >>> import graphblas as gb
    >>> gb.agg.from_string("sum[int]") is gb.agg.sum[int]
    True
    >>> gb.agg.from_string("|") is gb.agg.any
    True

    """
    return _from_string(string, agg, _str_to_agg, "sum[int]")


from ... import agg  # noqa: E402 isort:skip

agg.from_string = aggregator_from_string

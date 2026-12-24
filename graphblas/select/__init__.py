# All items are dynamically added by classes in operator.py
# This module acts as a container of SelectOp instances (which are
# identical to IndexUnaryOp under the hood, except they must return
# boolean and they default to `select` when called, rather than
# `apply`).
import math
import numbers

from ..core import _build_delayed

_delayed = {}
_binary_to_select = {}


def __dir__():
    return globals().keys() | _delayed.keys() | {"ss"}


def __getattr__(key):
    if (rv := _build_delayed(globals(), _delayed, key)) is not None:
        return rv
    if key == "ss":
        from .. import backend

        if backend != "suitesparse":
            raise AttributeError(
                f'module {__name__!r} only has attribute "ss" when backend is "suitesparse"'
            )
        from importlib import import_module

        ss = import_module(".ss", __name__)
        globals()["ss"] = ss
        return ss
    from ..core.utils import _module_attr_error

    raise _module_attr_error(__name__, key, __dir__())


def _resolve_expr(expr, callname, opname, modname="select", ns=None):
    """Return the call that the comparison ``expr`` describes, such as ``valuegt(A, 0)``.

    ``modname`` is ``select`` or ``indexunary``, and ``ns`` holds that namespace's ops.
    """
    from ..core.base import BaseExpression
    from ..core.utils import _Pointer

    if ns is None:
        ns = globals()
    if not isinstance(expr, BaseExpression) or len(expr.args) != 2:
        raise TypeError(
            f"Expected a comparison, as in {modname}.{callname}(x <= 5); found {type(expr)}"
        )
    tensor = expr.args[0]
    thunk = expr.args[1]
    if isinstance(thunk, _Pointer):  # A UDT Scalar
        thunk = thunk.val
    if expr._is_scalar:
        # Handle ScalarExpressions that change their arguments to Vector. The thunk is
        # still a Scalar in ``s.apply(binary.lt, right=5)``.
        if tensor._parent is not None:  # e.g., suitesparse
            tensor = tensor._parent
            thunk = thunk if thunk._is_scalar else thunk._parent
        else:  # e.g., suitesparse-vanilla
            tensor = tensor[0].new()
            thunk = thunk if thunk._is_scalar else thunk[0].new()
    name = expr.op.name
    if opname != "value":
        if name in {"lt", "ge"} and f"{opname}{name}" in ns:
            # A user registered this op (``rowlt``, say): pass the caller's number unchanged
            if expr._right_literal is not None:
                thunk = expr._right_literal
        else:
            thunk, name = _index_bound(expr._right_literal, thunk, name)
    method = f"{opname}{name}"
    if method not in ns:
        raise ValueError(f"Unknown or unregistered {modname} method: {method}")
    return ns[method](tensor, thunk)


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

    An empty Scalar is passed to the op unchanged, which raises EmptyObject. So is a
    thunk that is not a Scalar (from ``A.apply(binary.le, left=3)``), which raises the
    op's TypeError.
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
    else:
        return thunk, name
    if not isinstance(bound, numbers.Real):
        return thunk, name
    if math.isnan(bound):
        return (-1 if name == "le" else 2**63 - 1), name  # no index is <= -1 or > INT64_MAX
    if math.isfinite(bound):
        bound = math.ceil(bound) - 1 if shift else math.floor(bound)
        bound = min(max(bound, -(2**63)), 2**63 - 1)
    return bound, name


def _match_expr(parent, expr):
    """Match expressions to rewrite ``A.select(A < 5)`` into select expression.

    The argument must match the parent, so this _won't_ be rewritten: ``A.select(B < 5)``
    """
    from ..core.utils import _Pointer

    args = expr.args
    op = expr.op
    if (
        expr.method_name == "apply"
        and len(args) == 2
        and op.parent in _binary_to_select
        and args[0] is parent
    ):
        thunk = args[1]
        if op.type._is_udt and op.parent.name in {"eq", "ne"}:
            # ``select`` keeps what ``==`` or ``!=`` finds on a UDT, whose Scalar may
            # be behind a pointer.
            thunk = thunk.val if isinstance(thunk, _Pointer) else thunk
            return _binary_to_select[op.parent](parent, thunk)
        if thunk._is_scalar and op.type in _binary_to_select[op.parent]:
            selectop = _binary_to_select[op.parent][op.type]
            return selectop(parent, thunk)


def value(expr):
    """An advanced select method for easily expressing value comparison logic.

    Example usage:
    >>> gb.select.value(A > 0)

    The example will dispatch to ``gb.select.valuegt(A, 0)``
    while being nicer to read.
    """
    return _resolve_expr(expr, "value", "value")


def row(expr):
    """An advanced select method for easily expressing Matrix row index comparison logic.

    Example usage:
    >>> gb.select.row(A <= 5)

    The example will dispatch to ``gb.select.rowle(A, 5)``
    while being potentially nicer to read.
    """
    return _resolve_expr(expr, "row", "row")


def column(expr):
    """An advanced select method for easily expressing Matrix column index comparison logic.

    Example usage:
    >>> gb.select.column(A <= 5)

    The example will dispatch to ``gb.select.colle(A, 5)``
    while being potentially nicer to read.
    """
    return _resolve_expr(expr, "column", "col")


def index(expr):
    """An advanced select method which allows for easily expressing
    Vector index comparison logic.

    Example usage:
    >>> gb.select.index(v <= 5)

    The example will dispatch to ``gb.select.indexle(v, 5)``
    while being potentially nicer to read.
    """
    return _resolve_expr(expr, "index", "index")


from ..core import operator  # noqa: E402 isort:skip

del operator

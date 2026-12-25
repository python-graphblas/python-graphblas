# All items are dynamically added by classes in operator.py
# This module acts as a container of IndexUnaryOp instances
_delayed = {}


def __dir__():
    return globals().keys() | _delayed.keys() | {"ss"}


def __getattr__(key):
    if key in _delayed:
        func, kwargs = _delayed.pop(key)
        rv = func(**kwargs)
        globals()[key] = rv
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


def _resolve_expr(expr, callname, opname):
    from ..select import _resolve_expr

    return _resolve_expr(expr, callname, opname, "indexunary", globals())


def value(expr):
    """Apply a comparison to the values, as True or False for each entry.

    ``gb.indexunary.value(A > 0)`` is ``gb.indexunary.valuegt(A, 0)``. The comparison is
    ``<``, ``<=``, ``>``, ``>=``, ``==`` or ``!=`` with a scalar.
    """
    return _resolve_expr(expr, "value", "value")


def row(expr):
    """Apply a comparison to the row indices, as True or False for each entry.

    ``gb.indexunary.row(A <= 5)`` is ``gb.indexunary.rowle(A, 5)``, which is True for the
    entries in rows 0 to 5. The comparison is ``<``, ``<=``, ``>`` or ``>=`` with a scalar.

    For a Vector, this compares the indices. (There is no ``index`` helper as in ``select``,
    since ``gb.indexunary.index`` is the operator that gives the index of each entry.)
    """
    return _resolve_expr(expr, "row", "row")


def column(expr):
    """Apply a comparison to the column indices, as True or False for each entry.

    ``gb.indexunary.column(A <= 5)`` is ``gb.indexunary.colle(A, 5)``, which is True for the
    entries in columns 0 to 5. The comparison is ``<``, ``<=``, ``>`` or ``>=`` with a scalar.
    """
    return _resolve_expr(expr, "column", "col")


from ..core import operator  # noqa: E402 isort:skip

del operator

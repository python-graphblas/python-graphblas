"""The operators of the reference backend: the predefined ones of the C API, in numpy.

An operator has types and a function on arrays. The arrays that it gets have the types of its
inputs, and it returns an array of its output type. A user-defined operator has the same form:
capi.py wraps the C function in one that calls it for each element.

The semantics are those of section 3.5 of the C API, except where C leaves the result undefined
(integer division by zero): then they are SuiteSparse's.
"""

import numpy as np

from .types import BOOL, FLOATS, FP32, FP64, INT32, INT64, INTEGERS, REALS


class UnaryOp:
    __slots__ = "name", "ztype", "xtype", "func"

    def __init__(self, name, ztype, xtype, func):
        self.name = name
        self.ztype = ztype
        self.xtype = xtype
        self.func = func

    def __call__(self, x):
        with np.errstate(all="ignore"):
            return self.func(x)


class BinaryOp:
    """``z = f(x, y)``. ``ignores`` has the inputs that are not read: "", "x", "y" or "xy".

    Such an input may have any type, as in SuiteSparse. The C API does not say so, but
    python-graphblas counts on it, for example for ``binary.pair`` of a user-defined type.
    """

    __slots__ = "name", "ztype", "xtype", "ytype", "func", "ignores"
    needs_indices = False

    def __init__(self, name, ztype, xtype, ytype, func, ignores=""):
        self.ignores = ignores
        self.name = name
        self.ztype = ztype
        self.xtype = xtype
        self.ytype = ytype
        self.func = func

    def __call__(self, x, y):
        with np.errstate(all="ignore"):
            return self.func(x, y)


class PositionalOp(BinaryOp):
    """``z = f(x, ix, jx, y, iy, jy)``, where ``ix`` and ``jx`` are the row and column of x.

    This is what SuiteSparse makes of an IndexBinaryOp and its theta. It takes the place of a
    BinaryOp, but not in a Monoid or as an accumulator. SuiteSparse allows its own ones, such as
    GxB_FIRSTI_INT64, in apply, and this backend does not.
    """

    __slots__ = ()
    needs_indices = True

    def __call__(self, x, y, positions):
        ix, jx, iy, jy = positions
        with np.errstate(all="ignore"):
            return self.func(x, ix, jx, y, iy, jy)


class IndexBinaryOp:
    """``z = f(x, ix, jx, y, iy, jy, theta)``, an extension of SuiteSparse."""

    __slots__ = "name", "ztype", "xtype", "ytype", "theta_type", "func"

    def __init__(self, name, ztype, xtype, ytype, theta_type, func):
        self.name = name
        self.ztype = ztype
        self.xtype = xtype
        self.ytype = ytype
        self.theta_type = theta_type
        self.func = func


class IndexUnaryOp:
    """``z = f(x, i, j, y)``. ``xtype`` is None if the operator does not read x."""

    __slots__ = "name", "ztype", "xtype", "ytype", "func"

    def __init__(self, name, ztype, xtype, ytype, func):
        self.name = name
        self.ztype = ztype
        self.xtype = xtype
        self.ytype = ytype
        self.func = func

    def __call__(self, x, i, j, y):
        with np.errstate(all="ignore"):
            return self.func(x, i, j, y)


class Monoid:
    """``identity`` is an array with one element."""

    __slots__ = "name", "op", "identity"

    def __init__(self, name, op, identity):
        self.name = name
        self.op = op
        self.identity = identity

    @property
    def type(self):
        return self.op.ztype


class Semiring:
    __slots__ = "name", "add", "multiply"

    def __init__(self, name, add, multiply):
        self.name = name
        self.add = add
        self.multiply = multiply


def _divide_signed(x, y):
    limits = np.iinfo(x.dtype)
    is_zero = y == 0
    is_minus_one = y == -1  # apart, since the smallest integer has no opposite: it wraps
    safe = np.where(is_zero | is_minus_one, 1, y).astype(x.dtype)
    z = x // safe
    # numpy rounds down, and C toward zero
    z += (x % safe != 0) & ((x < 0) != (safe < 0))
    z[is_minus_one] = np.negative(x[is_minus_one])
    z[is_zero] = np.select([x[is_zero] < 0, x[is_zero] > 0], [limits.min, limits.max], 0)
    return z


def _divide_unsigned(x, y):
    is_zero = y == 0
    z = x // np.where(is_zero, 1, y).astype(x.dtype)
    z[is_zero & (x != 0)] = np.iinfo(x.dtype).max
    z[is_zero & (x == 0)] = 0
    return z


def _divide(x, y):
    if x.dtype.kind == "i":
        return _divide_signed(x, y)
    if x.dtype.kind == "u":
        return _divide_unsigned(x, y)
    return x / y


def _first(x, y):
    return x


def _second(x, y):
    return y


def _oneb(x, y):
    return np.ones(len(x), x.dtype)


def _xnor(x, y):
    return x == y


IGNORES = {_first: "y", _second: "x", _oneb: "xy"}

# A sum of bools is their "or", and so on. For BOOL, numpy's own functions do that for plus,
# times, minimum and maximum, but not for the others
_BINARY = {
    "FIRST": _first,
    "SECOND": _second,
    "ONEB": _oneb,
    "MIN": np.fmin,
    "MAX": np.fmax,
    "PLUS": np.add,
    "MINUS": np.subtract,
    "TIMES": np.multiply,
    "DIV": _divide,
}
_BINARY_OF_BOOL = {**_BINARY, "MINUS": np.logical_xor, "DIV": _first}
_COMPARE = {
    "EQ": np.equal,
    "NE": np.not_equal,
    "GT": np.greater,
    "LT": np.less,
    "GE": np.greater_equal,
    "LE": np.less_equal,
}
_BITWISE = {
    "BOR": np.bitwise_or,
    "BAND": np.bitwise_and,
    "BXOR": np.bitwise_xor,
    "BXNOR": lambda x, y: ~(x ^ y),
}
_LOGICAL = {
    "LOR": np.logical_or,
    "LAND": np.logical_and,
    "LXOR": np.logical_xor,
    "LXNOR": _xnor,
}


def _identity(x):
    return x


def _signed(i):
    return i.astype(np.int64)


# Table 3.6 of the C API, where i and j are the indices of the value. There, DIAGINDEX is j - i + s,
# but SuiteSparse computes and documents j - (i + s), and so does python-graphblas
_POSITION = {
    "ROWINDEX": lambda i, j, s: i + s,
    "COLINDEX": lambda i, j, s: j + s,
    "DIAGINDEX": lambda i, j, s: j - (i + s),
}
_IS_AT = {
    "TRIL": lambda i, j, s: j <= i + s,
    "TRIU": lambda i, j, s: j >= i + s,
    "DIAG": lambda i, j, s: j == i + s,
    "OFFDIAG": lambda i, j, s: j != i + s,
    "COLLE": lambda i, j, s: j <= s,
    "COLGT": lambda i, j, s: j > s,
    "ROWLE": lambda i, j, s: i <= s,
    "ROWGT": lambda i, j, s: i > s,
}


def _at(func, type_):
    def positional(x, i, j, y):
        return func(_signed(i), _signed(j), _signed(y)).astype(type_.np_type)

    return positional


def _on_value(func):
    def valued(x, i, j, y):
        return func(x, y)

    return valued


def _smallest(type_):
    return -np.inf if type_ in FLOATS else np.iinfo(type_.np_type).min


def _largest(type_):
    return np.inf if type_ in FLOATS else np.iinfo(type_.np_type).max


def predefined():
    """Return ``{name: operator}`` for each predefined operator of the C API."""
    ops = {}

    def add(cls, name, *args):
        ops[name] = cls(name, *args)

    for t in REALS:
        minv = _identity_true if t is BOOL else (lambda x: _divide(np.ones_like(x), x))
        same = _identity if t is BOOL else None
        add(UnaryOp, f"GrB_IDENTITY_{t}", t, t, _identity)
        add(UnaryOp, f"GrB_AINV_{t}", t, t, same or np.negative)
        add(UnaryOp, f"GrB_ABS_{t}", t, t, same or np.abs)
        add(UnaryOp, f"GrB_MINV_{t}", t, t, minv)
        for name, func in (_BINARY_OF_BOOL if t is BOOL else _BINARY).items():
            add(BinaryOp, f"GrB_{name}_{t}", t, t, t, func, IGNORES.get(func, ""))
        for name, func in _COMPARE.items():
            add(BinaryOp, f"GrB_{name}_{t}", BOOL, t, t, func)
            add(IndexUnaryOp, f"GrB_VALUE{name}_{t}", BOOL, t, t, _on_value(func))
    for t in INTEGERS:
        add(UnaryOp, f"GrB_BNOT_{t}", t, t, np.invert)
        for name, func in _BITWISE.items():
            add(BinaryOp, f"GrB_{name}_{t}", t, t, t, func)
    add(UnaryOp, "GrB_LNOT", BOOL, BOOL, np.logical_not)
    for name, func in _LOGICAL.items():
        add(BinaryOp, f"GrB_{name}", BOOL, BOOL, BOOL, func)
    for t in (INT32, INT64):
        for name, func in _POSITION.items():
            add(IndexUnaryOp, f"GrB_{name}_{t}", t, None, t, _at(func, t))
    for name, func in _IS_AT.items():
        add(IndexUnaryOp, f"GrB_{name}", BOOL, None, INT64, _at(func, BOOL))

    for t in (*INTEGERS, FP32, FP64):
        identities = {"PLUS": 0, "TIMES": 1, "MIN": _largest(t), "MAX": _smallest(t)}
        for name, identity in identities.items():
            add(Monoid, f"GrB_{name}_MONOID_{t}", ops[f"GrB_{name}_{t}"], t.array(identity))
        for plus, times in (
            ("PLUS", "TIMES"),
            ("PLUS", "MIN"),
            ("MIN", "PLUS"),
            ("MIN", "TIMES"),
            ("MIN", "FIRST"),
            ("MIN", "SECOND"),
            ("MIN", "MAX"),
            ("MAX", "PLUS"),
            ("MAX", "TIMES"),
            ("MAX", "FIRST"),
            ("MAX", "SECOND"),
            ("MAX", "MIN"),
        ):
            add(
                Semiring,
                f"GrB_{plus}_{times}_SEMIRING_{t}",
                ops[f"GrB_{plus}_MONOID_{t}"],
                ops[f"GrB_{times}_{t}"],
            )
    for name, identity in {"LOR": False, "LAND": True, "LXOR": False, "LXNOR": True}.items():
        add(Monoid, f"GrB_{name}_MONOID_BOOL", ops[f"GrB_{name}"], BOOL.array(identity))
    for plus, times in (("LOR", "LAND"), ("LAND", "LOR"), ("LXOR", "LAND"), ("LXNOR", "LOR")):
        add(
            Semiring,
            f"GrB_{plus}_{times}_SEMIRING_BOOL",
            ops[f"GrB_{plus}_MONOID_BOOL"],
            ops[f"GrB_{times}"],
        )
    return ops


def _identity_true(x):
    return np.ones_like(x)

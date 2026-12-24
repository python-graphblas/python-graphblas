"""Operators outside the C API that python-graphblas expects of every backend, by their GxB names.

``graphblas.unary.exp``, ``binary.pow``, ``monoid.any`` and others are SuiteSparse's, but the
general code of python-graphblas uses them, also for the backend ``suitesparse-vanilla``. The
semantics are those that SuiteSparse documents in GraphBLAS.h.
"""

import math

import numpy as np

from .operators import (
    _BITWISE,
    _COMPARE,
    _LOGICAL,
    IGNORES,
    BinaryOp,
    Monoid,
    PositionalOp,
    Semiring,
    UnaryOp,
    _divide,
    _identity_true,
    _oneb,
    _second,
)
from .types import (
    BOOL,
    FLOATS,
    FP64,
    INT8,
    INT32,
    INT64,
    INTEGERS,
    REALS,
    cast,
)


def _round(x):
    # C rounds a half away from zero, and numpy to even
    whole = np.trunc(x)
    return np.where(np.abs(x - whole) >= 0.5, whole + np.sign(x), whole).astype(x.dtype)


_MATH = {
    "SQRT": np.sqrt,
    "CBRT": np.cbrt,
    "LOG": np.log,
    "LOG2": np.log2,
    "LOG10": np.log10,
    "LOG1P": np.log1p,
    "EXP": np.exp,
    "EXP2": np.exp2,
    "EXPM1": np.expm1,
    "SIN": np.sin,
    "COS": np.cos,
    "TAN": np.tan,
    "ASIN": np.arcsin,
    "ACOS": np.arccos,
    "ATAN": np.arctan,
    "SINH": np.sinh,
    "COSH": np.cosh,
    "TANH": np.tanh,
    "ASINH": np.arcsinh,
    "ACOSH": np.arccosh,
    "ATANH": np.arctanh,
    "CEIL": np.ceil,
    "FLOOR": np.floor,
    "TRUNC": np.trunc,
    "ROUND": _round,
    "SIGNUM": np.sign,
}


def _power(type_):
    def power(x, y):
        if type_ is BOOL:
            return x | ~y
        is_float = type_ in FLOATS
        if not is_float:
            x, y = x.astype(np.float64), y.astype(np.float64)
        z = np.where(np.isnan(x) | np.isnan(y), np.nan, np.power(x, y))
        return z.astype(type_.np_type) if is_float else cast(z, FP64, type_)

    return power


def _remainder_of(x, y):
    try:
        return math.remainder(x, y)
    except ValueError:
        return math.nan


def _remainder(x, y):
    pairs = zip(x.tolist(), y.tolist(), strict=True)
    return np.array([_remainder_of(a, b) for a, b in pairs], x.dtype)


def _bit(func, otherwise):
    """An operator on bit y of x, where the lowest bit is number 1."""

    def on_bit(x, y):
        bits = 8 * x.dtype.itemsize
        is_bit = (y >= 1) & (y <= bits)
        shift = np.where(is_bit, y, 1).astype(x.dtype) - x.dtype.type(1)
        return np.where(is_bit, func(x, shift), otherwise(x)).astype(x.dtype)

    return on_bit


def _shift(x, y):
    bits = 8 * x.dtype.itemsize
    left = np.where((y > 0) & (y < bits), y, 0).astype(x.dtype)
    right = np.minimum(np.where(y < 0, -y.astype(np.int16), 0), bits - 1).astype(x.dtype)
    z = np.where(y > 0, x << left, x >> right)
    is_gone = (y >= bits) | ((y <= -bits) & (x >= 0))  # a negative number becomes -1
    return np.where(is_gone, 0, z).astype(x.dtype)


def _one(dtype, value=1):
    return np.array(value, dtype)


_BITS = {
    "BGET": _bit(lambda x, k: (x >> k) & _one(x.dtype), np.zeros_like),
    "BSET": _bit(lambda x, k: x | (_one(x.dtype) << k), lambda x: x),
    "BCLR": _bit(lambda x, k: x & ~(_one(x.dtype) << k), lambda x: x),
}


def _in_type(func, type_):
    def in_type(x, y):
        return func(x, y).astype(type_.np_type)

    return in_type


def _of_truth(func, type_):
    def of_truth(x, y):
        return func(x != 0, y != 0).astype(type_.np_type)

    return of_truth


def add_extensions(ops):
    """Add the operators to ``ops``, the predefined ones of the C API."""

    def add(cls, name, *args):
        ops[name] = cls(name, *args)

    for t in REALS:
        add(UnaryOp, f"GxB_ONE_{t}", t, t, _identity_true)
        add(UnaryOp, f"GxB_LNOT_{t}", t, t, lambda x: (x == 0).astype(x.dtype))
        binary = {
            "ANY": _second,
            "PAIR": _oneb,
            "POW": _power(t),
            "RMINUS": np.logical_xor if t is BOOL else (lambda x, y: y - x),
            "RDIV": _second if t is BOOL else (lambda x, y: _divide(y, x)),
            **{f"IS{name}": _in_type(func, t) for name, func in _COMPARE.items()},
            **{n: _of_truth(_LOGICAL[n], t) for n in ("LOR", "LAND", "LXOR")},
        }
        for name, func in binary.items():
            add(BinaryOp, f"GxB_{name}_{t}", t, t, t, func, IGNORES.get(func, ""))
    for t in FLOATS:
        for name, func in _MATH.items():
            add(UnaryOp, f"GxB_{name}_{t}", t, t, func)
        for name, func in (("ISINF", np.isinf), ("ISNAN", np.isnan), ("ISFINITE", np.isfinite)):
            add(UnaryOp, f"GxB_{name}_{t}", BOOL, t, func)
        for name, func in {
            "ATAN2": np.arctan2,
            "HYPOT": np.hypot,
            "FMOD": np.fmod,
            "REMAINDER": _remainder,
            "LDEXP": lambda x, y, t=t: np.ldexp(x, cast(y, t, INT32)),
            "COPYSIGN": np.copysign,
        }.items():
            add(BinaryOp, f"GxB_{name}_{t}", t, t, t, func)
    for t in INTEGERS:
        for name, func in _BITS.items():
            add(BinaryOp, f"GxB_{name}_{t}", t, t, t, func)
        add(BinaryOp, f"GxB_BSHIFT_{t}", t, t, INT8, _shift)

    for t in REALS:
        # Any value would do as the identity
        add(Monoid, f"GxB_ANY_{t}_MONOID", ops[f"GxB_ANY_{t}"], t.array(0))
    add(Monoid, "GxB_EQ_BOOL_MONOID", ops["GrB_EQ_BOOL"], BOOL.array(True))
    unsigned = [t for t in INTEGERS if t.name[0] == "U"]
    for t in unsigned:
        for name in _BITWISE:
            identity = t.array(0 if name in {"BOR", "BXOR"} else np.iinfo(t.np_type).max)
            add(Monoid, f"GxB_{name}_{t}_MONOID", ops[f"GrB_{name}_{t}"], identity)
    _add_semirings(ops, unsigned)


def _index(which, plus, type_):
    def index(x, ix, jx, y, iy, jy):
        return (which(ix, jx, iy, jy) + np.uint64(plus)).astype(type_.np_type)

    return index


def add_positional(ops):
    """Add the operators that return an index of an operand, and their semirings."""
    which = {
        "FIRSTI": lambda ix, jx, iy, jy: ix,
        "FIRSTJ": lambda ix, jx, iy, jy: jx,
        "SECONDI": lambda ix, jx, iy, jy: iy,
        "SECONDJ": lambda ix, jx, iy, jy: jy,
    }
    for t in (INT32, INT64):
        for name, func in which.items():
            for suffix in ("", "1"):
                times = f"{name}{suffix}"
                op = PositionalOp(times, t, t, t, _index(func, len(suffix), t), "xy")
                ops[f"GxB_{times}_{t}"] = op
                for plus in ("MIN", "MAX", "PLUS", "TIMES", "ANY"):
                    monoid = ops.get(f"GrB_{plus}_MONOID_{t}") or ops[f"GxB_{plus}_{t}_MONOID"]
                    ops[f"GxB_{plus}_{times}_{t}"] = Semiring(f"{plus}_{times}", monoid, op)


def _add_semirings(ops, unsigned):
    def find(kind, *names):
        for name in names:
            for prefix in ("GrB_", "GxB_"):
                if (op := ops.get(prefix + name)) is not None:
                    return op
        raise KeyError(f"no {kind} {names}")

    def add(plus, times, t, out):
        name = f"{plus}_{times}"
        if f"GrB_{name}_SEMIRING_{t}" in ops:
            return
        monoid = find("Monoid", f"{plus}_MONOID_{out}", f"{plus}_{out}_MONOID")
        # For BOOL, LOR is GrB_LOR, and for another type it is GxB_LOR_INT8, which returns INT8
        multiply = find("BinaryOp", *([times] if t is BOOL else []), f"{times}_{t}")
        ops[f"GxB_{name}_{t}"] = Semiring(f"GxB_{name}_{t}", monoid, multiply)

    arithmetic = ("FIRST", "SECOND", "PAIR", "MIN", "MAX", "PLUS", "MINUS", "RMINUS", "TIMES")
    arithmetic += ("DIV", "RDIV", *(f"IS{name}" for name in _COMPARE), "LOR", "LAND", "LXOR")
    logical = ("LOR", "LAND", "LXOR", "EQ", "ANY")
    for t in (*INTEGERS, *FLOATS):
        for plus in ("MIN", "MAX", "PLUS", "TIMES", "ANY"):
            for times in arithmetic:
                add(plus, times, t, t)
        for plus in logical:
            for times in _COMPARE:
                add(plus, times, t, BOOL)
    for plus in logical:
        for times in (
            "FIRST",
            "SECOND",
            "PAIR",
            "LOR",
            "LAND",
            "LXOR",
            "EQ",
            "GT",
            "LT",
            "GE",
            "LE",
        ):
            add(plus, times, BOOL, BOOL)
    for t in unsigned:
        for plus in _BITWISE:
            for times in _BITWISE:
                add(plus, times, t, t)

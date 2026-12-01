"""How python-graphblas types a literal operand, such as the ``1`` in ``v + 1``.

A Python number is weak, as numpy 2 types it (NEP 50): it takes the other
operand's dtype when that dtype's kind can hold it, so ``int8_vec + 1`` is
INT8 and ``int8_vec * 0.5`` is FP64. A numpy value keeps its own dtype. With
a UDT operand, the same rules apply leaf by leaf.
docs/technical_notes/python_numbers.rst states the rules for users.

:func:`_literal_operand` types each operand, and :func:`_check_literal_fits`
checks a literal that must become an element of a UDT. The module also types
a literal stored into an object (:func:`_literal_store_dtype`) and a fill value
(:func:`_weak_builtin_literal_dtype` with no op). A literal that converts into
a UDT without fitting it is deprecated in :func:`_refuse_unless_exact` (MAINT).
"""

import datetime
import math
import numbers
import struct
import warnings
from functools import lru_cache

import numpy as np

from .. import _STANDARD_OPERATOR_NAMES
from ..dtypes import FP64, lookup_dtype
from . import utils
from .dtypes import _nats_in_leaf_units, _view_if_same_layout
from .operator import IndexUnaryOp, ParameterizedUdf, SelectOp, TypedOpBase, binary_from_string
from .operator.binary import BinaryOp
from .operator.monoid import Monoid
from .udt import (
    BUILTIN_UDT_BINARY_OPS,
    _casts_safely_into,
    _dict_to_record,
    _leaf_arrays,
    _promoted_record,
    _strip_leading_ones,
)


def _literal_operand(dtype, value, op, *, left=False):
    """Return literal ``value`` and the dtype to make it, as an operand of ``op`` with ``dtype``.

    ``dtype`` is the other operand's type, and a returned dtype of ``None``
    means the value's own type. This is where python-graphblas decides how a
    literal operand is typed (docs/technical_notes/python_numbers.rst):

    - A typed op (``op[T]``) takes each operand in its own input type, so the
      literal is typed for that type instead of ``dtype``: the op's first
      input type when the literal is its left operand (``left``), else its
      second input or thunk type. GraphBLAS casts a value to a built-in input
      type, but not to a UDT, so for a UDT input the literal becomes an
      element of that UDT.
    - With a built-in ``dtype``, :func:`_weak_builtin_literal_dtype` types the
      literal. In a comparison, an int out of an integer ``dtype``'s range
      becomes infinity of its sign, which compares with every element as the
      int does, so ``int64_vec < 2**63`` is all True.
    - With a UDT, a lifted op, ``eq`` or ``ne`` takes the literal as an
      operand of its own type, as numpy 2 types it, when it has one
      (:func:`_literal_type`). In ``eq`` and ``ne``, a literal with an int out
      of its integer leaf's range equals no element: ``int8_udt == 300`` is
      False.
    - Otherwise, with a UDT, the literal becomes an element of the UDT, and
      must fit it (:func:`_check_literal_fits`).
    """
    if getattr(op, "is_positional", False):
        return value, None
    if isinstance(op, TypedOpBase):
        dtype = op.type if left or op._type2 is None else op._type2
    if not dtype._is_udt:
        literal_dtype = _weak_builtin_literal_dtype(dtype, value, op)
        if (
            literal_dtype is not dtype
            and literal_dtype is not None
            and type(value) is int
            and dtype.np_type.kind in "iu"
        ):
            # Only an int out of dtype's range gets another type here: in a
            # comparison, or an op whose result has another type (truediv).
            if isinstance(op, str):
                op = binary_from_string(op)
            if op.name in _COMPARISONS and not op._anonymous:
                return (math.inf if value > 0 else -math.inf), FP64
        return value, literal_dtype
    if getattr(op, "_udt_types", True) is None:
        # An op that does not take UDTs at all (``lt``) reports that itself.
        return value, dtype
    if isinstance(op, Monoid) and not op._anonymous:
        # Element-wise, a Monoid is its BinaryOp (``get_typed_op`` types it so).
        op = op.binaryop
    if type(op) is BinaryOp and not op._anonymous:
        is_comparison = op.name in ("eq", "ne")
        if is_comparison or op.name in BUILTIN_UDT_BINARY_OPS:
            # truediv gives float leaves whatever the int, so, as a comparison, it
            # types an int out of an integer leaf's range exactly instead of raising.
            exact = is_comparison or op.name == "truediv"
            if is_comparison and not isinstance(value, (np.generic, np.ndarray)):
                np_type = dtype.np_type
                parts = value
                if isinstance(value, dict) and np_type.names is not None:
                    parts = _dict_to_record(np_type, value)
                # Check shapes first: _beyond_as_infinity reads each part in its
                # field's shape, which would hide a part of another shape.
                _refuse_misfit_fields(dtype, np_type, parts)
                if _int_beyond_leaf(np_type, parts) is not None:
                    # Infinity equals no element, as the int does, and numpy
                    # makes a float array, not an object one, of a part that
                    # also holds numpy values.
                    value = _beyond_as_infinity(np_type, parts)
            literal_type = _literal_type(dtype, value, exact=exact)
            if literal_type is not None:
                return value, literal_type
    _check_literal_fits(dtype, value)
    return value, dtype


# Built-in ops that compare their operands, and so keep no result type.
_COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge"}
_COMPARISONS.update([f"value{name}" for name in list(_COMPARISONS)])


# The types a Python float or complex can overflow.
_SINGLE_PRECISION = {np.dtype(np.float32), np.dtype(np.complex64)}


def _weak_builtin_literal_dtype(dtype, value, op=None):
    """Return the dtype of Python number ``value`` as an operand with built-in ``dtype``, or None.

    A Python number is weak (see the module docstring), typed by the same rules
    as a UDT leaf (:func:`_weak_literal_leaf`). ``None`` keeps the value's
    own dtype (strong): for anything but a Python number, for a typed op, which
    fixes the operand types itself, and for the thunk of an index op that does
    not compare it with the values, such as a row index.

    A comparison keeps no result type, so an int out of ``dtype``'s range gets
    a type that can hold it instead of raising (:func:`_literal_operand` then
    compares it as infinity). ``op`` of ``None``, for a fill value, does the
    same, so the value is not lost.
    """
    kind = _LITERAL_KINDS.get(type(value))
    if kind is None:
        return None
    if isinstance(op, str):
        try:
            op = binary_from_string(op)
        except Exception:
            return None
    exact = op is None
    if op is not None:
        if isinstance(op, TypedOpBase):
            return None
        exact = getattr(op, "name", None) in _COMPARISONS and not op._anonymous
        if isinstance(op, (IndexUnaryOp, SelectOp)) and not exact:
            return None
    try:
        np_type = _weak_literal_leaf([value], kind, dtype.np_type, exact=exact)
    except OverflowError:
        if exact or not _gives_another_type(op, dtype):
            raise
        # An op whose result is not the operand's type has no narrow result to
        # keep, so an int out of range is typed exactly, as for a comparison:
        # int8_vec / 300 is FP64, as numpy divides integers in float64.
        np_type = _weak_literal_leaf([value], kind, dtype.np_type, exact=True)
        if np.result_type(dtype.np_type, np_type).kind not in "iu" and not _is_builtin_op(op):
            # The two would unify to a float type, which can round the int: in
            # FP64, the INT64 2**63 - 1 and the int 2**63 are equal. A built-in
            # op that gives another type computes in float anyway (a comparison
            # gets infinity instead), but a user's op may compare its operands.
            raise
    # Where the backend has no complex types (vanilla), lookup_dtype registers a
    # complex literal's dtype as a UDT, so the literal keeps its own type.
    rv = dtype if np_type == dtype.np_type else lookup_dtype(np_type)
    if kind != "b" and rv.np_type in _SINGLE_PRECISION:
        parts = (value.real, value.imag) if kind == "c" else (float(value),)
        try:
            for part in parts:
                struct.pack("<f", part)  # raises when a finite part rounds to infinity
        except OverflowError:
            if op is None:
                # A fill value widens rather than lose its value, as an int out of
                # range does: FP32's to_dense(fill_value=1e300) is float64.
                return lookup_dtype(np.complex128 if kind == "c" else np.float64)
            # As numpy 2 and a UDT warn: fp32_vec + 1e300 (or + 2**200) is inf, and
            # so is the 1e300 of fp32_vec == 1e300, which numpy compares with inf too.
            utils._warn_from_caller(
                f"overflow encountered in cast: {value!r} is infinity as {rv}", RuntimeWarning
            )
    return rv


def _is_builtin_op(op):
    """Whether python-graphblas defines ``op``, or a built-in parameterized op made it."""
    if op._anonymous:
        info = getattr(getattr(op, "orig_func", None), "_parameterized_info", None)
        return info is not None and _is_builtin_op(info[0])
    module = op._op_class._modname if isinstance(op, ParameterizedUdf) else op._modname
    return f"{module}.{op.name}" in _STANDARD_OPERATOR_NAMES


def _gives_another_type(op, dtype):
    """Whether ``op`` on two operands of built-in ``dtype`` gives another type.

    ``truediv`` on integers gives FP64, ``isclose`` gives BOOL, and the numpy
    ufuncs that compute in float give a float type, as numpy computes them in
    a float loop. A user's op counts by the type it gives too. A
    parameterized op is typed with its default parameters, as
    ``get_typed_op`` types it.
    """
    if op is None:
        return False
    try:
        if isinstance(op, ParameterizedUdf):
            op = op()
        return op[dtype].return_type != dtype
    except Exception:  # An op that does not take this dtype reports it itself, later.
        return False


def _literal_store_dtype(dtype, value):
    """Return the dtype to make literal ``value`` a Scalar of, to store it as ``dtype``.

    For a UDT, that is ``dtype``. A Python number must convert into a built-in
    ``dtype`` as numpy converts it (:func:`_check_stored_number`). A Python int
    on its own is INT64, so one out of INT64's range (the top half of UINT64)
    is made ``dtype``: ``uint64_vec[0] = 2**64 - 1`` works. ``None`` lets
    ``Scalar.from_value`` choose.
    """
    if dtype._is_udt:
        return dtype
    if type(value) is list or type(value) is tuple:
        _check_stored_numbers(dtype, value)  # values for several elements, as in v[I] = [...]
    else:
        _check_stored_number(dtype, value)
    if type(value) is int and not -(2**63) <= value < 2**63:
        return dtype
    return None


def _check_stored_number(dtype, value):
    """Raise unless Python number ``value`` converts into built-in ``dtype`` as in numpy.

    A Python number stored into an object of a built-in type, as in ``v[i] = x``
    or ``s.value = x``, converts as the constructors (``from_coo``) and a UDT's
    fields convert it, which is how numpy 2 converts it: an int out of an integer
    type's range raises ``OverflowError``, a float for an integer type truncates
    and must then be in range (NaN raises ``ValueError``), and a complex number
    for an integer or float type raises ``TypeError``. GraphBLAS's cast would
    wrap, saturate or drop the imaginary part. A numpy scalar and a Scalar have
    types of their own, which GraphBLAS casts, as ``dup`` does. A C scalar
    (``is_cscalar=True``) takes its value through cffi, which raises for these
    too, and also for any float stored into an integer type.
    """
    value_type = type(value)
    if value_type is int or value_type is float:
        bounds = _INTEGER_BOUNDS.get(dtype.np_type)
        if bounds is None:
            return
        number = value
        if value_type is float:
            if math.isnan(value):
                raise ValueError(f"cannot convert float NaN to integer type {dtype.np_type}")
            number = math.trunc(value)  # raises OverflowError for an infinity
        if not bounds[0] <= number <= bounds[1]:
            kind = "integer" if value_type is int else "float"
            raise OverflowError(f"Python {kind} {value!r} out of bounds for {dtype.np_type}")
    elif value_type is complex and dtype.np_type.kind in "iuf":
        raise TypeError(
            f"Cannot store complex number {value!r} as {dtype.np_type}; store its real part, "
            "value.real, to drop the imaginary part"
        )


def _check_stored_numbers(dtype, values):
    """Run :func:`_check_stored_number` on each item of list or tuple ``values``, nested or not.

    A long list of plain Python numbers is checked whole first, which costs a few passes in C
    instead of a Python call for each item: the range of a list of ints by its ``min`` and
    ``max``, and of floats in float64 (NaN, and values within the truncation bounds). That
    check only accepts. Anything it does not accept, an error or an item of another type such
    as a numpy scalar, goes through the per-item check, so the error is the same.
    """
    np_type = dtype.np_type
    bounds = _INTEGER_BOUNDS.get(np_type)
    if bounds is None and np_type.kind != "f":
        return  # BOOL and complex types take every Python number
    types = set(map(type, values))
    if list in types or tuple in types:
        for value in values:
            if type(value) is list or type(value) is tuple:
                _check_stored_numbers(dtype, value)
            else:
                _check_stored_number(dtype, value)
        return
    if bounds is None:
        if complex not in types:
            return  # only a complex number fails to store as a float
    elif types <= {int, bool}:
        if not values or bounds[0] <= min(values) and max(values) <= bounds[1]:
            return
    elif types <= {int, float, bool}:
        try:
            array = np.array(values, np.float64)
        except OverflowError:  # an int too large for a float, which the loop below rejects
            pass
        else:
            # Strictly inside (min - 1, max + 1), which float64 holds exactly or rounds
            # inward, so each value truncates into the type's range. NaN fails both tests.
            if float(bounds[0] - 1) < array.min() and array.max() < float(bounds[1] + 1):
                return
    for value in values:
        _check_stored_number(dtype, value)


# {integer numpy dtype: (min, max)}, for ``_check_stored_number``, which runs for each stored
# element, where ``np.iinfo`` takes about half as long as the store itself
_INTEGER_BOUNDS = {
    np.dtype(t): (int(np.iinfo(t).min), int(np.iinfo(t).max))
    for t in [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
}


def _literal_type(dtype, value, *, exact=False):
    """Return the type of literal ``value`` as an operand with UDT ``dtype``, or ``None``.

    - A Python number, or a tuple, list or dict of them, is weak, leaf by leaf
      (:func:`_weak_literal_udt`). A ``Fraction`` or ``Decimal`` counts as the
      int or float it equals. With ``exact``, for a comparison, an int out of
      a leaf's range gets a type that can hold it.
    - A numpy value is strong: its dtype, or for an array, the array UDT of
      its dtype and shape (:func:`_array_literal_udt`). A sequence holding
      numpy values is the array numpy makes of it.
    - Text, when ``dtype`` is a text UDT, is typed ``dtype`` when it converts
      there and back unchanged, and otherwise as text of its own length, which
      does not fit. A date or duration with a UDT of dates or durations is
      typed the same way, its own type being numpy's for it
      (:func:`_as_numpy_date`), so ``==`` compares it as numpy does.

    Anything else has no type here (``None``), and ``Scalar.from_value``
    reports it.
    """
    value = _as_python_number(value)
    np_type = dtype.np_type
    if isinstance(value, dict) and np_type.names is not None:
        value = _dict_to_record(np_type, value)
    _refuse_misfit_fields(dtype, np_type, value)
    if np_type.names is None and np_type.kind in "SU" and isinstance(value, (str, bytes)):
        if _keeps_value(value, np_type):
            return dtype
        return lookup_dtype(np.dtype(f"{np_type.kind}{max(len(value), 1)}"))
    if np_type.kind in "mM" and (date := _as_numpy_date(value, np_type)) is not None:
        if date.dtype.kind == np_type.kind and _keeps_value(date, np_type):
            return dtype
        return lookup_dtype(date.dtype)
    if type(value) in _LITERAL_KINDS or isinstance(value, (tuple, list)):
        literal_type = _weak_literal_udt(dtype, value, exact=exact)
        if literal_type is not None or type(value) in _LITERAL_KINDS:
            return literal_type
        try:
            value = np.asarray(value)
        except (TypeError, ValueError):  # ragged
            return None
    if isinstance(value, (np.bool_, np.number)):
        return lookup_dtype(value.dtype)
    if isinstance(value, (np.ndarray, np.void)):
        if value.ndim == 0 and value.dtype.kind in "biufc":
            return lookup_dtype(value.dtype)
        return _array_literal_udt(dtype, value)
    return None


def _check_literal_fits(dtype, value):
    """Raise unless literal ``value`` fits UDT ``dtype``, so it may become an element of it.

    A literal becomes an element of the UDT when no lifted op types it. That
    happens for an operand of a user-defined op, an IndexUnaryOp thunk and an
    ``ewise_union`` default. GraphBLAS casts each to the op's input type, and a
    UDT casts only to itself. The literal fits when its type
    (:func:`_literal_type`), not its value, is ``dtype`` or casts safely into it
    leaf by leaf (``np.can_cast``). ``Scalar.from_value`` then converts it
    without changing a value. ``1`` fits ``INT8[3]``; ``0.5``, typed
    ``FP64[3]``, and ``np.int64(1)`` do not. A float too large for a float32
    field raises ``OverflowError`` rather than become infinity. A literal that
    does not fit but converts exactly still converts, with a
    DeprecationWarning (:func:`_refuse_unless_exact`). The rules are stated
    for users in docs/technical_notes/python_numbers.rst.
    """
    literal_type = _literal_type(dtype, value)
    if literal_type is not None and not _casts_safely_into(literal_type, dtype):
        _refuse_unless_exact(
            dtype,
            value,
            f"{value!r} does not fit {dtype}: it is typed as {literal_type}, and a literal "
            "becomes an element of a UDT only when its type is that UDT or casts into it "
            "safely, field by field (a Python number or sequence takes a field's dtype when "
            "the field's kind holds it).",
            "Write it in the element's types, such as False rather than 0 for a bool field "
            "and 2 rather than 2.0 for an integer field.",
        )
        return
    # A weak float fits a float32 field by type, but a finite one too large for
    # it would become infinity; numpy warns as it converts.
    np_type = dtype.np_type
    if np_type.names is not None:
        target = np.zeros(1, dtype=np_type)
        if isinstance(value, dict):
            value = _dict_to_record(np_type, value)
    else:
        # An array's elements, or the one value of a UDT that is neither a
        # record nor an array (bytes).
        base, shape = np_type.subdtype or (np_type, ())
        target = np.zeros(shape, dtype=base)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            target[...] = value
        except RuntimeWarning:
            raise OverflowError(
                f"{value!r} overflows {dtype}: a literal that becomes an element of a UDT "
                "must not turn a finite number into infinity."
            ) from None
        except (TypeError, ValueError):
            pass  # Scalar.from_value reports these.


def _check_scalar_fits(dtype, scalar):
    """Raise unless a typed Scalar casts safely into UDT ``dtype``, as a literal must.

    An ``ewise_union`` default must have the op's input type, so it is
    converted, and must fit as a literal must (:func:`_check_literal_fits`).
    """
    if (
        dtype is not None
        and scalar.dtype != dtype
        and not scalar._is_empty
        and not _casts_safely_into(scalar.dtype, dtype)
    ):
        _refuse_unless_exact(
            dtype,
            scalar.value,
            f"a Scalar of type {scalar.dtype} does not fit {dtype}: it is used where only "
            "that UDT can go, and casts into it only when every field casts safely.",
            "Convert it first with .dup(dtype=...).",
        )


def _refuse_unless_exact(dtype, value, reason, advice):
    """Raise ValueError ``reason``, or only warn if ``value`` converts into ``dtype`` exactly.

    MAINT 2026-10-07: a literal or Scalar that becomes an element of a UDT must
    fit it by type. Releases up to 2025.2.0 converted any value, losing what did
    not fit, so one that converts exactly, such as ``0`` for a bool field or
    ``2.0`` for an integer field, still converts, with a DeprecationWarning.
    In 2027.7.0 or later, eight months after 2026.11.0 added the warning (the
    deprecation policy in docs/getting_started/faq.rst), always raise here and
    delete ``_converts_exactly`` and ``_object_layout``.
    """
    if not _converts_exactly(dtype, value):
        raise ValueError(reason)
    utils._warn_from_caller(
        f"{reason} Its values convert exactly, so it is converted for now; this is "
        f"deprecated and will raise ValueError in version 2027.7.0 or later. {advice}",
        DeprecationWarning,
    )


def _converts_exactly(dtype, value):
    """Whether converting ``value`` into UDT ``dtype`` keeps every number in it.

    A float may round to a narrower float, as numpy 2 rounds a Python number
    with a float32 operand, but may not become infinite or lose an imaginary
    part. A leaf that holds no number (bytes, a date, a duration) keeps a value
    only if it converts back to it: not a number (``1.5`` would become
    ``b"1.5"``), a string cut short, or a duration in a coarser unit (5 ms is
    0 s).
    """
    np_type = dtype.np_type
    try:
        if np_type.names is not None:
            if isinstance(value, dict):
                value = _dict_to_record(np_type, value)
            given = np.zeros(1, dtype=_object_layout(np_type))
            converted = np.zeros(1, dtype=np_type)
        else:
            base, shape = np_type.subdtype or (np_type, ())
            given = np.empty(shape, dtype=object)
            converted = np.zeros(shape, dtype=base)
        given[...] = value
        with warnings.catch_warnings():
            # numpy warns for some lossy conversions; the comparison below finds each.
            warnings.simplefilter("ignore")
            converted[...] = _nats_in_leaf_units(
                _view_if_same_layout(value, converted.dtype), converted.dtype
            )
    except (TypeError, ValueError, OverflowError):
        return False
    for given_leaf, converted_leaf in zip(
        _leaf_arrays(given), _leaf_arrays(converted), strict=True
    ):
        kind = converted_leaf.dtype.kind
        if kind not in "biufc":
            for x, y in zip(given_leaf.ravel().tolist(), converted_leaf.ravel(), strict=True):
                if _is_number(x) or not _converts_back(x, y):
                    return False
            continue
        for x, y in zip(given_leaf.ravel().tolist(), converted_leaf.ravel().tolist(), strict=True):
            if kind in "fc":
                z = complex(x)
                if (kind == "f" and z.imag != 0) or (np.isfinite(z) and not np.isfinite(y)):
                    return False
            elif x != y:
                return False
    return True


def _is_number(x):
    """A Python or numpy number or bool; not a timedelta, which numpy counts as an integer."""
    return isinstance(x, (numbers.Number, np.bool_)) and not isinstance(x, np.timedelta64)


def _keeps_value(value, dtype):
    """Whether ``value`` converts into ``dtype`` and back unchanged (:func:`_converts_back`)."""
    try:
        converted = np.array(_nats_in_leaf_units(value, dtype), dtype=dtype)[()]
    except (TypeError, ValueError, OverflowError):
        return False
    return _converts_back(value, converted)


def _converts_back(given, converted):
    """Whether ``converted``, ``given`` as text, a date or a duration, converts back to ``given``.

    numpy compares dates and durations across units exactly, so 0 s is not 5 ms.
    A date given as text is compared as a date.
    """
    given, converted = np.asarray(given), np.asarray(converted)
    try:
        back = converted.astype(given.dtype)
    except (TypeError, ValueError, RuntimeError):
        try:
            back, given = converted, given.astype(converted.dtype)
        except (TypeError, ValueError, RuntimeError):
            return False
    if given.dtype.kind in "mM" and np.isnat(given):
        return bool(np.isnat(back))
    return bool(np.all(back == given))


def _object_layout(np_type):
    """Return ``np_type`` with every leaf an object, keeping field names, nesting and shapes."""
    if np_type.names is not None:
        return np.dtype([(name, _object_layout(np_type.fields[name][0])) for name in np_type.names])
    if np_type.subdtype is not None:
        base, shape = np_type.subdtype
        return np.dtype((_object_layout(base), shape))
    return np.dtype(object)


# The kinds of element whose dtype a weak Python number of each kind takes, and
# the dtype it takes otherwise: numpy 2's rules for Python scalars (NEP 50).
_WEAK_LITERAL_FITS = {"b": "biufc", "i": "iufc", "f": "fc", "c": "c"}
_WEAK_LITERAL_DEFAULT = {
    "b": np.dtype(np.bool_),
    "i": np.dtype(np.int64),
    "f": np.dtype(np.float64),
    "c": np.dtype(np.complex128),
}


@lru_cache
def _int_bounds(elem):
    info = np.iinfo(elem)
    return info.min, info.max


def _weak_literal_element(value, kind, elem):
    """Return the dtype a Python number of ``kind`` takes as an operand with an element of ``elem``.

    It is ``elem`` when ``_WEAK_LITERAL_FITS`` says ``elem``'s kind holds the
    number, else the number's default dtype. A complex number with a float
    ``elem`` takes the complex type of the float's precision. An int out of an
    integer ``elem``'s range raises ``OverflowError``, as numpy 2 does, rather
    than wrapping.
    """
    if elem.kind in _WEAK_LITERAL_FITS[kind]:
        if kind == "i" and elem.kind in "iu":
            lo, hi = _int_bounds(elem)
            if not lo <= value <= hi:
                raise OverflowError(f"Python integer {value} out of bounds for {elem}")
        return elem
    if kind == "c" and elem.kind == "f":
        return np.result_type(elem, np.complex64)
    rv = _WEAK_LITERAL_DEFAULT[kind]
    if kind == "i":  # with a bool, an int is INT64, and must be in its range
        lo, hi = _int_bounds(rv)
        if not lo <= value <= hi:
            raise OverflowError(f"Python integer {value} out of bounds for {rv}")
    return rv


def _weak_literal_leaf(values, kind, elem, *, exact=False):
    """Return the one dtype Python numbers ``values``, of widest kind ``kind``, take with ``elem``.

    Each is typed by :func:`_weak_literal_element`, so an int out of an integer
    ``elem``'s range raises ``OverflowError``. With ``exact`` (a comparison,
    which keeps no result type, a fill value, or truediv), such an int instead
    gives int64, uint64 or float64, the first that holds all the values (a
    comparison then compares it as infinity: :func:`_literal_operand`).
    Built-in dtypes and UDT leaves both use this.
    """
    if exact and kind == "i" and elem.kind in "biu":
        # The integer type an int would take: ``elem``, or INT64 with a bool.
        lo, hi = _int_bounds(elem if elem.kind != "b" else _WEAK_LITERAL_DEFAULT["i"])
        for x in values:
            if not lo <= x <= hi:
                if all(-(2**63) <= x < 2**63 for x in values):
                    return np.dtype(np.int64)
                if all(0 <= x < 2**64 for x in values):
                    return np.dtype(np.uint64)
                return np.dtype(np.float64)
    for x in values:
        elem_type = _weak_literal_element(x, kind, elem)
    return elem_type


_LITERAL_KINDS = {bool: "b", int: "i", float: "f", complex: "c"}


class _LiteralDoesNotFit(Exception):
    """A tuple or list literal is not laid out like an element of the UDT."""


def _as_python_number(value):
    """Return a ``Fraction`` or ``Decimal`` as the int or float it stands for; anything else as is.

    numpy would convert either into an integer field by truncating it (``Fraction(1, 2)``
    becomes 0), so they are typed as the Python number they are worth instead.
    """
    from decimal import Decimal
    from fractions import Fraction

    if isinstance(value, (Fraction, Decimal)):
        try:
            return int(value) if value == int(value) else float(value)
        except (OverflowError, ValueError):  # infinite or NaN
            return float(value)
    return value


def _literal_leaf_values(value, shape, *, numpy_scalars=False):
    """Return the Python numbers in literal ``value`` read as an array of ``shape``, or ``None``.

    ``shape`` is ``()`` for a scalar leaf. A number fills any shape, as numpy
    broadcasts it. A sequence that does not fill the shape, or holds anything
    that is not a Python number (or, with ``numpy_scalars``, a numpy number or
    bool), gives ``None``.
    """
    if shape:
        arr = np.empty(shape, dtype=object)
        try:
            arr[...] = value
        except (TypeError, ValueError):
            return None
        values = [_as_python_number(x) for x in arr.ravel().tolist()]
    else:
        values = [_as_python_number(value)]
    numpy_types = (np.number, np.bool_) if numpy_scalars else ()
    if all(type(x) in _LITERAL_KINDS or isinstance(x, numpy_types) for x in values):
        return values
    return None


def _weak_literal_udt(dtype, value, *, exact=False):
    """Return the UDT a Python number, or a tuple or list of them, is as an operand with ``dtype``.

    The literal is read as an element of UDT ``dtype``: a number fills every
    leaf, a sequence fills an array UDT or an array field, and a tuple or list
    fills a record by position, nested for a nested record. Each leaf then
    gets the dtype numpy 2 gives a Python number with that leaf's type
    (:func:`_weak_literal_element`), for the widest kind among the leaf's
    numbers. So the literal pairs with ``dtype`` as a UDT would.
    ``int8_udt + 1`` and ``int8_udt + (1, 2, 3)`` stay ``int8_udt``.
    ``int8_udt * 2.5`` and ``int8_udt + (0.5, 1.5, 2.5)`` have float64
    elements. A number for a leaf that is not a number (bytes, a date) gets
    the number's default dtype and does not pair. With ``exact``, for ``eq``
    and ``ne``, an int out of a leaf's range gets a type that can hold it
    instead of raising (:func:`_weak_literal_leaf`), so ``int8_udt == 300`` is
    False.

    In a record, a numpy number or bool is strong, as with a built-in type:
    ``int8_record + (np.float64(1.5), 1)`` has a float64 field. A sequence not
    laid out like an element gives ``None``, as does a sequence holding numpy
    values for an array UDT, which :func:`_literal_type` then types as the
    array numpy makes of it.
    """

    def leaf_dtype(leaf, part, *, in_record=False):
        base, shape = leaf.subdtype or (leaf, ())
        if in_record and not shape and base.kind in "SUMm":
            # Text or a date in a record field is typed too, so that the
            # record's number fields are. It takes the field's type when it
            # converts into the field and back unchanged, so ops pair the field
            # with itself. Otherwise it takes its own type, which does not fit.
            # For text, that is the field's kind at the text's length. For a
            # date or duration, it is numpy's unit for it (a datetime is
            # microseconds), so == compares it as numpy does. Text in a
            # duration field, or text numpy cannot read as a date, takes the
            # field's type, and converting it reports what is wrong.
            if isinstance(part, (str, bytes)) and base.kind in "SU":
                own = np.dtype(f"{base.kind}{max(len(part), 1)}")
            elif (date := _as_numpy_date(part, base)) is not None:
                part = date
                own = date.dtype
                if own.kind != base.kind:
                    return own
            elif isinstance(part, (str, bytes, datetime.date, datetime.timedelta)):
                return base
            else:
                own = None
            if own is not None:
                return base if _keeps_value(part, base) else own
        if in_record and shape and _holds_numpy_values(part):
            # As for an array UDT, an array, or a sequence holding numpy values, is
            # the array numpy makes of it (strong), in the field's shape.
            try:
                arr = np.asarray(part)
                np.broadcast_to(arr, shape)
            except (TypeError, ValueError):
                raise _LiteralDoesNotFit from None
            if arr.dtype.kind not in "biufc":
                raise _LiteralDoesNotFit
            return np.dtype((arr.dtype, shape))
        values = _literal_leaf_values(part, shape, numpy_scalars=in_record)
        if values is None:
            raise _LiteralDoesNotFit
        if type(values[0]) not in _LITERAL_KINDS:
            # A numpy number or bool is strong: its dtype, in every place of the field.
            elem = values[0].dtype
        else:
            kind = max((_LITERAL_KINDS[type(x)] for x in values), key="bifc".index)
            if base.kind in "biufc":
                elem = _weak_literal_leaf(values, kind, base, exact=exact)
            else:
                elem = _WEAK_LITERAL_DEFAULT[kind]
        return np.dtype((elem, shape)) if shape else elem

    def record_leaves(np_type, part):
        if type(_as_python_number(part)) in _LITERAL_KINDS or isinstance(
            part, (np.number, np.bool_)
        ):
            parts = [part] * len(np_type.names)
        elif isinstance(part, (tuple, list)) and len(part) == len(np_type.names):
            parts = part
        else:
            raise _LiteralDoesNotFit
        for name, item in zip(np_type.names, parts, strict=True):
            field = np_type.fields[name][0]
            if field.names is not None:
                yield from record_leaves(field, item)
            else:
                yield leaf_dtype(field, item, in_record=True)

    np_type = dtype.np_type
    try:
        if np_type.names is not None:
            literal_type = _promoted_record([np_type], record_leaves(np_type, value))
        else:
            literal_type = leaf_dtype(np_type, value)
    except _LiteralDoesNotFit:
        return None
    return dtype if literal_type == np_type else lookup_dtype(literal_type)


def _as_numpy_date(value, leaf):
    """Return ``value`` as numpy's ``datetime64`` or ``timedelta64``, or ``None`` if it is neither.

    A numpy date or duration is returned as it is. A Python ``datetime.date``
    is a date in days, a ``datetime.datetime`` one in microseconds, and a
    ``datetime.timedelta`` a duration in microseconds, as numpy makes them.
    Text is a date when ``leaf``, the numpy dtype of the field it is for, is a
    date and numpy can read the text. Its unit is the one it is written to:
    ``"2020-01-01T12:00"`` is in minutes. Text numpy reads as NaT (``"NaT"`` in
    any case, or empty) is NaT in the leaf's unit, because numpy would give it
    no unit, which numpy 2.5 deprecates.
    """
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return value
    try:
        if isinstance(value, datetime.timedelta):
            return np.timedelta64(value)
        if isinstance(value, datetime.date):
            return np.datetime64(value)
        if leaf.kind == "M" and isinstance(value, (str, bytes)):
            if value.lower() in ("nat", "", b"nat", b""):
                return np.datetime64("NaT", np.datetime_data(leaf)[0])
            return np.datetime64(value)
    except ValueError:  # text that is not a date; converting it reports that
        pass
    return None


def _holds_numpy_values(value):
    """Whether ``value`` is a numpy array, or a sequence holding a numpy number or bool."""
    if isinstance(value, np.ndarray):
        return True
    if not isinstance(value, (tuple, list)):
        return False
    try:
        items = np.asarray(value, dtype=object).ravel().tolist()
    except (TypeError, ValueError):  # ragged
        return False
    return any(isinstance(x, (np.number, np.bool_)) for x in items)


def _refuse_misfit_fields(dtype, np_type, value):
    """Raise ValueError if a part of literal ``value`` does not broadcast to its array field.

    ``value`` is laid out like an element of record ``np_type`` (UDT ``dtype``,
    or a record field in it), as :func:`_weak_literal_udt` reads it, with a
    dict already made a tuple; any other value has no parts to check. With an
    array UDT, the result takes the shape the element and a literal broadcast
    to, as numpy's does, so ``INT8[3]`` and ``np.array([[1, 300, 3]])`` give
    ``INT64[1, 3]``. A record's field keeps its shape, so a part for it must
    broadcast to that shape. Converted into the field, as a store converts it,
    ``np.array([[1, 300, 3]])`` would lose its leading axis and wrap 300 to 44.
    """
    if np_type.names is None or not isinstance(value, (tuple, list)):
        return
    if len(value) != len(np_type.names):
        return  # not laid out like an element; typing it reports that
    for name, part in zip(np_type.names, value, strict=True):
        field = np_type.fields[name][0]
        if field.names is not None:
            _refuse_misfit_fields(dtype, field, part)
            continue
        if field.subdtype is None or field.subdtype[0].names is not None:
            continue
        shape = field.subdtype[1]
        try:
            given = np.shape(part)
        except ValueError:  # ragged; converting it reports that
            continue
        try:
            fits = np.broadcast_shapes(given, shape) == shape
        except ValueError:
            fits = False
        if not fits:
            raise ValueError(
                f"{part!r} has shape {given}, which does not fit field {name!r} of {dtype}, "
                f"of shape {shape}: a literal for an array field must broadcast to its shape."
            )


def _int_beyond_leaf(np_type, value):
    """Return a Python int in literal ``value`` beyond its integer leaf's range, or ``None``.

    ``value`` is laid out like an element of ``np_type``, as
    :func:`_weak_literal_udt` reads it (with a record's dict already made a
    tuple). No element equals a literal with such an int, whatever its other
    leaves.
    """
    if np_type.names is not None:
        parts = value if isinstance(value, (tuple, list)) else [value] * len(np_type.names)
        if len(parts) != len(np_type.names):
            return None  # not laid out like an element; typing it reports that
        for name, part in zip(np_type.names, parts, strict=True):
            found = _int_beyond_leaf(np_type.fields[name][0], part)
            if found is not None:
                return found
        return None
    base, shape = np_type.subdtype or (np_type, ())
    if base.kind in "iu":
        lo, hi = _int_bounds(base)
        for x in _literal_leaf_values(value, shape, numpy_scalars=True) or ():
            if type(x) is int and not lo <= x <= hi:
                return x
    return None


def _beyond_as_infinity(np_type, value):
    """Return literal ``value`` with each int beyond its integer leaf's range as infinity.

    ``value`` is laid out as :func:`_int_beyond_leaf` reads it. Infinity of the
    int's sign equals no element, as the int does; every other value is kept,
    so a text leaf still pairs with its field.
    """
    if np_type.names is not None:
        parts = value if isinstance(value, (tuple, list)) else [value] * len(np_type.names)
        if len(parts) != len(np_type.names):
            return value
        return tuple(
            _beyond_as_infinity(np_type.fields[name][0], part)
            for name, part in zip(np_type.names, parts, strict=True)
        )
    base, shape = np_type.subdtype or (np_type, ())
    values = _literal_leaf_values(value, shape, numpy_scalars=True) if base.kind in "iu" else None
    if values is None:
        return value
    lo, hi = _int_bounds(base)
    values = [
        (math.inf if x > 0 else -math.inf) if type(x) is int and not lo <= x <= hi else x
        for x in values
    ]
    return np.array(values, dtype=object).reshape(shape).tolist() if shape else values[0]


def _array_literal_udt(dtype, value):
    """Return the UDT numpy array ``value`` is as an operand with UDT ``dtype``, or ``None``.

    An array has a dtype, so it is strong, as numpy 2 treats it:
    ``int8_udt + np.array([0.5, 1, 2])`` has float64 elements and
    ``+ np.array([1, 2, 3])`` int64 ones. Its type is the array UDT of its
    dtype. The shape is ``dtype``'s when the array broadcasts to it, as
    ``np.array([1])`` does with ``INT8[3]``; a literal that must become an
    element needs that. Otherwise the shape is the array's own, when the two
    shapes broadcast together, so that an op's result has the shape numpy's
    would: ``INT8[3]`` and a 2-by-3 array give ``[2, 3]``. A 0-d structured
    array or ``np.void`` is typed as its record dtype. ``None``, for anything
    else, such as a numeric array with a record, means it is converted into
    the UDT.
    """
    np_type = dtype.np_type
    if value.dtype.names is not None:
        return lookup_dtype(value.dtype) if value.ndim == 0 else None
    if (
        value.dtype.kind == "b"
        and value.size  # no UDT has size 0, so an empty array converts below
        and np_type.names is None
        and np_type.subdtype is None
    ):
        # Converted into a date or text UDT, True would be the date 1970-01-02 or b"True".
        # Typed by its own shape instead, a bool array is refused as a number is: ``==``
        # raises KeyError, and it fits no element. Numba cannot type an array of bool, so
        # the type is the UINT8 array of the same shape.
        return lookup_dtype(np.dtype((np.uint8, value.shape)))
    # Otherwise a bool array converts as it is (a BOOL array UDT cannot be registered),
    # and bool casts safely into every numeric element.
    if np_type.names is not None or value.dtype.kind not in "iufc":
        return None
    if value.size == 0:
        # Typed by its own shape, an empty array would have size 0, which no UDT has.
        # Converted into the UDT, it raises numpy's "could not broadcast" error instead.
        return None
    # A UDT that is not an array, such as a date, has the shape (), so with one the
    # array keeps its own shape.
    shape = np_type.shape
    if _strip_leading_ones(value.shape) == _strip_leading_ones(shape):
        shape = value.shape
    else:
        try:
            np.broadcast_to(value, shape)
        except ValueError:
            try:
                np.broadcast_shapes(value.shape, shape)
            except ValueError:
                return None
            shape = value.shape
    return lookup_dtype(np.dtype((value.dtype, shape)))

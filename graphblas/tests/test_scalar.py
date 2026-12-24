import inspect
import itertools
import math
import pickle
import random
import sys
import types
import weakref

import numpy as np
import pytest

import graphblas as gb
from graphblas import backend, binary, dtypes, monoid, replace, select, unary
from graphblas.exceptions import EmptyObject, NullPointer

from .conftest import autocompute, compute, pypy

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"


@pytest.fixture
def s():
    return Scalar.from_value(5)


def test_new():
    s = Scalar(dtypes.INT8)
    assert s.dtype == "INT8"
    assert compute(s.value) is None
    s.value = 0
    assert compute(s.is_empty) is False
    s2 = Scalar(bool)
    assert s2.dtype == "BOOL"
    assert compute(s2.value) is None
    assert bool(s2) is False
    s2.value = False
    assert compute(s2.is_empty) is False


def test_dup(s):
    s2 = s.dup()
    assert s2.dtype == s.dtype
    assert s2.value == s.value
    s3 = s.dup()
    assert s3.dtype == s.dtype
    assert s3.value == s.value
    # extended functionality
    s4 = Scalar.from_value(-2.5, dtype=dtypes.FP64)
    s_empty = Scalar(dtypes.FP64)
    s_unempty = Scalar.from_value(0.0)
    for dtype, val in [
        ("INT8", -2),
        ("INT16", -2),
        ("INT32", -2),
        ("BOOL", True),
        ("FP32", -2.5),
        # SuiteSparse clips
        ("UINT8", 0),
        ("UINT16", 0),
        ("UINT32", 0),
        ("UINT64", 0),
    ]:
        if dtype.startswith("UINT") and s_empty.is_cscalar:
            # numpy raises OverflowError
            with pytest.raises(OverflowError, match="out of bounds for uint"):
                s4.dup(dtype=dtype, name="s5")
            continue
        s5 = s4.dup(dtype=dtype, name="s5")
        assert s5.dtype == dtype
        assert s5.value == val
        s6 = s_empty.dup(dtype=dtype, name="s6")
        assert s6.is_empty
        assert compute(s6.value) is None
        s7 = s_unempty.dup(dtype=dtype, name="s7")
        assert not s7.is_empty
        assert compute(s7.value) is not None


def test_dup_clear(s):
    for is_cscalar in [True, False, None]:
        s2 = s.dup(clear=True, is_cscalar=is_cscalar)
        assert s2.dtype == s.dtype
        assert compute(s2.value) is None
        s3 = s.dup("FP64", clear=True, is_cscalar=is_cscalar)
        assert s3.dtype == "FP64"
        assert compute(s3.value) is None


def test_from_value():
    s = Scalar.from_value(False)
    assert s.dtype == bool
    assert compute(s.value) is False
    s2 = Scalar.from_value(-1.1)
    assert s2.dtype == "FP64"
    assert s2.value == -1.1
    s3 = Scalar.from_value(s, dtype="INT64")
    assert s3.dtype == "INT64"
    assert s3.value == 0


def test_clear(s):
    assert s.value == 5
    assert not s.is_empty
    s.clear()
    assert compute(s.value) is None
    assert s.is_empty
    s2 = Scalar.from_value(True)
    assert compute(s2.value) is True
    assert not s2.is_empty
    s2.clear()
    assert compute(s2.value) is None
    assert s2.is_empty


def test_equal(s):
    assert s.value == 5
    assert s == 5
    assert s != 27


def test_casting(s):
    assert int(s) == 5
    assert isinstance(int(s), int)
    assert float(s) == 5.0
    assert isinstance(float(s), float)
    assert range(s) == range(5)
    with pytest.raises(AttributeError, match="Scalar .* only .*__index__.*integral"):
        range(s.dup(float))
    assert complex(s) == complex(5)
    assert isinstance(complex(s), complex)


def test_truthy(s):
    assert s, "s did not register as truthy"
    with pytest.raises(AssertionError):
        assert not s
    s2 = Scalar.from_value(True)
    assert s2
    with pytest.raises(AssertionError):
        assert not s2


def test_get_value(s):
    assert s.value == 5


def test_set_value(s):
    assert s.value == 5
    s.value = 12
    assert s.value == 12
    if s._is_cscalar:
        with pytest.raises(TypeError):
            s.value = 12.5
    else:
        s.value = 12.5
        assert s == 12


def test_isequal(s):
    assert s.isequal(5)
    assert s.isequal(5.0)
    assert s.isequal(5.0, check_dtype=True)  # No explicit dtype given; should we check?
    assert not s.isequal(None)
    with pytest.raises(TypeError):
        s.isequal(object())
    assert not s.isequal(Scalar.from_value(None, dtype=s.dtype))
    t = Scalar.from_value(5, dtype="INT8")
    assert s.isequal(t)
    assert not s.isequal(t, check_dtype=True)
    assert Scalar.from_value(None, dtype="INT8").isequal(Scalar.from_value(None, dtype="INT16"))
    # INT64, a Python int's dtype, cannot hold these
    assert Scalar.from_value(2**63, dtype="UINT64").isequal(2**63)
    assert not Scalar.from_value(2**63 + 1, dtype="UINT64").isequal(2**63)
    assert not s.isequal(-(2**63) - 1)
    assert not Scalar("INT8").isequal(2**63)


@pytest.mark.slow
def test_isclose():
    s = Scalar.from_value(5.0)
    assert s.isclose(5)
    assert s.isclose(5, check_dtype=True)  # No explicit dtype given; should we check?
    assert not s.isclose(6)
    assert s.isclose(5.000000001)
    assert not s.isclose(5.000000001, rel_tol=1e-10)
    assert not s.isclose(None)
    with pytest.raises(TypeError):
        s.isclose(object())
    assert not s.isclose(Scalar.from_value(5), check_dtype=True)
    assert not s.isclose(Scalar.from_value(None, dtype=s.dtype))
    assert Scalar.from_value(None, dtype="FP64").isclose(Scalar.from_value(None, dtype="FP32"))
    # INT64, a Python int's dtype, cannot hold these
    assert Scalar.from_value(2**63, dtype="UINT64").isclose(2**63)
    assert not Scalar.from_value(1, dtype="INT8").isclose(2**63)
    assert not Scalar("INT8").isclose(2**63)


def test_isclose_infinity():
    # As in math.isclose, an infinity is close only to itself, in both of isclose's
    # paths; see test_vector.test_isclose_infinity
    values = [math.inf, -math.inf, 1.0, 0.0, math.nan]
    for x, y in itertools.product(values, repeat=2):
        for abs_tol in [0.0, math.inf]:
            expected = math.isclose(x, y, rel_tol=1e-7, abs_tol=abs_tol)
            assert Scalar.from_value(x).isclose(y, abs_tol=abs_tol) is expected, (x, y)
            other = Scalar.from_value(y)
            assert Scalar.from_value(x).isclose(other, abs_tol=abs_tol) is expected, (x, y)


def test_isclose_integers_do_not_wrap():
    # Regression: x - y or abs(x) wrapped in an integer type, and a UINT64 value above
    # INT64's maximum raised OverflowError with Numba; see test_vector.ISCLOSE_WRAPPING_CASES
    from .test_vector import ISCLOSE_WRAPPING_CASES

    for xtype, ytype, x, y, rel_tol in ISCLOSE_WRAPPING_CASES:
        expected = math.isclose(x, y, rel_tol=rel_tol)
        for (lt, lv), (rt, rv) in [((xtype, x), (ytype, y)), ((ytype, y), (xtype, x))]:
            left = Scalar.from_value(lv, dtype=lt)
            right = Scalar.from_value(rv, dtype=rt)
            assert left.isclose(right, rel_tol=rel_tol) is expected, (lt, lv, rt, rv)


def test_isclose_in_the_type_the_dtypes_unify_to():
    # INT64 and UINT64 unify to FP64, where 2**62 + 1 rounds to 2**62, so they are close
    # even with no tolerance, as in Vector.isclose. This holds with Numba and without.
    x = Scalar.from_value(2**62 + 1, dtype="INT64")
    y = Scalar.from_value(2**62, dtype="UINT64")
    assert x.isclose(y, rel_tol=0)
    assert y.isclose(x, rel_tol=0)
    v = Vector.from_coo([0], [2**62 + 1])
    assert v.isclose(Vector.from_coo([0], [2**62], "UINT64"), rel_tol=0)
    # Two INT64 values are compared exactly
    assert not x.isclose(Scalar.from_value(2**62, dtype="INT64"), rel_tol=0)


def test_isclose_udt_raises():
    """``isclose`` on a UDT raises a TypeError that suggests isequal."""
    arr_udt = dtypes.register_anonymous(np.dtype((np.int64, (3,))), "_IscloseUdt3")
    s = gb.Scalar(arr_udt)
    s.value = np.array([1, 2, 3], dtype=np.int64)
    other = gb.Scalar(arr_udt)
    other.value = np.array([1, 2, 3], dtype=np.int64)
    # A raw value and a UDT Scalar get the same message
    for arg in (np.array([1, 2, 3], dtype=np.int64), other):
        with pytest.raises(TypeError, match="isclose is not defined for user-defined types"):
            s.isclose(arg)
    # isequal works for UDTs
    assert s.isequal(other)


def test_udt_scalar_padding_is_zeroed():
    """A record UDT's alignment padding is zeroed, not left as process memory.

    The whole record, padding included, is copied into the GrB_Scalar and read
    back out of ``Scalar.value``, so anything that compares or hashes those bytes
    would find two equal values unequal. numpy promises nothing about which bytes
    an assignment writes: it may fill the fields and leave the padding alone, or
    copy whole items out of an uninitialized temporary (as ``arr[:] = record``
    does from numpy 2.5).
    """
    # int8 then float64 leaves 7 bytes of padding under C alignment rules.
    udt = dtypes.register_anonymous(
        np.dtype([("pad_a", np.int8), ("pad_b", np.float64)], align=True), "_PaddingUdt"
    )
    assert udt.np_type.itemsize == 16  # 1 + 7 padding + 8

    # numpy reuses recently freed small blocks, so freeing a block of the same
    # size filled with 0xAA first makes an uninitialized allocation read back as
    # junk, not as zeros by chance.
    junk = np.full(udt.np_type.itemsize, 0xAA, dtype=np.uint8)
    del junk
    raw = Scalar.from_value((3, 4.0), dtype=udt).value.tobytes()
    assert raw[1:8] == bytes(7), f"alignment padding leaked into the scalar: {raw!r}"

    # The same, without relying on the allocator: a source array whose padding
    # is 0xAA must not carry those bytes into the Scalar.
    dirty = np.frombuffer(bytearray(b"\xaa" * udt.np_type.itemsize), dtype=udt.np_type)
    dirty["pad_a"] = 3
    dirty["pad_b"] = 4.0
    raw = Scalar.from_value(dirty, dtype=udt).value.tobytes()
    assert raw[1:8] == bytes(7), f"a value's own padding leaked into the scalar: {raw!r}"
    assert raw == Scalar.from_value((3, 4.0), dtype=udt).value.tobytes()


def test_udt_scalar_nested_array_roundtrip():
    """A UDT declared as an array of arrays reads back at full extent.

    numpy keeps subarray dtypes layered, so a 6-long array of 5-long FP64
    arrays reports ``subdtype`` as a 40-byte inner dtype with shape ``(6,)``.
    Registration flattens it to ``FP64[6, 5]``. Regression: reading it back
    raised numpy's ValueError about a subarray dtype.
    """
    inner = np.dtype((np.float64, (5,)))
    udt = dtypes.register_anonymous(np.dtype((inner, (6,))), "_NestedArrayUdt")
    assert udt.np_type == np.dtype((np.float64, (6, 5)))

    val = np.arange(30, dtype=np.float64).reshape(6, 5)
    got = Scalar.from_value(val, dtype=udt).value
    # Check the values too: a wrong flattening can give the right shape with the
    # values in transposed order.
    assert got.shape == (6, 5)
    np.testing.assert_array_equal(got, val)


def test_udt_nat_duration_in_another_unit_stays_nat():
    """A NaT duration stored into a duration of another unit is NaT, not a number.

    numpy before 2.3 converts a NaT ``timedelta64`` scalar into another unit as
    the integer it is stored as: NaT ms becomes 9223372036854774 s, and NaT
    minutes 0 s. An array of durations converts correctly.
    """
    seconds = dtypes.register_anonymous(np.dtype("m8[s]"), "_NatSeconds")
    rec = dtypes.register_anonymous(np.dtype([("nat_d", "m8[s]"), ("nat_n", np.int8)]), "_NatRec")
    days = dtypes.register_anonymous(np.dtype([("nat_t", "M8[D]"), ("nat_n", np.int8)]))
    nested = dtypes.register_anonymous(
        np.dtype([("nat_o", [("nat_d", "m8[s]")]), ("nat_n", np.int8)]), "_NatNested"
    )
    # Numba cannot type an array of durations, so one registers only without Numba.
    pair = pairs = None
    if not gb.core._has_numba:
        pair = dtypes.register_anonymous(np.dtype(("m8[s]", 2)))
        pairs = dtypes.register_anonymous(np.dtype([("nat_p", "m8[s]", 2), ("nat_n", np.int8)]))
    for unit in ["ns", "ms", "m", "D"]:
        nat = np.timedelta64("NaT", unit)
        assert np.isnat(Scalar.from_value(nat, seconds).value)
        s = Scalar(seconds)
        s.value = nat
        assert np.isnat(s.value)
        v = Vector(seconds, size=2)
        v[0] = nat
        assert np.isnat(v[0].new().value)
        v[:] = nat
        assert np.isnat(v.to_coo()[1]).all()
        r = Vector(rec, size=2)
        r[0] = (nat, 1)
        r[1] = {"nat_d": nat, "nat_n": 1}
        assert np.isnat(r.to_coo()[1]["nat_d"]).all()
        # Off SuiteSparse, ``build`` uses ``binary.any`` as its ``dup_op``, which a
        # UDT gets only by compiling it with Numba.
        if suitesparse or gb.core._supports_udfs:
            v = Vector.from_coo([0, 1], [nat, nat], dtype=seconds)
            assert np.isnat(v.to_coo()[1]).all()
            r = Vector.from_coo([0, 1], [(nat, 1), (nat, 2)], dtype=rec)
            assert np.isnat(r.to_coo()[1]["nat_d"]).all()
        assert np.isnat(Scalar.from_value(((nat,), 1), nested).value["nat_o"]["nat_d"])
        if pair is not None:
            got = Scalar.from_value([nat, np.timedelta64(5000, "ms")], pair).value
            assert np.isnat(got[0])
            assert got[1] == np.timedelta64(5, "s")
            got = Scalar.from_value(([nat, np.timedelta64(5000, "ms")], 1), pairs).value
            assert np.isnat(got["nat_p"][0])
            assert got["nat_p"][1] == np.timedelta64(5, "s")
        r = Vector(days, size=1)
        r[0] = (np.datetime64("NaT", unit), 1)
        assert np.isnat(r[0].new().value["nat_t"])
    # Only NaT changes how it converts; a value converts as numpy converts it.
    assert Scalar.from_value(np.timedelta64(5000, "ms"), seconds).value == np.timedelta64(5, "s")
    assert Scalar.from_value(np.timedelta64(2, "m"), seconds).value == np.timedelta64(120, "s")


def test_nvals(s):
    assert s.nvals == 1
    s.clear()
    assert s.nvals == 0


def test_nvals_raises_the_graphblas_error():
    # nvals of a Scalar with no GraphBLAS object raises the NullPointer that _nvals raises.
    # No call leaves a Scalar in that state, as ss.export(give_ownership=True) leaves a
    # Matrix or Vector, so the test sets the handle to NULL itself. Regression: the error
    # was an EmptyObject about an internal C scalar.
    s = Scalar.from_value(1.5, is_cscalar=False)  # pragma: is_grbscalar
    gb_obj = s.gb_obj[0]
    s.gb_obj[0] = gb.core.NULL
    try:
        with pytest.raises(NullPointer) as expected:
            s._nvals
        with pytest.raises(NullPointer) as got:
            s.nvals
        assert str(got.value) == str(expected.value)
    finally:
        s.gb_obj[0] = gb_obj
    assert s.value == 1.5


def test_unsupported_ops(s):
    with pytest.raises(AttributeError):
        s.S
    with pytest.raises(AttributeError):
        s.V
    with pytest.raises(AttributeError):
        s.T
    with pytest.raises(TypeError, match="is not subscriptable"):
        s[0]
    with pytest.raises(TypeError, match="does not support"):
        s[0] = 0
    with pytest.raises(TypeError, match="doesn't support|does not support"):
        del s[0]


def test_is_empty(s):
    with pytest.raises(AttributeError, match="can't set attribute|object has no setter"):
        s.is_empty = True


def test_update(s):
    s << 1
    assert s == 1
    s << Scalar.from_value(2)
    assert s == 2
    s << Scalar.from_value(3)
    assert s == 3
    if s._is_cscalar:
        with pytest.raises(TypeError, match="an integer is required|expected integer"):
            s << Scalar.from_value(4.4)
    else:
        s << Scalar.from_value(4.4)
        assert s == 4
    s() << 5
    assert s == 5
    # with pytest.raises(TypeError, match="is not supported"):
    s(accum=binary.plus) << 6  # Now okay
    assert s == 11
    with pytest.raises(TypeError, match="Mask not allowed for Scalars"):
        s(s)
    with pytest.raises(TypeError, match="input_mask not allowed for Scalars"):
        s(input_mask=s)
    with pytest.raises(TypeError, match="'replace' argument may not be True for Scalar"):
        s(replace=True)
    with pytest.raises(TypeError, match="'replace' argument may not be True for Scalar"):
        s(replace)


def test_not_hashable(s):
    with pytest.raises(TypeError, match="unhashable type"):
        _ = {s}
    with pytest.raises(TypeError, match="unhashable type"):
        hash(s)


def test_pickle(s):
    blob = pickle.dumps(s)
    s2 = pickle.loads(blob)
    assert s.isequal(s2, check_dtype=True)
    assert s.name == s2.name


def test_weakref(s):
    d = weakref.WeakValueDictionary()
    d["s"] = s
    assert d["s"] is s


def test_scalar_to_numpy(s):
    for a, b in [
        (np.array(s), np.array(5, dtype=np.int64)),
        (np.array(s, dtype=float), np.array(5.0)),
        (np.array([s]), np.array([5], dtype=np.int64)),
        (np.array([s], dtype=float), np.array([5.0])),
        (np.array([s, s]), np.array([5, 5], dtype=np.int64)),
        (np.array([s, s], dtype=float), np.array([5.0, 5.0])),
    ]:
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype, (a, b)
        assert a.shape == b.shape


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "FP32", "FP64", "FC64"])
@pytest.mark.parametrize("is_cscalar", [False, True])
def test_empty_scalar_to_numpy_raises(dtype, is_cscalar):
    """An empty Scalar has no value for a numpy array, except as ``None`` in an object array.

    ``np.array(None, dtype)`` would make NaN of a float and False of a bool, which a stored
    NaN or False also gives, so ``np.asarray`` and numpy functions raise as ``float(s)`` does.
    """
    if dtype == "FC64" and not dtypes._supports_complex:
        pytest.skip("no complex types on this backend")
    s = Scalar(dtype, is_cscalar=is_cscalar)
    with pytest.raises(TypeError, match="empty Scalar"):
        np.asarray(s)
    with pytest.raises(TypeError, match="empty Scalar"):
        np.asarray(s, dtype=float)
    with pytest.raises(TypeError, match="empty Scalar"):
        np.add(s, 1)
    assert np.asarray(s, dtype=object).item() is None
    assert not s  # documented: an empty Scalar is falsy
    s.value = 0
    assert np.asarray(s).item() == 0
    assert np.asarray(s).dtype == s.dtype.np_type


@pytest.mark.parametrize("is_cscalar", [False, True])
def test_empty_udt_scalar_to_numpy_raises(is_cscalar):
    """An empty Scalar of an array or record UDT raises too; an array UDT gave NaNs."""
    for np_type in [np.dtype((np.float64, (2,))), np.dtype([("empty_np_x", np.int64)])]:
        s = Scalar(dtypes.register_anonymous(np_type), is_cscalar=is_cscalar)
        with pytest.raises(TypeError, match="empty Scalar"):
            np.asarray(s)
        assert np.asarray(s, dtype=object).item() is None


@pytest.mark.parametrize("dtype", ["BOOL", "INT64", "FP64", "array UDT", "record UDT"])
@pytest.mark.parametrize("is_cscalar", [False, True])
def test_from_scalar_of_an_empty_scalar_is_empty(dtype, is_cscalar):
    """from_scalar of an empty Scalar is an empty object on every backend and type.

    Fails if suitesparse's fast path, which converts the value with numpy, takes it, or
    if an empty C scalar of a UDT is assigned (it filled the object with zeros).
    """
    if dtype == "array UDT":
        dtype = dtypes.register_anonymous(np.dtype((np.float64, (2,))))
    elif dtype == "record UDT":
        dtype = dtypes.register_anonymous(np.dtype([("from_scalar_x", np.int64)]))
    v = Vector.from_scalar(Scalar(dtype, is_cscalar=is_cscalar), 3)
    assert v.dtype == dtype
    assert v.size == 3
    assert v.nvals == 0
    A = Matrix.from_scalar(Scalar(dtype, is_cscalar=is_cscalar), 2, 3)
    assert A.shape == (2, 3)
    assert A.nvals == 0


def test_uint64_top_half_from_value():
    """An int from 2**63 to 2**64 - 1 goes into a UINT64 GrB_Scalar, Vector or Matrix.

    Regression: a Python int was typed INT64 by itself, so it raised OverflowError.
    """
    for value in [2**63, 2**64 - 1]:
        for is_cscalar in [False, True]:
            s = Scalar.from_value(value, dtype=dtypes.UINT64, is_cscalar=is_cscalar)
            assert s.value == value
            assert s == value
        v = Vector(dtypes.UINT64, size=3)
        v[0] = value
        v[1:] = value
        assert v.to_coo()[1].tolist() == [value] * 3
        v << value
        assert v.to_coo()[1].tolist() == [value] * 3
        A = Matrix(dtypes.UINT64, nrows=2, ncols=2)
        A[0, 1] = value
        A[1, :] = value
        assert A.to_coo()[2].tolist() == [value] * 3
        f = Vector(dtypes.FP64, size=1)
        f[0] = value
        assert f[0].new().value == float(value)
    with pytest.raises(OverflowError):
        Scalar.from_value(2**63, dtype=dtypes.INT8, is_cscalar=False)
    i64 = Vector(dtypes.INT64, size=1)
    with pytest.raises(OverflowError):
        i64[0] = 2**63  # not wrapped
    u64 = Vector(dtypes.UINT64, size=1)
    with pytest.raises(OverflowError):
        u64[0] = 2**64


def test_eq_types_a_literal_as_binary_eq_does():
    """``==`` on a Scalar compares as ``binary.eq`` does, as on a Vector, and returns a bool."""
    assert Scalar.from_value(0.1, dtype=dtypes.FP32) == 0.1  # in FP32, as numpy 2 compares it
    assert Scalar.from_value(1, dtype=dtypes.INT8) != 300  # exact, as a comparison
    assert Scalar.from_value(1, dtype=dtypes.INT8) == Scalar.from_value(1.0)
    not_a_number = float("nan")
    assert Scalar.from_value(not_a_number) != not_a_number
    assert not (Scalar.from_value(not_a_number) == not_a_number)  # noqa: SIM201
    empty = Scalar(dtypes.INT64)
    assert empty == Scalar(dtypes.FP64)
    assert empty == None  # noqa: E711
    assert empty != 0
    # A value that is not a literal names the operator used, not Scalar.ewise_mult.
    s = Scalar.from_value(1, dtype=dtypes.INT8)
    with pytest.raises(TypeError, match=r"argument `other` in Scalar\.__eq__\(\.\.\.\)"):
        s == [1]  # noqa: B015
    with pytest.raises(TypeError, match=r"argument `other` in Scalar\.__ne__\(\.\.\.\)"):
        s != object()  # noqa: B015
    # A dict is not an element of an array UDT (AttributeError from reading its fields)
    a = Scalar.from_value([1, 2, 3], dtypes.register_anonymous(np.dtype((np.int8, 3))))
    match = r"Scalar\.__eq__" if gb.core._supports_udfs else None
    with pytest.raises(TypeError, match=match):
        a == {}  # noqa: B015


@autocompute
def test_neg():
    for dtype in sorted(
        (
            dtype
            for attr, dtype in vars(dtypes).items()
            if isinstance(dtype, dtypes.DataType) and attr != "_INDEX"
        ),
        key=lambda x: x.name,
        reverse=random.choice([False, True]),  # used to segfault when False
    ):
        s = Scalar.from_value(1, dtype=dtype)
        empty = Scalar(dtype)
        if dtype._is_udt:
            # ainv works on UDTs with numeric record/array fields; skip UDTs
            # where the negation result is hard to validate generically
            continue
        # A numpy int casts as GraphBLAS casts it, wrapping into an unsigned type; a
        # Python int must fit the dtype
        minus_s = Scalar.from_value(np.int64(-1), dtype, is_cscalar=False)  # pragma: is_grbscalar
        assert s == -minus_s
        assert (-s).value == minus_s.value
        assert empty == -empty
        assert compute((-empty).value) is None


@autocompute
def test_invert():
    empty = Scalar(bool)
    assert empty == ~empty
    assert compute((~empty).value) is None
    not_s = Scalar.from_value(0, dtype=bool)
    s = Scalar.from_value(1, dtype=bool)
    assert ~s == not_s
    assert (~s).value == not_s.value
    compare = s.value == not_s.value
    assert not compare
    assert s.value != not_s.value
    bad = Scalar(int)
    with pytest.raises(TypeError, match="The invert operator"):
        ~bad


def test_wait(s):
    s.wait()
    s.wait("materialize")
    s.wait("complete")
    with pytest.raises(ValueError, match="`how` argument must be"):
        s.wait("badmode")


@autocompute
def test_expr_is_like_scalar(s):
    v = Vector.from_coo([1], [2])
    t = s.dup(bool)
    attrs = {attr for attr, val in inspect.getmembers(s)}
    expr_attrs = {attr for attr, val in inspect.getmembers(v.inner(v))}
    infix_attrs = {attr for attr, val in inspect.getmembers(v @ v)}
    scalar_infix_attrs = {attr for attr, val in inspect.getmembers(t & t)}
    # Should we make any of these raise informative errors?
    expected = {
        "__call__",
        "__del__",
        "__getattr__",
        "__imatmul__",
        "__lshift__",
        "_carg",
        "_deserialize",
        "_expr_name",
        "_expr_name_html",
        "_from_obj",
        "_name_counter",
        "_update",
        "clear",
        "from_value",
        "update",
    }
    if s.is_cscalar:
        expected.add("_empty")
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union"}
    if not hasattr(Scalar, "__del__"):
        expected.remove("__del__")  # the accelerator frees in C
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Scalar.  You may need to "
        "add an entry to `scalar` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    assert attrs - infix_attrs - ignore == expected
    assert attrs - scalar_infix_attrs - ignore == expected
    # Make sure signatures actually match. `expr.dup` has `**opts`
    skip = {"__init__", "__repr__", "_repr_html_", "dup"}
    for expr in [v.inner(v), v @ v, t & t]:
        print(type(expr).__name__)
        for attr, val in inspect.getmembers(expr):
            if attr in skip or not isinstance(val, types.MethodType) or not hasattr(s, attr):
                continue
            val2 = getattr(s, attr)
            assert inspect.signature(val) == inspect.signature(val2), attr
            assert val.__doc__ == val2.__doc__


@autocompute
def test_index_expr_is_like_scalar(s):
    v = Vector.from_coo([1], [2])
    attrs = {attr for attr, val in inspect.getmembers(s)}
    expr_attrs = {attr for attr, val in inspect.getmembers(v[0])}
    # Should we make any of these raise informative errors?
    expected = {
        "__del__",
        "__getattr__",
        "__imatmul__",
        "_carg",
        "_deserialize",
        "_expr_name",
        "_expr_name_html",
        "_from_obj",
        "_name_counter",
        "_update",
        "clear",
        "from_value",
    }
    if s.is_cscalar:
        expected.add("_empty")
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union"}
    if not hasattr(Scalar, "__del__"):
        expected.remove("__del__")  # the accelerator frees in C
    expected -= expr_attrs & {"__getattr__"}  # the accelerator makes attributes with it
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Scalar.  You may need to "
        "add an entry to `scalar` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    # Make sure signatures actually match. `update` has different docstring.
    skip = {"__call__", "__init__", "__repr__", "_repr_html_", "update", "dup"}
    for attr, val in inspect.getmembers(v[0]):
        if attr in skip or not isinstance(val, types.MethodType) or not hasattr(s, attr):
            continue
        val2 = getattr(s, attr)
        assert inspect.signature(val) == inspect.signature(val2), attr
        assert val.__doc__ == val2.__doc__


@autocompute
def test_dup_expr(s):
    v = Vector.from_coo([1], [2])
    result = (s + s).dup()
    assert result.isequal(2 * s)
    result = (s + s).dup(is_cscalar=not s._is_cscalar)
    assert result.isequal(2 * s)
    assert result._is_cscalar != s._is_cscalar
    result = (s + s).dup(dtype=float)
    assert result.isequal(10.0, check_dtype=True)
    result = (s + s).dup(clear=True)
    assert result.isequal(s.dup(clear=True))
    b = s.dup(bool)
    result = (b | b).dup()
    assert result.isequal(b, check_dtype=True)
    result = (b | b).dup(clear=True)
    assert result.isequal(b.dup(clear=True), check_dtype=True)
    result = (b | b).dup(float)
    assert result.isequal(b.dup(float), check_dtype=True)
    result = (v @ v).dup()
    assert result.isequal(4)
    result = v[1].dup()
    assert result.isequal(2, check_dtype=True)
    result = v[1].dup(float)
    assert result.isequal(2.0, check_dtype=True)
    result = v[1].dup(clear=True)
    assert result.isequal(v[0])


def test_ndim(s):
    assert s.ndim == 0
    v = Vector.from_coo([1], [2])
    assert v.inner(v).ndim == 0
    assert (v @ v).ndim == 0


@pytest.mark.skipif("not dtypes._supports_complex")
# @pytest.mark.parametrize("dtype", ["FC32", "FC64"])  # This segfaults
@pytest.mark.parametrize("dtype", ["FC64", "FC32"])
def test_scalar_complex(dtype):
    s = Scalar(dtype)
    assert s.is_empty
    s.value = 1
    assert s == 1
    assert s.value == 1
    s.value = 2j  # segfault here!!!
    assert s == 2j
    assert s.value == 2j
    s << 3
    assert s == 3
    assert s.value == 3
    s << 4j
    assert s == 4j
    assert s.value == 4j
    s << 5 + 6j
    assert s == 5 + 6j
    assert s.value == 5 + 6j
    s.value = 7 + 8j
    assert s == 7 + 8j
    assert s.value == 7 + 8j
    s = Scalar.from_value(1j, dtype)
    assert s.dtype == dtype
    assert s == 1j
    assert s.value == 1j
    s = Scalar.from_value(2 + 3j, dtype)
    assert s.dtype == dtype
    assert s == 2 + 3j
    assert s.value == 2 + 3j


@autocompute
def test_scalar_expr(s):
    v = Vector.from_coo([1], [2])
    expr = v.inner(v)
    t = expr._new_scalar(s.dtype)
    assert t.is_cscalar is s.is_cscalar
    assert (v @ v).is_cscalar is s.is_cscalar
    assert (v @ v).is_grbscalar is s.is_grbscalar
    assert (v @ v).new(is_cscalar=True).is_cscalar is True
    assert (v @ v).new(is_cscalar=False).is_cscalar is False  # pragma: is_grbscalar
    assert v[1].new(is_cscalar=True).is_cscalar is True
    assert v[1].new(is_cscalar=False).is_cscalar is False  # pragma: is_grbscalar
    expr = v.reduce()
    assert expr == 2  # Autocompute and cache value
    assert expr.new().is_cscalar is False  # b/c default reduce is to allow empty
    assert expr == 2  # Autocompute and cache value
    assert expr.new(is_cscalar=True).is_cscalar is True  # We should respect keyword


def test_sizeof(s):
    if (suitesparse or s._is_cscalar) and not pypy:
        assert 1 < sys.getsizeof(s) < 1000
    else:
        with pytest.raises(TypeError):  # flakey coverage (why?!)
            sys.getsizeof(s)


def test_ewise_union(s):
    t = Scalar(int)
    result = s.ewise_union(t, binary.plus, 10, 20).new()
    assert result == 25
    with pytest.raises(EmptyObject):
        s.ewise_union(t, binary.plus, 10, t).new()
    result = s.ewise_union(s, monoid.plus, 10, 20).new()
    assert result == 10
    result = t.ewise_union(t, binary.plus, 10, 20).new()
    assert result.is_empty
    with pytest.raises(EmptyObject):
        t.ewise_union(t, binary.plus, t, t).new()
    v = Vector(int, 2)
    with pytest.raises(TypeError, match="Literal scalars also"):
        s.ewise_union(v, binary.plus, 10, 20)
    with pytest.raises(TypeError, match="Literal scalars also"):
        s.ewise_union(t, binary.plus, v, 20)
    with pytest.raises(TypeError, match="Literal scalars also"):
        s.ewise_union(t, binary.plus, 10, v)


def test_select_row_compares_its_index_with_the_bound_given(s):
    # A Scalar's only index is 0. The bound is the number given, made a whole number, and
    # not the comparison's thunk, which is typed to match the value (300 as INT8 is
    # infinity); see _index_bound. Regression: s > -0.5 dropped index 0, and s < 1 raised
    # AttributeError.
    assert select.row(s > -0.5).new() == s
    assert select.row(s < 0.5).new() == s
    assert select.row(s < 1).new() == s
    assert select.row(s >= 0.5).new().is_empty
    s8 = Scalar.from_value(1, dtype=dtypes.INT8)
    assert select.row(s8 < 300).new() == s8
    assert select.row(s8 > 299).new().is_empty


def test_ewise_mult_add(s):
    assert s.ewise_add(s).new() == 10
    assert s.ewise_mult(s).new() == 25
    v = Vector(int, 2)
    with pytest.raises(TypeError, match="Literal scalars also"):
        s.ewise_add(v)
    with pytest.raises(TypeError, match="Literal scalars also"):
        s.ewise_mult(v)
    # A literal is typed by the op, so a string that names no BinaryOp raises the op's error.
    with pytest.raises(ValueError, match="Unknown binary string: 'plus_times'"):
        s.ewise_mult(1, "plus_times")


def test_select(s):
    assert select.value(s < 10).new() == s
    assert select.value(s > 10).new().is_empty
    assert select.valueeq(s, 5).new() == s
    assert select.valuene(5, s).new().is_empty
    with pytest.raises(TypeError):
        select.value(s | s)
    # The thunk of an apply stays a Scalar
    assert select.value(s.apply(binary.lt, right=10)).new() == s
    assert gb.indexunary.value(s < 10).new().value is True
    assert gb.indexunary.row(s >= 1).new().value is False


@pytest.mark.skipif("not suitesparse")
def test_ss_concat(s):
    empty = Scalar(int)
    v = gb.ss.concat([s, s, empty])
    expected = Vector.from_coo([0, 1], 5, size=3)
    assert v.isequal(expected)
    A = gb.ss.concat([[s, s, empty]])
    expected = Matrix.from_coo([0, 0], [0, 1], 5, nrows=1, ncols=3)
    assert A.isequal(expected)
    A = gb.ss.concat([[s], [s], [empty]])
    expected = Matrix.from_coo([0, 1], [0, 0], 5, nrows=3, ncols=1)
    assert A.isequal(expected)


def test_record_from_dict():
    s = Scalar.from_value(
        {"x": 1, "y": {"a": 2, "b": 3}}, dtype={"x": int, "y": {"a": int, "b": int}}
    )
    assert s == (1, (2, 3))


@pytest.mark.skipif("not gb.core._has_numba")
def test_udt_eq_without_numba_matches_binary_eq(monkeypatch):
    """Without Numba, ``==`` on a UDT Scalar compares in numpy, as ``binary.eq`` would.

    ``binary.eq`` on a UDT needs Numba, but ``==`` on a Scalar works without it.
    The test compares each case with and without Numba.
    """
    rec = dtypes.register_anonymous(np.dtype([("x", np.int64), ("y", np.float64)], align=True))
    arr = dtypes.register_anonymous(np.dtype((np.int8, (3,))))
    f32 = dtypes.register_anonymous(np.dtype((np.float32, (2,))))
    r = Scalar.from_value((1, 2.5), rec)
    a = Scalar.from_value([1, 1, 1], arr)
    f = Scalar.from_value([0.1, 0.1], f32)
    text = dtypes.register_anonymous(np.dtype("S6"))
    t = Scalar.from_value(b"ab", text)
    cases = [
        (r, (1, 2.5)),
        (r, (1, 2)),
        (r, {"x": 1, "y": 2.5}),
        (a, 1),
        (a, [1, 1, 1]),
        (a, [1]),
        (a, [1, 2, 1]),
        (a, 0.5),
        (a, 300),
        (a, 2**63),
        (a, Scalar.from_value([1, 1, 1], arr)),
        (f, 0.1),
        (f, np.float64(0.1)),
        (t, b"ab"),
        (t, b"cd"),
        (t, Scalar.from_value(b"ab", text)),
        (t, Scalar.from_value(b"ab", dtypes.register_anonymous(np.dtype("S7")))),
        (t, b"abcdefgh"),
    ]
    # UDTs that binary.eq does not pair raise its KeyError both ways.
    other_names = dtypes.register_anonymous(
        np.dtype([("p", np.int64), ("q", np.float64)], align=True)
    )
    arr2 = dtypes.register_anonymous(np.dtype((np.int8, (2,))))
    unpaired = [
        (r, Scalar.from_value((1, 2.5), other_names)),
        (a, Scalar.from_value([1, 1], arr2)),
        (r, a),
        (t, Scalar.from_value("ab", dtypes.register_anonymous(np.dtype("U7")))),
        (t, 1),
        # A number for a bytes field does not compare.
        (Scalar.from_value((b"ab", 1), np.dtype([("tx", "S2"), ("tn", np.int8)])), (1, 1)),
    ]

    def compare_all():
        for s, other in unpaired:
            with pytest.raises(KeyError, match="does not work with"):
                s == other  # noqa: B015
        return [(s == other, s != other) for s, other in cases]

    with_numba = compare_all()
    monkeypatch.setattr(gb.core.scalar, "_has_numba", False)
    without_numba = compare_all()
    assert without_numba == with_numba
    assert with_numba[:3] == [(True, False), (False, True), (True, False)]


def test_get(s):
    assert s.get() == 5
    assert s.get("mittens") == 5
    assert isinstance(compute(s.get()), int)
    s.clear()
    assert compute(s.get()) is None
    assert s.get("mittens") == "mittens"


@autocompute
def test_index_expr_value_fast_path():
    """``v[i].value`` and ``float(v[i])`` read the element with one extract (see automethods).

    The result matches ``get()`` and ``.new().value``. A UDT, or a running
    Recorder, takes the full path.
    """
    v = Vector.from_coo([0, 2, 5], [1.5, 2.5, 3.5], size=10)
    assert v[2].value == 2.5
    assert type(v[2].value) is float
    assert float(v[2]) == 2.5
    assert int(v[2]) == 2  # Scalar.__int__ truncates
    assert v[2].is_empty is False
    assert v[4].value is None  # miss
    assert v[4].is_empty is True
    with pytest.raises(TypeError):
        float(v[4])  # float(None)
    assert v[2].value == v[2].new().value == v.get(2)

    A = Matrix.from_coo([0, 1, 4], [1, 2, 6], [1.5, 2.5, 3.5], nrows=5, ncols=7)
    assert A[1, 2].value == 2.5
    assert A.T[2, 1].value == 2.5
    assert A[0, 0].value is None

    # UDT reads defer to `.new()` (numpy conversion in Scalar.value)
    udt = dtypes.register_anonymous(
        np.dtype([("sx", np.int64), ("sy", np.float64)]), "_ScalarValueFastUdt"
    )
    u = Vector(udt, 3)
    u[1] = (7, 2.5)
    assert u[1].value["sx"] == 7
    assert u[0].value is None

    # A running Recorder records the extract (the full path)
    from graphblas.core.recorder import Recorder

    v2 = Vector.from_coo([0], [1.5], size=4)
    with Recorder() as rec:
        assert v2[0].value == 1.5
    assert "extractElement" in "".join(rec.data)


def test_index_expr_value_autocompute_false():
    """``v[i].value`` needs autocompute; ``.new()`` works without it."""
    v = Vector.from_coo([0, 2, 5], [1.5, 2.5, 3.5], size=10)
    with gb.config.set(autocompute=False):
        with pytest.raises(TypeError):
            v[2].value
        with pytest.raises(TypeError):
            float(v[2])
        assert v[2].new().value == 2.5


def test_ss_descriptors(s):
    v = Vector.from_coo([0, 2], [10, 20])
    if suitesparse:
        with pytest.raises(ValueError, match="escriptor"):
            v[0].new(bad_opt=True)
        assert v[0].new(nthreads=4) == 10  # okay: nthreads applies to extractElement
        with pytest.raises(ValueError, match="escriptor"):
            v.dup(bad_opt=True)
        v.dup(nthreads=4)
        with pytest.raises(ValueError, match="escriptor"):
            s(bad_opt=True) << 1
        s(nthreads=4) << 1  # ignored, but okay
        with pytest.raises(ValueError, match="escriptor"):
            s(bad_opt=True) << s
        s(nthreads=4) << s  # ignored, but okay
    else:
        with pytest.raises(ValueError, match="escriptor"):
            v[0].new(nthreads=4)
        with pytest.raises(ValueError, match="escriptor"):
            s(nthreads=4) << 1


@autocompute
def test_scalar_operators(s):
    assert -s == -5
    assert s + 1 == 6
    assert 1 + s == 6
    assert s - 1 == 4
    assert 1 - s == -4
    assert s * 2 == 10
    assert 2 * s == 10
    assert s * s == 25
    assert s**2 == 25
    assert unary.cos(0) == 1
    assert binary.plus(s | 2) == 7
    assert binary.plus(s, 2) == 7
    assert binary.plus(5, 2) == 7
    assert binary.plus(2, s) == 7
    assert (-s).apply(unary.abs) == 5
    with pytest.raises(TypeError):
        unary.sin(object())
    with pytest.raises(TypeError):
        binary.plus(object(), object())


@autocompute
def test_scalar_operators_literal_on_the_left():
    # `3 ** s` is pow(3, s), as `binary.pow(3, s)` is, with no reflected op: numpy.mod has
    # none, rpow is a Numba function, and none takes a UDT
    s = Scalar.from_value(5, dtype=dtypes.INT8)
    assert 2 - s == -3
    assert 2**s == 32
    result = (3**s).new()
    assert result.dtype == dtypes.INT8
    assert result.value == 127  # GraphBLAS's pow saturates
    t = Scalar.from_value(True)
    result = (False**t).new()
    assert result.dtype == dtypes.BOOL
    assert result.value is False
    if gb.core._supports_udfs:
        assert 7 % s == 2


@pytest.mark.skipif("not gb.core._supports_udfs")
def test_scalar_operators_literal_on_the_left_udt():
    udt = dtypes.register_anonymous(np.dtype((np.int8, (2,))), "_LeftLiteralI8")
    u = Scalar.from_value([5, 7], udt)
    for result, expected in [
        (1 - u, [-4, -6]),
        ((1, 2) - u, [-4, -5]),
        (1 // u, [0, 0]),
        (10 / u, [2.0, 10 / 7]),
    ]:
        result = result.new()
        np.testing.assert_array_equal(result.value, expected)
    assert (1 - u).new().dtype == udt
    assert (10 / u).new().dtype.np_type == np.dtype((np.float64, (2,)))
    # An op typed for its two sides takes a literal on the left in its left type
    rec = dtypes.register_anonymous(np.dtype([("ll_a", "f8"), ("ll_b", "f8")]), "_LeftLiteralRec")
    add_a = gb.core.operator.BinaryOp.register_anonymous(
        lambda x, y: x + y.ll_a, "_left_literal_add_a", is_udt=True
    )
    s = Scalar.from_value((3.0, 4.0), rec)
    assert add_a[dtypes.INT64, rec](2 & s).new().value == 5.0


def test_value_reads_the_same_with_and_without_a_recorder():
    # Without a Recorder, ``value`` asks GraphBLAS once instead of asking ``nvals`` first
    udt = dtypes.lookup_dtype(np.dtype([("x", np.int64), ("y", np.float32)], align=True))
    array_udt = dtypes.lookup_dtype(np.dtype((np.int16, (3,))))
    values = [
        (True, bool),
        (-3, "INT8"),
        (2**64 - 1, "UINT64"),
        (0.5, "FP32"),
        (2.5, float),
        ((1, 2.5), udt),
        ([1, 2, 3], array_udt),
    ]
    if dtypes._supports_complex:
        values += [(1 + 2j, "FC32"), (1 - 2j, "FC64")]
    for (value, dtype), is_cscalar in itertools.product(values, [False, True]):
        s = Scalar.from_value(value, dtype, is_cscalar=is_cscalar)
        empty = Scalar(dtype, is_cscalar=is_cscalar)
        results = [(s.value, s.get(7), s.nvals, s.is_empty)]
        assert (empty.value, empty.get(7), empty.nvals, empty.is_empty) == (None, 7, 0, True)
        with gb.Recorder():
            results.append((s.value, s.get(7), s.nvals, s.is_empty))
            assert (empty.value, empty.get(7), empty.nvals, empty.is_empty) == (None, 7, 0, True)
        for got, got_by_get, nvals, is_empty in results:
            assert type(got) is type(results[0][0])
            assert np.array_equal(got, results[0][0])
            assert np.array_equal(got, got_by_get)
            assert (nvals, is_empty) == (1, False)
        assert s.isequal(value)

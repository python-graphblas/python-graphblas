"""graphblas.array_api element-wise functions against numpy, position by position.

The helpers here (``make``, ``assert_array_equal``, ``inputs``) are shared by the other
``test_array_api_*`` modules.
"""

import math
import operator
import warnings
import zlib

import numpy as np
import pytest

import graphblas as gb
import graphblas.array_api as xp
from graphblas import backend
from graphblas.array_api import _utils
from graphblas.core.tensor import _has_container as tensor_has_container

if backend != "suitesparse":
    pytest.skip("graphblas.array_api needs the suitesparse backend", allow_module_level=True)
if not tensor_has_container():
    pytest.skip("graphblas.array_api needs SuiteSparse:GraphBLAS 10", allow_module_level=True)


DTYPES = [
    np.dtype(name)
    for name in (
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float32",
        "float64",
        "complex64",
        "complex128",
    )
]
FLOAT_SPECIALS = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1.0, -1.0, 0.5, -2.5, 3.0, 1e30]


def random_values(rng, dtype, shape):
    """Random dense values of ``dtype``, mixed with the special values of its kind (integer
    extremes; NaN, infinities and signed zeros).
    """
    if dtype.kind == "b":
        return rng.random(shape) < 0.5
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        vals = rng.integers(-4 if dtype.kind == "i" else 0, 5, shape).astype(dtype)
        edge = rng.random(shape) < 0.1
        extremes = np.where(rng.random(shape) < 0.5, np.array(info.min, dtype), info.max)
        return np.where(edge, extremes, vals)
    real = rng.choice(np.array(FLOAT_SPECIALS), size=shape)
    real = np.where(rng.random(shape) < 0.5, real, np.round(rng.normal(size=shape) * 3, 2))
    if dtype.kind == "c":
        imag = rng.choice(np.array(FLOAT_SPECIALS), size=shape)
        imag = np.where(rng.random(shape) < 0.6, 0.0, imag)
        out = np.empty(shape, dtype)
        with np.errstate(all="ignore"):
            out.real = real
            out.imag = imag
        return out
    with np.errstate(all="ignore"):
        return real.astype(dtype)


def fills_for(dtype):
    if dtype.kind == "b":
        return [False, True]
    if dtype.kind in "iu":
        return [0, 3]
    if dtype.kind == "c":
        return [0, complex(1.5, -2), complex(np.nan, 0)]
    return [0.0, -0.0, 2.5, np.nan, -np.inf]


def same_value(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "c":
        return same_value(a.real, b.real) and same_value(a.imag, b.imag)
    if a.dtype.kind == "f":
        if np.isnan(a) or np.isnan(b):
            return bool(np.isnan(a) and np.isnan(b))
        return bool(a == b and np.signbit(a) == np.signbit(b))
    return bool(np.equal(a, b))


def make(dense, fill, rng=None, *, explicit=0.3):
    """An Array whose value is ``dense`` at every position: the positions that differ from
    ``fill`` are stored, and (with ``rng``) some that equal it are stored too.
    """
    dense = np.asarray(dense)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        fill = np.asarray(fill).astype(dense.dtype)[()]
    if dense.ndim == 0:
        return xp.asarray(dense)
    flat = dense.reshape(-1)
    keep = np.array([not same_value(v, fill) for v in flat], dtype=bool)
    if rng is not None:
        keep |= rng.random(flat.size) < explicit
    idx = np.nonzero(keep.reshape(dense.shape))
    out = xp.from_coo(idx, dense[idx], dense.shape, fill_value=fill, dtype=dense.dtype)
    assert_array_equal(out, dense)
    return out


def check_invariants(x):
    assert isinstance(x, xp.Array)
    assert np.asarray(x.fill_value).dtype == x.dtype
    T = x._T()
    assert T.shape == x.shape
    assert np.dtype(T.dtype.np_type) == x.dtype
    if x.ndim == 0:
        assert T.nvals == 0
    T._check_invariants()


def assert_array_equal(x, expected, *, zero_signs=True):
    """``x`` equals ``expected`` exactly (dtype, shape, NaN, signed zeros), except for the
    sign of a zero at a position ``x`` does not store, which graphblas.array_api leaves
    unspecified. A 0-d array's value is exact. ``zero_signs=False`` ignores every zero's sign
    (as for max and min, where the Array API leaves the order of -0.0 and 0.0 unspecified).
    """
    expected = np.asarray(expected)
    check_invariants(x)
    if x.dtype == np.int64 and expected.dtype == np.dtype(int) != np.int64:
        # numpy gives Python ints its default integer, int32 on 32-bit platforms such as
        # WebAssembly, where ours is int64 (64-bit runs still compare these dtypes)
        expected = expected.astype(np.int64)
    assert x.dtype == expected.dtype, (x.dtype, expected.dtype)
    assert x.shape == expected.shape, (x.shape, expected.shape)
    dense = x.todense()
    assert dense.dtype == expected.dtype
    unstored = np.full(x.shape, not zero_signs)
    if x.ndim and zero_signs:
        unstored[...] = True
        unstored[x.to_coo()[0]] = False
    _assert_identical(dense, expected, unstored)


def _assert_identical(a, b, unstored):
    if a.dtype.kind == "c":
        _assert_identical(a.real, b.real, unstored)
        _assert_identical(a.imag, b.imag, unstored)
        return
    if a.dtype.kind == "f":
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        sign = (np.signbit(a) != np.signbit(b)) & ~(unstored & (a == 0) & (b == 0))
        bad = (nan_a != nan_b) | (~nan_a & ((a != b) | sign))
    else:
        bad = a != b
    if bad.any():
        idx = np.argwhere(bad)[:5]
        detail = [(tuple(int(i) for i in ix), a[tuple(ix)], b[tuple(ix)]) for ix in idx]
        raise AssertionError(f"{bad.sum()} positions differ (position, got, expected): {detail}")


# Functions computed by libm (SuiteSparse's unary ops) for floating dtypes: special values
# (NaN, inf, zeros and their signs) exactly as numpy has them, other values within MAXULP units
# in the last place. Neither libm nor numpy rounds these exactly: glibc's libm-test-ulps lists
# at most 2 ulp for the real ones in double, and numpy's accuracy tests
# (numpy/_core/tests/data/umath-validation-set-*.csv) allow up to 2 ulp in float64 and 4 in
# float32. On macOS arm64 the largest difference seen is 1 (tanh, float32 sin and cos).
# MAXULP = 4 covers two float64 results each within 2 ulp; for float32 it is a margin over the
# largest difference seen, not a bound from these figures. Complex values stay on numpy.
LIBM = {"acos", "acosh", "asin", "asinh", "atan", "atanh", "cos", "cosh", "exp", "expm1", "log",
        "log1p", "log2", "log10", "sin", "sinh", "tan", "tanh"}  # fmt: skip
MAXULP = 4


def assert_libm_close(x, expected):
    """``x`` equals ``expected`` up to libm's rounding: special values exactly, the rest within
    MAXULP ulp. For complex values, each part's special values are exact and the rest are
    within MAXULP * eps of the magnitude.
    """
    expected = np.asarray(expected)
    check_invariants(x)
    assert x.dtype == expected.dtype, (x.dtype, expected.dtype)
    assert x.shape == expected.shape, (x.shape, expected.shape)
    got = x.todense()
    if got.dtype.kind not in "fc":
        _assert_identical(got, expected, np.zeros(got.shape, bool))
        return
    if got.dtype.kind == "f":
        parts = [(got, expected)]
    else:
        parts = [(got.real, expected.real), (got.imag, expected.imag)]
    with np.errstate(all="ignore"):
        scale = np.abs(expected)
    for g, e in parts:
        special = ~np.isfinite(g) | ~np.isfinite(e) | (g == 0) | (e == 0)
        _assert_identical(g[special], e[special], np.zeros(special.sum(), bool))
        g, e = g[~special], e[~special]
        if got.dtype.kind == "f":
            np.testing.assert_array_max_ulp(g, e, maxulp=MAXULP)
        else:
            # (a part much smaller than the whole is only as exact as the whole)
            s = scale[~special]
            s = np.where(np.isfinite(s), s, np.abs(e))
            assert (np.abs(g - e) <= MAXULP * np.finfo(e.dtype).eps * s).all(), (g, e)


def np_call(func, *args, **kwargs):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def inputs(dtype, shape, seed=0):
    """(dense, Array) pairs, one per fill of the dtype; every other Array also stores some
    positions equal to its fill.
    """
    rng = np.random.default_rng(seed)
    for i, fill in enumerate(fills_for(dtype)):
        dense = random_values(rng, dtype, shape)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fillv = np.asarray(fill).astype(dtype)[()]
        if dense.ndim:
            sparse = rng.random(shape) < 0.5
            dense = np.where(sparse, fillv, dense).astype(dtype)
        yield dense, make(dense, fillv, rng if i % 2 else None)


# (name, numpy function)
UNARY = [
    ("abs", np.abs),
    ("acos", np.arccos),
    ("acosh", np.arccosh),
    ("asin", np.arcsin),
    ("asinh", np.arcsinh),
    ("atan", np.arctan),
    ("atanh", np.arctanh),
    ("bitwise_invert", np.invert),
    ("ceil", np.ceil),
    ("conj", np.conj),
    ("cos", np.cos),
    ("cosh", np.cosh),
    ("exp", np.exp),
    ("expm1", np.expm1),
    ("floor", np.floor),
    ("imag", np.imag),
    ("isfinite", np.isfinite),
    ("isinf", np.isinf),
    ("isnan", np.isnan),
    ("log", np.log),
    ("log1p", np.log1p),
    ("log2", np.log2),
    ("log10", np.log10),
    ("logical_not", np.logical_not),
    ("negative", np.negative),
    ("positive", np.positive),
    ("real", np.real),
    ("reciprocal", np.reciprocal),
    ("round", np.round),
    ("sign", np.sign),
    ("signbit", np.signbit),
    ("sin", np.sin),
    ("sinh", np.sinh),
    ("sqrt", np.sqrt),
    ("square", np.square),
    ("tan", np.tan),
    ("tanh", np.tanh),
    ("trunc", np.trunc),
]

BINARY = [
    ("add", np.add),
    ("atan2", np.arctan2),
    ("bitwise_and", np.bitwise_and),
    ("bitwise_left_shift", np.left_shift),
    ("bitwise_or", np.bitwise_or),
    ("bitwise_right_shift", np.right_shift),
    ("bitwise_xor", np.bitwise_xor),
    ("copysign", np.copysign),
    ("divide", np.divide),
    ("equal", np.equal),
    ("floor_divide", np.floor_divide),
    ("greater", np.greater),
    ("greater_equal", np.greater_equal),
    ("hypot", np.hypot),
    ("less", np.less),
    ("less_equal", np.less_equal),
    ("logaddexp", np.logaddexp),
    ("logical_and", np.logical_and),
    ("logical_or", np.logical_or),
    ("logical_xor", np.logical_xor),
    ("maximum", np.maximum),
    ("minimum", np.minimum),
    ("multiply", np.multiply),
    ("nextafter", np.nextafter),
    ("not_equal", np.not_equal),
    ("pow", np.power),
    ("remainder", np.remainder),
    ("subtract", np.subtract),
]

SUPPORTED = set(DTYPES)


def expected_or_error(func, *args):
    """Numpy's result, or the exception class numpy raises; None when numpy's result dtype is
    one graphblas.array_api lacks (float16).
    """
    try:
        out = np_call(func, *args)
    except (TypeError, ValueError, OverflowError) as exc:
        return type(exc)
    out = np.asarray(out)
    if out.dtype not in SUPPORTED:
        return None
    return out


def test_all_elementwise_functions_are_tested():
    names = {name for name, _ in UNARY + BINARY} | {"clip"}
    assert names == set(xp._elementwise.__all__)


@pytest.mark.parametrize(("name", "func"), UNARY, ids=[n for n, _ in UNARY])
@pytest.mark.parametrize("shape", [(), (7,), (3, 4), (2, 3, 4)])
def test_unary(name, func, shape):
    for dtype in DTYPES:
        for dense, x in inputs(dtype, shape, seed=zlib.crc32(name.encode()) % 1000):
            expected = expected_or_error(func, dense)
            if expected is None:
                with pytest.raises(TypeError):
                    getattr(xp, name)(x)
                continue
            if isinstance(expected, type):
                with pytest.raises(expected):
                    getattr(xp, name)(x)
                continue
            out = getattr(xp, name)(x)
            if name == "reciprocal" and dense.dtype.kind in "iu":
                # numpy computes an integer reciprocal as (int)(1.0 / x). For 0 that converts
                # inf to an integer, which C leaves undefined. CI on aarch64 with NumPy 2.5 gave
                # -1 for the whole array but 2**31 - 1 for the fill alone, so those positions
                # are not compared.
                expected = np.where(dense == 0, out.todense(), expected)
            try:
                (assert_libm_close if name in LIBM else assert_array_equal)(out, expected)
            except AssertionError as exc:
                raise AssertionError(f"{name} of {dtype} fill {x.fill_value!r}: {exc}") from None


BINARY_SHAPES = [
    ((5,), (5,)),
    ((3, 4), (3, 4)),
    ((3, 4), (4,)),
    ((3, 1), (1, 4)),
    ((2, 3, 4), (3, 1)),
    ((), (3, 4)),
    ((3, 4), ()),
    ((), ()),
]
DTYPE_PAIRS = [(dt, dt) for dt in DTYPES] + [
    (np.dtype("int8"), np.dtype("int64")),
    (np.dtype("uint8"), np.dtype("int8")),
    (np.dtype("int32"), np.dtype("float32")),
    (np.dtype("int64"), np.dtype("float64")),
    (np.dtype("float32"), np.dtype("float64")),
    (np.dtype("float32"), np.dtype("complex128")),
    (np.dtype("bool"), np.dtype("int16")),
    (np.dtype("uint64"), np.dtype("int64")),
]


def _binary_cases(dt1, dt2, shapes, seed):
    for i, (dense1, x1) in enumerate(inputs(dt1, shapes[0], seed=seed)):
        for j, (dense2, x2) in enumerate(inputs(dt2, shapes[1], seed=seed + 1)):
            if (i + j) % 2 == 0 or i == j:
                yield dense1, x1, dense2, x2


@pytest.mark.parametrize(("name", "func"), BINARY, ids=[n for n, _ in BINARY])
@pytest.mark.parametrize("shapes", BINARY_SHAPES, ids=str)
def test_binary(name, func, shapes):
    for dt1, dt2 in DTYPE_PAIRS:
        for dense1, x1, dense2, x2 in _binary_cases(
            dt1, dt2, shapes, zlib.crc32(name.encode()) % 1000
        ):
            expected = expected_or_error(func, dense1, dense2)
            if expected is None:
                with pytest.raises(TypeError):
                    getattr(xp, name)(x1, x2)
                continue
            if isinstance(expected, type):
                with pytest.raises(expected):
                    np_call(getattr(xp, name), x1, x2)
                continue
            out = getattr(xp, name)(x1, x2)
            try:
                assert_array_equal(out, expected, zero_signs=name not in MAX_MIN)
            except AssertionError as exc:
                raise AssertionError(
                    f"{name} of {dt1} fill {x1.fill_value!r} and {dt2} fill {x2.fill_value!r}: "
                    f"{exc}"
                ) from None


MAX_MIN = {"maximum", "minimum"}
PY_SCALARS = [0, 1, 2, -3, 200, 2**40, True, False, 0.0, -0.0, 0.5, -1.5, np.nan, np.inf, 1j]


@pytest.mark.parametrize(("name", "func"), BINARY, ids=[n for n, _ in BINARY])
@pytest.mark.parametrize("shape", [(), (3, 4)])
def test_binary_python_scalar(name, func, shape):
    for dtype in DTYPES:
        dense, x = next(iter(inputs(dtype, shape, seed=7)))
        for s in PY_SCALARS:
            for args, dargs in (((x, s), (dense, s)), ((s, x), (s, dense))):
                expected = expected_or_error(func, *dargs)
                if expected is None:
                    with pytest.raises(TypeError):
                        getattr(xp, name)(*args)
                    continue
                if isinstance(expected, type):
                    with pytest.raises(expected):
                        np_call(getattr(xp, name), *args)
                    continue
                out = np_call(getattr(xp, name), *args)
                try:
                    assert_array_equal(out, expected, zero_signs=name not in MAX_MIN)
                except AssertionError as exc:
                    raise AssertionError(f"{name}{tuple(map(repr, dargs))}: {exc}") from None


OPERATORS = [
    (operator.add, "add"),
    (operator.sub, "subtract"),
    (operator.mul, "multiply"),
    (operator.truediv, "divide"),
    (operator.floordiv, "floor_divide"),
    (operator.mod, "remainder"),
    (operator.pow, "pow"),
    (operator.and_, "bitwise_and"),
    (operator.or_, "bitwise_or"),
    (operator.xor, "bitwise_xor"),
    (operator.lshift, "bitwise_left_shift"),
    (operator.rshift, "bitwise_right_shift"),
    (operator.eq, "equal"),
    (operator.ne, "not_equal"),
    (operator.lt, "less"),
    (operator.le, "less_equal"),
    (operator.gt, "greater"),
    (operator.ge, "greater_equal"),
]


@pytest.mark.parametrize(("op", "name"), OPERATORS, ids=[n for _, n in OPERATORS])
def test_operators(op, name):
    rng = np.random.default_rng(1)
    a = rng.integers(1, 5, (3, 4))
    b = rng.integers(1, 5, (4,))
    x, y = make(a, 0), make(b, 2)
    assert_array_equal(op(x, y), np_call(op, a, b))
    assert_array_equal(op(x, 3), np_call(op, a, 3))
    assert_array_equal(op(3, y), np_call(op, 3, b))
    # numpy arrays defer to the Array
    out = op(a, y)
    assert isinstance(out, xp.Array)
    assert_array_equal(out, np_call(op, a, b))


def test_unary_operators():
    a = np.array([1, -2, 0, 3])
    x = make(a, 0)
    assert_array_equal(-x, -a)
    assert_array_equal(+x, +a)
    assert_array_equal(abs(x), abs(a))
    assert_array_equal(~x, ~a)


@pytest.mark.parametrize(
    ("op", "name"),
    [(operator.iadd, "add"), (operator.imul, "multiply"), (operator.isub, "subtract")],
)
def test_inplace_operators(op, name):
    a = np.array([[1.0, 0.0, 2.0], [0.0, -0.0, np.nan]])
    x = make(a, 0.0)
    orig = x
    x = op(x, make(np.array([1.0, 2.0, 0.0]), 0.0))
    assert x is orig
    assert_array_equal(x, np_call(op, a.copy(), np.array([1.0, 2.0, 0.0])))
    x = op(x, 2)
    assert x is orig
    with pytest.raises(TypeError):
        op(make(np.array([1, 2]), 0), 1.5)
    with pytest.raises(ValueError, match="shape"):
        op(make(np.array([1.0, 2.0]), 0.0), make(np.ones((3, 2)), 0.0))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "float32", "float64", "int64"])
def test_clip(dtype):
    rng = np.random.default_rng(3)
    dt = np.dtype(dtype)
    for dense, x in inputs(dt, (3, 4), seed=4):
        for lo, hi in [(1, None), (None, 2), (0, 3), (-1, 1)]:
            if dt.kind == "u" and lo == -1:
                lo = 0
            expected = np.clip(dense, lo, hi) if (lo, hi) != (None, None) else dense
            out = xp.clip(x, min=lo, max=hi)
            assert_array_equal(out, np.asarray(expected).astype(dt))
        lo_dense = random_values(rng, dt, (4,))
        lo_arr = make(lo_dense, 0)
        with np.errstate(all="ignore"):
            expected = np.maximum(dense, lo_dense).astype(dt)
        assert_array_equal(xp.clip(x, min=lo_arr), expected)
    x = make(np.array([1, 2, 3], dtype=np.int8), 0)
    assert_array_equal(xp.clip(x, min=-1000, max=1000), np.array([1, 2, 3], dtype=np.int8))
    assert_array_equal(xp.clip(x), np.array([1, 2, 3], dtype=np.int8))


def test_signed_zero_union():
    # 0.0 fill: an unstored position is +0.0, a stored -0.0 differs
    x = make(np.array([-0.0, 0.0, 1.0, -1.0]), 0.0)
    y = make(np.array([0.0, -0.0, 0.0, 0.0]), 0.0)
    assert x.nnz == 3
    assert y.nnz == 1
    a, b = x.todense(), y.todense()
    for name, func in [("add", np.add), ("multiply", np.multiply), ("subtract", np.subtract)]:
        assert_array_equal(getattr(xp, name)(x, y), func(a, b))
        assert_array_equal(getattr(xp, name)(y, x), func(b, a))


def test_integer_multiply_intersects():
    # Both fills 0: integer products are 0 where either side is unstored, so the result
    # stores only the intersection of entries.
    x = make(np.array([1, 0, 2, 0, 3]), 0)
    y = make(np.array([0, 4, 5, 0, 6]), 0)
    out = x * y
    assert out.nnz == 2
    assert_array_equal(out, np.array([0, 0, 10, 0, 18]))


def test_float_multiply_of_nonnegative_values_intersects():
    x = make(np.array([1.0, 0.0, 2.0, 0.0, 3.0]), 0.0)
    y = make(np.array([0.0, 4.0, 5.0, 0.0, 6.0]), 0.0)
    out = x * y
    assert out.nnz == 2
    assert_array_equal(out, x.todense() * y.todense())
    # a negative value makes -0.0 where the other operand is unstored
    x *= -1
    out = x * y
    assert_array_equal(out, x.todense() * y.todense())
    assert out.nnz > 2
    z = make(np.array([0.0, np.inf, 1.0, 0.0, 0.0]), 0.0)
    assert_array_equal(z * y, np_call(np.multiply, z.todense(), y.todense()))


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_float_maximum_minimum(name):
    # Without NaN, GraphBLAS's max and min agree with numpy's; with NaN, numpy computes the
    # result. The order of -0.0 and 0.0 is unspecified.
    rng = np.random.default_rng(8)
    func = getattr(np, name)

    def check(x, expected):
        assert_array_equal(x, expected, zero_signs=False)

    for fill1, fill2 in [(0.0, 0.0), (2.5, -1.0), (np.inf, 0.0), (0.0, -0.0), (np.nan, 1.0)]:
        a = np.where(rng.random((4, 5)) < 0.5, fill1, np.round(rng.normal(size=(4, 5)), 1))
        b = np.where(rng.random(5) < 0.5, fill2, np.round(rng.normal(size=5), 1))
        x, y = make(a, fill1), make(b, fill2)
        check(getattr(xp, name)(x, y), func(a, b))
        for s in [0.0, -0.0, 1.5, np.nan, -np.inf, 3]:
            check(getattr(xp, name)(x, s), func(a, s))
            check(getattr(xp, name)(s, y), func(s, b))
        a[0, 0] = -0.0
        a[1, 1] = np.nan
        x = make(a, fill1)
        check(getattr(xp, name)(x, y), func(a, b))
        check(getattr(xp, name)(y, x), func(b, a))
    x = make(np.array([1.0, 0.0, 2.0]), 0.0)
    y = make(np.array([0.5, 0.5, 0.5]), 0.0)
    check(getattr(xp, name)(x, y), func(x.todense(), y.todense()))
    x *= -0.0  # (the cached facts about x's values must not survive)
    check(getattr(xp, name)(x, y), func(x.todense(), y.todense()))


def test_float_multiply_keeps_union():
    x = make(np.array([-1.0, 0.0, 2.0, np.inf]), 0.0)
    y = make(np.array([0.0, 4.0, 5.0, 0.0]), 0.0)
    assert_array_equal(x * y, np_call(np.multiply, x.todense(), y.todense()))


def test_broadcast_expansion_is_guarded():
    x = make(np.arange(1, 101, dtype=np.float64).reshape(100, 1), 0.0)
    y = make(np.arange(1, 101, dtype=np.float64).reshape(1, 100), 0.0)
    with gb.config.set(array_api_densify_limit=1000), pytest.raises(xp.DensifyError):
        x + y
    assert_array_equal(x + y, x.todense() + y.todense())
    # The message says what the union stores, why, and how to keep it sparse: a row with one
    # stored entry added to a sparse 300 x 300 matrix repeats that entry in all 300 rows
    A = xp.from_coo(([0, 5], [1, 2]), [1.0, 2.0], shape=(300, 300))
    v = xp.from_coo(([7],), [0.5], shape=(300,))
    with (
        gb.config.set(array_api_densify_limit=299),
        pytest.raises(xp.DensifyError) as info,
    ):
        A + v
    message = str(info.value)
    assert message.startswith(
        "add of shapes (300, 300) and (300,) would store 300 copies of the (300,) operand's 1 "
        "entry, more than the limit of 299. With fills 0.0 and 0.0, the result stores an "
        "entry wherever either operand does, so each entry of the (300,) operand is repeated "
        "300 times, along the axes it broadcasts over."
    )
    assert "A @ x + xp.vecdot(v, x) gives the values of (A + v) @ x" in message
    assert message.endswith("to allow it.")
    assert (A + v).nnz == 302
    # The product form the message suggests gives the same values, and it is suggested only
    # where it holds: a 2-d operand and a row that broadcasts over it, second for subtract
    x = xp.asarray(np.random.default_rng(43).random(300))
    np.testing.assert_allclose(
        (A @ x + xp.vecdot(v, x)).todense(), ((A + v) @ x).todense(), rtol=1e-12
    )
    row, column = xp.reshape(v, (1, 300)), xp.reshape(v, (300, 1))
    for func, expected, hint in [
        (lambda: v + A, lambda: A @ x + xp.vecdot(v, x), "A @ x + xp.vecdot(v, x)"),
        (lambda: A - v, lambda: A @ x - xp.vecdot(v, x), "A @ x - xp.vecdot(v, x)"),
        (lambda: A + row, lambda: A @ x + xp.vecdot(row, x), "A @ x + xp.vecdot(v, x)"),
        (lambda: v - A, None, None),
        (lambda: A + column, None, None),
        (lambda: column + row, None, None),
    ]:
        with gb.config.set(array_api_densify_limit=299), pytest.raises(xp.DensifyError) as info:
            func()
        message = str(info.value)
        if hint is None:
            assert "vecdot" not in message
        else:
            assert hint in message
            np.testing.assert_allclose(
                expected().todense(), (func() @ x).todense(), rtol=1e-12, atol=1e-12
            )
    # Two operands that both broadcast, and an op with no product form to suggest
    with (
        gb.config.set(array_api_densify_limit=1000),
        pytest.raises(
            xp.DensifyError,
            match=r"^pow of shapes \(100, 1\) and \(1, 100\) would store 20000 copies of the "
            r"broadcast operands' entries, .*fills 0.0 and 1.0, .*repeated along the axes it "
            r"broadcasts over\. Raise ",
        ),
    ):
        xp.pow(x[:100, None], x[None, :100] + 1)


def test_values_mapped_on_every_storage_format():
    # Functions that numpy computes map the stored values in place through a GxB_Container:
    # check bitmap, sparse, hypersparse, full and iso storage
    rng = np.random.default_rng(5)
    for density in [0.0, 0.05, 0.5, 1.0]:
        for shape in [(40,), (30, 20), (6, 5, 4)]:
            a = np.round(rng.normal(size=shape), 2)
            a[rng.random(shape) >= density] = 0.0
            x = make(a, 0.0)
            assert_libm_close(xp.sin(x), np.sin(a))
            assert_array_equal(xp.pow(x, x), np_call(np.power, a, a))
            for fmt in ["bitmap", "sparse", "hypersparse", "full"]:
                M = x._T()._M
                if fmt == "full" and M.nvals != M.nrows * M.ncols:
                    continue
                M.ss.config["sparsity_control"] = fmt
                assert_libm_close(xp.exp(x), np.exp(a))
                assert_array_equal(xp.floor_divide(x, 0.3), np_call(np.floor_divide, a, 0.3))
    iso = xp.from_coo(([0, 3, 5],), 2.5, (8,), fill_value=0.0)
    assert iso._T().ss.is_iso
    assert_libm_close(xp.log(iso), np_call(np.log, iso.todense()))
    other = make(np.arange(8.0), 0.0)
    assert_array_equal(xp.atan2(iso, other), np.arctan2(iso.todense(), other.todense()))
    assert_array_equal(xp.atan2(other, iso), np.arctan2(other.todense(), iso.todense()))


def test_unseen_fill_does_not_raise():
    # x stores every position, so pow never raises y's fill to x's fill (-1), which numpy
    # refuses for integers
    x = xp.from_coo(([0, 1, 2],), [2, 3, 4], (3,), fill_value=-1)
    y = xp.full((3,), -2)
    assert_array_equal(xp.pow(y, x), np.power(np.full(3, -2), [2, 3, 4]))
    with pytest.raises(ValueError, match="negative"):
        xp.pow(make(np.array([2, 0, 3]), 0), -1)


def test_zero_d_results_store_nothing():
    x = xp.asarray(2.5)
    y = xp.add(x, 1)
    check_invariants(y)
    assert float(y) == 3.5
    z = make(np.array([1.0, 2.0]), 0.0)[1]
    check_invariants(z)
    assert float(z) == 2.0
    assert z._T().nvals == 0


def test_results_do_not_share_writes():
    x = make(np.array([1.0, 0.0, 2.0]), 0.0)
    y = +x
    y += 1
    assert_array_equal(x, np.array([1.0, 0.0, 2.0]))
    assert_array_equal(y, np.array([2.0, 1.0, 3.0]))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_libm_functions_on_wide_values(dtype):
    # Values over the whole range, the edges of each domain and the special values
    rng = np.random.default_rng(11)
    dt = np.dtype(dtype)
    info = np.finfo(dt)
    edges = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, info.tiny, -info.tiny, info.tiny / 8,
             info.max, -info.max, 88.0, 89.0, 709.0, 711.0, -745.0, np.pi, np.nan, np.inf,
             -np.inf]  # fmt: skip
    n = 3000
    v = np.concatenate([
        np.array(edges),
        rng.normal(size=n) * 3,
        np.exp(rng.uniform(-60, 60, n)) * rng.choice([-1.0, 1.0], n),
        rng.uniform(-1.2, 1.2, n),
    ])  # fmt: skip
    with np.errstate(all="ignore"):
        if dt.kind == "c":
            w = np.empty(v.size, dt)
            w.real, w.imag = v, rng.permutation(v)
            v = w
        v = v.astype(dt)
    x = make(v, 0)
    for name in sorted(LIBM):
        func = dict(UNARY)[name]
        try:
            assert_libm_close(getattr(xp, name)(x), np_call(func, v))
        except AssertionError as exc:
            raise AssertionError(f"{name} of {dtype}: {exc}") from None


def test_math_consistency_of_fill():
    # An entry equal to the fill maps to the new fill bit for bit, also where libm computes the
    # entries, so that no value depends on which positions are stored
    for name, _ in UNARY:
        if name in {"logical_not", "bitwise_invert"}:
            continue
        x = xp.from_coo(([0, 1],), [0.7, 0.7], (4,), fill_value=0.7)
        out = getattr(xp, name)(x)
        dense = out.todense()
        assert all(same_value(v, out.fill_value) for v in dense), name


def test_isnan_of_integers_stores_nothing():
    x = make(np.array([1, 0, 2]), 0)
    for name, value in [("isnan", False), ("isinf", False), ("isfinite", True)]:
        out = getattr(xp, name)(x)
        assert out.nnz == 0
        assert out.fill_value == value


def test_math_constants():
    assert xp.e == math.e
    assert xp.pi == math.pi
    assert math.isinf(xp.inf)
    assert math.isnan(xp.nan)
    assert xp.newaxis is None


def test_unsupported_operands():
    x = make(np.array([1.0, 2.0]), 0.0)
    with pytest.raises(TypeError):
        xp.add(x, "a")
    assert (x == "a") is False
    with pytest.raises(TypeError):
        xp.sin(make(np.array([True, False]), False))  # numpy would give float16


def test_intersection_of_broadcast_operands_is_guarded():
    # an intersection of two broadcast operands is an outer product of their entries, and the
    # densify limit applies to it
    x = make(np.arange(1, 101).reshape(100, 1), 0)
    y = make(np.arange(1, 101).reshape(1, 100), 0)
    b = make(np.ones((100, 1), bool), False)
    for func, args, nnz in [
        (xp.multiply, (x, y), 10000),
        (xp.bitwise_and, (x, y), 10000),
        (xp.logical_and, (b, b.mT), 10000),
    ]:
        with gb.config.set(array_api_densify_limit=1000), pytest.raises(xp.DensifyError):
            func(*args)
        assert func(*args).nnz == nnz


def test_outer_product_is_limited_by_the_entries_it_stores():
    # Operands that share no axis make an outer product of nnz(a) * nnz(b) entries, which the
    # densify limit counts. Replicating either operand along the other's axis would count
    # 2 * 1000 here, which would refuse a result of 4 entries.
    a = xp.from_coo(([1, 7],), [1.0, 2.0], shape=(1000,))
    b = xp.from_coo(([3, 9],), [3.0, 4.0], shape=(1000,))
    expected = np.outer(a.todense(), b.todense())
    for func in [
        lambda: xp.multiply(a[:, None], b[None, :]),
        lambda: a[:, None] * b,
        lambda: xp.linalg.outer(a, b),
    ]:
        with gb.config.set(array_api_densify_limit=4):
            R = func()
        assert R.nnz == 4
        assert_array_equal(R, expected)
        with (
            gb.config.set(array_api_densify_limit=3),
            pytest.raises(xp.DensifyError, match="outer product .* would store 4 entries"),
        ):
            func()


def test_shared_axis_counts_the_replicated_operand():
    # Operands that share an axis (the last one here) make no kron: the Tensor replicates the
    # cheaper operand, 2 entries here, though nnz(a) * nnz(b) is 1. The limit counts the 2.
    a = xp.from_coo(([3], [0], [1]), [2.0], shape=(100, 1, 4))
    b = xp.from_coo(([0], [1], [1]), [5.0], shape=(1, 2, 4))
    with gb.config.set(array_api_densify_limit=2):
        assert (a * b).nnz == 1
    with (
        gb.config.set(array_api_densify_limit=1),
        pytest.raises(xp.DensifyError, match="would store 2 entries"),
    ):
        a * b


def test_absorbing_intersection_records_that_it_stores_no_nan(monkeypatch):
    # With an infinite fill that absorbs the op (inf + x, maximum with inf), the intersection is
    # taken only when no operand stores NaN (nor, for add, the opposite infinity), so the result
    # stores no NaN, and records it: min and max then skip their pass for NaN. A NaN fill also
    # absorbs, but its intersection can make NaN (inf + -inf), so nothing is recorded there.
    rng = np.random.default_rng(37)
    n = 30
    g = np.where(rng.random((n, n)) < 0.2, rng.random((n, n)) + 1, np.inf)
    d = np.where(rng.random(n) < 0.6, rng.random(n), np.inf)
    G, D = make(g, np.inf, rng), make(d, np.inf, rng)
    scans = []
    real_tensor_fact = _utils.tensor_fact
    monkeypatch.setattr(
        _utils, "tensor_fact", lambda T, name: scans.append(name) or real_tensor_fact(T, name)
    )
    for func, nf, reduce, nreduce in [
        (xp.add, np.add, xp.min, np.min),
        (xp.maximum, np.maximum, xp.max, np.max),
    ]:
        R = func(xp.expand_dims(D, 1), G)
        assert R._facts == {"nan": False}
        scans.clear()
        assert_array_equal(reduce(R, axis=0), nreduce(nf(d[:, None], g), axis=0))
        assert "nan" not in scans
    # A write clears it; a view that is written to copies its storage first
    R = xp.expand_dims(D, 1) + G
    V = R.mT
    V[1, 2] = np.nan
    assert_array_equal(xp.min(R, axis=0), np.min(d[:, None] + g, axis=0))
    assert_array_equal(xp.min(V, axis=0), np.min(V.todense(), axis=0))
    assert np.isnan(np.min(V.todense(), axis=0)[2])
    R[2, 1] = np.nan
    assert_array_equal(xp.min(R, axis=0), np.min(R.todense(), axis=0))
    assert np.isnan(np.min(R.todense(), axis=0)[1])
    # NaN fills: inf + -inf at a position both store is NaN, and min must see it (row 0 is
    # stored in full, so only that stored NaN makes its minimum NaN)
    a = xp.asarray([[np.inf, 1.0], [5.0, 2.0]], fill_value=np.nan)
    b = xp.asarray([[-np.inf, 2.0], [np.nan, 4.0]], fill_value=np.nan)
    R = a + b
    assert (R._facts or {}).get("nan") is not False
    with np.errstate(invalid="ignore"):
        expected = a.todense() + b.todense()
    assert_array_equal(xp.min(R, axis=1), np.min(expected, axis=1))


def test_absorbing_fills_intersect():
    # A fill that absorbs the op (inf + y is inf) on both operands: the result is the
    # intersection of their entries, and a broadcast operand is not replicated
    rng = np.random.default_rng(31)
    n = 40
    g = np.where(rng.random((n, n)) < 0.1, rng.random((n, n)) + 1, np.inf)
    d = np.where(rng.random(n) < 0.5, rng.random(n), np.inf)
    G, D = make(g, np.inf, rng), make(d, np.inf, rng)
    for func, nf in [(xp.add, np.add), (xp.maximum, np.maximum)]:
        R = func(xp.expand_dims(D, 1), G)
        assert_array_equal(R, nf(d[:, None], g))
        assert R.nnz <= G.nnz
        assert R.fill_value == np.inf
    R = xp.minimum(make(-g, -np.inf), make(-d[:, None], -np.inf))
    assert_array_equal(R, np.minimum(-g, -d[:, None]))
    assert R.nnz <= G.nnz
    R = xp.add(make(-g, -np.inf), make(-d, -np.inf))  # (-inf absorbs add too)
    assert_array_equal(R, -g + -d)
    assert R.nnz <= G.nnz
    # integers' extremes, and bools
    big = np.iinfo(np.int64).max
    gi = np.where(np.isinf(g), big, (np.where(np.isinf(g), 0, g) * 10).astype(np.int64))
    di = np.where(np.isinf(d), big, (np.where(np.isinf(d), 0, d) * 10).astype(np.int64))
    R = xp.maximum(make(gi, big), make(di, big))
    assert_array_equal(R, np.maximum(gi, di))
    assert R.nnz <= G.nnz
    small = np.iinfo(np.int8).min
    R = xp.minimum(make(np.int8(-3) * (gi % 2), 0), make(np.full((n, n), small, np.int8), small))
    assert_array_equal(R, np.minimum(np.int8(-3) * (gi % 2), np.int8(small)))
    gb_, db_ = np.isinf(g), np.isinf(d)
    for func, nf in [(xp.logical_or, np.logical_or), (xp.add, np.add), (xp.maximum, np.maximum)]:
        R = func(make(gb_, True), make(db_, True))
        assert_array_equal(R, nf(gb_, db_))
        assert R.nnz <= (~gb_).sum()
    R = xp.minimum(make(~gb_, False), make(~db_, False))
    assert_array_equal(R, np.minimum(~gb_, ~db_))
    # An operand that stores every position never shows its fill, so it counts as having the
    # absorbing fill
    full = rng.random(n) + 1
    R = xp.expand_dims(make(full, 0.0), 1) + G
    assert_array_equal(R, full[:, None] + g)
    assert R.nnz <= G.nnz
    assert R.fill_value == np.inf
    # NaN, or for add the opposite infinity, anywhere: the union, exact
    for bad in [np.nan, -np.inf]:
        d2 = d.copy()
        d2[0] = bad
        R = xp.add(xp.expand_dims(make(d2, np.inf), 1), G)
        with np.errstate(invalid="ignore"):
            assert_array_equal(R, d2[:, None] + g)
    g2 = g.copy()
    g2[0, 0] = -np.inf
    assert_array_equal(xp.add(make(d, np.inf), make(g2, np.inf)), d + g2)
    # Fills that do not both absorb, and two fully stored operands: the union
    assert_array_equal(xp.add(make(d, np.inf), make(d, 0.0)), d + d)
    R = xp.add(make(full, 0.0), make(full, 1.0))
    assert_array_equal(R, full + full)
    with np.errstate(invalid="ignore"):
        assert_array_equal(xp.subtract(make(d, np.inf), make(d, np.inf)), d - d)


def test_nan_fills_absorb_arithmetic():
    # NaN + y, NaN - y, NaN * y and NaN / y are NaN for every y, inf and NaN included, so two
    # NaN-filled operands give the intersection of their entries with fill NaN, and a
    # broadcast operand is not replicated. (NaN-filled data such as MESSAGEix parameters
    # raised DensifyError here: the union of a column and a row is their outer product.)
    rng = np.random.default_rng(37)
    n = 40
    g = np.where(rng.random((n, n)) < 0.1, rng.normal(size=(n, n)), np.nan)
    d = np.where(rng.random(n) < 0.5, rng.normal(size=n), np.nan)
    g[0, :3] = [np.inf, -np.inf, 0.0]
    d[:3] = [np.inf, -np.inf, 0.0]
    G, D = make(g, np.nan, rng), make(d, np.nan, rng)
    full = rng.normal(size=n)  # (stores every position, so it counts as NaN-filled)
    F = xp.expand_dims(make(full, 0.0), 1)
    assert F.nnz == n
    for func, nf in [(xp.add, np.add), (xp.subtract, np.subtract),
                     (xp.multiply, np.multiply), (xp.divide, np.divide)]:  # fmt: skip
        for x, y, ex, ey in [
            (xp.expand_dims(D, 1), G, d[:, None], g),
            (G, xp.expand_dims(D, 0), g, d[None, :]),
            (F, G, full[:, None], g),
            (G, F, g, full[:, None]),
        ]:
            R = func(x, y)
            with np.errstate(all="ignore"):
                assert_array_equal(R, nf(ex, ey))
            assert R.nnz <= G.nnz
            assert np.isnan(R.fill_value)
    # A column against a row: the outer product of their entries, not of their shapes
    k = 100
    col = xp.from_coo((rng.choice(10**4, k, replace=False), np.zeros(k, int)), rng.normal(size=k),
                      (10**4, 1), fill_value=np.nan)  # fmt: skip
    row = xp.from_coo((np.zeros(k, int), rng.choice(1000, k, replace=False)), rng.normal(size=k),
                      (1, 1000), fill_value=np.nan)  # fmt: skip
    with gb.config.set(array_api_densify_limit=10**5):
        for func in [xp.add, xp.subtract, xp.multiply, xp.divide]:
            R = func(col, row)
            assert (R.shape, R.nnz) == ((10**4, 1000), k * k)
            assert np.isnan(R.fill_value)
    # One NaN fill is not enough: the other operand's fill shows where only it is unstored
    assert_array_equal(xp.add(make(d, np.nan), make(d, 0.0)), d + d)


def test_nan_fills_absorb_maximum_minimum_and_comparisons():
    # numpy's maximum and minimum propagate NaN (GraphBLAS's skip it, so these go through
    # numpy on the intersection), and a comparison with NaN is False (True for not_equal)
    # whatever the other value: with NaN fills, the intersection of the entries again
    rng = np.random.default_rng(43)
    n = 40
    g = np.where(rng.random((n, n)) < 0.1, rng.normal(size=(n, n)), np.nan)
    d = np.where(rng.random(n) < 0.5, rng.normal(size=n), np.nan)
    g[0, :2] = [np.inf, -np.inf]
    d[:2] = [np.inf, -np.inf]
    G, D = make(g, np.nan, rng), make(d, np.nan, rng)  # (some NaN values stored too)
    full = rng.normal(size=n)
    F = xp.expand_dims(make(full, 0.0), 1)
    funcs = [(xp.maximum, np.maximum, np.nan), (xp.minimum, np.minimum, np.nan)] + [
        (getattr(xp, name), getattr(np, name), name == "not_equal")
        for name in ["less", "less_equal", "greater", "greater_equal", "equal", "not_equal"]
    ]
    for func, nf, fill in funcs:
        for x, y, ex, ey in [
            (xp.expand_dims(D, 1), G, d[:, None], g),
            (G, xp.expand_dims(D, 0), g, d[None, :]),
            (F, G, full[:, None], g),
            (G, F, g, full[:, None]),
        ]:
            R = func(x, y)
            assert_array_equal(R, nf(ex, ey), zero_signs=False)
            assert R.nnz <= G.nnz
            assert same_value(R.fill_value, fill)
    k = 100
    col = xp.from_coo((rng.choice(10**4, k, replace=False), np.zeros(k, int)), rng.normal(size=k),
                      (10**4, 1), fill_value=np.nan)  # fmt: skip
    row = xp.from_coo((np.zeros(k, int), rng.choice(1000, k, replace=False)), rng.normal(size=k),
                      (1, 1000), fill_value=np.nan)  # fmt: skip
    with gb.config.set(array_api_densify_limit=10**5):
        for func, _, _ in funcs:
            R = func(col, row)
            assert (R.shape, R.nnz) == ((10**4, 1000), k * k)
    # One NaN fill is not enough
    assert_array_equal(xp.maximum(make(d, np.nan), make(d, 0.0)), np.maximum(d, d))
    assert_array_equal(xp.less(make(d, np.nan), make(d, 0.0)), np.less(d, d))


def test_reductions_of_nan_filled_arrays():
    # A fiber with an unstored position reduces to NaN; a fully stored one to its value
    rng = np.random.default_rng(41)
    a = np.where(rng.random((6, 5)) < 0.3, rng.normal(size=(6, 5)), np.nan)
    a[2] = rng.normal(size=5)
    a[:, 3] = rng.normal(size=6)
    A = make(a, np.nan, rng)
    for name in ["sum", "prod", "max", "min", "mean", "var", "std"]:
        for axis in [None, 0, 1]:
            with np.errstate(all="ignore"):
                expected = getattr(np, name)(a, axis=axis)
            assert_array_equal(getattr(xp, name)(A, axis=axis), expected)


def test_fully_stored_bool_results_take_fill_false():
    # A bool result that stores every position never shows its fill, so it gets fill False.
    # Its False entries are dropped when at most a quarter of its entries are True, so
    # equal(deg, 0) of a fully stored deg stores only the zero-degree positions.
    deg = xp.asarray(np.array([3, 1, 0, 2, 5, 0, 4, 1, 2, 7]))
    assert deg.nnz == 8
    assert deg.fill_value == 0
    full = xp.asarray(np.array([3, 1, 9, 2, 5, 6, 4, 1, 2, 7]), fill_value=-1)
    assert full.nnz == 10
    for out, expected, nnz, fill in [
        (xp.equal(full, 1), full.todense() == 1, 2, False),
        (xp.greater(full, 1), full.todense() > 1, 10, False),  # (8 of 10 True: kept)
        (xp.less(full, 5), full.todense() < 5, 10, False),
        (xp.isfinite(xp.astype(full, xp.float64)), np.ones(10, bool), 10, False),
        (xp.astype(full == 9, xp.bool), full.todense() == 9, 1, False),
    ]:
        assert_array_equal(out, expected)
        assert (out.nnz, out.fill_value) == (nnz, fill)
    # a 0-d result is left as it is
    assert_array_equal(xp.equal(xp.asarray(3), 3), np.array(True))


def test_bool_normalization_decides_by_a_sample(monkeypatch):
    # A sample of the leading entries says whether dropping the False entries is likely;
    # values never change, only what is stored. With _SAMPLE = 4 the sample is the first row,
    # 1 to 4; when at most a third of the sample is True, a select of the True values decides.
    from graphblas.array_api import _elementwise

    monkeypatch.setattr(_elementwise, "_SAMPLE", 4)
    v = np.arange(40.0).reshape(10, 4)
    full = xp.asarray(v + 1)
    for out, expected, nnz in [
        (xp.greater(full, 4), v + 1 > 4, 40),  # (none True in the sample; 36 of 40: kept)
        (xp.greater(full, 36), v + 1 > 36, 4),  # (few True: dropped)
        (xp.less(full, 37), v + 1 < 37, 40),  # (the sample is all True: kept)
        (xp.less(full, 5), v + 1 < 5, 40),  # (the sample is all True: kept, though few are)
        (xp.greater(full, 3), v + 1 > 3, 40),  # (a quarter of the sample; 37 of 40: kept)
    ]:
        assert_array_equal(out, expected)
        assert (out.nnz, out.fill_value) == (nnz, False)


def test_one_sided_stores_a_small_broadcast_operand():
    # A broadcast operand no larger than the other operand's entries is stored in full and
    # used by the broadcast product, with no coordinates exported
    rng = np.random.default_rng(21)
    a = np.where(rng.random((50, 40)) < 0.6, rng.random((50, 40)) + 0.5, 0.0)
    y = np.where(rng.random(50) < 0.1, rng.random(50), 0.0)
    A, Y = make(a, 0.0), xp.exp(make(y, 0.0))
    assert Y.nnz < 50
    assert Y.fill_value == 1.0
    out = A * Y[:, None]
    assert out.nnz == A.nnz
    # (Y's own values: libm's exp may differ from numpy's in the last place)
    assert_array_equal(out, a * Y.todense()[:, None])


def test_partly_stored_bool_results_with_mostly_false_take_fill_false():
    # equal(deg, 0) of a deg that leaves its zero degrees unstored has fill True and stores
    # a False at every other position; when those are more than half of all positions, it
    # gets fill False and stores only the True positions
    deg = xp.asarray(np.array([3, 1, 0, 2, 5, 0, 4, 1, 2, 7]))
    out = xp.equal(deg, 0)
    assert_array_equal(out, deg.todense() == 0)
    assert (out.nnz, out.fill_value) == (2, False)
    # with stored True entries too (explicit fills of a fill-True operand)
    x = make(np.array([True, False, False, False, True, False]), True, np.random.default_rng(3))
    out = xp.logical_and(x, x)
    assert_array_equal(out, x.todense())
    assert out.fill_value == np.False_ or out.nnz * 2 <= out.size
    for dense in [np.eye(6, dtype=bool), np.array([[True, False], [False, False]])]:
        out = xp.logical_not(xp.logical_not(make(dense, False)))
        assert_array_equal(out, dense)
        assert out.fill_value == np.False_
        assert out.nnz == dense.sum()
    # mostly True, or not more than half stored: left with fill True
    sparse_deg = xp.asarray(np.array([0, 0, 0, 2, 0, 0]))
    assert (xp.equal(sparse_deg, 0).nnz, xp.equal(sparse_deg, 0).fill_value) == (1, True)
    y = make(
        np.array([True, True, True, False, True]), True, np.random.default_rng(4), explicit=0.9
    )
    assert xp.logical_and(y, y).fill_value == np.True_ or y.nnz * 2 <= y.size


def test_mostly_true_masks_stay_sparse_in_contractions():
    # A mostly-True mask that stores every position: contractions with a sparse bool matrix
    # stay sparse under a small densify limit, since a fully stored operand's fill is never
    # seen
    rng = np.random.default_rng(15)
    n = 300
    a = np.zeros((n, n), bool)
    a[rng.integers(0, n, 900), rng.integers(0, n, 900)] = True
    A = make(a, False)
    d = rng.integers(1, 10, n).astype(float)
    m = xp.greater(xp.asarray(d), 1.5)
    assert m.fill_value == False  # noqa: E712
    mv = d > 1.5
    with gb.config.set(array_api_densify_limit=n * 10):
        assert_array_equal(m @ A, mv @ a)
        assert_array_equal(xp.einsum("i,ij->j", m, A), np.einsum("i,ij->j", mv, a))
        assert_array_equal(
            xp.matmul(m, A, semiring="lxor_land"),
            np.logical_xor.reduce(mv[:, None] & a, axis=0),
        )
        out = xp.matmul(xp.astype(m, xp.uint8), xp.astype(A, xp.uint8), semiring="max_times")
        assert_array_equal(out, np.max(mv[:, None].astype(np.uint8) * a, axis=0))


def test_clip_with_array_bounds_ties():
    # numpy's clip gives the bound on a tie, so the sign of a zero is the bound's
    x = make(np.array([0.0, -0.0, 0.0, 1.0, np.nan]), 0.0)
    lo = make(np.array([-0.0, 0.0, 0.0, -0.0, 0.0]), 0.0)
    hi = make(np.array([-0.0, 0.0, 2.0, 0.5, 1.0]), 0.0)
    a, b, c = x.todense(), lo.todense(), hi.todense()
    assert_array_equal(xp.clip(x, min=lo, max=hi), np_call(np.clip, a, b, c))
    assert_array_equal(xp.clip(x, min=lo), np_call(np.clip, a, b, None))
    assert_array_equal(xp.clip(x, max=hi), np_call(np.clip, a, None, c))
    assert_array_equal(xp.clip(x, min=lo, max=0.5), np_call(np.clip, a, b, 0.5))
    # the bounds may broadcast x, as in numpy
    lo2 = make(np.array([[0.5] * 5, [-1.0] * 5]), 0.0)
    assert_array_equal(xp.clip(x, min=lo2), np_call(np.clip, a, lo2.todense(), None))
    s = xp.asarray(np.uint8(0))
    assert_array_equal(xp.clip(s, max=xp.zeros((0,), dtype=xp.uint8)), np.zeros(0, np.uint8))
    assert_array_equal(xp.clip(xp.asarray(2.0), min=make(np.array([1.0, 3.0]), 0.0)), [2.0, 3.0])


def test_signed_zeros_give_way():
    # A product with an unstored zero is the fill, whatever sign numpy would give it, so a row
    # scaling stores only A's entries
    rng = np.random.default_rng(0)
    A = make(np.where(rng.random((50, 50)) < 0.05, rng.normal(size=(50, 50)), 0.0), 0.0)
    d = make(rng.normal(size=(50, 1)), 0.0)
    out = d * A
    assert out.nnz == A.nnz
    assert_array_equal(out, d.todense() * A.todense())
    # inf and NaN stay exact
    inf = make(np.array([[np.inf, 0.0]]), 0.0)
    assert_array_equal(inf * make(np.array([[0.0, 1.0]]), 0.0), np.array([[np.nan, 0.0]]))
    # divide: the numerator's entries, when no value of the denominator is 0 or NaN
    a = np.where(rng.random((4, 5)) < 0.5, 0.0, rng.normal(size=(4, 5)))
    b = rng.normal(size=5) + 3.0
    for fb in [1.0, -2.0]:
        q = make(a, 0.0) / make(b, fb)
        assert q.nnz == np.count_nonzero(a)
        assert_array_equal(q, a / b)
    q = make(a, 0.0) / make(np.r_[b[:4], 0.0], 1.0)
    assert_array_equal(q, np_call(np.divide, a, np.r_[b[:4], 0.0]))


@pytest.mark.parametrize("name", ["multiply", "divide"])
def test_products_match_numpy_but_for_unstored_zero_signs(name):
    func = getattr(np, name)
    for shapes in [((5,), (5,)), ((3, 4), (4,)), ((3, 1), (1, 4))]:
        for dt1, dt2 in [(np.dtype("float64"),) * 2, (np.dtype("float32"), np.dtype("int8"))]:
            for dense1, x1, dense2, x2 in _binary_cases(dt1, dt2, shapes, 5):
                out = getattr(xp, name)(x1, x2)
                assert_array_equal(out, np_call(func, dense1, dense2))


def test_operands_storing_every_position_keep_products_sparse():
    # An operand that stores every position never shows its fill: A / d and
    # A * (1 / deg)[:, None] store A's entries, whatever d's fill
    rng = np.random.default_rng(3)
    A = make(np.where(rng.random((40, 40)) < 0.05, rng.normal(size=(40, 40)), 0.0), 0.0)
    d = xp.asarray(rng.normal(size=40) + 5.0)
    deg = xp.asarray(rng.integers(1, 9, 40).astype(float))
    q = A / d
    assert q.nnz == A.nnz
    assert_array_equal(q, A.todense() / d.todense())
    inv = 1 / deg
    assert inv.fill_value == np.inf
    p = A * xp.reshape(inv, (40, 1))
    assert p.nnz == A.nnz
    assert p.fill_value == 0.0
    assert_array_equal(p, A.todense() * inv.todense()[:, None])
    # integers too: a full operand's fill plays no part
    i = make(np.where(rng.random((5, 6)) < 0.5, 0, rng.integers(1, 5, (5, 6))), 0)
    full = xp.asarray(rng.integers(1, 5, 6), fill_value=7)
    assert (i * full).nnz == i.nnz
    assert_array_equal(i * full, i.todense() * full.todense())
    assert (A / xp.exp(d)).nnz == A.nnz
    # (exp's own values: libm's exp may differ from numpy's in the last place)
    assert_array_equal(A / xp.exp(d), A.todense() / xp.exp(d).todense())
    signed = xp.asarray(rng.normal(size=40))
    assert (A / signed).nnz == A.nnz
    assert_array_equal(A / signed, A.todense() / signed.todense())


def test_one_sided_products():
    # one operand's fill is 0, the other's is not: the result lies within the first's entries
    # (a broadcast second operand is stored in full first, not replicated)
    rng = np.random.default_rng(4)
    A = make(np.where(rng.random((30, 30)) < 0.05, rng.normal(size=(30, 30)), 0.0), 0.0)
    v = make(np.where(rng.random(30) < 0.5, 0.0, rng.normal(size=30)), 0.0)
    e = xp.exp(v)  # (fill 1, some positions unstored)
    w = make(np.where(rng.random(30) < 0.3, 1.0, rng.normal(size=30) + 4), 1.0)
    for out, expected in [
        (A * xp.reshape(e, (1, 30)), A.todense() * e.todense()[None, :]),
        (xp.reshape(e, (30, 1)) * A, e.todense()[:, None] * A.todense()),
        (A / xp.reshape(w, (30, 1)), A.todense() / w.todense()[:, None]),
        (A / e, A.todense() / e.todense()),
    ]:
        assert out.nnz <= A.nnz
        assert_array_equal(out, expected)
    # a second operand as large as the result: the masked union, no full copy
    B = make(np.where(rng.random((60, 60)) < 0.05, rng.normal(size=(60, 60)), 0.0), 0.0)
    big = make(np.where(rng.random((60, 60)) < 0.5, 2.0, rng.normal(size=(60, 60)) + 5), 2.0)
    out = B / big
    assert out.nnz == B.nnz
    assert_array_equal(out, B.todense() / big.todense())


def test_unstored_zero_signs_in_the_oracle():
    # The tests' oracle: a stored -0.0 must match, and an unstored zero matches either sign
    x = make(np.array([-0.0, 1.0]), 0.0)
    assert x.nnz == 2
    with pytest.raises(AssertionError, match="differ"):
        assert_array_equal(x, np.array([0.0, 1.0]))
    y = make(np.array([0.0, 1.0]), 0.0)
    assert_array_equal(y, np.array([-0.0, 1.0]))
    with pytest.raises(AssertionError, match="differ"):
        assert_array_equal(xp.asarray(-0.0), np.array(0.0))


def test_one_sided_broadcast_operand_is_gathered():
    # A broadcast operand that shows its fill is read only at the other operand's entries, in
    # O(those entries): X of shape (1000, 1e6) with 4 entries times exp(v)[None, :] (fill 1)
    # stores 4 entries under a densify limit of 1000
    rng = np.random.default_rng(12)
    n = 10**6
    rows, cols = [0, 10, 500, 999], [5, 77, n - 1, 123_456]
    X = xp.from_coo((rows, cols), [1.0, 2.0, 3.0, 4.0], (1000, n))
    v = xp.from_coo((np.sort(rng.choice(n, n // 2, replace=False)),), rng.normal(size=n // 2), (n,))
    w = make(np.where(rng.random(n) < 0.5, 2.0, rng.random(n) + 1), 2.0)
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    e = xp.exp(v)
    ed, wd = e.todense()[cols], w.todense()[cols]
    with gb.config.set(array_api_densify_limit=1000):
        for out, expected in [
            (X * e[None, :], vals * ed),
            (e[None, :] * X, ed * vals),
            (X / w, vals / wd),
            (X * xp.asarray(-2.0), vals * -2.0),
        ]:
            assert out.nnz == 4
            assert out.fill_value == 0.0
            coords, values = out.to_coo()
            assert coords[0].tolist() == rows
            np.testing.assert_array_equal(values, expected)
    # numpy's answer at every position, on small arrays: broadcast along either axis, 3-d, a
    # 0-d operand, explicit fills, an X with no entries
    A = make(np.where(rng.random((6, 50)) < 0.05, rng.normal(size=(6, 50)), 0.0), 0.0, rng)
    u = make(np.where(rng.random(50) < 0.5, 1.0, rng.normal(size=50)), 1.0, rng)
    c = make(np.where(rng.random((6, 1)) < 0.5, 3.0, rng.normal(size=(6, 1))), 3.0)
    B = make(np.where(rng.random((4, 6, 5)) < 0.2, rng.normal(size=(4, 6, 5)), 0.0), 0.0)
    g = make(np.where(rng.random((6, 1)) < 0.5, 2.0, rng.normal(size=(6, 1)) + 3), 2.0)
    for out, expected in [
        (A * u[None, :], A.todense() * u.todense()[None, :]),
        (A * c, A.todense() * c.todense()),
        (B * c, B.todense() * c.todense()),
        (B / g, B.todense() / g.todense()),
        (xp.zeros((6, 50)) * u, np.zeros((6, 50)) * u.todense()),
    ]:
        assert out.nnz <= max(A.nnz, B.nnz)
        assert_array_equal(out, expected)


def test_clip_fill_uses_numpys_array_loop():
    # numpy's 0-d clip breaks a tie differently from its array loop, which the fill follows:
    # clip(0.0, -0.0) is -0.0 in the array loop and 0.0 on 0-d arrays. These results store
    # nothing, and assert_array_equal ignores the sign of an unstored zero, so the sign of the
    # fill is checked directly.
    x = xp.full((3,), 0.0)
    lo = xp.full((3,), -0.0)
    a, b = np.zeros(3), np.full(3, -0.0)
    for out, expected in [
        (xp.clip(x, min=lo, max=0.5), np.clip(a, b, 0.5)),
        (xp.clip(x, min=-0.0, max=0.5), np.clip(a, -0.0, 0.5)),
    ]:
        assert_array_equal(out, expected)
        assert np.signbit(out.fill_value) == np.signbit(expected[0])


def _spec_pow(x1, x2):
    """The Array API's pow of two Python floats, case by case (its special cases)."""
    odd = math.isfinite(x2) and x2 % 2 == 1
    if math.isnan(x2):
        return 1.0 if x1 == 1 else math.nan
    if x2 == 0:
        return 1.0
    if math.isnan(x1):
        return math.nan
    if math.isinf(x2):
        if abs(x1) == 1:
            return 1.0
        return math.inf if (abs(x1) > 1) == (x2 > 0) else 0.0
    if x1 == math.inf:
        return math.inf if x2 > 0 else 0.0
    if x1 == -math.inf:
        if x2 > 0:
            return -math.inf if odd else math.inf
        return -0.0 if odd else 0.0
    if x1 == 0:
        negative = math.copysign(1.0, x1) < 0 and odd
        if x2 > 0:
            return -0.0 if negative else 0.0
        return -math.inf if negative else math.inf
    if x1 < 0 and x2 != int(x2):
        return math.nan
    return x1**x2


def test_pow_special_cases():
    # The Array API's special cases of pow, with arrays, 0-d arrays and Python scalars as
    # exponents. numpy takes the square root for a repeated exponent of 0.5, so its
    # pow(-inf, 0.5) is NaN, not the Array API's inf.
    bases = [np.nan, np.inf, -np.inf, 0.0, -0.0, 2.0, 0.5, 1.0, -1.0, -2.0, -0.5]
    exponents = [np.nan, 0.0, -0.0, np.inf, -np.inf, 0.5, 2.0, 3.0, -1.0, -2.0, -3.0, 1.5, -0.5]
    for dt in [np.float64, np.float32]:
        b = np.array(bases, dt)
        for e in exponents:
            expected = np.array([_spec_pow(float(v), e) for v in b], dt)
            x = make(b, dt(-np.inf))
            for exponent in [e, xp.asarray(dt(e)), xp.full((len(b),), dt(e))]:
                assert_array_equal(np_call(xp.pow, x, exponent), expected)
            assert_array_equal(np_call(xp.pow, make(b, dt(0.0)), e), expected)
        # a base that repeats: a scalar, or a 0-d array
        for v in bases:
            e = make(np.array(exponents, dt), dt(0.5))
            expected = np.array([_spec_pow(v, float(k)) for k in e.todense()], dt)
            assert_array_equal(np_call(xp.pow, xp.asarray(dt(v)), e), expected)


def test_size_1_operand_broadcasts_as_one_value(monkeypatch):
    """An operand of size 1 that broadcasts against the other (x - xp.max(x, keepdims=True))
    gives numpy's result, and is applied as one value: no broadcast of the Tensors, which
    cost O(size of x) (0.36 s for 1e9 positions with 1e6 stored).
    """
    a = np.array([[0.0, 2.0, 0.0], [-1.0, 0.0, 4.0]])
    x = make(a, 0.0)
    for b in [np.array([3.0]), np.array([[3.0]]), np.array([[-0.0]]), np.array([[np.nan]])]:
        for left in [False, True]:
            y = make(b, 0.0)
            got = xp.subtract(y, x) if left else xp.subtract(x, y)
            expected = np.subtract(b, a) if left else np.subtract(a, b)
            assert_array_equal(got, expected)
    assert_array_equal(xp.multiply(make(np.array([[2.0]]), 0.0), x), 2.0 * a)
    assert_array_equal(xp.equal(x, make(np.array([2.0]), 0.0)), a == 2.0)
    # (a size-1 operand with more dimensions makes the result have them: not one value)
    assert_array_equal(xp.add(make(np.array([1.0]), 0.0), make(np.array([[[5.0]]]), 0.0)),
                       np.array([[[6.0]]]))  # fmt: skip
    from graphblas.core import tensor_ewise

    def broadcast(*args, **kwargs):
        raise AssertionError("a size-1 operand was broadcast")

    monkeypatch.setattr(tensor_ewise, "_check_expansion", broadcast)
    big = xp.from_coo(([3, 2**39],), [1.0, -2.0], (2**40,))
    r = big - xp.max(big, keepdims=True)
    assert r.nnz == 2
    assert float(r.fill_value) == -1.0

import cmath
import inspect
import itertools
import math
import pickle
import sys
import types
import warnings
import weakref

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import graphblas as gb
from graphblas import agg, backend, binary, dtypes, indexunary, monoid, select, semiring, unary
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.exceptions import (
    DimensionMismatch,
    DomainMismatch,
    EmptyObject,
    IndexOutOfBound,
    InvalidObject,
    InvalidValue,
    OutputNotEmpty,
    UdfParseError,
)

from .conftest import autocompute, compute, op_items, pypy

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"


@pytest.fixture
def A():
    data = [
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4],
    ]
    return Matrix.from_coo(*data)


@pytest.fixture
def v():
    data = [[1, 3, 4, 6], [1, 1, 2, 0]]
    return Vector.from_coo(*data)


def test_new():
    u = Vector(dtypes.INT8, 17)
    assert u.dtype == "INT8"
    assert u.nvals == 0
    assert u.size == 17


def test_large_vector():
    u = Vector.from_coo([0, 2**59], [0, 1])
    assert u.size == 2**59 + 1
    assert u[2**59].new() == 1
    with pytest.raises(InvalidValue):
        Vector.from_coo([0, 2**64 - 2], [0, 1])
    with pytest.raises(OverflowError):
        Vector.from_coo([0, 2**64], [0, 1])


def test_dup(v):
    u = v.dup()
    assert u is not v
    assert u.dtype == v.dtype
    assert u.nvals == v.nvals
    assert u.size == v.size
    # Ensure they are not the same backend object
    v[0] = 1000
    assert u[0].new() != 1000
    # extended functionality
    w = Vector.from_coo([0, 1], [0, 2.5], dtype=dtypes.FP64)
    x = w.dup(dtype=dtypes.INT64)
    assert x.isequal(Vector.from_coo([0, 1], [0, 2], dtype=dtypes.INT64), check_dtype=True)
    x = w.dup(mask=w.V)
    assert x.isequal(Vector.from_coo([1], [2.5], dtype=dtypes.FP64), check_dtype=True)
    x = w.dup(dtype=dtypes.INT64, mask=w.V)
    assert x.isequal(Vector.from_coo([1], [2], dtype=dtypes.INT64), check_dtype=True)


def test_dup_clear(v):
    w = v.dup(clear=True)
    assert w.dtype == v.dtype
    assert w.nvals == 0
    assert w.size == v.size
    x = v.dup(dtypes.INT8, clear=True)
    assert x.dtype == dtypes.INT8
    assert x.nvals == 0
    assert x.size == v.size


def test_from_coo():
    u = Vector.from_coo([0, 1, 3], [True, False, True])
    assert u.size == 4
    assert u.nvals == 3
    assert u.dtype == bool
    u2 = Vector.from_coo([0, 1, 3], [12.3, 12.4, 12.5], size=17)
    assert u2.size == 17
    assert u2.nvals == 3
    assert u2.dtype == float
    u3 = Vector.from_coo([0, 1, 1], [1, 2, 3], size=10, dup_op=binary.times)
    assert u3.size == 10
    assert u3.nvals == 2  # duplicates were combined
    assert u3.dtype == int
    assert u3[1].new() == 6  # 2*3
    with pytest.raises(ValueError, match="Duplicate indices found"):
        # Duplicate indices requires a dup_op
        Vector.from_coo([0, 1, 1], [True, True, True])
    with pytest.raises(ValueError, match="No indices provided. Unable to infer size."):
        Vector.from_coo([], [])

    # Changed: Assume empty value is float64 (like numpy)
    # with pytest.raises(ValueError, match="No values provided. Unable to determine type"):
    w = Vector.from_coo([], [], size=10)
    assert w.size == 10
    assert w.nvals == 0
    assert w.dtype == dtypes.FP64

    with pytest.raises(ValueError, match="No indices provided. Unable to infer size"):
        Vector.from_coo([], [], dtype=dtypes.INT64)
    u4 = Vector.from_coo([], [], size=10, dtype=dtypes.INT64)
    u5 = Vector(dtypes.INT64, size=10)
    assert u4.isequal(u5, check_dtype=True)

    # we check index dtype if given numpy array
    with pytest.raises(ValueError, match="indices must be integers, not float64"):
        Vector.from_coo(np.array([1.2, 3.4]), [1, 2])
    # but coerce index if given Python lists (we defer to numpy casting)
    u6 = Vector.from_coo([1.2, 3.4], [1, 2])
    assert u6.isequal(Vector.from_coo([1, 3], [1, 2]))

    # mis-matched sizes
    with pytest.raises(ValueError, match="`indices` and `values` lengths must match"):
        Vector.from_coo([0], [1, 2])


@pytest.mark.parametrize("np_type", [np.int8, np.int16, np.int32, np.int64, np.uint32, np.float32])
def test_from_coo_numpy_scalars_keep_dtype(np_type):
    # A list of NumPy scalars gives the dtype an ndarray of them gives
    expected = dtypes.lookup_dtype(np_type)
    assert Vector.from_coo([0, 1], [np_type(1), np_type(2)]).dtype == expected
    assert Vector.from_coo([0, 1], np.array([1, 2], np_type)).dtype == expected


def test_python_ints_are_int64_on_every_platform():
    """Python ints given as values make INT64, as ``dtype=int`` and ``from_scalar`` do.

    NumPy gives them its default integer, int32 on 32-bit platforms such as WebAssembly,
    where these were INT32 and sums past 2**31 - 1 wrapped.
    """
    made = [
        Vector.from_coo([0, 1], 1),
        Vector.from_coo([0, 1], [1, 2]),
        Vector.from_coo([0, 1], (1, np.int32(2))),
        Vector.from_dense([1, 2]),
        Vector.from_dict({0: 1}),
        Vector.from_pairs([(0, 1)]),
        Matrix.from_coo([0], [0], [1]),
        Matrix.from_dense([[1, 2]]),
        Matrix.from_edgelist([(0, 1)], [1]),
    ]
    for x in made:
        assert x.dtype == dtypes.INT64
    n = 70000
    assert Vector.from_coo(range(n), n).reduce().new() == n * n
    assert Vector.from_coo(range(n), range(n)).reduce().new() == n * (n - 1) // 2
    # NumPy arrays and NumPy scalars keep their dtype
    assert Vector.from_coo([0, 1], np.array([1, 2], np.int32)).dtype == dtypes.INT32
    assert Vector.from_coo([0], [np.int32(1)]).dtype == dtypes.INT32


def test_has_python_int():
    from graphblas.core.utils import _has_python_int

    for values in [1, [1, 2], (np.int32(1), 2), [[np.int32(1)], [2]], range(3), [[], [5]]]:
        assert _has_python_int(values), values
    for values in [True, [True, False], np.int32(1), [np.int32(1)], [], [[]], 1.5, "1"]:
        assert not _has_python_int(values), values


def test_from_coo_scalar():
    u = Vector.from_coo([0, 1, 3], 7)
    assert u.size == 4
    assert u.nvals == 3
    assert u.dtype == dtypes.INT64
    if suitesparse:
        assert u.ss.is_iso
        assert u.ss.iso_value == 7
    assert u.reduce(monoid.any).new() == 7

    # ignore duplicate indices; iso trumps duplicates!
    u = Vector.from_coo([0, 1, 1, 3], 7)
    assert u.size == 4
    assert u.nvals == 3
    if suitesparse:
        assert u.ss.is_iso
        assert u.ss.iso_value == 7
    assert u.reduce(monoid.any).new() == 7
    # Given a dup_op, duplicates are combined as with one value per index
    u2 = Vector.from_coo([0, 1, 1, 3], 7, dup_op=binary.any)
    assert u2.isequal(u, check_dtype=True)
    if suitesparse:
        assert u2.ss.is_iso
    for dup_op in [binary.plus, "min", monoid.times]:
        u2 = Vector.from_coo([0, 1, 1, 3], 7, dup_op=dup_op)
        expected = Vector.from_coo([0, 1, 1, 3], [7, 7, 7, 7], dup_op=dup_op)
        assert u2.isequal(expected, check_dtype=True)
    u[0] = 0
    if suitesparse:
        with pytest.raises(ValueError, match="not iso"):
            u.ss.iso_value


@pytest.mark.skipif("not suitesparse")
def test_ss_iso_value_of_an_empty_iso_vector():
    # As in test_ss_iso_value_of_an_empty_iso_matrix: an empty Vector SuiteSparse marks
    # iso has an empty iso_value.
    u = Vector.from_coo([], 7, size=3)
    w = Vector.from_coo([1], [1.0], size=3).select("==", 2).new()
    x = Vector(int, 3)
    assert u.ss.is_iso
    assert not x.ss.is_iso
    for v in [u, w, x]:
        if v.ss.is_iso:
            value = v.ss.iso_value
            assert isinstance(value, Scalar)
            assert value.dtype == v.dtype
            assert value.is_empty
        else:
            with pytest.raises(ValueError, match="not iso"):
                v.ss.iso_value


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("method", ["export", "unpack"])
def test_ss_export_full_of_a_vector_that_is_not_full(method):
    # SuiteSparse refuses with GrB_INVALID_VALUE and sets no message, so the error
    # names the missing entries itself. Regression: the message was blank.
    v = Vector.from_coo([1], [2.0], size=3)
    with pytest.raises(InvalidValue, match="1 of 3 entries is not full"):
        getattr(v.ss, method)("full")
    assert v.isequal(Vector.from_coo([1], [2.0], size=3))


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        *itertools.product(["BOOL", "UINT8", "INT64", "FP32"], [True, 200, 1.5]),
        ("INT64", -1),
        ("FP32", -0.0),
        ("FP32", float("nan")),
    ],
)
@pytest.mark.parametrize("mask_kind", [None, "S", "V", "~S", "~V"])
@pytest.mark.parametrize("accum", [None, "plus"])
def test_update_with_a_python_number_equals_setitem(dtype, value, mask_kind, accum):
    # w(mask) << x makes its own GraphBLAS call, which must be the one w(mask)[...] = x makes
    v = Vector.from_coo([0, 2, 4], [1, 0, 1], dtype=dtype, size=6)
    m = Vector.from_coo([1, 2, 3, 5], [True, False, True, True], size=6)
    C = Matrix.from_coo([0, 1], [1, 2], [1, 0], dtype=dtype, nrows=3, ncols=3)
    M = Matrix.from_coo([0, 1, 2], [0, 2, 1], [True, False, True], nrows=3, ncols=3)
    for x, y in [(v, m), (C, M)]:
        mask = {None: None, "S": y.S, "V": y.V, "~S": ~y.S, "~V": ~y.V}[mask_kind]
        for replace in [False, True] if mask is not None else [False]:
            result, expected = x.dup(name="x"), x.dup(name="x")
            with gb.Recorder() as rec:
                result(mask=mask, accum=accum, replace=replace) << value
                expected(mask=mask, accum=accum, replace=replace)[...] = value
            calls = [c for c in rec if "_wait(" not in c]  # to finish deletions
            if not Scalar.from_value(5).is_cscalar:
                # scripts/bizarro_scalars.sh makes [...] pass a GrB_Scalar instead
                assert len(calls) == 2
                assert calls[0] == calls[1]
            assert result.isequal(expected, check_dtype=True) or np.isnan(value)


def test_update_with_a_python_number_errors():
    v = Vector(int, 3)
    with pytest.raises(TypeError, match="Mask object must be type Vector"):
        v(Matrix(bool, 3, 3).S) << 1
    with pytest.raises(TypeError, match="Mask object must be type Matrix"):
        Matrix(int, 3, 3)(Vector(bool, 3).S) << 1
    with pytest.raises(DimensionMismatch):
        v(Vector(bool, 4).S) << 1
    with pytest.raises(TypeError, match="input_mask"):
        v(input_mask=v.S) << 1
    u = Vector(dtypes.UINT64, 2)
    u << 2**64 - 1  # beyond INT64
    assert u.get(0) == 2**64 - 1


def test_fill_with_a_python_number_after_delete():
    """An unfinished deletion does not make ``nvals`` too small after every element is set."""
    v = Vector.from_coo([0, 1, 2], 5, size=99)
    C = Matrix.from_coo([0, 1, 2], [0, 1, 2], 5, nrows=99, ncols=99)
    for x, index in [(v, 2), (C, (2, 2))]:
        all_false = type(x).from_scalar(False, *x.shape)
        for mask in [None, ~all_false.V]:
            y = x.dup()
            del y[index]
            y(mask=mask) << 1
            assert y.isequal(type(x).from_scalar(1, *x.shape))
            assert y.nvals == math.prod(x.shape)


def test_from_coo_default_values():
    u = Vector.from_coo([1, 3])
    v = Vector.from_coo([1, 3], [1.0, 1.0])
    assert v.isequal(u, check_dtype=True)


def test_clear(v):
    v.clear()
    assert v.nvals == 0
    assert v.size == 7


def test_resize(v):
    assert v.size == 7
    assert v.nvals == 4
    v.resize(20)
    assert v.size == 20
    assert v.nvals == 4
    assert compute(v[19].new().value) is None
    v.resize(4)
    assert v.size == 4
    assert v.nvals == 2


def test_size(v):
    assert v.size == 7


def test_nvals(v):
    assert v.nvals == 4


def test_build(v):
    assert v.nvals == 4
    v.clear()
    v.build([0, 6], [1, 2])
    assert v.nvals == 2
    with pytest.raises(OutputNotEmpty):
        v.build([1, 5], [3, 4])
    assert v.nvals == 2  # should be unchanged
    # We can clear though
    v.build([1, 2, 5], [2, 3, 4], clear=True)
    assert v.nvals == 3
    v.clear()
    with pytest.raises(IndexOutOfBound, match="index 11 is out of range for size=7"):
        v.build([0, 11], [1, 1])
    with pytest.raises(IndexOutOfBound, match="index 7 is out of range for size=7"):
        Vector.from_coo([0, 7], 1, size=7)  # one value for all
    w = Vector(int, size=3)
    w.build([0, 11], [1, 1], size=12)
    assert w.isequal(Vector.from_coo([0, 11], [1, 1]))


@pytest.mark.skipif("not suitesparse")
def test_ss_build_scalar(v):
    with pytest.raises(OutputNotEmpty):
        v.ss.build_scalar([1, 5], 3)
    v.clear()
    v.ss.build_scalar([1, 5], 3)
    assert v.nvals == 2
    assert v.ss.is_iso


def test_extract_values(v):
    idx, vals = v.to_coo()
    np.testing.assert_array_equal(idx, (1, 3, 4, 6))
    np.testing.assert_array_equal(vals, (1, 1, 2, 0))
    assert idx.dtype == np.uint64
    assert vals.dtype == np.int64

    idx, vals = v.to_coo(dtype=int)
    np.testing.assert_array_equal(idx, (1, 3, 4, 6))
    np.testing.assert_array_equal(vals, (1, 1, 2, 0))
    assert idx.dtype == np.uint64
    assert vals.dtype == np.int64

    idx, vals = v.to_coo(dtype=float)
    np.testing.assert_array_equal(idx, (1, 3, 4, 6))
    np.testing.assert_array_equal(vals, (1, 1, 2, 0))
    assert idx.dtype == np.uint64
    assert vals.dtype == np.float64


def test_extract_input_mask():
    v = Vector.from_coo([0, 1, 2], [0, 1, 2])
    m = Vector.from_coo([0, 2], [0, 2])
    result = v[[0, 1]].new(input_mask=m.S)
    expected = Vector.from_coo([0], [0], size=2)
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=m.S) << v[[0, 1]]
    assert result.isequal(expected)
    with pytest.raises(ValueError, match="Size of `input_mask` does not match size of input"):
        v[[0, 2]].new(input_mask=expected.S)
    with pytest.raises(TypeError, match="`input_mask` argument may only be used for extract"):
        v(input_mask=m.S) << 1


def test_extract_element(v):
    assert v[1].new() == 1
    with pytest.raises(TypeError, match="enable automatic"):
        v[1].value
    assert v[6].new() == 0
    with pytest.raises(TypeError, match="Invalid type for index"):
        v[object()]
    with pytest.raises(IndexError):
        v[100]
    s = Scalar(int)
    s << v[1]
    assert s == 1
    # Extracting a missing element empties a Scalar that has a value
    for is_cscalar in [True, False]:
        s = Scalar.from_value(5, is_cscalar=is_cscalar)
        s << v[0]
        assert s.is_empty


def test_set_element(v):
    assert compute(v[0].new().value) is None
    assert v[1].new() == 1
    v[0] = 12
    v[1] << 9
    assert v[0].new() == 12
    assert v[1].new() == 9


def _store_forms(dtype):
    """Each way to store a value into an object of ``dtype``, read back as a Python value."""

    def vector_element(x):
        w = Vector(dtype, size=2)
        w[0] = x
        return w[0].new().value

    def vector_list(x):
        w = Vector(dtype, size=2)
        w[[0, 1]] = x
        return w[1].new().value

    def vector_list_values(x):
        w = Vector(dtype, size=2)
        w[[0, 1]] = [x, x]
        return w[1].new().value

    def vector_slice(x):
        w = Vector(dtype, size=2)
        w[:] = x
        return w[1].new().value

    def vector_extract_update(x):
        w = Vector(dtype, size=2)
        w[1] << x
        return w[1].new().value

    def vector_update(x):
        w = Vector(dtype, size=2)
        w(w.S) << x
        w << x
        return w[1].new().value

    def matrix_element(x):
        A = Matrix(dtype, nrows=2, ncols=2)
        A[0, 1] = x
        return A[0, 1].new().value

    def matrix_row(x):
        A = Matrix(dtype, nrows=2, ncols=2)
        A[0, :] = x
        return A[0, 1].new().value

    def matrix_list_values(x):
        A = Matrix(dtype, nrows=2, ncols=2)
        A[[0, 1], [0, 1]] = [[1, x], (x, 1)]
        return A[0, 1].new().value

    def matrix_row_list_values(x):
        A = Matrix(dtype, nrows=2, ncols=2)
        A[0, [0, 1]] = [x, x]
        return A[0, 1].new().value

    # A C scalar converts with cffi, which also refuses a float for an integer type
    # (test_scalar.test_set_value), so these are GrB_Scalars
    def scalar_value(x):
        s = Scalar(dtype, is_cscalar=False)  # pragma: is_grbscalar
        s.value = x
        return s.value

    def scalar_update(x):
        s = Scalar(dtype, is_cscalar=False)  # pragma: is_grbscalar
        s << x
        return s.value

    def scalar_from_value(x):
        return Scalar.from_value(x, dtype, is_cscalar=False).value  # pragma: is_grbscalar

    return [
        vector_element,
        vector_list,
        vector_list_values,
        vector_slice,
        vector_extract_update,
        vector_update,
        matrix_element,
        matrix_row,
        matrix_list_values,
        matrix_row_list_values,
        scalar_value,
        scalar_update,
        scalar_from_value,
    ]


@pytest.mark.parametrize(
    ("dtype", "value", "error", "match"),
    [
        ("INT8", 300, OverflowError, "Python integer 300 out of bounds for int8"),
        ("UINT8", -1, OverflowError, "Python integer -1 out of bounds for uint8"),
        ("INT64", 2**63, OverflowError, "too (large|big)"),
        ("INT8", 300.5, OverflowError, "Python integer 300 out of bounds for int8"),
        ("INT8", math.inf, OverflowError, "cannot convert float infinity to integer"),
        ("INT32", math.nan, ValueError, "cannot convert float NaN to integer"),
        ("FP64", 1 + 2j, TypeError, "not 'complex'"),
    ],
)
def test_store_python_number_that_does_not_fit(dtype, value, error, match):
    """Storing a Python number raises where numpy and the constructors raise.

    GraphBLAS's cast would make 300 in INT8 44, NaN in an integer type 0, and keep the real
    part of a complex number, as ``dup`` does for typed values.
    """
    if dtype == "FP64" and not dtypes._supports_complex:
        pytest.skip("no complex types on this backend")
    for store in _store_forms(dtype):
        with pytest.raises(error, match=match):
            store(value)
    with pytest.raises(error):
        Vector.from_coo([0], [value], dtype=dtype)
    with pytest.raises((error, TypeError)):  # cffi's error
        Scalar.from_value(value, dtype, is_cscalar=True)


def test_store_python_number_that_fits():
    """A Python number that fits is stored as numpy converts it; a typed value is cast.

    A float truncates into an integer type. A numpy scalar and a Scalar have types of their
    own, which GraphBLAS casts, as ``dup`` does: an INT64 300 is 44 in INT8.
    """
    for store in _store_forms("INT8"):
        assert store(1.7) == 1
        assert store(-128.9) == -128
        assert store(True) == 1
    for store in _store_forms("UINT64"):
        assert store(2**64 - 1) == 2**64 - 1
    for store in _store_forms("BOOL"):
        assert store(2) is True
    w = Vector("INT8", size=1)
    w[0] = np.int64(300)
    assert w[0].new().value == 44
    w[0] = Scalar.from_value(300)
    assert w[0].new().value == 44
    w = Vector("INT8", size=2)
    w[[0, 1]] = [np.int64(300), 1]
    assert w[0].new().value == 44


def test_remove_element(v):
    assert v[1].new() == 1
    del v[1]
    assert compute(v[1].new().value) is None
    assert v[4].new() == 2
    # with pytest.raises(TypeError, match="Remove Element only supports"):
    del v[1:3]  # Now okay


def test_vxm(v, A):
    w = v.vxm(A, semiring.plus_times).new()
    result = Vector.from_coo([0, 2, 3, 4, 5, 6], [3, 3, 0, 8, 14, 4])
    assert w.isequal(result)


def test_vxm_transpose(v, A):
    w = v.vxm(A.T, semiring.plus_times).new()
    result = Vector.from_coo([0, 1, 6], [5, 16, 13])
    assert w.isequal(result)


def test_vxm_nonsquare(v):
    A = Matrix.from_coo([0, 3], [0, 1], [10, 20], nrows=7, ncols=2)
    u = Vector(v.dtype, size=2)
    u().update(v.vxm(A, semiring.min_plus))
    result = Vector.from_coo([1], [21])
    assert u.isequal(result)
    w1 = v.vxm(A, semiring.min_plus).new()
    assert w1.isequal(u)
    # Test the transpose case
    v2 = Vector.from_coo([0, 1], [1, 2])
    w2 = v2.vxm(A.T, semiring.min_plus).new()
    assert w2.size == 7


def test_vxm_mask(v, A):
    val_mask = Vector.from_coo([0, 1, 2, 3, 4], [True, False, False, True, True], size=7)
    struct_mask = Vector.from_coo([0, 3, 4], [False, False, False], size=7)
    u = v.dup()
    u(struct_mask.S) << v.vxm(A, semiring.plus_times)
    result = Vector.from_coo([0, 1, 3, 4, 6], [3, 1, 0, 8, 0], size=7)
    assert u.isequal(result)
    u = v.dup()
    u(~~struct_mask.S) << v.vxm(A, semiring.plus_times)
    assert u.isequal(result)
    u = v.dup()
    u(~struct_mask.S) << v.vxm(A, semiring.plus_times)
    result2 = Vector.from_coo([2, 3, 4, 5, 6], [3, 1, 2, 14, 4], size=7)
    assert u.isequal(result2)
    u = v.dup()
    u(replace=True, mask=val_mask.V) << v.vxm(A, semiring.plus_times)
    result3 = Vector.from_coo([0, 3, 4], [3, 0, 8], size=7)
    assert u.isequal(result3)
    u = v.dup()
    u(replace=True, mask=~~val_mask.V) << v.vxm(A, semiring.plus_times)
    assert u.isequal(result3)
    w = v.vxm(A, semiring.plus_times).new(mask=val_mask.V)
    assert w.isequal(result3)


def test_vxm_accum(v, A):
    w1 = v.dup()
    w1(binary.plus) << v.vxm(A, semiring.plus_times)
    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 1, 3, 1, 10, 14, 4], size=7)
    assert w1.isequal(result)
    # Allow monoids
    w2 = v.dup()
    w2(monoid.plus) << v.vxm(A, semiring.plus_times)
    assert w2.isequal(result)
    w3 = v.dup()
    w3(accum=monoid.plus) << v.vxm(A, semiring.plus_times)
    assert w3.isequal(result)
    # allow strings for accum
    w4 = v.dup()
    w4("+") << v.vxm(A, semiring.plus_times)
    assert w4.isequal(result)
    w5 = v.dup()
    w5(accum="plus") << v.vxm(A, semiring.plus_times)
    assert w5.isequal(result)


def test_ewise_mult(v):
    # Binary, Monoid, and Semiring
    v2 = Vector.from_coo([0, 3, 5, 6], [2, 3, 2, 1])
    result = Vector.from_coo([3, 6], [3, 0])
    w = v.ewise_mult(v2, binary.times).new()
    assert w.isequal(result)
    w << v.ewise_mult(v2, monoid.times)
    assert w.isequal(result)
    with pytest.raises(TypeError, match="Expected type: BinaryOp, Monoid"):
        v.ewise_mult(v2, semiring.plus_times)


def test_ewise_mult_change_dtype(v):
    # We want to divide by 2, converting ints to floats
    v2 = Vector.from_coo([1, 3, 4, 6], [2, 2, 2, 2])
    assert v.dtype == dtypes.INT64
    assert v2.dtype == dtypes.INT64
    result = Vector.from_coo([1, 3, 4, 6], [0.5, 0.5, 1.0, 0], dtype=dtypes.FP64)
    w = v.ewise_mult(v2, binary.cdiv[dtypes.FP64]).new()
    assert w.isequal(result), w
    # Here is the potentially surprising way to do things
    # Division is still done with ints, but results are then stored as floats
    result2 = Vector.from_coo([1, 3, 4, 6], [0.0, 0.0, 1.0, 0.0], dtype=dtypes.FP64)
    w2 = v.ewise_mult(v2, binary.cdiv).new(dtype=dtypes.FP64)
    assert w2.isequal(result2), w2
    # Try with boolean dtype via auto-conversion
    result3 = Vector.from_coo([1, 3, 4, 6], [True, True, False, True])
    w3 = v.ewise_mult(v2, binary.lt).new()
    assert w3.isequal(result3), w3


def test_ewise_add(v):
    # Binary, Monoid, and Semiring
    v2 = Vector.from_coo([0, 3, 5, 6], [2, 3, 2, 1])
    result = Vector.from_coo([0, 1, 3, 4, 5, 6], [2, 1, 3, 2, 2, 1])
    v.ewise_add(v2, binary.minus)  # okay now
    w = v.ewise_add(v2, binary.max).new()  # ok if the binaryop is part of a monoid
    assert w.isequal(result)
    w = v.ewise_add(v2, binary.max).new()
    assert w.isequal(result)
    w.update(v.ewise_add(v2, monoid.max))
    assert w.isequal(result)
    with pytest.raises(TypeError, match="Expected type: BinaryOp, Monoid"):
        v.ewise_add(v2, semiring.max_times)
    # default is plus
    w = v.ewise_add(v2).new()
    result = v.ewise_add(v2, monoid.plus).new()
    assert w.isequal(result)
    # what about default for bool?
    b1 = Vector.from_coo([0, 1, 2, 3], [True, False, True, False])
    b2 = Vector.from_coo([0, 1, 2, 3], [True, True, False, False])
    with pytest.raises(KeyError, match="plus does not work"):
        b1.ewise_add(b2).new()
    # with pytest.raises(TypeError, match="for BOOL datatype"):
    binary.plus(b1 | b2)  # now okay (btw, `binary.plus[bool].monoid is None`)


def test_extract(v):
    w = Vector(v.dtype, 3)
    result = Vector.from_coo([0, 1], [1, 1], size=3)
    w << v[[1, 3, 5]]
    assert w.isequal(result)
    w() << v[1::2]
    assert w.isequal(result)
    w2 = v[1::2].new()
    assert w2.isequal(w)


def test_extract_assign_empty_index(v):
    """An empty list, range or generator index selects nothing, as an empty integer array does.

    For a list, the shape is numpy's. This catches an empty index that becomes a float64
    array, which the dtype check rejects.
    """
    assert v[[]].new().isequal(Vector(v.dtype, 0))
    assert v[range(0)].new().isequal(Vector(v.dtype, 0))
    assert v[(i for i in [])].new().isequal(Vector(v.dtype, 0))
    w = v.dup()
    w[[]] = 100
    w[[]] << Vector(v.dtype, 0)
    assert w.isequal(v)


def test_extract_array(v):
    w = Vector(v.dtype, 3)
    result = Vector.from_coo(np.array([0, 1]), np.array([1, 1]), size=3)
    w << v[np.array([1, 3, 5])]
    assert w.isequal(result)


def test_extract_with_vector(v):
    with pytest.raises(TypeError, match="Invalid type for index"):
        v[v].new()
    with pytest.raises(TypeError, match="Invalid type for index"):
        v[v.S].new()


def test_extract_fancy_scalars(v):
    assert v.dtype == dtypes.INT64
    s = v[1].new()
    assert s == 1
    assert s.dtype == dtypes.INT64

    assert v.dtype == dtypes.INT64
    s = v[1].new(dtype=float)
    assert s == 1.0
    assert s.dtype == dtypes.FP64

    t = Scalar(float)
    # with pytest.raises(TypeError, match="is not supported"):
    t(accum=binary.plus) << s  # Now okay
    assert t == 1.0
    # with pytest.raises(TypeError, match="is not supported"):
    t(accum=binary.plus) << 1  # Now okay
    assert t == 2.0
    with pytest.raises(TypeError, match="Mask not allowed for Scalars"):
        t(mask=t) << s

    s << v[1]
    assert s.value == 1
    t = Scalar(float)
    t << v[1]
    assert t.value == 1.0
    t = Scalar(float)
    t() << v[1]
    assert t.value == 1.0
    # with pytest.raises(TypeError, match="Scalar accumulation with extract element"):
    with pytest.raises(TypeError, match="autocompute"):
        t(accum=binary.plus) << v[1]  # Now okay, but autocomputes
    with gb.config.set(autocompute=True):
        t(accum=binary.plus) << v[1]  # Now okay, but autocomputes
    assert t == 2.0


def test_extract_negative_indices(v):
    assert v[-1].new() == 0
    assert compute(v[-v.size].new().value) is None
    assert v[[-v.size]].new().nvals == 0
    assert v[Scalar.from_value(-4)].new() == 1
    w = v[[-1, -3]].new()
    assert w.isequal(Vector.from_coo([0, 1], [0, 2]))
    with pytest.raises(IndexError):
        v[-v.size - 1]
    with pytest.raises(IndexError):
        v[Scalar.from_value(-v.size - 1)]
    with pytest.raises(IndexError):
        v[[-v.size - 1]]


def test_assign(v):
    u = Vector.from_coo([0, 2], [9, 8])
    result = Vector.from_coo([0, 1, 3, 4, 6], [9, 1, 1, 8, 0])
    w = v.dup()
    w[[0, 2, 4]] = u
    assert w.isequal(result)
    w = v.dup()
    w[:5:2] << u
    assert w.isequal(result)
    with pytest.raises(TypeError):
        w[:] << u()
    with pytest.raises(TypeError, match="Invalid type for index: Vector."):
        w[w] = 1


def test_assign_scalar(v):
    result = Vector.from_coo([1, 3, 4, 5, 6], [9, 9, 2, 9, 0])
    w = v.dup()
    w[[1, 3, 5]] = 9
    assert w.isequal(result)
    w = v.dup()
    w[1::2] = 9
    assert w.isequal(result)
    w = Vector.from_coo([0, 1, 2], [1, 1, 1])
    s = Scalar.from_value(9)
    w[0] = s
    assert w.isequal(Vector.from_coo([0, 1, 2], [9, 1, 1]))
    w[:] = s
    assert w.isequal(Vector.from_coo([0, 1, 2], [9, 9, 9]))
    with pytest.raises(TypeError, match="Bad type for arg"):
        w[:] = object()
    with pytest.raises(TypeError, match="Bad type for arg"):
        w[1] = object()
    w << 2
    assert w.isequal(Vector.from_coo([0, 1, 2], [2, 2, 2]))
    w[0] = Scalar(int)
    assert w.isequal(Vector.from_coo([1, 2], [2, 2]))


def test_assign_scalar_mask(v):
    mask = Vector.from_coo([1, 2, 5, 6], [0, 0, 1, 0])
    result = Vector.from_coo([1, 3, 4, 5, 6], [1, 1, 2, 5, 0])
    w = v.dup()
    w[:](mask.V) << 5
    assert w.isequal(result)
    w = v.dup()
    w(mask.V) << 5
    assert w.isequal(result)
    w = v.dup()
    w(mask.V)[:] << 5
    assert w.isequal(result)
    result2 = Vector.from_coo([0, 1, 2, 3, 4, 6], [5, 5, 5, 5, 5, 5])
    w = v.dup()
    w[:](~mask.V) << 5
    assert w.isequal(result2)
    w = v.dup()
    w(~mask.V) << 5
    assert w.isequal(result2)
    w = v.dup()
    w(~mask.V)[:] << 5
    assert w.isequal(result2)
    result3 = Vector.from_coo([1, 2, 3, 4, 5, 6], [5, 5, 1, 2, 5, 5])
    w = v.dup()
    w[:](mask.S) << 5
    assert w.isequal(result3)
    w = v.dup()
    w(mask.S) << 5
    assert w.isequal(result3)
    w = v.dup()
    w(mask.S)[:] << 5
    assert w.isequal(result3)
    result4 = Vector.from_coo([0, 1, 3, 4, 6], [5, 1, 5, 5, 0])
    w = v.dup()
    w[:](~mask.S) << 5
    assert w.isequal(result4)
    w = v.dup()
    w(~mask.S) << Scalar.from_value(5)
    assert w.isequal(result4)
    w = v.dup()
    w(~mask.S)[:] << 5
    assert w.isequal(result4)


def test_subassign(A):
    v = Vector.from_coo([0, 1, 2], [0, 1, 2])
    w = Vector.from_coo([0, 1], [10, 20])
    m = Vector.from_coo([1], [True])
    v[[0, 1]](m.S) << w
    result1 = Vector.from_coo([0, 1, 2], [0, 20, 2])
    assert v.isequal(result1)
    with pytest.raises(DimensionMismatch):
        v[[0, 1]](v.S) << w
    with pytest.raises(DimensionMismatch):
        v[[0, 1]](m.S) << v

    v[[0, 1]](m.S) << 100
    result2 = Vector.from_coo([0, 1, 2], [0, 100, 2])
    assert v.isequal(result2)
    with pytest.raises(DimensionMismatch):
        v[[0, 1]](v.S) << 99
    with pytest.raises(TypeError, match="Mask object must be type Vector"):
        v[[0, 1]](A.S) << 88
    with pytest.raises(TypeError, match="Mask object must be type Vector"):
        v[[0, 1]](A.S) << w

    # It may be nice for these to also raise
    v[[0, 1]](A.S)
    v[0](m.S)
    v[0](v.S, replace=True)


def test_assign_scalar_with_mask():
    v = Vector.from_coo([0, 1, 2], [1, 2, 3])
    m = Vector.from_coo([0, 2], [False, True])
    w1 = Vector.from_coo([0], [50])
    w3 = Vector.from_coo([0, 1, 2], [10, 20, 30])

    v(m.V)[:] << w3
    result = Vector.from_coo([0, 1, 2], [1, 2, 30])
    assert v.isequal(result)

    v(m.V)[:] << 100
    result = Vector.from_coo([0, 1, 2], [1, 2, 100])
    assert v.isequal(result)

    v(m.V, accum=binary.plus)[2] << 1000
    result = Vector.from_coo([0, 1, 2], [1, 2, 1100])
    assert v.isequal(result)

    with pytest.raises(TypeError, match="Single element assign does not accept a submask"):
        v[2](w1.S) << w1

    with pytest.raises(TypeError, match="Single element assign does not accept a submask"):
        v[2](w1.S) << 7

    v[[2]](w1.S) << 7
    result = Vector.from_coo([0, 1, 2], [1, 2, 7])
    assert v.isequal(result)


def test_assign_list():
    v = Vector(int, 4)
    v[[0, 1]] = [2, 3]
    expected = Vector.from_coo([0, 1], [2, 3], size=4)
    assert v.isequal(expected)
    v[::2] = np.arange(2)
    expected = Vector.from_coo([0, 1, 2], [0, 3, 1], size=4)
    assert v.isequal(expected)
    with pytest.raises(TypeError):
        v[0] = [1]
    with pytest.raises(TypeError):
        v()[0] = [1]
    with pytest.raises(ValueError, match="shape mismatch"):
        v[[0, 1]] = [1, 2, 3]
    with pytest.raises(ValueError, match="shape mismatch"):
        v[[0, 1]] = [[1, 2]]
    with pytest.raises(ValueError, match="shape mismatch"):
        v[[0, 1]] = [[1], [2]]
    with pytest.raises(TypeError):
        v[[0, 1]] = [2, object()]


def test_apply(v):
    result = Vector.from_coo([1, 3, 4, 6], [-1, -1, -2, 0])
    w = v.apply(unary.ainv).new()
    assert w.isequal(result)
    with pytest.raises(TypeError, match="apply only accepts UnaryOp with no scalars or BinaryOp"):
        v.apply(semiring.min_plus)


def test_apply_binary(v):
    result_right = Vector.from_coo([1, 3, 4, 6], [False, False, True, False])
    w_right = v.apply(binary.gt, right=1).new()
    w_right2 = v.apply(binary.gt, right=Scalar.from_value(1)).new()
    assert w_right.isequal(result_right)
    assert w_right2.isequal(result_right)
    result_left = Vector.from_coo([1, 3, 4, 6], [1, 1, 0, 2])
    w_left = v.apply(binary.minus, left=2).new()
    w_left2 = v.apply(binary.minus, left=Scalar.from_value(2)).new()
    assert w_left.isequal(result_left)
    assert w_left2.isequal(result_left)
    with pytest.raises(TypeError):
        v.apply(binary.plus, left=v)
    with pytest.raises(TypeError):
        v.apply(binary.plus, right=v)
    with pytest.raises(TypeError, match="Cannot provide both"):
        v.apply(binary.plus, left=1, right=1)
    # accept monoids
    w1 = v.apply(binary.plus, left=1).new()
    w2 = v.apply(monoid.plus, left=1).new()
    w3 = v.apply(monoid.plus, right=1).new()
    assert w1.isequal(w2)
    assert w1.isequal(w3)


def test_apply_empty(v):
    s = Scalar(int, is_cscalar=True)
    with pytest.raises(EmptyObject):
        v.apply(binary.plus, s).new()


def test_apply_indexunary(v):
    idx = [1, 3, 4, 6]
    vr = Vector.from_coo(idx, idx)
    r1 = v.apply(indexunary.index).new()
    r2 = v.apply("index").new()
    r3 = indexunary.index(v).new()
    assert r1.isequal(vr)
    assert r2.isequal(vr)
    assert r3.isequal(vr)

    v2 = Vector.from_coo(idx, [False, False, True, False])
    s2 = Scalar(dtypes.INT64)
    s2.value = 2
    w1 = v.apply("==", s2).new()
    w2 = v.apply(indexunary.valueeq, s2).new()
    w3 = v.apply(select.valueeq, s2).new()
    w4 = indexunary.valueeq(v, s2).new()
    assert w1.isequal(v2)
    assert w2.isequal(v2)
    assert w3.isequal(v2)
    assert w4.isequal(v2)
    with pytest.raises(TypeError, match="left"):
        v.apply(indexunary.valueeq, left=s2)


def test_indexunary_helpers(v):
    assert indexunary.value(v >= 2).new().isequal(v.apply(indexunary.valuege, 2).new())
    assert indexunary.row(v < 4).new().isequal(v.apply(indexunary.rowle, 3).new())
    assert indexunary.index is indexunary.rowindex  # an operator, not a helper


def test_select(v):
    result = Vector.from_coo([1, 3], [1, 1], size=7)
    w1 = v.select(select.valueeq, 1).new()
    w2 = v.select("==", 1).new()
    w3 = select.rowle(v, 3).new()
    w4 = v.select("index<=", 3).new()
    w5 = select.value(v == 1).new()
    w6 = select.index(v < 4).new()
    assert w1.isequal(result)
    assert w2.isequal(result)
    assert w3.isequal(result)
    assert w4.isequal(result)
    assert w5.isequal(result)
    assert w6.isequal(result)
    with pytest.raises(TypeError, match="thunk"):
        v.select(select.valueeq, object())
    w7 = v.select("==").new()
    expected = Vector.from_coo([6], 0)
    assert w7.isequal(expected)
    w8 = select.index(v >= 4).new()
    expected = Vector.from_coo([4, 6], [2, 0], size=7)
    assert w8.isequal(expected)
    # The index is compared with the bound given, not with 300 typed as INT8 (infinity)
    w = Vector.from_coo([0, 200, 399], 1, dtype=dtypes.INT8, size=400)
    assert select.index(w < 300).new().to_coo()[0].tolist() == [0, 200]
    assert select.index(w >= 300).new().to_coo()[0].tolist() == [399]
    assert select.index(w > 2.5).new().to_coo()[0].tolist() == [200, 399]


@autocompute
def test_select_bools_and_masks(v):
    # Select with boolean and masks
    result = Vector.from_coo([1, 3], [1, 1], size=7)
    w7 = v.select((v == 1).new()).new()
    assert w7.isequal(result)
    w7b = v.select(v == 1).new()  # we rewrite!
    assert w7b.isequal(result)
    w7c = v.select(~(v != 1)).new()
    assert w7c.isequal(result)
    w8 = v.select(w7.S).new()
    assert w8.isequal(result)
    w7[4] = 0
    w9 = v.select(w7.V).new()
    assert w9.isequal(result)
    with pytest.raises(TypeError, match="thunk"):
        v.select(w7.V, 777)
    with pytest.raises(TypeError, match="thunk"):
        v.select(v == 1, 777)
    with pytest.raises(TypeError):
        v.select(v.outer(v).new().S)
    # Make sure we use `replace`
    w9 << 1
    w9 << v.select(w7.V)
    assert w9.isequal(result)
    # and with masks
    w9 << 1
    w9[1] = 0
    w9(w9.V) << v.select(w7.V)
    result2 = Vector.from_coo([1, 3], [0, 1], size=7)
    assert w9.isequal(result2)
    w9 << 1
    w9[1] = 0
    w9(w9.V, replace=True) << v.select(w7.V)
    del result2[1]
    assert w9.isequal(result2)
    w9 << 1
    w9[1] = 0
    w9(w9.V, binary.plus) << v.select(w7.V)
    w8 << 1
    w8[1] = 0
    w8(w8.V, binary.plus) << v.dup(mask=w7.V)
    assert w8.isequal(w9)
    w9 << 1
    w9(binary.plus) << v.select(w7.V)
    w8 << 1
    w8(binary.plus) << v.dup(mask=w7.V)
    assert w8.isequal(w9)


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.slow
def test_indexunary_udf(v):
    def twox_minusthunk(x, row, col, thunk):  # pragma: no cover (numba)
        return 2 * x - thunk

    indexunary.register_new("twox_minusthunk", twox_minusthunk, lazy=True)
    assert hasattr(indexunary, "twox_minusthunk")
    assert not hasattr(select, "twox_minusthunk")
    with pytest.raises(ValueError, match="SelectOp must have BOOL return type"):
        select.register_anonymous(twox_minusthunk)
    with pytest.raises(TypeError, match="must be a function"):
        select.register_anonymous(object())
    expected = Vector.from_coo([1, 3, 4, 6], [-2, -2, 0, -4], size=7)
    result = indexunary.twox_minusthunk(v, 4).new()
    assert result.isequal(expected)
    assert pickle.loads(pickle.dumps(indexunary.triu)) is indexunary.triu
    assert indexunary.twox_minusthunk[int]._numba_func(1, 2, 3, 4) == twox_minusthunk(1, 2, 3, 4)
    assert indexunary.twox_minusthunk[int].orig_func is twox_minusthunk
    delattr(indexunary, "twox_minusthunk")

    def ii(x, idx, _, thunk):  # pragma: no cover (numba)
        return idx // 2 >= thunk

    def iin(n):
        def inner(x, idx, _, thunk):  # pragma: no cover (numba)
            return idx // n >= thunk

        return inner

    select.register_new("ii", ii, lazy=True)
    select.register_new("iin", iin, parameterized=True)
    assert "ii" in dir(select)
    assert "ii" in dir(indexunary)
    assert hasattr(select, "ii")
    assert hasattr(indexunary, "ii")
    ii_apply = indexunary.register_anonymous(ii)
    expected = Vector.from_coo([1, 3, 4, 6], [False, False, True, True], size=7)
    result = ii_apply(v, 2).new()
    assert result.isequal(expected)
    result = v.apply(indexunary.iin(2), 2).new()
    assert result.isequal(expected)
    result = v.apply(indexunary.register_anonymous(iin, parameterized=True)(2), 2).new()
    assert result.isequal(expected)

    ii_select = select.register_anonymous(ii)
    expected = Vector.from_coo([4, 6], [2, 0], size=7)
    result = ii_select(v, 2).new()
    assert result.isequal(expected)
    result = v.select(select.iin(2), 2).new()
    assert result.isequal(expected)
    result = v.select(select.register_anonymous(iin, parameterized=True)(2), 2).new()
    assert result.isequal(expected)
    delattr(indexunary, "ii")
    delattr(select, "ii")
    delattr(indexunary, "iin")
    delattr(select, "iin")
    with pytest.raises(UdfParseError, match="Unable to parse function using Numba"):
        indexunary.register_new("bad", lambda x, row, col, thunk: result)  # pragma: no branch


def test_reduce(v):
    s = v.reduce(monoid.plus).new()
    assert s == 4
    assert s.dtype == dtypes.INT64
    assert v.reduce(binary.plus).new() == 4
    with pytest.raises(TypeError, match="Expected type: Monoid"):
        v.reduce(binary.minus)
    with pytest.raises(TypeError, match="to get the Monoid"):
        v.reduce(semiring.plus_times)
    with pytest.raises(TypeError, match="part of a Monoid for BOOL datatype"):
        v.reduce(binary.plus[bool])

    # Test accum
    s(accum=binary.times) << v.reduce(monoid.plus)
    assert s == 16
    # Test default for non-bool
    assert v.reduce().new() == 4
    # Test default for bool
    b1 = Vector.from_coo([0, 1], [True, False])
    with pytest.raises(KeyError, match="plus does not work"):
        # KeyError here is kind of weird
        b1.reduce()
    # v is not empty, so it shouldn't matter how we reduce
    for allow_empty, is_cscalar in itertools.product([True, False], [True, False]):
        t = v.reduce(allow_empty=allow_empty).new(is_cscalar=is_cscalar)
        assert t == 4


def test_reduce_empty():
    w = Vector(int, 5)
    s = Scalar.from_value(16)
    s(accum=binary.times) << w.reduce(monoid.plus, allow_empty=True)
    assert s == 16
    s(accum=binary.times) << w.reduce(monoid.plus, allow_empty=False)
    assert s == 0
    assert w.reduce(monoid.plus, allow_empty=True).new().is_empty
    assert w.reduce(monoid.plus, allow_empty=False).new() == 0
    assert w.reduce(agg.sum, allow_empty=True).new().is_empty
    assert w.reduce(agg.sum, allow_empty=False).new() == 0
    assert w.reduce(agg.mean, allow_empty=True).new().is_empty
    with pytest.raises(ValueError, match="allow_empty=False not allowed when using Aggregators"):
        w.reduce(agg.mean, allow_empty=False)


def test_reduce_agg(v):
    s = v.reduce(agg.sum).new()
    assert s.dtype == "INT64"
    assert s == 4
    s = v.reduce(agg.sum[float]).new()
    assert s.dtype == "FP64"
    assert s == 4
    assert v.reduce(agg.prod).new() == 0
    assert v.reduce(agg.count).new() == 4
    assert v.reduce(agg.count_nonzero).new() == 3
    assert v.reduce(agg.count_zero).new() == 1
    assert v.reduce(agg.sum_of_squares).new() == 6
    assert v.reduce(agg.hypot).new().isclose(6**0.5)
    assert v.reduce(agg.logaddexp).new().isclose(np.log(1 + 2 * np.e + np.e**2))
    assert v.reduce(agg.logaddexp2).new().isclose(np.log2(9))
    assert v.reduce(agg.mean).new() == 1
    assert v.reduce(agg.peak_to_peak).new() == 2
    assert v.reduce(agg.varp).new().isclose(0.5)
    assert v.reduce(agg.vars).new().isclose(2 / 3)
    assert v.reduce(agg.stdp).new().isclose(0.5**0.5)
    assert v.reduce(agg.stds).new().isclose((2 / 3) ** 0.5)
    assert v.reduce(agg.L0norm).new() == 3
    assert v.reduce(agg.L1norm).new() == 4
    assert v.reduce(agg.L2norm).new().isclose(6**0.5)
    assert v.reduce(agg.Linfnorm).new() == 2
    assert v.reduce(agg.exists).new() == 1
    w = binary.plus(v, 1).new()
    assert w.reduce(agg.geometric_mean).new().isclose(12**0.25)
    assert w.reduce(agg.harmonic_mean).new().isclose(12 / 7)

    silly = agg.Aggregator(
        "silly",
        composite=[agg.varp, agg.stdp],
        finalize=lambda x, y, opts: binary.times(x & y),
        types=[agg.varp],
    )
    s = v.reduce(silly).new()
    assert s.isclose(0.5**1.5)

    s = Vector(int, size=5).reduce(silly).new()
    assert s.is_empty


def test_reduce_agg_count_is_int64(v):
    """Aggregators that count should default to INT64 return dtype."""
    assert v.dtype == dtypes.INT64
    res = v.reduce(agg.count).new()
    assert res.dtype == dtypes.INT64
    assert res == 4
    res = v.dup(dtypes.INT8).reduce(agg.count).new()
    assert res.dtype == dtypes.INT64
    assert res == 4
    # Allow return dtype to be specified
    res = v.dup(dtypes.INT8).reduce(agg.count[dtypes.INT16]).new()
    assert res.dtype == dtypes.INT16
    assert res == 4


def test_reduce_agg_count_exists_outputs(v):
    """``agg.count`` and ``agg.exists`` on a Vector store like any other reduce.

    They accumulate, store into a C scalar, return empty on an empty Vector, and wrap a
    count in a narrow type such as INT8.
    """
    empty = Vector(int, size=7)
    assert empty.reduce(agg.count).new().is_empty
    assert empty.reduce(agg.exists).new().is_empty
    s = Scalar.from_value(10, is_cscalar=True)
    s(accum=binary.plus) << v.reduce(agg.count)
    assert s == 14
    s(accum=binary.plus) << empty.reduce(agg.count)
    assert s == 14
    for is_cscalar in [True, False]:
        g = Scalar.from_value(10, is_cscalar=is_cscalar)
        g << empty.reduce(agg.exists)
        assert g.is_empty
    # Accumulate the result of a semiring and of a composite aggregator too
    t = Scalar.from_value(1.0)
    t(accum=binary.plus) << v.reduce(agg.sum_of_squares)
    t(accum=binary.plus) << v.reduce(agg.mean)
    assert t == 1 + 6 + 1
    # Counting in INT8 wraps, as summing ones in INT8 does
    w = Vector.from_coo(np.arange(300), 1, size=300)
    assert w.reduce(agg.count[dtypes.INT8]).new() == 300 - 256
    c = Scalar(dtypes.INT8, is_cscalar=True)
    c << w.reduce(agg.count)
    assert c == 300 - 256
    result = w.reduce(agg.exists[dtypes.BOOL]).new()
    assert result.dtype == dtypes.BOOL
    assert result.value
    assert w.reduce(agg.mean).new() == 1


@pytest.mark.parametrize(("dtype", "big"), [("FP32", 2.0**65), ("FP64", 2.0**511)])
def test_sample_variance_of_large_values(dtype, big):
    """The square of the sum overflows here, and the sum of the squares does not."""
    v = Vector.from_coo(range(4), [big, 0, big, 0], dtype=dtype)
    assert v.reduce(agg.stds).new().isclose(big / 3**0.5, rel_tol=1e-6)
    A = v._as_matrix()
    assert A.reduce_columnwise(agg.stds).new()[0].new().isclose(big / 3**0.5, rel_tol=1e-6)


def test_reduce_agg_logaddexp2_integers():
    """logaddexp2 on integers computes 2**x in floating point, as on floats."""
    v = Vector.from_coo([0, 1], [-1, -1])
    assert v.reduce(agg.logaddexp2).new() == 0
    v = Vector.from_coo([0, 1], [70, 70])
    assert v.reduce(agg.logaddexp2).new() == 71
    assert v.reduce(agg.logaddexp2).new() == v.dup(float).reduce(agg.logaddexp2).new()


def test_reduce_agg_sum_of_inverses_rounding():
    """sum_of_inverses gives the correctly rounded 1 / x, with infinities at zeros."""
    # `pow(x, -1.0)` from some C libraries is one ulp off for this x
    x = -1.545487201832955
    assert Vector.from_coo([0], [x]).reduce(agg.sum_of_inverses).new().value == 1 / x
    assert Vector.from_coo([0, 1], [2, 4]).reduce(agg.sum_of_inverses).new() == 0.75
    assert Vector.from_coo([0], [0]).reduce(agg.sum_of_inverses).new() == np.inf
    assert Vector.from_coo([0], [-0.0]).reduce(agg.sum_of_inverses).new() == -np.inf
    if dtypes._supports_complex:
        result = Vector.from_coo([0, 1], [2j, 1 + 1j]).reduce(agg.sum_of_inverses).new()
        assert result.dtype == dtypes.FC64
        assert result.isclose(0.5 - 1j)


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "INT64", "FP32", "FP64", "FC64"])
def test_reduce_agg_norms(dtype):
    """L1norm and Linfnorm on each kind of number match numpy, on a Vector and a Matrix."""
    if dtype == "FC64" and not dtypes._supports_complex:
        pytest.skip("no complex dtypes")
    values = {
        "BOOL": [True, False, True, True, False, True],
        # abs(-128) is -128 in INT8, as in numpy
        "INT8": [-128, 5, -7, 0, 100, -1],
        "UINT8": [255, 5, 7, 0, 3, 1],
        "INT64": [-(2**40), 5, -7, 0, 3, -1],
        "FP32": [-np.inf, 2.5, -7.25, -0.0, 3.0, -1.0],
        "FP64": [-1e300, 2.5, -7.25, -0.0, 3.0, -1.0],
        "FC64": [-3 + 4j, 2.5, -7.25j, 0, 1 + 1j, -1],
    }[dtype]
    npvals = np.array(values, dtype=dtypes.lookup_dtype(dtype).np_type)
    v = Vector.from_coo(np.arange(6), npvals, dtype=dtype)
    A = Matrix.from_coo([0, 0, 0, 2, 2, 2], [0, 1, 2, 0, 1, 3], npvals, dtype=dtype, nrows=3)
    absvals = np.abs(npvals)
    norms = [(agg.Linfnorm, np.fmax.reduce)]
    if dtype != "BOOL":
        # Sums wrap in the type, as in GraphBLAS: 255 + 5 + 7 is 11 in UINT8
        norms.append((agg.L1norm, lambda x: np.add.reduce(x, dtype=x.dtype)))
    for aggr, npfunc in norms:
        if dtype == "FC64" and not supports_udfs:
            # Without Numba, Linfnorm has no complex type and L1norm returns complex
            continue
        expected = npfunc(absvals)
        assert v.reduce(aggr).new().isclose(expected)
        assert A.reduce_scalar(aggr).new().isclose(expected)
        rowwise = A.reduce_rowwise(aggr).new()
        assert rowwise.dtype == absvals.dtype
        assert rowwise.isclose(Vector.from_coo([0, 2], [npfunc(absvals[:3]), npfunc(absvals[3:])]))
        columnwise = A.T.reduce_columnwise(aggr).new()
        assert columnwise.isclose(rowwise)
    if dtype == "FP64":
        # NaN propagates through the sum; the max monoid skips it
        v[2] = np.nan
        assert np.isnan(v.reduce(agg.L1norm).new().value)
        assert v.reduce(agg.Linfnorm).new() == 1e300


def test_reduce_agg_all_nan_and_negative_zero():
    """Linfnorm of only NaN is NaN, and sum_of_inverses of only -inf is -0.0.

    The Vector and the row results of the Matrix are bitmap, where a reduce to a Scalar in
    SuiteSparse starts from the identity and would give -inf and +0.0.
    """
    v = Vector.from_coo([0, 2, 4, 6], [np.nan] * 4, size=8)
    assert np.isnan(v.reduce(agg.Linfnorm).new().value)
    rows, cols = [0, 0, 2, 3], [0, 1, 1, 3]
    A = Matrix.from_coo(rows, cols, [np.nan] * 4, nrows=4, ncols=4)
    assert np.isnan(A.reduce_scalar(agg.Linfnorm).new().value)
    A = Matrix.from_coo(rows, cols, [-np.inf] * 4, nrows=4, ncols=4)
    result = A.reduce_scalar(agg.sum_of_inverses).new().value
    assert result == 0
    assert np.signbit(result)


def test_reduce_agg_empty_iso():
    """Each aggregator returns an empty Scalar for an iso Vector or Matrix with a dimension of 0.

    In SuiteSparse, a product over an inner dimension of 0 with iso operands can return an entry.
    """
    v = Vector("UINT8", size=0)
    v[...] = 5
    A = Matrix("UINT8", nrows=0, ncols=4)
    A[...] = 5
    B = Matrix("UINT8", nrows=3, ncols=0)
    B[...] = 5
    for attr, aggr in op_items(agg):
        if not isinstance(aggr, agg.Aggregator):
            continue
        assert compute(v.reduce(aggr).new().value) is None
        if attr not in {"argmin", "argmax", "first_index", "last_index"}:
            for M in [A, A.T, B, B.T]:
                assert compute(M.reduce_scalar(aggr).new().value) is None


def test_reduce_agg_vector_apply():
    """The aggregators that reduce a Vector with an apply and then a reduce match numpy.

    So do Linfnorm, L1norm on integers, the composites built on ``sum_of_squares``, and
    ``logaddexp`` reduced with one dot product instead.
    """
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(10000)
    v = Vector.from_dense(vals)
    assert v.reduce(agg.sum_of_squares).new().isclose(np.sum(vals**2))
    assert v.reduce(agg.hypot).new().isclose(np.sqrt(np.sum(vals**2)))
    assert v.reduce(agg.logaddexp).new().isclose(np.logaddexp.reduce(vals))
    assert v.reduce(agg.logaddexp2).new().isclose(np.logaddexp2.reduce(vals))
    # The same recipe without `vector_apply` reduces with one dot product, `init.T @ v`
    dot_logaddexp = agg.Aggregator(
        "dot_logaddexp",
        initval=np.e,
        semiring=semiring.plus_pow,
        switch=True,
        semiring2=semiring.plus_first,
        finalize=unary.log,
    )
    assert v.reduce(dot_logaddexp).new().isclose(np.logaddexp.reduce(vals))
    assert v.reduce(agg.Linfnorm).new() == np.abs(vals).max()
    assert v.reduce(agg.varp).new().isclose(np.var(vals))
    assert v.reduce(agg.stds).new().isclose(np.std(vals, ddof=1))
    assert v.reduce(agg.root_mean_square).new().isclose(np.sqrt(np.mean(vals**2)))
    s = Scalar(float, is_cscalar=True)
    s << v.reduce(agg.hypot)
    assert s.isclose(np.sqrt(np.sum(vals**2)))
    ints = rng.integers(-1000, 1000, 10000)
    w = Vector.from_dense(ints)
    assert w.reduce(agg.sum_of_squares).new() == np.sum(ints**2)
    assert w.reduce(agg.Linfnorm).new() == np.abs(ints).max()
    assert w.reduce(agg.L1norm).new() == np.abs(ints).sum()


def test_reduce_agg_sum_of_squares_is_exact():
    x = 3037000499  # x**2 is inexact in FP64
    A = Matrix.from_coo([0, 0, 1], [0, 1, 1], [x, 2, 3])
    v = A[0, :].new()
    assert v.reduce(agg.sum_of_squares).new() == x**2 + 4
    assert A.reduce_rowwise(agg.sum_of_squares).new().to_coo()[1].tolist() == [x**2 + 4, 9]
    assert A.T.reduce_rowwise(agg.sum_of_squares).new().to_coo()[1].tolist() == [x**2, 13]
    assert A.reduce_columnwise(agg.sum_of_squares).new().to_coo()[1].tolist() == [x**2, 13]
    assert A.reduce_scalar(agg.sum_of_squares).new() == x**2 + 13
    w = Vector.from_coo([0, 1], [100, 100], dtype="INT8")
    for op in [agg.sum_of_squares, agg.sum_of_squares["FP64"]]:
        assert w.reduce(op).new() == 20_000
        assert Vector("INT8", 2).reduce(op).new().is_empty
    s = Scalar(int, is_cscalar=True)
    s << v.reduce(agg.sum_of_squares)
    assert s == x**2 + 4
    r = Vector.from_coo([0, 1], [1, 1])
    r(v.S, accum=binary.plus) << A.reduce_rowwise(agg.sum_of_squares)
    assert r.to_coo()[1].tolist() == [x**2 + 5, 10]


@pytest.mark.skipif("not dtypes._supports_complex")
def test_reduce_agg_composite_real_result_of_complex():
    """A composite aggregator with a real result still reduces complex values as complex."""
    mean_abs = agg.Aggregator(
        "mean_abs",
        composite=[agg.count, agg.L1norm],
        finalize=lambda c, x, opts: binary.truediv(x & c),
        types=[unary.abs],
    )
    v = Vector.from_coo([0, 1], [3 + 4j, 1j])
    result = v.reduce(mean_abs).new()
    assert result.dtype == "FP64"
    assert result == 3


def test_reduce_agg_argminmax(v):
    assert v.reduce(agg.argmin).new() == 6
    assert v.reduce(agg.argmax).new() == 4
    for size in [4, 0]:
        empty = Vector(int, size=size)
        for aggr in [agg.argmin, agg.argmax, agg.first_index, agg.last_index]:
            assert empty.reduce(aggr).new().is_empty

    silly = agg.Aggregator(
        "silly",
        composite=[agg.argmin, agg.argmax],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.argmin],
    )
    s = v.reduce(silly).new()
    assert s == 10


def test_reduce_agg_firstlast(v):
    for size in [4, 0]:
        empty = Vector(int, size=size)
        assert empty.reduce(agg.first).new().is_empty
        assert empty.reduce(agg.last).new().is_empty

    assert v.reduce(agg.first).new() == 1
    assert v.reduce(agg.last).new() == 0
    # The string "first" is the Aggregator, since `binary.first` has no Monoid
    assert v.reduce("first").new() == 1
    assert v.reduce("last").new() == 0

    silly = agg.Aggregator(
        "silly",
        composite=[agg.first, agg.last],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.first],
    )
    s = v.reduce(silly).new()
    assert s == 1
    for size in [4, 0]:
        assert Vector(int, size=size).reduce(silly).new().is_empty


def test_reduce_agg_firstlast_index(v):
    assert v.reduce(agg.first_index).new() == 1
    assert v.reduce(agg.last_index).new() == 6

    silly = agg.Aggregator(
        "silly",
        composite=[agg.first_index, agg.last_index],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.first_index],
    )
    s = v.reduce(silly).new()
    assert s == 7


def test_reduce_agg_position_int32_large():
    """Positions of 2**31 or more come back exact when the values are INT32."""
    big = 2**40
    v = Vector.from_coo([big, big + 5], [7, 3], dtype="INT32", size=2**41)
    for aggr, expected in [
        (agg.first_index, big),
        (agg.last_index, big + 5),
        (agg.argmin, big + 5),
        (agg.argmax, big),
    ]:
        result = v.reduce(aggr).new()
        assert result.dtype == dtypes.INT64
        assert result == expected
    assert v.reduce(agg.first).new() == 7
    assert v.reduce(agg.last).new() == 3


def test_reduce_agg_position_accum(v):
    """The position aggregators accumulate into a Scalar."""
    for aggr in [agg.argmin, agg.argmax, agg.first, agg.last, agg.first_index, agg.last_index]:
        expected = v.reduce(aggr).new().value + 10
        for is_cscalar in [True, False]:
            s = Scalar.from_value(10, is_cscalar=is_cscalar)
            s(accum=binary.plus) << v.reduce(aggr)
            assert s == expected


def test_reduce_agg_strings(v):
    """A string names the Aggregator when the BinaryOp of that name has no Monoid."""
    assert v.reduce("hypot").new() == v.reduce(agg.hypot).new()
    assert v.reduce("first_index").new() == v.reduce(agg.first_index).new()
    # `binary.max` has a Monoid
    assert v.reduce("max").new() == v.reduce(monoid.max).new()


def test_reduce_agg_empty():
    """Each aggregator returns an empty result on an empty Vector, which empties a Scalar."""
    for size in [3, 0]:
        v = Vector("UINT8", size=size)
        for attr, aggr in op_items(agg):
            if not isinstance(aggr, agg.Aggregator):
                continue
            s = v.reduce(aggr).new(name=attr)
            assert compute(s.value) is None
            for is_cscalar in [True, False]:
                t = Scalar.from_value(1, dtype=s.dtype, is_cscalar=is_cscalar)
                t << v.reduce(aggr)
                assert t.is_empty


def test_reduce_coerce_dtype(v):
    assert v.dtype == dtypes.INT64
    s = v.reduce().new(dtype=float)
    assert s == 4.0
    assert s.dtype == dtypes.FP64
    t = Scalar(float)
    t << v.reduce(monoid.plus)
    assert t == 4.0
    t = Scalar(float)
    t() << v.reduce(monoid.plus)
    assert t == 4.0
    t(accum=binary.times) << v.reduce(monoid.plus)
    assert t == 16.0
    assert v.reduce(monoid.plus[dtypes.UINT64]).new() == 4
    # Make sure we accumulate as a float, not int
    t.value = 1.23
    t(accum=binary.plus) << v.reduce()
    assert t == 5.23


@autocompute
def test_reduce_call_agg(v):
    assert agg.sum(v) == 4
    assert agg.sum(v + v) == 8  # handles expression
    result = agg.max[float](v).new()  # typed agg is callable too
    assert result.dtype == "FP64"
    assert result == 2
    with pytest.raises(ValueError, match="rowwise"):
        agg.sum(v, rowwise=True)
    with pytest.raises(ValueError, match="columnwise"):
        agg.sum(v, columnwise=True)
    with pytest.raises(TypeError):
        agg.sum(7)


def test_simple_assignment(v):
    # w[:] = v
    w = Vector(v.dtype, v.size)
    w << v
    assert w.isequal(v)


def test_isequal(v):
    assert v.isequal(v)
    u = Vector.from_coo([1], [1])
    assert not u.isequal(v)
    u2 = Vector.from_coo([1], [1], size=7)
    assert not u2.isequal(v)
    u3 = Vector.from_coo([1, 3, 4, 6], [1.0, 1.0, 2.0, 0.0])
    assert not u3.isequal(v, check_dtype=True), "different datatypes are not equal"
    u4 = Vector.from_coo([1, 3, 4, 6], [1.0, 1 + 1e-9, 1.999999999999, 0.0])
    assert not u4.isequal(v)
    u5 = Vector.from_coo([1, 3, 4, 5], [1.0, 1.0, 2.0, 3], size=u4.size)
    assert not u4.isequal(u5)


@pytest.mark.slow
def test_isclose(v):
    assert v.isclose(v)
    u = Vector.from_coo([1], [1])  # wrong size
    assert not u.isclose(v)
    u2 = Vector.from_coo([1], [1], size=7)  # missing values
    assert not u2.isclose(v)
    u3 = Vector.from_coo([1, 2, 3, 4, 6], [1, 1, 1, 2, 0], size=7)  # extra values
    assert not u3.isclose(v)
    u4 = Vector.from_coo([1, 3, 4, 6], [1.0, 1.0, 2.0, 0.0])
    assert not u4.isclose(v, check_dtype=True), "different datatypes are not equal"
    u5 = Vector.from_coo([1, 3, 4, 6], [1.0, 1 + 1e-9, 1.999999999999, 0.0])
    assert u5.isclose(v)
    u6 = Vector.from_coo([1, 3, 4, 6], [1.0, 1 + 1e-4, 1.99999, 0.0])
    assert u6.isclose(v, rel_tol=1e-3)
    # isclose should consider `inf == inf`
    u7 = Vector.from_coo([1, 3], [-np.inf, np.inf])
    assert u7.isclose(u7, rel_tol=1e-8)
    u4b = Vector.from_coo([1, 3, 4, 5], [1.0, 1.0, 2.0, 0.0], size=u4.size)
    assert not u4.isclose(u4b)


def test_isclose_infinity():
    # As in math.isclose, an infinity is close only to itself. Regression: it was close to
    # every number (abs(inf - y) is inf, and so is rel_tol * inf), with Numba and without.
    from graphblas.core.vector import _isclose_recipe

    values = [math.inf, -math.inf, 1.0, 0.0, math.nan]
    for x, y in itertools.product(values, repeat=2):
        left = Vector.from_coo([0, 2], [x, 5.0], size=3)
        right = Vector.from_coo([0, 2], [y, 5.0], size=3)
        for abs_tol in [0.0, math.inf]:
            expected = math.isclose(x, y, rel_tol=1e-7, abs_tol=abs_tol)
            if supports_udfs:
                assert left.isclose(right, abs_tol=abs_tol) is expected, (x, y)
            assert _isclose_recipe(left, right, 1e-7, abs_tol) is expected, (x, y)


# (x's dtype, y's dtype, x, y, rel_tol): cases where x - y or abs(x) wraps in an integer
# type, which made at least one of isclose's paths wrong. The values are far enough apart
# (or exactly on the tolerance) that FP64 gives math.isclose's answer too.
ISCLOSE_WRAPPING_CASES = [
    ("UINT64", "UINT64", 0, 2**64 - 1, 1e-7),
    ("UINT64", "UINT64", 2**63, 2**64 - 1, 1e-7),
    ("UINT32", "UINT32", 5, 6, 0.5),
    ("UINT8", "UINT8", 5, 6, 0.5),
    ("UINT8", "UINT64", 0, 2**64 - 1, 1e-7),
    ("INT64", "INT64", -(2**63), 2**63 - 1, 1e-7),
    ("INT64", "INT64", -(2**63), 0, 1.0),
    ("INT8", "INT8", -128, 127, 0.5),
    ("INT8", "INT8", -128, 0, 1.0),
    ("INT8", "INT64", 0, -(2**63), 1e-7),
    ("INT8", "UINT64", -1, 2**64 - 1, 1e-7),
]


def test_isclose_integers_do_not_wrap():
    from graphblas.core.vector import _isclose_recipe

    for xtype, ytype, x, y, rel_tol in ISCLOSE_WRAPPING_CASES:
        expected = math.isclose(x, y, rel_tol=rel_tol)
        for (lt, lv), (rt, rv) in [((xtype, x), (ytype, y)), ((ytype, y), (xtype, x))]:
            left = Vector.from_coo([0, 2], [lv, 5], dtype=lt, size=3)
            right = Vector.from_coo([0, 2], [rv, 5], dtype=rt, size=3)
            if supports_udfs:
                assert left.isclose(right, rel_tol=rel_tol) is expected, (lt, lv, rt, rv)
            assert _isclose_recipe(left, right, rel_tol, 0.0) is expected, (lt, lv, rt, rv)


@pytest.mark.skipif("not dtypes._supports_complex")
def test_isclose_complex():
    # Regression: without Numba, isclose kept only the real part of x - y, so 0 was close
    # to 1j
    from graphblas.core.vector import _isclose_recipe

    values = [0j, 1j, -1j, 1 + 1j, 3 + 4j, 3 + 4.000001j]
    for x, y in itertools.product(values, repeat=2):
        expected = cmath.isclose(x, y, rel_tol=1e-6)
        left = Vector.from_coo([0, 2], [x, 5], dtype="FC64", size=3)
        right = Vector.from_coo([0, 2], [y, 5], dtype="FC64", size=3)
        if supports_udfs:
            assert left.isclose(right, rel_tol=1e-6) is expected, (x, y)
        assert _isclose_recipe(left, right, 1e-6, 0.0) is expected, (x, y)
    # abs(x) and abs(y) are computed in the type of x - y, here FC64. Regression: abs(1 + 1j)
    # in FC32 is smaller than in FC64, so this case, exactly on the tolerance, was not close
    left = Vector.from_coo([0], [0.0])
    right = Vector.from_coo([0], [1 + 1j], dtype="FC32")
    expected = cmath.isclose(0.0, complex(np.complex64(1 + 1j)), rel_tol=1.0)
    assert expected
    if supports_udfs:
        assert left.isclose(right, rel_tol=1.0) is expected
    assert _isclose_recipe(left, right, 1.0, 0.0) is expected


def test_binary_op(v):
    v2 = v.dup()
    v2[1] = 0
    w = v.ewise_mult(v2, binary.gt).new()
    result = Vector.from_coo([1, 3, 4, 6], [True, False, False, False])
    assert w.dtype == "BOOL"
    assert w.isequal(result)


def test_accum_must_be_binaryop(v):
    # THIS IS NOW OKAY
    w1 = v.dup()
    w1(accum=monoid.plus) << v.ewise_mult(v)
    w2 = v.dup()
    w2(accum=binary.plus) << v.ewise_mult(v)
    assert w1.isequal(w2)
    with pytest.raises(TypeError, match="Expected type: BinaryOp"):
        v(accum=semiring.min_plus)


def test_mask_must_be_value_or_structure(v):
    with pytest.raises(TypeError):
        v(mask=v) << v.ewise_mult(v)
    with pytest.raises(TypeError):
        v(mask=object()) << v.ewise_mult(v)


def test_incompatible_shapes(A, v):
    u = v[:-1].new()
    with pytest.raises(DimensionMismatch):
        A.mxv(u)
    with pytest.raises(DimensionMismatch):
        u.vxm(A)
    with pytest.raises(DimensionMismatch):
        u.ewise_add(v)
    with pytest.raises(DimensionMismatch):
        u.ewise_mult(v)


def test_del(capsys):
    # Exceptions in __del__ are printed to stderr
    import gc

    # shell_v does not have `gb_obj` attribute
    shell_v = object.__new__(Vector)
    del shell_v
    # v has `gb_obj` of NULL
    v = Vector.from_coo([0, 1], [0, 1])
    gb_obj = v.gb_obj
    v.gb_obj = gb.core.NULL
    del v
    # let's clean up so we don't have a memory leak
    v2 = object.__new__(Vector)
    v2.gb_obj = gb_obj
    del v2
    gc.collect()
    captured = capsys.readouterr()
    assert not captured.out
    assert not captured.err


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
@pytest.mark.parametrize("methods", [("export", "import"), ("unpack", "pack")])
def test_ss_import_export(v, do_iso, methods):
    if do_iso:
        v(v.S) << 1
    v1 = v.dup()
    out_method, in_method = methods
    if out_method == "export":
        d = getattr(v1.ss, out_method)("sparse", give_ownership=True)
    else:
        d = getattr(v1.ss, out_method)("sparse")
    if do_iso:
        assert_array_equal(d["values"], [1])
    else:
        assert_array_equal(d["values"], [1, 1, 2, 0])
    assert d["size"] == 7
    assert_array_equal(d["indices"], [1, 3, 4, 6])
    if in_method == "import":
        w1 = Vector.ss.import_any(**d)
        assert w1.isequal(v)
        assert w1.ss.is_iso is do_iso
    else:
        v1.ss.pack_any(**d)
        assert v1.isequal(v)
        assert v1.ss.is_iso is do_iso

    v2 = v.dup()
    d = getattr(v2.ss, out_method)("bitmap")
    if do_iso:
        assert_array_equal(d["values"], [1])
    else:
        assert_array_equal(d["values"][d["bitmap"]], [1, 1, 2, 0])
    assert d["nvals"] == 4
    assert len(d["bitmap"]) == 7
    assert_array_equal(d["bitmap"], [0, 1, 0, 1, 1, 0, 1])
    if in_method == "import":
        w2 = Vector.ss.import_any(**d)
        assert w2.isequal(v)
        assert w2.ss.is_iso is do_iso
    else:
        v2.ss.pack_any(**d)
        assert v2.isequal(v)
        assert v2.ss.is_iso is do_iso
    del d["nvals"]
    if in_method == "import":
        w2b = Vector.ss.import_any(**d)
        assert w2b.isequal(v)
        assert w2b.ss.is_iso is do_iso
    else:
        v2.ss.pack_any(**d)
        assert v2.isequal(v)
        assert v2.ss.is_iso is do_iso
    d["bitmap"] = np.concatenate([d["bitmap"], d["bitmap"]])
    if in_method == "import":
        w2c = Vector.ss.import_any(**d)
        if not do_iso:
            assert w2c.isequal(v)
        else:
            assert w2c.size == 2 * v.size
            assert w2c.nvals == 2 * v.nvals
        assert w2c.ss.is_iso is do_iso
    else:
        v2.ss.pack_any(**d)
        assert v2.isequal(v)
        assert v2.ss.is_iso is do_iso

    v3 = Vector.from_coo([0, 1, 2], [1, 3, 5])
    if do_iso:
        v3(v3.S) << 1
    v3_copy = v3.dup()
    d = getattr(v3.ss, out_method)("full")
    if do_iso:
        assert_array_equal(d["values"], [1])
    else:
        assert_array_equal(d["values"], [1, 3, 5])
    if in_method == "import":
        w3 = Vector.ss.import_any(**d)
        assert w3.isequal(v3_copy)
        assert w3.ss.is_iso is do_iso
    else:
        v3.ss.pack_any(**d)
        assert v3.isequal(v3_copy)
        assert v3.ss.is_iso is do_iso

    v4 = v.dup()
    d = getattr(v4.ss, out_method)()
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["format"] in {"sparse", "bitmap", "full"}
    if in_method == "import":
        w4 = Vector.ss.import_any(**d)
        assert w4.isequal(v4)
        assert w4.ss.is_iso is do_iso
    else:
        v4.ss.pack_any(**d)
        assert v4.isequal(v)
        assert v4.ss.is_iso is do_iso

    # can't own if we can't write
    d = v.ss.export("sparse")
    d["indices"].flags.writeable = False
    # can't own a view
    size = len(d["values"])
    vals = np.zeros(2 * size, dtype=d["values"].dtype)
    vals[:size] = d["values"]
    view = vals[:size]
    w5 = Vector.ss.import_sparse(take_ownership=True, **dict(d, values=view))
    assert w5.isequal(v)
    assert w5.ss.is_iso is do_iso
    assert d["values"].flags.owndata
    assert d["values"].flags.writeable
    assert d["indices"].flags.owndata

    # now let's take ownership!
    d = v.ss.export("sparse", sort=True)
    w6 = Vector.ss.import_any(take_ownership=True, **d)
    assert w6.isequal(v)
    assert w6.ss.is_iso is do_iso
    assert not d["values"].flags.owndata
    assert not d["values"].flags.writeable
    assert not d["indices"].flags.owndata
    assert not d["indices"].flags.writeable

    with pytest.raises(ValueError, match="Invalid format: bad_name"):
        v.ss.export("bad_name")

    d = v.ss.export("sparse")
    del d["format"]
    with pytest.raises(TypeError, match="Cannot provide both"):
        Vector.ss.import_any(bitmap=d["values"], **d)

    # if we give the same value, make sure it's copied
    for format, key1, key2 in [
        ("sparse", "values", "indices"),
        ("bitmap", "values", "bitmap"),
    ]:
        # No assertions here, but code coverage should be "good enough"
        d = v.ss.export(format, raw=True)
        d[key1] = d[key2]
        Vector.ss.import_any(take_ownership=True, **d)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
@pytest.mark.parametrize("methods", [("export", "import"), ("unpack", "pack")])
def test_ss_import_export_auto(v, do_iso, methods):
    if do_iso:
        v(v.S) << 1
    v_orig = v.dup()
    out_method, in_method = methods
    for format in ["sparse", "bitmap"]:
        for (
            sort,
            raw,
            import_format,
            give_ownership,
            take_ownership,
            import_name,
        ) in itertools.product(
            [False, True],
            [False, True],
            [format, None],
            [False, True],
            [False, True],
            ["any", format],
        ):
            v2 = v.dup() if give_ownership or out_method == "unpack" else v
            if out_method == "export":
                d = v2.ss.export(format, sort=sort, raw=raw, give_ownership=give_ownership)
            else:
                d = v2.ss.unpack(format, sort=sort, raw=raw)
            if in_method == "import":

                def import_func(x, import_name, **kwargs):
                    return getattr(Vector.ss, f"import_{import_name}")(**kwargs)

            else:

                def import_func(x, import_name, **kwargs):
                    getattr(x.ss, f"pack_{import_name}")(**kwargs)
                    return x

            d["format"] = import_format
            other = import_func(v2, import_name, take_ownership=take_ownership, **d)
            assert other.isequal(v_orig)
            assert other.ss.is_iso is do_iso
            d["format"] = "bad_format"
            with pytest.raises(ValueError, match="Invalid format"):
                import_func(v2, import_name, **d)
    assert v.isequal(v_orig)
    assert v.ss.is_iso is do_iso
    assert v_orig.ss.is_iso is do_iso

    w = Vector.from_coo([0, 1, 2], [10, 20, 30])
    if do_iso:
        w(w.S) << 1
    w_orig = w.dup()
    format = "full"
    for raw, import_format, give_ownership, take_ownership, import_name in itertools.product(
        [False, True],
        [format, None],
        [False, True],
        [False, True],
        ["any", format],
    ):
        w2 = w.dup() if give_ownership or out_method == "unpack" else w
        if out_method == "export":
            d = w2.ss.export(format, raw=raw, give_ownership=give_ownership)
        else:
            d = w2.ss.unpack(format, raw=raw)
        if in_method == "import":

            def import_func2(x, import_name, **kwargs):
                return getattr(Vector.ss, f"import_{import_name}")(**kwargs)

        else:

            def import_func2(x, import_name, **kwargs):
                getattr(x.ss, f"pack_{import_name}")(**kwargs)
                return x

        d["format"] = import_format
        other = import_func2(w2, import_name, take_ownership=take_ownership, **d)
        assert other.isequal(w_orig)
        assert other.ss.is_iso is do_iso
        d["format"] = "bad_format"
        with pytest.raises(ValueError, match="Invalid format"):
            import_func2(w2, import_name, **d)
    assert w.isequal(w_orig)
    assert w.ss.is_iso is do_iso
    assert w_orig.ss.is_iso is do_iso


def test_contains(v):
    assert 0 not in v
    assert 1 in v
    with pytest.raises(TypeError):
        assert [0] in v
    with pytest.raises(TypeError):
        assert (0,) in v


def test_iter(v):
    assert set(v) == {1, 3, 4, 6}


def test_wait(v):
    v2 = v.dup()
    v2.wait()
    assert v2.isequal(v)
    v2.wait("materialize")
    v2.wait("complete")
    with pytest.raises(ValueError, match="`how` argument must be"):
        v2.wait("badmode")


def test_pickle(v):
    s = pickle.dumps(v)
    v2 = pickle.loads(s)
    assert v.isequal(v2, check_dtype=True)
    assert v.name == v2.name


def test_weakref(v):
    d = weakref.WeakValueDictionary()
    d["v"] = v
    assert d["v"] is v
    vS = v.S
    d["v.S"] = vS
    assert d["v.S"] is vS


def test_not_to_array(v):
    with pytest.raises(TypeError, match="Vector can't be directly converted to a numpy array"):
        np.array(v)


def test_vector_index_with_scalar():
    v = Vector.from_coo([0, 1, 2], [10, 20, 30])
    expected = Vector.from_coo([0, 1], [20, 10])
    for dtype in ["int8", "uint8", "int16", "uint16", "int32", "uint32"]:
        s1 = Scalar.from_value(1, dtype=dtype)
        assert v[s1].new() == 20
        s0 = Scalar.from_value(0, dtype=dtype)
        w = v[[s1, s0]].new()
        assert w.isequal(expected)
    for dtype in ["bool", "fp32", "fp64"] + (["fc32", "fc64"] if dtypes._supports_complex else []):
        s = Scalar.from_value(1, dtype=dtype)
        with pytest.raises(TypeError, match="An integer is required for indexing"):
            v[s]


@autocompute
def test_diag(v):
    indices, values = v.to_coo()
    for k in range(-5, 5):
        size = v.size + abs(k)
        rows = indices + max(0, -k)
        cols = indices + max(0, k)
        expected = Matrix.from_coo(rows, cols, values, nrows=size, ncols=size, dtype=v.dtype)
        # Construct diagonal matrix A
        if suitesparse:
            A = gb.ss.diag(v, k=k, nthreads=2)
            assert expected.isequal(A)
            assert expected.isequal(gb.ss.diag(v, k=k))
        A = v.diag(k)
        assert expected.isequal(A)

        # Extract diagonal from A
        if suitesparse:
            w = gb.ss.diag(A, Scalar.from_value(k), nthreads=2)
            assert v.isequal(w)
            assert w.dtype == "INT64"

            w = gb.ss.diag(A.T, -k, dtype=float)
            assert v.isequal(w)
            assert w.dtype == "FP64"
        w = A.diag(Scalar.from_value(k))
        assert v.isequal(w)
        assert w.dtype == "INT64"

        w = A.T.diag(-k, dtype=float)
        assert v.isequal(w)
        assert w.dtype == "FP64"


@pytest.mark.skipif("not suitesparse")
def test_ss_nbytes(v):
    assert v.ss.nbytes > 0


def test_python_number_is_weak_beside_builtin_dtypes():
    """A Python number takes a built-in collection's dtype when that kind holds it (NEP 50).

    python-graphblas applies numpy 2's rule itself, so the result does not depend on
    the installed numpy. numpy scalars and Scalars keep their dtype. Regression: the
    result depended on numpy's version, so ``int8_vec + 300`` wrapped and
    ``int8_vec < 300`` compared with 44.
    """
    i8 = Vector.from_coo([0, 1], [100, -100], dtype=dtypes.INT8)
    u8 = Vector.from_coo([0, 1], [0, 200], dtype=dtypes.UINT8)
    f32 = Vector.from_coo([0, 1], [0.1, 1.5], dtype=dtypes.FP32)
    u64 = Vector.from_coo([0, 1], [0, 2**63], dtype=dtypes.UINT64)
    bools = Vector.from_coo([0, 1], [True, False])
    for expr, dtype, values in [
        (i8 + 1, dtypes.INT8, [101, -99]),
        (1 + i8, dtypes.INT8, [101, -99]),
        (i8 + True, dtypes.INT8, [101, -99]),
        (binary.plus(i8, 1), dtypes.INT8, [101, -99]),
        (i8.apply(binary.minus, left=1), dtypes.INT8, [-99, 101]),
        (i8.apply(monoid.max, right=1), dtypes.INT8, [100, 1]),
        (i8.apply("+", right=1), dtypes.INT8, [101, -99]),
        (1 - u8, dtypes.UINT8, [1, 57]),  # wraps, as numpy 2 does
        (i8 * 0.5, dtypes.FP64, [50, -50]),
        (u64 + 1, dtypes.UINT64, [1, 2**63 + 1]),
        (bools + 1, dtypes.INT64, [2, 1]),
        (f32 * 2, dtypes.FP32, [np.float32(0.2), 3]),
        # Strong: numpy scalars, Scalars, and the literal of a typed op
        (i8 + np.int64(1), dtypes.INT64, [101, -99]),
        (i8 + Scalar.from_value(1), dtypes.INT64, [101, -99]),
        (binary.plus["INT64"](i8, 1), dtypes.INT64, [101, -99]),
        (binary.plus["FP64"](i8, 300), dtypes.FP64, [400, 200]),
    ]:
        assert expr.dtype == dtype
        assert expr.new().to_coo()[1].tolist() == values
    assert (f32 * 0.5).dtype == dtypes.FP32
    if dtypes._supports_complex:
        assert (f32 + 1j).dtype == dtypes.FC32
    else:
        # Without complex types, a complex number keeps its own type, which plus does not
        # accept, and which compares only with itself.
        for expr in [lambda: f32 + 1j, lambda: f32 == 1j]:
            with pytest.raises(KeyError, match="does not work with"):
                expr()
    s8 = Scalar.from_value(100, dtype=dtypes.INT8)
    assert (s8 + 1).new().dtype == (1 + s8).new().dtype == dtypes.INT8
    assert (Scalar.from_value(0.5, dtype=dtypes.FP32) * 0.5).new().dtype == dtypes.FP32
    A = Matrix.from_coo([0], [0], [100], dtype=dtypes.INT8)
    assert (A * 2).dtype == dtypes.INT8
    # With a bool, an int is INT64 and must fit it, as in numpy's ``bools & 2**70``.
    exprs = [
        lambda: i8 + 300,
        lambda: u8 + -1,
        lambda: s8 * 300,
        lambda: bools + 2**70,
        lambda: bools.apply(binary.band, right=2**70),
    ]
    if supports_udfs:  # integer floordiv is a Numba op
        exprs.append(lambda: i8 // 300)
    for expr in exprs:
        with pytest.raises(OverflowError, match="out of bounds"):
            expr()
    # truediv gives FP64 whatever the int, so an int out of range does not raise:
    # numpy divides integers in float64 too.
    assert (i8 / 300).dtype == (300 / i8).dtype == dtypes.FP64
    assert (i8 / 300).new().to_coo()[1].tolist() == [100 / 300, -100 / 300]
    # A float too large for FP32 becomes infinity with a warning, as in numpy 2.
    with pytest.warns(RuntimeWarning, match="overflow encountered in cast") as record:
        result = (f32 + 1e300).new()
    assert result.dtype == dtypes.FP32
    assert np.isinf(result.to_coo()[1]).all()
    assert {w.filename for w in record} == {__file__}
    with pytest.warns(RuntimeWarning, match="overflow encountered in cast"):
        assert np.isinf((f32 + 2**200).new().to_coo()[1]).all()  # an int too
    # A comparison keeps no result type, so an int out of range compares exactly.
    assert (i8 < 300).new().to_coo()[1].tolist() == [True, True]
    assert (i8 == 300).new().to_coo()[1].tolist() == [False, False]
    assert (u8 > -1).new().to_coo()[1].tolist() == [True, True]
    assert i8.apply(indexunary.valuelt, 300).new().to_coo()[1].tolist() == [True, True]
    assert (f32 == 0.1).new().to_coo()[1].tolist() == [True, False]  # compared as float32
    # A float too large for FP32 is infinity in a comparison too, with a warning, as in
    # numpy 2 (unlike an int out of range, which compares exactly). The Scalar's == warns
    # once, at the caller's line.
    finf = Vector.from_coo([0, 1], [np.inf, 1], dtype=dtypes.FP32)
    with pytest.warns(RuntimeWarning, match="overflow encountered in cast") as record:
        assert (finf == 1e300).new().to_coo()[1].tolist() == [True, False]
    assert {w.filename for w in record} == {__file__}
    with pytest.warns(RuntimeWarning, match="overflow encountered in cast") as record:
        assert Scalar.from_value(np.inf, dtype=dtypes.FP32) == 1e300
    assert [w.filename for w in record] == [__file__]
    # ewise_union defaults and fill values follow the rule too.
    w8 = Vector.from_coo([1], [1], dtype=dtypes.INT8, size=2)
    assert i8.ewise_union(w8, binary.plus, 0, 0).dtype == dtypes.INT8
    assert i8.ewise_union(w8, binary.plus, 0.5, 0).dtype == dtypes.FP64
    assert i8.ewise_union(w8, "<", 0, 300).new().to_coo()[1].tolist() == [True, True]
    sparse = Vector.from_coo([0], [5], dtype=dtypes.INT8, size=2)
    assert sparse.to_dense(fill_value=0).dtype == np.int8
    assert sparse.to_dense(fill_value=300).tolist() == [5, 300]  # widened, not lost
    sparse32 = Vector.from_coo([0], [5], dtype=dtypes.FP32, size=2)
    assert sparse32.to_dense(fill_value=0.5).dtype == np.float32
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sparse32.to_dense(fill_value=1e300).tolist() == [5, 1e300]  # widened
        assert sparse32.to_dense(fill_value=2**200).tolist() == [5, 2.0**200]
    # A thunk that is not compared with the values keeps its own type.
    assert i8.select(select.rowle, 2**40).new().nvals == 2
    if supports_udfs:
        above = indexunary.register_anonymous(lambda x, i, j, thunk: x > thunk)
        assert i8.apply(above, 300).new().to_coo()[1].tolist() == [False, False]
        # A user's BinaryOp computes in the collection's type, as plus does.
        plus = binary.register_anonymous(lambda x, y: x + y)
        with pytest.raises(OverflowError, match="out of bounds"):
            i8.apply(plus, right=300)
        # An op whose result has another type, as truediv's and a comparison's do, accepts
        # an int out of range exactly, as numpy does: a parameterized op, a user's op, and
        # the instances a parameterized op makes. Regression: these raised OverflowError.
        gt = binary.register_anonymous(lambda x, y: x > y)
        for op, values in [
            (binary.isclose, [False, False]),
            (binary.isclose(0.1), [False, False]),
            (gt, [False, False]),
        ]:
            assert i8.apply(op, right=300).new().to_coo()[1].tolist() == values
            assert i8.apply(op, left=-300).new().to_coo()[1].tolist() == values
        result = i8.ewise_union(w8, binary.isclose, 0, 300).new()
        assert result.to_coo()[1].tolist() == [False, False]
        # A user's op named like a comparison is not one, so the int is not made infinity,
        # and the results are numpy's. Regression: these gave [-inf, -inf] and [True, True].

        def ge(x, y):
            return x * 1.0 - y

        def eq(x, y):
            return y - x > 250

        result = i8.apply(binary.register_anonymous(ge), right=300).new()
        assert result.to_coo()[1].tolist() == [-200.0, -400.0]
        result = i8.apply(binary.register_anonymous(eq), right=300).new()
        assert result.to_coo()[1].tolist() == [False, True]
        # Where the op and the int would compute in a float type, which rounds an int
        # beyond 64 bits, a user's op raises; a built-in op that computes in float anyway
        # does not. Regression: the user's op gave [False, True], as 2**63 - 1 < 2**63 is
        # False in FP64.
        i64 = Vector.from_coo([0, 1], [2**63 - 1, 0], dtype=dtypes.INT64)
        u64 = Vector.from_coo([0, 1], [2**64 - 1, 0], dtype=dtypes.UINT64)
        lt = binary.register_anonymous(lambda x, y: x < y)
        if not hasattr(binary, "_test_weak_lt"):
            binary.register_new("_test_weak_lt", lambda x, y: x < y)
        for vec, value in [(i64, 2**63), (i64, -(2**63) - 1), (u64, 2**64)]:
            for op in [lt, binary._test_weak_lt]:
                with pytest.raises(OverflowError, match="out of bounds"):
                    vec.apply(op, right=value)
            assert vec.apply(binary.lt, right=value).new().to_coo()[1].tolist() == [value > 0] * 2
        result = i64.apply(binary.isclose, right=2**63).new()
        assert result.to_coo()[1].tolist() == [True, False]  # as numpy's isclose
        # Built-in ops made outside register_new (truediv) or on first use (binom) count
        # as built-in too, so truediv computes with a 64-bit int as numpy divides.
        # Regression: these raised OverflowError.
        assert (i64 / 2**63).new().to_coo()[1].tolist() == [1.0, 0.0]
        assert (u64 / -1).new().to_coo()[1].tolist() == [-(2.0**64), 0.0]
        assert (i8 / 2**70).new().to_coo()[1].tolist() == [100 / 2**70, -100 / 2**70]
        from graphblas.core.literals import _is_builtin_op

        assert all(
            _is_builtin_op(op)
            for op in [binary.truediv, binary.rtruediv, binary.cdiv, binary.binom]
        )
    # Typed scalars promote as numpy 2 promotes them.
    assert dtypes.unify(dtypes.INT8, dtypes.INT64, is_right_scalar=True) == dtypes.INT64


def test_python_int_beyond_64_bit_element_compares_exactly():
    """A Python int beyond a 64-bit integer element's range compares exactly, as in numpy 2.

    It compares as infinity of its sign. A type that can store both would round
    them: in FP64, the INT64 ``2**63 - 1`` and the int ``2**63`` are equal, so
    ``int64_vec < 2**63`` would be False.
    """
    compare = {
        "eq": lambda x, y: x == y,
        "ne": lambda x, y: x != y,
        "lt": lambda x, y: x < y,
        "le": lambda x, y: x <= y,
        "gt": lambda x, y: x > y,
        "ge": lambda x, y: x >= y,
    }
    i64_values = [-(2**63), -(2**63) + 1, 0, 2**63 - 2, 2**63 - 1]
    u64_values = [0, 2**63, 2**64 - 2, 2**64 - 1]
    i64 = Vector.from_coo(range(5), i64_values, dtype=dtypes.INT64)
    u64 = Vector.from_coo(range(4), u64_values, dtype=dtypes.UINT64)
    for vec, values, numbers in [
        (i64, i64_values, [2**63, -(2**63) - 1, 2**64, -(2**64), 10**400]),
        (u64, u64_values, [2**64, 2**64 + 1, -1, -(10**400)]),
    ]:
        empty = Vector(vec.dtype, size=vec.size)
        for name, py_op in compare.items():
            for number in numbers:
                expected = [py_op(x, number) for x in values]
                for expr in [
                    py_op(vec, number),
                    vec.apply(getattr(binary, name), right=number),
                    vec.apply(getattr(indexunary, f"value{name}"), number),
                    vec.ewise_union(empty, getattr(binary, name), 0, number),
                ]:
                    assert expr.new().to_coo()[1].tolist() == expected
                kept = vec.select(getattr(select, f"value{name}"), number).new()
                assert kept.to_coo()[0].tolist() == [i for i, x in enumerate(expected) if x]
                flipped = py_op(number, vec).new()
                assert flipped.to_coo()[1].tolist() == [py_op(number, x) for x in values]
    A = Matrix.from_coo([0, 1], [0, 1], [2**63 - 1, -(2**63)])
    assert (A < 2**63).new().to_coo()[2].tolist() == [True, True]
    assert (A == -(2**63) - 1).new().to_coo()[2].tolist() == [False, False]
    s = Scalar.from_value(2**63 - 1)
    assert (s == 2**63) is False
    assert s != 2**63
    assert (s < 2**63).new().value
    assert (Scalar.from_value(2**64 - 1, dtype=dtypes.UINT64) == 2**64) is False
    # A float element compares with the int as a float, as numpy 2 does.
    assert (Vector.from_coo([0], [2.0**63]) == 2**63 + 1).new().to_coo()[1].tolist() == [True]


def test_select_positional_thunk_compares_exactly():
    """Select with rowle and rowgt compares each index with the thunk given, not its INT64 cast.

    Regression: rowle with -0.5 kept index 0, NaN acted as 0, and a UINT64 thunk of
    2**64 - 1 acted as -1.
    """
    v = Vector.from_coo([0, 1, 2, 3], [5, 6, 7, 8])
    for op, thunk, kept in [
        (select.rowle, -0.5, []),
        (select.rowgt, -0.5, [0, 1, 2, 3]),
        (select.rowle, 1.5, [0, 1]),
        (select.rowgt, 1.5, [2, 3]),
        (select.rowle, np.nan, []),
        (select.rowgt, np.nan, []),
        (select.rowgt, Scalar.from_value(2**64 - 1, dtype=dtypes.UINT64), []),
        (select.rowle, 2**64, [0, 1, 2, 3]),
        (indexunary.rowle, np.float32(-0.5), []),
        (select.indexle, -0.5, []),
        (select.indexgt, -0.5, [0, 1, 2, 3]),
        ("index<=", np.nan, []),
        ("index>", 2**64, []),
    ]:
        assert v.select(op, thunk).new().to_coo()[0].tolist() == kept, (op, thunk)
    assert v.apply(indexunary.rowgt, -0.5).new().to_coo()[1].tolist() == [True] * 4
    # A lazy Scalar expression compares as the Scalar it computes, not as its INT64 cast
    minus_half = Scalar.from_value(-0.25) + Scalar.from_value(-0.25)
    assert v.select(select.rowle, minus_half).new().nvals == 0
    nan_sum = Vector.from_coo([0], [np.nan]).reduce(monoid.plus)
    assert v.select(select.rowgt, nan_sum).new().nvals == 0
    assert v.select(select.rowle, Vector.from_coo([0], [-0.5])[0]).new().nvals == 0


def test_select_value_thunk_of_another_type():
    """Select with a value op compares exactly when the thunk's type differs from the values'.

    python-graphblas compares in the values' own type, with a thunk that keeps the
    same elements; ``select._value_select_in_own_type`` says why. Casting both to the
    op's type, as SuiteSparse:GraphBLAS 10.5.2 does, would round the ``2**53 + 1``
    thunks below to ``2**53`` and keep that element.
    """
    i8 = Vector.from_coo([0, 1, 2, 3], [-5, 1, 2, 100], dtype=dtypes.INT8)
    u8 = Vector.from_coo([0, 1], [0, 255], dtype=dtypes.UINT8)
    f32 = Vector.from_coo([0, 1, 2], [np.float32(0.1), 1.0, np.nan], dtype=dtypes.FP32)
    bools = Vector.from_coo([0, 1], [False, True])
    for x, op, thunk, kept in [
        (i8, select.valueeq, 1.0, [1]),
        (i8, select.valueeq, 356, []),
        (i8, select.valuene, 356, [0, 1, 2, 3]),
        (i8, select.valuelt, 300, [0, 1, 2, 3]),
        (i8, select.valuege, 2.5, [3]),
        (i8, select.valuele, 2.5, [0, 1, 2]),
        (i8, select.valuegt, -300, [0, 1, 2, 3]),
        (i8, select.valuegt, np.nan, []),
        (i8, select.valuene, np.nan, [0, 1, 2, 3]),
        (i8, select.valuelt, np.inf, [0, 1, 2, 3]),
        (i8, select.valuege, np.inf, []),
        (i8, select.valuele, -np.inf, []),
        (i8, indexunary.valueeq, np.float64(2.0), [2]),
        (i8, select.valueeq, Scalar.from_value(1.0), [1]),
        (i8, select.valuelt, Scalar.from_value(300, dtype=dtypes.INT64), [0, 1, 2, 3]),
        (u8, select.valuelt, np.int64(-1), []),
        (u8, select.valuegt, np.int64(-1), [0, 1]),
        (bools, select.valueeq, 256, []),
        (bools, select.valueeq, 1, [1]),
        # A strong FP64 thunk compares in FP64: float32(0.1) is not 0.1.
        (f32, select.valueeq, np.float64(0.1), []),
        (f32, select.valuegt, np.float64(0.1), [0, 1]),
        (f32, select.valuene, np.float64(0.1), [0, 1, 2]),
        (f32, select.valuelt, np.float64(np.nan), []),
        (f32, select.valuene, np.float64(np.nan), [0, 1, 2]),
        # A Python float with FP32 values is FP32 (NEP 50), as numpy compares it.
        (f32, select.valueeq, 0.1, [0]),
    ]:
        assert x.select(op, thunk).new().to_coo()[0].tolist() == kept, (x.dtype, op, thunk)
    if dtypes._supports_complex:
        # A real value equals a complex one only when its imaginary part is 0, and
        # a complex value equals a thunk of another type only when that converts
        # exactly. Complex values have no order, so only valueeq and valuene apply.
        fc32 = Vector.from_coo(
            [0, 1, 2, 3, 4, 5, 6],
            [1, 2 + 1j, 3, np.nan, np.complex64(0.1), np.inf, np.complex64(1 + 0.1j)],
            dtype=dtypes.FC32,
        )
        fc64 = Vector.from_coo([0, 1, 2], [1, 2 + 1j, 0.1], dtype=dtypes.FC64)
        # Compared exactly, as floats are: 2**53 + 1 is not the float it rounds to.
        big32 = Vector.from_coo([0, 1], [2**53, 2**24], dtype=dtypes.FC32)
        bigf32 = Vector.from_coo([0, 1], [2**53, 2**24], dtype=dtypes.FP32)
        for x, op, thunk, kept in [
            (i8, select.valueeq, 1 + 0j, [1]),
            (i8, select.valueeq, 1 + 2j, []),
            (i8, select.valuene, 1 + 2j, [0, 1, 2, 3]),
            (f32, select.valueeq, np.complex64(1), [1]),
            (f32, select.valueeq, np.complex128(0.1), []),  # float32(0.1) is not 0.1
            (f32, select.valuene, np.complex128(1 + 2j), [0, 1, 2]),
            (fc32, select.valueeq, np.complex128(1), [0]),
            (fc32, select.valueeq, np.complex128(2 + 1j), [1]),
            (fc32, select.valueeq, np.complex64(2 + 1j), [1]),
            (fc32, select.valueeq, 3, [2]),
            (fc32, select.valuene, np.complex128(2 + 1j), [0, 2, 3, 4, 5, 6]),
            (fc32, select.valueeq, np.float64(3), [2]),
            (fc32, select.valueeq, np.int64(3), [2]),
            (fc32, select.valuene, np.int64(3), [0, 1, 3, 4, 5, 6]),
            (fc32, select.valueeq, np.complex64(0.1), [4]),
            (fc32, select.valueeq, np.complex128(0.1), []),  # complex64(0.1) is not 0.1
            (fc32, select.valuene, np.complex128(0.1), [0, 1, 2, 3, 4, 5, 6]),
            (fc32, select.valueeq, np.complex128(complex(np.nan, 0)), []),
            (fc32, select.valueeq, np.float64(np.inf), [5]),
            (fc32, select.valueeq, np.complex128(1e300), []),  # inf as complex64, not 1e300
            (fc32, select.valuene, np.complex128(1e300), [0, 1, 2, 3, 4, 5, 6]),
            (fc32, select.valueeq, np.complex64(1 + 0.1j), [6]),
            (fc32, select.valueeq, np.complex128(1 + 0.1j), []),  # in the imaginary part
            (fc32, indexunary.valueeq, np.complex128(2 + 1j), [1]),
            (fc32, select.valueeq, Scalar.from_value(np.complex128(2 + 1j)), [1]),
            (big32, select.valueeq, np.int64(2**53), [0]),
            (big32, select.valueeq, np.int64(2**53 + 1), []),
            (bigf32, select.valueeq, np.int64(2**53 + 1), []),
            (fc64, select.valueeq, np.complex128(2 + 1j), [1]),
            (fc64, select.valueeq, np.complex64(0.1), []),  # complex64(0.1) is not 0.1
            (fc64, select.valueeq, np.float64(0.1), [2]),
            (fc64, select.valuene, np.int64(1), [1, 2]),
            (fc64, select.valueeq, 1, [0]),
        ]:
            assert x.select(op, thunk).new().to_coo()[0].tolist() == kept, (x.dtype, op, thunk)
        with pytest.raises(KeyError, match="valuelt does not work with FC64"):
            fc32.select(select.valuelt, np.complex128(1))
        C = Matrix.from_coo([0, 0, 1], [0, 1, 1], [1, 2 + 1j, 3], dtype=dtypes.FC32)
        equal = C.select(select.valueeq, np.complex128(2 + 1j)).new()
        assert equal.to_coo()[2].tolist() == [2 + 1j]
        assert C.select(select.valuene, np.int64(3)).new().nvals == 2
    # A float64 too large for FP32 is compared as it is, without numpy's overflow warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for op, thunk, kept in [
            (select.valueeq, 1e300, []),
            (select.valuene, 1e300, [0, 1, 2]),
            (select.valuelt, 1e300, [0, 1]),
            (select.valuegt, 1e300, []),
            (select.valuegt, -1e300, [0, 1]),
        ]:
            selected = f32.select(op, np.float64(thunk)).new().to_coo()[0].tolist()
            assert selected == kept, (op, thunk)
    with pytest.raises(EmptyObject):
        i8.select(select.valueeq, Scalar(dtypes.INT64)).new()
    A = Matrix.from_coo([0, 0, 1], [0, 1, 1], [1, 100, -5], dtype=dtypes.INT8)
    assert A.select(select.valueeq, 1.0).new().to_coo()[2].tolist() == [1]
    assert A.select(select.valuelt, 300).new().nvals == 3


def test_inner(v):
    R = Matrix(v.dtype, nrows=1, ncols=v.size)  # row vector
    C = Matrix(v.dtype, nrows=v.size, ncols=1)  # column vector
    R[0, :] = v
    C[:, 0] = v
    expected = R.mxm(C).new()[0, 0].new()
    assert expected.isequal(v.inner(v).new())
    assert expected.isequal((v @ v).new())
    s = Scalar(v.dtype)
    s << v.inner(v)
    assert s == 6
    s(binary.plus) << v.inner(v)
    assert s == 12
    with pytest.raises(TypeError, match="autocompute"):
        v << v.inner(v)
    with pytest.raises(TypeError, match="autocompute"):
        v(v.S) << v.inner(v)


@autocompute
def test_inner_infix(v):
    s = Scalar(v.dtype)
    s << v @ v
    assert s == 6
    s(binary.plus) << v @ v
    assert s == 12
    # These autocompute to a scalar on the right!
    v << v @ v
    expected = Vector(v.dtype, v.size)
    expected[:] = 6
    assert v.isequal(expected)
    v(v.S) << v @ v
    expected[:] = 6 * 6 * 7
    assert v.isequal(expected)
    v[:] = 6
    v << v.inner(v)
    assert v.isequal(expected)
    v[:] = 6
    v[:] = v @ v
    assert v.isequal(expected)


def test_outer(v):
    R = Matrix(v.dtype, nrows=1, ncols=v.size)  # row vector
    C = Matrix(v.dtype, nrows=v.size, ncols=1)  # column vector
    R[0, :] = v
    C[:, 0] = v
    expected = C.mxm(R).new()
    result = v.outer(v).new()
    assert result.isequal(expected)
    result = v.outer(v, monoid.times).new()
    assert result.isequal(expected)


@autocompute
def test_auto(v):
    from graphblas.core.infix import VectorEwiseMultExpr

    v = v.dup(dtype=bool)
    expected = binary.land(v & v).new()
    assert 0 not in expected
    assert 1 in expected
    for expr in [(v & v), binary.land(v & v)]:
        assert expr.size == expected.size
        assert expr.dtype == expected.dtype
        assert expr.shape == expected.shape
        assert expr.nvals == expected.nvals
        assert expr._nvals == expected._nvals
        assert expr.isclose(expected)
        val = expr.new(name="val")
        assert val.name == "val"
        assert expr._value is None
        assert expected.isclose(expr)
        assert expr.isequal(expected)
        assert expected.isequal(expr)
        assert 0 not in expr
        assert 1 in expr
        assert expr[0].value == expected[0].value
        assert expr[1].value == expected[1].value
        assert list(expr) == list(expected)
        k1, v1 = expected.to_coo()
        k2, v2 = expr.to_coo()
        assert_array_equal(k1, k2)
        assert_array_equal(v1, v2)
        unary.sqrt(expected).isequal(unary.sqrt(expr))
        assert expr.gb_obj is not expected.gb_obj
        assert expr.gb_obj is expr.gb_obj
        assert expr.name != expected.name
        expr.name = "new name"
        assert expr.name == "new name"
        # Probably no need for _name_html or _carg
        assert expr._name_html != expected._name_html
        assert expr._carg != expected._carg
        for method in [
            # "ewise_add",
            # "ewise_mult",
            # "inner",
            # "outer",
            # "__matmul__",
            "__and__",
            "__or__",
            # "__rmatmul__",
            "__rand__",
            "__ror__",
        ]:
            # print(type(expr).__name__, method)
            val1 = getattr(expected, method)(expected).new()
            if method in {"__or__", "__ror__"} and type(expr) is VectorEwiseMultExpr:
                # Doing e.g. `plus(x & y | z)` isn't allowed; make user be explicit
                with pytest.raises(TypeError):
                    val2 = getattr(expected, method)(expr)
                with pytest.raises(TypeError):
                    val3 = getattr(expr, method)(expected)
                with pytest.raises(TypeError):
                    val4 = getattr(expr, method)(expr)
            else:
                val2 = getattr(expected, method)(expr)
                assert val1.isequal(val2)
                assert val1.isequal(val2.new())
                val3 = getattr(expr, method)(expected)
                assert val1.isequal(val3)
                assert val1.isequal(val3.new())
                val4 = getattr(expr, method)(expr)
                assert val1.isequal(val4)
                assert val1.isequal(val4.new())
        s1 = expected.reduce(monoid.lor).new()
        s2 = expr.reduce(monoid.lor)
        assert s1.isequal(s2.new())
        assert s1.isequal(s2)
        assert s1.is_empty == s2.is_empty
        assert ~s1 == ~s2
        assert complex(s1) == complex(s2)
        assert_array_equal(np.array([s1]), np.array([s2]))
        assert expected.isequal(expr.new())
    w = v.dup()
    expected = v.dup()
    expected(binary.plus) << (w & w).new()
    w(binary.plus) << (w & w)


@autocompute
def test_auto_assign(v):
    expected = v.dup()
    w = v[1:4].new(dtype=bool)
    expr = w & w
    expected[:3] = expr.new()
    v[:3] = expr
    assert expected.isequal(v)
    v[:3] = v[1:4]
    del expected[0]
    expected[1] = 1
    assert expected.isequal(v)


@autocompute
def test_expr_is_like_vector(v):
    w = v.dup(dtype=bool)
    attrs = {attr for attr, val in inspect.getmembers(w)}
    expr_attrs = {attr for attr, val in inspect.getmembers(binary.times(w & w))}
    infix_attrs = {attr for attr, val in inspect.getmembers(w & w)}
    # Should we make any of these raise informative errors?
    expected = {
        "__call__",
        "__del__",
        "__delitem__",
        "__getattr__",
        "__lshift__",
        "__setitem__",
        "_assign_element",
        "_delete_element",
        "_deserialize",
        "_extract_element",
        "_from_obj",
        "_name_counter",
        "_parent",
        "_prep_for_assign",
        "_prep_for_extract",
        "_update",
        "build",
        "clear",
        "from_coo",
        "from_dense",
        "from_dict",
        "from_pairs",
        "from_scalar",
        "resize",
        "update",
    }
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union", "_inner", "_vxm"}
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Vector.  You may need to "
        "add an entry to `vector` or `matrix_vector` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    assert attrs - infix_attrs - ignore == expected
    # Make sure signatures actually match
    skip = {"__init__", "__repr__", "_repr_html_"}
    for expr in [binary.times(w & w), w & w]:
        print(type(expr).__name__)
        for attr, val in inspect.getmembers(expr):
            if attr in skip or not isinstance(val, types.MethodType) or not hasattr(w, attr):
                continue
            val2 = getattr(w, attr)
            assert inspect.signature(val) == inspect.signature(val2), attr
            assert val.__doc__ == val2.__doc__


@autocompute
def test_index_expr_is_like_vector(v):
    w = v.dup(dtype=bool)
    attrs = {attr for attr, val in inspect.getmembers(w)}
    expr_attrs = {attr for attr, val in inspect.getmembers(w[[0, 1]])}
    expected = {
        "__del__",
        "__delitem__",
        "__getattr__",
        "__setitem__",
        "_assign_element",
        "_delete_element",
        "_deserialize",
        "_extract_element",
        "_from_obj",
        "_name_counter",
        "_parent",
        "_prep_for_assign",
        "_prep_for_extract",
        "_update",
        "build",
        "clear",
        "from_coo",
        "from_dense",
        "from_dict",
        "from_pairs",
        "from_scalar",
        "resize",
    }
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union", "_inner", "_vxm"}
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Vector.  You may need to "
        "add an entry to `vector` or `matrix_vector` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    # Make sure signatures actually match. `update` has different docstring.
    skip = {"__call__", "__init__", "__repr__", "_repr_html_", "update"}
    for attr, val in inspect.getmembers(w[[0, 1]]):
        if attr in skip or not isinstance(val, types.MethodType) or not hasattr(w, attr):
            continue
        val2 = getattr(w, attr)
        assert inspect.signature(val) == inspect.signature(val2), attr
        assert val.__doc__ == val2.__doc__


@autocompute
def test_dup_expr(v):
    result = (v + v).dup()
    assert result.isequal(2 * v)
    result = (v + v).dup(clear=True)
    assert result.isequal(v.dup(clear=True))
    result = (v * v).dup(mask=v.V)
    assert result.isequal((v**2).new(mask=v.V))
    result = v[:].dup()
    assert result.isequal(v)
    result = v[:].dup(clear=True)
    assert result.isequal(v.dup(clear=True), check_dtype=True)
    result = v[:].dup(float, clear=True)
    assert result.isequal(v.dup(float, clear=True), check_dtype=True)
    b = v.dup(bool)
    result = (b | b).dup()
    assert result.isequal(b)
    result = (b | b).dup(clear=True)
    assert result.isequal(b.dup(clear=True))
    result = v[:5].dup()
    assert result.isequal(v[:5].new())
    if suitesparse:
        result = v[:5].dup(nthreads=2)
        assert result.isequal(v[:5].new())
        result = v[:5].dup(clear=True, nthreads=2)
        assert result.isequal(Vector(v.dtype, size=5))


@pytest.mark.skipif("not suitesparse")
def test_ss_random(v):
    r1 = Vector.from_coo([1], [1], size=v.size)
    r2 = Vector.from_coo([3], [1], size=v.size)
    r3 = Vector.from_coo([4], [2], size=v.size)
    r4 = Vector.from_coo([6], [0], size=v.size)
    seen = set()
    for _i in range(1000000):  # pragma: no branch (sanity)
        r = v.ss.selectk("random", 1)
        if r.isequal(r1):
            seen.add("r1")
        elif r.isequal(r2):
            seen.add("r2")
        elif r.isequal(r3):
            seen.add("r3")
        elif r.isequal(r4):
            seen.add("r4")
        else:  # pragma: no cover (sanity)
            raise AssertionError
        if len(seen) == 4:
            break
    for k in range(1, v.nvals + 1):
        r = v.ss.selectk("random", k)
        assert r.nvals == k
        assert monoid.any(v & r).new().nvals == k
    # test iso
    v(v.S) << 1
    for k in range(1, v.nvals + 1):
        r = v.ss.selectk("random", k)
        assert r.nvals == k
        assert monoid.any(v & r).new().nvals == k
    with pytest.raises(ValueError, match="`how` argument must be one of"):
        v.ss.selectk("bad", 1)


@pytest.mark.skipif("not suitesparse")
def test_ss_firstk(v):
    mixed_data = [[1, 3, 4, 6], [1, 1, 2, 0]]
    iso_data = [[1, 3, 4, 6], [1, 1, 1, 1]]
    iso_v = v.dup()
    iso_v(iso_v.S) << 1
    for w, data in [(v, mixed_data), (iso_v, iso_data)]:
        for k in range(w.nvals + 1):
            x = w.ss.selectk("first", k)
            expected = Vector.from_coo(data[0][:k], data[1][:k], size=w.size)
            assert x.isequal(expected)
    with pytest.raises(ValueError, match="negative k is not allowed"):
        v.ss.selectk("first", -1)


@pytest.mark.skipif("not suitesparse")
def test_ss_lastk(v):
    mixed_data = [[1, 3, 4, 6], [1, 1, 2, 0]]
    iso_data = [[1, 3, 4, 6], [1, 1, 1, 1]]
    iso_v = v.dup()
    iso_v(iso_v.S) << 1
    for w, data in [(v, mixed_data), (iso_v, iso_data)]:
        for k in range(w.nvals + 1):
            x = w.ss.selectk("last", k)
            expected = Vector.from_coo(data[0][4 - k :], data[1][4 - k :], size=w.size)
            assert x.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_largestk(v):
    w = v.ss.selectk("largest", 1)
    expected = Vector.from_coo([4], [2], size=v.size)
    assert w.isequal(expected)

    w = v.ss.selectk("largest", 2)
    expected1 = Vector.from_coo([1, 4], [1, 2], size=v.size)
    expected2 = Vector.from_coo([3, 4], [1, 2], size=v.size)
    assert w.isequal(expected1) or w.isequal(expected2)

    w = v.ss.selectk("largest", 3)
    expected = Vector.from_coo([1, 3, 4], [1, 1, 2], size=v.size)
    assert w.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_smallestk(v):
    w = v.ss.selectk("smallest", 1)
    expected = Vector.from_coo([6], [0], size=v.size)
    assert w.isequal(expected)

    w = v.ss.selectk("smallest", 2)
    expected1 = Vector.from_coo([1, 6], [1, 0], size=v.size)
    expected2 = Vector.from_coo([3, 6], [1, 0], size=v.size)
    assert w.isequal(expected1) or w.isequal(expected2)

    w = v.ss.selectk("smallest", 3)
    expected = Vector.from_coo([1, 3, 6], [1, 1, 0], size=v.size)
    assert w.isequal(expected)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("how", ["random", "first", "last", "largest", "smallest"])
def test_ss_selectk_any_k(v, how):
    """``selectk`` accepts any k: none for 0, and every value for k >= nvals."""
    for k in range(7):
        w = v.ss.selectk(how, k)
        assert w.nvals == min(k, 4)
        assert w.isequal(v.dup(mask=w.S))
        values = sorted(w.to_coo()[1].tolist())
        if how == "largest":
            assert values == [0, 1, 1, 2][4 - w.nvals :]
        elif how == "smallest":
            assert values == [0, 1, 1, 2][: w.nvals]
    assert Vector(int, 3).ss.selectk(how, 2).nvals == 0


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
def test_ss_compactify(do_iso):
    orig_indices = [1, 3, 4, 6]
    new_indices = [0, 1, 2, 3]
    if do_iso:
        v = Vector.from_coo(orig_indices, 1)
    else:
        v = Vector.from_coo(orig_indices, [1, 4, 2, 0])

    def check(v, expected, *args, stop=0, **kwargs):
        w = v.ss.compactify(*args, **kwargs)
        assert w.isequal(expected)
        for n in reversed(range(stop, 5)):
            expected = expected[:n].new()
            w = v.ss.compactify(*args, size=n, **kwargs)
            assert w.isequal(expected)

    def reverse(v):
        return v[::-1].new().ss.compactify("first", v.size)

    def check_reverse(v, expected, *args, stop=0, **kwargs):
        w = v.ss.compactify(*args, reverse=True, **kwargs)
        x = reverse(expected)
        assert w.isequal(x)
        for n in reversed(range(stop, 5)):
            x = reverse(expected[:n].new())
            w = v.ss.compactify(*args, size=n, reverse=True, **kwargs)
            assert w.isequal(x)

    expected = Vector.from_coo(
        new_indices,
        1 if do_iso else [1, 4, 2, 0],
        size=4,
    )
    check(v, expected, "first")
    check_reverse(v, expected, "first")
    check(v, reverse(expected), "last")
    check_reverse(v, reverse(expected), "last")

    expected = Vector.from_coo(
        new_indices,
        orig_indices,
        size=4,
    )
    check(v, expected, "first", asindex=True)
    check_reverse(v, expected, "first", asindex=True)
    check(v, reverse(expected), "last", asindex=True)
    check_reverse(v, reverse(expected), "last", asindex=True)

    expected = Vector.from_coo(
        new_indices,
        1 if do_iso else [0, 1, 2, 4],
        size=4,
    )
    check(v, expected, "smallest")
    check_reverse(v, expected, "smallest")
    check(v, reverse(expected), "largest")
    check_reverse(v, reverse(expected), "largest")

    if not do_iso:
        expected = Vector.from_coo(
            new_indices,
            [6, 1, 4, 3],
            size=4,
        )
        check(v, expected, "smallest", asindex=True, stop=3)
        check_reverse(v, expected, "smallest", asindex=True, stop=3)
        check(v, reverse(expected), "largest", asindex=True, stop=3)
        check_reverse(v, reverse(expected), "largest", asindex=True, stop=3)

    def compare(v, expected, isequal=True, sort=False, **kwargs):
        for _ in range(1000):
            w = v.ss.compactify("random", **kwargs)
            if sort:
                w = w.ss.compactify("smallest")
            if w.isequal(expected) == isequal:
                break
        else:
            raise AssertionError("random failed")

    with pytest.raises(AssertionError):
        compare(v, v[::-1].new())
    for asindex in [False, True]:
        compare(v, v.ss.compactify("first", asindex=asindex), asindex=asindex)
        compare(v, v.ss.compactify("first", 0, asindex=asindex), size=0, asindex=asindex)
        for i in range(1, 4):
            for how in ["first", "last", "smallest", "largest"]:
                w = v.ss.compactify(how, i, asindex=asindex, reverse=how == "last")
                sort = how in {"largest", "smallest"}
                if sort:
                    w = w.ss.compactify("smallest")
                compare(v, w, size=i, asindex=asindex, sort=sort)
                if not do_iso:
                    compare(v, w, size=i, asindex=asindex, isequal=True, sort=sort)
    # A size above the number of entries adds none
    for how, asindex in itertools.product(
        ["first", "last", "smallest", "largest", "random"], [False, True]
    ):
        w = v.ss.compactify(how, 6, asindex=asindex)
        assert w.size == 6
        assert_array_equal(w.to_coo()[0], new_indices)
    with pytest.raises(ValueError, match="`how` argument must be one of"):
        v.ss.compactify("bad_how")


def test_slice():
    v = Vector.from_coo(np.arange(5), np.arange(5))
    w = v[0:0].new()
    assert w.size == 0
    w = v[2:0].new()
    assert w.size == 0
    w = v[::-1].new()
    expected = Vector.from_coo(np.arange(5), np.arange(5)[::-1])
    assert w.isequal(expected)
    w = v[4:-3:-1].new()
    expected = Vector.from_coo(np.arange(2), np.arange(5)[4:-3:-1])
    assert w.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_concat(v):
    expected = Vector(v.dtype, size=2 * v.size)
    expected[: v.size] = v
    expected[v.size :] = v
    w1 = gb.ss.concat([v, v])
    assert w1.isequal(expected, check_dtype=True)
    w2 = Vector(v.dtype, size=2 * v.size)
    w2.ss.concat([v, v])
    assert w2.isequal(expected, check_dtype=True)
    with pytest.raises(TypeError):
        w2.ss.concat([[v, v]])
    w3 = gb.ss.concat([v, v], dtype=float)
    assert w3.isequal(expected)
    assert w3.dtype == float


@pytest.mark.skipif("not suitesparse")
def test_ss_concat_into_used_vector():
    """See ``test_ss_concat_into_used_matrix`` in test_matrix.py."""
    full, part = Vector.from_dense([1.0, 2.0]), Vector.from_coo([1], [3.0])
    for old in [[7.0, 8.0, 9.0, 10.0], [7.0, 0.0, 0.0, 8.0], [7.0, 7.0, 7.0, 7.0]]:
        for tiles in [[full, full], [part, full], [part, part], [Vector.from_scalar(4.0, 2)] * 2]:
            w = Vector.from_dense(old, missing_value=0.0)
            w.ss.concat(tiles, nthreads=1)
            assert w.isequal(gb.ss.concat(tiles), check_dtype=True)
        w = Vector.from_dense(old, missing_value=0.0)
        expected = w.dup()
        w.ss.concat([w])
        assert w.isequal(expected)
        with pytest.raises(DimensionMismatch):
            w.ss.concat([w, w])
        assert w.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_split(v):
    w1, w2 = v.ss.split(4)
    expected1 = Vector.from_coo([1, 3], 1)
    expected2 = Vector.from_coo([0, 2], [2, 0])
    assert w1.isequal(expected1)
    assert w2.isequal(expected2)
    x1, x2 = v.ss.split([4, 3], name="split")
    assert x1.isequal(expected1)
    assert x2.isequal(expected2)
    assert x1.name == "split_0"
    assert x2.name == "split_1"


def test_ndim(A, v):
    assert v.ndim == 1
    assert v.ewise_mult(v).ndim == 1
    assert (v & v).ndim == 1
    assert (A @ v).ndim == 1


def test_sizeof(v):
    if suitesparse and not pypy:
        assert sys.getsizeof(v) > v.nvals * 16
    else:
        with pytest.raises(TypeError):
            sys.getsizeof(v)


def test_ewise_union():
    v1 = Vector.from_coo([0], [1], size=3)
    v2 = Vector.from_coo([1], [2], size=3)
    result = v1.ewise_union(v2, binary.plus, 10, 20).new()
    expected = Vector.from_coo([0, 1], [21, 12], size=3)
    assert result.isequal(expected)
    # Handle Scalars
    result = v1.ewise_union(v2, binary.plus, Scalar.from_value(10), Scalar.from_value(20)).new()
    assert result.isequal(expected)
    # Upcast if scalars are floats
    result = v1.ewise_union(v2, monoid.plus, 10.1, 20.2).new()
    expected = Vector.from_coo([0, 1], [21.2, 12.1], size=3)
    assert result.isclose(expected)

    result = v1.ewise_union(v2, binary.minus, 0, 0).new()
    expected = Vector.from_coo([0, 1], [1, -2], size=3)
    assert result.isequal(expected)
    result = (v1 - v2).new()
    assert result.isequal(expected)

    bad = Vector(int, size=1)
    with pytest.raises(DimensionMismatch):
        v1.ewise_union(bad, binary.plus, 0, 0)
    with pytest.raises(TypeError, match="Literal scalars"):
        v1.ewise_union(v2, binary.plus, v2, 20)
    with pytest.raises(TypeError, match="Literal scalars"):
        v1.ewise_union(v2, binary.plus, 10, v2)


def test_delete_via_scalar(v):
    del v[[1, 3]]
    assert v.isequal(Vector.from_coo([4, 6], [2, 0]))
    del v[:]
    assert v.nvals == 0


@pytest.mark.skipif("not supports_udfs")
def test_udt():
    record_dtype = np.dtype([("x", np.bool_), ("y", np.float64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "VectorUDT")
    assert udt._is_anonymous
    v = Vector(udt, size=3)
    a = np.zeros(1, dtype=record_dtype)
    v[0] = a[0]
    expected = Vector.from_coo([0], a, size=3, dtype=udt)
    assert v.isequal(expected)
    v[1] = (1, 2)
    expected = Vector.from_coo(
        [0, 1], np.array([(0, 0), (1, 2)], dtype=record_dtype), size=3, dtype=udt
    )
    assert v.isequal(expected)
    v[:] = 0
    zeros = Vector.from_coo([0, 1, 2], np.zeros(3, dtype=record_dtype), dtype=udt)
    assert v.isequal(zeros)
    v(v.S)[:] = 1
    ones = Vector.from_coo([0, 1, 2], np.ones(3, dtype=record_dtype), dtype=udt)
    assert v.isequal(ones)
    v[:](v.S) << 0
    assert v.isequal(zeros)
    s = Scalar(udt)
    s.value = (1, 1)
    v(v.S)[:] << s
    assert v.isequal(ones)
    s.value = 0
    v[:](v.S) << s
    assert v.isequal(zeros)
    t = v.reduce(monoid.any, allow_empty=True).new()
    assert s == t
    t = v.reduce(monoid.any, allow_empty=False).new()
    assert s == t
    # A literal fills every field by type; an int does not fit the bool field, True does.
    v << binary.first(True, v)
    assert v.isequal(ones)
    v << binary.first(s, v)
    assert v.isequal(zeros)
    v << binary.second(v, (True, 1))
    assert v.isequal(ones)
    v << binary.second(v, s)
    assert v.isequal(zeros)
    assert v[0].new() == s
    assert v[:].new().isequal(v)
    indices, values = v.to_coo()
    assert v.isequal(Vector.from_coo(indices, values))
    assert v.reduce(agg.any_value).new() == s
    assert v.reduce(agg.exists).new() == 1
    assert v.reduce(agg.count).new() == 3
    assert v.reduce(agg.first).new() == s
    assert v.reduce(agg.last).new() == s
    assert v.reduce(agg.first_index).new() == 0
    assert v.reduce(agg.last_index).new() == 2
    if suitesparse:
        result = unary.ss.positioni(v).new()
        expected = Vector.from_coo([0, 1, 2], [0, 1, 2])
        assert result.isequal(expected)
        result = binary.ss.firsti(v & v).new()
        assert result.isequal(expected)
        result = semiring.ss.min_firsti(v @ v).new()
        assert result == 0
        info = v.ss.export()
        result = Vector.ss.import_any(**info)
        assert result.isequal(v)
    aggs = [agg.any_value, agg.count, agg.first, agg.last, agg.first_index, agg.last_index]
    for aggop in aggs:
        v.reduce(aggop).new()
    v.clear()
    v[[0, 1]] = [(2, 3), (4, 5)]
    expected = Vector.from_coo([0, 1], [(2, 3), (4, 5)], dtype=udt, size=v.size)
    if suitesparse:
        vv = Vector.ss.deserialize(v.ss.serialize())
        assert v.isequal(vv, check_dtype=True)
        vv = Vector.ss.deserialize(v.ss.serialize(), dtype=v.dtype)
        assert v.isequal(vv, check_dtype=True)

    # arrays as dtypes!
    np_dtype = np.dtype("(3,)uint16")
    udt2 = dtypes.register_anonymous(np_dtype, "has_subdtype")
    udt2alt = dtypes.register_anonymous("UINT16[3]")
    assert udt2 == udt2alt
    s = Scalar(udt2)
    s.value = [0, 0, 0]

    v = Vector(udt2, size=2)
    v[0] = 0
    w = Vector(udt2, size=2)
    w[0] = (0, 0, 0)
    assert v.isequal(w)
    assert v.ewise_mult(w, binary.eq).new().reduce(monoid.land).new()
    assert not v.ewise_mult(w, binary.ne).new().reduce(monoid.land).new()

    w[0] = np.array([0, 0, 1], dtype=np.uint8)
    assert not v.isequal(w)
    assert not v.ewise_mult(w, binary.eq).new().reduce(monoid.land).new()
    assert v.ewise_mult(w, binary.ne).new().reduce(monoid.land).new()
    v[:] = 1
    w[:] = np.array([1, 1, 1], dtype=np.uint8)
    assert v.isequal(w)
    v[:] = 0
    v << 1
    assert v.isequal(w)
    v[:] = 0
    v << (1, 1, 1)
    assert v.isequal(w)

    indices, values = v.to_coo()
    assert_array_equal(values, np.ones((2, 3), dtype=np.uint16))
    assert v.isequal(Vector.from_coo(indices, values, dtype=v.dtype))
    assert v.isequal(Vector.from_coo(indices, values))
    if suitesparse:
        info = v.ss.export()
        result = Vector.ss.import_any(**info)
        assert result.isequal(v)

    s = v.reduce(monoid.any).new()
    assert (s.value == [1, 1, 1]).all()
    assert (s.value == 1).all()
    assert s == 1
    assert s != 0
    assert s == (1, 1, 1)
    assert s == [1, 1, 1]
    assert s == s
    t = Scalar.from_value(1)
    assert s == t
    assert t == s
    # Just make sure these work
    aggs = [agg.any_value, agg.count, agg.first, agg.last, agg.first_index, agg.last_index]
    for aggop in aggs:
        v.reduce(aggop).new()
    v.clear()
    v[[0, 1]] = [[2, 3, 4], [5, 6, 7]]
    expected = Vector.from_coo([0, 1], [[2, 3, 4], [5, 6, 7]], dtype=udt2, size=v.size)
    assert v.isequal(expected)
    if suitesparse:
        vv = Vector.ss.deserialize(v.ss.serialize())
        assert v.isequal(vv, check_dtype=True)

    long_dtype = np.dtype([("x", np.bool_), ("y" * 1000, np.float64)], align=True)
    long_udt = dtypes.register_anonymous(long_dtype)
    v = Vector(long_udt, size=3)
    v[0] = 0
    v[1] = (1, 5.6)
    if suitesparse:
        vv = Vector.ss.deserialize(v.ss.serialize(), dtype=long_udt)
        assert v.isequal(vv, check_dtype=True)
        # The dtype's name is too long to store in the blob, so dtype= is needed
        with pytest.raises(ValueError, match="pass it as `dtype=`"):
            Vector.ss.deserialize(v.ss.serialize())
    # May be able to look up non-anonymous dtypes by name if their names are too long
    named_long_dtype = np.dtype([("x", np.bool_), ("y" * 1000, np.float64)], align=False)
    named_long_udt = dtypes.register_new("LongUDT", named_long_dtype)
    v = Vector(named_long_udt, size=3)
    v[0] = 0
    v[1] = (1, 5.6)
    if suitesparse:
        vv = Vector.ss.deserialize(v.ss.serialize())
        assert v.isequal(vv, check_dtype=True)


def test_infix_outer():
    v = Vector(int, 2)
    v += 1
    assert v.nvals == 0
    v[:] = 1
    v += 1
    assert v.reduce().new() == 4
    v += v
    assert v.reduce().new() == 8
    v += v + v
    assert v.reduce().new() == 24
    with pytest.raises(TypeError, match="autocompute"):
        v += v @ v
    with pytest.raises(TypeError, match="only supported for BOOL"):
        v ^= v
    with pytest.raises(TypeError, match="only supported for BOOL"):
        v |= True
    w = Vector(bool, 2)
    w |= True
    assert w.nvals == 0
    w[:] = False
    w |= True
    assert w.reduce(binary.plus[int]).new() == 2


@pytest.mark.skipif("not suitesparse")
def test_ss_iteration(v):
    w = Vector(int, 2)
    assert not list(w.ss.iterkeys())
    assert not list(w.ss.itervalues())
    assert not list(w.ss.iteritems())

    indices, values = v.to_coo()
    # This is what I would expect
    assert sorted(indices) == sorted(v.ss.iterkeys())
    assert sorted(values) == sorted(v.ss.itervalues())
    assert sorted(zip(indices, values, strict=True)) == sorted(v.ss.iteritems())

    N = indices.size
    v = Vector.ss.import_bitmap(**v.ss.export("bitmap"))
    assert v.ss.format == "bitmap"
    assert len(list(v.ss.iterkeys(4))) == 2
    assert len(list(v.ss.itervalues(-3))) == 2
    assert len(list(v.ss.iteritems(-v.size))) == N
    assert len(list(v.ss.itervalues(-v.size - 1))) == N
    assert len(list(v.ss.iterkeys(v.size + 1))) == 0

    v = Vector.ss.import_sparse(**v.ss.export("sparse"))
    assert v.ss.format == "sparse"
    assert len(list(v.ss.iterkeys(2))) == 2
    assert len(list(v.ss.itervalues(N))) == 0
    assert len(list(v.ss.iteritems(N + 1))) == 0
    assert next(v.ss.iterkeys()) in v
    assert next(v.ss.itervalues()) is not None
    assert next(v.ss.iteritems()) is not None


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("np_type", [[("x", np.int16), ("y", np.float32)], (np.uint32, (2,))])
def test_ss_iteration_udt(np_type):
    udt = dtypes.register_anonymous(np.dtype(np_type))
    values = np.array([(1, 2), (3, 4), (5, 6)], dtype=udt.np_type)
    x = Vector.from_coo([1, 4, 7], values, dtype=udt)
    *indices, expected = x.to_coo()
    assert [val.tolist() for val in x.ss.itervalues()] == expected.tolist()
    *keys, vals = zip(*x.ss.iteritems(), strict=True)
    assert [val.tolist() for val in vals] == expected.tolist()
    # head reads fewer than all of the values with the iterator
    *head_indices, head_values = x.ss.head(2, sort=True)
    assert head_values.dtype == expected.dtype
    assert_array_equal(head_values, expected[:2])
    for key, head_index, index in zip(keys, head_indices, indices, strict=True):
        assert_array_equal(key, index)
        assert_array_equal(head_index, index[:2])


def test_broadcasting(A, v):
    # Vector on left
    expected = A.dup()
    for i in range(A.ncols):
        expected(binary.plus)[:, i] = v
    result = (v + A).new()
    assert result.isequal(expected)
    result = v.ewise_add(A, monoid.plus).new()
    assert result.isequal(expected)
    result = v.ewise_union(A, monoid.plus, 0, 0).new()
    assert result.isequal(expected)
    result = binary.plus(v | A).new()
    assert result.isequal(expected)
    # use mask
    result(A.S, replace=True) << binary.plus(v | A)
    expected(A.S, replace=True) << expected
    assert result.isequal(expected)

    expected = semiring.any_plus(v.diag() @ A).new()
    result = v.ewise_mult(A, monoid.plus).new()
    assert result.isequal(expected)
    result = binary.plus(v & A).new()
    assert result.isequal(expected)

    # Vector on right
    expected = A.dup()
    for i in range(A.nrows):
        expected(binary.plus)[i, :] = v
    result = (A + v).new()
    assert result.isequal(expected)
    result = A.ewise_add(v, monoid.plus).new()
    assert result.isequal(expected)
    result = A.ewise_union(v, monoid.plus, 0, 0).new()
    assert result.isequal(expected)
    result = binary.plus(A | v).new()
    assert result.isequal(expected)
    result = A.dup()
    result += v
    assert result.isequal(expected)
    # use mask
    result(A.S, replace=True) << binary.plus(A | v)
    expected(A.S, replace=True) << expected
    assert result.isequal(expected)

    expected = semiring.any_plus(A @ v.diag()).new()
    result = A.ewise_mult(v, monoid.plus).new()
    assert result.isequal(expected)
    result = binary.plus(A & v).new()
    assert result.isequal(expected)
    with pytest.raises(TypeError, match="Bad dtype"):
        (A & v).new()
    (A.dup(bool) & v.dup(bool)).new()  # okay
    with pytest.raises(TypeError):
        v += A
    binary.minus(v | A)


def test_ewise_union_infix():
    v = Vector(int, 3)
    w = Vector(int, 3)
    v[0] = 1
    w[1] = 2
    result = binary.plus(v | w, left_default=10, right_default=20).new()
    expected = Vector.from_coo([0, 1], [21, 12], size=3)
    assert expected.isequal(result)
    result = monoid.plus(v | w, left_default=10, right_default=20).new()
    assert expected.isequal(result)
    for op in [binary.plus, monoid.plus]:
        with pytest.raises(TypeError):
            op(v & w, left_default=10, right_default=20)
        with pytest.raises(TypeError):
            op(v @ w, left_default=10, right_default=20)
        with pytest.raises(TypeError):
            op(v | w, right_default=20)
        with pytest.raises(TypeError):
            op(v | w, left_default=20)
        with pytest.raises(TypeError, match="unexpected keyword argument 'require_monoid'"):
            op(v | w, left_default=10, right_default=20, require_monoid=True)
        with pytest.raises(TypeError, match="unexpected keyword argument 'require_monoid'"):
            op(v | w, left_default=10, right_default=20, require_monoid=False)
        with pytest.raises(TypeError, match="unexpected keyword argument 'require_monoid'"):
            op(v | w, right_default=20, require_monoid=True)
        with pytest.raises(TypeError):
            op(v & w, 5, left_default=10, right_default=20)
        with pytest.raises(TypeError):
            op(v, w, left_default=10, right_default=20)


def test_reposition(v):
    indices, values = v.to_coo()
    indices = indices.astype(int)

    def get_expected(offset, size):
        ind = indices + offset
        mask = (ind >= 0) & (ind < size)
        return Vector.from_coo(ind[mask], values[mask], size=size)

    for offset in range(-v.size - 2, v.size + 3):
        result = v.reposition(offset).new()
        expected = get_expected(offset, v.size)
        assert result.isequal(expected)
        result = v.reposition(offset, size=3).new()
        expected = get_expected(offset, 3)
        assert result.isequal(expected)
        result = v.reposition(offset, size=10).new()
        expected = get_expected(offset, 10)
        assert result.isequal(expected)


def test_to_coo_sort():
    # How can we get a vector to a jumbled state in SS so that export won't be sorted?
    N = 1000000
    rng = np.random.default_rng()
    a = np.unique(rng.integers(N, size=100))
    expected = a.copy()
    rng.shuffle(a)
    v = Vector.from_coo(a, a, size=N)
    indices, values = v.to_coo(sort=False)
    v = Vector.from_coo(a, a, size=N)
    indices, values = v.to_coo(sort=True)
    assert_array_equal(indices, expected)
    assert_array_equal(values, expected)


def test_to_coo_subset(v):
    indices, values = v.to_coo()
    for do_indices, do_vals in itertools.product([True, False], [True, False]):
        idx, vals = v.to_coo(indices=do_indices, values=do_vals)
        if do_indices:
            assert_array_equal(idx, indices)
        else:
            assert idx is None
        if do_vals:
            assert_array_equal(vals, values)
            assert vals.dtype == np.int64
        else:
            assert vals is None
    idx, vals = v.to_coo(indices=None, values=True, dtype=float)
    assert idx is None
    assert_array_equal(vals, values)
    assert vals.dtype == float
    idx, vals = v.to_coo(values=True, dtype=v.dtype, sort=False)
    assert vals.dtype == np.int64


def test_vector_repr_coo_form():
    """A Vector sparse enough for the COO form shows its first entries on every backend.

    The vanilla backend has no ``ss.head``, so this catches a COO form that calls it. The
    comparison skips the header, which names the format only on suitesparse.
    """
    pd = pytest.importorskip("pandas")
    v = Vector.from_coo([300, 500, 100, 700, 900], [1, 2, 3, 4, 5], size=1000)
    with pd.option_context("display.max_rows", 4, "display.min_rows", 2):
        for x, vals in [(v, ["3", "1"]), (v.V, ["1", "1"]), (~v.S, ["0", "0"])]:
            assert repr(x).split("-\n", 1)[1] == (
                "    index  val\n"
                f"0     100    {vals[0]}\n"
                f"1     300    {vals[1]}\n"
                "...   ...  ..."
            )
            assert "<td>300</td>" in x._repr_html_()


@pytest.mark.skipif("not supports_udfs")
def test_lambda_udfs(v):
    result = v.apply(lambda x: x + 1).new()  # pragma: no branch (numba)
    expected = binary.plus(v, 1).new()
    assert result.isequal(expected)
    result = v.ewise_mult(v, lambda x, y: x + y).new()  # pragma: no branch (numba)
    expected = binary.plus(v & v).new()
    assert result.isequal(expected)
    result = v.ewise_add(v, lambda x, y: x + y).new()  # pragma: no branch (numba)
    assert result.isequal(expected)
    # Should we also allow lambdas for monoids with assumed identity of 0?
    # with pytest.raises(TypeError):
    v.ewise_add(v, lambda x, y: x + y)  # pragma: no branch (numba)
    with pytest.raises(TypeError):
        v.inner(v, lambda x, y: x + y)  # pragma: no branch (numba)


def test_get(v):
    assert compute(v.get(0)) is None
    assert v.get(0, "mittens") == "mittens"
    assert v.get(1) == 1
    assert v.get(1, "mittens") == 1
    assert isinstance(compute(v.get(1)), int)
    with pytest.raises(ValueError, match="Bad index in Vector.get"):
        # Not yet supported
        v.get([0, 1])


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("change", ["set", "delete", "both"])
def test_ss_serialize_after_change(change):
    """The data was damaged if an imported Vector was changed, and not used before it was saved."""
    n = 100
    values = np.arange(1.0, n + 1)
    v = Vector.ss.import_sparse(size=100 * n, indices=100 * np.arange(n), values=values)
    expected = {100 * i: i + 1 for i in range(n)}
    if change != "delete":
        v[7] = 9
        expected[7] = 9
    if change != "set":
        del v[0]
        del expected[0]
    w = Vector.ss.deserialize(v.ss.serialize())
    assert w.to_dict() == expected
    assert v.isequal(w, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
def test_ss_serialize(v):
    for compression, level, nthreads in itertools.product(
        [None, "none", "default", "lz4", "lz4hc", "zstd"], [None, 1, 5, 9], [None, -1, 1, 10]
    ):
        if level is not None and compression not in {"lz4hc", "zstd"}:
            with pytest.raises(TypeError, match="level argument"):
                v.ss.serialize(compression, level, nthreads=nthreads)
            continue
        a = v.ss.serialize(compression, level, nthreads=nthreads)
        w = Vector.ss.deserialize(a, nthreads=nthreads)
        assert v.isequal(w, check_dtype=True)
    b = a.tobytes()
    w = Vector.ss.deserialize(b)
    assert v.isequal(w, check_dtype=True)
    with pytest.raises(ValueError, match="compression argument"):
        v.ss.serialize("bad")
    with pytest.raises(ValueError, match="level argument"):
        v.ss.serialize("lz4hc", -1)
    with pytest.raises(ValueError, match="level argument"):
        v.ss.serialize("lz4hc", 0)
    with pytest.raises(ValueError, match="level argument"):
        v.ss.serialize("zstd", 0)
    with pytest.raises(InvalidObject):
        Vector.ss.deserialize(a[:-5])


@pytest.mark.skipif("not suitesparse")
def test_ss_serialize_every_builtin_dtype():
    for name, dtype in vars(dtypes).items():
        if type(dtype) is dtypes.DataType and not dtype._is_udt and name != "_INDEX":
            A = Vector(dtype, 3)
            B = Vector.ss.deserialize(A.ss.serialize())
            assert B.isequal(A, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
def test_ss_config(v):
    d = {}
    for key in v.ss.config:
        d[key] = v.ss.config[key]
    assert v.ss.config == d
    for key, val in d.items():
        if key in v.ss.config._read_only:
            with pytest.raises(ValueError, match="Config option .* is read-only"):
                v.ss.config[key] = val
        else:
            v.ss.config[key] = val
    assert v.ss.config == d
    v.ss.config["sparsity_control"] = "sparse"
    assert v.ss.config["sparsity_control"] == {"sparse"}
    assert v.ss.config["sparsity_status"] == "sparse"
    v.ss.config["sparsity_control"] = {"sparse", "bitmap"}
    assert v.ss.config["sparsity_control"] == {"sparse", "bitmap"}


def test_from_dict(v):
    d = {1: 1, 3: 1, 4: 2, 6: 0}
    w = Vector.from_dict(d)
    assert w.isequal(v)
    w = Vector.from_dict(d, dtype=int)
    assert w.isequal(v)
    empty = Vector.from_dict({})
    assert empty.size == 0
    empty = Vector.from_dict({}, dtype=int, size=3)
    assert empty.size == 3
    assert empty.dtype == int
    assert empty.nvals == 0


def test_to_dict(v):
    assert v.to_dict() == {1: 1, 3: 1, 4: 2, 6: 0}
    empty = Vector(int, 2)
    assert empty.to_dict() == {}


def test_from_pairs():
    w = Vector.from_pairs([[0, 1], [2, 3]])
    expected = Vector.from_coo([0, 2], [1, 3])
    assert w.isequal(expected, check_dtype=True)
    with pytest.raises(TypeError, match="use `Vector.from_coo`"):
        Vector.from_pairs(np.array([[0, 1], [2, 3]], dtype=np.int64))

    w = Vector.from_pairs([], size=4)
    expected = Vector(float, size=4)
    assert w.isequal(expected, check_dtype=True)

    with pytest.raises(ValueError, match="Unable to infer size"):
        Vector.from_pairs([])
    with pytest.raises(ValueError, match="Each item in the pair"):
        Vector.from_pairs([[1, 2, 3], [4, 5, 6]])


def test_from_scalar():
    v = Vector.from_scalar(1, size=3)
    w = Vector.from_coo([0, 1, 2], 1)
    assert v.isequal(w, check_dtype=True)
    assert_array_equal(v.to_dense(), [1, 1, 1])
    v = Vector.from_scalar(Scalar.from_value(1), size=3)
    assert v.isequal(w, check_dtype=True)
    v = Vector.from_scalar(Scalar.from_value(1.0), 3, int)
    with pytest.raises(TypeError, match="missing"):
        Vector.from_scalar(1)
    with pytest.raises(TypeError, match="Literal scalars also accepted"):
        Vector.from_scalar(v, size=2)
    v = Vector.from_scalar(1, dtype="INT64[2]", size=3)
    w = Vector("INT64[2]", size=3)
    w << [1, 1]
    if supports_udfs:
        assert v.isequal(w, check_dtype=True)


def test_size_given_as_scalar_is_stored_as_int():
    """A Scalar or NumPy integer given for the size gives a shape of a Python int.

    On suitesparse, ``from_scalar`` and the ss imports set the size without going through
    ``Vector()``, which converts it.
    """
    vectors = [
        Vector.from_scalar(1.0, Scalar.from_value(3)),
        Vector.from_scalar(1.0, np.uint64(3)),
    ]
    if suitesparse:
        vectors.append(Vector.ss.import_full(np.ones(3), size=np.int32(3)))
    for v in vectors:
        assert v.shape == (3,)
        assert type(v.shape[0]) is int


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("autocompute_on", [False, True])
def test_ss_import_size_given_as_scalar(autocompute_on):
    """Every ss import, and ``import_any``, takes a Scalar for the size.

    An import that compares the size with the number of values before converting it to an
    int gets a Scalar expression, which fails with autocompute off.
    """
    values = np.arange(3.0)
    full = Vector.from_dense(values)
    sparse = Vector.from_dense(values, missing_value=1.0)
    with gb.config.set(autocompute=autocompute_on):
        for fmt in ["sparse", "bitmap", "full"]:
            v = full if fmt == "full" else sparse
            pieces = {**v.dup().ss.export(fmt), "size": Scalar.from_value(3)}
            for import_ in [getattr(Vector.ss, f"import_{fmt}"), Vector.ss.import_any]:
                w = import_(**pieces)
                assert type(w.size) is int
                assert w.isequal(v)


def test_to_dense_from_dense():
    v = Vector.from_dense([1, 2, 3])
    w = Vector.from_coo([0, 1, 2], [1, 2, 3])
    assert v.isequal(w, check_dtype=True)
    assert_array_equal(v.to_dense(dtype=int), [1, 2, 3])
    v = Vector.from_dense([1, 2, 3])
    v.resize(4)
    w = Vector.from_coo([0, 1, 2], [1, 2, 3], size=4)
    assert v.isequal(w, check_dtype=True)
    assert_array_equal(v.to_dense(4.5, dtype=float), [1, 2, 3, 4.5])
    assert_array_equal(v.to_dense(4.5), [1, 2, 3, 4.5])  # Scalar type can upcast
    assert_array_equal(v.to_dense(Scalar.from_value(4)), [1, 2, 3, 4])
    with pytest.raises(TypeError, match="fill_value must be given"):
        v.to_dense()
    with pytest.raises(TypeError, match="Bad type for keyword argument `fill_value"):
        v.to_dense(object())
    v = Vector.from_dense([1, 2])
    w = Vector.from_coo([0, 1], [1, 2], size=2)
    assert v.isequal(w, check_dtype=True)
    assert_array_equal(v.to_dense(dtype=float), [1.0, 2])
    with pytest.raises(ValueError, match="must be 1d"):
        Vector.from_dense(np.arange(6).reshape(2, 3), dtype=int)
    with pytest.raises(ValueError, match=">1d array"):
        Vector.from_dense(np.arange(6), dtype="INT64[2]")
    with pytest.raises(TypeError, match="from_scalar"):
        Vector.from_dense(1)


def test_from_dense_nan_missing_value():
    """A NaN ``missing_value`` leaves the NaNs missing, although NaN is not equal to itself."""
    x = np.array([1.0, np.nan, 0.0, np.nan, 4.0, np.nan])
    expected = Vector.from_coo([0, 2, 4], [1.0, 0.0, 4.0], size=6)
    assert Vector.from_dense(x, missing_value=np.nan).isequal(expected, check_dtype=True)
    v = Vector.from_dense(x, missing_value=np.nan, dtype=int)  # found before the cast
    assert v.isequal(expected.dup(int), check_dtype=True)
    v = Vector.from_dense([1, 2], missing_value=np.nan)
    assert v.isequal(Vector.from_dense([1, 2]), check_dtype=True)
    with pytest.raises(TypeError, match="may not be NaN for values of dtype <U1"):
        Vector.from_dense(np.array(["a", "b"]), missing_value=np.nan)


@pytest.mark.skipif("not suitesparse")
def test_ss_sort_pending():
    """``ss.sort`` includes elements just set and leaves out elements just deleted."""
    v = Vector.from_coo([0, 4], [5, 4], size=99)
    v[1] = 1
    del v[4]
    w, p = v.ss.sort()
    assert w.isequal(Vector.from_coo([0, 1], [1, 5], size=99))
    assert p.isequal(Vector.from_coo([0, 1], [1, 0], size=99))


@pytest.mark.skipif("not suitesparse")
def test_ss_sort(v):
    # For equal values, indices are guaranteed to be sorted
    expected_p = Vector.from_coo([0, 1, 2, 3], [6, 1, 3, 4], size=7)
    expected_w = Vector.from_coo([0, 1, 2, 3], [0, 1, 1, 2], size=7)
    for permutation, values, nthreads in itertools.product([True, False], [True, False], [None, 4]):
        w, p = v.ss.sort(permutation=permutation, values=values, nthreads=nthreads)
        if values:
            assert w.isequal(expected_w)
        else:
            assert w is None
        if permutation:
            assert p.isequal(expected_p)
        else:
            assert p is None
    w, _ = v.ss.sort(">", permutation=False)
    expected = Vector.from_coo([0, 1, 2, 3], [2, 1, 1, 0], size=7)
    assert w.isequal(expected)
    with pytest.raises(DomainMismatch):
        v.ss.sort(binary.plus)

    # Like compactify
    if supports_udfs:
        _, p = v.ss.sort(lambda x, y: False, values=False)  # pragma: no branch (numba)
        expected_p = Vector.from_coo([0, 1, 2, 3], [1, 3, 4, 6], size=7)
        assert p.isequal(expected_p)
    # Other built-in ops are no strict ordering: a larger sort with them crashes or hangs
    # (pair), or gives an arbitrary order (lxor)
    for op in [binary.pair[bool], monoid.lxor]:
        with pytest.raises(ValueError, match="strict ordering"):
            v.ss.sort(op, values=False)


def test_subarray_dtypes_iso():
    # An iso array UDT exports its one value with a leading axis of length 1, which
    # to_dense and to_coo broadcast
    v = Vector("INT64[4]", size=3)
    v[:] = [0, 1, 2, 3]
    if suitesparse:
        assert v.ss.is_iso
    expected = np.broadcast_to([0, 1, 2, 3], (3, 4))
    np.testing.assert_array_equal(v.to_dense(), expected)
    np.testing.assert_array_equal(v.to_coo()[1], expected)


# Without SuiteSparse, building a UDT uses dup_op=binary.any, which needs Numba.
@pytest.mark.skipif("not suitesparse and not supports_udfs")
def test_subarray_dtype_values_in_another_array_dtype():
    # The values convert number by number. (numpy's astype would make an element of each.)
    expected = np.arange(8, dtype=np.int64).reshape(2, 4)
    v = Vector.from_coo([0, 1], expected)
    iso = Vector("INT64[4]", size=2)
    iso[:] = [0, 1, 2, 3]
    iso_expected = np.broadcast_to([0, 1, 2, 3], (2, 4))
    for w, values in [(v, expected), (iso, iso_expected)]:
        for get in [w.to_dense, lambda w=w, **kw: w.to_coo(**kw)[1]]:
            got = get(dtype="FP64[4]")
            assert got.dtype == np.float64
            np.testing.assert_array_equal(got, values)
            # Leading axes of length 1 do not matter, as in a store
            np.testing.assert_array_equal(get(dtype="FP32[1, 4]"), values[:, None, :])
            with pytest.raises(DomainMismatch, match="must have the same shape"):
                get(dtype="FP64[2]")


# Without SuiteSparse, building a UDT uses dup_op=binary.any, which needs Numba.
@pytest.mark.skipif("not suitesparse and not supports_udfs")
def test_record_values_in_another_record_dtype():
    """Fields convert by name, as in a store. numpy's astype would go by position."""
    values = np.array([(1, 2.5), (3, -4.5)], dtype=[("x", np.int32), ("y", np.float64)])
    v = Vector.from_coo([0, 1], values)
    A = Matrix.from_coo([0, 1], [0, 1], values)
    iso = Vector(v.dtype, size=2)
    iso[:] = values[0]
    getters = [w.to_dense for w in [v, iso]]
    getters += [lambda w=w, **kw: w.to_coo(**kw)[-1] for w in [v, iso, A]]
    getters += [lambda **kw: A.to_csr(**kw)[-1], lambda **kw: A.to_dcsc(**kw)[-1]]
    for get in getters:
        got = get(dtype=[("x", np.float32), ("y", np.int64)])
        assert got.dtype == [("x", np.float32), ("y", np.int64)]
        assert got[0].tolist() == (1.0, 2)
        for other in [
            [("y", np.float64), ("x", np.int32)],
            [("a", np.int32), ("b", np.float64)],
            [("x", np.int32)],
            [("x", np.int32), ("y", [("x", np.float64)])],
        ]:
            with pytest.raises(DomainMismatch, match="must have the same field names"):
                get(dtype=other)
        with pytest.raises(DomainMismatch, match="a record UDT and an array UDT"):
            get(dtype="FP64[2]")

    # numpy would drop the third number
    w = Vector.from_coo([0], np.array([([1, 2, 3],)], dtype=[("x", np.int64, (3,))]))
    with pytest.raises(DomainMismatch, match="must have the same shape for each field"):
        w.to_coo(dtype=[("x", np.int64, (2,))])


@pytest.mark.skipif("not suitesparse and not supports_udfs")  # As above
def test_date_and_array_values_in_a_builtin_dtype():
    """A store of these raises, but numpy can convert the arrays that an export returns."""
    dates = np.array(["1970-01-03", "2020-01-01"], "M8[D]")
    days = [2, 18262]
    v = Vector.from_coo([0, 1], dates)
    for get in [v.to_dense, lambda **kw: v.to_coo(**kw)[1]]:
        got = get(dtype=int)
        assert got.dtype == np.int64
        assert got.tolist() == days
    got = Vector.from_coo([0, 1], days).to_coo(dtype=dates.dtype)[1]
    assert got.dtype == dates.dtype
    np.testing.assert_array_equal(got, dates)
    with pytest.raises(DomainMismatch):
        v.dup(int)

    w = Vector.from_coo([0, 1], [[1.5, 2.5], [3.5, 4.5]], dtype="FP64[2]")
    got = w.to_coo(dtype=int)[1]
    assert got.dtype == np.int64
    assert got.tolist() == [[1, 2], [3, 4]]


@pytest.mark.skipif("not supports_udfs")
def test_subarray_dtypes():
    a = np.arange(3 * 4, dtype=np.int64).reshape(3, 4)
    v = Vector.from_coo([1, 3, 5], a)
    w = Vector("INT64[4]", size=6)
    w[1] = [0, 1, 2, 3]
    w[3] = [4, 5, 6, 7]
    w[5] = [8, 9, 10, 11]
    assert v.isequal(w, check_dtype=True)
    w = Vector.from_coo(*v.to_coo())
    assert v.isequal(w, check_dtype=True)
    w = Vector.from_dict(v.to_dict())
    assert v.isequal(w, check_dtype=True)
    w = Vector.from_dict(v.to_dict(), v.dtype)
    assert v.isequal(w, check_dtype=True)
    w = Vector.from_pairs([[1, [0, 1, 2, 3]], [3, [4, 5, 6, 7]], [5, [8, 9, 10, 11]]])
    assert v.isequal(w, check_dtype=True)

    filled1 = Vector.from_dense(v.to_dense(0))
    filled2 = v.dup()
    filled2[[0, 2, 4]] = 0
    assert filled1.isequal(filled2, check_dtype=True)
    filled1 = Vector.from_dense(v.to_dense([6, 5, 4, 3]))
    filled2 = v.dup()
    filled2[[0, 2, 4]] = [6, 5, 4, 3]
    assert filled1.isequal(filled2, check_dtype=True)

    full1 = Vector.from_coo([0, 1, 2], a)
    full2 = Vector("INT64[4]", size=3)
    full2[0] = [0, 1, 2, 3]
    full2[1] = [4, 5, 6, 7]
    full2[2] = [8, 9, 10, 11]
    assert full1.isequal(full2, check_dtype=True)
    full2 = Vector("INT64[4]", size=3)
    full2[:] = a
    assert full1.isequal(full2, check_dtype=True)
    full2 = Vector.from_dense(a)
    assert full1.isequal(full2, check_dtype=True)
    full2 = Vector.from_dense(full1.to_dense())
    assert full1.isequal(full2, check_dtype=True)
    if suitesparse:
        w = Vector.ss.import_sparse(indices=[1, 3, 5], values=a, size=6)
        assert v.isequal(w, check_dtype=True)
        full2 = Vector.ss.import_full(a)
        assert full1.isequal(full2, check_dtype=True)
        full2 = Vector.ss.import_bitmap(values=a, bitmap=[True, True, True])
        assert full1.isequal(full2, check_dtype=True)


def test_constructor_rejects_arraylike_first_arg():
    # The first positional argument is the dtype, so data passed there raises a
    # TypeError that points to the from_* constructors, not "Unknown dtype".
    with pytest.raises(TypeError, match="Vector.*dtype.*from_coo.*from_dense"):
        Vector([1, 2, 3])
    with pytest.raises(TypeError, match="Vector.*expects a dtype"):
        Vector((1, 2, 3))
    with pytest.raises(TypeError, match="Vector.*expects a dtype"):
        Vector(np.array([1, 2, 3]))
    # A dtype first works, including a list or tuple dtype spec
    assert Vector(int, size=3).dtype == dtypes.INT64
    assert Vector("INT64", size=3).dtype == dtypes.INT64
    assert Vector(np.dtype("int64"), size=3).dtype == dtypes.INT64
    assert Vector([("x", "i8"), ("y", "f8")], size=3).dtype._is_udt
    # A bad dtype that is not array-like raises ValueError
    with pytest.raises(ValueError, match="Unknown dtype"):
        Vector("not_a_dtype", size=3)
    # A malformed structured dtype spec gets the hint, and the lookup's reason stays
    # attached as the cause
    with pytest.raises(TypeError, match="If you meant to pass values") as excinfo:
        Vector([("a", "zzz")], 3)
    assert excinfo.value.__cause__ is not None


def test_property_attribute_error_keeps_its_message():
    # A property that raises AttributeError sends Python to BaseType.__getattr__,
    # which must not replace the property's own message with its generic one.
    with pytest.raises(AttributeError, match="only has `__index__` for integral dtypes"):
        Scalar.from_value(1.5).__index__
    if not suitesparse:
        with pytest.raises(AttributeError, match='only available with "suitesparse" backend'):
            Vector(int, 2).ss


# Without SuiteSparse, building a UDT uses dup_op=binary.any, which needs Numba.
@pytest.mark.skipif("not suitesparse and not supports_udfs")
def test_subarray_dtype_values_shape():
    # Each of these has one entry per index but not two numbers per entry. Regression:
    # building from too few numbers read past the end of the array. (The dtype's name is
    # whichever another test gave this anonymous dtype.)
    match = r"values must have shape \(2, 2\) for dtype \S+, not \(2,"
    for values in [np.ones(2), [1.0, 2.0], np.ones((2, 1)), np.arange(6.0).reshape(2, 3)]:
        with pytest.raises(ValueError, match=match):
            Vector.from_coo([0, 1], values, "FP64[2]")
        v = Vector("FP64[2]", 3)
        with pytest.raises(ValueError, match=match):
            v.build([0, 1], values)
    with pytest.raises(ValueError, match=r"shape \(3, 2\) for dtype \S+, not \(3, 1\)"):
        Vector.from_dense(np.ones((3, 1)), dtype="FP64[2]")
    v = Vector("FP64[2]", 3)
    with pytest.raises(ValueError, match="shape mismatch"):
        v[[0, 1]] = np.ones((2, 1))
    with pytest.raises(ValueError, match=r"shape \(2,\) for dtype FP64, not \(2, 0\)"):
        Vector.from_coo([0, 1], np.ones((2, 0)), "FP64")
    # A record is one element, so a float fills each field, and a 2d array is too many
    rec = dtypes.register_anonymous(np.dtype([("vs_x", np.float64), ("vs_y", np.int32)]))
    v = Vector.from_coo([0, 1], np.ones(2), rec)
    assert v.to_coo()[1].tolist() == [(1.0, 1), (1.0, 1)]
    with pytest.raises(ValueError, match=r"shape \(2,\) for dtype"):
        Vector.from_coo([0, 1], np.arange(4.0).reshape(2, 2), rec)
    # A scalar fills whole elements
    v = Vector.from_coo([0, 1, 2], 1.5, "FP64[2]")
    assert v.to_coo()[1].tolist() == [[1.5, 1.5]] * 3
    # The lengths compared are numbers of elements, not of numbers (which would be 2 != 6)
    with pytest.raises(ValueError, match="lengths must match: 2 != 3$"):
        Vector.from_coo([0, 1], np.ones((3, 2)), "FP64[2]")


@pytest.mark.skipif("not suitesparse")
def test_ss_import_values_size():
    # GraphBLAS before 10.5.2 compares the byte size of imported values with the number
    # of entries, not the bytes they need, so it would read past the end of each of these
    with pytest.raises(ValueError, match="have 4 or more elements of dtype FP64, not 2"):
        Vector.ss.import_sparse(size=5, indices=[0, 1, 2, 3], values=np.ones(2), nvals=4)
    with pytest.raises(ValueError, match="have 5 or more elements of dtype FP64, not 3"):
        Vector.ss.import_full(values=np.ones(3), size=5)
    v = Vector(float, 5)
    with pytest.raises(ValueError, match="have 5 or more elements of dtype FP64, not 3"):
        v.ss.pack_full(values=np.ones(3))
    # The dtype's name is whichever another test gave this anonymous dtype
    with pytest.raises(ValueError, match=r"have 2 or more elements of dtype \S+, not 1"):
        Vector.ss.import_sparse(size=3, indices=[0, 1], values=np.ones(2), dtype="FP64[2]")
    with pytest.raises(ValueError, match=r"have 3 or more elements of dtype \S+, not 1"):
        Vector.ss.import_bitmap(bitmap=[True, True, True], values=np.ones(3), dtype="FP64[2]")
    # One element is enough for iso
    v = Vector.ss.import_full(values=[4.0], size=5, is_iso=True)
    assert v.ss.is_iso
    assert v.to_coo()[1].tolist() == [4.0] * 5
    v = Vector.ss.import_sparse(
        size=3, indices=[0, 1], values=[2.0, 3.0], dtype="FP64[2]", is_iso=True
    )
    assert v.ss.is_iso
    assert v.to_coo()[1].tolist() == [[2.0, 3.0]] * 2


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize(
    "op",
    [binary.le, binary.ge, binary.eq, binary.ne, binary.lxor, monoid.lor],
)
def test_ss_sort_needs_a_strict_ordering(op):
    # SuiteSparse 10.5.3 crashes or hangs when op is true for equal values (le, ge, eq, and
    # lor for BOOL), and gives an arbitrary order when op is true both ways for unequal values
    # (ne, lxor), so ss.sort refuses such a built-in op
    dtype = "BOOL" if op.name in {"lxor", "lor"} else "INT64"
    x = Vector.from_coo([0, 1], [3, 3], dtype, size=2)
    with pytest.raises(ValueError, match="strict ordering"):
        x.ss.sort(op)
    if supports_udfs and dtype == "INT64":  # numpy's name for le, a UDF without mapnumpy
        with pytest.raises(ValueError, match="strict ordering"):
            x.ss.sort(binary.numpy.less_equal)


@pytest.mark.skipif("not suitesparse")
def test_ss_sort_strict_orderings():
    # lt and gt (also by their numpy names, or typed for another type) sort, as do islt and
    # isgt on BOOL values, and so does an op of the user's own
    x = Vector.from_coo([0, 1], [3, 1], "INT64", size=2)
    for op in [binary.lt, binary.lt["FP64"]]:
        assert x.ss.sort(op)[0].isequal(x.ss.sort()[0])
    if supports_udfs:  # numpy's names, which are UDFs without mapnumpy
        assert x.ss.sort(binary.numpy.less)[0].isequal(x.ss.sort()[0])
        assert x.ss.sort(binary.numpy.greater)[0].isequal(x.ss.sort(binary.gt)[0])

        def less(a, b):  # pragma: no cover (numba)
            return a < b

        op = binary.register_anonymous(less, "less_for_sort")
        assert x.ss.sort(op)[0].isequal(x.ss.sort()[0])
    b = Vector.from_coo([0, 1, 2], [True, False, True], size=3)
    assert b.ss.sort(binary.islt)[0].isequal(b.ss.sort(binary.lt)[0])
    assert b.ss.sort(binary.isgt)[0].isequal(b.ss.sort(binary.gt)[0])

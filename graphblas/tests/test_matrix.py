import inspect
import itertools
import math
import pickle
import sys
import tracemalloc
import types
import weakref

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import graphblas as gb
from graphblas import agg, backend, binary, dtypes, indexunary, monoid, select, semiring, unary
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import lib
from graphblas.exceptions import (
    DimensionMismatch,
    DomainMismatch,
    EmptyObject,
    IndexOutOfBound,
    InvalidObject,
    InvalidValue,
    NotImplementedException,
    NullPointer,
    OutputNotEmpty,
)

from .conftest import autocompute, compute, op_items, pypy, shouldhave

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"


@pytest.fixture
def A():
    #    0 1 2 3 4 5 6
    # 0 [- 2 - 3 - - -]
    # 1 [- - - - 8 - 4]
    # 2 [- - - - - 1 -]
    # 3 [3 - 3 - - - -]
    # 4 [- - - - - 7 -]
    # 5 [- - 1 - - - -]
    # 6 [- - 5 7 3 - -]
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
    C = Matrix(dtypes.INT8, 17, 12)
    assert C.dtype == "INT8"
    assert C.nvals == 0
    assert C.nrows == 17
    assert C.ncols == 12


def test_dup(A):
    C = A.dup()
    assert C is not A
    assert C.dtype == A.dtype
    assert C.nvals == A.nvals
    assert C.nrows == A.nrows
    assert C.ncols == A.ncols
    # Ensure they are not the same backend object
    A[0, 0] = 1000
    assert C[0, 0].new() != 1000
    # extended functionality
    D = Matrix.from_coo([0, 1], [0, 1], [0, 2.5], dtype=dtypes.FP64)
    E = D.dup(dtype=dtypes.INT64)
    assert E.isequal(Matrix.from_coo([0, 1], [0, 1], [0, 2], dtype=dtypes.INT64), check_dtype=True)
    E = D.dup(mask=D.V)
    assert E.isequal(Matrix.from_coo([1], [1], [2.5], dtype=dtypes.FP64), check_dtype=True)
    E = D.dup(dtype=dtypes.INT64, mask=D.V)
    assert E.isequal(Matrix.from_coo([1], [1], [2], dtype=dtypes.INT64), check_dtype=True)


def test_dup_clear(A):
    C = A.dup(clear=True)
    assert C.dtype == A.dtype
    assert C.nvals == 0
    assert C.nrows == A.nrows
    assert C.ncols == A.ncols
    D = A.dup(dtypes.INT8, clear=True)
    assert D.dtype == dtypes.INT8
    assert D.nvals == 0
    assert D.nrows == A.nrows
    assert D.ncols == A.ncols


def test_from_coo():
    C = Matrix.from_coo([0, 1, 3], [1, 1, 2], [True, False, True])
    assert C.nrows == 4
    assert C.ncols == 3
    assert C.nvals == 3
    assert C.dtype == bool
    C2 = Matrix.from_coo([0, 1, 3], [1, 1, 2], [12.3, 12.4, 12.5], nrows=17, ncols=3)
    assert C2.nrows == 17
    assert C2.ncols == 3
    assert C2.nvals == 3
    assert C2.dtype == float
    C3 = Matrix.from_coo([0, 1, 1], [2, 1, 1], [1, 2, 3], nrows=10, dup_op=binary.times)
    assert C3.nrows == 10
    assert C3.ncols == 3
    assert C3.nvals == 2  # duplicates were combined
    assert C3.dtype == int
    assert C3[1, 1].new() == 6  # 2*3
    C3monoid = Matrix.from_coo([0, 1, 1], [2, 1, 1], [1, 2, 3], nrows=10, dup_op=monoid.times)
    assert C3.isequal(C3monoid)

    with pytest.raises(ValueError, match="Duplicate indices found"):
        # Duplicate indices requires a dup_op
        Matrix.from_coo([0, 1, 1], [2, 1, 1], [True, True, True])
    with pytest.raises(IndexOutOfBound, match="column index 2 is out of range for ncols=2"):
        # Specified ncols can't hold provided indexes
        Matrix.from_coo([0, 1, 3], [1, 1, 2], [12.3, 12.4, 12.5], nrows=17, ncols=2)
    with pytest.raises(ValueError, match="No row indices provided. Unable to infer nrows."):
        Matrix.from_coo([], [], [])

    # Changed: Assume empty value is float64 (like numpy)
    # with pytest.raises(ValueError, match="No values provided. Unable to determine type"):
    empty1 = Matrix.from_coo([], [], [], nrows=3, ncols=4)
    assert empty1.dtype == dtypes.FP64
    assert empty1.nrows == 3
    assert empty1.ncols == 4
    assert empty1.nvals == 0

    with pytest.raises(ValueError, match="Unable to infer"):
        Matrix.from_coo([], [], [], dtype=dtypes.INT64)
    with pytest.raises(ValueError, match="Unable to infer"):
        # could also raise b/c rows and columns are different sizes
        Matrix.from_coo([0], [], [0], dtype=dtypes.INT64)
    C4 = Matrix.from_coo([], [], [], nrows=3, ncols=4, dtype=dtypes.INT64)
    C5 = Matrix(dtypes.INT64, nrows=3, ncols=4)
    assert C4.isequal(C5, check_dtype=True)

    with pytest.raises(
        ValueError, match="`rows` and `columns` and `values` lengths must match: 1, 2, 1"
    ):
        Matrix.from_coo([0], [1, 2], [0])


def test_from_coo_scalar():
    C = Matrix.from_coo([0, 1, 3], [1, 1, 2], 7)
    assert C.nrows == 4
    assert C.ncols == 3
    assert C.nvals == 3
    assert C.dtype == dtypes.INT64
    if suitesparse:
        assert C.ss.is_iso
        assert C.ss.iso_value == 7
    assert C.reduce_scalar(monoid.any).new() == 7

    # iso drumps duplicates
    C = Matrix.from_coo([0, 1, 3, 0], [1, 1, 2, 1], 7)
    assert C.nrows == 4
    assert C.ncols == 3
    assert C.nvals == 3
    assert C.dtype == dtypes.INT64
    if suitesparse:
        assert C.ss.is_iso
        assert C.ss.iso_value == 7
    assert C.reduce_scalar(monoid.any).new() == 7
    # Given a dup_op, duplicates are combined as with one value per index
    C2 = Matrix.from_coo([0, 1, 3, 0], [1, 1, 2, 1], 7, dup_op=binary.any)
    assert C2.isequal(C, check_dtype=True)
    if suitesparse:
        assert C2.ss.is_iso
    for dup_op in [binary.plus, "min", monoid.times]:
        C2 = Matrix.from_coo([0, 1, 3, 0], [1, 1, 2, 1], 7, dup_op=dup_op)
        expected = Matrix.from_coo([0, 1, 3, 0], [1, 1, 2, 1], [7, 7, 7, 7], dup_op=dup_op)
        assert C2.isequal(expected, check_dtype=True)
    counts = Matrix.from_edgelist([(0, 1), (2, 0), (0, 1)], 1, dup_op=binary.plus)
    assert counts.isequal(Matrix.from_coo([0, 2], [1, 0], [2, 1]), check_dtype=True)
    C[0, 0] = 0
    if suitesparse:
        with pytest.raises(ValueError, match="not iso"):
            C.ss.iso_value


@pytest.mark.skipif("not suitesparse")
def test_ss_iso_value_of_an_empty_iso_matrix():
    # SuiteSparse marks a Matrix built from no tuples iso, and may mark other empty
    # results iso too. There is no value, so iso_value is an empty Scalar. A new empty
    # Matrix is not iso, and whether D is depends on the SuiteSparse version.
    # Regression: iso_value leaked StopIteration (RuntimeError inside a generator).
    C = Matrix.from_coo([], [], 7, nrows=3, ncols=2)
    D = Matrix.from_coo([0], [1], [1.0], nrows=3, ncols=2).select("==", 2).new()
    E = Matrix(int, 3, 2)
    assert C.ss.is_iso
    assert not E.ss.is_iso
    for M in [C, D, E]:
        if M.ss.is_iso:
            value = M.ss.iso_value
            assert isinstance(value, Scalar)
            assert value.dtype == M.dtype
            assert value.is_empty
        else:
            with pytest.raises(ValueError, match="not iso"):
                M.ss.iso_value


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("method", ["export", "unpack"])
@pytest.mark.parametrize("fmt", ["fullr", "fullc"])
def test_ss_export_full_of_a_matrix_that_is_not_full(method, fmt):
    # SuiteSparse refuses with GrB_INVALID_VALUE and sets no message, so the error
    # names the missing entries itself. Regression: the message was blank.
    A = Matrix.from_coo([0], [1], [2.0], nrows=2, ncols=2)
    with pytest.raises(InvalidValue, match="1 of 4 entries is not full"):
        getattr(A.ss, method)(fmt)
    assert A.isequal(Matrix.from_coo([0], [1], [2.0], nrows=2, ncols=2))


def test_from_coo_default_values():
    B = Matrix.from_coo([1, 3], [2, 4])
    C = Matrix.from_coo([1, 3], [2, 4], [1.0, 1.0])
    assert B.isequal(C, check_dtype=True)


def test_clear(A):
    A.clear()
    assert A.nvals == 0
    assert A.nrows == 7
    assert A.ncols == 7


def test_resize(A):
    assert A.nrows == 7
    assert A.ncols == 7
    assert A.nvals == 12
    A.resize(10, 11)
    assert A.nrows == 10
    assert A.ncols == 11
    assert A.nvals == 12
    assert compute(A[9, 9].new().value) is None
    A.resize(4, 1)
    assert A.nrows == 4
    assert A.ncols == 1
    assert A.nvals == 1


def test_nrows(A):
    assert A.nrows == 7


def test_ncols(A):
    assert A.ncols == 7


def test_nvals(A):
    assert A.nvals == 12


@pytest.mark.skipif("not suitesparse")
def test_nvals_and_shape_raise_the_graphblas_error():
    # export(give_ownership=True) leaves no GraphBLAS object, so these calls fail with
    # the error that checking the object itself gives (``_nvals``). A.T reports against
    # A, since there is no error function for a TransposedMatrix. Regression: the error
    # was an EmptyObject about an internal C scalar.
    A = Matrix.from_coo([0], [1], [1.5], nrows=2, ncols=3)
    v = Vector.from_coo([0], [1.5], size=3)
    A.ss.export(give_ownership=True)
    v.ss.export(give_ownership=True)
    matrix_names = ["nrows", "ncols", "nvals"]
    for obj, ref, names in [
        (A, A, matrix_names),
        (A.T, A, matrix_names),
        (v, v, ["size", "nvals"]),
    ]:
        with pytest.raises(NullPointer) as expected:
            ref._nvals
        for name in names:
            with pytest.raises(NullPointer) as got:
                getattr(obj, name)
            assert str(got.value) == str(expected.value), name


@pytest.mark.skipif("not suitesparse")
def test_ss_export_failing_after_graphblas_frees_the_object(monkeypatch):
    # GraphBLAS frees the object as it hands its arrays over, so an error after that
    # (here in claiming the values) must leave the Python object with a NULL handle.
    # Regression: a later call read freed memory, and collection freed the object again.
    import gc

    import graphblas.core.ss.matrix as ss_matrix
    import graphblas.core.ss.vector as ss_vector

    def fail(*args):
        raise RuntimeError("claim failed")

    monkeypatch.setattr(ss_matrix, "claim_buffer_2d", fail)
    monkeypatch.setattr(ss_vector, "claim_buffer", fail)
    A = Matrix.from_dense([[1.5, 2.5], [3.5, 4.5]])
    v = Vector.from_dense([1.5, 2.5])
    for obj, format, nvals in [(A, "fullr", 4), (v, "full", 2)]:
        with pytest.raises(RuntimeError, match="claim failed"):
            obj.ss.export(format)  # exports a copy
        gc.collect()  # frees the copy
        assert obj.nvals == nvals
        with pytest.raises(RuntimeError, match="claim failed"):
            obj.ss.export(format, give_ownership=True)
        with pytest.raises(NullPointer):
            obj._nvals


def test_build(A):
    assert A.nvals == 12
    A.clear()
    A.build([0, 6], [0, 1], [1, 2])
    assert A.nvals == 2
    with pytest.raises(OutputNotEmpty):
        A.build([1, 5], [2, 3], [3, 4])
    assert A.nvals == 2  # nothing should be modified
    # We can clear though
    A.build([1, 2, 5], [1, 2, 3], [2, 3, 4], clear=True)
    assert A.nvals == 3
    A.clear()
    with pytest.raises(IndexOutOfBound, match="row index 11 is out of range for nrows=7"):
        A.build([0, 11], [0, 0], [1, 1])
    with pytest.raises(IndexOutOfBound, match="column index 11 is out of range for ncols=7"):
        Matrix.from_coo([0, 8], [11, 0], 1, nrows=9, ncols=7)  # one value for all
    B = Matrix(int, nrows=2, ncols=2)
    B.build([0, 11], [0, 0], [1, 1], nrows=12)
    assert B.isequal(Matrix.from_coo([0, 11], [0, 0], [1, 1], ncols=2))
    C = Matrix(int, nrows=2, ncols=2)
    C.build([0, 0], [0, 11], [1, 1], ncols=12)
    assert C.isequal(Matrix.from_coo([0, 0], [0, 11], [1, 1], nrows=2))


@pytest.mark.skipif("not suitesparse")
def test_ss_build_scalar(A):
    assert A.nvals == 12
    with pytest.raises(OutputNotEmpty):
        A.ss.build_scalar([1, 5], [2, 3], 3)
    A.clear()
    A.ss.build_scalar([0, 6], [0, 1], 1)
    assert A.nvals == 2
    assert A.ss.is_iso
    A.clear()
    with pytest.raises(ValueError, match="lengths must match"):
        A.ss.build_scalar([0, 6], [0, 1, 2], 1)
    with pytest.raises(EmptyObject):
        A.ss.build_scalar([0, 5], [0, 1], None)


def test_extract_values(A):
    rows, cols, vals = A.to_coo(dtype=int)
    np.testing.assert_array_equal(rows, (0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 6))
    np.testing.assert_array_equal(cols, (1, 3, 4, 6, 5, 0, 2, 5, 2, 2, 3, 4))
    np.testing.assert_array_equal(vals, (2, 3, 8, 4, 1, 3, 3, 7, 1, 5, 7, 3))
    assert rows.dtype == np.uint64
    assert cols.dtype == np.uint64
    assert vals.dtype == np.int64
    Trows, Tcols, Tvals = A.T.to_coo(dtype=float)
    np.testing.assert_array_equal(rows, Tcols)
    np.testing.assert_array_equal(cols, Trows)
    np.testing.assert_array_equal(vals, Tvals)
    assert Trows.dtype == np.uint64
    assert Tcols.dtype == np.uint64
    assert Tvals.dtype == np.float64


def test_extract_element(A):
    assert A[3, 0].new() == 3
    assert A[1, 6].new() == 4
    with pytest.raises(TypeError, match="enable automatic"):
        A[1, 6].value
    assert A.T[6, 1].new() == 4
    s = A[0, 0].new()
    assert compute(s.value) is None
    assert s.dtype == "INT64"
    s = A[1, 6].new(dtype=float)
    assert s.value == 4.0
    assert s.dtype == "FP64"
    # Extracting a missing element empties a Scalar that has a value.  Each B[i, j] below
    # is missing and B[j, i] is not, so mixing up the transpose would fill `s` instead.
    for is_cscalar in [True, False]:
        for B, (i, j) in [(A, (1, 0)), (A.T, (0, 1))]:
            s = Scalar.from_value(5, is_cscalar=is_cscalar)
            s << B[i, j]
            assert s.is_empty


@pytest.mark.skipif("not suitesparse")
def test_extract_element_raises_the_graphblas_error():
    # export(give_ownership=True) leaves no GraphBLAS object, so the extract fails with
    # the same error into a C scalar as into a GrB_Scalar, for A.T too, which has no
    # error function of its own. Regression: into a C scalar, the error was an
    # EmptyObject about the output.
    A = Matrix.from_coo([0], [1], [1.5], nrows=2, ncols=3)
    v = Vector.from_coo([0], [1.5], size=3)
    A.ss.export(give_ownership=True)
    v.ss.export(give_ownership=True)
    for expr in [A[0, 1], A.T[1, 0], v[0]]:
        texts = []
        for is_cscalar in [False, True]:
            with pytest.raises(NullPointer) as exc_info:
                expr.new(is_cscalar=is_cscalar)
            texts.append(str(exc_info.value))
        assert texts[0] == texts[1], (expr, texts)


def test_set_element(A):
    assert compute(A[1, 1].new().value) is None
    assert A[3, 0].new() == 3
    A[1, 1].update(21)
    A[3, 0] << -5
    assert A[1, 1].new() == 21
    assert A[3, 0].new() == -5


def test_remove_element(A):
    assert A[3, 0].new() == 3
    del A[3, 0]
    assert compute(A[3, 0].new().value) is None
    assert A[6, 3].new() == 7
    # with pytest.raises(TypeError, match="Remove Element only supports"):
    del A[3:5, 3]  # Now okay


def test_mxm(A):
    C = A.mxm(A, semiring.plus_times).new()
    result = Matrix.from_coo(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 3, 3, 4, 5, 6, 6, 6],
        [0, 2, 4, 6, 2, 3, 4, 5, 2, 1, 3, 5, 2, 5, 0, 2, 5],
        [9, 9, 16, 8, 20, 28, 12, 56, 1, 6, 9, 3, 7, 1, 21, 21, 26],
    )
    assert C.isequal(result)


def test_mxm_transpose(A):
    C = A.dup()
    C << A.mxm(A.T, semiring.plus_times)
    result = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6],
        [0, 6, 1, 6, 2, 4, 3, 5, 6, 2, 4, 3, 5, 6, 0, 1, 3, 5, 6],
        [13, 21, 80, 24, 1, 7, 18, 3, 15, 7, 49, 3, 1, 5, 21, 24, 15, 5, 83],
    )
    assert C.isequal(result)
    C << A.T.mxm(A, semiring.plus_times)
    result2 = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 6, 6],
        [0, 2, 1, 3, 0, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 6, 5, 4, 6],
        [9, 9, 4, 6, 9, 35, 35, 15, 6, 35, 58, 21, 15, 21, 73, 32, 50, 32, 16],
    )
    assert C.isequal(result2)


def test_mxm_nonsquare():
    A = Matrix.from_coo([0, 0, 0], [0, 2, 4], [1, 2, 3], nrows=1, ncols=5)
    B = Matrix.from_coo([0, 2, 4], [0, 0, 0], [10, 20, 30], nrows=5, ncols=1)
    C = Matrix(A.dtype, nrows=1, ncols=1)
    C << A.mxm(B, semiring.max_plus)
    assert C[0, 0].new() == 33
    C1 = A.mxm(B, semiring.max_plus).new()
    assert C1.isequal(C)
    C2 = A.T.mxm(B.T, semiring.max_plus).new()
    assert C2.nrows == 5
    assert C2.ncols == 5


def test_mxm_mask(A):
    val_mask = Matrix.from_coo([0, 3, 4], [2, 3, 2], [True, True, True], nrows=7, ncols=7)
    struct_mask = Matrix.from_coo([0, 3, 4], [2, 3, 2], [1, 0, 0], nrows=7, ncols=7)
    C = A.dup()
    C(val_mask.V) << A.mxm(A, semiring.plus_times)
    result = Matrix.from_coo(
        [0, 0, 0, 1, 1, 2, 3, 3, 3, 4, 4, 5, 6, 6, 6],
        [1, 2, 3, 4, 6, 5, 0, 2, 3, 2, 5, 2, 2, 3, 4],
        [2, 9, 3, 8, 4, 1, 3, 3, 9, 7, 7, 1, 5, 7, 3],
    )
    assert C.isequal(result)
    C = A.dup()
    C(~val_mask.V) << A.mxm(A, semiring.plus_times)
    result2 = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 1, 2, 3, 3, 5, 6, 6, 6],
        [0, 4, 6, 2, 3, 4, 5, 2, 1, 5, 5, 0, 2, 5],
        [9, 16, 8, 20, 28, 12, 56, 1, 6, 3, 1, 21, 21, 26],
    )
    assert C.isequal(result2)
    C = A.dup()
    C(struct_mask.S, replace=True).update(A.mxm(A, semiring.plus_times))
    result3 = Matrix.from_coo([0, 3, 4], [2, 3, 2], [9, 9, 7], nrows=7, ncols=7)
    assert C.isequal(result3)
    C2 = A.mxm(A, semiring.plus_times).new(mask=struct_mask.S)
    assert C2.isequal(result3)
    with pytest.raises(TypeError, match="Mask must be"):
        A.mxm(A).new(mask=struct_mask)  # would be okay if bool mask, but it's not


def test_mxm_accum(A):
    A(binary.plus) << A.mxm(A, semiring.plus_times)
    # fmt: off
    result = Matrix.from_coo(
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6],
        [0, 1, 2, 3, 4, 6, 2, 3, 4, 5, 6, 2, 5, 0, 1, 2, 3, 5, 2, 5, 2, 5, 0, 2, 3, 4, 5],
        [9, 2, 9, 3, 16, 8, 20, 28, 20, 56, 4, 1, 1, 3, 6, 3, 9, 3, 7, 7, 1, 1, 21, 26, 7, 3, 26],
    )
    # fmt: on
    assert A.isequal(result)


def test_mxv(A, v):
    w = A.mxv(v, semiring.plus_times).new()
    result = Vector.from_coo([0, 1, 6], [5, 16, 13])
    assert w.isequal(result)


def test_ewise_mult(A):
    # Binary, Monoid, and Semiring
    B = Matrix.from_coo([0, 0, 5], [1, 2, 2], [5, 4, 8], nrows=7, ncols=7)
    result = Matrix.from_coo([0, 5], [1, 2], [10, 8], nrows=7, ncols=7)
    C = A.ewise_mult(B, binary.times).new()
    assert C.isequal(result)
    C() << A.ewise_mult(B, monoid.times)
    assert C.isequal(result)
    with pytest.raises(TypeError, match="Expected type: BinaryOp, Monoid"):
        A.ewise_mult(B, semiring.plus_times)


def test_ewise_add(A):
    # Binary, Monoid, and Semiring
    B = Matrix.from_coo([0, 0, 5], [1, 2, 2], [5, 4, 8], nrows=7, ncols=7)
    result = Matrix.from_coo(
        [0, 3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [2, 0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [4, 3, 5, 3, 8, 5, 3, 7, 8, 3, 1, 7, 4],
    )
    A.ewise_add(B, binary.second)  # okay now
    # surprising that SECOND(x, empty) == x
    C = A.ewise_add(B, binary.second).new()
    assert C.isequal(result)
    C << A.ewise_add(B, monoid.max)
    assert C.isequal(result)
    C << A.ewise_add(B, binary.max)
    assert C.isequal(result)
    with pytest.raises(TypeError, match="Expected type: BinaryOp, Monoid"):
        A.ewise_add(B, semiring.max_minus)


def test_extract(A):
    C = Matrix(A.dtype, 3, 4)
    result = Matrix.from_coo(
        [0, 0, 1, 2, 2, 2], [0, 2, 1, 1, 2, 3], [2, 3, 3, 5, 7, 3], nrows=3, ncols=4
    )
    C << A[[0, 3, 6], [1, 2, 3, 4]]
    assert C.isequal(result)
    C << A[0::3, 1:5]
    assert C.isequal(result)
    C << A[[0, 3, 6], 1:5:1]
    assert C.isequal(result)
    C2 = A[[0, 3, 6], [1, 2, 3, 4]].new()
    assert C2.isequal(result)


def test_extract_row(A):
    w = Vector(A.dtype, 3)
    result = Vector.from_coo([1, 2], [5, 3], size=3)
    w << A[6, [0, 2, 4]]
    assert w.isequal(result)
    w << A[6, :5:2]
    assert w.isequal(result)
    w << A.T[[0, 2, 4], 6]
    assert w.isequal(result)
    w2 = A[6, [0, 2, 4]].new()
    assert w2.isequal(result)
    with pytest.raises(TypeError):
        # Should be list, not tuple (although tuple isn't so bad)
        A[6, (0, 2, 4)]
    w3 = A[6, np.array([0, 2, 4])].new()
    assert w3.isequal(result)
    with pytest.raises(TypeError, match="Invalid dtype"):
        A[6, np.array([0, 2, 4], dtype=float)]
    with pytest.raises(TypeError, match="Invalid number of dimensions"):
        A[6, np.array([[0, 2, 4]])]


def test_extract_column(A):
    w = Vector(A.dtype, 3)
    result = Vector.from_coo([1, 2], [3, 1], size=3)
    w << A[[1, 3, 5], 2]
    assert w.isequal(result)
    w << A[1:6:2, 2]
    assert w.isequal(result)
    w << A.T[2, [1, 3, 5]]
    assert w.isequal(result)
    w2 = A[1:6:2, 2].new()
    assert w2.isequal(result)


def test_extract_assign_empty_index(A):
    """An empty list, range or generator index selects nothing, as an empty integer array does.

    For a list, the shapes are numpy's. This catches an empty index that becomes a float64
    array, which the dtype check rejects.
    """
    empty = np.array([], np.int64)
    assert A[[], 2].new().isequal(Vector(A.dtype, 0))
    assert A[6, []].new().isequal(Vector(A.dtype, 0))
    assert A.T[[], 2].new().isequal(Vector(A.dtype, 0))
    assert A[[], :].new().isequal(Matrix(A.dtype, 0, 7))
    assert A[:, []].new().isequal(Matrix(A.dtype, 7, 0))
    assert A[range(0), 2].new().isequal(Vector(A.dtype, 0))
    assert A[6, (i for i in [])].new().isequal(Vector(A.dtype, 0))
    # Two lists select a submatrix (numpy pairs them instead), here with no rows
    assert A[[], [1, 2]].new().isequal(A[empty, [1, 2]].new())
    assert A[[], [1, 2]].new().shape == (0, 2)
    B = A.dup()
    B[[], 2] = 100
    B[6, []] << Vector(A.dtype, 0)
    B[[], :] = 100
    assert B.isequal(A)


def test_extract_input_mask():
    # A       M
    # 0 1 2   _ 0 1
    # 3 4 5   2 3 _
    A = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1],
        [0, 1, 2, 0, 1, 2],
        [0, 1, 2, 3, 4, 5],
    )
    M = Matrix.from_coo(
        [0, 0, 1, 1],
        [1, 2, 0, 1],
        [0, 1, 2, 3],
    )
    m = M[0, :].new()
    MT = M.T.new()
    # Matrix structure mask
    result = A[0, [0, 1]].new(input_mask=M.S)
    expected = Vector.from_coo([1], [1])
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=M.S) << A[0, [0, 1]]
    assert result.isequal(expected)

    # Vector mask
    result = A[0, [0, 1]].new(input_mask=m.S)
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=m.S) << A[0, [0, 1]]
    assert result.isequal(expected)

    # Matrix value mask
    result = A[0, [1, 2]].new(input_mask=M.V)
    expected = Vector.from_coo([1], [2], size=2)
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=M.V) << A[0, [1, 2]]
    assert result.isequal(expected)

    with pytest.raises(ValueError, match="Shape of `input_mask` does not match shape of input"):
        A[0, [0, 1]].new(input_mask=MT.S)
    with pytest.raises(ValueError, match="Shape of `input_mask` does not match shape of input"):
        m(input_mask=MT.S) << A[0, [0, 1]]
    with pytest.raises(
        ValueError, match="Size of `input_mask` Vector does not match ncols of Matrix"
    ):
        A[0, [0]].new(input_mask=expected.S)
    with pytest.raises(
        ValueError, match="Size of `input_mask` Vector does not match ncols of Matrix"
    ):
        m(input_mask=expected.S) << A[0, [0]]
    with pytest.raises(
        ValueError, match="Size of `input_mask` Vector does not match nrows of Matrix"
    ):
        A[[0], 0].new(input_mask=m.S)
    with pytest.raises(
        ValueError, match="Size of `input_mask` Vector does not match nrows of Matrix"
    ):
        m(input_mask=m.S) << A[[0], 0]
    with pytest.raises(
        TypeError, match="Got Vector `input_mask` when extracting a submatrix from a Matrix"
    ):
        A[[0], [0]].new(input_mask=expected.S)
    with pytest.raises(
        TypeError, match="Got Vector `input_mask` when extracting a submatrix from a Matrix"
    ):
        A(input_mask=expected.S) << A[[0], [0]]
    with pytest.raises(ValueError, match="input_mask"):
        A[0, 0].new(input_mask=M.S)
    with pytest.raises(TypeError, match="mask and input_mask arguments cannot both be given"):
        A[0, [0, 1]].new(input_mask=M.S, mask=expected.S)
    with pytest.raises(TypeError, match="mask and input_mask arguments cannot both be given"):
        A(input_mask=M.S, mask=expected.S)
    with pytest.raises(TypeError, match="Mask must be"):
        A[0, [0, 1]].new(input_mask=M)
    with pytest.raises(TypeError, match="Mask must be"):
        A(input_mask=M)
    with pytest.raises(TypeError, match="Mask object must be type Vector"):
        expected[[0, 1]].new(input_mask=M.S)
    with pytest.raises(TypeError, match="Mask object must be type Vector"):
        expected(input_mask=M.S) << expected[[0, 1]]
    with pytest.raises(AttributeError, match="new"):
        A.new(input_mask=M.S)
    with pytest.raises(TypeError, match="`input_mask` argument may only be used for extract"):
        A(input_mask=M.S) << A.apply(unary.ainv)
    with pytest.raises(TypeError, match="`input_mask` argument may only be used for extract"):
        A(input_mask=M.S)[[0], [0]] = 1
    with pytest.raises(TypeError, match="`input_mask` argument may only be used for extract"):
        A(input_mask=M.S)[[0], [0]]

    # With transpose input value
    # Matrix structure mask
    result = A.T[[0, 1], 0].new(input_mask=MT.S)
    expected = Vector.from_coo([1], [1])
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=MT.S) << A.T[[0, 1], 0]
    assert result.isequal(expected)

    # Vector mask
    result = A.T[[0, 1], 0].new(input_mask=m.S)
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=m.S) << A.T[[0, 1], 0]
    assert result.isequal(expected)

    # Matrix value mask
    result = A.T[[1, 2], 0].new(input_mask=MT.V)
    expected = Vector.from_coo([1], [2], size=2)
    assert result.isequal(expected)
    # again
    result.clear()
    result(input_mask=MT.V) << A.T[[1, 2], 0]
    assert result.isequal(expected)


def test_extract_with_matrix(A):
    with pytest.raises(TypeError, match="Invalid type for index"):
        A[A.T, 1].new()
    with pytest.raises(TypeError, match="Invalid type for index"):
        A[A, [1]].new()
    with pytest.raises(TypeError, match="Invalid type for index"):
        A[[0], A.V].new()


def test_assign(A):
    B = Matrix.from_coo([0, 0, 1], [0, 1, 0], [9, 8, 7])
    result = Matrix.from_coo(
        [0, 0, 2, 3, 0, 3, 5, 6, 0, 6, 1, 6, 4, 1],
        [0, 5, 0, 0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6],
        [9, 8, 7, 3, 2, 3, 1, 5, 3, 7, 8, 3, 7, 4],
    )
    C = A.dup()
    C()[[0, 2], [0, 5]] = B
    assert C.isequal(result)
    C = A.dup()
    C[:3:2, :6:5]() << B
    assert C.isequal(result)
    nvals = C.nvals
    C(C.S) << 1
    assert C.nvals == nvals
    assert C.reduce_scalar().new() == nvals
    with pytest.raises(TypeError, match="Invalid type for index"):
        C[C, [1]] = C
    C << 1  # Now okay
    assert C.nvals == C.nrows * C.ncols


def test_assign_wrong_dims(A):
    B = Matrix.from_coo([0, 0, 1], [0, 1, 0], [9, 8, 7])
    with pytest.raises(DimensionMismatch):
        A[[0, 2, 4], [0, 5]] = B


def test_assign_row(A, v):
    result = Matrix.from_coo(
        [3, 3, 5, 6, 6, 1, 6, 2, 4, 1, 0, 0, 0, 0],
        [0, 2, 2, 2, 3, 4, 4, 5, 5, 6, 1, 3, 4, 6],
        [3, 3, 1, 5, 7, 8, 3, 1, 7, 4, 1, 1, 2, 0],
    )
    C = A.dup()
    C[0, :] = v
    assert C.isequal(result)


def test_subassign_row_col():
    A = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
    m = Vector.from_coo([1], [True])
    v = Vector.from_coo([0, 1], [10, 20])

    A[[0, 1], 0](m.S) << v
    result1 = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 20, 4, 5, 6, 7, 8],
    )
    assert A.isequal(result1)

    A[1, [1, 2]](m.V, accum=binary.plus).update(v)
    result2 = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 20, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result2)

    A[[0, 1], 0](m.S, binary.plus, replace=True) << v
    result3 = Matrix.from_coo(
        [0, 0, 1, 1, 1, 2, 2, 2],
        [1, 2, 0, 1, 2, 0, 1, 2],
        [1, 2, 40, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result3)

    with pytest.raises(DimensionMismatch):
        A(m.S)[[0, 1], 0] << v

    A[[0, 1], 0](m.S) << 99
    result4 = Matrix.from_coo(
        [0, 0, 1, 1, 1, 2, 2, 2],
        [1, 2, 0, 1, 2, 0, 1, 2],
        [1, 2, 99, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result4)

    A[[1, 2], 0](m.S, binary.plus, replace=True) << 100
    result5 = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2],
        [1, 2, 1, 2, 0, 1, 2],
        [1, 2, 4, 25, 106, 7, 8],
    )
    assert A.isequal(result5)

    A[2, [0, 1]](m.S) << -1
    result6 = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2],
        [1, 2, 1, 2, 0, 1, 2],
        [1, 2, 4, 25, 106, -1, 8],
    )
    assert A.isequal(result6)


def test_subassign_matrix():
    A = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
    )
    m = Matrix.from_coo([1], [0], [True])
    v = Matrix.from_coo([0, 1], [0, 0], [10, 20])
    mT = m.T.new()

    A[[0, 1], [0]](m.S) << v
    result1 = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 20, 4, 5, 6, 7, 8],
    )
    assert A.isequal(result1)

    A[[1], [1, 2]](mT.V, accum=binary.plus) << v.T
    result2 = Matrix.from_coo(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 1, 2, 20, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result2)

    A[[0, 1], [0]](m.S, binary.plus, replace=True) << v
    result3 = Matrix.from_coo(
        [0, 0, 1, 1, 1, 2, 2, 2],
        [1, 2, 0, 1, 2, 0, 1, 2],
        [1, 2, 40, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result3)

    with pytest.raises(DimensionMismatch):
        A(m.S)[[0, 1], [0]] << v

    A[[0, 1], [0]](m.S) << 99
    result4 = Matrix.from_coo(
        [0, 0, 1, 1, 1, 2, 2, 2],
        [1, 2, 0, 1, 2, 0, 1, 2],
        [1, 2, 99, 4, 25, 6, 7, 8],
    )
    assert A.isequal(result4)

    A[[1, 2], [0]](m.S, binary.plus, replace=True) << 100
    result5 = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2],
        [1, 2, 1, 2, 0, 1, 2],
        [1, 2, 4, 25, 106, 7, 8],
    )
    assert A.isequal(result5)

    A[[2], [0, 1]](mT.S) << -1
    result6 = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2],
        [1, 2, 1, 2, 0, 1, 2],
        [1, 2, 4, 25, 106, -1, 8],
    )
    assert A.isequal(result6)


def test_assign_column(A, v):
    result = Matrix.from_coo(
        [3, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1, 1, 3, 4, 6],
        [0, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 1, 1, 1],
        [3, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4, 1, 1, 2, 0],
    )
    C = A.dup()
    C[:, 1] = v
    assert C.isequal(result)


def test_assign_row_scalar(A, v):
    C = A.dup()
    C[0, :](v.S) << v
    D = A.dup()
    D(v.S)[0, :] << v
    assert C.isequal(D)

    C[:, :](C.S) << 1

    with pytest.raises(
        TypeError, match="Unable to use Vector mask on Matrix assignment to a Matrix"
    ):
        C[:, :](v.S) << 1
    with pytest.raises(
        TypeError, match="Unable to use Vector mask on single element assignment to a Matrix"
    ):
        C[0, 0](v.S) << 1

    with pytest.raises(TypeError):
        C[0, 0](v.S) << v
    with pytest.raises(TypeError):
        C(v.S)[0, 0] << v
    with pytest.raises(TypeError):
        C[0, 0](C.S) << v
    with pytest.raises(TypeError):
        C(C.S)[0, 0] << v

    with pytest.raises(TypeError):
        C[0, 0](v.S) << C
    with pytest.raises(TypeError):
        C[0, 0](C.S) << C

    C = A.dup()
    C(v.S)[0, :] = 10
    result = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1, 0, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 4, 6],
        [3, 10, 3, 1, 5, 10, 7, 8, 3, 1, 7, 4, 10, 10],
    )
    assert C.isequal(result)


def test_assign_row_col_matrix_mask():
    # A         B       v1      v2
    # 0 1       4 _     100     10
    # 2 _       0 5             20
    A = Matrix.from_coo([0, 0, 1], [0, 1, 0], [0, 1, 2])
    B = Matrix.from_coo([0, 1, 1], [0, 0, 1], [4, 0, 5])
    v1 = Vector.from_coo([0], [100])
    v2 = Vector.from_coo([0, 1], [10, 20])

    # row assign
    C = A.dup()
    C(B.S)[0, :] << v2
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [10, 1, 2])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, accum=binary.plus)[1, :] = v2
    result = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 12, 20])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, replace=True)[1, :] << v2
    result = Matrix.from_coo([0, 1, 1], [0, 0, 1], [0, 10, 20])
    assert C.isequal(result)

    # col assign
    C = A.dup()
    C(B.S)[:, 0] = v2
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [10, 1, 20])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, accum=binary.plus)[:, 1] << v2
    result = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 2, 20])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, replace=True)[:, 1] = v2
    result = Matrix.from_coo([0, 1, 1], [0, 0, 1], [0, 2, 20])
    assert C.isequal(result)

    # row assign scalar (as a sanity check)
    C = A.dup()
    C(B.S)[0, :] = 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 2])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, accum=binary.plus)[1, :] << 100
    result = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 102, 100])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, replace=True)[1, :] = 100
    result = Matrix.from_coo([0, 1, 1], [0, 0, 1], [0, 100, 100])
    assert C.isequal(result)

    # col assign scalar (as a sanity check)
    C = A.dup()
    C(B.S)[:, 0] << 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 100])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, accum=binary.plus)[:, 1] = 100
    result = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 2, 100])
    assert C.isequal(result)

    C = A.dup()
    C(B.S, replace=True)[:, 1] << 100
    result = Matrix.from_coo([0, 1, 1], [0, 0, 1], [0, 2, 100])
    assert C.isequal(result)

    # row subassign
    C = A.dup()
    C[0, :](v2.S) << v2
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [10, 20, 2])
    assert C.isequal(result)

    C = A.dup()
    C[0, [0]](v1.S) << v1
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 2])
    assert C.isequal(result)

    with pytest.raises(
        TypeError, match="Indices for subassign imply Vector submask, but got Matrix mask instead"
    ):
        C[0, :](B.S) << v2

    # col subassign
    C = A.dup()
    C[:, 0](v2.S) << v2
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [10, 1, 20])
    assert C.isequal(result)

    C = A.dup()
    C[[0], 0](v1.S) << v1
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 2])
    assert C.isequal(result)

    with pytest.raises(
        TypeError, match="Indices for subassign imply Vector submask, but got Matrix mask instead"
    ):
        C[:, 0](B.S) << v2

    # row subassign scalar
    C = A.dup()
    C[0, :](v2.S) << 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 100, 2])
    assert C.isequal(result)

    C = A.dup()
    C[0, [0]](v1.S) << 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 2])
    assert C.isequal(result)

    with pytest.raises(
        TypeError, match="Indices for subassign imply Vector submask, but got Matrix mask instead"
    ):
        C[:, 0](B.S) << 100

    # col subassign scalar
    C = A.dup()
    C[:, 0](v2.S) << 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 100])
    assert C.isequal(result)

    C = A.dup()
    C[[0], 0](v1.S) << 100
    result = Matrix.from_coo([0, 0, 1], [0, 1, 0], [100, 1, 2])
    assert C.isequal(result)

    with pytest.raises(
        TypeError, match="Indices for subassign imply Vector submask, but got Matrix mask instead"
    ):
        C[:, 0](B.S) << 100

    # Bad subassign
    with pytest.raises(TypeError, match="Single element assign does not accept a submask"):
        C[0, 0](B.S) << 100


@pytest.mark.parametrize("index", [slice(12), list(range(12))])
def test_subassign_combos(index):
    #         0  1  2  3  4  5  6  7  8  9 10 11 12 13
    # mask    1  1  1  1  0  0  0  0  _  _  _  _
    # val     1  2  _  _  3  4  _  _  5  6  _  _
    # self   10  _ 20  _ 30  _ 40  _ 50  _ 60  _ 70  _
    mask_base = Vector.from_coo(
        [0, 1, 2, 3, 4, 5, 6, 7], [1, 1, 1, 1, 0, 0, 0, 0], size=12, name="mask"
    )
    val_base = Vector.from_coo([0, 1, 4, 5, 8, 9], [1, 2, 3, 4, 5, 6], size=12)
    self_base = Vector.from_coo([0, 2, 4, 6, 8, 10, 12], [10, 20, 30, 40, 50, 60, 70], size=14)

    S = gb.core.mask.StructuralMask
    V = gb.core.mask.ValueMask
    CS = gb.core.mask.ComplementedStructuralMask
    CV = gb.core.mask.ComplementedValueMask
    params = [  # mask_type, replace, indices, values
        [S, False, [0, 1, 2, 4, 5, 6, 8, 10, 12], [11, 2, 20, 33, 4, 40, 50, 60, 70]],
        [V, False, [0, 1, 2, 4, 6, 8, 10, 12], [11, 2, 20, 30, 40, 50, 60, 70]],
        [CS, False, [0, 2, 4, 6, 8, 9, 10, 12], [10, 20, 30, 40, 55, 6, 60, 70]],
        [CV, False, [0, 2, 4, 5, 6, 8, 9, 10, 12], [10, 20, 33, 4, 40, 55, 6, 60, 70]],
        [S, True, [0, 1, 2, 4, 5, 6, 12], [11, 2, 20, 33, 4, 40, 70]],
        [V, True, [0, 1, 2, 12], [11, 2, 20, 70]],
        [CS, True, [8, 9, 10, 12], [55, 6, 60, 70]],
        [CV, True, [4, 5, 6, 8, 9, 10, 12], [33, 4, 40, 55, 6, 60, 70]],
    ]
    # Vector-Vector
    for mask_type, replace, indices, values in params:
        self = self_base.dup(name="self")
        mask = mask_type(mask_base)
        val = val_base
        self[index](binary.plus, mask, replace=replace) << val
        expected = Vector.from_coo(indices, values, size=14, name="expected")
        if not self.isequal(expected):  # pragma: no cover (debug)
            print(mask_type, replace)
            print(expected)
            print(self)
            raise AssertionError("incorrect; see printed data")

    def asrow(v):
        Row = Matrix(v.dtype, nrows=1, ncols=v.size, name=v.name)
        Row[0, :] = v
        return Row

    # Matrix-vector (row-wise)
    for mask_type, replace, indices, values in params:
        self = asrow(self_base)
        mask = mask_type(mask_base)
        val = val_base
        self[0, index](binary.plus, mask, replace=replace) << val
        expected = Vector.from_coo(indices, values, size=14, name="expected")
        expected = asrow(expected)
        if not self.isequal(expected):  # pragma: no cover (debug)
            print(mask_type, replace)
            print(expected)
            print(self)
            raise AssertionError("incorrect; see printed data")

    def ascol(v):
        Col = Matrix(v.dtype, nrows=v.size, ncols=1, name=v.name)
        Col[:, 0] = v
        return Col

    # Matrix-vector (column-wwise)
    for mask_type, replace, indices, values in params:
        self = ascol(self_base)
        mask = mask_type(mask_base)
        val = val_base
        self[index, 0](binary.plus, mask, replace=replace) << val
        expected = Vector.from_coo(indices, values, size=14, name="expected")
        expected = ascol(expected)
        if not self.isequal(expected):  # pragma: no cover (debug)
            print(mask_type, replace)
            print(expected)
            print(self)
            raise AssertionError("incorrect; see printed data")

    # Matrix-matrix
    for mask_type, replace, indices, values in params:
        self = asrow(self_base)
        mask = mask_type(asrow(mask_base))
        val = asrow(val_base)
        self[[0], index](binary.plus, mask, replace=replace) << val
        expected = Vector.from_coo(indices, values, size=14, name="expected")
        expected = asrow(expected)
        if not self.isequal(expected):  # pragma: no cover (debug)
            print(mask_type, replace)
            print(expected)
            print(self)
            raise AssertionError("incorrect; see printed data")


def test_assign_column_scalar(A, v):
    C = A.dup()
    C[:, 0](v.S) << v
    D = A.dup()
    D(v.S)[:, 0] << v
    assert C.isequal(D)

    C = A.dup()
    C[:, 1] = v
    C(v.S)[:, 1] = 10
    result = Matrix.from_coo(
        [3, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1, 1, 3, 4, 6],
        [0, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 1, 1, 1],
        [3, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4, 10, 10, 10, 10],
    )
    assert C.isequal(result)

    C(v.V, replace=True, accum=binary.plus)[:, 1] = 20
    result = Matrix.from_coo(
        [3, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1, 1, 3, 4],
        [0, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 1, 1],
        [3, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4, 30, 30, 30],
    )
    assert C.isequal(result)


def test_assign_scalar(A):
    # Test block
    result_block = Matrix.from_coo(
        [3, 0, 6, 0, 6, 6, 2, 4, 1, 1, 3, 5, 1, 3, 5],
        [0, 1, 2, 3, 3, 4, 5, 5, 6, 2, 2, 2, 4, 4, 4],
        [3, 2, 5, 3, 7, 3, 1, 7, 4, 0, 0, 0, 0, 0, 0],
    )
    C = A.dup()
    C[[1, 3, 5], [2, 4]] = 0
    assert C.isequal(result_block)
    C = A.dup()
    C[[1, 3, 5], [2, 4]] = Scalar.from_value(0)
    assert C.isequal(result_block)
    C = A.dup()
    C[1::2, 2:5:2] = 0
    assert C.isequal(result_block)
    C = A.dup()
    C[1::2, 2:5:2] = Scalar.from_value(0)
    assert C.isequal(result_block)
    # Test row
    result_row = Matrix.from_coo(
        [3, 0, 6, 0, 6, 6, 2, 4, 1, 3, 5, 1, 1],
        [0, 1, 2, 3, 3, 4, 5, 5, 6, 2, 2, 2, 4],
        [3, 2, 5, 3, 7, 3, 1, 7, 4, 3, 1, 0, 0],
    )
    C = A.dup()
    C[1, [2, 4]] = 0
    assert C.isequal(result_row)
    C = A.dup()
    C[1, 2] = Scalar.from_value(0)
    C[1, 4] = Scalar.from_value(0)
    assert C.isequal(result_row)
    C = A.dup()
    C[1, 2:5:2] = 0
    assert C.isequal(result_row)
    # Test column
    result_column = Matrix.from_coo(
        [3, 0, 6, 0, 6, 6, 2, 4, 1, 1, 1, 3, 5],
        [0, 1, 2, 3, 3, 4, 5, 5, 6, 4, 2, 2, 2],
        [3, 2, 5, 3, 7, 3, 1, 7, 4, 8, 0, 0, 0],
    )
    C = A.dup()
    C[[1, 3, 5], 2] = 0
    assert C.isequal(result_column)
    C = A.dup()
    C[1::2, 2] = 0
    assert C.isequal(result_column)
    B = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], 1)
    B[1, 1] = Scalar(B.dtype)
    expected = Matrix.from_coo([0, 0, 1], [0, 1, 0], 1)
    assert B.isequal(expected)


def test_assign_bad(A):
    with pytest.raises(TypeError, match="Bad type"):
        A[0, 0] = object()
    with pytest.raises(TypeError, match="Bad type"):
        A[:, 0] = object()
    with pytest.raises(TypeError, match="Bad type"):
        A[0, :] = object()
    with pytest.raises(TypeError, match="Bad type"):
        A[:, :] = object()
    with pytest.raises(TypeError, match="Bad type"):
        A[0, 0] = A
    with pytest.raises(TypeError, match="Bad type"):
        A[:, 0] = A
    with pytest.raises(TypeError, match="Bad type"):
        A[0, :] = A
    v = A[0, :].new()
    with pytest.raises(TypeError, match="Bad type"):
        A[0, 0] = v
    with pytest.raises(TypeError, match="Bad type"):
        A[:, :] = v


def test_apply(A):
    result = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [-3, -2, -3, -1, -5, -3, -7, -8, -3, -1, -7, -4],
    )
    C = A.apply(unary.ainv).new()
    assert C.isequal(result)


def test_apply_binary(A):
    result_right = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
        dtype=bool,
    )
    w_right = A.apply(binary.gt, right=1).new()
    w_right2 = A.apply(binary.gt, right=Scalar.from_value(1)).new()
    assert w_right.isequal(result_right)
    assert w_right2.isequal(result_right)
    result_left = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [5, 6, 5, 7, 3, 5, 1, 0, 5, 7, 1, 4],
    )
    w_left = A.apply(binary.minus, left=8).new()
    w_left2 = A.apply(binary.minus, left=Scalar.from_value(8)).new()
    assert w_left.isequal(result_left)
    assert w_left2.isequal(result_left)
    with pytest.raises(TypeError):
        A.apply(binary.plus, left=A)
    with pytest.raises(TypeError):
        A.apply(binary.plus, right=A)
    with pytest.raises(TypeError, match="Cannot provide both"):
        A.apply(binary.plus, left=1, right=1)

    # allow monoids
    w1 = A.apply(binary.plus, left=1).new()
    w2 = A.apply(monoid.plus, left=1).new()
    w3 = A.apply(monoid.plus, right=1).new()
    assert w1.isequal(w2)
    assert w1.isequal(w3)


def test_apply_indexunary(A):
    ridx = [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1]
    cidx = [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6]
    Ar = Matrix.from_coo(ridx, cidx, ridx)
    r1 = A.apply("rowindex").new()
    r2 = A.apply(indexunary.rowindex).new()
    r3 = indexunary.rowindex(A).new()
    assert r1.isequal(Ar)
    assert r2.isequal(Ar)
    assert r3.isequal(Ar)

    Ac = Matrix.from_coo(ridx, cidx, [c + 2 for c in cidx])
    c1 = A.apply("colindex", 2).new()
    c2 = A.apply(indexunary.colindex, 2).new()
    c3 = indexunary.colindex(A, thunk=2).new()
    assert c1.isequal(Ac)
    assert c2.isequal(Ac)
    assert c3.isequal(Ac)

    A3 = Matrix.from_coo(ridx, cidx, [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    s3 = Scalar.from_value(3, dtypes.INT64)
    w1 = A.apply(indexunary.valueeq, s3).new()
    w2 = A.apply(select.valueeq, s3).new()
    w3 = A.apply("==", s3).new()
    w4 = indexunary.valueeq(A, s3).new()
    assert w1.isequal(A3)
    assert w2.isequal(A3)
    assert w3.isequal(A3)
    assert w4.isequal(A3)
    with pytest.raises(TypeError, match="left"):
        A.apply(select.valueeq, left=s3)
    assert pickle.loads(pickle.dumps(indexunary.tril)) is indexunary.tril
    assert pickle.loads(pickle.dumps(indexunary.tril[int])) is indexunary.tril[int]


def test_indexunary_helpers(A):
    # These give an apply, where the select helpers of the same names give a select
    for expr, expected in [
        (indexunary.value(A > 3), A.apply(indexunary.valuegt, 3)),
        (indexunary.value(A == 3), A.apply(indexunary.valueeq, 3)),
        (indexunary.row(A <= 2), A.apply(indexunary.rowle, 2)),
        (indexunary.row(A < 2.5), A.apply(indexunary.rowle, 2)),
        (indexunary.row(A >= 3), A.apply(indexunary.rowgt, 2)),
        (indexunary.column(A > 2), A.apply(indexunary.colgt, 2)),
        (indexunary.column(A.T < 3), A.T.apply(indexunary.colle, 2)),
    ]:
        assert expr.dtype == dtypes.BOOL
        assert expr.new().isequal(expected.new(), check_dtype=True)
    for ns in [indexunary, select]:
        for expr in [A, abs(A), A | A]:
            with pytest.raises(TypeError, match="Expected a comparison"):
                ns.value(expr)
        with pytest.raises(ValueError, match="Unknown or unregistered .* method: roweq"):
            ns.row(A == 3)


@autocompute
def test_select_by_a_transposed_comparison():
    """``A.select(A.T == x)`` keeps the entries where ``A.T == x``, as a computed mask does.

    Rewriting it to ``select.valueeq(A, x)`` would drop the transpose and, for a matrix
    that is not square, the DimensionMismatch.
    """
    S = Matrix.from_coo([0, 1], [1, 0], [1, 5], nrows=2, ncols=2)
    expected = Matrix.from_coo([1], [0], [5], nrows=2, ncols=2)
    assert S.select(S.T == 1).new().isequal(expected)
    assert S.select((S.T == 1).new()).new().isequal(expected)
    # A comparison of S itself can use the rewrite (see Matrix.select)
    assert S.select(S == 1).new().isequal(Matrix.from_coo([0], [1], [1], nrows=2, ncols=2))
    B = Matrix.from_coo([0, 1], [1, 2], [1, 1], nrows=2, ncols=3)
    with pytest.raises(DimensionMismatch):
        B.select(B.T == 1).new()


def test_select(A):
    A3 = Matrix.from_coo([0, 3, 3, 6], [3, 0, 2, 4], [3, 3, 3, 3], nrows=7, ncols=7)
    w1 = A.select(select.valueeq, 3).new()
    w1b = A.select(indexunary.valueeq, 3).new()
    w2 = A.select("==", 3).new()
    w3 = select.value(A == 3).new()
    assert w1.isequal(A3)
    assert w1b.isequal(A3)
    assert w2.isequal(A3)
    assert w3.isequal(A3)

    A2cols = Matrix.from_coo([3, 0, 3, 5, 6], [0, 1, 2, 2, 2], [3, 2, 3, 1, 5], nrows=7, ncols=7)
    w4 = select.colle(A, 2).new()
    w5 = A.select("col<=", 2).new()
    w6 = select.column(A < 3).new()
    assert w4.isequal(A2cols)
    assert w5.isequal(A2cols)
    assert w6.isequal(A2cols)

    Aupper = Matrix.from_coo(
        [0, 0, 1, 2, 4, 1], [1, 3, 4, 5, 5, 6], [2, 3, 8, 1, 7, 4], nrows=7, ncols=7
    )
    w7 = A.select("TRIU").new()
    assert w7.isequal(Aupper)
    with pytest.raises(TypeError, match="thunk"):
        A.select(select.valueeq, object())

    A3rows = Matrix.from_coo([0, 0, 1, 1, 2], [1, 3, 4, 6, 5], [2, 3, 8, 4, 1], nrows=7, ncols=7)
    w8 = select.rowle(A, 2).new()
    w9 = A.select("row<=", 2).new()
    w10 = select.row(A < 3).new()
    assert w8.isequal(A3rows)
    assert w9.isequal(A3rows)
    assert w10.isequal(A3rows)
    assert pickle.loads(pickle.dumps(select.tril)) is select.tril
    assert pickle.loads(pickle.dumps(select.tril[bool])) is select.tril[bool]


def test_select_row_with_an_empty_scalar(A):
    for expr in [A < Scalar(int), A <= Scalar(int), A > Scalar(float), A >= Scalar(float)]:
        with pytest.raises(EmptyObject):
            select.row(expr).new()
        with pytest.raises(EmptyObject):
            select.column(expr).new()


@pytest.mark.skipif("not supports_udfs")
def test_select_row_calls_a_registered_rowlt(monkeypatch):
    """A user's ``rowlt`` gets the bound as given, not typed to match the values.

    With INT8 values, 300 would be infinity. Without a ``rowlt``, ``rowle`` gets 299.
    """
    rowlt = select.register_anonymous(lambda x, i, j, bound: i < bound, "rowlt")
    monkeypatch.setattr(select, "rowlt", rowlt, raising=False)
    n = 400
    B = Matrix.from_coo(np.arange(n), np.zeros(n, int), 1, dtype="INT8", nrows=n, ncols=1)
    for bound, nvals in [(300, 300), (Scalar.from_value(300), 300), (2.5, 3)]:
        expr = select.row(B < bound)
        assert expr.op.name == "rowlt"
        assert expr.new().nvals == nvals


def test_select_row_and_column_compare_indices_with_the_bound_given():
    # The bound is the number given, not the comparison's thunk, which is typed to match
    # the values: with INT8 or UINT8 values 300 becomes infinity, and with FP32 values
    # 2**24 + 1 rounds (see _index_bound). Regression: row(B < 300) kept all 400 rows,
    # and row(B > 299) none.
    n = 400
    for dtype in ["INT8", "UINT8"]:
        B = Matrix.from_coo(np.arange(n), np.zeros(n, int), 1, dtype=dtype, nrows=n, ncols=1)
        assert select.row(B < 300).new().nvals == 300
        assert select.row(B > 299).new().nvals == 100
        assert select.row(B <= 299).new().nvals == 300
        assert select.row(B >= 300).new().nvals == 100
        assert select.column(B.T <= 299).new().nvals == 300
        assert select.column(B.T > 299).new().nvals == 100
        assert select.row(B < 2**70).new().nvals == select.row(B > -(2**70)).new().nvals == n
    rows = [2**24 - 1, 2**24, 2**24 + 1]
    F = Matrix.from_coo(rows, [0, 0, 0], [1.0, 2.0, 3.0], dtype="FP32", nrows=2**24 + 3, ncols=1)
    assert select.row(F < 2**24 + 1).new().to_coo()[0].tolist() == rows[:2]
    # A fractional bound: i < 2.5 keeps 2, and i > -0.5 keeps 0 (GraphBLAS would truncate
    # a float thunk)
    A = Matrix.from_coo(np.arange(5), np.zeros(5, int), 1.0, nrows=5, ncols=1)
    for expr, expected in [
        (A < A.nrows / 2, [0, 1, 2]),
        (A <= 2.5, [0, 1, 2]),
        (A >= 2.5, [3, 4]),
        (A > 2.5, [3, 4]),
        (A > -0.5, [0, 1, 2, 3, 4]),
        (A < -0.5, []),
        (A < float("inf"), [0, 1, 2, 3, 4]),
        (A < Scalar.from_value(2.5), [0, 1, 2]),
        # A bound that is not a Python or numpy number: the thunk keeps its own type
        (A < np.array(3), [0, 1, 2]),
        (A >= np.array(3), [3, 4]),
        (A < np.True_, [0]),
    ]:
        assert select.row(expr).new().to_coo()[0].tolist() == expected, expr
    assert select.column(A.T < 2.5).new().to_coo()[1].tolist() == [0, 1, 2]
    w = Vector.from_coo([0], [3])
    with gb.config.set(autocompute=True):
        assert select.row(A < w[0]).new().to_coo()[0].tolist() == [0, 1, 2]
        assert select.row(A >= w[0]).new().to_coo()[0].tolist() == [3, 4]
    # A comparison with the scalar on the left raises the op's TypeError. Regression: it
    # raised AttributeError.
    with pytest.raises(TypeError, match="Bad type for keyword argument `thunk=`"):
        select.row(A.apply(binary.le, left=3))
    # NaN compares False with every index, so it keeps none. Regression: NaN became 0, so
    # < and <= kept row 0, and > and >= the rest.
    nan = float("nan")
    for expr in [A < nan, A <= nan, A > nan, A >= nan, A < Scalar.from_value(nan)]:
        assert select.row(expr).new().nvals == 0, expr
    assert select.column(A.T >= np.float32(nan)).new().nvals == 0


def test_select_positional_thunk_compares_exactly():
    """Positional selects and applies compare positions with the thunk given, exactly.

    These are tril, triu, diag, offdiag, rowle, rowgt, colle and colgt, whose thunk
    GraphBLAS casts to INT64 by C's rules. Regression: triu with 0.5 kept the main
    diagonal, rowle with -0.5 kept row 0, NaN acted as 0, a UINT64 thunk of 2**64 - 1
    acted as -1, tril with -2**63 kept everything, and 2**64 raised OverflowError.
    """
    A = Matrix.from_dense(np.arange(1, 21).reshape(4, 5))
    # Object arrays compare as Python numbers do: exactly, even with 2**64
    i, j = (x.astype(object) for x in np.indices(A.shape))
    keep = {
        "tril": lambda t: j - i <= t,
        "triu": lambda t: j - i >= t,
        "diag": lambda t: j - i == t,
        "offdiag": lambda t: j - i != t,
        "rowle": lambda t: i <= t,
        "rowgt": lambda t: i > t,
        "colle": lambda t: j <= t,
        "colgt": lambda t: j > t,
    }

    def expect(name, t):
        if isinstance(t, np.generic):
            t = t.item()
        if t != t:
            # Nothing compares with NaN, so only offdiag (!=) keeps every element. Written
            # out, since numpy 2.5 warns for an object array compared with NaN.
            return np.full(A.shape, name == "offdiag")
        return keep[name](t).astype(bool)

    thunks = [0.5, -0.5, 1.5, -1.5, 2.0, -0.0, np.nan, np.inf, -np.inf, 2**63, 2**64, -(2**63)]
    thunks += [
        -(2**63) - 1,
        10**400,  # too large for a float
        1e300,
        np.float32(1.5),
        np.uint64(2**64 - 1),
        np.int64(-(2**63)),
        np.int8(2),
    ]
    for name, thunk in itertools.product(keep, thunks):
        expected = expect(name, thunk)
        result = A.select(getattr(select, name), thunk).new()
        assert_array_equal(result.to_dense(0) != 0, expected, err_msg=f"{name} {thunk!r}")
        result = A.apply(getattr(indexunary, name), thunk).new()
        assert_array_equal(result.to_dense(), expected, err_msg=f"apply {name} {thunk!r}")
    for name, thunk in itertools.product(keep, [2.5, -0.5, np.nan, 2**64 - 1, 2**63]):
        dtype = dtypes.UINT64 if isinstance(thunk, int) else dtypes.FP64
        expected = expect(name, thunk)
        for s in [
            Scalar.from_value(thunk, dtype),
            Scalar.from_value(thunk, dtype, is_cscalar=True),
        ]:
            result = A.select(getattr(select, name), s).new()
            assert_array_equal(result.to_dense(0) != 0, expected, err_msg=f"{name} {s!r}")
    # A lazy Scalar expression compares as the Scalar it computes, not as its INT64 cast:
    # a NaN from reduce_scalar keeps no row, and 0.25 + 0.25 is triu's 0.5
    nan_sum = Matrix.from_dense(np.array([[np.nan]])).reduce_scalar(monoid.plus)
    assert A.select(select.rowle, nan_sum).new().nvals == 0
    assert A.apply(indexunary.rowle, nan_sum).new().reduce_scalar(monoid.lor).new().value is False
    half = Scalar.from_value(0.25) + Scalar.from_value(0.25)
    assert A.select(select.triu, half).new().isequal(A.select(select.triu, 1).new())
    assert A.apply(indexunary.triu, half).new().isequal(A.apply(indexunary.triu, 1).new())
    v = Vector.from_coo([0], [0.5])
    assert A.select(select.triu, v[0]).new().isequal(A.select(select.triu, 1).new())
    # A transposed Matrix compares its own positions: rows 1 to 4 of A.T
    assert A.T.select(select.rowgt, 0.5).new().isequal(A.T.select(select.rowgt, 0).new())
    # Thunks that are exact already pass through, and an empty Scalar still raises
    assert A.select(select.tril, True).new().isequal(A.select(select.tril, 1).new())
    thunk = Scalar.from_value(-1, dtypes.INT8)
    assert A.select(select.triu, thunk).new().isequal(A.select(select.triu, -1).new())
    with pytest.raises(EmptyObject):
        A.select(select.tril, Scalar(dtypes.FP64)).new()


@autocompute
def test_select_bools_and_masks(A):
    A3 = Matrix.from_coo([0, 3, 3, 6], [3, 0, 2, 4], [3, 3, 3, 3], nrows=7, ncols=7)
    # Select with boolean and masks
    w8 = A.select((A == 3).new()).new()
    assert w8.isequal(A3)
    w8b = A.select(A == 3).new()  # we rewrite!
    assert w8b.isequal(A3)
    w8c = A.select(~(A != 3)).new()
    assert w8c.isequal(A3)
    w9 = A.select(w8.S).new()
    assert w9.isequal(A3)
    w8[0, 1] = 0
    w10 = A.select(w8.V).new()
    assert w10.isequal(A3)
    with pytest.raises(TypeError, match="thunk"):
        A.select(w8.V, 777)
    with pytest.raises(TypeError, match="thunk"):
        A.select(A == 3, 777)
    with pytest.raises(TypeError):
        A.select(A[0, :].new().S)


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.slow
def test_indexunary_udf(A):
    def threex_minusthunk(x, row, col, thunk):  # pragma: no cover (numba)
        return 3 * x - thunk

    assert indexunary.register_new("threex_minusthunk", threex_minusthunk) is not None
    assert hasattr(indexunary, "threex_minusthunk")
    assert not hasattr(select, "threex_minusthunk")
    with pytest.raises(ValueError, match="SelectOp must have BOOL return type"):
        select.register_anonymous(threex_minusthunk)
    with pytest.raises(ValueError, match="SelectOp must have BOOL return type"):
        select.register_new("bad_select", threex_minusthunk)
    assert not hasattr(indexunary, "bad_select")
    assert not hasattr(select, "bad_select")
    assert select.register_new("bad_select", threex_minusthunk, lazy=True) is None
    with pytest.raises(ValueError, match="SelectOp must have BOOL return type"):
        select.bad_select
    assert not hasattr(select, "bad_select")
    assert hasattr(indexunary, "bad_select")  # Keep it

    expected = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [5, 2, 5, -1, 11, 5, 17, 20, 5, -1, 17, 8],
    )
    result = indexunary.threex_minusthunk(A, 4).new()
    assert result.isequal(expected)
    delattr(indexunary, "threex_minusthunk")

    def iii(x, row, col, thunk):  # pragma: no cover (numba)
        return (row + col) // 2 >= thunk

    select.register_new("iii", iii)
    assert hasattr(indexunary, "iii")
    assert hasattr(select, "iii")
    assert indexunary.iii[int].orig_func is select.iii[int].orig_func is select.iii.orig_func
    assert indexunary.iii[int]._numba_func is select.iii[int]._numba_func is select.iii._numba_func
    iii_apply = indexunary.register_anonymous(iii)
    expected = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [False, False, True, True, True, False, True, True, True, True, True, True],
    )
    result = iii_apply(A, 2).new()
    assert result.isequal(expected)
    iii_select = select.register_anonymous(iii)
    expected = Matrix.from_coo(
        [3, 5, 6, 6, 1, 6, 2, 4, 1], [2, 2, 2, 3, 4, 4, 5, 5, 6], [3, 1, 5, 7, 8, 3, 1, 7, 4]
    )
    result = iii_select(A, 2).new()
    assert result.isequal(expected)
    delattr(indexunary, "iii")
    delattr(select, "iii")


def test_reduce_row(A):
    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [5, 12, 1, 6, 7, 1, 15])
    w = A.reduce_rowwise(monoid.plus).new()
    assert w.isequal(result)
    w2 = A.reduce_rowwise(binary.plus).new()
    assert w2.isequal(result)


def test_reduce_agg_switch_and_finalize_type(A):
    """``switch`` makes the values the right operand, and ``finalize`` can change the type."""
    sum_of_10_minus = agg.Aggregator(
        "sum_of_10_minus",
        initval=10,
        semiring=semiring.plus_minus,
        semiring2=semiring.plus_first,
        switch=True,
    )
    B = A.apply(binary.minus, left=10).new()
    for M, expected in [(A, B), (A.T, B.T)]:
        for method in ["reduce_rowwise", "reduce_columnwise", "reduce_scalar"]:
            result = getattr(M, method)(sum_of_10_minus).new()
            assert result.isequal(getattr(expected, method)(monoid.plus).new(), check_dtype=True)
    assert A[0, :].new().reduce(sum_of_10_minus).new() == (10 - 2) + (10 - 3)

    has_nan = agg.Aggregator(
        "has_nan",
        semiring=semiring.plus_first,
        semiring2=semiring.plus_first,
        finalize=unary.isnan,
    )
    C = Matrix.from_coo([0, 0, 2], [0, 1, 1], [1.0, np.nan, 3.0], ncols=2, nrows=3)
    expected = Vector.from_coo([0, 2], [True, False], size=3)
    assert C.reduce_rowwise(has_nan).new().isequal(expected, check_dtype=True)
    expected = Vector.from_coo([0, 1], [False, True], size=2)
    assert C.reduce_columnwise(has_nan).new().isequal(expected, check_dtype=True)
    for M, expected in [(C, True), (C[:, [0]].new(), False)]:
        result = M.reduce_scalar(has_nan).new()
        assert result.dtype == bool
        assert result == expected
    for v, expected in [(C[0, :].new(), True), (C[2, :].new(), False)]:
        result = v.reduce(has_nan).new()
        assert result.dtype == bool
        assert result == expected


@pytest.mark.slow
def test_reduce_agg(A):
    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [5, 12, 1, 6, 7, 1, 15])
    w1 = A.reduce_rowwise(agg.sum).new()
    assert w1.isequal(result)
    w2 = A.T.reduce_columnwise(agg.sum).new()
    assert w2.isequal(result)

    counts = A.dup(dtype=bool).reduce_rowwise(monoid.plus[int]).new()
    w3 = A.reduce_rowwise(agg.count).new()
    assert w3.isequal(counts)
    w4 = A.T.reduce_columnwise(agg.count).new()
    assert w4.isequal(counts)

    Asquared = monoid.times(A & A).new()
    squared = Asquared.reduce_rowwise(monoid.plus).new()
    expected = unary.sqrt[float](squared).new()
    w5 = A.reduce_rowwise(agg.hypot).new()
    assert w5.isclose(expected)
    if shouldhave(monoid.numpy, "hypot"):
        w6 = A.reduce_rowwise(monoid.numpy.hypot[float]).new()
        assert w6.isclose(expected)
    w7 = Vector(w5.dtype, size=w5.size)
    w7 << A.reduce_rowwise(agg.hypot)
    assert w7.isclose(expected)

    w8 = A.reduce_rowwise(agg.logaddexp).new()
    if shouldhave(monoid.numpy, "logaddexp"):
        expected = A.reduce_rowwise(monoid.numpy.logaddexp[float]).new()
        assert w8.isclose(w8)

    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 2, 9, 10, 11, 8, 4])
    w9 = A.reduce_columnwise(agg.sum).new()
    assert w9.isequal(result)
    w10 = A.T.reduce_rowwise(agg.sum).new()
    assert w10.isequal(result)

    counts = A.dup(dtype=bool).reduce_columnwise(monoid.plus[int]).new()
    w11 = A.reduce_columnwise(agg.count).new()
    assert w11.isequal(counts)
    w12 = A.T.reduce_rowwise(agg.count).new()
    assert w12.isequal(counts)

    w13 = A.reduce_rowwise(agg.mean).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [2.5, 6, 1, 3, 7, 1, 5])
    assert w13.isequal(expected)
    w14 = A.reduce_columnwise(agg.mean).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 2, 3, 5, 5.5, 4, 4])
    assert w14.isequal(expected)

    w15 = A.reduce_rowwise(agg.exists).new()
    w16 = A.reduce_columnwise(agg.exists).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1, 1])
    assert w15.isequal(expected)
    assert w16.isequal(expected)

    assert A.reduce_scalar(agg.sum).new() == 47
    assert A.reduce_scalar(agg.prod).new() == 1270080
    assert A.reduce_scalar(agg.count).new() == 12
    assert A.reduce_scalar(agg.count_nonzero).new() == 12
    assert A.reduce_scalar(agg.count_zero).new() == 0
    assert A.reduce_scalar(agg.sum_of_squares).new() == 245
    assert A.reduce_scalar(agg.hypot).new().isclose(245**0.5)
    assert A.reduce_scalar(agg.logaddexp).new().isclose(8.6071076)
    assert A.reduce_scalar(agg.logaddexp2).new().isclose(9.2288187)
    assert A.reduce_scalar(agg.mean).new().isclose(47 / 12)
    assert A.reduce_scalar(agg.exists).new() == 1

    silly = agg.Aggregator(
        "silly",
        composite=[agg.varp, agg.stdp],
        finalize=lambda x, y, opts: binary.times(x & y),
        types=[agg.varp],
    )
    v1 = A.reduce_rowwise(agg.varp).new()
    v2 = A.reduce_rowwise(agg.stdp).new()
    assert v1.isclose(binary.times(v2 & v2).new())
    v3 = A.reduce_rowwise(silly).new()
    assert v3.isclose(binary.times(v1 & v2).new())

    s1 = A.reduce_scalar(agg.varp).new()
    s2 = A.reduce_scalar(agg.stdp).new()
    assert s1.isclose(s2.value * s2.value)
    s3 = A.reduce_scalar(silly).new()
    assert s3.isclose(s1.value * s2.value)

    B = Matrix(int, nrows=4, ncols=5)
    assert B.reduce_scalar(agg.sum, allow_empty=True).new().is_empty
    assert B.reduce_scalar(agg.sum, allow_empty=False).new() == 0
    assert B.reduce_scalar(agg.vars, allow_empty=True).new().is_empty
    with pytest.raises(ValueError, match="allow_empty=False not allowed when using Aggregators"):
        B.reduce_scalar(agg.vars, allow_empty=False)


@pytest.mark.skipif("not dtypes._supports_complex")
@pytest.mark.parametrize("dtype", ["FC32", "FC64"])
def test_reduce_agg_complex_norm_and_variance(dtype):
    """On complex values, the norm and the variances are real and match numpy.

    Regression: they squared ``x``, not ``abs(x)``, so ``L2norm`` of ``[1, 1j]`` was 0.
    """
    expected = {
        agg.hypot: np.linalg.norm,
        agg.L2norm: np.linalg.norm,
        agg.varp: np.var,
        agg.vars: lambda x: np.var(x, ddof=1),
        agg.stdp: np.std,
        agg.stds: lambda x: np.std(x, ddof=1),
        agg.root_mean_square: lambda x: np.sqrt(np.mean(np.abs(x) ** 2)),
    }
    rng = np.random.default_rng(0)
    vals = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
    vals[0, :2] = [1, 1j]
    present = np.ones(vals.shape, bool)
    present[0, 2:] = False
    present[2] = False  # An empty row
    rows, cols = present.nonzero()
    A = Matrix.from_coo(rows, cols, vals[present], dtype=dtype, nrows=4, ncols=5)
    mask = Vector.from_coo([0, 1, 2], True, size=4)
    for aggr, func in expected.items():
        real = "FP32" if dtype == "FC32" and aggr not in {agg.hypot, agg.L2norm} else "FP64"
        assert aggr[dtype].return_type == real
        by_row = {i: func(vals[i][present[i]]) for i in [0, 1, 3]}
        w = Vector.from_coo(list(by_row), list(by_row.values()), dtype=real, size=4)
        for expr in [A.reduce_rowwise(aggr), A.T.reduce_columnwise(aggr)]:
            result = expr.new()
            assert result.isclose(w, rel_tol=1e-5, check_dtype=True)
        for expr in [A.reduce_columnwise(aggr), A.T.reduce_rowwise(aggr)]:
            result = expr.new()
            assert result.dtype == real
            for j in range(5):
                assert result[j].new().isclose(func(vals[:, j][present[:, j]]), rel_tol=1e-5)
        result = A.reduce_scalar(aggr).new()
        assert result.dtype == real
        assert result.isclose(func(vals[present]), rel_tol=1e-5)
        result = A[1, :].new().reduce(aggr).new()
        assert result.dtype == real
        assert result.isclose(by_row[1], rel_tol=1e-5)
        # With a mask and an accumulator
        result = Vector(real, size=4)
        result[:] = 10
        result(mask.S, binary.plus) << A.reduce_rowwise(aggr)
        plus = Vector.from_coo(range(4), [10 + by_row[0], 10 + by_row[1], 10, 10], dtype=real)
        assert result.isclose(plus, rel_tol=1e-5)
        s = Scalar.from_value(10.0)
        s(accum=binary.plus) << A.reduce_scalar(aggr)
        assert s.isclose(10 + func(vals[present]), rel_tol=1e-5)
        # As a part of another aggregator
        twice = agg.Aggregator(
            "twice",
            composite=[aggr, aggr],
            finalize=lambda x, y, opts: binary.plus(x & y),
            types=[aggr],
        )
        assert A.reduce_rowwise(twice).new().isclose(binary.times(w, 2).new(), rel_tol=1e-5)
        assert A.reduce_scalar(twice).new().isclose(2 * func(vals[present]), rel_tol=1e-5)
        empty = Matrix(dtype, nrows=2, ncols=3)
        assert empty.reduce_scalar(aggr).new().is_empty
        assert empty.reduce_rowwise(aggr).new().nvals == 0
    # The sum of squares does not take the absolute value
    v = Vector.from_coo([0, 1], [1, 2j], dtype=dtype)
    assert v.reduce(agg.sum_of_squares).new().isclose(-3)


def test_reduce_agg_argminmax(A):
    # reduce_rowwise
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [1, 6, 5, 0, 5, 2, 4])
    w1b = A.reduce_rowwise(agg.argmin).new()
    assert w1b.isequal(expected)
    w1c = A.T.reduce_columnwise(agg.argmin).new()
    assert w1c.isequal(expected)
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 4, 5, 0, 5, 2, 3])
    w2b = A.reduce_rowwise(agg.argmax).new()
    assert w2b.isequal(expected)
    w2c = A.T.reduce_columnwise(agg.argmax).new()
    assert w2c.isequal(expected)

    # reduce_cols
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 0, 5, 0, 6, 2, 1])
    w7b = A.reduce_columnwise(agg.argmin).new()
    assert w7b.isequal(expected)
    w7c = A.T.reduce_rowwise(agg.argmin).new()
    assert w7c.isequal(expected)
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 0, 6, 6, 1, 4, 1])
    w8b = A.reduce_columnwise(agg.argmax).new()
    assert w8b.isequal(expected)
    w8c = A.T.reduce_rowwise(agg.argmax).new()
    assert w8c.isequal(expected)

    # reduce_scalar
    with pytest.raises(
        ValueError, match="Aggregator argmin may not be used with Matrix.reduce_scalar"
    ):
        A.reduce_scalar(agg.argmin)

    silly = agg.Aggregator(
        "silly",
        composite=[agg.argmin, agg.argmax],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.argmin],
    )
    v1 = A.reduce_rowwise(agg.argmin).new()
    v2 = A.reduce_rowwise(agg.argmax).new()
    v3 = A.reduce_rowwise(silly).new()
    assert v3.isequal(binary.plus(v1 & v2).new())

    v1 = A.reduce_columnwise(agg.argmin).new()
    v2 = A.reduce_columnwise(agg.argmax).new()
    v3 = A.reduce_columnwise(silly).new()
    assert v3.isequal(binary.plus(v1 & v2).new())

    with pytest.raises(ValueError, match="Aggregator"):
        A.reduce_scalar(silly).new()


def test_reduce_agg_argminmax_empty_rows():
    """``argmin`` and ``argmax`` skip the empty rows and columns of a matrix.

    Here 3 of 4 rows and 3 of 4 columns are nonempty, so the diagonal of mins (or maxes)
    gets its missing entry filled (see ``_scaling_diag``).
    """
    #    0 1 2 3
    # 0 [5 2 - 2]
    # 1 [- - - -]
    # 2 [- 3 - 3]
    # 3 [1 - - 4]
    A = Matrix.from_coo(
        [0, 0, 0, 2, 2, 3, 3], [0, 1, 3, 1, 3, 0, 3], [5, 2, 2, 3, 3, 1, 4], nrows=4, ncols=4
    )
    for aggr, rows, cols in [
        (agg.argmin, [1, 1, 0], [3, 0, 0]),
        (agg.argmax, [0, 1, 3], [0, 2, 3]),
    ]:
        expected = Vector.from_coo([0, 2, 3], rows, size=4)
        assert A.reduce_rowwise(aggr).new().isequal(expected, check_dtype=True)
        assert A.T.reduce_columnwise(aggr).new().isequal(expected, check_dtype=True)
        expected = Vector.from_coo([0, 1, 3], cols, size=4)
        assert A.reduce_columnwise(aggr).new().isequal(expected, check_dtype=True)
        assert A.T.reduce_rowwise(aggr).new().isequal(expected, check_dtype=True)


def test_reduce_agg_firstlast(A):
    # reduce_rowwise
    w1 = A.reduce_rowwise(agg.first).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [2, 8, 1, 3, 7, 1, 5])
    assert w1.isequal(expected)
    w1b = A.T.reduce_columnwise(agg.first).new()
    assert w1b.isequal(expected)
    w2 = A.reduce_rowwise(agg.last).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 4, 1, 3, 7, 1, 3])
    assert w2.isequal(expected)
    w2b = A.T.reduce_columnwise(agg.last).new()
    assert w2b.isequal(expected)

    # reduce_columnwise
    w3 = A.reduce_columnwise(agg.first).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 2, 3, 3, 8, 1, 4])
    assert w3.isequal(expected)
    w3b = A.T.reduce_rowwise(agg.first).new()
    assert w3b.isequal(expected)
    w4 = A.reduce_columnwise(agg.last).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 2, 5, 7, 3, 7, 4])
    assert w4.isequal(expected)
    w4b = A.T.reduce_rowwise(agg.last).new()
    assert w4b.isequal(expected)

    # reduce_scalar
    w5 = A.reduce_scalar(agg.first).new()
    assert w5 == 2
    w6 = A.reduce_scalar(agg.last).new()
    assert w6 == 3
    assert A.reduce_rowwise("first").new().isequal(w1)
    assert A.reduce_scalar("first").new() == w5
    for B in [Matrix(float, nrows=0, ncols=0), Matrix(float, nrows=0, ncols=3)]:
        assert B.reduce_scalar(agg.first).new().is_empty
        assert B.reduce_scalar(agg.last).new().is_empty
    B = Matrix(float, nrows=2, ncols=3)
    assert B.reduce_scalar(agg.first).new().is_empty
    assert B.reduce_scalar(agg.last).new().is_empty
    w7 = B.reduce_rowwise(agg.first).new()
    assert w7.isequal(Vector(float, size=B.nrows))
    w8 = B.reduce_columnwise(agg.last).new()
    assert w8.isequal(Vector(float, size=B.ncols))

    silly = agg.Aggregator(
        "silly",
        composite=[agg.first, agg.last],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.first],
    )
    v1 = A.reduce_rowwise(agg.first).new()
    v2 = A.reduce_rowwise(agg.last).new()
    v3 = A.reduce_rowwise(silly).new()
    assert v3.isequal(binary.plus(v1 & v2).new())

    s1 = A.reduce_scalar(agg.first).new()
    s2 = A.reduce_scalar(agg.last).new()
    s3 = A.reduce_scalar(silly).new()
    assert s3.isequal(s1.value + s2.value)
    for B in [Matrix(float, nrows=2, ncols=3), Matrix(float, nrows=0, ncols=3)]:
        assert B.reduce_scalar(silly).new().is_empty


def test_reduce_agg_firstlast_index(A):
    # reduce_rowwise
    w1 = A.reduce_rowwise(agg.first_index).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [1, 4, 5, 0, 5, 2, 2])
    assert w1.isequal(expected)
    w1b = A.T.reduce_columnwise(agg.first_index).new()
    assert w1b.isequal(expected)
    w2 = A.reduce_rowwise(agg.last_index).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 6, 5, 2, 5, 2, 4])
    assert w2.isequal(expected)
    w2b = A.T.reduce_columnwise(agg.last_index).new()
    assert w2b.isequal(expected)

    # reduce_columnwise
    w3 = A.reduce_columnwise(agg.first_index).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 0, 3, 0, 1, 2, 1])
    assert w3.isequal(expected)
    w3b = A.T.reduce_rowwise(agg.first_index).new()
    assert w3b.isequal(expected)
    w4 = A.reduce_columnwise(agg.last_index).new()
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 0, 6, 6, 6, 4, 1])
    assert w4.isequal(expected)
    w4b = A.T.reduce_rowwise(agg.last_index).new()
    assert w4b.isequal(expected)

    # reduce_scalar
    with pytest.raises(ValueError, match="Aggregator first_index may not"):
        A.reduce_scalar(agg.first_index).new()
    with pytest.raises(ValueError, match="Aggregator last_index may not"):
        A.reduce_scalar(agg.last_index).new()

    silly = agg.Aggregator(
        "silly",
        composite=[agg.first_index, agg.last_index],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.first_index],
    )
    v1 = A.reduce_rowwise(agg.first_index).new()
    v2 = A.reduce_rowwise(agg.last_index).new()
    v3 = A.reduce_rowwise(silly).new()
    assert v3.isequal(binary.plus(v1 & v2).new())

    with pytest.raises(ValueError, match="Aggregator"):
        A.reduce_scalar(silly).new()


def test_reduce_agg_firstlast_uint64():
    """``first`` and ``last`` return UINT64 values exactly, not rounded through FP64."""
    big = 2**63 + 1
    A = Matrix.from_coo([0, 0, 1], [1, 2, 1], [big, big + 2, big + 4], dtype="UINT64")
    expected = Vector.from_coo([0, 1], [big, big + 4], dtype="UINT64")
    assert A.reduce_rowwise(agg.first).new().isequal(expected, check_dtype=True)
    expected = Vector.from_coo([1, 2], [big + 4, big + 2], dtype="UINT64")
    assert A.reduce_columnwise(agg.last).new().isequal(expected, check_dtype=True)


def test_reduce_agg_position_int32_large():
    """Positions of 2**31 or more come back exact when the values are INT32."""
    big = 2**40
    A = Matrix.from_coo(
        [0, 0, big], [big, big + 5, 1], [7, 3, 5], dtype="INT32", nrows=2**41, ncols=2**41
    )
    for aggr, rows, cols in [
        (agg.first_index, [big, 1], [big, 0, 0]),
        (agg.last_index, [big + 5, 1], [big, 0, 0]),
        (agg.argmin, [big + 5, 1], [big, 0, 0]),
    ]:
        expected = Vector.from_coo([0, big], rows, size=2**41)
        assert A.reduce_rowwise(aggr).new().isequal(expected, check_dtype=True)
        expected = Vector.from_coo([1, big, big + 5], cols, size=2**41)
        assert A.reduce_columnwise(aggr).new().isequal(expected, check_dtype=True)
    expected = Vector.from_coo([0, big], [7, 5], dtype="INT32", size=2**41)
    assert A.reduce_rowwise(agg.first).new().isequal(expected, check_dtype=True)
    assert A.reduce_scalar(agg.first).new() == 7
    assert A.reduce_scalar(agg.last).new() == 5


def test_reduce_agg_position_mask_accum(A):
    """A position aggregator stores with a mask, ``replace`` or an accumulator.

    Each store matches the same store of the computed result, ``expr.new()``.
    """
    mask = Vector.from_coo([0, 2, 3, 6], [True, False, True, True], size=7)
    aggs = [agg.argmin, agg.argmax, agg.first, agg.last, agg.first_index, agg.last_index]
    stores = [{"mask": mask.V}, {"mask": ~mask.S, "replace": True}, {"accum": binary.plus}]
    for aggr, B, kwargs in itertools.product(aggs, [A, A.T], stores):
        for expr in [B.reduce_rowwise(aggr), B.reduce_columnwise(aggr)]:
            w1 = Vector.from_coo([1, 2, 5], [10, 20, 50], dtype=expr.dtype, size=7)
            w2 = w1.dup()
            w1(**kwargs) << expr
            w2(**kwargs) << expr.new()
            assert w1.isequal(w2, check_dtype=True)
    for aggr, B, is_cscalar in itertools.product([agg.first, agg.last], [A, A.T], [True, False]):
        s = Scalar.from_value(10, is_cscalar=is_cscalar)
        s(accum=binary.plus) << B.reduce_scalar(aggr)
        assert s == B.reduce_scalar(aggr).new() + 10


def test_reduce_agg_empty():
    """Each aggregator returns an empty result on a Matrix without entries, of any shape."""
    for nrows, ncols in [(3, 4), (0, 4), (3, 0), (0, 0)]:
        A = Matrix("UINT8", nrows=nrows, ncols=ncols)
        for B in [A, A.T]:
            ve = Vector(bool, size=B.nrows)
            we = Vector(bool, size=B.ncols)
            for attr, aggr in op_items(agg):
                if not isinstance(aggr, agg.Aggregator):
                    continue
                v = B.reduce_rowwise(aggr).new()
                assert ve.isequal(v)
                w = B.reduce_columnwise(aggr).new()
                assert we.isequal(w)
                if attr not in {"argmin", "argmax", "first_index", "last_index"}:
                    s = B.reduce_scalar(aggr).new()
                    assert compute(s.value) is None
                    for is_cscalar in [True, False]:
                        t = Scalar.from_value(1, dtype=s.dtype, is_cscalar=is_cscalar)
                        t << B.reduce_scalar(aggr)
                        assert t.is_empty


def test_reduce_scalar_agg_count_exists(A):
    """``agg.count`` and ``agg.exists`` on a whole Matrix store like any other reduce.

    They accumulate, return empty on an empty Matrix, and wrap a count in INT8.
    """
    s = Scalar.from_value(10, is_cscalar=True)
    s(accum=binary.plus) << A.T.reduce_scalar(agg.count)
    assert s == 22
    for is_cscalar in [True, False]:
        g = Scalar.from_value(10, is_cscalar=is_cscalar)
        g << Matrix(int, nrows=2, ncols=2).reduce_scalar(agg.exists)
        assert g.is_empty
    B = Matrix.from_coo(np.arange(300), np.arange(300), 1)
    assert B.reduce_scalar(agg.count[dtypes.INT8]).new() == 300 - 256
    assert B.reduce_scalar(agg.exists).new() == 1
    assert A.reduce_scalar(agg.mean).new() == 47 / 12


def test_reduce_agg_logaddexp_past_the_range_of_exp():
    """The logaddexp aggregators reduce as numpy does where ``exp`` overflows or underflows.

    The test fails if they only take the log of the sum of ``exp(x)``, which is infinite
    past 709 (1023 for exp2), and 0 below -745, whose log is -inf.
    """
    groups = [[710.0, 710.0], [-1000.0, -1000.0], [800, 3], [-740.0, -741.0], [1.0, 2.0]]
    groups += [[np.inf, 1.0], [-np.inf, -np.inf], [np.nan, 1.0], [2000, 1500]]
    rows = np.repeat(np.arange(len(groups)), 2)
    values = np.concatenate(groups)
    A = Matrix.from_coo(rows, np.tile([0, 1], len(groups)), values, nrows=len(groups) + 1)
    for aggr, func in [(agg.logaddexp, np.logaddexp), (agg.logaddexp2, np.logaddexp2)]:
        with np.errstate(invalid="ignore"):
            expected = np.array([func.reduce(group) for group in groups])
        for result in [A.reduce_rowwise(aggr).new(), A.T.reduce_columnwise(aggr).new()]:
            indices, got = result.to_coo()
            np.testing.assert_array_equal(indices, np.arange(len(groups)))  # the last row is empty
            np.testing.assert_allclose(got, expected, rtol=1e-14)
        for group, want in zip(groups, expected, strict=True):
            got = Vector.from_coo([0, 1], group).reduce(aggr).new().value
            np.testing.assert_allclose(got, want, rtol=1e-14)
        B = A[[0, 2, 8], :].new()  # the rows of finite values
        want = func.reduce(np.concatenate([groups[0], groups[2], groups[8]]))
        np.testing.assert_allclose(B.reduce_scalar(aggr).new().value, want, rtol=1e-14)
        assert B.dup(int).reduce_scalar(aggr).new().dtype == dtypes.FP64


def test_reduce_agg_logaddexp_of_rows_far_from_zero():
    """Rows and columns whose values are all near -5000 or 5000 reduce as numpy does.

    The other tests have rows far apart from each other, which take another path.
    """
    x = np.array([[1.0, 2.0, -3.0], [0.0, -500.0, 4.0]])
    for offset in [-5000, 0, 5000]:
        for dtype in ["FP64", "INT32"]:
            A = Matrix.from_dense(x + offset, dtype=dtype)
            for aggr, func in [(agg.logaddexp, np.logaddexp), (agg.logaddexp2, np.logaddexp2)]:
                for B, axis in [(A, 1), (A.T, 0)]:
                    got = B.reduce_rowwise(aggr).new().to_dense()
                    np.testing.assert_allclose(got, func.reduce(x + offset, axis=axis), rtol=1e-14)
                    got = B.reduce_columnwise(aggr).new().to_dense()
                    expected = func.reduce(x + offset, axis=1 - axis)
                    np.testing.assert_allclose(got, expected, rtol=1e-14)


def test_reduce_agg_logaddexp_past_the_range_of_exp_hypersparse():
    """Reducing a hypersparse Matrix with logaddexp leaves its empty rows empty.

    The test hangs if every empty row gets an entry (2**60 of them).
    """
    A = Matrix.from_coo([0, 0, 5], [0, 1, 3], [710.0, 710.0, 1.0], nrows=2**60, ncols=2**60)
    want = [np.logaddexp.reduce([710.0, 710.0]), 1.0]
    for expr in [A.reduce_rowwise(agg.logaddexp), A.T.reduce_columnwise(agg.logaddexp)]:
        indices, got = expr.new().to_coo()
        np.testing.assert_array_equal(indices, [0, 5])
        np.testing.assert_allclose(got, want, rtol=1e-14)


@pytest.mark.skipif("not dtypes._supports_complex")
def test_reduce_agg_logaddexp_complex():
    """On complex values, the logaddexp aggregators take the log of the sum of ``exp(x)``.

    numpy's logaddexp refuses complex numbers, and they have no largest value to shift by.
    """
    z = np.array([1 + 1j, 2 + 0j])
    A = Matrix.from_coo([0, 0, 1], [0, 1, 1], [*z, 3j])
    for aggr, base, log in [(agg.logaddexp, np.e, np.log), (agg.logaddexp2, 2.0, np.log2)]:
        want = log((base**z).sum())
        got = Vector.from_coo([0, 1], z).reduce(aggr).new().value
        np.testing.assert_allclose(got, want, rtol=1e-14)
        got = A.reduce_rowwise(aggr).new().to_coo()[1]
        np.testing.assert_allclose(got, [want, log(base**3j)], rtol=1e-14)
        # FC32 values are computed in FC64, the result type: exp(100) is infinite in FC32
        B = Matrix.from_coo([0, 0], [0, 1], [100, 100], dtype="FC32")
        want = 100 + log(2)
        np.testing.assert_allclose(B.reduce_scalar(aggr).new().value, want, rtol=1e-14)
        np.testing.assert_allclose(B.reduce_rowwise(aggr).new()[0].new().value, want, rtol=1e-14)


def test_reduce_agg_logaddexp_in_a_composite():
    """A composite aggregator gets the logaddexp results, past the range of ``exp`` too."""
    both = agg.Aggregator(
        "logaddexp_both",
        composite=[agg.logaddexp, agg.logaddexp2],
        finalize=lambda x, y, opts: binary.plus(x & y),
        types=[agg.logaddexp],
    )
    rows = [[710.0, 710.0], [1.0]]
    A = Matrix.from_coo([0, 0, 1], [0, 1, 1], [*rows[0], *rows[1]])
    want = [np.logaddexp.reduce(row) + np.logaddexp2.reduce(row) for row in rows]
    np.testing.assert_allclose(A.reduce_rowwise(both).new().to_coo()[1], want, rtol=1e-14)
    values = rows[0] + rows[1]
    want = np.logaddexp.reduce(values) + np.logaddexp2.reduce(values)
    np.testing.assert_allclose(A.reduce_scalar(both).new().value, want, rtol=1e-14)
    got = Vector.from_coo([0, 1, 2], values).reduce(both).new().value
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_reduce_agg_logaddexp2_integers():
    """logaddexp2 on integers computes 2**x in floating point, as on floats."""
    A = Matrix.from_coo([0, 0, 1], [0, 1, 1], [-1, -1, 70])
    expected = Vector.from_coo([0, 1], [0.0, 70.0])
    assert A.reduce_rowwise(agg.logaddexp2).new().isclose(expected)
    assert A.dup(float).reduce_rowwise(agg.logaddexp2).new().isclose(expected)
    assert A.reduce_scalar(agg.logaddexp2).new().isclose(np.logaddexp2.reduce([-1, -1, 70]))


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "INT16", "UINT16", "FP32"])
def test_reduce_agg_composite_parts_do_not_wrap(dtype):
    """mean, var, std and the other composite aggregators match numpy on narrow types.

    Each reduction of 40000 entries, rowwise, columnwise, to a Scalar, or of a Vector,
    matches numpy in float64. The test fails if the count or a sum is computed in the
    input type: in INT8 it wraps at 128, and in INT16 at 32768.
    """
    n = 40000
    values = np.stack([np.arange(n) % 3, np.ones(n)]).astype(dtypes.lookup_dtype(dtype).np_type)
    rows, cols = np.nonzero(np.ones(values.shape, bool))
    A = Matrix.from_coo(rows, cols, values.ravel())
    names = ["mean", "varp", "vars", "stdp", "stds", "root_mean_square", "geometric_mean"]
    if dtype != "BOOL":
        names.append("harmonic_mean")
    x = values.astype(np.float64)
    models = {
        "mean": lambda x, axis: x.mean(axis=axis),
        "varp": lambda x, axis: x.var(axis=axis),
        "vars": lambda x, axis: x.var(axis=axis, ddof=1),
        "stdp": lambda x, axis: x.std(axis=axis),
        "stds": lambda x, axis: x.std(axis=axis, ddof=1),
        "root_mean_square": lambda x, axis: np.sqrt((x**2).mean(axis=axis)),
        "geometric_mean": lambda x, axis: np.exp(np.log(x).mean(axis=axis)),
        "harmonic_mean": lambda x, axis: (
            (x.size if axis is None else x.shape[axis]) / (1 / x).sum(axis=axis)
        ),
    }
    for name in names:
        aggregator = getattr(agg, name)
        results = [
            A.reduce_rowwise(aggregator).new().to_dense(),
            A.T.reduce_columnwise(aggregator).new().to_dense(),
            [Vector.from_dense(row).reduce(aggregator).new().value for row in values],
        ]
        with np.errstate(divide="ignore"):
            expected, whole = models[name](x, 1), models[name](x, None)
        for result in results:
            np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6, err_msg=name)
        result = A.reduce_scalar(aggregator).new().value
        np.testing.assert_allclose(result, whole, rtol=1e-5, atol=1e-6, err_msg=name)


def test_reduce_agg_variance_of_equal_floats_is_not_negative():
    """The variance of equal values that floats hold inexactly is >= 0, and its std not NaN.

    E[x**2] - E[x]**2 can round below 0 for values such as 0.1, and its square root is then
    NaN. A NaN in the values still gives NaN, and so does the sample std of one value. A
    complex variance has no order to clamp by, and is left as it is.
    """
    names = ["varp", "vars", "stdp", "stds"]
    for dtype, value, n in [
        (np.float32, 0.1, 300),
        (np.float32, 7.3, 300),
        (np.float64, 0.1, 3),
        (np.float64, 0.3, 5),
        (np.float64, 0.1, 40000),
    ]:
        values = np.full(n, value, dtype)
        A = Matrix.from_dense(values.reshape(1, -1))
        for name in names:
            aggregator = getattr(agg, name)
            for result in [
                A.reduce_rowwise(aggregator).new()[0].new().value,
                A.T.reduce_columnwise(aggregator).new()[0].new().value,
                A.reduce_scalar(aggregator).new().value,
                Vector.from_dense(values).reduce(aggregator).new().value,
            ]:
                # FP32 sums in FP32, so a whole-Matrix or Vector std is off by about 1e-3
                assert 0 <= result <= 2e-3 * value, (dtype, value, n, name)
    v = Vector.from_dense([np.nan, 1.0])
    for name in names:
        assert np.isnan(v.reduce(getattr(agg, name)).new().value)
    if dtypes._supports_complex:
        # A complex variance is E[x**2] - E[x]**2 in complex arithmetic, not clamped
        A = Matrix.from_dense([[1 + 1j, 1 - 1j]])
        for result in [
            A.reduce_rowwise(agg.varp).new()[0].new().value,
            A.reduce_scalar(agg.varp).new().value,
            A[0, :].new().reduce(agg.varp).new().value,
        ]:
            assert result == pytest.approx(-1)
        for name in names:
            assert A.reduce_rowwise(getattr(agg, name)).new().dtype == "FC64"
    one = Vector.from_dense([5.0])
    assert one.reduce(agg.varp).new().value == 0
    assert np.isnan(one.reduce(agg.stds).new().value)


def test_reduce_agg_composite_of_integers_matches_numpy():
    """Means and variances of a few integers match numpy, which computes them in float64.

    The test fails if a sum, a square or a product is computed in the values' type:
    100 + 100 and 3**5 = 243 wrap in INT8, and 2**62 + 2**62 wraps in INT64.
    """
    cases = [
        ("INT8", [100, 100], "mean", np.mean),
        ("INT8", [3, 3, 3, 3], "vars", lambda x: np.var(x, ddof=1)),
        ("INT8", [3, 3, 3, 3], "stds", lambda x: np.std(x, ddof=1)),
        ("INT8", [3, 3, 3, 3, 3], "geometric_mean", lambda x: np.exp(np.log(x).mean())),
        ("UINT8", [200, 200], "varp", np.var),
        ("INT64", [2**62, 2**62], "mean", np.mean),
        ("INT16", [300, 300, 300], "root_mean_square", lambda x: np.sqrt((x**2).mean())),
        ("BOOL", [True, False, True], "mean", np.mean),
        ("BOOL", [True, False, True], "varp", np.var),
    ]
    for dtype, values, name, model in cases:
        values = np.array(values, dtypes.lookup_dtype(dtype).np_type)
        expected = model(values.astype(np.float64))
        aggregator = getattr(agg, name)
        A = Matrix.from_dense(values.reshape(1, -1))
        for result in [
            A.reduce_rowwise(aggregator).new()[0].new().value,
            A.T.reduce_columnwise(aggregator).new()[0].new().value,
            A.reduce_scalar(aggregator).new().value,
            Vector.from_dense(values).reduce(aggregator).new().value,
        ]:
            assert result == pytest.approx(expected, rel=1e-12, abs=1e-12), (dtype, values, name)


@pytest.mark.skipif("not supports_udfs")
def test_reduce_agg_count_nonzero_of_records():
    """A record is zero if every field equals 0, as in ``np.count_nonzero``."""
    udt = dtypes.register_anonymous(np.dtype([("cnz_a", np.int64), ("cnz_b", np.float64)]))
    values = np.array([(0, 0.0), (1, 0.0), (0, -0.0), (0, np.nan)], udt.np_type)
    A = Matrix.from_dense(values.reshape(1, -1), dtype=udt)
    v = Vector.from_dense(values, dtype=udt)
    for aggregator, expected in [(agg.count_nonzero, 2), (agg.count_zero, 2)]:
        assert v.reduce(aggregator).new().value == expected
        assert A.reduce_scalar(aggregator).new().value == expected
        assert A.reduce_rowwise(aggregator).new()[0].new().value == expected


def test_reduce_agg_hypot_of_large_integers():
    """``agg.hypot`` of integers squares them in FP64, its result type, as numpy does.

    The test fails if they are squared in INT64, which cannot hold (2**40)**2.
    """
    for values, dtype in [([-(2**40), 2**40, 5], "INT64"), ([4_000_000_000] * 2, "UINT32")]:
        values = np.array(values, dtypes.lookup_dtype(dtype).np_type)
        expected = np.sqrt((values.astype(np.float64) ** 2).sum())
        A = Matrix.from_dense(values.reshape(1, -1))
        v = Vector.from_dense(values)
        for aggregator in [agg.hypot, agg.L2norm]:
            for result in [
                A.reduce_rowwise(aggregator).new()[0].new().value,
                A.reduce_scalar(aggregator).new().value,
                v.reduce(aggregator).new().value,
            ]:
                assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "INT16", "FP32", "FP64"])
def test_reduce_agg_count_nonzero_is_int64(dtype):
    """count_nonzero and count_zero return INT64 and match numpy, also for 0.5, -0.0 and NaN.

    Rowwise, columnwise, to a Scalar and for a Vector, they match numpy on 40000 entries.
    The test fails if they count in the input type, which wraps at 128 for INT8, or
    compare after a cast to an integer, which makes 0.5 zero.
    """
    np_type = dtypes.lookup_dtype(dtype).np_type
    if np_type.kind == "f":
        pattern = [0.5, -0.0, np.nan, 0.0, 2.0]
    elif np_type.kind == "b":
        pattern = [True, False, True]
    else:
        pattern = [0, 1, 2]
    values = np.resize(np.array(pattern, np_type), (2, 20000))
    A = Matrix.from_dense(values)
    v = Vector.from_dense(values.ravel())
    for name, expected in [
        ("count_nonzero", np.count_nonzero(values, axis=1)),
        ("count_zero", values.shape[1] - np.count_nonzero(values, axis=1)),
    ]:
        aggregator = getattr(agg, name)
        for result in [
            A.reduce_rowwise(aggregator).new(),
            A.T.reduce_columnwise(aggregator).new(),
            A.reduce_scalar(aggregator).new(),
            v.reduce(aggregator).new(),
        ]:
            assert result.dtype == dtypes.INT64
            if result.ndim == 1:
                assert result.to_dense().tolist() == expected.tolist()
            else:
                assert result.value == expected.sum()
        # A type the caller names is the result type, as for agg.count
        assert v.reduce(aggregator[dtypes.INT16]).new().dtype == dtypes.INT16


@pytest.mark.skipif("not supports_udfs")
def test_reduce_row_udf(A):
    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [5, 12, 1, 6, 7, 1, 15])

    def plus(x, y):  # pragma: no cover (numba)
        return x + y

    binop = gb.core.operator.BinaryOp.register_anonymous(plus)
    with pytest.raises(NotImplementedException):
        # Although allowed by the spec, SuiteSparse doesn't like user-defined binarops here
        A.reduce_rowwise(binop).new()
    # If the user creates a monoid from the binop, then we can use the monoid instead
    monoid = gb.core.operator.Monoid.register_anonymous(binop, 0)
    w = A.reduce_rowwise(binop).new()
    assert w.isequal(result)
    w2 = A.reduce_rowwise(monoid).new()
    assert w2.isequal(result)


def test_reduce_rowwise_columnwise_binaryop_without_monoid(A):
    """A rowwise or columnwise reduce with a BinaryOp that is not a Monoid says what to use."""
    for reduce in [A.reduce_rowwise, A.reduce_columnwise, A.T.reduce_rowwise]:
        # SuiteSparse 9 gives a message of its own, "Invalid binary operator: ..."
        with pytest.raises(NotImplementedException, match=r"agg\.first|has no equivalent monoid"):
            reduce(binary.first).new()
        # The result type of eq, BOOL, is not its input type
        with pytest.raises(DomainMismatch, match=r"agg\.first|must be the same"):
            reduce(binary.eq).new()
    # SuiteSparse has a Monoid for BOOL iseq, which python-graphblas does not name
    assert binary.iseq["BOOL"].monoid is None
    B = Matrix.from_coo([0, 0, 1], [0, 1, 1], [True, False, True])
    expected = Vector.from_coo([0, 1], [False, True])
    assert B.reduce_rowwise(binary.iseq).new().isequal(expected, check_dtype=True)


def test_reduce_column(A):
    result = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [3, 2, 9, 10, 11, 8, 4])
    w = A.reduce_columnwise(monoid.plus).new()
    assert w.isequal(result)
    w2 = A.reduce_columnwise(binary.plus).new()
    assert w2.isequal(result)


def test_reduce_scalar(A):
    s = A.reduce_scalar(monoid.plus).new()
    assert s == 47
    assert A.reduce_scalar(binary.plus).new() == 47
    with pytest.raises(TypeError, match="Expected type: Monoid"):
        A.reduce_scalar(binary.minus)

    # test dtype coercion
    assert A.dtype == dtypes.INT64
    s = A.reduce_scalar().new(dtype=float)
    assert s == 47.0
    assert s.dtype == dtypes.FP64
    t = Scalar(float)
    t << A.reduce_scalar(monoid.plus)
    assert t == 47.0
    t = Scalar(float)
    t() << A.reduce_scalar(monoid.plus)
    assert t == 47.0
    t(accum=binary.times) << A.reduce_scalar(monoid.plus)
    assert t == 47 * 47
    assert A.reduce_scalar(monoid.plus[dtypes.UINT64]).new() == 47
    # Make sure we accumulate as a float, not int
    t.value = 1.23
    t(accum=binary.plus) << A.reduce_scalar()
    assert t == 48.23


@autocompute
def test_reduce_call_agg(A):
    assert agg.sum(A) == 47
    assert agg.sum(A.T) == 47
    assert agg.sum(A + A) == 94  # handles expression
    result = agg.max[float](A).new()  # typed agg is callable too
    assert result.dtype == "FP64"
    assert result == 8
    expected = Vector.from_coo([0, 1, 2, 3, 4, 5, 6], [5, 12, 1, 6, 7, 1, 15])
    result = agg.sum(A, rowwise=True)
    assert result.isequal(expected)
    result = agg.sum(A.T, columnwise=True)
    assert result.isequal(expected)
    with pytest.raises(ValueError, match="cannot both be True"):
        agg.sum(A, rowwise=True, columnwise=True)


def test_transpose(A):
    # C << A.T
    rows, cols, vals = A.to_coo()
    result = Matrix.from_coo(cols, rows, vals)
    C = Matrix(A.dtype, A.ncols, A.nrows)
    C << A.T
    assert C.isequal(result)
    C2 = A.T.new()
    assert C2.isequal(result)
    assert A.T.T is A
    C3 = A.T.new(dtype=float)
    assert C3.isequal(result)


def test_kronecker():
    # A  0 1     B  0 1 2
    # 0 [1 -]    0 [- 2 3]
    # 1 [2 3]    1 [8 - 4]
    #
    # C  0  1  2  3  4  5
    # 0 [-  2  3  -  -  - ]
    # 1 [8  -  4  -  -  - ]
    # 2 [-  4  6  -  6  9 ]
    # 3 [16 -  8  24 -  12]
    A = Matrix.from_coo([0, 1, 1], [0, 0, 1], [1, 2, 3])
    B = Matrix.from_coo([0, 0, 1, 1], [1, 2, 0, 2], [2, 3, 8, 4])
    result = Matrix.from_coo(
        [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        [1, 2, 0, 2, 1, 2, 4, 5, 0, 2, 3, 5],
        [2, 3, 8, 4, 4, 6, 6, 9, 16, 8, 24, 12],
    )
    C = A.kronecker(B, binary.times).new()
    assert C.isequal(result)


def test_simple_assignment(A):
    # C << A
    C = Matrix(A.dtype, A.nrows, A.ncols)
    C << A
    assert C.isequal(A)


def test_assign_transpose(A):
    C = Matrix(A.dtype, A.ncols, A.nrows)
    C << A.T
    assert C.isequal(A.T.new())

    with pytest.raises(TypeError):
        C.T << A
    with pytest.raises(TypeError, match="does not support item assignment"):
        C.T[:, :] << A
    with pytest.raises(TypeError, match="autocompute"):
        C[:, :].T << A

    C = Matrix(A.dtype, A.ncols + 1, A.nrows + 1)
    C[: A.ncols, : A.nrows] << A.T
    assert C[: A.ncols, : A.nrows].new().isequal(A.T.new())


def test_assign_list():
    A = Matrix(int, 3, 3)
    A[[0, 1], [1, 2]] = [[3, 4], [5, 6]]
    expected = Matrix.from_coo([0, 0, 1, 1], [1, 2, 1, 2], [3, 4, 5, 6], nrows=3, ncols=3)
    assert A.isequal(expected)
    A[[0, 1], 1] = np.arange(2)
    expected = Matrix.from_coo([0, 0, 1, 1], [1, 2, 1, 2], [0, 4, 1, 6], nrows=3, ncols=3)
    assert A.isequal(expected)
    A[0, 1:3] = [10, 20]
    expected = Matrix.from_coo([0, 0, 1, 1], [1, 2, 1, 2], [10, 20, 1, 6], nrows=3, ncols=3)
    assert A.isequal(expected)
    with pytest.raises(TypeError):
        A[0, 1] = [0]
    with pytest.raises(TypeError):
        A()[0, 1] = [0]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], 1] = [0]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], [1, 2]] = [0]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], [1, 2]] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1, 2], [1]] = [1, 2, 3]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1, 2], [1]] = [[1, 2, 3]]
    with pytest.raises(TypeError):
        A[[0, 1], [1, 2]] = [[3, 4], [5, object()]]


def test_isequal(A, v):
    assert A.isequal(A)
    with pytest.raises(TypeError, match="Matrix"):
        A.isequal(v)  # equality is not type-checking
    C = Matrix.from_coo([1], [1], [1])
    assert not C.isequal(A)
    D = Matrix.from_coo([1], [2], [1])
    assert not C.isequal(D)
    D2 = Matrix.from_coo([0], [2], [1], nrows=D.nrows, ncols=D.ncols)
    assert not D2.isequal(D)
    C2 = Matrix.from_coo([1], [1], [1], nrows=7, ncols=7)
    assert not C2.isequal(A)
    C3 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3.0, 2.0, 3.0, 1.0, 5.0, 3.0, 7.0, 8.0, 3.0, 1.0, 7.0, 4.0],
    )
    assert not C3.isequal(A, check_dtype=True), "different datatypes are not equal"
    C4 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3.0, 2.0, 3.0, 1.0, 5.0, 3.000000000000000001, 7.0, 8.0, 3.0, 1 - 1e-11, 7.0, 4.0],
    )
    assert not C4.isequal(A)


@pytest.mark.slow
def test_isclose(A, v):
    assert A.isclose(A)
    with pytest.raises(TypeError, match="Matrix"):
        A.isclose(v)  # equality is not type-checking
    C = Matrix.from_coo([1], [1], [1])  # wrong size
    assert not C.isclose(A)
    D = Matrix.from_coo([1], [2], [1])
    assert not C.isclose(D)
    D2 = Matrix.from_coo([0], [2], [1], nrows=D.nrows, ncols=D.ncols)
    assert not D2.isclose(D)
    C2 = Matrix.from_coo([1], [1], [1], nrows=7, ncols=7)  # missing values
    assert not C2.isclose(A)
    C3 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 2],
        [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4, 3],
    )  # extra values
    assert not C3.isclose(A)
    C4 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3.0, 2.0, 3.0, 1.0, 5.0, 3.0, 7.0, 8.0, 3.0, 1.0, 7.0, 4.0],
    )
    assert not C4.isclose(A, check_dtype=True), "different datatypes are not equal"
    C5 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],  # fmt: skip
        [3.0, 2.0, 3.0, 1.0, 5.0, 3.000000000000000001, 7.0, 8.0, 3.0, 1 - 1e-11, 7.0, 4.0],
    )
    assert C5.isclose(A)
    C6 = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3.0, 2.000001, 3.0, 1.0, 5.0, 3.0, 7.0, 7.9999999, 3.0, 1.0, 7.0, 4.0],
    )
    assert C6.isclose(A, rel_tol=1e-3)


def test_isclose_infinity():
    # As in math.isclose, an infinity is close only to itself; see
    # test_vector.test_isclose_infinity
    from graphblas.core.vector import _isclose_recipe

    values = [math.inf, -math.inf, 1.0, 0.0, math.nan]
    for x, y in itertools.product(values, repeat=2):
        left = Matrix.from_coo([0, 1], [1, 0], [x, 5.0])
        right = Matrix.from_coo([0, 1], [1, 0], [y, 5.0])
        for abs_tol in [0.0, math.inf]:
            expected = math.isclose(x, y, rel_tol=1e-7, abs_tol=abs_tol)
            if supports_udfs:
                assert left.isclose(right, abs_tol=abs_tol) is expected, (x, y)
            assert _isclose_recipe(left, right, 1e-7, abs_tol) is expected, (x, y)


def test_isclose_integers_do_not_wrap():
    # Regression: x - y or abs(x) wrapped in an integer type; see
    # test_vector.ISCLOSE_WRAPPING_CASES
    from graphblas.core.vector import _isclose_recipe

    from .test_vector import ISCLOSE_WRAPPING_CASES

    for xtype, ytype, x, y, rel_tol in ISCLOSE_WRAPPING_CASES:
        expected = math.isclose(x, y, rel_tol=rel_tol)
        for (lt, lv), (rt, rv) in [((xtype, x), (ytype, y)), ((ytype, y), (xtype, x))]:
            left = Matrix.from_coo([0, 1], [1, 0], [lv, 5], dtype=lt)
            right = Matrix.from_coo([1, 0], [0, 1], [rv, 5], dtype=rt).T
            if supports_udfs:
                assert left.isclose(right, rel_tol=rel_tol) is expected, (lt, lv, rt, rv)
            assert _isclose_recipe(left, right, rel_tol, 0.0) is expected, (lt, lv, rt, rv)


@pytest.mark.slow
def test_transpose_equals(A):
    data = [
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4],
    ]
    B = Matrix.from_coo(*data)
    assert A.isequal(B.T)
    assert B.isequal(A.T)
    assert A.T.isequal(B)
    assert A.T.isequal(A.T)
    assert A.isclose(A)
    assert A.isclose(B.T)
    assert B.isclose(A.T)
    assert A.T.isclose(B)
    assert A.T.isclose(A.T)


def test_transpose_exceptional():
    A = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [True, True, False, True])
    B = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 2, 3, 4])

    with pytest.raises(TypeError, match="not callable"):
        B.T(mask=A.V) << B.ewise_mult(B, op=binary.plus)
    with pytest.raises(AttributeError):
        B(mask=A.T.V) << B.ewise_mult(B, op=binary.plus)
    with pytest.raises(AttributeError):
        B.T(mask=A.T.V) << B.ewise_mult(B, op=binary.plus)
    with pytest.raises(TypeError, match="does not support item assignment"):
        B.T[1, 0] << 10
    with pytest.raises(TypeError, match="not callable"):
        B.T[1, 0]() << 10
    with pytest.raises(TypeError, match="not callable"):
        B.T()[1, 0] << 10
    # with pytest.raises(AttributeError):
    # should use new instead. Now okay.
    assert B.T.dup().isequal(B.T.new())
    # Not exceptional, but while we're here...
    C = B.T.new(mask=A.V)
    D = B.T.new()
    D = D.dup(mask=A.V)
    assert C.isequal(D)
    assert C.isequal(Matrix.from_coo([0, 0, 1], [0, 1, 1], [1, 3, 4]))


def test_nested_matrix_operations():
    """Make sure temporaries aren't garbage-collected too soon."""
    A = Matrix(int, 8, 8)
    A.ewise_mult(A.mxm(A.T).new()).new().reduce_scalar().new()
    A.ewise_mult(A.ewise_mult(A.ewise_mult(A.ewise_mult(A).new()).new()).new())


def test_bad_init():
    with pytest.raises(TypeError, match="Bad dtype"):
        Matrix(None, float, name="bad_matrix")


def test_equals(A):
    assert (A == A).new().reduce_scalar(monoid.land).new()


def test_bad_update(A):
    with pytest.raises(TypeError, match="Assignment value must be a valid expression"):
        A << None


def test_incompatible_shapes(A):
    B = A[:-1, :-1].new()
    with pytest.raises(DimensionMismatch):
        A.mxm(B)
    with pytest.raises(DimensionMismatch):
        A.ewise_add(B)
    with pytest.raises(DimensionMismatch):
        A.ewise_mult(B)


def test_del(capsys):
    # Exceptions in __del__ are printed to stderr
    import gc

    # shell_A does not have `gb_obj` attribute
    shell_A = object.__new__(Matrix)
    del shell_A
    # A has `gb_obj` of NULL
    A = Matrix.from_coo([0, 1], [0, 1], [0, 1])
    gb_obj = A.gb_obj
    A.gb_obj = gb.core.NULL
    del A
    # let's clean up so we don't have a memory leak
    A2 = object.__new__(Matrix)
    A2.gb_obj = gb_obj
    del A2
    gc.collect()
    captured = capsys.readouterr()
    assert not captured.out
    assert not captured.err


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
@pytest.mark.parametrize("methods", [("export", "import"), ("unpack", "pack")])
def test_ss_import_export(A, do_iso, methods):
    if do_iso:
        A(A.S) << 1
    A1 = A.dup()
    out_method, in_method = methods
    if out_method == "export":
        d = getattr(A1.ss, out_method)("csr", give_ownership=True)
    else:
        d = getattr(A1.ss, out_method)("csr")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["nrows"] == 7
    assert d["ncols"] == 7
    assert_array_equal(d["indptr"], [0, 2, 4, 5, 7, 8, 9, 12])
    assert_array_equal(d["col_indices"], [1, 3, 4, 6, 5, 0, 2, 5, 2, 2, 3, 4])
    if not do_iso:
        assert_array_equal(d["values"], [2, 3, 8, 4, 1, 3, 3, 7, 1, 5, 7, 3])
    if in_method == "import":
        B1 = Matrix.ss.import_any(take_ownership=True, **d)
        assert B1.isequal(A)
        assert B1.ss.is_iso is do_iso
    else:
        A1.ss.pack_any(take_ownership=True, **d)
        assert A1.isequal(A)
        assert A1.ss.is_iso is do_iso

    A2 = A.dup()
    d = getattr(A2.ss, out_method)("csc")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["nrows"] == 7
    assert d["ncols"] == 7
    assert_array_equal(d["indptr"], [0, 1, 2, 5, 7, 9, 11, 12])
    assert_array_equal(d["row_indices"], [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1])
    if not do_iso:
        assert_array_equal(d["values"], [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4])
    if in_method == "import":
        B2 = Matrix.ss.import_any(**d)
        assert B2.isequal(A)
        assert B2.ss.is_iso is do_iso
    else:
        A2.ss.pack_any(**d)
        assert A2.isequal(A)
        assert A2.ss.is_iso is do_iso

    A3 = A.dup()
    d = getattr(A3.ss, out_method)("hypercsr")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["nrows"] == 7
    assert d["ncols"] == 7
    assert_array_equal(d["rows"], [0, 1, 2, 3, 4, 5, 6])
    assert_array_equal(d["indptr"], [0, 2, 4, 5, 7, 8, 9, 12])
    assert_array_equal(d["col_indices"], [1, 3, 4, 6, 5, 0, 2, 5, 2, 2, 3, 4])
    if not do_iso:
        assert_array_equal(d["values"], [2, 3, 8, 4, 1, 3, 3, 7, 1, 5, 7, 3])
    if in_method == "import":
        B3 = Matrix.ss.import_any(**d)
        assert B3.isequal(A)
        assert B3.ss.is_iso is do_iso
    else:
        A3.ss.pack_any(**d)
        assert A3.isequal(A)
        assert A3.ss.is_iso is do_iso

    A4 = A.dup()
    d = getattr(A4.ss, out_method)("hypercsc")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["nrows"] == 7
    assert d["ncols"] == 7
    assert_array_equal(d["cols"], [0, 1, 2, 3, 4, 5, 6])
    assert_array_equal(d["indptr"], [0, 1, 2, 5, 7, 9, 11, 12])
    assert_array_equal(d["row_indices"], [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1])
    if not do_iso:
        assert_array_equal(d["values"], [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4])
    if in_method == "import":
        B4 = Matrix.ss.import_any(**d)
        assert B4.isequal(A)
        assert B4.ss.is_iso is do_iso
        if do_iso:
            d["values"] = 1
            d["is_iso"] = False
            B4b = Matrix.ss.import_any(**d)
            assert B4b.isequal(A)
            assert B4b.ss.is_iso is True
    else:
        A4.ss.pack_any(**d)
        assert A4.isequal(A)
        assert A4.ss.is_iso is do_iso

    A5 = A.dup()
    d = getattr(A5.ss, out_method)("bitmapr")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert "nrows" not in d
    assert "ncols" not in d
    if not do_iso:
        assert d["values"].shape == (7, 7)
    assert d["bitmap"].shape == (7, 7)
    assert d["nvals"] == 12
    bitmap = np.array(
        [
            [0, 1, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 0],
            [1, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
        ]
    )
    assert_array_equal(d["bitmap"], bitmap)
    if not do_iso:
        assert_array_equal(
            d["values"].ravel("K")[d["bitmap"].ravel("K")], [2, 3, 8, 4, 1, 3, 3, 7, 1, 5, 7, 3]
        )
    del d["nvals"]
    if in_method == "import":
        B5 = Matrix.ss.import_any(**d)
        assert B5.isequal(A)
        assert B5.ss.is_iso is do_iso
    else:
        A5.ss.pack_any(**d)
        assert A5.isequal(A)
        assert A5.ss.is_iso is do_iso
    d["bitmap"] = np.concatenate([d["bitmap"], d["bitmap"]], axis=0)
    if not do_iso:
        # Values for the whole bitmap; GraphBLAS reads them all
        d["values"] = np.concatenate([d["values"], d["values"]], axis=0)
    B5b = Matrix.ss.import_any(**d)
    if in_method == "import":
        # B5b == [A, A] (i.e, get 2d shape from bitmap first if possible)
        assert B5b.nvals == 2 * A.nvals
        assert B5b.nrows == 2 * A.nrows
        assert B5b.ncols == A.ncols
        assert B5b[7:, :].new().isequal(A)
    else:
        A5.ss.pack_any(**d)
        assert A5.isequal(A)
        assert A5.ss.is_iso is do_iso

    A6 = A.dup()
    d = getattr(A6.ss, out_method)("bitmapc")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert_array_equal(d["bitmap"], bitmap)
    if not do_iso:
        assert_array_equal(
            d["values"].ravel("K")[d["bitmap"].ravel("K")], [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4]
        )
    del d["nvals"]
    if in_method == "import":
        B6 = Matrix.ss.import_any(nrows=7, **d)
        assert B6.isequal(A)
        assert B6.ss.is_iso is do_iso
    else:
        A6.ss.pack_any(**d)
        assert A6.isequal(A)
        assert A6.ss.is_iso is do_iso
    d["bitmap"] = np.concatenate([d["bitmap"], d["bitmap"]], axis=1)
    if in_method == "import":
        B6b = Matrix.ss.import_any(ncols=7, **d)
        assert B6b.isequal(A)
        assert B6b.ss.is_iso is do_iso
    else:
        A6.ss.pack_any(**d)
        assert A6.isequal(A)
        assert A6.ss.is_iso is do_iso

    A7 = A.dup()
    d = getattr(A7.ss, out_method)()
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    if in_method == "import":
        B7 = Matrix.ss.import_any(**d)
        assert B7.isequal(A)
        assert B7.ss.is_iso is do_iso
    else:
        A7.ss.pack_any(**d)
        assert A7.isequal(A)
        assert A7.ss.is_iso is do_iso

    A8 = A.dup()
    d = getattr(A8.ss, out_method)("bitmapr", raw=True)
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    del d["nrows"]
    del d["ncols"]
    if in_method == "import":
        with pytest.raises(ValueError, match="nrows and ncols must be provided"):
            Matrix.ss.import_any(**d)
    else:
        A8.ss.pack_any(**d)
        assert A8.isequal(A)
        assert A8.ss.is_iso is do_iso

    A9 = A.dup()
    d = getattr(A9.ss, out_method)("coo", sort=True)
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    assert d["nrows"] == 7
    assert d["ncols"] == 7
    assert d["rows"].shape == (12,)
    assert d["cols"].shape == (12,)
    assert d["sorted_cols"]
    assert_array_equal(d["rows"], [0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 6])
    assert_array_equal(d["cols"], [1, 3, 4, 6, 5, 0, 2, 5, 2, 2, 3, 4])

    if do_iso:
        assert d["values"].shape == (1,)
    else:
        assert d["values"].shape == (12,)
    if in_method == "import":
        B8 = Matrix.ss.import_any(**d)
        assert B8.isequal(A)
        assert B8.ss.is_iso is do_iso
        del d["rows"]
        del d["format"]
        with pytest.raises(ValueError, match="coo requires both"):
            Matrix.ss.import_any(**d)
    else:
        A9.ss.pack_any(**d)
        assert A9.isequal(A)
        assert A9.ss.is_iso is do_iso

    C = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 2, 3, 4])
    if do_iso:
        C(C.S) << 1
    C1 = C.dup()
    d = getattr(C1.ss, out_method)("fullr")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
        assert "nrows" in d
        assert "ncols" in d
    else:
        assert "nrows" not in d
        assert "ncols" not in d
    assert d["values"].flags.c_contiguous
    if not do_iso:
        assert d["values"].shape == (2, 2)
        assert_array_equal(d["values"], [[1, 2], [3, 4]])
        if in_method == "import":
            D1 = Matrix.ss.import_any(ncols=2, **d)
            assert D1.isequal(C)
            assert D1.ss.is_iso is do_iso
        else:
            C1.ss.pack_any(**d)
            assert C1.isequal(C)
            assert C1.ss.is_iso is do_iso
    elif in_method == "import":
        D1 = Matrix.ss.import_any(**d)
        assert D1.isequal(C)
        assert D1.ss.is_iso is do_iso
    else:
        C1.ss.pack_any(**d)
        assert C1.isequal(C)
        assert C1.ss.is_iso is do_iso

    C2 = C.dup()
    d = getattr(C2.ss, out_method)("fullc")
    assert d["is_iso"] is do_iso
    if do_iso:
        assert_array_equal(d["values"], [1])
    if not do_iso:
        assert_array_equal(d["values"], [[1, 2], [3, 4]])
    assert d["values"].flags.f_contiguous
    if in_method == "import":
        D2 = Matrix.ss.import_any(**d)
        assert D2.isequal(C)
        assert D2.ss.is_iso is do_iso
    else:
        C2.ss.pack_any(**d)
        assert C2.isequal(C)
        assert C2.ss.is_iso is do_iso

    # all elements must have values
    with pytest.raises(InvalidValue):
        getattr(A.dup().ss, out_method)("fullr")
    with pytest.raises(InvalidValue):
        getattr(A.dup().ss, out_method)("fullc")

    a = np.array([0, 1, 2])
    for bad_combos in [
        ["indptr", "bitmap"],
        ["indptr"],
        ["indptr", "row_indices", "col_indices"],
        ["indptr", "rows", "cols"],
        ["indptr", "col_indices", "rows", "cols"],
        ["indptr", "rows"],
        ["indptr", "cols"],
        ["indptr", "row_indices", "rows"],
        ["indptr", "col_indices", "cols"],
        ["bitmap", "col_indices"],
        ["bitmap", "row_indices"],
        ["bitmap", "rows"],
        ["bitmap", "cols"],
    ]:
        with pytest.raises(TypeError):
            Matrix.ss.import_any(nrows=3, ncols=3, values=a, **dict.fromkeys(bad_combos, a))
    with pytest.raises(ValueError, match="Invalid format"):
        A.ss.export("coobad")
    D = Matrix.ss.import_csc(**A.ss.export("csc"))
    info = D.ss.export("coo", sort=True)
    assert info["sorted_rows"]
    E = Matrix.ss.import_any(**info)
    assert E.isequal(A)

    info = D.ss.export("coor")
    info["sorted_rows"] = False
    with pytest.raises(ValueError, match="sorted_rows must be True"):
        Matrix.ss.import_coor(**info)
    info["sorted_rows"] = True
    info["sorted_cols"] = False
    del info["format"]
    E = Matrix.ss.import_any(**info)
    assert E.isequal(D)

    info = D.ss.export("cooc")
    info["sorted_cols"] = False
    with pytest.raises(ValueError, match="sorted_cols must be True"):
        Matrix.ss.import_cooc(**info)
    info["sorted_cols"] = True
    info["sorted_rows"] = False
    del info["format"]
    E = Matrix.ss.import_any(**info)
    assert E.isequal(D)

    info = D.ss.export("rowwise")
    assert info["format"] in {"csr", "dcsr", "bitmapr", "fullr"}
    info = D.ss.export("colwise")
    assert info["format"] in {"csc", "dcsc", "bitmapc", "fullc"}


@pytest.mark.skipif("not suitesparse")
def test_ss_import_on_view():
    A = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 2, 3, 4])
    B = Matrix.ss.import_any(nrows=2, ncols=2, values=np.array([1, 2, 3, 4, 99, 99, 99])[:4])
    assert A.isequal(B)
    values = np.arange(16).reshape(4, 4)[::2, ::2]
    bitmap = np.ones((4, 4), dtype=bool)[::2, ::2]
    C = Matrix.ss.import_any(values=values, bitmap=bitmap)
    D = Matrix.ss.import_any(values=values.copy(), bitmap=bitmap.copy())
    assert C.isequal(D)


@pytest.mark.skipif("not suitesparse")
def test_ss_import_export_empty():
    A = Matrix(int, 2, 3)
    A1 = A.dup()
    d = A1.ss.export("csr")
    assert d["nrows"] == 2
    assert d["ncols"] == 3
    assert_array_equal(d["indptr"], [0, 0, 0])
    assert len(d["col_indices"]) == 0
    assert len(d["values"]) == 0
    B1 = Matrix.ss.import_any(**d)
    assert B1.isequal(A)

    A2 = A.dup()
    d = A2.ss.export("csc")
    assert d["nrows"] == 2
    assert d["ncols"] == 3
    assert_array_equal(d["indptr"], [0, 0, 0, 0])
    assert len(d["row_indices"]) == 0
    assert len(d["values"]) == 0
    B2 = Matrix.ss.import_any(**d)
    assert B2.isequal(A)

    A3 = A.dup()
    d = A3.ss.export("hypercsr")
    assert d["nrows"] == 2
    assert d["ncols"] == 3
    assert len(d["indptr"]) == 1
    assert d["indptr"][0] == 0
    assert len(d["col_indices"]) == 0
    assert len(d["values"]) == 0
    assert len(d["rows"]) == 0
    B3 = Matrix.ss.import_any(**d)
    assert B3.isequal(A)

    A4 = A.dup()
    d = A4.ss.export("hypercsc")
    assert d["nrows"] == 2
    assert d["ncols"] == 3
    assert len(d["indptr"]) == 1
    assert d["indptr"][0] == 0
    assert len(d["row_indices"]) == 0
    assert len(d["values"]) == 0
    assert len(d["cols"]) == 0
    B4 = Matrix.ss.import_any(**d)
    assert B4.isequal(A)

    A5 = A.dup()
    d = A5.ss.export("bitmapr")
    assert d["bitmap"].shape == (2, 3)
    assert d["bitmap"].flags.c_contiguous
    assert d["nvals"] == 0
    assert_array_equal(d["bitmap"].ravel(), 6 * [0])
    B5 = Matrix.ss.import_any(**d)
    assert B5.isequal(A)

    A6 = A.dup()
    d = A6.ss.export("bitmapc")
    assert d["bitmap"].shape == (2, 3)
    assert d["bitmap"].flags.f_contiguous
    assert d["nvals"] == 0
    assert_array_equal(d["bitmap"].ravel(), 6 * [0])
    B6 = Matrix.ss.import_any(**d)
    assert B6.isequal(A)

    # all elements must have values
    with pytest.raises(InvalidValue):
        A.dup().ss.export("fullr")
    with pytest.raises(InvalidValue):
        A.dup().ss.export("fullc")

    A7 = A.dup()
    d = A7.ss.export("coo")
    assert d["nrows"] == 2
    assert d["ncols"] == 3
    assert len(d["rows"]) == 0
    assert len(d["cols"]) == 0
    assert len(d["values"]) == 0

    # if we give the same value, make sure it's copied
    for format, key1, key2 in [
        ("csr", "values", "col_indices"),
        ("hypercsr", "values", "col_indices"),
        ("csc", "values", "row_indices"),
        ("hypercsc", "values", "row_indices"),
        ("bitmapr", "values", "bitmap"),
        ("bitmapc", "values", "bitmap"),
        ("coo", "values", "rows"),
    ]:
        # No assertions here, but code coverage should be "good enough"
        d = A.ss.export(format, raw=True)
        d[key1] = d[key2]
        Matrix.ss.import_any(take_ownership=True, **d)

    with pytest.raises(ValueError, match="Invalid format"):
        A.ss.export(format="bad_format")


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
@pytest.mark.parametrize("methods", [("export", "import"), ("unpack", "pack")])
def test_ss_import_export_auto(A, do_iso, methods):
    if do_iso:
        A(A.S) << 1
    A_orig = A.dup()
    out_method, in_method = methods
    for format in [
        "csr",
        "csc",
        "hypercsr",
        "hypercsc",
        "bitmapr",
        "bitmapc",
        "coo",
        "coor",
        "cooc",
    ]:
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
            A2 = A.dup() if give_ownership or out_method == "unpack" else A
            if out_method == "export":
                d = A2.ss.export(format, sort=sort, raw=raw, give_ownership=give_ownership)
            else:
                d = A2.ss.unpack(format, sort=sort, raw=raw)
            if in_method == "import":

                def import_func(x, import_name, **kwargs):
                    return getattr(Matrix.ss, f"import_{import_name}")(**kwargs)

            else:

                def import_func(x, import_name, **kwargs):
                    getattr(x.ss, f"pack_{import_name}")(**kwargs)
                    return x

            d["format"] = import_format
            other = import_func(A2, import_name, take_ownership=take_ownership, **d)
            if format == "bitmapc" and raw and import_format is None and import_name == "any":
                # It's 1d, so we can't tell we're column-oriented w/o format keyword
                assert other.isequal(A_orig.T)
            else:
                assert other.isequal(A_orig)
            assert other.ss.is_iso is do_iso
            d["format"] = "bad_format"
            with pytest.raises(ValueError, match="Invalid format"):
                import_func(A2, import_name, **d)
    assert A.isequal(A_orig)
    assert A.ss.is_iso is do_iso
    assert A_orig.ss.is_iso is do_iso

    C = Matrix.from_coo([0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1], [1, 2, 3, 4, 5, 6])
    if do_iso:
        C(C.S) << 1
    C_orig = C.dup()
    for format in ["fullr", "fullc"]:
        for raw, import_format, give_ownership, take_ownership, import_name in itertools.product(
            [False, True],
            [format, None],
            [False, True],
            [False, True],
            ["any", format],
        ):
            assert C.shape == (C.nrows, C.ncols)
            C2 = C.dup() if give_ownership or out_method == "unpack" else C
            if out_method == "export":
                d = C2.ss.export(format, raw=raw, give_ownership=give_ownership)
            else:
                d = C2.ss.unpack(format, raw=raw)
            if in_method == "import":

                def import_func2(x, import_name, **kwargs):
                    return getattr(Matrix.ss, f"import_{import_name}")(**kwargs)

            else:

                def import_func2(x, import_name, **kwargs):
                    getattr(x.ss, f"pack_{import_name}")(**kwargs)
                    return x

            d["format"] = import_format
            other = import_func2(C2, import_name, take_ownership=take_ownership, **d)
            if format == "fullc" and raw and import_format is None and import_name == "any":
                # It's 1d, so we can't tell we're column-oriented w/o format keyword
                if do_iso:
                    values = [1, 1, 1, 1, 1, 1]
                else:
                    values = [1, 3, 5, 2, 4, 6]
                assert other.isequal(
                    Matrix.from_coo([0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1], values)
                )
            else:
                assert other.isequal(C_orig)
            assert other.ss.is_iso is do_iso
            d["format"] = "bad_format"
            with pytest.raises(ValueError, match="Invalid format"):
                import_func(C2, import_name, **d)
    assert C.isequal(C_orig)
    assert C.ss.is_iso is do_iso
    assert C_orig.ss.is_iso is do_iso


def test_no_bool_or_eq(A):
    with pytest.raises(TypeError, match="not defined"):
        bool(A)
    # with pytest.raises(TypeError, match="not defined"):
    assert (A == A) is not None
    with pytest.raises(TypeError, match="not defined"):
        bool(A.S)
    with pytest.raises(TypeError, match="not defined"):
        assert A.S == A.S
    expr = A.ewise_mult(A)
    with pytest.raises(TypeError, match="not defined"):
        bool(expr)
    with pytest.raises(TypeError, match="not enabled"):
        assert expr == expr
    assigner = A[1, 2]()
    with pytest.raises(TypeError, match="not defined"):
        bool(assigner)
    with pytest.raises(TypeError, match="not defined"):
        assert assigner == assigner
    updater = A()
    with pytest.raises(TypeError, match="not defined"):
        bool(updater)
    with pytest.raises(TypeError, match="not defined"):
        assert updater == updater


@autocompute
def test_bool_eq_on_scalar_expressions(A):
    expr = A.reduce_scalar()
    assert expr == 47
    assert bool(expr)
    assert int(expr) == 47
    assert float(expr) == 47.0
    assert range(expr) == range(47)

    expr = A[0, 1]
    assert expr == 2
    assert bool(expr)
    assert int(expr) == 2
    assert float(expr) == 2.0
    assert range(expr) == range(2)

    expr = A[0, [1, 1]]
    # with pytest.raises(TypeError, match="not defined"):
    assert (expr == expr) is not None  # Now okay
    with pytest.raises(TypeError, match="not defined"):
        bool(expr)
    with pytest.raises(TypeError):
        int(expr)
    with pytest.raises(TypeError):
        float(expr)
    with pytest.raises(TypeError):
        range(expr)


def test_bool_eq_on_scalar_expressions_no_auto(A):
    expr = A.reduce_scalar()
    with pytest.raises(TypeError, match="autocompute"):
        assert expr == 47
    with pytest.raises(TypeError, match="autocompute"):
        bool(expr)
    with pytest.raises(TypeError, match="autocompute"):
        int(expr)


def test_contains(A):
    assert (0, 1) in A
    assert (1, 0) in A.T

    assert (0, 1) not in A.T
    assert (1, 0) not in A

    with pytest.raises(TypeError):
        assert 1 in A
    with pytest.raises(TypeError):
        assert (1,) in A.T
    with pytest.raises(TypeError, match="Invalid index"):
        assert (1, [1, 2]) in A


def test_iter(A):
    assert set(A) == set(
        zip(
            [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
            [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
            strict=True,
        )
    )
    assert set(A.T) == set(
        zip(
            [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
            [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
            strict=True,
        )
    )


def test_wait(A):
    A2 = A.dup()
    A2.wait()
    assert A2.isequal(A)
    A2.wait("materialize")
    A2.wait("complete")
    with pytest.raises(ValueError, match="`how` argument must be"):
        A2.wait("badmode")


def test_pickle(A):
    s = pickle.dumps(A)
    A2 = pickle.loads(s)
    assert A.isequal(A2, check_dtype=True)
    assert A.name == A2.name


def test_weakref(A):
    d = weakref.WeakValueDictionary()
    d["A"] = A
    assert d["A"] is A
    AT = A.T
    d["A.T"] = AT
    assert d["A.T"] is AT
    expr = A.mxm(A)
    d["expr"] = expr
    assert d["expr"] is expr


def test_not_to_array(A):
    with pytest.raises(TypeError, match="Matrix can't be directly converted to a numpy array"):
        np.array(A)
    with pytest.raises(
        TypeError, match="TransposedMatrix can't be directly converted to a numpy array"
    ):
        np.array(A.T)


@pytest.mark.parametrize(
    "params",
    [
        (0, [], []),
        (1, [0, 4], [2, 7]),
        (3, [0, 1, 2], [3, 8, 1]),
        (10, [], []),
        (-1, [2], [3]),
        (-3, [0, 2, 3], [3, 1, 7]),
        (-10, [], []),
    ],
)
@autocompute
def test_diag(A, params):
    k, indices, values = params
    expected = Vector.from_coo(indices, values, dtype=A.dtype, size=max(0, A.nrows - abs(k)))
    v = A.diag(k)
    assert expected.isequal(v)
    v = A.T.diag(-k)
    assert expected.isequal(v)
    if suitesparse:
        v = gb.ss.diag(A, k=k)
        assert expected.isequal(v)
        v[:] = 0
        v.ss.build_diag(A, k=k)
        assert expected.isequal(v)
        v = gb.ss.diag(A.T, k=-k)
        assert expected.isequal(v)
        v[:] = 0
        v.ss.build_diag(A.T, -k)
        assert expected.isequal(v)


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT64", "FP32", "FP64"])
def test_apply_diagindex(dtype):
    A = Matrix.from_coo([0, 1, 2], [1, 0, 5], 1, dtype=dtype, ncols=7)
    result = A.apply(indexunary.diagindex, right=1).new()
    expected = Matrix.from_coo([0, 1, 2], [1, 0, 5], [0, -2, 2], ncols=7)
    assert result.isequal(expected, check_dtype=True)


@pytest.mark.parametrize("shape", [(5, 2), (2, 5)])
def test_diag_not_square(shape):
    values = np.arange(10).reshape(shape)
    A = Matrix.from_dense(values)
    for k in range(-shape[0], shape[1] + 1):
        expected = np.diagonal(values, k) if -shape[0] < k < shape[1] else []
        assert A.diag(k).to_dense(dtype=int).tolist() == list(expected)


def test_normalize_chunks():
    from graphblas.core.utils import normalize_chunks

    shape = (20, 20)
    assert normalize_chunks(10, shape) == [[10, 10], [10, 10]]
    assert normalize_chunks(15.0, shape) == [[15, 5], [15, 5]]
    assert normalize_chunks(((10, 10), [10, 10]), shape) == [[10, 10], [10, 10]]
    assert normalize_chunks((15, [10, 10.0]), shape) == [[15, 5], [10, 10]]
    assert normalize_chunks((None, np.array([10, 10])), shape) == [[20], [10, 10]]
    assert normalize_chunks([[5, None], (None, 6)], shape) == [[5, 15], [14, 6]]
    assert normalize_chunks(np.array([10, 10]), shape) == [[10, 10], [10, 10]]
    assert normalize_chunks(10, (0, 20)) == [[0], [10, 10]]

    with pytest.raises(TypeError, match="chunks argument must be a list"):
        normalize_chunks(None, shape)
    with pytest.raises(TypeError, match="None value in chunks"):
        normalize_chunks([[5, 5, None, None], 10], shape)
    with pytest.raises(TypeError, match="expected int or None, but got"):
        normalize_chunks([[15.5, 4.5], 10], shape)
    with pytest.raises(TypeError, match="Chunks for a dimension must be"):
        normalize_chunks([10, 10.5], shape)
    with pytest.raises(TypeError, match="must be integer dtype; got float64"):
        normalize_chunks([10, np.array([1.5, 2.5])], shape)
    with pytest.raises(TypeError, match="numpy array for chunks must be 1-dimension"):
        normalize_chunks([10, np.array([[1, 2], [3, 4]])], shape)

    with pytest.raises(ValueError, match="hunks argument must be of length 2"):
        normalize_chunks([10], shape)
    with pytest.raises(ValueError, match="Chunksize must be greater than 0"):
        normalize_chunks(-10, shape)
    with pytest.raises(ValueError, match="Chunksize must be greater than 0"):
        normalize_chunks(0, shape)
    with pytest.raises(ValueError, match="Chunksize must be greater than 0"):
        normalize_chunks([-10, -10], shape)
    with pytest.raises(ValueError, match="Chunksize must be greater than 0"):
        normalize_chunks([[-10, 30], [-10, 30]], shape)
    with pytest.raises(ValueError, match="chunks argument must be of length 2"):
        normalize_chunks([5, 5, 5], shape)
    with pytest.raises(ValueError, match="Chunks are too large"):
        normalize_chunks([[30, None], 10], shape)
    with pytest.raises(ValueError, match="Chunksize must be greater than 0"):
        normalize_chunks([10, np.array([-1, 2])], shape)


@pytest.mark.skipif("not suitesparse")
def test_ss_split(A):
    results = A.ss.split([4, 3])
    for results in [A.ss.split([4, 3]), A.ss.split([[4, None], 3], name="split")]:
        row_boundaries = [0, 4, 7]
        col_boundaries = [0, 3, 6, 7]
        for i, (i1, i2) in enumerate(itertools.pairwise(row_boundaries)):
            for j, (j1, j2) in enumerate(itertools.pairwise(col_boundaries)):
                expected = A[i1:i2, j1:j2].new()
                assert expected.isequal(results[i][j])
    with pytest.raises(DimensionMismatch):
        A.ss.split([[5, 5], 3])


@pytest.mark.skipif("not suitesparse")
def test_ss_concat(A, v):
    B1 = gb.ss.concat([[A, A]], dtype=float)
    assert B1.dtype == "FP64"
    expected = Matrix(A.dtype, nrows=A.nrows, ncols=2 * A.ncols)
    expected[:, : A.ncols] = A
    expected[:, A.ncols :] = A
    assert B1.isequal(expected)

    B2 = Matrix(A.dtype, nrows=2 * A.nrows, ncols=A.ncols)
    B2.ss.concat([[A], [A]])
    expected = Matrix(A.dtype, nrows=2 * A.nrows, ncols=A.ncols)
    expected[: A.nrows, :] = A
    expected[A.nrows :, :] = A
    assert B2.isequal(expected)

    tiles = A.ss.split([4, 3])
    A2 = gb.ss.concat(tiles)
    assert A2.isequal(A)

    with pytest.raises(TypeError, match="tiles argument must be list or tuple"):
        gb.ss.concat(1)
    # with pytest.raises(TypeError, match="Each tile must be a Matrix"):
    assert gb.ss.concat([[A.T]]).isequal(A.T)
    with pytest.raises(TypeError, match="tiles must be lists or tuples"):
        gb.ss.concat([A])

    with pytest.raises(ValueError, match="tiles argument must not be empty"):
        gb.ss.concat([])
    with pytest.raises(ValueError, match="tiles must not be empty"):
        gb.ss.concat([[]])
    with pytest.raises(ValueError, match="tiles must all be the same length"):
        gb.ss.concat([[A], [A, A]])

    # Treat vectors like Nx1 matrices
    B3 = gb.ss.concat([[v, v]])
    expected = Matrix(v.dtype, nrows=v.size, ncols=2)
    expected[:, 0] = v
    expected[:, 1] = v
    assert B3.isequal(expected)

    B4 = gb.ss.concat([[v], [v]])
    expected = Matrix(v.dtype, nrows=2 * v.size, ncols=1)
    expected[: v.size, 0] = v
    expected[v.size :, 0] = v
    assert B4.isequal(expected)

    B5 = gb.ss.concat([[A, v]])
    expected = Matrix(v.dtype, nrows=v.size, ncols=A.ncols + 1)
    expected[:, : A.ncols] = A
    expected[:, A.ncols] = v
    assert B5.isequal(expected)

    with pytest.raises(TypeError):
        gb.ss.concat([v, [v]])
    with pytest.raises(TypeError):
        gb.ss.concat([[v], v])


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("control", ["auto", "bitmap", "sparse"])
@pytest.mark.parametrize("order", ["by_row", "by_col"])
def test_ss_concat_into_used_matrix(control, order):
    """The old entries are gone, and the settings stay.

    SuiteSparse kept old entries of a bitmap or full Matrix, or wrote past the end of its values.
    """
    used = [
        Matrix.from_dense(np.arange(16.0).reshape(4, 4)),
        Matrix.from_scalar(2.0, 4, 4),
        Matrix.from_coo([0, 3], [3, 0], [7.0, 8.0]),
        Matrix.from_coo([0, 3], [3, 0], 7.0),
    ]
    tiles = [
        Matrix.from_dense(np.arange(8.0).reshape(2, 4)),
        Matrix.from_scalar(3.0, 2, 4),
        Matrix.from_coo([0, 1], [1, 2], [5.0, 6.0], ncols=4),
        Matrix.from_coo([0, 1], [1, 2], 5.0, ncols=4),
    ]
    for old, tile in itertools.product(used, tiles):
        C = old.dup(name="C")
        C.ss.config.update({"format": order, "sparsity_control": control, "bitmap_switch": 0.5})
        settings = {key: val for key, val in C.ss.config.items() if key != "sparsity_status"}
        C.ss.concat([[tile], [tile]], nthreads=1)
        assert C.isequal(gb.ss.concat([[tile], [tile]]), check_dtype=True)
        assert settings.items() <= dict(C.ss.config).items()
        assert C.name == "C"


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("control", ["bitmap", "sparse", "hypersparse"])
def test_ss_concat_own_tile_and_errors(A, control):
    """A Matrix may be a tile of itself, and stays as it was if the call raises."""
    A.ss.config["sparsity_control"] = control
    expected = A.dup()
    A.ss.concat([[A]])
    assert A.isequal(expected)
    A.ss.concat([[A.T]])
    assert A.isequal(expected.T)
    udt = Matrix(np.dtype([("x", np.int32)]), *A.shape)
    for error, tiles, opts in [
        (DimensionMismatch, [[A], [A]], {}),
        (DomainMismatch, [[udt]], {}),
        (ValueError, [[A]], {"bad_opt": True}),
    ]:
        with pytest.raises(error):
            A.ss.concat(tiles, **opts)
        assert A.isequal(expected.T)


@pytest.mark.skipif("not suitesparse")
def test_ss_nbytes(A):
    assert A.ss.nbytes > 0


@autocompute
def test_auto(A, v):
    from graphblas.core.infix import MatrixEwiseMultExpr

    expected = binary.land[bool](A & A).new()
    B = A.dup(dtype=bool)
    for expr in [(B & B), binary.land[bool](A & A)]:
        assert expr.dtype == expected.dtype
        assert expr.nrows == expected.nrows
        assert expr.ncols == expected.ncols
        assert expr.shape == expected.shape
        assert expr.nvals == expected.nvals
        assert expr.isclose(expected)
        assert expected.isclose(expr)
        assert expr.isequal(expected)
        assert expected.isequal(expr)
        assert expr.mxv(v).isequal(expected.mxv(v))
        assert expected.T.mxv(v).isequal(expr.T.mxv(v))
        for method in [
            # "ewise_add",
            # "ewise_mult",
            # "mxm",
            # "__matmul__",
            "__and__",
            "__or__",
            # "kronecker",
            "__rand__",
            "__ror__",
        ]:
            # print(type(expr).__name__, method)
            val1 = getattr(expected, method)(expected).new()
            if method in {"__or__", "__ror__"} and type(expr) is MatrixEwiseMultExpr:
                # Doing e.g. `plus(A & B | C)` isn't allowed; make user be explicit
                with pytest.raises(TypeError):
                    val2 = getattr(expected, method)(expr)
                with pytest.raises(TypeError):
                    val3 = getattr(expr, method)(expected)
                with pytest.raises(TypeError):
                    val4 = getattr(expr, method)(expr)
            else:
                val2 = getattr(expected, method)(expr)
                assert val1.isequal(val2)
                val3 = getattr(expr, method)(expected)
                assert val1.isequal(val3)
                val4 = getattr(expr, method)(expr)
                assert val1.isequal(val4)
        for method in ["reduce_rowwise", "reduce_columnwise", "reduce_scalar"]:
            s1 = getattr(expected, method)(monoid.lor).new()
            s2 = getattr(expr, method)(monoid.lor)
            assert s1.isequal(s2.new())
            assert s1.isequal(s2)

    expected = binary.times(A & A).new()
    for expr in [binary.times(A & A)]:
        assert expr.dtype == expected.dtype
        assert expr.nrows == expected.nrows
        assert expr.ncols == expected.ncols
        assert expr.shape == expected.shape
        assert expr.nvals == expected.nvals
        assert expr.isclose(expected)
        assert expected.isclose(expr)
        assert expr.isequal(expected)
        assert expected.isequal(expr)
        assert expr.mxv(v).isequal(expected.mxv(v))
        assert expected.T.mxv(v).isequal(expr.T.mxv(v))
        for method in [
            "ewise_add",
            "ewise_mult",
            "mxm",
            # "__matmul__",
            # "__and__",
            # "__or__",
            "kronecker",
        ]:
            val1 = getattr(expected, method)(expected).new()
            val2 = getattr(expected, method)(expr)
            val3 = getattr(expr, method)(expected)
            val4 = getattr(expr, method)(expr)
            assert val1.isequal(val2)
            assert val1.isequal(val3)
            assert val1.isequal(val4)
        for method in ["reduce_rowwise", "reduce_columnwise", "reduce_scalar"]:
            s1 = getattr(expected, method)().new()
            s2 = getattr(expr, method)()
            assert s1.isequal(s2.new())
            assert s1.isequal(s2)

    expected = semiring.plus_times(A @ v).new()
    for expr in [(A @ v), (v @ A.T), semiring.plus_times(A @ v)]:
        assert expr.vxm(A).isequal(expected.vxm(A))
        assert expr.vxm(A).new(mask=expr.S).isequal(expected.vxm(A).new(mask=expected.S))
        assert expr.vxm(A).new(mask=expr.V).isequal(expected.vxm(A).new(mask=expected.V))


@autocompute
def test_auto_assign(A):
    expected = A.dup()
    B = A[1:4, 1:4].new(dtype=bool)
    expr = B & B
    expected[:3, :3] = expr.new()
    A[:3, :3] = expr
    assert expected.isequal(A)
    v = A[2:5, 5].new(dtype=bool)
    expr = v & v
    A[:3, 4] << expr
    expected[:3, 4] << expr.new()
    assert expected.isequal(A)
    C = A[1:4, 1:4].new()
    A[:3, :3] = A[1:4, 1:4]
    assert A[:3, :3].isequal(C)


@autocompute
def test_expr_is_like_matrix(A):
    B = A.dup(dtype=bool)
    attrs = {attr for attr, val in inspect.getmembers(B)}
    expr_attrs = {attr for attr, val in inspect.getmembers(binary.times(B & B))}
    infix_attrs = {attr for attr, val in inspect.getmembers(B & B)}
    transposed_attrs = {attr for attr, val in inspect.getmembers(B.T)}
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
        "_from_csx",
        "_from_obj",
        "_name_counter",
        "_parent",
        "_prep_for_assign",
        "_prep_for_extract",
        "_to_csx",
        "_update",
        "build",
        "clear",
        "from_coo",
        "from_csc",
        "from_csr",
        "from_dcsc",
        "from_dcsr",
        "from_dense",
        "from_dicts",
        "from_edgelist",
        "from_scalar",
        "resize",
        "setdiag",
        "update",
    }
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union", "_mxm", "_mxv"}
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Matrix.  You may need to "
        "add an entry to `matrix` or `matrix_vector` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    assert attrs - infix_attrs - ignore == expected
    # TransposedMatrix is used differently than other expressions,
    # so maybe it shouldn't support everything.
    if suitesparse:
        expected.add("ss")
    assert attrs - transposed_attrs - ignore == (expected | {"_as_vector", "S", "V"}) - {
        "_prep_for_extract",
        "_extract_element",
    }
    # Make sure signatures actually match
    skip = {"__init__", "__repr__", "_repr_html_"}
    for expr in [binary.times(B & B), B & B, B.T]:
        print(type(expr).__name__)
        for attr, val in inspect.getmembers(expr):
            if attr in skip or not isinstance(val, types.MethodType) or not hasattr(B, attr):
                continue
            val2 = getattr(B, attr)
            assert inspect.signature(val) == inspect.signature(val2), attr
            assert val.__doc__ == val2.__doc__


@autocompute
def test_index_expr_is_like_matrix(A):
    B = A.dup(dtype=bool)
    attrs = {attr for attr, val in inspect.getmembers(B)}
    expr_attrs = {attr for attr, val in inspect.getmembers(B[[0, 1], [0, 1]])}
    # Should we make any of these raise informative errors?
    expected = {
        "__del__",
        "__delitem__",
        "__getattr__",
        "__setitem__",
        "_assign_element",
        "_delete_element",
        "_deserialize",
        "_extract_element",
        "_from_csx",
        "_from_obj",
        "_name_counter",
        "_parent",
        "_prep_for_assign",
        "_prep_for_extract",
        "_to_csx",
        "_update",
        "build",
        "clear",
        "from_coo",
        "from_csc",
        "from_csr",
        "from_dcsc",
        "from_dcsr",
        "from_dense",
        "from_dicts",
        "from_edgelist",
        "from_scalar",
        "resize",
        "setdiag",
    }
    ignore = {"__sizeof__", "_ewise_add", "_ewise_mult", "_ewise_union", "_mxm", "_mxv"}
    assert attrs - expr_attrs - ignore == expected, (
        "If you see this message, you probably added a method to Matrix.  You may need to "
        "add an entry to `matrix` or `matrix_vector` set in `graphblas.core.automethods` "
        "and then run `python -m graphblas.core.automethods`.  If you're messing with infix "
        "methods, then you may need to run `python -m graphblas.core.infixmethods`."
    )
    # Make sure signatures actually match. `update` has different docstring.
    skip = {"__call__", "__init__", "__repr__", "_repr_html_", "update"}
    for attr, val in inspect.getmembers(B[[0, 1], [0, 1]]):
        if attr in skip or not isinstance(val, types.MethodType) or not hasattr(B, attr):
            continue
        val2 = getattr(B, attr)
        assert inspect.signature(val) == inspect.signature(val2), attr
        assert val.__doc__ == val2.__doc__


@autocompute
def test_dup_expr(A):
    result = (A + A).dup()
    assert result.isequal(2 * A)
    result = (A + A).dup(clear=True)
    assert result.isequal(A.dup(clear=True), check_dtype=True)
    result = (A + A).dup(float, clear=True)
    assert result.isequal(A.dup(float, clear=True), check_dtype=True)
    result = (A * A).dup(mask=A.V)
    assert result.isequal((A**2).new(mask=A.V))
    result = A[:, :].dup()
    assert result.isequal(A)
    result = A[:, :].dup(clear=True)
    assert result.isequal(A.dup(clear=True), check_dtype=True)
    result = A[:, :].dup(float, clear=True)
    assert result.isequal(A.dup(float, clear=True), check_dtype=True)
    B = A.dup(bool)
    result = (B | B).dup()
    assert result.isequal(B)
    result = (B | B).dup(clear=True)
    assert result.isequal(B.dup(clear=True))


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize(
    "fmt", ["csr", "csc", "hypercsr", "hypercsc", "bitmapr", "bitmapc", "fullr", "fullc"]
)
@pytest.mark.parametrize("order", ["rowwise", "columnwise"])
def test_ss_flatten_size(fmt, order):
    # SuiteSparse holds a Vector by column. Regression: flattening a Matrix held by row
    # gave a Vector whose .size was 1, though isequal and to_coo looked right.
    A = Matrix.from_coo([0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2], [1, 2, 3, 4, 5, 6])
    B = Matrix.ss.import_any(**A.ss.export(format=fmt))
    v = B.ss.flatten(order=order)
    expected = A.to_dense().ravel(order="C" if order == "rowwise" else "F").tolist()
    assert v.size == 6
    assert [v.get(i) for i in range(6)] == expected
    assert v.dup().size == 6


@pytest.mark.skipif("not suitesparse")
def test_ss_flatten(A):
    data = [
        [3, 0, 3, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 2, 3, 1, 5, 3, 7, 8, 3, 1, 7, 4],
    ]
    # row-wise
    indices = [row * A.ncols + col for row, col in zip(data[0], data[1], strict=True)]
    expected = Vector.from_coo(indices, data[2], size=A.nrows * A.ncols)
    for fmt in ["csr", "hypercsr", "bitmapr"]:
        B = Matrix.ss.import_any(**A.ss.export(format=fmt))
        v = B.ss.flatten()
        assert v.isequal(expected)
        C = v.ss.reshape(*B.shape)
        assert C.isequal(B)
    B(mask=~B.S)[:, :] = 10
    expected(mask=~expected.S)[:] = 10
    B = Matrix.ss.import_fullr(**B.ss.export(format="fullr"))
    v = B.ss.flatten()
    assert v.isequal(expected)
    C = v.ss.reshape(*B.shape)
    assert C.isequal(B)
    C = v.ss.reshape(B.shape)
    assert C.isequal(B)

    # column-wise
    indices = [col * A.nrows + row for row, col in zip(data[0], data[1], strict=True)]
    expected = Vector.from_coo(indices, data[2], size=A.nrows * A.ncols)
    for fmt in ["csc", "hypercsc", "bitmapc"]:
        B = Matrix.ss.import_any(**A.ss.export(format=fmt))
        v = B.ss.flatten(order="col")
        assert v.isequal(expected)
        C = v.ss.reshape(*B.shape, order="col")
        assert C.isequal(B)
    B(mask=~B.S)[:, :] = 10
    expected(mask=~expected.S)[:] = 10
    B = Matrix.ss.import_fullc(**B.ss.export(format="fullc"))
    v = B.ss.flatten(order="F")
    assert v.isequal(expected)
    C = v.ss.reshape(*B.shape, order="F")
    assert C.isequal(B)
    C = v.ss.reshape(B.shape, order="F")
    assert C.isequal(B)
    with pytest.raises(ValueError, match="Bad value for order"):
        A.ss.flatten(order="bad")
    with pytest.raises(ValueError, match="cannot reshape"):
        v.ss.reshape(100, 100)
    with pytest.raises(ValueError, match="Shape tuple must be of length 2"):
        v.ss.reshape((*A.shape, 1))


@pytest.mark.skipif("not suitesparse")
def test_ss_reshape(A):
    A.resize(8, 8)
    r, c, v = A.to_coo()
    idx = c + 8 * r
    expected = Matrix.from_coo(idx // 16, idx % 16, v, nrows=4, ncols=16)
    rv = A.ss.reshape(4, 16)
    assert rv.isequal(expected)
    rv = A.ss.reshape(4, -1, order="row")
    assert rv.isequal(expected)
    rv = A.ss.reshape((4, 16))
    assert rv.isequal(expected)
    rv = A.ss.reshape((-1, 16))
    assert rv.isequal(expected)
    assert rv.ss.reshape(8, 8, inplace=True) is None
    assert rv.isequal(A)
    with pytest.raises(ValueError, match="cannot reshape array"):
        A.ss.reshape(5, 5)
    with pytest.raises(ValueError, match="cannot reshape array"):
        A.ss.reshape(4)
    with pytest.raises(ValueError, match="cannot reshape array"):
        A.ss.reshape((4,))
    with pytest.raises(ValueError, match="cannot reshape array"):
        A.ss.reshape((4, 5))
    with pytest.raises(ValueError, match="Shape tuple must be of length 2"):
        A.ss.reshape((4, 4, 4))
    with pytest.raises(ValueError, match="Bad value for order"):
        A.ss.reshape(4, 16, order="bad_order")

    idx = r + 8 * c
    expected = Matrix.from_coo(idx % 4, idx // 4, v, nrows=4, ncols=16)
    rv = A.ss.reshape(4, 16, order="col")
    assert rv.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_reshape_past_2_31_positions():
    """A Matrix of 2**31 positions or more reshapes and flattens on every platform.

    numpy's sizes stop at 2**31 - 1 on 32-bit platforms such as WebAssembly, where working
    out the new shape with numpy raised ValueError.
    """
    # 2**31 positions, not 2**32: before 10.5.2, SuiteSparse fails reshapes where a dimension
    # crosses 2**32 (GraphBLAS issue 462), and 10.3.1 to 10.5.1 raise InvalidValue here.
    n = 2**16
    A = Matrix(int, n, n // 2)
    A[1, 2] = 3
    B = A.ss.reshape(2 * n, -1)
    assert B.shape == (2 * n, n // 4)
    assert B[2, 2].new() == 3  # position 1 * n // 2 + 2
    v = A.ss.flatten()
    assert v.size == n * n // 2
    assert v[n // 2 + 2].new() == 3
    assert v.ss.reshape(n, n // 2).isequal(A)
    assert A.ss.reshape((n // 2, n), inplace=True) is None
    assert A.shape == (n // 2, n)
    with pytest.raises(ValueError, match="cannot reshape array"):
        A.ss.reshape(n, n)


@pytest.mark.skipif("not suitesparse")
def test_ss_reshape_shape_in_python_ints_as_numpy_gives_it(monkeypatch):
    """Where numpy cannot hold a Matrix's size, the new shape and the errors are numpy's anyway."""
    from graphblas.core.ss import matrix as ss_matrix

    cases = [
        *[(4, 16), (4, -1), (-1, 1), (-2, 32), (np.int64(4), 16), (64,)],
        *[((4, 16),), ((-1, 16),), ([4, 16],), (np.array([4, 16]),), ((4, 4, 4),)],
        *[(5, 5), (4,), ((4,),), ((4, 5),), (-1, -1), (3, -1), (0, -1), (4.0, 16), ("4", 16)],
    ]

    def outcome(args):
        try:
            return ss_matrix._reshape_dims((8, 8), *args)
        except (TypeError, ValueError) as exc:
            return type(exc), str(exc)

    expected = [outcome(args) for args in cases]  # by numpy
    monkeypatch.setattr(ss_matrix, "_MAX_INTP", 0)  # as if numpy could not hold 64
    assert [outcome(args) for args in cases] == expected


def test_autocompute_argument_messages(A, v):
    with pytest.raises(TypeError, match="autocompute"):
        A.ewise_mult(A & A)
    with pytest.raises(TypeError, match="autocompute"):
        A.ewise_mult(binary.plus(A & A))
    with pytest.raises(TypeError, match="autocompute"):
        A.ewise_mult(A + A)
    with pytest.raises(TypeError, match="autocompute"):
        A.mxv(A @ v)


@autocompute
def test_infix_sugar(A):
    assert type(A + 1) is not Matrix
    assert binary.plus(A, 1).isequal(A + 1)
    assert binary.plus(A.T, 1).isequal(A.T + 1)
    assert binary.plus(1, A).isequal(1 + A)
    assert binary.minus(A, 1).isequal(A - 1)
    assert binary.minus(1, A).isequal(1 - A)
    assert binary.times(A, 2).isequal(A * 2)
    assert binary.times(2, A).isequal(2 * A)
    assert binary.truediv(A, 2).isequal(A / 2)
    assert binary.truediv(5, A).isequal(5 / A)
    if shouldhave(binary, "floordiv"):
        assert binary.floordiv(A, 2).isequal(A // 2)
        assert binary.floordiv(5, A).isequal(5 // A)
    if shouldhave(binary.numpy, "mod"):
        assert binary.numpy.mod(A, 2).isequal(A % 2)
        assert binary.numpy.mod(5, A).isequal(5 % A)
    assert binary.pow(A, 2).isequal(A**2)
    assert binary.pow(2, A).isequal(2**A)
    assert binary.pow(A, 2).isequal(pow(A, 2))
    assert unary.ainv(A).isequal(-A)
    assert unary.ainv(A.T).isequal(-A.T)
    B = A.dup(dtype=bool)
    assert unary.lnot(B).isequal(~B)
    assert unary.lnot(B.T).isequal(~B.T)
    with pytest.raises(TypeError):
        assert unary.lnot(A).isequal(~A)
    with pytest.raises(TypeError):
        assert unary.lnot(A.T).isequal(~A.T)
    assert binary.lxor(True, B).isequal(True ^ B)
    assert binary.lxor(B, True).isequal(B ^ True)
    with pytest.raises(TypeError):
        A ^ True
    with pytest.raises(TypeError):
        A ^ B
    with pytest.raises(TypeError):
        6 ^ B
    assert binary.lt(A, 4).isequal(A < 4)
    assert binary.le(A, 4).isequal(A <= 4)
    assert binary.gt(A, 4).isequal(A > 4)
    assert binary.ge(A, 4).isequal(A >= 4)
    assert binary.eq(A, 4).isequal(A == 4)
    assert binary.ne(A, 4).isequal(A != 4)
    if shouldhave(binary, "floordiv") and shouldhave(binary.numpy, "mod"):
        x, y = divmod(A, 3)
        assert binary.floordiv(A, 3).isequal(x)
        assert binary.numpy.mod(A, 3).isequal(y)
        assert binary.fmod(A, 3).isequal(y)
        assert A.isequal(binary.plus((3 * x) & y))
        x, y = divmod(-A, 3)
        assert binary.floordiv(-A, 3).isequal(x)
        assert binary.numpy.mod(-A, 3).isequal(y)
        # assert binary.fmod(-A, 3).isequal(y)  # The reason we use numpy.mod
        assert (-A).isequal(binary.plus((3 * x) & y))
        x, y = divmod(3, A)
        assert binary.floordiv(3, A).isequal(x)
        assert binary.numpy.mod(3, A).isequal(y)
        assert binary.fmod(3, A).isequal(y)
        assert binary.plus(binary.times(A & x) & y).isequal(3 * unary.one(A))
        x, y = divmod(-3, A)
        assert binary.floordiv(-3, A).isequal(x)
        assert binary.numpy.mod(-3, A).isequal(y)
        # assert binary.fmod(-3, A).isequal(y)  # The reason we use numpy.mod
        assert binary.plus(binary.times(A & x) & y).isequal(-3 * unary.one(A))

    assert binary.eq(A & A).isequal(A == A)
    assert binary.ne(A.T & A.T).isequal(A.T != A.T)
    assert binary.lt(A & A.T).isequal(A < A.T)
    assert binary.ge(A.T & A).isequal(A.T >= A)

    B = A.dup()
    B += 1
    assert type(B) is Matrix
    assert binary.plus(A, 1).isequal(B)
    B = A.dup()
    B -= 1
    assert type(B) is Matrix
    assert binary.minus(A, 1).isequal(B)
    B = A.dup()
    B *= 2
    assert type(B) is Matrix
    assert binary.times(A, 2).isequal(B)
    B = A.dup(dtype=float)
    B /= 2
    assert type(B) is Matrix
    assert binary.truediv(A, 2).isequal(B)
    if shouldhave(binary, "floordiv"):
        B = A.dup()
        B //= 2
        assert type(B) is Matrix
        assert binary.floordiv(A, 2).isequal(B)
    if shouldhave(binary.numpy, "mod"):
        B = A.dup()
        B %= 2
        assert type(B) is Matrix
        assert binary.numpy.mod(A, 2).isequal(B)
    B = A.dup()
    B **= 2
    assert type(B) is Matrix
    assert binary.pow(A, 2).isequal(B)
    B = A.dup(dtype=bool)
    B ^= True
    assert type(B) is Matrix
    assert B.isequal(~A.dup(dtype=bool))
    B = A.dup(dtype=bool)
    B ^= B
    assert type(B) is Matrix
    assert not B.reduce_scalar(agg.any).new()

    expr = binary.plus(A & A)
    assert unary.abs(expr).isequal(abs(expr))
    assert unary.ainv(expr).isequal(-expr)
    with pytest.raises(TypeError):
        assert unary.lnot(expr).isequal(~expr)
    with pytest.raises(TypeError):
        expr += 1
    with pytest.raises(TypeError):
        expr -= 1
    with pytest.raises(TypeError):
        expr *= 1
    with pytest.raises(TypeError):
        expr /= 1
    with pytest.raises(TypeError):
        expr //= 1
    with pytest.raises(TypeError):
        expr %= 1
    with pytest.raises(TypeError):
        expr **= 1
    with pytest.raises(TypeError):
        expr ^= 1


@pytest.mark.skipif("not suitesparse")
@pytest.mark.slow
def test_ss_random(A):
    R = A.ss.selectk("random", 1)
    counts = R.reduce_rowwise(agg.count).new()
    expected = Vector.from_coo(range(A.ncols), 1)
    assert counts.isequal(expected)

    R = A.ss.selectk("random", 1, order="col")
    counts = R.reduce_columnwise(agg.count).new()
    expected = Vector.from_coo(range(A.nrows), 1)
    assert counts.isequal(expected)

    R = A.ss.selectk("random", 2)
    counts = R.reduce_rowwise(agg.count).new()
    assert counts.reduce(monoid.min).new() == 1
    assert counts.reduce(monoid.max).new() == 2

    # test iso
    A(A.S) << 1
    R = A.ss.selectk("random", 1)
    counts = R.reduce_rowwise(agg.count).new()
    expected = Vector.from_coo(range(A.ncols), 1)
    assert counts.isequal(expected)

    with pytest.raises(ValueError, match="`how` argument must be one of:"):
        A.ss.selectk("bad", 1)
    with pytest.raises(ValueError, match="`how` argument must be one of:"):
        A.ss.selectk("bad", 1, order="col")
    with pytest.raises(ValueError, match="negative k is not allowed"):
        A.ss.selectk("random", -1, order="columnwise")


@pytest.mark.skipif("not suitesparse")
def test_ss_firstk(A):
    B = A.ss.selectk("first", 1)
    expected = Matrix.from_coo(
        [0, 1, 2, 3, 4, 5, 6],
        [1, 4, 5, 0, 5, 2, 2],
        [2, 8, 1, 3, 7, 1, 5],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("first", 2)
    expected = Matrix.from_coo(
        [3, 0, 3, 5, 6, 0, 6, 1, 2, 4, 1],
        [0, 1, 2, 2, 2, 3, 3, 4, 5, 5, 6],
        [3, 2, 3, 1, 5, 3, 7, 8, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("first", 3)
    assert B.isequal(A)

    B = A.ss.selectk("first", 1, order="col")
    expected = Matrix.from_coo(
        [3, 0, 3, 0, 1, 2, 1],
        [0, 1, 2, 3, 4, 5, 6],
        [3, 2, 3, 3, 8, 1, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("first", 2, order="col")
    expected = Matrix.from_coo(
        [3, 0, 3, 5, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 2, 3, 1, 3, 7, 8, 3, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("first", 3, order="col")
    assert B.isequal(A)


@pytest.mark.skipif("not suitesparse")
def test_ss_lastk(A):
    B = A.ss.selectk("last", 1)
    expected = Matrix.from_coo(
        [0, 3, 5, 6, 2, 4, 1],
        [3, 2, 2, 4, 5, 5, 6],
        [3, 3, 1, 3, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("last", 2)
    expected = Matrix.from_coo(
        [3, 0, 3, 5, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 2, 3, 1, 3, 7, 8, 3, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("last", 3)
    assert B.isequal(A)

    B = A.ss.selectk("last", 1, order="col")
    expected = Matrix.from_coo(
        [3, 0, 6, 6, 6, 4, 1],
        [0, 1, 2, 3, 4, 5, 6],
        [3, 2, 5, 7, 3, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("last", 2, order="col")
    expected = Matrix.from_coo(
        [3, 0, 5, 6, 0, 6, 1, 6, 2, 4, 1],
        [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 2, 1, 5, 3, 7, 8, 3, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    assert B.isequal(expected)

    B = A.ss.selectk("last", 3, order="col")
    assert B.isequal(A)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("do_iso", [False, True])
@pytest.mark.slow
def test_ss_compactify(A, do_iso):
    if do_iso:
        r, c, _v = A.to_coo()
        A = Matrix.from_coo(r, c, 1)
    rows = [0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 6]
    new_cols = [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 2]
    orig_cols = [1, 3, 4, 6, 5, 0, 2, 5, 2, 2, 3, 4]

    def check(A, expected, *args, **kwargs):
        B = A.ss.compactify(*args, **kwargs)
        assert B.isequal(expected)
        for n in reversed(range(4)):
            expected = expected[:, :n].new()
            B = A.ss.compactify(*args, n, **kwargs)
            assert B.isequal(expected)

    def reverse(A):
        return A[:, ::-1].new().ss.compactify("first", A.ncols)

    def check_reverse(A, expected, *args, **kwargs):
        B = A.ss.compactify(*args, reverse=True, **kwargs)
        C = reverse(expected)
        assert B.isequal(C)
        for n in reversed(range(4)):
            C = reverse(expected[:, :n].new())
            B = A.ss.compactify(*args, n, reverse=True, **kwargs)
            assert B.isequal(C)

    expected = Matrix.from_coo(
        rows,
        new_cols,
        1 if do_iso else [2, 3, 8, 4, 1, 3, 3, 7, 1, 5, 7, 3],
        nrows=A.nrows,
        ncols=3,
    )
    check(A, expected, "first")
    check_reverse(A, expected, "first")
    check(A, reverse(expected), "last")
    check_reverse(A, reverse(expected), "last")

    expected = Matrix.from_coo(
        rows,
        new_cols,
        orig_cols,
        nrows=A.nrows,
        ncols=3,
    )
    check(A, expected, "first", asindex=True)
    check_reverse(A, expected, "first", asindex=True)
    check(A, reverse(expected), "last", asindex=True)
    check_reverse(A, reverse(expected), "last", asindex=True)

    expected = Matrix.from_coo(
        rows,
        new_cols,
        1 if do_iso else [2, 3, 4, 8, 1, 3, 3, 7, 1, 3, 5, 7],
        nrows=A.nrows,
        ncols=3,
    )
    check(A, expected, "smallest")
    check_reverse(A, expected, "smallest")
    check(A, reverse(expected), "largest")
    check_reverse(A, reverse(expected), "largest")

    if not do_iso:
        expected = Matrix.from_coo(
            rows,
            new_cols,
            [1, 3, 6, 4, 5, 0, 2, 5, 2, 4, 2, 3],
            nrows=A.nrows,
            ncols=3,
        )
        check(A, expected, "smallest", asindex=True)
        check_reverse(A, expected, "smallest", asindex=True)
        expected = reverse(expected)
        expected[3, [0, 1]] = [0, 2]  # the values of row 3 are tied
        check(A, expected, "largest", asindex=True)
        check_reverse(A, expected, "largest", asindex=True)

    def compare(A, expected, isequal=True, **kwargs):
        for _ in range(1000):
            B = A.ss.compactify("random", **kwargs)
            if B.isequal(expected) == isequal:
                break
        else:
            raise AssertionError("random failed")

    with pytest.raises(AssertionError):
        compare(A, A[:, ::-1].new())

    for asindex in [False, True]:
        compare(A, A.ss.compactify("first", asindex=asindex), asindex=asindex)
        compare(A, A.ss.compactify("first", 3, asindex=asindex), k=3, asindex=asindex)
        compare(A, A.ss.compactify("first", 2, asindex=asindex), k=2, asindex=asindex)
        compare(
            A,
            A.ss.compactify("first", 2, asindex=asindex),
            k=2,
            asindex=asindex,
            isequal=do_iso,
        )
        compare(A, A.ss.compactify("first", 1, asindex=asindex), k=1, asindex=asindex)
        compare(
            A,
            A.ss.compactify("first", 1, asindex=asindex),
            k=1,
            asindex=asindex,
            isequal=do_iso,
        )
        compare(A, A.ss.compactify("last", 1, asindex=asindex), k=1, asindex=asindex)
        compare(A, A.ss.compactify("smallest", 1, asindex=asindex), k=1, asindex=asindex)
        compare(A, A.ss.compactify("largest", 1, asindex=asindex), k=1, asindex=asindex)
        compare(A, A.ss.compactify("first", 0, asindex=asindex), k=0, asindex=asindex)

    B = A.ss.compactify("first", k=1, order="col")
    expected = Matrix.from_coo(
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 6],
        1 if do_iso else [3, 2, 3, 3, 8, 1, 4],
    )
    assert B.isequal(expected)
    B = A.ss.compactify("last", k=1, asindex=True, order="col")
    expected = Matrix.from_coo(
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 6],
        [3, 0, 6, 6, 6, 4, 1],
    )
    assert B.isequal(expected)
    with pytest.raises(ValueError, match="`how` argument must be one of:"):
        A.ss.compactify("bad_how")


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("kind", ["record", "text", "date", "subarray"])
def test_ss_compactify_udt(kind):
    """UDT values are moved as the numbers they stand for are, and "asindex" gives UINT64."""
    n = np.arange(6)
    udt_values = {
        "record": np.array(
            [(x // 2, x) for x in n], np.dtype([("x", np.int64), ("y", np.float64)], align=True)
        ),
        "text": n.astype("U3"),
        "date": n.astype("datetime64[D]"),
        "subarray": np.stack([n, -n], axis=1),
    }[kind]
    dtype = np.dtype((np.int64, 2)) if kind == "subarray" else udt_values.dtype
    rows, cols, numbers = [0, 0, 0, 2, 2], [1, 2, 4, 0, 3], np.array([3, 1, 2, 5, 4])
    N = Matrix.from_coo(rows, cols, numbers)
    U = Matrix.from_coo(rows, cols, udt_values[numbers], dtype=dtype)
    hows = ["first", "last", "smallest", "largest"]
    if kind == "subarray":
        for how in hows[2:]:
            for func in [U.ss.compactify, U[0, :].new().ss.compactify, U[0, :].new().ss.selectk]:
                with pytest.raises(TypeError, match="need values with an order"):
                    func(how, 1)
        hows = hows[:2]
    for (X, Y), how, k, reverse, asindex in itertools.product(
        [(U, N), (U[0, :].new(), N[0, :].new())], hows, [None, 2], [False, True], [False, True]
    ):
        result = X.ss.compactify(how, k, reverse=reverse, asindex=asindex)
        assert result.dtype == ("UINT64" if asindex else X.dtype)
        *indices, values = Y.ss.compactify(how, k, reverse=reverse, asindex=asindex).to_coo()
        expected = [*indices, values if asindex else udt_values[values]]
        for a, b in zip(result.to_coo(), expected, strict=True):
            assert_array_equal(a, b)


@pytest.mark.skipif("not suitesparse")
def test_ss_compactify_ties():
    """Tied values are taken by index, smaller first, whatever the type and storage."""
    n = 100  # numpy and Numba sort short arrays with a stable sort
    cols = np.arange(n)
    numbers = cols * 7 % 3
    record = np.zeros(n, np.dtype([("x", np.int64), ("y", np.float64)], align=True))
    record["y"] = numbers
    with_nan = np.where(numbers == 2, np.nan, numbers)
    one = 1.0  # for an iso Matrix
    for values, keys in [
        (numbers, numbers),
        (with_nan, numbers),
        (record, numbers),
        (np.ones(n), np.ones(n)),
        (one, np.ones(n)),
    ]:
        A = Matrix.from_coo(
            np.repeat([0, 1], n),
            np.tile(cols, 2),
            values if values is one else np.tile(values, 2),
            dtype=values.dtype if values is record else None,
        )
        for how, k, reverse in itertools.product(
            ["smallest", "largest"], [1, 50, n], [False, True]
        ):
            expected = np.lexsort([cols, keys if how == "smallest" else -keys])[:k]
            if reverse:
                expected = expected[::-1]
            for order, B in [("rowwise", A), ("columnwise", A.T.new())]:
                result = B.ss.compactify(how, k, order, reverse=reverse, asindex=True)
                result = result.to_dense() if order == "rowwise" else result.to_dense().T
                assert_array_equal(result, [expected, expected])
            result = A[0, :].new().ss.compactify(how, k, reverse=reverse, asindex=True)
            assert_array_equal(result.to_dense(), expected)


def test_ndim(A):
    assert A.ndim == 2
    assert A.ewise_mult(A).ndim == 2
    assert (A & A).ndim == 2
    assert (A @ A).ndim == 2


def test_sizeof(A):
    if suitesparse and not pypy:
        assert sys.getsizeof(A) > A.nvals * 16
    else:
        with pytest.raises(TypeError):
            sys.getsizeof(A)


def test_ewise_union():
    A1 = Matrix.from_coo([0], [0], [1], nrows=1, ncols=3)
    A2 = Matrix.from_coo([0], [1], [2], nrows=1, ncols=3)
    result = A1.ewise_union(A2, binary.plus, 10, 20).new()
    expected = Matrix.from_coo([0, 0], [0, 1], [21, 12], nrows=1, ncols=3)
    assert result.isequal(expected)

    # Test transposed
    A2transposed = A2.T.new()
    result = A1.ewise_union(A2transposed.T, binary.plus, 10, 20).new()
    assert result.isequal(expected)
    result = A1.T.ewise_union(A2transposed, binary.plus, 10, 20).new()
    assert result.isequal(expected.T.new())

    # Handle Scalars
    result = A1.ewise_union(A2, binary.plus, Scalar.from_value(10), Scalar.from_value(20)).new()
    assert result.isequal(expected)
    # Upcast if scalars are floats
    result = A1.ewise_union(A2, monoid.plus, 10.1, 20.2).new()
    expected = Matrix.from_coo([0, 0], [0, 1], [21.2, 12.1], nrows=1, ncols=3)
    assert result.isclose(expected)

    result = A1.ewise_union(A2, binary.minus, 0, 0).new()
    expected = Matrix.from_coo([0, 0], [0, 1], [1, -2], nrows=1, ncols=3)
    assert result.isequal(expected)
    result = (A1 - A2).new()
    assert result.isequal(expected)

    bad = Matrix(int, nrows=1, ncols=1)
    with pytest.raises(DimensionMismatch):
        A1.ewise_union(bad, binary.plus, 0, 0)
    with pytest.raises(TypeError, match="Literal scalars"):
        A1.ewise_union(A2, binary.plus, A2, 20)
    with pytest.raises(TypeError, match="Literal scalars"):
        A1.ewise_union(A2, binary.plus, 10, A2)


def test_delete_via_scalar(A):
    nvals = A.nvals
    del A[0, [1, 3]]
    assert A.nvals == nvals - 2
    assert A[0, :].new().nvals == 0
    del A[:, 0]
    assert A.nvals == nvals - 3
    assert A[:, 0].new().nvals == 0
    del A[:, :]
    assert A.nvals == 0


@pytest.mark.skipif("not suitesparse")
def test_ss_iteration(A):
    B = Matrix(int, 2, 2)
    assert not list(B.ss.iterkeys())
    assert not list(B.ss.itervalues())
    assert not list(B.ss.iteritems())
    rows, columns, values = A.to_coo()
    assert sorted(zip(rows, columns, strict=True)) == sorted(A.ss.iterkeys())
    assert sorted(values) == sorted(A.ss.itervalues())
    assert sorted(zip(rows, columns, values, strict=True)) == sorted(A.ss.iteritems())
    N = rows.size

    A = Matrix.ss.import_bitmapr(**A.ss.export("bitmapr"))
    assert A.ss.format == "bitmapr"
    assert len(list(A.ss.iterkeys(3))) == N - A[0, :3].new().nvals
    assert len(list(A.ss.iterkeys(-3))) == A[-1, -3:].new().nvals

    A = Matrix.ss.import_csr(**A.ss.export("csr"))
    assert A.ss.format == "csr"
    assert len(list(A.ss.iterkeys(3))) == N - 3
    assert len(list(A.ss.iterkeys(-3))) == 3
    assert not list(A.ss.itervalues(N))
    assert not list(A.ss.iteritems(N + 1))
    assert not list(A.ss.iterkeys(N + 2))
    assert len(list(A.ss.iterkeys(-N))) == N
    assert len(list(A.ss.itervalues(-N - 1))) == N
    assert next(A.ss.iterkeys()) in A
    assert next(A.ss.itervalues()) is not None
    assert next(A.ss.iteritems()) is not None


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("np_type", [[("x", np.int16), ("y", np.float32)], (np.uint32, (2,))])
def test_ss_iteration_udt(np_type):
    udt = dtypes.register_anonymous(np.dtype(np_type))
    values = np.array([(1, 2), (3, 4), (5, 6)], dtype=udt.np_type)
    x = Matrix.from_coo([0, 1, 2], [2, 0, 1], values, dtype=udt)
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


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.slow
def test_udt():
    record_dtype = np.dtype([("x", np.bool_), ("y", np.float64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "MatrixUDT")
    A = Matrix(udt, nrows=2, ncols=2)
    a = np.zeros(1, dtype=record_dtype)
    A[0, 0] = a[0]
    expected = Matrix.from_coo([0], [0], a, nrows=2, ncols=2, dtype=udt)
    assert A.isequal(expected)
    A[0, 1] = (1, 2)
    expected = Matrix.from_coo(
        [0, 0], [0, 1], np.array([(0, 0), (1, 2)], dtype=record_dtype), nrows=2, ncols=2, dtype=udt
    )
    assert A.isequal(expected)
    A << 0
    zeros = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], 0, dtype=udt)
    assert A.isequal(zeros)
    A(A.S)[:, :] = 1
    ones = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 1, 1], dtype=udt)
    assert A.isequal(ones)
    A[:, :](A.S) << 0
    assert A.isequal(zeros)
    s = Scalar(udt)
    s.value = (1, 1)
    A(A.S)[:, :] = s
    assert A.isequal(ones)
    s.value = 0
    A[:, :](A.S) << s
    assert A.isequal(zeros)
    A[0, :] = 1
    A[[1], :] = 1
    assert A.isequal(ones)
    A[:, [0]] = s
    A[:, 1] = s
    A[0, 0] = s
    assert A.isequal(zeros)
    t = A.reduce_scalar(monoid.any, allow_empty=True).new()
    assert s == t
    t = A.reduce_scalar(monoid.any, allow_empty=False).new()
    assert s == t
    # A literal fills every field by type; an int does not fit the bool field, True does.
    A << binary.first(True, A)
    assert A.isequal(ones)
    A << binary.first(s, A)
    assert A.isequal(zeros)
    A << binary.second(A, True)
    assert A.isequal(ones)
    A << binary.second(A, s)
    assert A.isequal(zeros)
    assert A[0, 0].new() == s
    assert A[:, :].new().isequal(A)
    expected = Vector.from_coo([0, 1], s)
    assert A[0, :].new().isequal(expected)
    assert A.reduce_rowwise(monoid.any).new().isequal(expected)
    rows, cols, values = A.to_coo()
    assert A.isequal(Matrix.from_coo(rows, cols, values))
    assert A.isequal(Matrix.from_coo(rows, cols, values, dtype=A.dtype))
    if suitesparse:
        info = A.ss.export()
        result = A.ss.import_any(**info)
        assert result.isequal(A)
        info = A.ss.export("cooc")
        result = A.ss.import_any(**info)
        assert result.isequal(A)
    AB = unary.one(select.tril(A).new()).new()
    BA = select.tril(unary.one(A).new()).new()
    assert AB.isequal(BA)
    assert Matrix.from_csc(*A.to_csc()).isequal(A)

    # Just make sure these work
    for aggop in [agg.any_value, agg.count, agg.first, agg.last]:
        A.reduce_rowwise(aggop).new()
        A.reduce_columnwise(aggop).new()
        A.reduce_scalar(aggop).new()
    for aggop in [agg.first_index, agg.last_index]:
        A.reduce_rowwise(aggop).new()
        A.reduce_columnwise(aggop).new()
    if suitesparse:
        result = unary.ss.positioni(A).new()
        expected = Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1])
        assert result.isequal(expected)
    A.clear()
    A[[0, 1], 1] = [(2, 3), (4, 5)]
    expected = Matrix.from_coo([0, 1], [1, 1], [(2, 3), (4, 5)], dtype=udt)
    assert A.isequal(expected)
    A.clear()
    A[[0, 1], [1]] = [[(2, 3)], [(4, 5)]]
    assert A.isequal(expected)
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], [1]] = [[(2, 3), (4, 5)]]

    if suitesparse:
        AA = Matrix.ss.deserialize(A.ss.serialize())
        assert A.isequal(AA, check_dtype=True)
        AA = Matrix.ss.deserialize(A.ss.serialize(), dtype=A.dtype)
        assert A.isequal(AA, check_dtype=True)

    np_dtype = np.dtype("(3,)uint16")
    udt = dtypes.register_anonymous(np_dtype, "has_subdtype")
    A = Matrix(udt, nrows=2, ncols=2)
    A[:, :] = (1, 2, 3)
    rows, cols, values = A.to_coo()
    assert_array_equal(values, np.array([[1, 2, 3]] * 4))
    result = Matrix.from_coo(rows, cols, values)
    assert A.isequal(result)
    assert result.isequal(A)
    result = Matrix.from_coo(rows, cols, values, dtype=udt)
    assert result.isequal(A)
    if suitesparse:
        info = A.ss.export()
        result = A.ss.import_any(**info)
        assert result.isequal(A)
        info = A.ss.export("coor")
        result = A.ss.import_any(**info)
        assert result.isequal(A)
        # Without nrows and ncols, the shape comes from values of three dimensions,
        # which an iso export (one element) does not have.
        B = A.dup()
        B[0, 0] = (4, 5, 6)
        info = B.ss.export("fullr")
        assert info["values"].shape == (2, 2, 3)
        assert "nrows" not in info
        assert "ncols" not in info
        assert Matrix.ss.import_any(**info).isequal(B)
        info = A.ss.export("fullr")
        assert info["values"].shape == (1, 3)
        del info["nrows"], info["ncols"]
        with pytest.raises(ValueError, match="nrows and ncols must be provided"):
            Matrix.ss.import_any(**info)
    assert Matrix.from_csr(*A.to_csr()).isequal(A)
    A.clear()
    A[[0, 1], 1] = [(2, 3, 4), [5, 6, 7]]
    expected = Matrix.from_coo([0, 1], [1, 1], [[2, 3, 4], [5, 6, 7]], dtype=udt)
    assert A.isequal(expected)
    A[[0, 1], [1]] = [[[2, 3, 4]], [[5, 6, 7]]]
    if suitesparse:
        AA = Matrix.ss.deserialize(A.ss.serialize())
        assert A.isequal(AA, check_dtype=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], [1]] = [[[2, 3, 4], [5, 6, 7]]]
    with pytest.raises(ValueError, match="shape mismatch"):
        A[[0, 1], [1]] = [[2, 3, 4], [5, 6, 7]]
    A = Matrix(udt, nrows=2, ncols=3)
    with pytest.raises(ValueError, match="include dtype shape"):
        A[[0, 1], :] = [[2, 3, 4], [5, 6, 7]]


@pytest.mark.skipif("not suitesparse")
def test_ss_serialize_udt_with_a_long_name():
    # The numpy repr of these UDTs is too long to keep in a serialized blob.
    def assert_same(A, B):
        # Compared by the arrays, since isequal on a record UDT needs Numba.
        assert B.dtype == A.dtype
        for a, b in zip(A.to_coo(), B.to_coo(), strict=True):
            assert_array_equal(a, b)

    long_dtype = np.dtype([("x", np.bool_), ("z" * 1000, np.float64)], align=True)
    long_udt = dtypes.register_anonymous(long_dtype)
    A = Matrix(long_udt, nrows=2, ncols=3)
    A[0, 0] = 0
    A[1, 2] = (1, 5.6)
    assert_same(A, Matrix.ss.deserialize(A.ss.serialize(), dtype=long_udt))
    # An anonymous one needs dtype= (see test_vector.py's test_udt for the errors)
    with pytest.raises((SyntaxError, ValueError)):
        Matrix.ss.deserialize(A.ss.serialize())
    # A named one is found by its name
    named_long_dtype = np.dtype([("x", np.bool_), ("z" * 1000, np.float64)], align=False)
    named_long_udt = dtypes.register_new("LongMatrixUDT", named_long_dtype)
    A = Matrix(named_long_udt, nrows=2, ncols=3)
    A[0, 0] = 0
    A[1, 2] = (1, 5.6)
    assert_same(A, Matrix.ss.deserialize(A.ss.serialize()))


def test_reposition(A):
    rows, cols, values = A.to_coo()
    rows = rows.astype(int)
    cols = cols.astype(int)

    def get_expected(row_offset, col_offset, nrows, ncols, is_transposed):
        r = rows
        c = cols
        if is_transposed:
            r, c = c, r
        r = r + row_offset
        c = c + col_offset
        mask = (r >= 0) & (r < nrows) & (c >= 0) & (c < ncols)
        return Matrix.from_coo(r[mask], c[mask], values[mask], nrows=nrows, ncols=ncols)

    for row_offset in range(-A.nrows - 2, A.nrows + 3, 3):
        for col_offset in range(-A.ncols - 2, A.ncols + 3, 3):
            for M in [A, A.T]:
                result = M.reposition(row_offset, col_offset).new()
                expected = get_expected(row_offset, col_offset, M.nrows, M.ncols, M._is_transposed)
                assert result.isequal(expected)
                result = M.reposition(row_offset, col_offset, nrows=3, ncols=10).new()
                expected = get_expected(row_offset, col_offset, 3, 10, M._is_transposed)
                assert result.isequal(expected)
                result = M.reposition(row_offset, col_offset, nrows=10, ncols=3).new()
                expected = get_expected(row_offset, col_offset, 10, 3, M._is_transposed)
                assert result.isequal(expected)

    result = A.reposition(3, 1).new(mask=A.S)
    expected = Matrix.from_coo([3, 4, 6], [2, 5, 3], [2, 8, 3], nrows=A.nrows, ncols=A.ncols)
    assert result.isequal(expected)

    result(A.S, binary.plus) << A.reposition(3, 1)
    expected *= 2
    assert result.isequal(expected)

    result = A.T.reposition(-1, 1).new(mask=A.S)
    expected = Matrix.from_coo(
        [0, 1, 1, 3, 4, 5], [1, 4, 6, 2, 5, 2], [2, 3, 1, 8, 7, 4], nrows=A.ncols, ncols=A.nrows
    )
    assert result.isequal(expected)

    result(A.S, binary.plus) << A.T.reposition(-1, 1)
    expected *= 2
    assert result.isequal(expected)


def test_to_coo_sort():
    # How can we get a matrix to a jumbled state in SS so that export won't be sorted?
    N = 1000000
    rng = np.random.default_rng()
    r = np.unique(rng.integers(N, size=100))
    c = np.unique(rng.integers(N, size=100))
    r = r[: c.size].copy()  # make sure same length
    c = c[: r.size].copy()
    expected_rows = r.copy()
    rng.shuffle(r)
    rng.shuffle(c)
    A = Matrix.from_coo(r, c, r, nrows=N, ncols=N)
    rows, cols, _values = A.to_coo(sort=False)
    A = Matrix.from_coo(r, c, r, nrows=N, ncols=N)
    rows, cols, _values = A.to_coo(sort=True)
    assert_array_equal(rows, expected_rows)
    rows, cols, _values = A.T.to_coo(sort=True)
    assert_array_equal(cols, expected_rows)


@pytest.mark.skipif("not suitesparse")
def test_to_coo_sort_columnwise():
    """On suitesparse, a Matrix stored by column sorts by column, then by row."""
    A = Matrix.from_csc([0, 2, 3, 4], [0, 2, 1, 0], [1, 2, 3, 4], nrows=3)
    assert A.ss.orientation == "columnwise"
    rows, cols, values = A.to_coo()
    assert cols.tolist() == [0, 0, 1, 2]
    assert rows.tolist() == [0, 2, 1, 0]
    assert values.tolist() == [1, 2, 3, 4]
    assert A.to_edgelist()[0].tolist() == [[0, 0], [2, 0], [1, 1], [0, 2]]


def test_to_coo_subset(A):
    rows, cols, vals = A.to_coo()
    for do_rows, do_cols, do_vals in itertools.product([True, False], [True, False], [True, False]):
        r, c, v = A.to_coo(rows=do_rows, columns=do_cols, values=do_vals)
        if do_rows:
            assert_array_equal(r, rows)
        else:
            assert r is None
        if do_cols:
            assert_array_equal(c, cols)
        else:
            assert c is None
        if do_vals:
            assert_array_equal(v, vals)
            assert v.dtype == np.int64
        else:
            assert v is None
    r, c, v = A.to_coo(rows=None, columns=None, values=True, dtype=float)
    assert r is None
    assert c is None
    assert_array_equal(v, vals)
    assert v.dtype == float
    r, c, v = A.to_coo(values=True, dtype=A.dtype, sort=False)
    assert v.dtype == np.int64


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "INT64", "UINT64", "FP32"])
def test_export_with_dtype_casts_as_dup(dtype):
    """Exports given a dtype cast the values as GraphBLAS does, as in ``dup(dtype)``.

    Fails if numpy does the cast: from a float to an integer, its result for a NaN or a value
    out of range depends on the platform, and it warns.
    """
    values = [np.nan, np.inf, -np.inf, 1e300, 2.0**63, 300.0, -128.5, -1.0, 1.7, 0.0]
    v = Vector.from_dense(values)
    A = Matrix.from_dense([values, values[::-1]])
    iso = Matrix.from_scalar(300.0, 2, 3)
    sparse = Matrix.from_coo([2] * 10, np.arange(0, 20, 2), values, nrows=4, ncols=20)
    objects = [v, A, iso, sparse]
    if dtypes._supports_complex:
        objects.append(A.apply(binary.times, 1 + 1j).new())
    for obj in objects:
        expected = obj.dup(dtype)
        methods = (
            ["to_coo"] if obj.ndim == 1 else ["to_coo", "to_csr", "to_csc", "to_dcsr", "to_dcsc"]
        )
        if obj is not sparse:
            assert_array_equal(obj.to_dense(dtype=dtype), expected.to_dense(), strict=True)
        for method in methods:
            for got, want in zip(
                getattr(obj, method)(dtype), getattr(expected, method)(), strict=True
            ):
                assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("dtype", ["bad", object])
def test_export_with_unknown_dtype(dtype):
    v = Vector.from_dense([1.5, 2.5])
    A = Matrix.from_dense([[1.5, 2.5]])
    methods = [v.to_dense, v.to_coo, A.to_dense, A.to_coo]
    for method in [*methods, A.to_csr, A.to_csc, A.to_dcsr, A.to_dcsc]:
        with pytest.raises(ValueError, match="Unknown dtype"):
            method(dtype=dtype)


def test_get(A):
    assert compute(A.get(0, 0)) is None
    assert A.get(0, 0, "mittens") == "mittens"
    assert A.get(0, 1) == 2
    assert compute(A.T.get(0, 1)) is None
    assert A.T.get(1, 0) == 2
    assert A.get(0, 1, "mittens") == 2
    assert isinstance(compute(A.get(0, 1)), int)
    with pytest.raises(ValueError, match="Bad row, col"):
        # Not yet supported
        A.get(0, [0, 1])


@autocompute
def test_bool_as_mask(A):
    expected = select.value(A < 3).new()
    expected *= 3
    A(A < 3, binary.plus, replace=True) << A + A
    assert A.isequal(expected)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("change", ["set", "delete", "both"])
def test_ss_serialize_after_change(change):
    """The data was damaged if a Matrix from arrays was changed, and not used before it was saved.

    Without the call to ``wait`` in ``serialize``, this test may crash the process.
    """
    n = 100
    index = np.arange(n)
    values = np.ones(n)
    indptr = np.arange(n + 1)
    for A, step in [
        (Matrix.from_csr(indptr, index, values, ncols=n), 1),
        (Matrix.from_csc(indptr, index, values, nrows=n), 1),
        (Matrix.from_dcsr(5 * index, indptr, index, values, nrows=50 * n, ncols=n), 5),
        (Matrix.from_dicts({i: {i: 1.0} for i in range(n)}), 1),
        (Matrix.from_coo(index, index, values), 1),
    ]:
        expected = {(step * i, i): 1 for i in range(n)}
        if change != "delete":
            A[0, 7] = 9
            expected[0, 7] = 9
        if change != "set":
            del A[0, 0]
            del expected[0, 0]
        B = Matrix.ss.deserialize(A.ss.serialize())
        assert {(i, j): x for i, j, x in zip(*B.to_coo(), strict=True)} == expected
        assert A.isequal(B, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
def test_ss_serialize(A):
    for compression, level, nthreads in itertools.product(
        [None, "none", "default", "lz4", "lz4hc", "zstd"], [None, 1, 5, 9], [None, -1, 1, 10]
    ):
        if level is not None and compression not in {"lz4hc", "zstd"}:
            with pytest.raises(TypeError, match="level argument"):
                A.ss.serialize(compression, level, nthreads=nthreads)
            continue
        a = A.ss.serialize(compression, level, nthreads=nthreads)
        C = Matrix.ss.deserialize(a, nthreads=nthreads)
        assert A.isequal(C, check_dtype=True)
    b = a.tobytes()
    C = Matrix.ss.deserialize(b)
    assert A.isequal(C, check_dtype=True)
    with pytest.raises(ValueError, match="compression argument"):
        A.ss.serialize("bad")
    with pytest.raises(ValueError, match="level argument"):
        A.ss.serialize("lz4hc", -1)
    with pytest.raises(ValueError, match="level argument"):
        A.ss.serialize("lz4hc", 0)
    with pytest.raises(ValueError, match="level argument"):
        A.ss.serialize("zstd", 0)
    with pytest.raises(InvalidObject):
        Matrix.ss.deserialize(a[:-5])


@pytest.mark.skipif("not suitesparse")
def test_ss_serialize_every_builtin_dtype():
    for name, dtype in vars(dtypes).items():
        if type(dtype) is dtypes.DataType and not dtype._is_udt and name != "_INDEX":
            A = Matrix(dtype, 2, 3)
            B = Matrix.ss.deserialize(A.ss.serialize())
            assert B.isequal(A, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
def test_ss_config(A):
    d = {}
    for key in A.ss.config:
        d[key] = A.ss.config[key]
    assert A.ss.config == d
    for key, val in d.items():
        if key in A.ss.config._read_only:
            with pytest.raises(ValueError, match="Config option .* is read-only"):
                A.ss.config[key] = val
        else:
            A.ss.config[key] = val
    assert A.ss.config == d
    A.ss.config["sparsity_control"] = "sparse"
    assert A.ss.config["sparsity_control"] == {"sparse"}
    assert A.ss.config["sparsity_status"] == "sparse"
    A.ss.config["sparsity_control"] = {"sparse", "bitmap"}
    assert A.ss.config["sparsity_control"] == {"sparse", "bitmap"}
    A.ss.config["sparsity_control"] = lib.GxB_SPARSE
    assert A.ss.config["sparsity_status"] == "sparse"
    A.ss.config["sparsity_control"] = {"sparse", lib.GxB_BITMAP}
    assert A.ss.config["sparsity_control"] == {"sparse", "bitmap"}
    A.ss.config["sparsity_control"] = "auto"
    assert A.ss.config["sparsity_control"] == {"auto"}
    A.ss.config["format"] = "by_col"
    assert A.ss.config["format"] == "by_col"
    A.ss.config["format"] = lib.GxB_BY_ROW
    assert A.ss.config["format"] == "by_row"
    with pytest.raises(InvalidValue):
        A.ss.config["format"] = lib.GxB_NO_FORMAT


def test_to_csr_from_csc(A):
    assert Matrix.from_csr(*A.to_csr(sort=False, dtype=int)).isequal(A, check_dtype=True)
    assert Matrix.from_csr(*A.T.to_csc()).isequal(A, check_dtype=True)
    assert Matrix.from_csc(*A.to_csc()).isequal(A)
    assert Matrix.from_csc(*A.T.to_csr()).isequal(A)
    assert Matrix.from_csr(*A.to_csr(dtype=float)).isequal(A.dup(float), check_dtype=True)

    #    0 1 2
    # 0 [- 1 -]
    # 1 [2 - -]
    B = Matrix.from_csr([0, 1, 2], [1, 0], [10, 20], ncols=3)
    expected = Matrix.from_coo([0, 1], [1, 0], [10, 20], nrows=2, ncols=3)
    assert expected.isequal(B, check_dtype=True)

    B = Matrix.from_csc([0, 1, 2, 2], [1, 0], [20, 10])
    assert expected.isequal(B, check_dtype=True)

    B = Matrix.from_csr([0, 1, 2], [1, 0], 100)
    expected = Matrix.from_coo([0, 1], [1, 0], [100, 100], nrows=2, ncols=2)
    assert expected.isequal(B, check_dtype=True)

    B = Matrix.from_csc([0, 1, 2], [1, 0], 100)
    assert expected.isequal(B, check_dtype=True)

    with pytest.raises(InvalidValue):
        Matrix.from_csr([0, 1, 2, 3], [1, 0], [10, 20], ncols=3)

    # Test empty
    B = Matrix.from_csr([0, 0, 0], [], [], ncols=2, dtype=int)
    expected = Matrix(int, 2, 2)
    assert expected.isequal(B, check_dtype=True)
    assert Matrix.from_csr(*B.to_csr(), ncols=2).isequal(B)
    assert Matrix.from_csr(*B.to_csr()).isequal(B[:, 0:0].new())

    with pytest.raises(ValueError, match="nrows must"):
        assert Matrix.from_csr(*A.to_csr(), nrows=8)
    with pytest.raises(InvalidObject):
        assert Matrix.from_csr(*A.to_csr(), ncols=6)
    with pytest.raises(ValueError, match="ncols must"):
        assert Matrix.from_csc(*A.to_csc(), ncols=8)


@pytest.mark.parametrize("values", [np.arange(5.0), 1.0])
@pytest.mark.parametrize("fmt", ["csr", "csc", "dcsr", "dcsc"])
def test_compressed_constructors_find_repeats_in_unsorted_rows(fmt, values):
    func = getattr(Matrix, f"from_{fmt}")
    args = ([0, 1, 2],) if fmt.startswith("d") else ()
    with pytest.raises(ValueError, match="Duplicate indices found"):
        func(*args, [0, 1, 1, 5], [2, 3, 1, 0, 1], values)
    A = func(*args, [0, 1, 1, 5], [2, 3, 1, 0, 2], values)
    assert A.nvals == 5


@pytest.mark.parametrize("values", [np.arange(5.0), 1.0])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_compressed_constructors_ignore_unused_indices(fmt, values):
    """The indices after ``indptr[-1]`` are not used, so they may repeat."""
    func = getattr(Matrix, f"from_{fmt}")
    A = func([0, 2, 3], [1, 0, 1, 2, 2], values)
    assert A.nvals == 3
    size = {"nrows": A.nrows} if fmt == "csc" else {"ncols": A.ncols}
    used = values if np.ndim(values) == 0 else values[:3]
    assert A.isequal(func([0, 2, 3], [1, 0, 1], used, **size))


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_compressed_constructors_find_repeats_of_huge_indices(fmt):
    """Rows of indices this large are told apart, though row times size passes 2**64."""
    func = getattr(Matrix, f"from_{fmt}")
    size = {"nrows": 2**60} if fmt == "csc" else {"ncols": 2**60}
    indices = [2**60 - 1, 0] * 20
    A = func(np.arange(0, 42, 2), indices, 1.0, **size)
    assert A.nvals == 40
    with pytest.raises(ValueError, match="Duplicate indices found"):
        func([*range(0, 40, 2), 41], [*indices, 2**60 - 1], 1.0, **size)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("values", [np.arange(5.0), 1.0])
def test_ss_compressed_constructors_find_repeats_in_unsorted_rows(values):
    indptr, repeated = [0, 1, 1, 5], [2, 3, 1, 0, 1]
    for func, args in [
        (Matrix.from_csr, ()),
        (Matrix.from_csc, ()),
        (Matrix.from_dcsr, ([0, 1, 2],)),
        (Matrix.from_dcsc, ([0, 1, 2],)),
    ]:
        with pytest.raises(ValueError, match="Duplicate indices found"):
            func(*args, indptr, repeated, values)
        A = func(*args, indptr, [2, 3, 1, 0, 2], values)
        assert A.nvals == 5
        assert _is_valid(A)


def test_to_dcsr_from_dcsc(A):
    assert Matrix.from_dcsr(*A.to_dcsr(dtype=int)).isequal(A, check_dtype=True)
    assert Matrix.from_dcsc(*A.to_dcsc(dtype=int)).isequal(A, check_dtype=True)
    assert Matrix.from_dcsr(*A.T.to_dcsc()).isequal(A, check_dtype=True)
    assert Matrix.from_dcsc(*A.to_dcsc()).isequal(A)
    assert Matrix.from_dcsc(*A.T.to_dcsr()).isequal(A)
    assert Matrix.from_dcsr(*A.to_dcsr(dtype=float)).isequal(A.dup(float), check_dtype=True)
    assert Matrix.from_dcsc(*A.to_dcsc(dtype=float)).isequal(A.dup(float), check_dtype=True)

    #    0 1 2
    # 0 [- 1 -]
    # 1 [- - -]
    # 2 [2 - -]
    B = Matrix.from_dcsr([0, 2], [0, 1, 2], [1, 0], [10, 20], ncols=3)
    expected = Matrix.from_coo([0, 2], [1, 0], [10, 20], nrows=3, ncols=3)
    assert expected.isequal(B, check_dtype=True)

    B = Matrix.from_dcsc([0, 1], [0, 1, 2], [2, 0], [20, 10], ncols=3)
    assert expected.isequal(B, check_dtype=True)

    B = Matrix.from_dcsr([0, 2], [0, 1, 2], [1, 0], 100)
    expected = Matrix.from_coo([0, 2], [1, 0], [100, 100], nrows=3, ncols=2)
    assert expected.isequal(B, check_dtype=True)

    # Test empty
    B = Matrix.from_dcsr([], [0], [], [], nrows=2, ncols=2, dtype=int)
    expected = Matrix(int, 2, 2)
    assert expected.isequal(B, check_dtype=True)
    assert Matrix.from_dcsr(*B.to_dcsr(), nrows=2, ncols=2).isequal(B)
    assert Matrix.from_dcsr(*B.to_dcsr()).isequal(B[0:0, 0:0].new())

    B = Matrix.from_dcsc([], [0], [], [], nrows=2, ncols=2, dtype=int)
    expected = Matrix(int, 2, 2)
    assert expected.isequal(B, check_dtype=True)
    assert Matrix.from_dcsc(*B.to_dcsc(), nrows=2, ncols=2).isequal(B)
    assert Matrix.from_dcsc(*B.to_dcsc()).isequal(B[0:0, 0:0].new())

    B = Matrix.from_dcsr([2], [0, 0], [], [], dtype=int)
    assert B.shape == (3, 0)
    B = Matrix.from_dcsc([2], [0, 0], [], [], dtype=int)
    assert B.shape == (0, 3)

    # indptr must not be empty
    with pytest.raises(InvalidValue):
        Matrix.from_dcsr([], [], [], [], dtype=int)
    with pytest.raises(InvalidValue):
        Matrix.from_dcsc([], [], [], [], dtype=int)


@pytest.mark.parametrize("n", [0, 3])
def test_empty_one_vector_dcsr_dcsc(n):
    """An empty Matrix with one row (or column) can be built from its own exports."""
    A = Matrix(int, 1, n)
    shape = {"nrows": 1, "ncols": n}
    assert Matrix.from_dcsr(*A.to_dcsr(), **shape).isequal(A, check_dtype=True)
    assert Matrix.from_dicts(A.to_dicts(), int, **shape).isequal(A, check_dtype=True)
    A = Matrix(int, n, 1)
    shape = {"nrows": n, "ncols": 1, "order": "columnwise"}
    assert Matrix.from_dicts(A.to_dicts("columnwise"), int, **shape).isequal(A, check_dtype=True)
    assert Matrix.from_dcsc(*A.to_dcsc(), nrows=n, ncols=1).isequal(A, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("secure", [False, True])
@pytest.mark.parametrize("fmt", ["hypercsr", "hypercsc"])
def test_ss_empty_one_vector_hyper_import(fmt, secure):
    from graphblas.core import ffi

    A = Matrix(int, 1, 3) if fmt == "hypercsr" else Matrix(int, 3, 1)
    imported = Matrix.ss.import_any(**A.ss.export(fmt), secure_import=secure)
    packed = A.dup()
    packed.ss.pack_any(**packed.ss.unpack(fmt), secure_import=secure)
    for B in [imported, packed]:
        assert B.isequal(A, check_dtype=True)
        # isequal does not notice an invalid Matrix, such as one without room for its vector
        assert lib.GxB_Matrix_fprint(B.gb_obj[0], b"B", lib.GxB_SILENT, ffi.NULL) == 0
    order = "rowwise" if fmt == "hypercsr" else "columnwise"
    assert A.ss.compactify("first", 2, order=order).nvals == 0
    # Arrays that are too short for a vector that is not empty still raise
    info = {"nrows": 1, "ncols": 1, "col_indices" if fmt == "hypercsr" else "row_indices": [0]}
    hyperlist = "rows" if fmt == "hypercsr" else "cols"
    import_ = getattr(Matrix.ss, f"import_{fmt}")
    with pytest.raises(InvalidValue):
        import_(indptr=[0, 1], values=[5], nvec=1, dtype=int, **{hyperlist: []}, **info)
    with pytest.raises(InvalidValue):
        import_(indptr=[0], values=[5], dtype=int, **{hyperlist: [0]}, **info)


@autocompute
def test_as_vector(A):
    with pytest.raises(ValueError, match="Matrix must have a single column"):
        A._as_vector()
    v = A[:, [1]]._as_vector()
    expected = A[:, 1].new()
    assert v.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_pack_hyperhash(A):
    A.ss.config["sparsity_control"] = "sparse"
    assert A.ss.unpack_hyperhash() is None

    C = Matrix(int, 20000, 200000)
    C.ss.config["format"] = "by_row"  # (the hash is of the hyperlist: rows when stored by row)
    C.ss.config["sparsity_control"] = "hypersparse"
    # More rows than the 1024 below which SuiteSparse 10 skips the hash
    rows = np.arange(1025) * 3
    C << Matrix.from_coo(rows, rows * 7, 1, nrows=20000, ncols=200000)
    Y = C.ss.unpack_hyperhash()
    Y = C.ss.unpack_hyperhash(compute=True)
    assert C.ss.unpack_hyperhash() is None
    # The hash is optional, but every SuiteSparse we test computes this one
    if Y is not None:  # pragma: no branch (suitesparse)
        assert Y.nrows == C.nrows
        C.ss.pack_hyperhash(Y)
        assert Y.gb_obj[0] == gb.core.NULL
        assert C.ss.unpack_hyperhash() is not None  # May or may not be computed


@pytest.mark.skipif("not suitesparse")
def test_ss_import_hypercsr_scalar_value_is_iso():
    """A 0-d value for ``import_hypercsr`` makes an iso Matrix, as for the other imports."""
    A = Matrix.ss.import_hypercsr(
        rows=[0, 2], indptr=[0, 1, 2], col_indices=[1, 0], values=np.array(5.0), nrows=3, ncols=2
    )
    assert A.ss.is_iso
    assert A.isequal(Matrix.from_coo([0, 2], [1, 0], 5.0, nrows=3, ncols=2), check_dtype=True)


@pytest.mark.skipif("not suitesparse")
def test_ss_pack_hyperhash_round_trip():
    n = 5000  # SuiteSparse makes a hyper_hash only for more than 1024 non-empty rows
    C = Matrix.from_coo(np.arange(n) * 1000, np.arange(n), np.arange(n), nrows=n * 1000, ncols=n)
    C.ss.config["sparsity_control"] = "hypersparse"
    expected = C.dup()
    Y = C.ss.unpack_hyperhash(compute=True)
    assert Y.shape == (Y.nrows, Y.ncols)
    assert Y.nrows == C.nrows
    assert C.ss.unpack_hyperhash() is None
    C.ss.pack_hyperhash(Y)
    assert Y.gb_obj[0] == gb.core.NULL
    assert C.ss.unpack_hyperhash() is not None
    assert C.isequal(expected, check_dtype=True)


def test_to_dicts_from_dicts(A):
    assert A.isequal(Matrix.from_dicts(A.to_dicts(), int))
    assert A.isequal(Matrix.from_dicts(A.T.to_dicts("columnwise")))
    assert A.isequal(Matrix.from_dicts(A.to_dicts(order="col"), order="col"))
    assert not A.isequal(Matrix.from_dicts(A.to_dicts(order="col")))

    empty = Matrix.from_dicts({})
    assert empty.shape == (0, 0)
    empty = Matrix.from_dicts({}, int, nrows=2, ncols=3)
    assert empty.shape == (2, 3)
    assert empty.dtype == int
    assert empty.nvals == 0
    empty2 = Matrix.from_dicts({1: {}})
    assert empty2.shape == (2, 0)
    assert empty2.nvals == 0

    d = {1: {0: 1, 5: 2}, 4: {2: 3}, 8: {10: 4}}
    D = Matrix.from_dicts(d)
    expected = Matrix.from_coo([1, 1, 4, 8], [0, 5, 2, 10], [1, 2, 3, 4])
    assert expected.isequal(D)
    assert D.to_dicts() == d


def _is_valid(M):
    """GxB_Matrix_fprint checks the whole object; isequal does not."""
    if not suitesparse:
        return True
    from graphblas.core import ffi

    return lib.GxB_Matrix_fprint(M.gb_obj[0], b"M", lib.GxB_SILENT, ffi.NULL) == 0


@pytest.mark.parametrize("order", ["rowwise", "columnwise"])
def test_from_dicts_key_order_and_range(order):
    """Keys in any order make a valid Matrix, and a key out of range is named in the error."""
    rowwise = order == "rowwise"
    d = {2: {3: 1.0, 0: 2.0}, 0: {1: 3.0}, 1: {}}
    outer, inner, values = [2, 2, 0], [3, 0, 1], [1.0, 2.0, 3.0]
    rows, cols = (outer, inner) if rowwise else (inner, outer)
    for shape in [{"nrows": 4, "ncols": 4}, {}]:  # {}: the shape comes from the keys
        M = Matrix.from_dicts(d, order=order, **shape)
        assert _is_valid(M)
        assert M.isequal(Matrix.from_coo(rows, cols, values, **shape), check_dtype=True)

    # JSON makes every key a string, and "10" sorts before "9"
    M = Matrix.from_dicts({"9": {"0": 1}, "10": {"0": 2}}, order=order)
    rows, cols = ([9, 10], [0, 0]) if rowwise else ([0, 0], [9, 10])
    assert M.isequal(Matrix.from_coo(rows, cols, [1, 2]), check_dtype=True)

    outer, inner = ("nrows", "ncols") if rowwise else ("ncols", "nrows")
    with pytest.raises(IndexOutOfBound, match=f"key 5 is out of range for {outer}=4"):
        Matrix.from_dicts({0: {1: 1.0}, 5: {0: 1.0}}, order=order, nrows=4, ncols=4)
    with pytest.raises(IndexOutOfBound, match=f"key 7 is out of range for {inner}=4"):
        Matrix.from_dicts({0: {7: 1.0}}, order=order, nrows=4, ncols=4)
    with pytest.raises(IndexOutOfBound, match=f"key 6 is out of range for {inner}=4"):
        Matrix.from_dicts([{6: 1.0}], order=order, **{inner: 4})


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("values", [[1.0, 2.0], 3.0])
def test_ss_compressed_constructors_check_indices(values):
    """Invalid indices raise instead of making an invalid Matrix that is read out of bounds."""
    errors = (InvalidObject, IndexOutOfBound)  # SuiteSparse uses either for a repeated index
    for from_dcsx in [Matrix.from_dcsr, Matrix.from_dcsc]:
        for compressed, indices in [
            ([0, 5], [0, 0]),  # row (or column) out of range
            ([2, 0], [0, 0]),  # out of order
            ([0, 1], [0, 7]),  # column (or row) out of range
        ]:
            with pytest.raises(errors):
                from_dcsx(compressed, [0, 1, 2], indices, values, nrows=3, ncols=3)
        with pytest.raises(errors):
            from_dcsx([0], [0, 2], [1, 1], values, nrows=3, ncols=3)  # repeated
    for indices in [[0, 7], [1, 1]]:
        with pytest.raises(errors):
            Matrix.from_csr([0, 2], indices, values, ncols=3)
        with pytest.raises(errors):
            Matrix.from_csc([0, 2], indices, values, nrows=3)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("values", [[1.0, 2.0, 3.0], 1.0])
def test_ss_compressed_constructors_accept_unsorted_columns(values):
    expected = Matrix.from_coo([0, 0, 2], [2, 0, 1], values, nrows=3, ncols=3)
    for M in [
        Matrix.from_dcsr([0, 2], [0, 2, 3], [2, 0, 1], values, nrows=3, ncols=3),
        Matrix.from_csr([0, 2, 2, 3], [2, 0, 1], values, ncols=3),
    ]:
        assert _is_valid(M)
        assert M.isequal(expected)


@pytest.mark.parametrize("shape", [(3, 2), (0, 0)])
@pytest.mark.parametrize("order", ["rowwise", "columnwise"])
def test_to_dicts_of_a_matrix_with_no_entries(shape, order):
    # The compressed indptr of a Matrix with no entries is [0]. Regression:
    # sliding_window_view(indptr, 2) refused it with a ValueError.
    A = Matrix(int, *shape)
    assert A.to_dicts(order) == {}
    assert A.T.to_dicts(order) == {}
    assert Matrix.from_dicts({}, nrows=shape[0], ncols=shape[1]).isequal(A)


def test_from_list_of_dicts():
    list_of_dicts = [{1: 1}, {}, {0: 10, 2: 3}, {}]
    A1 = Matrix.from_dicts(list_of_dicts)
    expected = Matrix.from_coo([0, 2, 2], [1, 0, 2], [1, 10, 3], nrows=4)
    assert A1.isequal(expected)
    A2 = Matrix.from_dicts(list_of_dicts, nrows=4)
    assert A2.isequal(expected)
    A3 = Matrix.from_dicts(list_of_dicts, order="colwise")
    assert A3.isequal(expected.T)
    with pytest.raises(ValueError, match="nrows must be"):
        Matrix.from_dicts(list_of_dicts, nrows=3)
    with pytest.raises(ValueError, match="ncols must be"):
        Matrix.from_dicts(list_of_dicts, order="colwise", ncols=5)
    with pytest.raises(IndexOutOfBound, match="key 2 is out of range for ncols=1"):
        Matrix.from_dicts(list_of_dicts, ncols=1)


def test_to_from_edgelist(A):
    edgelist, values = A.to_edgelist()
    result = Matrix.from_edgelist(edgelist, values)
    assert result.isequal(A, check_dtype=True)

    result = Matrix.from_edgelist([[0, 1], [2, 3]])
    expected = Matrix.from_coo([0, 2], [1, 3], [1.0, 1.0])
    assert expected.isequal(result, check_dtype=True)
    result = Matrix.from_edgelist([[0, 1], [2, 3]], [1.0, 1.0])
    assert expected.isequal(result, check_dtype=True)
    result = Matrix.from_edgelist([[0, 1, 1.0], [2, 3, 1.0]])
    assert expected.isequal(result, check_dtype=True)

    result = Matrix.from_edgelist([[0, 1, 10], [2, 3, 20]])
    expected = Matrix.from_coo([0, 2], [1, 3], [10, 20])
    assert expected.isequal(result, check_dtype=True)
    with pytest.raises(ValueError, match="values must be passed separately"):
        Matrix.from_edgelist(np.array([[0, 1, 10], [2, 3, 20]], dtype=np.int64))

    result = Matrix.from_edgelist([], nrows=2, ncols=3, dtype=int)
    expected = Matrix(int, nrows=2, ncols=3)
    assert expected.isequal(result, check_dtype=True)

    with pytest.raises(ValueError, match="Unable to infer nrows"):
        Matrix.from_edgelist([])
    with pytest.raises(ValueError, match="edgelist must have two"):
        Matrix.from_edgelist([[0, 1, 2, 3], [4, 5, 6, 7]])
    with pytest.raises(ValueError, match="edgelist array must have 2 dimensions"):
        Matrix.from_edgelist(np.arange(5))
    with pytest.raises(ValueError, match="edgelist array must be length 2"):
        Matrix.from_edgelist(np.arange(24).reshape(6, 4))
    with pytest.raises(TypeError, match="Too many sources of values"):
        Matrix.from_edgelist([[0, 1, 10], [2, 3, 20]], values=0)


@pytest.mark.parametrize(
    "rows",
    [
        {2: {}, 5: {0: 9}, 7: {}},
        {2: {0: 1, 2: 4}, 3: {}, 5: {}, 6: {1: 9}},
        {0: {1: 3}, 31: {}},
        {2: {}, 5: {}},
    ],
)
def test_constructors_with_empty_rows(rows):
    """A row (or column) that is given without entries is like one that is not given."""
    row_ids = list(rows)
    indptr = np.cumsum([0] + [len(row) for row in rows.values()])
    col_ids = [j for row in rows.values() for j in row]
    values = [val for row in rows.values() for val in row.values()]
    i = np.repeat(row_ids, np.diff(indptr))
    expected = Matrix.from_coo(i, col_ids, values, int, nrows=32, ncols=3)
    full = Vector.from_scalar(1, 3)
    for A in [
        Matrix.from_dicts(rows, int, nrows=32, ncols=3),
        Matrix.from_dcsr(row_ids, indptr, col_ids, values, int, nrows=32, ncols=3),
        Matrix.from_dicts(rows, int, nrows=3, ncols=32, order="columnwise").T,
        Matrix.from_dcsc(row_ids, indptr, col_ids, values, int, nrows=3, ncols=32).T,
    ]:
        assert expected.isequal(A, check_dtype=True)
        assert A.reduce_rowwise(monoid.plus).new().isequal(expected.reduce_rowwise().new())
        assert A.reduce_rowwise(monoid.max).new().isequal(expected.reduce_rowwise("max").new())
        assert A.reduce_columnwise().new().isequal(expected.reduce_columnwise().new())
        assert A.mxv(full).new().isequal(expected.mxv(full).new())
        assert full.vxm(A.T).new().isequal(expected.mxv(full).new())
    # The last row counts for the shape
    assert Matrix.from_dicts(rows, int).nrows == row_ids[-1] + 1
    assert Matrix.from_dicts(rows, int, order="columnwise").ncols == row_ids[-1] + 1


def test_constructors_with_one_empty_row():
    A = Matrix.from_dicts({0: {}}, int, nrows=1, ncols=3)
    assert A.reduce_rowwise().new().nvals == 0
    A = Matrix.from_dicts({0: {}}, int, nrows=3, ncols=1, order="columnwise")
    assert A.reduce_columnwise().new().nvals == 0


def test_from_scalar():
    A = Matrix.from_scalar(1, nrows=2, ncols=3)
    B = Matrix(int, nrows=2, ncols=3)
    B << 1
    assert A.isequal(B, check_dtype=True)
    assert_array_equal(A.to_dense(dtype=float), [[1.0, 1, 1], [1, 1, 1]])
    A = Matrix.from_scalar(Scalar.from_value(1), nrows=2, ncols=3)
    assert A.isequal(B, check_dtype=True)
    A = Matrix.from_scalar(Scalar.from_value(1.0), 2, 3, int)
    assert A.isequal(B, check_dtype=True)
    with pytest.raises(TypeError, match="missing"):
        Matrix.from_scalar(1, nrows=2)
    with pytest.raises(TypeError, match="Literal scalars also accepted"):
        Matrix.from_scalar(A, nrows=2, ncols=3)
    A = Matrix.from_scalar(1, dtype="INT64[2]", nrows=3, ncols=4)
    B = Matrix("INT64[2]", nrows=3, ncols=4)
    B << [1, 1]
    if supports_udfs:
        assert A.isequal(B, check_dtype=True)
    else:
        with pytest.raises(KeyError, match="eq does not work with"):
            assert A.isequal(B, check_dtype=True)


def test_sizes_given_as_scalars_are_stored_as_ints():
    """A Scalar or NumPy integer given for nrows or ncols gives a shape of Python ints.

    ``from_csr`` and, on suitesparse, every constructor that uses an ss import set the sizes
    without going through ``Matrix()``, which converts them.
    """
    n = Scalar.from_value(3)
    m = np.uint64(4)
    matrices = [
        Matrix.from_scalar(1.0, n, m),
        Matrix.from_csr([0, 1, 1, 1], [0], [1.0], ncols=n),
        Matrix.from_csr([0, 1, 1, 1], [0], 1.0, ncols=n),  # iso: ss.import_csr on suitesparse
        Matrix.from_dcsr([0], [0, 1], [0], [1.0], nrows=n, ncols=m),
        Matrix.from_dicts({0: {0: 1.0}}, nrows=n, ncols=m),
    ]
    if suitesparse:
        matrices.append(Matrix.ss.import_fullr(np.ones((3, 4)), nrows=np.int32(3), ncols=m))
    for A in matrices:
        assert [type(x) for x in A.shape] == [int, int]
    assert matrices[0].shape == (3, 4)
    assert matrices[1].shape == (3, 3)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("autocompute_on", [False, True])
def test_ss_import_sizes_given_as_scalars(autocompute_on):
    """Every ss import, and ``import_any``, takes a Scalar for nrows and ncols.

    An import that does arithmetic or comparisons on a size before converting it to an int
    gets a Scalar expression, which fails with autocompute off, and in Numba code with it on.
    """
    values = np.arange(12.0).reshape(3, 4)
    full = Matrix.from_dense(values)
    sparse = Matrix.from_dense(values, missing_value=5.0)
    sizes = {"nrows": Scalar.from_value(3), "ncols": Scalar.from_value(4)}
    formats = ["csr", "csc", "hypercsr", "hypercsc", "bitmapr", "bitmapc", "fullr", "fullc"]
    formats += ["coo", "coor", "cooc"]
    with gb.config.set(autocompute=autocompute_on):
        for fmt in formats:
            A = full if fmt.startswith("full") else sparse
            pieces = {**A.dup().ss.export(fmt), **sizes}
            for import_ in [getattr(Matrix.ss, f"import_{fmt}"), Matrix.ss.import_any]:
                B = import_(**pieces)
                assert [type(x) for x in B.shape] == [int, int]
                assert B.isequal(A)


@pytest.mark.parametrize("shape", [(3, 0), (0, 3), (0, 0)])
def test_from_dense_with_a_zero_dimension(shape):
    A = Matrix.from_dense(np.zeros(shape))
    assert A.isequal(Matrix(float, *shape), check_dtype=True)
    assert A.to_dense().shape == shape


def test_to_dense_from_dense():
    A = Matrix.from_dense(np.arange(6).reshape(2, 3))
    B = Matrix.from_coo([0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2], np.arange(6))
    assert A.isequal(B, check_dtype=True)
    assert_array_equal(A.to_dense(dtype=int), [[0, 1, 2], [3, 4, 5]])
    assert_array_equal(A.T.to_dense(dtype=int), [[0, 3], [1, 4], [2, 5]])
    del A[0, 0]
    assert_array_equal(A.to_dense(6.5), [[6.5, 1, 2], [3, 4, 5]])
    assert_array_equal(A.to_dense(6.5, int), [[6, 1, 2], [3, 4, 5]])
    assert_array_equal(A.to_dense(Scalar.from_value(6.5)), [[6.5, 1, 2], [3, 4, 5]])

    A = Matrix.from_dense(np.arange(6).reshape(2, 3))
    A.resize(3, 4)
    B.resize(3, 4)
    assert A.isequal(B, check_dtype=True)
    assert_array_equal(A.to_dense(10), [[0, 1, 2, 10], [3, 4, 5, 10], [10, 10, 10, 10]])
    with pytest.raises(ValueError, match="is required to create a dense"):
        Matrix.from_dense([1, 2, 3])
    with pytest.raises(TypeError, match="fill_value must be given"):
        A.to_dense()
    with pytest.raises(TypeError, match="Bad type for keyword argument `fill_value"):
        A.to_dense(object())
    with pytest.raises(ValueError, match="must be 2d"):
        Matrix.from_dense(np.arange(24).reshape(2, 3, 4), dtype=int)
    with pytest.raises(ValueError, match=">2d array"):
        Matrix.from_dense(np.arange(6).reshape(2, 3), dtype="INT64[2]")
    with pytest.raises(TypeError, match="from_scalar"):
        Matrix.from_dense(1)


def test_from_dense_nan_missing_value():
    """A NaN ``missing_value`` leaves the NaNs missing, although NaN is not equal to itself."""
    x = np.array([[1.0, np.nan, 0.0], [np.nan, 4.0, np.nan]])
    expected = Matrix.from_coo([0, 0, 1], [0, 2, 1], [1.0, 0.0, 4.0], nrows=2, ncols=3)
    nans = [np.nan, np.float32("nan"), complex("nan"), np.array(np.nan), Scalar.from_value(np.nan)]
    for nan in nans:
        assert Matrix.from_dense(x, missing_value=nan).isequal(expected, check_dtype=True)
    # The NaNs are found before the cast to dtype
    for dtype in [np.float32, int, bool]:
        A = Matrix.from_dense(x, missing_value=np.nan, dtype=dtype)
        assert A.isequal(expected.dup(dtype), check_dtype=True)
    # Values without a NaN are all kept, with their dtype
    for values in [[[1, 2]], [[True, False]], [[1.5, 2.5]]]:
        A = Matrix.from_dense(values, missing_value=np.nan)
        assert A.isequal(Matrix.from_dense(values), check_dtype=True)
    # Strings and objects are cast to dtype first
    for values in [[["1", "nan"]], np.array([[1, np.nan]], object)]:
        A = Matrix.from_dense(values, missing_value=np.nan, dtype=float)
        assert A.isequal(Matrix.from_coo([0], [0], [1.0], ncols=2), check_dtype=True)
    with pytest.raises(TypeError, match="each value is an array"):
        Matrix.from_dense([[[1, np.nan]]], missing_value=np.nan, dtype="FP64[2]")
    with pytest.raises(ValueError, match="A 2d array or scalar is required"):
        Matrix.from_dense([1.0, np.nan], missing_value=np.nan)
    assert np.isnan(x).sum() == 3  # the input is not modified


@pytest.mark.skipif("not suitesparse")
def test_ss_sort_pending():
    """``ss.sort`` includes elements just set and leaves out elements just deleted."""
    A = Matrix.from_coo([0, 0, 1], [0, 4, 2], [5, 4, 3], nrows=2, ncols=99)
    A[0, 1] = 1
    A[1, 0] = 9
    del A[0, 4]
    C, P = A.ss.sort()
    assert C.isequal(Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 5, 3, 9], nrows=2, ncols=99))
    assert P.isequal(Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 2, 0], nrows=2, ncols=99))


@pytest.mark.skipif("not suitesparse")
def test_ss_sort(A):
    A[3, 0] = 9
    expected_P = Matrix.from_coo(
        [0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 6],
        [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 2],
        [1, 3, 6, 4, 5, 2, 0, 5, 2, 4, 2, 3],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    expected_C = Matrix.from_coo(
        [0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 6],
        [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 2],
        [2, 3, 4, 8, 1, 3, 9, 7, 1, 3, 5, 7],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    for permutation, values, nthreads in itertools.product([True, False], [True, False], [None, 4]):
        C, P = A.ss.sort(permutation=permutation, values=values, nthreads=nthreads)
        if values:
            assert C.isequal(expected_C)
        else:
            assert C is None
        if permutation:
            assert P.isequal(expected_P)
        else:
            assert P is None

    expected_P = Matrix.from_coo(
        [0, 0, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 0, 5, 3, 6, 0, 6, 6, 1, 2, 4, 1],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    expected_C = Matrix.from_coo(
        [0, 0, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [9, 2, 1, 3, 5, 3, 7, 3, 8, 1, 7, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    for permutation, values, nthreads in itertools.product([True, False], [True, False], [None, 4]):
        C, P = A.ss.sort(order="col", permutation=permutation, values=values, nthreads=nthreads)
        if values:
            assert C.isequal(expected_C)
        else:
            assert C is None
        if permutation:
            assert P.isequal(expected_P)
        else:
            assert P is None

    with pytest.raises(DomainMismatch):
        A.ss.sort("+")

    expected_P = Matrix.from_coo(
        [0, 0, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [3, 0, 6, 3, 5, 6, 0, 1, 6, 4, 2, 1],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    expected_C = Matrix.from_coo(
        [0, 0, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6],
        [9, 2, 5, 3, 1, 7, 3, 8, 3, 7, 1, 4],
        nrows=A.nrows,
        ncols=A.ncols,
    )
    C, P = A.ss.sort(binary.gt, order="col")
    assert P.isequal(expected_P)
    assert C.isequal(expected_C)
    # lxnor is no strict ordering, and a larger sort with it crashes or hangs
    with pytest.raises(ValueError, match="strict ordering"):
        A.ss.sort(monoid.lxnor)


@autocompute
def test_ss_descriptors(A):
    if suitesparse:
        C1 = (A @ A).new()
        C2 = (A @ A).new(nthreads=4, axb_method="dot", sort=True)
        assert C1.isequal(C2)
        C2 = (A @ A).new(Nthreads=4, AxB_method="dot", sort=True)
        assert C1.isequal(C2)
        A(nthreads=4, axb_method="dot", sort=True) << A @ A
        assert A.isequal(C2)
        # Bad option should show list of valid options
        with pytest.raises(ValueError, match="axb_method"):
            C1(bad_opt=True) << A
        with pytest.raises(ValueError, match="Duplicate descriptor"):
            (A @ A).new(nthreads=4, Nthreads=5)
        with pytest.raises(ValueError, match="escriptor"):
            A[0, 0].new(bad_opt=True)
        A[0, 0].new(nthreads=4, sort=None)  # okay: nthreads applies, sort does nothing here
        with pytest.raises(ValueError, match="escriptor"):
            A.__setitem__((0, 0), 1, bad_opt=True)
        A.__setitem__((0, 0), 1, nthreads=4)  # okay: nthreads applies to setElement
        with pytest.raises(ValueError, match="escriptor"):
            A.dup(bad_opt=True)
        A.dup(nthreads=4)
        # These are interesting cases: we auto-compute a value, then provide custom descriptor
        expr = A.reduce_scalar()
        expr.value
        with pytest.raises(ValueError, match="escriptor"):
            expr.new(bad_opt=True)
        expr.new(nthreads=4)  # ignored, but okay
        expr = A.reduce_rowwise()
        expr[0].value
        with pytest.raises(ValueError, match="escriptor"):
            expr.new(bad_opt=True)
        expr.new(nthreads=4)  # ignored, but okay
        # These show the valid options
        with pytest.raises(ValueError, match="False, True"):
            A(sort="hi") << A
        with pytest.raises(ValueError, match="saxpy"):
            A(axb_method="bad") << A @ A
    else:
        with pytest.raises(ValueError, match="escriptor"):
            (A @ A).new(nthreads=4, axb_method="dot", sort=True)


@autocompute
def test_wait_chains(A):
    result = A.wait().T.wait().reduce_rowwise().wait().reduce().wait()
    assert result == 47


def test_subarray_dtypes_iso():
    # An iso array UDT exports its one value with a leading axis of length 1, which the
    # to_* methods broadcast
    A = Matrix("INT64[4]", nrows=2, ncols=3)
    A[:, :] = [0, 1, 2, 3]
    if suitesparse:
        assert A.ss.is_iso
    expected = np.broadcast_to([0, 1, 2, 3], (6, 4))
    np.testing.assert_array_equal(A.to_dense(), expected.reshape(2, 3, 4))
    for method in ["coo", "csr", "csc", "dcsr", "dcsc"]:
        np.testing.assert_array_equal(getattr(A, f"to_{method}")()[-1], expected)
    assert A.to_dicts() == {i: {j: [0, 1, 2, 3] for j in range(3)} for i in range(2)}


@pytest.mark.skipif("not supports_udfs")
def test_subarray_dtypes():
    a = np.arange(3 * 4, dtype=np.int64).reshape(3, 4)
    A = Matrix.from_coo([1, 3, 5], [0, 1, 3], a)
    B = Matrix("INT64[4]", nrows=6, ncols=4)
    B[1, 0] = [0, 1, 2, 3]
    B[3, 1] = [4, 5, 6, 7]
    B[5, 3] = [8, 9, 10, 11]
    assert A.isequal(B, check_dtype=True)
    for method in ["coo", "csr", "csc", "dcsr", "dcsc", "edgelist"]:
        B = getattr(A, f"from_{method}")(*getattr(A, f"to_{method}")())
        assert A.isequal(B, check_dtype=True)
    B = Matrix.from_dicts(A.to_dicts())
    assert A.isequal(B, check_dtype=True)
    B = Matrix.from_dicts(A.to_dicts(), A.dtype)
    assert A.isequal(B, check_dtype=True)

    b1 = np.arange(2 * 3 * 4, dtype=np.int64).reshape(2 * 3, 4)
    b2 = np.arange(2 * 3 * 4, dtype=np.int64).reshape(2, 3, 4)
    Full1 = Matrix.from_coo([0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2], b1)
    Full2 = Matrix("INT64[4]", nrows=2, ncols=3)
    Full2[0, 0] = [0, 1, 2, 3]
    Full2[0, 1] = [4, 5, 6, 7]
    Full2[0, 2] = [8, 9, 10, 11]
    Full2[1, 0] = [12, 13, 14, 15]
    Full2[1, 1] = [16, 17, 18, 19]
    Full2[1, 2] = [20, 21, 22, 23]
    assert Full1.isequal(Full2, check_dtype=True)
    Full2 = Matrix("INT64[4]", nrows=2, ncols=3)
    Full2[:, :] = b2
    assert Full1.isequal(Full2, check_dtype=True)
    Full2 = Matrix.from_dense(b2)
    assert Full1.isequal(Full2, check_dtype=True)
    Full2 = Matrix.from_dense(Full1.to_dense())
    assert Full1.isequal(Full2, check_dtype=True)
    if suitesparse:
        Full2 = Matrix.ss.import_fullr(b2)
        assert Full1.isequal(Full2, check_dtype=True)


def _udt_entries(M):
    rows, cols, values = M.to_coo()
    order = np.lexsort((cols, rows))
    return rows[order], cols[order], values[order]


def _assert_same_udt_entries(A, B):
    # isequal needs Numba for a UDT, so compare the entries with numpy
    assert B.dtype == A.dtype
    assert B.shape == A.shape
    for a, b in zip(_udt_entries(A), _udt_entries(B), strict=True):
        np.testing.assert_array_equal(b, a)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("shape", [(4,), (2, 2)])
def test_subarray_dtype_ss_column_order(shape):
    # values[i, j] is the element at (i, j) in every dense format, exported and
    # imported. Column order with the element's own axes slowest would scramble the
    # numbers both ways, and an unpack then pack round trip alone would hide it, since
    # the two scrambles cancel.
    expected = np.arange(2 * 3 * 4, dtype=np.int64).reshape(2, 3, *shape)
    A = Matrix.from_dense(expected)
    assert A.dtype.np_type.shape == shape
    bitmap = np.ones((2, 3), dtype=bool)
    for fmt in ["fullr", "fullc", "bitmapr", "bitmapc"]:
        info = A.ss.export(fmt)
        np.testing.assert_array_equal(info["values"], expected)
        _assert_same_udt_entries(A, Matrix.ss.import_any(**info))
        kwargs = {"bitmap": bitmap} if fmt.startswith("bitmap") else {}
        import_ = getattr(Matrix.ss, f"import_{fmt}")
        for values in [expected, np.asfortranarray(expected), expected.tolist()]:
            _assert_same_udt_entries(A, import_(values=values, **kwargs))
            B = import_(values=values, dtype=A.dtype, **kwargs)
            _assert_same_udt_entries(A, B)
        values = expected.copy()
        kwargs = {key: val.copy() for key, val in kwargs.items()}  # may be taken
        B = import_(values=values, take_ownership=True, **kwargs)
        _assert_same_udt_entries(A, B)
        if fmt.endswith("c"):
            # Never taken: the entries must be swapped into a copy
            assert values.flags.owndata
            assert values.flags.writeable
        B = A.dup()
        getattr(B.ss, f"pack_{fmt}")(**B.ss.unpack(fmt))
        _assert_same_udt_entries(A, B)
    # Numbers given flat, in column order, still import as they are
    flat = expected.swapaxes(0, 1).ravel()
    B = Matrix.ss.import_fullc(values=flat, nrows=2, ncols=3, dtype=A.dtype)
    _assert_same_udt_entries(A, B)
    raw = A.ss.export("fullc", raw=True)  # may have spare values after the six
    np.testing.assert_array_equal(raw["values"][:6].ravel(), flat)
    # A list of elements in column order, as ``raw=True`` exports them, imports as it is
    for fmt in ["fullc", "bitmapc"]:
        info = A.ss.export(fmt, raw=True)
        assert info["values"].shape[1:] == shape
        _assert_same_udt_entries(A, Matrix.ss.import_any(**info))
        B = A.dup()
        B.ss.pack_any(**B.ss.unpack(fmt, raw=True))
        _assert_same_udt_entries(A, B)
        kwargs = {"bitmap": np.ones(6, dtype=bool)} if fmt == "bitmapc" else {}
        values = expected.swapaxes(0, 1).reshape(6, *shape)
        B = getattr(Matrix.ss, f"import_{fmt}")(
            values=values, nrows=2, ncols=3, dtype=A.dtype, take_ownership=True, **kwargs
        )
        _assert_same_udt_entries(A, B)
        assert not values.flags.owndata  # taken, as it is
        # Element axes that fit neither layout are refused, not read as a list of elements
        # (which would put [8, 9, 10, 11] at (0, 1) for values of shape (2, 3, 4) as
        # INT64[2, 2])
        bad = expected.reshape(2, 3, 4) if len(shape) > 1 else expected.reshape(2, 12)
        kwargs = {"bitmap": np.ones((2, 3), dtype=bool)} if fmt == "bitmapc" else {}
        with pytest.raises(ValueError, match=r"in column order must have shape \(nrows, ncols"):
            getattr(Matrix.ss, f"import_{fmt}")(
                values=bad, nrows=2, ncols=3, dtype=A.dtype, **kwargs
            )
        # An iso value given as one element (in Fortran order, INT64[2, 2] reads transposed)
        B = getattr(Matrix.ss, f"import_{fmt}")(
            values=expected[0, 1], nrows=2, ncols=3, dtype=A.dtype, is_iso=True, **kwargs
        )
        np.testing.assert_array_equal(B.to_dense(), np.broadcast_to(expected[0, 1], (2, 3, *shape)))
    # Elements missing from a bitmap are left out
    del A[0, 1]
    info = A.ss.export("bitmapc")
    mask = info["bitmap"]
    assert mask.sum() == A.nvals == 5
    np.testing.assert_array_equal(info["values"][mask], expected[mask])
    _assert_same_udt_entries(A, Matrix.ss.import_any(**info))


@pytest.mark.skipif("not suitesparse")
def test_subarray_dtype_ss_export_spare_values():
    # A dense export of an array UDT whose buffer has more values than entries keeps the
    # first nrows * ncols. Regression: it raised ValueError, and unpack left the Matrix
    # empty. A full Matrix resized smaller keeps its larger buffer, in either layout.
    big = np.arange(3 * 3 * 4, dtype=np.int64).reshape(3, 3, 4)
    for layout, nrows, ncols in [("by_row", 2, 3), ("by_col", 3, 2)]:
        expected = big[:nrows, :ncols]

        def resized(layout=layout, nrows=nrows, ncols=ncols):
            A = Matrix.from_dense(big)
            A.ss.config["format"] = layout
            A.resize(nrows, ncols)
            return A

        for fmt in ["fullr", "fullc", "bitmapr", "bitmapc"]:
            A = resized()
            np.testing.assert_array_equal(A.to_dense(), expected)
            info = A.ss.unpack(fmt)
            np.testing.assert_array_equal(info["values"], expected)
            getattr(A.ss, f"pack_{fmt}")(**info)
            np.testing.assert_array_equal(A.to_dense(), expected)
            info = resized().ss.export(fmt, give_ownership=True)
            np.testing.assert_array_equal(info["values"], expected)
            np.testing.assert_array_equal(Matrix.ss.import_any(**info).to_dense(), expected)


@pytest.mark.skipif("not suitesparse")
def test_subarray_dtype_ss_row_order_round_trip_takes_the_buffer():
    # Unpacked in row order from a buffer of exactly its size, an array UDT's values own
    # that buffer, so packing them back with take_ownership=True hands it over without a
    # copy
    expected = np.arange(2 * 4 * 4, dtype=np.int64).reshape(2, 4, 4)
    for fmt in ["fullr", "bitmapr"]:
        A = Matrix.from_dense(expected)
        info = A.ss.unpack(fmt)
        values = info["values"]
        assert values.flags.owndata
        getattr(A.ss, f"pack_{fmt}")(take_ownership=True, **info)
        assert not values.flags.owndata
        np.testing.assert_array_equal(A.to_dense(), expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_import_copies_array_likes():
    # Without take_ownership=True, GraphBLAS gets a copy of the array that __array__
    # returns, since the object may keep that array
    class Holder:
        def __init__(self, array):
            self.array = array

        def __array__(self, dtype=None, copy=None):
            return self.array.copy() if copy else self.array

    expected = np.arange(6.0).reshape(2, 3)
    for fmt in ["fullr", "fullc", "bitmapr", "bitmapc"]:
        values = expected.flatten() if fmt.endswith("r") else expected.T.flatten()
        kwargs = {"bitmap": np.ones((2, 3), dtype=bool)} if fmt.startswith("bitmap") else {}
        A = getattr(Matrix.ss, f"import_{fmt}")(values=Holder(values), nrows=2, ncols=3, **kwargs)
        assert values.flags.owndata
        values[:] = -1  # must not change A
        np.testing.assert_array_equal(A.to_dense(), expected)


@pytest.mark.skipif("not suitesparse")
def test_ss_import_column_order_copies_once():
    # Without take_ownership=True, fullc and bitmapc imports copy the values once and
    # never hand over the caller's array. Values converted to Fortran order or to
    # another dtype are already a new array, so GraphBLAS takes that one. An empty
    # array is copied too, not taken, which would leave the caller's array read-only.
    expected = np.arange(512 * 512, dtype=np.float64).reshape(512, 512)
    for fmt in ["fullc", "bitmapc"]:
        import_ = getattr(Matrix.ss, f"import_{fmt}")
        bitmap = {"bitmap": np.ones(expected.shape, dtype=bool)} if fmt == "bitmapc" else {}
        import_(values=expected, **bitmap)  # warm up outside the measurement
        for values, dtype in [
            (expected.copy(), None),  # C order, converted to Fortran order
            (np.asfortranarray(expected, dtype=np.int64), "FP64"),  # converted to FP64
            (np.asfortranarray(expected), None),  # copied as it is
        ]:
            started = not tracemalloc.is_tracing()
            if started:  # pragma: no branch (safety)
                tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                before = tracemalloc.get_traced_memory()[0]
                A = import_(values=values, dtype=dtype, **bitmap)
                peak = tracemalloc.get_traced_memory()[1] - before
            finally:
                if started:  # pragma: no branch (safety)
                    tracemalloc.stop()
            # One copy of the values, plus one of the bitmap (an eighth of their size)
            assert peak < 1.5 * expected.nbytes
            assert values.flags.owndata
            values[...] = -1  # must not change A
            assert_array_equal(A.to_dense(), expected)
        for shape in [(0, 3), (3, 0)]:
            values = np.empty(shape)
            bitmap = {"bitmap": np.zeros(shape, dtype=bool)} if fmt == "bitmapc" else {}
            assert import_(values=values, **bitmap).shape == shape
            assert values.flags.owndata
            assert values.flags.writeable


# Without SuiteSparse, building a UDT uses dup_op=binary.any, which needs Numba.
@pytest.mark.skipif("not suitesparse and not supports_udfs")
def test_subarray_dtype_values_in_another_array_dtype():
    # The values convert number by number. (numpy's astype would make an element of each.)
    dense = np.arange(2 * 3 * 4, dtype=np.int64).reshape(2, 3, 4)
    A = Matrix.from_dense(dense)
    iso = Matrix("INT64[4]", nrows=2, ncols=3)
    iso[:, :] = [0, 1, 2, 3]
    for M, expected in [(A, dense), (iso, np.broadcast_to([0, 1, 2, 3], (2, 3, 4)))]:
        got = M.to_dense(dtype="FP64[4]")
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(M.to_dense(dtype="FP32[1, 4]"), expected[:, :, None, :])
        with pytest.raises(DomainMismatch, match="must have the same shape"):
            M.to_dense(dtype="FP64[2]")
        rows, cols, vals = M.to_coo(dtype="FP64[4]")  # (in storage order)
        np.testing.assert_array_equal(vals, expected[rows, cols])
        values = expected.reshape(6, 4)
        for method in ["csr", "dcsr"]:
            np.testing.assert_array_equal(getattr(M, f"to_{method}")(dtype="FP64[4]")[-1], values)
        values = expected.swapaxes(0, 1).reshape(6, 4)
        for method in ["csc", "dcsc"]:
            np.testing.assert_array_equal(getattr(M, f"to_{method}")(dtype="FP64[4]")[-1], values)


# Without SuiteSparse, building a UDT uses dup_op=binary.any, which needs Numba.
@pytest.mark.skipif("not suitesparse and not supports_udfs")
def test_subarray_dtype_values_shape():
    # Each of these has one entry per index but not two numbers per entry. Regression:
    # building from too few numbers read past the end of the array. (The dtype's name is
    # whichever another test gave this anonymous dtype.)
    match = r"values must have shape \(2, 2\) for dtype \S+, not \(2,"
    for values in [np.ones(2), [1.0, 2.0], np.ones((2, 1)), np.arange(6.0).reshape(2, 3)]:
        with pytest.raises(ValueError, match=match):
            Matrix.from_coo([0, 1], [0, 1], values, "FP64[2]")
        A = Matrix("FP64[2]", 2, 2)
        with pytest.raises(ValueError, match=match):
            A.build([0, 1], [0, 1], values)
        with pytest.raises(ValueError, match=match):
            Matrix.from_csr([0, 1, 2], [0, 1], values, "FP64[2]")
        with pytest.raises(ValueError, match=match):
            Matrix.from_csc([0, 1, 2], [0, 1], values, "FP64[2]")
    with pytest.raises(ValueError, match=r"shape \(2, 2, 2\) for dtype \S+, not \(2, 2, 1\)"):
        Matrix.from_dense(np.ones((2, 2, 1)), dtype="FP64[2]")
    # A scalar fills whole elements
    expected = [[1.5, 1.5]] * 2
    A = Matrix.from_coo([0, 1], [0, 1], 1.5, "FP64[2]")
    assert A.to_coo()[2].tolist() == expected
    A = Matrix.from_csr([0, 1, 2], [0, 1], 1.5, "FP64[2]")
    assert A.to_coo()[2].tolist() == expected
    # from_dcsr and from_dcsc too, on both backends. Regression: on SuiteSparse they
    # raised "values must have 1 or more elements ... not 0".
    A = Matrix.from_dcsr([0, 1], [0, 1, 2], [0, 1], 1.5, "FP64[2]")
    assert A.to_coo()[2].tolist() == expected
    A = Matrix.from_dcsc([0, 1], [0, 1, 2], [0, 1], 1.5, "FP64[2]")
    assert A.to_coo()[2].tolist() == expected
    # The lengths compared are numbers of elements, not of numbers (which would be 6)
    with pytest.raises(ValueError, match="lengths must match: 2, 2, 3$"):
        Matrix.from_coo([0, 1], [0, 1], np.ones((3, 2)), "FP64[2]")


@pytest.mark.skipif("not suitesparse")
def test_ss_coo_indptr_without_numba_sums_the_counts_in_place(monkeypatch):
    """Without Numba, coor and cooc imports sum the row counts into indptr with no copy.

    The counts are read unsigned as they are. Cast to the uint64 of indptr instead, they
    would take two more arrays of their size (16 bytes per row) and twice the time.
    """
    from graphblas.core.ss import matrix as ss_matrix

    monkeypatch.setattr(ss_matrix, "_has_numba", False, raising=False)
    size = 2**20
    rows = np.repeat(np.arange(0, size, 2, dtype=np.uint64), 3)  # 3 entries in each even row
    counts = np.zeros(size, np.uint64)
    counts[::2] = 3
    expected = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint64)
    started = not tracemalloc.is_tracing()
    if started:  # pragma: no branch (safety)
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        indptr = ss_matrix._coo_indptr(rows, size, "rows", "nrows")
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if started:  # pragma: no branch (safety)
            tracemalloc.stop()
    assert indptr.dtype == np.uint64
    assert_array_equal(indptr, expected)
    # The bound holds on 64-bit platforms; on 32-bit ones the uint64 sum casts the counts
    if np.dtype(np.intp).itemsize == 8:  # pragma: no branch (32-bit)
        # indptr and the counts, 8 bytes per row each, and no other array of their size
        assert peak < 20 * size


@pytest.mark.skipif("not suitesparse")
def test_ss_import_coo_with_empty_rows_and_columns():
    # Regression: an empty row in the middle moved entries to another row, and an empty
    # last row lost every entry.
    def entries(M):
        return sorted(zip(*(x.tolist() for x in M.to_coo()), strict=True))

    cases = [
        ([0, 2], [1, 0], 3, 2),  # row 1, in the middle
        ([0, 0], [0, 1], 3, 2),  # rows 1 and 2, at the end
        ([2, 2], [0, 1], 3, 2),  # rows 0 and 1, at the start
        ([1, 3], [2, 2], 5, 4),  # rows and columns empty at the start, middle and end
        ([], [], 3, 2),  # no entries
    ]
    for rows, cols, nrows, ncols in cases:
        A = Matrix.from_coo(rows, cols, np.arange(1.0, len(rows) + 1), nrows=nrows, ncols=ncols)
        for M in [A, A.T.new()]:
            for info in [M.ss.export("coor"), M.ss.export("cooc"), M.ss.export("coo", sort=True)]:
                B = Matrix.ss.import_any(**info)
                assert B.shape == M.shape
                assert entries(B) == entries(M), (rows, cols, info["format"])
    # Lists work, and an index beyond the shape is refused before indptr is written
    B = Matrix.ss.import_coor(rows=[0, 2], cols=[1, 0], values=[1.0, 2.0], nrows=3, ncols=2)
    assert B.to_coo()[0].tolist() == [0, 2]
    with pytest.raises(IndexOutOfBound, match="rows must be less than nrows, 3; got 3"):
        Matrix.ss.import_coor(rows=[0, 3], cols=[0, 0], values=[1.0, 2.0], nrows=3, ncols=1)
    with pytest.raises(IndexOutOfBound, match="cols must be less than ncols, 2; got 5"):
        Matrix.ss.import_cooc(rows=[0, 0], cols=[1, 5], values=[1.0, 2.0], nrows=1, ncols=2)
    # 2-D indices are a flat buffer, as in from_coo. Regression: they read past the end
    # (or crashed).
    rows = np.array([[0, 1], [1, 2]], np.uint64)
    B = Matrix.ss.import_coor(rows=rows, cols=[0, 0, 1, 1], values=[1, 2, 3, 4], nrows=3, ncols=2)
    assert entries(B) == entries(Matrix.from_coo(rows.ravel(), [0, 0, 1, 1], [1, 2, 3, 4]))
    cols = np.array([[0], [0], [1]], np.uint64)
    B = Matrix.ss.import_cooc(rows=[0, 2, 1], cols=cols, values=[1, 2, 3], nrows=3, ncols=2)
    assert entries(B) == entries(Matrix.from_coo([0, 2, 1], cols.ravel(), [1, 2, 3]))


@pytest.mark.skipif("not suitesparse")
def test_ss_export_coo_of_an_iso_udt():
    arr = dtypes.register_anonymous(np.dtype((np.int64, (4,))), "_IsoCooArr")
    rec = dtypes.register_anonymous(np.dtype([("a", np.int64), ("b", np.float64)]), "_IsoCooRec")
    text = np.array([b"abc"], dtypes.register_anonymous(np.dtype("S5"), "_IsoCooText").np_type)
    A = Matrix.ss.import_fullr(values=[[1, 2, 3, 4]], nrows=2, ncols=3, dtype=arr, is_iso=True)
    R = Matrix.ss.import_fullr(
        values=np.array([(1, 2.5)], rec.np_type), nrows=2, ncols=3, is_iso=True
    )
    S = Matrix.ss.import_fullr(values=text, nrows=2, ncols=3, is_iso=True)
    F = Matrix.ss.import_fullr(values=[2.5], nrows=2, ncols=3, is_iso=True)
    E = R[:0, :].new()  # with no entries, the one value is zeros
    cases = [(A, [[1, 2, 3, 4]]), (R, [(1, 2.5)]), (S, [b"abc"]), (F, [2.5]), (E, [(0, 0.0)])]
    for (M, value), method, sort in itertools.product(cases, ["export", "unpack"], [False, True]):
        assert M.ss.is_iso
        info = getattr(M.dup().ss, method)("coo", sort=sort)
        assert info["is_iso"]
        assert info["values"].tolist() == value
        B = Matrix.ss.import_any(**info)
        B.ss.config["format"] = "by_row"  # (to_coo lists in storage order)
        assert B.dtype == M.dtype
        for got, want in zip(B.to_coo(), M.to_coo(), strict=True):
            np.testing.assert_array_equal(got, want)


@pytest.mark.skipif("not suitesparse")
def test_ss_import_values_size():
    # GraphBLAS before 10.5.2 compares the byte size of imported values with the number
    # of entries, not the bytes they need, so it would read past the end of each of these
    match = "have 3 or more elements of dtype FP64, not 1"
    with pytest.raises(ValueError, match=match):
        Matrix.ss.import_csr(
            nrows=2, ncols=2, indptr=[0, 1, 3], col_indices=[0, 0, 1], values=np.ones(1)
        )
    A = Matrix(float, 2, 2)
    with pytest.raises(ValueError, match=match):
        A.ss.pack_csc(indptr=[0, 1, 3], row_indices=[0, 0, 1], values=np.ones(1))
    with pytest.raises(ValueError, match=match):
        Matrix.ss.import_hypercsr(
            nrows=3, ncols=3, rows=[0, 2], indptr=[0, 1, 3], col_indices=[0, 0, 1], values=[1.0]
        )
    with pytest.raises(ValueError, match="have 4 or more elements of dtype FP64, not 3"):
        Matrix.ss.import_fullr(values=np.ones(3), nrows=2, ncols=2)
    with pytest.raises(ValueError, match="have 4 or more elements of dtype FP64, not 2"):
        Matrix.ss.import_bitmapc(bitmap=np.ones((2, 2), bool), values=np.ones(2), nrows=2, ncols=2)
    # The dtype's name is whichever another test gave this anonymous dtype
    match = r"have 2 or more elements of dtype \S+, not 1"
    with pytest.raises(ValueError, match=match):
        Matrix.ss.import_hypercsc(
            nrows=3,
            ncols=3,
            cols=[0, 2],
            indptr=[0, 1, 2],
            row_indices=[0, 1],
            values=np.ones(2),
            dtype="FP64[2]",
        )
    with pytest.raises(ValueError, match=match):
        Matrix.from_dcsr([0, 1], [0, 1, 2], [0, 1], np.ones(2), "FP64[2]")
    with pytest.raises(ValueError, match=r"have 4 or more elements of dtype \S+, not 3"):
        Matrix.ss.import_fullc(values=np.ones((3, 2)), nrows=2, ncols=2, dtype="FP64[2]")
    match = r"values of \S+ in column order must have shape \(nrows, ncols, 2\) for an element"
    with pytest.raises(ValueError, match=match):
        Matrix.ss.import_fullc(values=np.ones((2, 2, 1)), dtype="FP64[2]")
    # A scalar is not a whole element of an array UDT
    with pytest.raises(ValueError, match=r"a scalar does not fill one element of dtype \S+, of"):
        Matrix.ss.import_fullr(values=1.5, nrows=2, ncols=2, dtype="FP64[2]", is_iso=True)
    # A scalar that is one whole element, where more are needed, is too few values
    with pytest.raises(ValueError, match=r"have 4 or more elements of dtype FP64, not 1"):
        Matrix.ss.import_fullr(values=1.5, nrows=2, ncols=2)
    # More entries than indices is an indptr problem. Regression: it was reported as too
    # few values.
    match = "index pointers give 4611686018427387904 entries, more than the number of indices, 1"
    with pytest.raises(ValueError, match=match):
        Matrix.ss.import_csr(nrows=1, ncols=3, indptr=[0, 2**62], col_indices=[0], values=[1.0])
    with pytest.raises(ValueError, match="index pointers give 3 entries, more than the number"):
        Matrix.ss.import_hypercsc(
            nrows=3, ncols=3, cols=[0, 2], indptr=[0, 1, 3], row_indices=[0, 1], values=[1.0]
        )
    # One element is enough for iso
    A = Matrix.ss.import_fullr(values=[7.0], nrows=2, ncols=2, is_iso=True)
    assert A.ss.is_iso
    assert A.to_coo()[2].tolist() == [7.0] * 4
    A = Matrix.ss.import_csr(
        nrows=2,
        ncols=2,
        indptr=[0, 1, 2],
        col_indices=[0, 1],
        values=[1.0, 2.0],
        dtype="FP64[2]",
        is_iso=True,
    )
    assert A.ss.is_iso
    assert A.to_coo()[2].tolist() == [[1.0, 2.0]] * 2


def test_power(A):
    expected = A.dup()
    for i in range(1, 50):
        result = A.power(i).new()
        assert result.isequal(expected)
        expected << A @ expected
    # Test transpose
    expected = A.T.new()
    for i in range(1, 10):
        result = A.T.power(i).new()
        assert result.isequal(expected)
        expected << A.T @ expected
    # Test other semiring
    expected = A.dup()
    for i in range(1, 10):
        result = A.power(i, semiring.min_plus).new()
        assert result.isequal(expected)
        expected << semiring.min_plus(A @ expected)
    # n == 0
    result = A.power(0).new()
    expected = Vector.from_scalar(1, A.nrows, A.dtype).diag()
    assert result.isequal(expected)
    result = A.power(0, semiring.plus_min).new()
    identity = semiring.plus_min[A.dtype].binaryop.monoid.identity
    assert identity != 1
    expected = Vector.from_scalar(identity, A.nrows, A.dtype).diag()
    assert result.isequal(expected)
    # Exceptional
    with pytest.raises(TypeError, match="must be a nonnegative integer"):
        A.power(1.5)
    with pytest.raises(ValueError, match="must be a nonnegative integer"):
        A.power(-1)
    with pytest.raises(ValueError, match="binaryop must be associated with a monoid"):
        A.power(0, semiring.min_first)
    B = A[:2, :3].new()
    with pytest.raises(DimensionMismatch):
        B.power(2)


def test_setdiag():
    A = Matrix(int, 2, 3)
    A.setdiag(1)
    expected = Matrix(int, 2, 3)
    expected[0, 0] = 1
    expected[1, 1] = 1
    assert A.isequal(expected)
    A.setdiag(Scalar.from_value(2), 2)
    expected[0, 2] = 2
    assert A.isequal(expected)
    A.setdiag(3, k=-1)
    expected[1, 0] = 3
    assert A.isequal(expected)
    # List (or array) is treated as dense
    A.setdiag([10, 20], 1)
    expected[0, 1] = 10
    expected[1, 2] = 20
    assert A.isequal(expected)
    # Size 0 diagonals, which does not set anything.
    # This could be valid (esp. given a size 0 vector), but let's raise for now.
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(-1, 3)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(-1, -2)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag([], 3)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(Vector(int, 0), -2)
    # Now we're definitely out of bounds
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(-1, 4)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(-1, -3)
    with pytest.raises(TypeError, match="k must be an integer"):
        A.setdiag(-1, 0.5)
    with pytest.raises(TypeError, match="Bad type for argument `values` in Matrix.setdiag"):
        A.setdiag(object())
    with pytest.raises(DimensionMismatch, match="Dimensions not compatible"):
        A.setdiag([10, 20, 30], 1)
    with pytest.raises(DimensionMismatch, match="Dimensions not compatible"):
        A.setdiag([10], 1)

    # Special care for dimensions of length 0
    A = Matrix(int, 0, 2, name="A")
    A.setdiag(0, 0)
    A.setdiag(0, 1)
    A.setdiag([], 0)
    A.setdiag([], 1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(0, -1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag([], -1)
    A = Matrix(int, 2, 0, name="A")
    A.setdiag(0, 0)
    A.setdiag(0, -1)
    A.setdiag([], 0)
    A.setdiag([], -1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(0, 1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag([], 1)
    A = Matrix(int, 0, 0, name="A")
    A.setdiag(0, 0)
    A.setdiag([], 0)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(0, 1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag([], 1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag(0, -1)
    with pytest.raises(IndexError, match="diagonal is out of range"):
        A.setdiag([], -1)

    A = Matrix(int, 2, 2, name="A")
    expected = Matrix(int, 2, 2, name="expected")
    v = Vector(int, 2, name="v")
    Vector(int, 2)
    v[0] = 1
    A.setdiag(v)
    expected[0, 0] = 1
    assert A.isequal(expected)
    A.setdiag(v, accum=binary.plus)
    expected[0, 0] = 2
    assert A.isequal(expected)
    A.setdiag(10, mask=v.S)
    expected[0, 0] = 10
    assert A.isequal(expected)
    A.setdiag(10, mask=v.S, accum="+")
    expected[0, 0] = 20
    assert A.isequal(expected)
    # Allow mask to be a matrix
    A.setdiag(10, mask=A.S, accum="+")
    expected[0, 0] = 30
    assert A.isequal(expected)
    # Test how to clear or not clear missing elements
    A.clear()
    A.setdiag(99)
    A.setdiag(v)
    expected[0, 0] = 1
    assert A.isequal(expected)
    A.setdiag(99)
    A.setdiag(v, accum="second")
    expected[1, 1] = 99
    assert A.isequal(expected)
    A.setdiag(99)
    A.setdiag(v, mask=v.S)
    assert A.isequal(expected)

    # We handle complemented masks!
    A.clear()
    expected.clear()
    A.setdiag(42, mask=~v.S)
    expected[1, 1] = 42
    assert A.isequal(expected)
    A.setdiag(7, mask=~A.V)
    expected[0, 0] = 7
    assert A.isequal(expected)

    with pytest.raises(DimensionMismatch, match="Matrix mask in setdiag is the wrong "):
        A.setdiag(9, mask=Matrix(int, 3, 3).S)
    with pytest.raises(DimensionMismatch, match="Vector mask in setdiag is the wrong "):
        A.setdiag(10, mask=Vector(int, 3).S)

    A.clear()
    A.resize(2, 3)
    expected.clear()
    expected.resize(2, 3)
    A.setdiag(30, mask=v.S)
    expected[0, 0] = 30
    assert A.isequal(expected)


def test_constructor_rejects_arraylike_first_arg():
    # The first positional argument is the dtype, so data passed there raises a
    # TypeError that points to the from_* constructors, not "Unknown dtype".
    with pytest.raises(TypeError, match="Matrix.*dtype.*from_coo.*from_dense"):
        Matrix([[1, 2], [3, 4]])
    with pytest.raises(TypeError, match="Matrix.*expects a dtype"):
        Matrix(np.zeros((2, 2)))
    # A dtype first works, including a list or tuple dtype spec
    assert Matrix(int, 2, 2).dtype == dtypes.INT64
    assert Matrix("INT64", nrows=2, ncols=2).dtype == dtypes.INT64
    assert Matrix([("x", "i8"), ("y", "f8")], nrows=2, ncols=2).dtype._is_udt
    assert Matrix((np.int32, (2, 2)), nrows=2, ncols=2).dtype._is_udt
    # A bad dtype that is not array-like raises ValueError
    with pytest.raises(ValueError, match="Unknown dtype"):
        Matrix("not_a_dtype", nrows=2, ncols=2)


def test_wrong_kind_mask_on_matrix_raises():
    # A Vector mask on a Matrix output raises TypeError, as a Matrix mask on a Vector
    # output does. Regression: it leaked a raw cffi error ("initializer for ctype
    # 'struct GB_Matrix_opaque'").
    A = Matrix(int, 3, 3)
    A[0, 0] = 1
    v = Vector(int, 3)
    v[0] = 1
    # update path (full-matrix op with a Vector mask)
    C = Matrix(int, 3, 3)
    with pytest.raises(TypeError, match="Mask object must be type Matrix"):
        C(mask=v.S) << A.ewise_mult(A)
    # extract path
    with pytest.raises(TypeError, match="Mask object must be type Matrix"):
        A[:, :].new(mask=v.S)
    # A Matrix mask on a Matrix output works
    C = Matrix(int, 3, 3)
    C(mask=A.S) << A.ewise_mult(A)
    assert C.nvals == A.nvals
    # A Vector input_mask on a Matrix extract works
    m = Vector(bool, 3)
    m[0] = True
    m[2] = True
    assert A[0, [0, 1, 2]].new(input_mask=m.S) is not None


def test_wrong_kind_mask_on_dup_and_full_assign():
    # dup and a whole-object update assign with `C(mask)[...] = A`, so they check the
    # mask too. Regression: a Vector mask reached GrB_Matrix_assign and leaked the same
    # raw cffi error as test_wrong_kind_mask_on_matrix_raises.
    A = Matrix(int, 3, 3)
    A[0, 0] = 1
    v = Vector(bool, 3)
    v[0] = True
    v[1] = True
    err = "Unable to use Vector mask on Matrix assignment to a Matrix"
    with pytest.raises(TypeError, match=err):
        A.dup(mask=v.S)
    C = Matrix(int, 3, 3)
    with pytest.raises(TypeError, match=err):
        C(v.S) << A
    with pytest.raises(TypeError, match=err):
        C(v.V) << A
    with pytest.raises(TypeError, match=err):
        C(~v.S) << A
    with pytest.raises(TypeError, match=err):
        C(v.S)[:, :] << A
    with pytest.raises(TypeError, match=err):
        C[:, :](v.S) << A
    # A Matrix mask on these paths works
    assert A.dup(mask=A.S).isequal(A)
    C(A.S) << A
    assert C.isequal(A)
    # A Vector mask on a Matrix row or column assignment is valid
    w = Vector(int, 3)
    w[0] = 10
    w[2] = 30
    C = Matrix(int, 3, 3)
    C(v.S)[0, :] << w
    assert C.isequal(Matrix.from_coo([0], [0], [10], nrows=3, ncols=3))
    C.clear()
    C(v.S)[:, 0] << w
    assert C.isequal(Matrix.from_coo([0], [0], [10], nrows=3, ncols=3))
    C.clear()
    C[0, :](v.S) << w
    assert C.isequal(Matrix.from_coo([0], [0], [10], nrows=3, ncols=3))
    C.clear()
    C[:, 0](v.S) << w
    assert C.isequal(Matrix.from_coo([0], [0], [10], nrows=3, ncols=3))

    # The check is on the mask's ndim, not its type, so a Vector subclass's mask is
    # caught too
    class _VecSub(Vector):
        pass

    mv = _VecSub(bool, 3)
    mv[0] = True
    with pytest.raises(TypeError, match="Unable to use Vector mask"):
        C(mv.S) << A


def test_new_constructor_misuse_hint():
    # `.new()` resolves expressions; it is neither a constructor nor a method of a
    # Matrix, Vector or Scalar. On an instance, the AttributeError hints at .dup().
    A = Matrix(int, 3, 3)
    v = Vector(int, 3)
    s = Scalar.from_value(5)
    # Class-level access stays a plain AttributeError: hinting it would need
    # a metaclass, and both metaclass choices break something (see
    # test_abc_mixin_subclass).
    for cls in (Matrix, Vector, Scalar):
        with pytest.raises(AttributeError, match="has no attribute 'new'"):
            cls.new
    # Instance-level misuse: A.new() -> hint .dup()
    for obj in (A, v, s):
        with pytest.raises(AttributeError, match=r"has no attribute 'new'.*\.dup\(\)"):
            obj.new
    # Another missing attribute gets the plain AttributeError (no hint)
    with pytest.raises(AttributeError, match="has no attribute 'frobnicate'"):
        A.frobnicate
    assert not hasattr(A, "new")
    assert not hasattr(Matrix, "new")


def test_abc_mixin_subclass():
    # BaseType has no metaclass. One derived from `type` (to hint at class-level
    # misuse) would break abc mixins with "metaclass conflict", and one derived from
    # ABCMeta adds attributes to Matrix, which the test_expr_is_like_* tests report.
    import collections.abc

    class SizedMatrix(Matrix, collections.abc.Sized):
        def __len__(self):
            return self.nvals

    assert issubclass(SizedMatrix, collections.abc.Sized)
    A = SizedMatrix(int, 2, 3)
    assert isinstance(A, collections.abc.Sized)
    assert len(A) == 0
    A[0, 1] = 5
    A[1, 2] = 6
    assert len(A) == 2


def test_matrix_subclass_repr():
    # The repr is a Matrix's but for the type's name. Regression: it took the
    # TransposedMatrix branch for any type that is not exactly Matrix.
    class SubMatrix(Matrix):
        pass

    A = SubMatrix(int, 2, 3, name="A")
    B = Matrix(int, 2, 3, name="A")
    A[0, 1] = B[0, 1] = 5

    def words(M):
        return [word for word in repr(M).split() if set(word) != {"-"}]

    for a, b in [(A, B), (A.S, B.S), (~A.V, ~B.V)]:
        assert words(a) == [word.replace("gb.Matrix", "gb.SubMatrix") for word in words(b)]
        assert a._repr_html_() == b._repr_html_().replace("gb.Matrix", "gb.SubMatrix")
    assert type(A.T) is gb.core.matrix.TransposedMatrix
    assert repr(A.T) == repr(B.T)
    assert A.T._repr_html_() == B.T._repr_html_()


def test_matrix_repr_coo_form():
    """A Matrix sparse enough for the COO form shows its first entries on every backend.

    The vanilla backend has no ``ss.head``, so this catches a COO form that calls it. The
    comparison skips the header, which names the format only on suitesparse.
    """
    pd = pytest.importorskip("pandas")
    A = Matrix.from_coo(
        [300, 300, 500, 600, 700],
        [400, 200, 500, 100, 900],
        [1, 2, 3, 4, 5],
        nrows=1000,
        ncols=1000,
    )
    with pd.option_context("display.max_rows", 4, "display.min_rows", 2):
        for x, vals in [(A, ["2", "1"]), (A.V, ["1", "1"]), (~A.S, ["0", "0"])]:
            assert repr(x).split("-\n", 1)[1] == (
                "     row  col  val\n"
                f"0    300  200    {vals[0]}\n"
                f"1    300  400    {vals[1]}\n"
                "...  ...  ...  ..."
            )
            assert "<td>300</td>" in x._repr_html_()
        # A.T shows A's first entries, so it is sorted by column (A's rows)
        assert repr(A.T).split("-\n", 1)[1] == (
            "     row  col  val\n"
            "0    200  300    2\n"
            "1    400  300    1\n"
            "...  ...  ...  ..."
        )


@pytest.mark.skipif("not suitesparse")
def test_subclass_error_text():
    # An error's text comes from GrB_<type name>_error, and a subclass has none of its own.
    # Regression: it said "Unable to get the error string for type SubMatrix", asking for
    # a bug report.
    class SubMatrix(Matrix):
        pass

    class SubVector(Vector):
        pass

    class Context:  # a user's class that shares a GraphBLAS type's name
        pass

    class ContextVector(Context, Vector):
        pass

    for base, sub, shape in [
        (Matrix, SubMatrix, (2, 3)),
        (Vector, SubVector, (3,)),
        (Vector, ContextVector, (3,)),
    ]:
        texts = []
        for cls in [base, sub]:
            x = cls(int, *shape)
            x.ss.export(give_ownership=True)  # leaves no GraphBLAS object, so clear fails
            with pytest.raises(gb.exceptions.NullPointer) as exc_info:
                x.clear()
            texts.append(str(exc_info.value))
        assert texts[0] == texts[1], texts


@pytest.mark.skipif("not suitesparse")
def test_transposed_error_text():
    # GraphBLAS has no transposed type, so an error on A.T is reported against A.
    # Regression: it said "Unable to get the error string for type TransposedMatrix",
    # asking for a bug report.
    A = Matrix(int, 2, 3)
    A.ss.export(give_ownership=True)  # leaves no GraphBLAS object, so these calls fail
    with pytest.raises(gb.exceptions.NullPointer) as expected:
        A.wait()
    for func in [A.T.wait, lambda: repr(A.T)]:
        with pytest.raises(gb.exceptions.NullPointer) as exc_info:
            func()
        assert str(exc_info.value) == str(expected.value)


def test_transpose_hint():
    # transpose is not a method here, so the AttributeError points to the .T property
    A = Matrix(int, 3, 3)
    v = Vector(int, 3)
    with pytest.raises(AttributeError, match=r"has no attribute 'transpose'.*\.T"):
        A.transpose
    with pytest.raises(AttributeError, match=r"has no attribute 'transpose'.*\.T"):
        v.transpose
    # .T still works
    assert A.T.shape == (3, 3)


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
    x = Matrix.from_coo([0, 0], [0, 1], [3, 3], dtype, nrows=1, ncols=2)
    with pytest.raises(ValueError, match="strict ordering"):
        x.ss.sort(op)
    if supports_udfs and dtype == "INT64":  # numpy's name for le, a UDF without mapnumpy
        with pytest.raises(ValueError, match="strict ordering"):
            x.ss.sort(binary.numpy.less_equal)


@pytest.mark.skipif("not suitesparse")
def test_ss_sort_strict_orderings():
    # lt and gt (also by their numpy names, or typed for another type) sort, as do islt and
    # isgt on BOOL values, and so does an op of the user's own
    x = Matrix.from_coo([0, 0], [0, 1], [3, 1], "INT64", nrows=1, ncols=2)
    for op in [binary.lt, binary.lt["FP64"]]:
        assert x.ss.sort(op)[0].isequal(x.ss.sort()[0])
    if supports_udfs:  # numpy's names, which are UDFs without mapnumpy
        assert x.ss.sort(binary.numpy.less)[0].isequal(x.ss.sort()[0])
        assert x.ss.sort(binary.numpy.greater)[0].isequal(x.ss.sort(binary.gt)[0])

        def less(a, b):  # pragma: no cover (numba)
            return a < b

        op = binary.register_anonymous(less, "less_for_sort")
        assert x.ss.sort(op)[0].isequal(x.ss.sort()[0])
    b = Matrix.from_coo([0, 0, 0], [0, 1, 2], [True, False, True], nrows=1, ncols=3)
    assert b.ss.sort(binary.islt)[0].isequal(b.ss.sort(binary.lt)[0])
    assert b.ss.sort(binary.isgt)[0].isequal(b.ss.sort(binary.gt)[0])

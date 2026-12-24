"""Updates that are wrong, or crash, without the workarounds in core/suitesparse_bugs.py."""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import graphblas as gb
from graphblas import (
    Matrix,
    Scalar,
    Vector,
    agg,
    backend,
    binary,
    dtypes,
    indexbinary,
    indexunary,
    monoid,
    select,
    semiring,
    unary,
)
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import base
from graphblas.core.operator.indexbinary import _has_idxbinop
from graphblas.core.utils import libget
from graphblas.exceptions import DimensionMismatch, DomainMismatch, EmptyObject

from .conftest import op_items, skip_on_emscripten, skip_without_jit

suitesparse = backend == "suitesparse"
needs_udfs = pytest.mark.skipif(not supports_udfs, reason="requires Numba")


@pytest.mark.parametrize("dtype", ["FP32", "FP64", "FC32", "FC64"])
def test_negative_zero_in_value_mask(dtype):
    """-0.0 in a value mask is false, as 0.0 is, and NaN is true.

    Without the workaround, -0.0 is true in most of these updates if the mask is a Vector, or a
    Matrix stored by row or by column as the output is.
    """
    if dtype not in vars(dtypes):
        pytest.skip("no complex dtypes")
    values = np.array([-0.0, 0.0, 1, np.nan, -2, -0.0, 0.0, 3, -0.0])
    if dtype[1] == "C":
        values = np.array(
            [
                complex(-0.0, 0.0),
                complex(0.0, -0.0),
                complex(-0.0, 1.0),
                complex(np.nan, -0.0),
                complex(1.0, -0.0),
                complex(-0.0, -0.0),
                0,
                complex(0.0, np.nan),
                complex(-0.0, -0.0),
            ]
        )
    n = len(values)
    v = Vector.from_coo(range(n), values, dtype)
    is_true = Vector.from_coo(range(n), [False, False, True, True, True, False, False, True, False])
    rows, cols = np.divmod(np.arange(0, n * n, 2), n)  # every other element
    A = Matrix.from_coo(rows, cols, values[(rows + cols) % n], dtype, nrows=n, ncols=n)
    A_is_true = Matrix.from_coo(rows, cols, is_true.to_dense()[(rows + cols) % n], nrows=n, ncols=n)
    B = Matrix.from_coo(rows, cols, 1 + rows, nrows=n, ncols=n)
    u = B[0, :].new()
    other = Vector.from_coo([0, 1, 2], [True, False, True], size=n)
    C = Matrix.from_coo(rows, (cols + 1) % n, 7, nrows=n, ncols=n)

    both = [  # updates of a Vector or a Matrix
        lambda y, m, x: y(m) << 1,
        lambda y, m, x: y(~m, replace=True) << 1,
        lambda y, m, x: y(m, binary.plus) << 1,
        lambda y, m, x: y(m) << x,
        lambda y, m, x: y(~m) << x.apply(unary.ainv),
        lambda y, m, x: y(m, binary.plus, replace=True) << x.select("==", 1),
        lambda y, m, x: y(m) << binary.plus(x | x),
        lambda y, m, x: y(~m, binary.plus) << binary.times(x & x),
        lambda y, m, x: y(m.new().S) << x,
        lambda y, m, x: y(m.new(complement=True).S) << x,
        lambda y, m, x: y(m).__delitem__(...),
        lambda y, m, x: y << y.dup(mask=m),
        lambda y, m, x: y << x.select(m),
        lambda y, m, x: y << x.select(~m),
    ]
    vector_updates = [
        lambda y, m, x: y(m).__setitem__(5, 3),
        lambda y, m, x: y(m).__setitem__(2, 3),
        lambda y, m, x: y(m).__setitem__(slice(0, 6), 3),
        lambda y, m, x: y[:](m) << x,
        lambda y, m, x: y(m & other.V) << x,
        lambda y, m, x: y(m | other.V) << x,
        lambda y, m, x: y(~m & other.V) << x,
        lambda y, m, x: y(m | ~other.S) << x,
        lambda y, m, x: y(m) << semiring.plus_times(B @ x),
        lambda y, m, x: y(~m) << semiring.plus_times(x @ B),
        lambda y, m, x: y(m) << B.reduce_rowwise(monoid.plus),
        lambda y, m, x: y(m) << B.reduce_rowwise(agg.mean),
        lambda y, m, x: y(m) << B[1, :],
        lambda y, m, x: y(input_mask=m) << x[:],
        lambda y, m, x: y << x[::-1].new(input_mask=m),
    ]
    matrix_updates = [
        lambda y, m, x: y(m).__setitem__((0, 0), 3),
        lambda y, m, x: y(m).__setitem__((0, 2), 3),
        lambda y, m, x: y(m).__setitem__((slice(0, 5), [2, 1, 0]), 3),
        lambda y, m, x: y(m) << semiring.plus_times(x @ x),
        lambda y, m, x: y(~m) << semiring.plus_times(x @ x.T),
        lambda y, m, x: y(m) << x.T,
        lambda y, m, x: y(m) << x[::-1, :],
        lambda y, m, x: y(m) << u.outer(u),
    ]
    row_updates = [  # the mask is a Vector and the output a Matrix
        lambda y, m, x: y(m).__setitem__((1, slice(None)), x),
        lambda y, m, x: y(m).__setitem__((slice(None), 1), x),
        lambda y, m, x: y[1, :](m) << 3,
        lambda y, m, x: y[:, 1](~m) << 3,
        lambda y, m, x: y.setdiag(x, mask=m),
    ]
    by_column = [Matrix.from_csc(*x.to_csc(), nrows=n) for x in [C, A, A_is_true]]
    cases = [
        (both + vector_updates, C[1, :].new(), v, is_true, u),
        (both + matrix_updates, C, A, A_is_true, B),
        (both + matrix_updates, by_column[0], A, A_is_true, B),
        (both + matrix_updates, C, *by_column[1:], B),
        (row_updates, C, v, is_true, u),
        (row_updates, by_column[0], v, is_true, u),
        # Every value is -0.0, and stored once
        (both, C, B.apply(binary.second, right=-0.0).new(dtype), binary.ne(B & B).new(), B),
    ]
    for updates, output, mask, bool_mask, x in cases:
        for i, update in enumerate(updates):
            result, expected = output.dup(), output.dup()
            update(result, mask.V, x)
            update(expected, bool_mask.V, x)
            assert result.isequal(expected), i


def test_negative_zero_in_value_mask_that_is_an_operand():
    """A value mask with -0.0 can also be the output, or an input."""
    indices = [10, 50, 90]
    v = Vector.from_coo(indices, [-0.0, 0.0, 2.0], size=100)
    w = v.dup()
    w(w.V) << w.apply(unary.ainv)
    assert_array_equal(w.to_coo()[1], [0, 0, -2])
    assert_array_equal(np.signbit(w.to_coo()[1]), [True, False, True])
    w = v.dup()
    w(w.V, replace=True) << binary.plus(w | w)
    assert w.isequal(Vector.from_coo([90], 4.0, size=100))
    w = v.dup()
    w(~w.V) << 5
    assert w[90].new() == 2
    assert w.reduce().new() == 99 * 5 + 2
    w = Vector(float, 100)
    w(v.V) << v
    assert w.isequal(Vector.from_coo([90], 2.0, size=100))
    w = Vector(float, 100)
    w[::2] = 1
    v = Vector.from_coo([10], [-0.0], size=100)
    w(v.V) << v
    assert w[10].new() == 1


def test_value_mask_with_floats_is_cast():
    """The copy of a value mask is an ordinary call. Other masks are used as they are."""
    v = Vector.from_coo([0, 1], [0.0, 1.0], name="v")
    w = Vector(int, 2, name="w")

    def get_calls(update, mask):
        with gb.Recorder() as rec:
            update(mask)
        return [call for call in rec.data if not call.startswith("GrB_Scalar_")]  # 1 may be one

    for update in [lambda m: w(m) << 1, lambda m: w(m) << v]:
        new, apply, assign = get_calls(update, v.V)
        name = new.split("&")[1].split(",")[0]
        assert apply == f"GrB_Vector_apply({name}, NULL, NULL, GrB_IDENTITY_BOOL, v, NULL);"
        assert f"(w, {name}, NULL, " in assign
        for mask in [v.S, ~v.S, v.dup(int).V, v.dup(bool).V]:
            assert len(get_calls(update, mask)) == 1
        # GraphBLAS has no value mask of a user-defined type, not even of one that is a float
        for dtype in [np.float16, np.dtype([("x", np.float64)])]:
            u = Vector(dtype, 2)
            assert len(get_calls(update, u.S)) == 1
            with pytest.raises(DomainMismatch):
                update(u.V)


def test_value_mask_with_floats_that_is_an_operand_is_copied_once():
    """Other workarounds copy a mask that is also an input or the output. A cast is enough."""
    v = Vector.from_coo([1], [-0.0], size=3)  # see _ignores_mask_value
    w = Vector(float, 3)
    A = Matrix.from_coo([0, 1], [0, 1], [-0.0, 2.0], nrows=3, ncols=3)  # see _copy_output
    A.wait()
    B = A.dup()
    for update in [
        lambda: w(v.V) << v,
        lambda: w(v.V) << binary.second(v | v),
        lambda: w(~v.V) << v,
        lambda: A(A.V, replace=True) << binary.plus(A & B),
    ]:
        with gb.Recorder() as rec:
            update()
        assert sum("_new(" in call or "_dup(" in call for call in rec.data) == 1
    assert w.isequal(Vector.from_coo([1], [-0.0], size=3))
    assert A.isequal(Matrix.from_coo([1], [1], [4.0], nrows=3, ncols=3))


def test_negative_zero_in_value_mask_that_is_a_view():
    """The mask can be a Vector as a Matrix, or a Matrix as a Vector."""
    v = Vector.from_coo([0, 1, 2], [-0.0, 0.0, 2.0], size=4)
    A = Matrix(int, 4, 1)
    A(v._as_matrix().V) << 1
    assert A.isequal(Matrix.from_coo([2], [0], [1], nrows=4, ncols=1))
    A(~v._as_matrix().V) << A.apply(unary.ainv)
    assert A.isequal(Matrix.from_coo([2], [0], [1], nrows=4, ncols=1))
    w = Vector(int, 4)
    w(~A.dup(float).apply(unary.ainv).new()._as_vector().V) << 1
    assert w.isequal(Vector.from_coo([0, 1, 3], [1, 1, 1], size=4))
    w(v._as_matrix()._as_vector().V, replace=True) << 2
    assert w.isequal(Vector.from_coo([2], [2], size=4))
    with pytest.raises(AttributeError):
        A.T.V


def test_ewise_into_iso_output():
    """An element-wise update into an output whose values are all equal gives every result."""
    x = np.array([1.0, 2, 3, 4])
    y = np.array([20.0, 22, 24, 26])
    for cls, shape in [(Vector, (4,)), (Matrix, (2, 2))]:
        a = cls.from_dense(x.reshape(shape))
        b = cls.from_dense(y.reshape(shape))
        for expr in [
            a.ewise_add(b, binary.minus),
            a.ewise_mult(b, binary.minus),
            a.ewise_union(b, binary.minus, 0, 0),
            a - b,
        ]:
            c = cls.from_scalar(7.0, *shape)
            c << expr
            assert_array_equal(c.to_dense(), (x - y).reshape(shape))
        # An output that is also an input keeps its values for the call
        c = cls.from_scalar(7.0, *shape)
        c << b.ewise_add(c, binary.minus)
        assert_array_equal(c.to_dense(), (y - 7).reshape(shape))
        # A call that fails leaves the output as it was
        c = cls.from_scalar(7.0, *(n + 1 for n in shape))
        with pytest.raises(DimensionMismatch):
            c << a.ewise_add(b)
        assert c.isequal(cls.from_scalar(7.0, *c.shape))
        c = cls.from_scalar(7.0, *shape)
        with pytest.raises(EmptyObject):
            c << a.ewise_union(b, binary.minus, Scalar(float), 0)
        assert c.isequal(cls.from_scalar(7.0, *shape))
        with pytest.raises(ValueError, match="bad_option"):
            c(bad_option=1) << a.ewise_add(b)
        assert c.isequal(cls.from_scalar(7.0, *shape))
    A = Matrix.from_dense(x.reshape(2, 2))
    C = Matrix.from_scalar(7.0, 2, 2)
    C << A.T.ewise_mult(A, binary.minus)
    assert_array_equal(C.to_dense(), [[0, 1], [-1, 0]])
    C << 7
    C << C.T.ewise_add(A, binary.minus)
    assert_array_equal(C.to_dense(), [[6, 5], [4, 3]])


@pytest.mark.parametrize("dtype", [bool, int, float])
@pytest.mark.parametrize("replace", [False, True])
def test_value_mask_that_selects_every_element(dtype, replace):
    """If all values of ``m`` are false, ``~m.V`` is no mask, and has the bugs of no mask."""
    x = np.array([1.0, 2, 3, 4])
    y = np.array([20, 22, 24, 26])
    for cls, shape in [(Vector, (4,)), (Matrix, (2, 2))]:
        a = cls.from_dense(x.reshape(shape))
        b = cls.from_dense(y.reshape(shape).astype(float))
        no_entries = cls(dtype, *shape)
        no_entries[...] = 1
        no_entries.clear()
        few_entries = cls(dtype, *shape)
        few_entries[0 if cls is Vector else (0, 0)] = 0
        for mask in [cls.from_scalar(0, *shape, dtype=dtype), few_entries, no_entries, None]:
            for expr in [
                a.ewise_add(b, binary.minus),
                a.ewise_mult(b, binary.minus),
                a.ewise_union(b, binary.minus, 0, 0),
            ]:
                c = cls.from_scalar(0.0, *shape)
                m = c if mask is None else mask
                c(~m.V, replace=replace) << expr
                assert_array_equal(c.to_dense(), (x - y).reshape(shape))
        # A UDT cannot be a value mask
        c = cls.from_scalar(7.0, *shape)
        m = cls.from_scalar([0, 0], *shape, dtype="INT64[2]")
        with pytest.raises(DomainMismatch):
            c(~m.V, replace=replace) << a.ewise_add(b)
        assert c.isequal(cls.from_scalar(7.0, *shape))
    # Accumulate a product of mixed types
    A = Matrix.from_dense(x.reshape(2, 2))
    v = Vector.from_dense(y[:2])
    w = Vector.from_dense(x[:2])
    m = Vector.from_scalar(0, 2, dtype=dtype)
    w(~m.V, binary.plus, replace=replace) << semiring.plus_times(A @ v)
    assert_array_equal(w.to_dense(), [65, 150])


@pytest.mark.parametrize("kind", ["S", "V"])
@pytest.mark.parametrize("dtype", [bool, int, float])
@pytest.mark.parametrize("all_true", [True, False])
@pytest.mark.parametrize("replace", [True, False])
def test_full_mask_with_accum(kind, dtype, all_true, replace):
    """``C(mask, accum) << A`` is right when the mask stores a value at every position.

    Without the workaround, this test crashes the process instead of failing.
    """
    n = 100  # It segfaults if a row of the mask has more than 32 times the entries of A's
    values = np.ones(n, dtype)
    if dtype is float:
        values[7] = np.nan  # true, as a mask value
    if not all_true:
        values[5] = 0
    M = Matrix.from_coo([0] * n, range(n), values, nrows=1, ncols=n)
    M, m = getattr(M, kind), getattr(M[0, :].new(), kind)
    C = Matrix.from_coo([0, 0, 0], [0, 5, 99], [1, 1, 1], nrows=1, ncols=n)
    A = Matrix.from_coo([0, 0, 0], [5, 7, 99], [2, 2, 2], nrows=1, ncols=n)
    expected = Matrix.from_coo([0] * 4, [0, 5, 7, 99], [1, 3, 2, 3], nrows=1, ncols=n)
    only_A = A.dup()
    if kind == "V" and not all_true:
        del only_A[0, 5]
        del expected[0, 5]
        if not replace:
            expected[0, 5] = 1
    args = {"accum": binary.plus, "replace": replace}
    updates = [
        lambda D: D(M, **args).update(A),
        lambda D: D(M, **args).update(A.apply(binary.plus, right=0)),
        lambda D: D[:, :](M, **args).update(A),
        lambda D: D(m, **args)[0, :].update(A[0, :].new()),
        lambda D: D[0, :](m, **args).update(A[0, :].new()),
    ]
    for update in updates:
        D = C.dup()
        update(D)
        assert D.isequal(expected)
        D = Matrix(int, 1, n)
        update(D)
        assert D.isequal(only_A)
    w = C[0, :].new()
    w(m, **args) << A[0, :].new()
    assert w.isequal(expected[0, :].new())
    # A complemented mask is left as it is
    D = C.dup()
    D(~M.parent.S, binary.plus) << A
    assert D.isequal(C)


@pytest.mark.parametrize("kind", ["S", "V"])
@pytest.mark.parametrize("full_output", [False, True])
def test_full_input_with_mask_and_accum(kind, full_output):
    """``C(mask, accum) << A`` is right when A stores a value at every position.

    Without the workaround, this test crashes the process in SuiteSparse:GraphBLAS 9.3.1.
    """
    n = 100  # It segfaults if a row of A has more than 32 times the entries of the mask's
    X = np.arange(n * n).reshape(n, n)
    in_mask = np.zeros((n, n), bool)
    in_mask[[0, 0, 2], [1, 5, 3]] = True
    in_row = in_mask & (np.arange(n) == 0)[:, None]
    rows, cols = np.nonzero(np.ones((n, n), bool) if full_output else np.eye(n, k=1, dtype=bool))
    A = Matrix.from_dense(X)
    M = Matrix.from_coo(*np.nonzero(in_mask), 1, nrows=n, ncols=n)
    C = Matrix.from_coo(rows, cols, 1000, nrows=n, ncols=n)
    M, m = getattr(M, kind), getattr(M[0, :].new(), kind)
    a = A[0, :].new()
    index = list(range(1, n))
    for update, selected, values in [
        (lambda D: D(M, binary.plus).update(A), in_mask, X),
        (lambda D: D(M, binary.plus).update(A.T), in_mask, X.T),
        (lambda D: D(M, binary.plus).update(A[:, :]), in_mask, X),
        (lambda D: D[:, :](M, binary.plus).update(A), in_mask, X),
        (lambda D: D(M, binary.plus)[0, index].update(a[index].new()), in_row, X),
        (lambda D: D(m, binary.plus)[0, :].update(a), in_row, X),
        (lambda D: D[0, :](m, binary.plus).update(a), in_row, X),
    ]:
        D = C.dup()
        update(D)
        assert_array_equal(D.to_dense(fill_value=0), C.to_dense(fill_value=0) + selected * values)
        assert D.nvals == np.count_nonzero(selected | (C.to_dense(fill_value=0) != 0))
    c = C[0, :].new()
    expected = c.to_dense(fill_value=0) + in_mask[0] * X[0]
    for update in [
        lambda d: d(m, binary.plus).update(a),
        lambda d: d[:](m, binary.plus).update(a),
        lambda d: d(m, binary.plus)[index].update(a[index].new()),
    ]:
        d = c.dup()
        update(d)
        assert_array_equal(d.to_dense(fill_value=0), expected)


@pytest.mark.parametrize("kind", ["S", "V"])
def test_full_input_into_empty_output(kind):
    """``C(mask, accum, replace=True) << A`` is right when A is full and C is empty.

    Without the workaround, this test crashes the process in SuiteSparse:GraphBLAS 9.3.1.
    """
    n = 100
    A = Matrix.from_dense(np.arange(n * n).reshape(n, n))
    M = Matrix.from_coo([0, 0, 2], [1, 5, 3], 1, nrows=n, ncols=n)
    C = Matrix(int, n, n)
    C(getattr(M, kind), binary.plus, replace=True) << A
    assert C.isequal(Matrix.from_coo([0, 0, 2], [1, 5, 3], [1, 5, 203], nrows=n, ncols=n))
    c = Vector(int, n)
    c(getattr(M[0, :].new(), kind), binary.plus, replace=True) << A[0, :].new()
    assert c.isequal(Vector.from_coo([1, 5], [1, 5], size=n))


def test_full_udt_mask_with_accum():
    udt = dtypes.register_anonymous(np.dtype([("full_mask", np.int32)]))
    M = Matrix.from_dense(np.ones((1, 3), udt.np_type), dtype=udt)
    with pytest.raises(DomainMismatch, match="cannot be typecast to boolean"):
        Matrix(int, 1, 3)(M.V, binary.plus) << Matrix(int, 1, 3)


def test_combine_over_empty_dimension():
    """Reducing or multiplying over a dimension of size 0 gives no entries for iso operands.

    Accumulating the empty result leaves the output alone, with or without a mask.
    """
    A = Matrix("UINT8", nrows=3, ncols=0)
    A[...] = 5
    B = Matrix("UINT8", nrows=0, ncols=4)
    B[...] = 5
    v = Vector("UINT8", size=0)
    v[...] = 5
    if suitesparse:
        assert all(x.ss.is_iso for x in [A, B, v])
    aggs = [aggr for _, aggr in op_items(agg) if isinstance(aggr, agg.Aggregator)]
    for M, rowwise in [(A, True), (A.T, False), (B, False), (B.T, True)]:
        reduce = M.reduce_rowwise if rowwise else M.reduce_columnwise
        size = M.nrows if rowwise else M.ncols
        for op in [monoid.plus, binary.max, *aggs]:
            w = reduce(op).new()
            assert w.size == size
            assert w.nvals == 0
    assert A.mxv(v).new().isequal(Vector("UINT8", 3))
    assert (A @ v).new().isequal(Vector("UINT8", 3))
    assert (A @ B).new().isequal(Matrix("UINT8", 3, 4))
    assert semiring.min_plus(B.T @ A.T).new().isequal(Matrix("UINT8", 4, 3))
    w = Vector.from_coo([0], [7], dtype="UINT8", size=3)
    w(binary.plus) << A.reduce_rowwise(monoid.plus)
    w(binary.plus) << A @ v
    assert w.isequal(Vector.from_coo([0], [7], dtype="UINT8", size=3))
    C = Matrix.from_coo([0], [0], [10], dtype="UINT8", nrows=3, ncols=4)
    C(binary.plus) << A @ B
    assert C.isequal(Matrix.from_coo([0], [0], [10], dtype="UINT8", nrows=3, ncols=4))
    # Without the workaround, these raise DimensionMismatch, also if the operands are not iso
    for M in [A, Matrix("UINT8", nrows=3, ncols=0)]:
        w = Vector.from_scalar(1, 3, "UINT8")
        w(w.S, binary.plus) << M.reduce_rowwise()
        assert w.isequal(Vector.from_scalar(1, 3, "UINT8"))
        C = Matrix.from_scalar(1, 3, 4, "UINT8")
        C(C.S, binary.plus) << M @ B
        assert C.isequal(Matrix.from_scalar(1, 3, 4, "UINT8"))


def test_sum_of_an_empty_product():
    """The product with an operand that has no entries has no rows or columns to sum.

    Without the workaround, the sums have a 0 for each row or column of the other operand that
    has entries, for some hypersparse operands.
    """
    A = Matrix.from_coo([2, 5], [0, 0], [10, 20], nrows=32, ncols=1)
    empty = Matrix(int, 1, 3)
    if suitesparse:
        A = Matrix.ss.import_any(**A.ss.export("hypercsr"))
        empty = Matrix.ss.import_any(**empty.ss.export("hypercsc"))
    for C in [
        A.mxm(empty).new(),
        empty.T.mxm(A.T).new().T.new(),
        A.mxm(empty, semiring.any_pair).new(),
        A.kronecker(empty).new(),
    ]:
        assert C.nvals == 0
        assert C.reduce_rowwise().new().nvals == 0
        assert C.reduce_rowwise(agg.count).new().nvals == 0
        assert C.mxv(Vector.from_dense([1, 1, 1])).new().nvals == 0
    C = Matrix.from_coo([0], [0], [7], nrows=32, ncols=3)
    C(binary.plus) << A.mxm(empty)
    assert C.isequal(Matrix.from_coo([0], [0], [7], nrows=32, ncols=3))
    C << A.mxm(empty)
    assert C.nvals == 0
    assert C.reduce_rowwise().new().nvals == 0


def test_combine_vectors_over_empty_dimension():
    """``v @ A`` and ``v @ w`` over a size of 0 give no entries for iso operands.

    Accumulating the empty result leaves the output alone.
    """
    v = Vector("UINT8", size=0)
    v[...] = 5
    A = Matrix("UINT8", nrows=0, ncols=4)
    A[...] = 5
    C = Matrix("UINT8", nrows=4, ncols=0)
    C[...] = 5
    assert v.vxm(A).new().isequal(Vector("UINT8", 4))
    assert (v @ A).new().isequal(Vector("UINT8", 4))
    assert (v @ C.T).new().isequal(Vector("UINT8", 4))
    assert v.inner(v).new().is_empty
    assert (v @ v).new().is_empty
    w = Vector.from_coo([0], [7], dtype="UINT8", size=4)
    w(binary.plus) << v @ A
    assert w.isequal(Vector.from_coo([0], [7], dtype="UINT8", size=4))


def test_wrong_shapes_raise():
    """No workaround accepts a mask or an operand of the wrong shape, or changes the output then."""
    v = Vector.from_dense([1.0, 2, 3])
    A = Matrix.from_dense(np.arange(9.0).reshape(3, 3))
    m = Vector.from_dense([True, True])
    M = Matrix.from_dense([[True, True], [True, True], [True, True]])
    for x, masks, exprs in [
        (v, [m.S, m.V], [v, v.apply(unary.ainv), v.ewise_mult(v), A.mxv(v), A.reduce_rowwise()]),
        (A, [M.S, M.V], [A, A.apply(unary.ainv), A.ewise_mult(A), A.mxm(A), A.T]),
    ]:
        for args in [(mask, *accum) for mask in masks for accum in [(), (binary.plus,)]]:
            for expr in exprs:
                y = x.dup()
                with pytest.raises(DimensionMismatch):
                    y(*args) << expr
                assert y.isequal(x)
            y = x.dup()
            with pytest.raises(DimensionMismatch):
                y(*args)[...] << 1
            with pytest.raises(DimensionMismatch):
                y[...](*args) << x
            with pytest.raises(DimensionMismatch):
                y[...](*args) << 1
            assert y.isequal(x)
    for mask, index in itertools.product([m.S, m.V], [(0, slice(None)), (slice(None), 0)]):
        C = A.dup()
        with pytest.raises(DimensionMismatch):
            C(mask, binary.plus)[index] << v
        with pytest.raises(DimensionMismatch):
            C[index](mask, binary.plus) << v
        assert C.isequal(A)
    empty = Matrix(float, 2, 3)
    for x, y in [(A, empty), (empty, empty), (empty.T, A)]:
        with pytest.raises(DimensionMismatch):
            x.mxm(y).new()
    with pytest.raises(DimensionMismatch):
        Matrix(float, 3, 0).mxv(v).new()


def test_wrong_types_raise():
    """No workaround accepts an operator that does not fit its operands, or changes the output."""
    dtype = dtypes.register_anonymous(np.dtype([("x", np.int32), ("y", np.float64)]))
    A = Matrix.from_dense(np.arange(9).reshape(3, 3))
    U = Matrix(dtype, 3, 3)
    v = Vector(int, 0)
    plus = binary.plus["INT64"]
    plus_times = semiring.plus_times["INT64"]
    for expr in [
        U.mxm(A, plus_times),
        U.T.mxm(A, plus_times),
        A.mxm(U, plus_times),
        U.kronecker(A, plus),
        Matrix(dtype, 3, 0).mxv(v, plus_times),
        v.vxm(Matrix(dtype, 0, 3), plus_times),
        Matrix(dtype, 3, 0).reduce_rowwise(monoid.plus["INT64"]),
        Vector(dtype, 0).inner(v, plus_times),
    ]:
        with pytest.raises(DomainMismatch):
            expr.new()
    # These ignore the operand that does not fit
    assert U.mxm(A, semiring.plus_pair["INT64"]).new().nvals == 0
    assert A.mxm(U, semiring.plus_first["INT64"]).new().nvals == 0
    assert Vector(dtype, 0).inner(v, semiring.plus_second["INT64"]).new().is_empty

    u = Vector.from_scalar((1, 2.0), 3, dtype)
    U[...] = (1, 2.0)
    for x, y in [(Vector.from_dense([1, 2, 3]), u), (A, U), (A, U.T)]:
        exprs = [x.ewise_mult(y, plus)]
        if suitesparse:
            exprs.append(x.ewise_union(x, plus, Scalar.from_value((1, 2.0), dtype), 0))
        for expr in exprs:
            z = type(x)(int, *x.shape)
            z[...] = 5  # iso-valued
            expected = z.dup()
            with pytest.raises(DomainMismatch):
                z << expr
            assert z.isequal(expected)
    x = Vector.from_coo([0, 2], [1, 3], size=3)
    z = Vector.from_scalar(5, 3)
    z << x.ewise_mult(u, binary.first["INT64"])  # ignores the UDT
    assert z.isequal(x)


def test_apply_does_not_change_its_input():
    """``C(M.S) << A.apply(op)`` leaves A alone when its indices are unsorted.

    Those of a new product can be, but not in blocking mode, so this imports them.
    """
    A = Matrix.from_dcsr([0], [0, 3], [2, 0, 4], [-4, 1, 1], nrows=99, ncols=99)
    C = Matrix.from_coo([0, 0, 1], [0, 2, 3], 7, nrows=99, ncols=99)
    M = Matrix.from_coo([0, 0], [0, 1], True, nrows=99, ncols=99)
    C(M.S) << A.apply(unary.ainv)
    assert A.isequal(Matrix.from_coo([0, 0, 0], [0, 2, 4], [1, -4, 1], nrows=99, ncols=99))
    assert C.isequal(Matrix.from_coo([0, 0, 1], [0, 2, 3], [-1, 7, 7], nrows=99, ncols=99))


@pytest.mark.skipif(not supports_udfs, reason="requires numba")
def test_masked_apply_with_udt_cscalar():
    udt = dtypes.register_anonymous(np.dtype([("masked_apply", np.int32)]))
    v = Vector.from_dense(np.ones(3, udt.np_type), dtype=udt)
    w = Vector(udt, 3)
    right = v[0].new(is_cscalar=True)
    w(Vector.from_coo([1], [True], size=3).S) << v.apply(binary.second, right=right)
    assert w.nvals == 1
    assert w[1].new().isequal(v[1].new())


def test_apply_and_transpose_of_unsorted_input():
    """A masked or accumulated apply or transpose is right when its input's indices are unsorted.

    It also leaves the input as it was.
    """
    # Large enough that every Matrix here is stored as sparse or hypersparse, not bitmap
    A = Matrix.from_coo([0, 0, 0], [2, 0, 4], [-4, 1, 1], nrows=99, ncols=99)
    unsorted = Matrix.from_dcsr([0], [0, 3], [2, 0, 4], [-4, 1, 1], nrows=99, ncols=99)
    M = Matrix.from_coo([0, 0, 2], [0, 1, 0], True, nrows=99, ncols=99)
    exprs = [
        lambda X: X.apply(unary.ainv),
        lambda X: X.apply(binary.times, right=2),
        lambda X: X.apply(binary.minus, left=10),
        lambda X: X.apply(indexunary.colindex),
        lambda X: X.T.apply(unary.ainv),
        lambda X: X.T,
    ]
    updates = [
        lambda C, X, expr: X(M.S) << expr(X),
        lambda C, X, expr: X(~M.S) << expr(X),
        lambda C, X, expr: X(binary.plus) << expr(X),
        lambda C, X, expr: C(M.S) << expr(X),
        lambda C, X, expr: C(X.S) << expr(X),
        lambda C, X, expr: C(binary.plus) << expr(X),
        lambda C, X, expr: C(M.S, binary.plus) << expr(X),
    ]
    for expr, update, orientation in itertools.product(exprs, updates, ["by_row", "by_col"]):
        results = []
        for X in [A.dup(), unsorted.dup()]:
            C = Matrix.from_coo([0, 0, 1], [0, 2, 3], 7, nrows=99, ncols=99)
            if suitesparse:
                C.ss.config["format"] = orientation
            update(C, X, expr)
            results.append((C, X))
        (C1, X1), (C2, X2) = results
        assert C1.isequal(C2)
        assert X1.isequal(X2)


@pytest.mark.skipif("not suitesparse")
def test_apply_of_unsorted_input():
    """As ``test_apply_and_transpose_of_unsorted_input``, for a Vector."""
    v = Vector.from_coo([2, 0, 4], [-4, 1, 1], size=5)
    unsorted = Vector.ss.import_sparse(size=5, indices=[2, 0, 4], values=[-4, 1, 1])
    m = Vector.from_coo([0, 1], True, size=5)
    updates = [
        lambda w, x: x(m.S) << x.apply(unary.ainv),
        lambda w, x: x(binary.plus) << x.apply(binary.times, right=2),
        lambda w, x: w(m.S) << x.apply(unary.ainv),
        lambda w, x: w(x.S) << x.apply(unary.ainv),
        lambda w, x: w(binary.plus) << x.apply(unary.ainv),
    ]
    for update in updates:
        results = []
        for x in [v.dup(), unsorted.dup()]:
            w = Vector.from_coo([0, 2, 3], 7, size=5)
            w.ss.config["sparsity_control"] = "sparse"
            update(w, x)
            results.append((w, x))
        (w1, x1), (w2, x2) = results
        assert w1.isequal(w2)
        assert x1.isequal(x2)


def test_ewise_mult_replace_into_its_own_input():
    """``C(mask, replace=True) << A.ewise_mult(B)`` is right when C is A, B or the mask.

    Without the workaround, each of these updates leaves a hypersparse C with invalid row
    indices, with some of the sparsities below.
    """
    B = Matrix.from_dense(np.arange(16).reshape(4, 4))
    M = Matrix.from_coo([1, 3], [1, 2], True, nrows=4, ncols=4)
    all_false = Matrix.from_scalar(False, 4, 4)
    updates = [
        lambda C, A: C(M.S, replace=True) << A.ewise_mult(A, binary.plus),
        lambda C, A: C(M.V, replace=True) << A.ewise_mult(B, binary.minus),
        lambda C, A: C(~M.S, replace=True) << B.ewise_mult(A, binary.minus),
        lambda C, A: C(~M.S, replace=True) << A.ewise_mult(A.T, binary.minus),
        lambda C, A: C(A.V, replace=True) << B.ewise_mult(M, binary.plus),
        lambda C, A: C(~all_false.V, replace=True) << A.ewise_mult(A, binary.plus),
        lambda C, A: C(~all_false.V, replace=True) << B.ewise_mult(A, binary.minus),
    ]
    sparsities = ["sparse", "bitmap"]
    for update, sparsity_b, sparsity_m in itertools.product(updates, sparsities, sparsities):
        C = Matrix.from_coo([1, 1, 3, 3], [1, 3, 1, 2], [-2, -3, -4, -5], nrows=4, ncols=4)
        if suitesparse:
            C.ss.config["sparsity_control"] = "hypersparse"
            B.ss.config["sparsity_control"] = sparsity_b
            M.ss.config["sparsity_control"] = sparsity_m
        expected = C.dup()
        update(expected, C.dup())
        update(C, C)
        assert C.nvals == expected.nvals
        assert C.isequal(expected)


def test_ewise_mult_with_accum_and_turned_mask():
    """``C(mask, accum) << A.ewise_mult(A)`` is right for M by column and C by row, or reverse.

    Without the workaround, this test may crash the process instead of failing.
    """
    n = 1000
    # Each row of A has 9 entries, and M selects those of row 18
    rows = np.repeat(np.arange(n), 9)
    cols = (rows + np.tile(np.arange(9), n)) % n
    A = Matrix.from_coo(rows, cols, 2, nrows=n, ncols=n)
    indptr = np.clip(np.arange(n + 1) - 18, 0, 9)
    M = Matrix.from_csc(indptr, [18] * 9, [True] * 9, nrows=n)
    C = Matrix.from_csr([0] + [1] * n, [0], [7], ncols=n)
    expected = Matrix.from_coo([0] + [18] * 9, [0, *range(18, 27)], [7] + [4] * 9, nrows=n, ncols=n)
    for mask in [M.S, M.V]:
        for _ in range(5):
            D = C.dup()
            D(mask, binary.plus) << A.ewise_mult(A, binary.times)
            assert D.nvals == 10
            assert D.isequal(expected)
    # The same with every row and column exchanged
    M = Matrix.from_csr(indptr, [18] * 9, [True] * 9, ncols=n)
    C = Matrix.from_csc([0] + [1] * n, [0], [7], nrows=n)
    for mask in [M.S, M.V]:
        for _ in range(5):
            D = C.dup()
            D(mask, binary.plus) << A.T.ewise_mult(A.T, binary.times)
            assert D.nvals == 10
            assert D.isequal(expected.T.new())


def test_ewise_add_with_operand_as_mask():
    """The mask and both operands are the same object, so each value was read only once."""
    dtype_pairs = itertools.product(["INT8", "INT64"], ["INT8", "FP64"])
    ops = [(dtype, binary.second[op_dtype]) for dtype, op_dtype in dtype_pairs]
    if supports_udfs:
        op = binary.register_anonymous(lambda x, y: 10 * x + y, is_udt=True)
        ops.append(("INT64", op["INT64", "FP64"]))
    # With few entries, the objects are sparse or hypersparse
    A = Matrix.from_coo([1, 1, 90], [5, 70, 6], [1, 2, 3], nrows=100, ncols=100)
    v = Vector.from_coo([10, 50, 90], [1, 2, 3], size=100)
    for x, (dtype, op) in itertools.product([v, A], ops):
        x = x.dup(dtype)
        expected = op(x & x).new()
        assert op(x | x).new(mask=x.S).isequal(expected, check_dtype=True)
        assert op(x | x, left_default=0, right_default=0).new(mask=x.S).isequal(expected)

        # The accumulator adds the output and the result of the expression, which is the output
        expected = expected.dup(dtype)
        for expr in [
            lambda y: y.apply(unary.identity),
            lambda y: y.apply(binary.first, right=1),
            lambda y: y.select(select.rowgt, -2),
        ]:
            for replace in [False, True]:
                y = x.dup()
                y(y.S, op, replace=replace) << expr(y)
                assert y.isequal(expected, check_dtype=True)


@pytest.mark.parametrize("dtype", [bool, int, float])
def test_reduce_after_all_elements_are_deleted(dtype):
    """The value of the deleted elements was returned instead of the identity of the monoid."""
    op = monoid.lor if dtype is bool else monoid.plus
    # Half of the elements are present, so SuiteSparse:GraphBLAS uses bitmap
    v = Vector(dtype, 1000)
    v[::2] = 1
    A = Matrix(dtype, 1000, 1)
    A[::2, 0] = 1
    v.wait()
    A.wait()
    for i in range(0, 1000, 2):
        del v[i]
        del A[i, 0]
    for expr in [
        v.reduce(op, allow_empty=False),
        A.reduce_scalar(op, allow_empty=False),
        A.T.reduce_scalar(op, allow_empty=False),
    ]:
        assert expr.new().value == 0
        for is_cscalar in [False, True]:
            s = Scalar.from_value(0, dtype, is_cscalar=is_cscalar)
            s(op.binaryop) << expr
            assert s.value == 0
    assert v.reduce(op).new().is_empty
    assert A.reduce_scalar(op).new().is_empty


@pytest.mark.parametrize("dtype", [bool, int])
@pytest.mark.parametrize("value", [0, 1])
@pytest.mark.parametrize("is_built", [True, False])
def test_copy_one_entry_under_its_own_mask(dtype, value, is_built):
    """The value of the only entry was not used for the mask."""
    # Half of the elements of w and C are present, so SuiteSparse:GraphBLAS uses bitmap. They must
    # be stored as one value, which a scalar assign does on both backends
    w = Vector(dtype, 1000)
    w[::2] = value
    C = Matrix(dtype, 100, 1)
    C[::2, 0] = value
    if is_built:
        v = Vector.from_coo([1], [value], dtype, size=1000)
        A = Matrix.from_coo([1], [0], [value], dtype, nrows=100, ncols=1)
    else:  # Before 10.5, only an object that had other entries before was wrong
        v = Vector.from_coo([1, 3], [value, 1 - value], dtype, size=1000)
        A = Matrix.from_coo([1, 3], [0, 0], [value, 1 - value], dtype, nrows=100, ncols=1)
        del v[3]
        del A[3, 0]
    for output, x, index in [(w, v, 1), (C, A, (1, 0))]:
        expected = output.dup()
        if value:
            expected[index] = value
        for expr in [x, x.apply(unary.identity), x.select(select.rowgt, -2)]:
            result = output.dup()
            result(x.V) << expr
            assert result.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("mult", ["firsti", "firsti1", "secondj", "secondj1"])
@pytest.mark.parametrize("axb_method", ["default", "dot"])
def test_positional_semiring_with_hypersparse(mult, axb_method):
    """A multiplier that returns an index of the output is right for hypersparse operands.

    Without the workaround, a dot product gives positions among the non-empty rows or columns.
    """
    op = getattr(semiring.ss, f"min_{mult}")
    A = Matrix.from_coo([3, 900, 900], [5, 2, 5], 1, nrows=1000, ncols=10)
    B = Matrix.from_coo([5, 2, 5], [3, 900, 900], 1, nrows=10, ncols=1000)
    B.ss.config["format"] = "by_col"
    # Hypersparse only once its pending deletions are done
    P = Matrix.from_coo(range(1000), [i % 10 for i in range(1000)], 1, nrows=1000, ncols=10)
    for i in set(range(1000)) - {3, 900}:
        del P[i, i % 10]
    F = Matrix.from_scalar(1, 10, 10)
    v = Vector.from_scalar(1, 10)
    # Not hypersparse, but the copies are that a dot product makes to transpose them
    S = Matrix.from_coo([1, 39], [0, 0], 1, nrows=40, ncols=2)
    S.ss.config["format"] = "by_col"
    R = S.T.new()
    exprs = [
        S.mxm(R, op),
        A.mxm(B, op),
        A.mxm(F, op),
        F.mxm(B, op),
        B.T.mxm(A.T, op),
        P.mxm(F, op),
        A.mxv(v, op),
        B.T.mxv(v, op),
        v.vxm(B, op),
        v.vxm(A.T, op),
    ]
    for expr in exprs:
        C = expr.new(axb_method=axb_method)
        assert C.nvals > 0
        if C.ndim == 2:
            rows, cols, values = C.to_coo()
        elif expr.method_name == "mxv":
            (rows, values), cols = C.to_coo(), 0
        else:
            (cols, values), rows = C.to_coo(), 0
        index = rows if mult.startswith("firsti") else cols
        assert (values == index + mult.endswith("1")).all()


@pytest.mark.skipif("not suitesparse")
def test_positional_semiring_with_invalid_method():
    """An invalid ``axb_method`` raises, also if a workaround chooses the method."""
    A = Matrix(int, 3, 3)
    A[1, 2] = 1
    A.ss.config["sparsity_control"] = "hypersparse"
    B = Matrix.from_scalar(1, 3, 3)
    with pytest.raises(ValueError, match="axb_method"):
        A.mxm(B, semiring.ss.min_firsti).new(axb_method="bad")


@pytest.mark.skipif(not supports_udfs or not _has_idxbinop, reason="requires index binary ops")
def test_index_binary_semiring_with_hypersparse():
    """A bound IndexBinaryOp gets the row and column of the output from hypersparse operands.

    As ``test_positional_semiring_with_hypersparse``, for a user-defined multiplier.
    """

    def ix(x, ix, jx, y, iy, jy, theta):  # pragma: no cover (numba)
        return ix

    def jy(x, ix, jx, y, iy, jy, theta):  # pragma: no cover (numba)
        return jy

    A = Matrix.from_coo([3, 900], [5, 5], 1, nrows=1000, ncols=10)
    v = Vector.from_scalar(1, 10)
    expected = Vector.from_coo([3, 900], [3, 900], size=1000)
    op = semiring.register_anonymous(monoid.min, indexbinary.register_anonymous(ix)["INT64"](0))
    assert A.mxv(v, op).new().isequal(expected)
    op = semiring.register_anonymous(monoid.min, indexbinary.register_anonymous(jy)["INT64"](0))
    assert v.vxm(A.T, op).new().isequal(expected)


def test_fill_after_delete():
    """Assigning a scalar to every element gives every entry after some were deleted."""
    every = list(range(99))
    all_false = Matrix.from_scalar(False, 99, 99)
    for fill in [
        lambda C: C << 1,
        lambda C: C[...].update(1),
        lambda C: C[:, :].update(Scalar.from_value(1)),
        lambda C: C[every, :].update(1),
        lambda C: C[every, every].update(1),
        lambda C: C(~all_false.V)[...].update(1),
        lambda C: C[...](~all_false.V).update(1),
    ]:
        C = Matrix.from_coo(range(99), range(99), 2)
        del C[2, 2]
        fill(C)
        assert C.nvals == 99 * 99
        assert C.reduce_scalar().new() == 99 * 99
    all_false = Vector.from_scalar(False, 99)
    for fill in [
        lambda w: w << 1,
        lambda w: w[:].update(1),
        lambda w: w[every].update(1),
        lambda w: w(~all_false.V)[:].update(1),
        lambda w: w[:](~all_false.V).update(1),
    ]:
        w = Vector.from_coo([0, 1, 2], 2, size=99)
        del w[2]
        fill(w)
        assert w.nvals == 99
        assert w.reduce().new() == 99


def test_fill_after_product():
    """Assigning a scalar to every element of an unsorted Matrix gives one that can be updated.

    Without the workaround, this test crashes the process in non-blocking mode. In blocking mode,
    a product is sorted right away.
    """
    n = 200
    rows, cols = np.random.default_rng(0).integers(n, size=(2, 600))
    B = Matrix.from_coo(rows, cols, 1.5, nrows=n, ncols=n)
    product = semiring.plus_times(B @ B)
    expected = 1 + product.new().to_dense(0)
    every = list(range(n))
    all_false = Matrix.from_scalar(False, n, n)
    for fill in [
        lambda C: C << 1,
        lambda C: C[...].update(1),
        lambda C: C[0:n, :].update(1),
        lambda C: C[every, every].update(1),
        lambda C: C(~all_false.V)[...].update(1),
    ]:
        C = product.new()
        fill(C)
        C(binary.plus) << product
        assert_array_equal(C.to_dense(), expected)
        C = product.new()
        fill(C)
        del C[0, 0]
        assert C.nvals == n * n - 1
        assert C.reduce_scalar().new() == n * n - 1


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("opname", ["min_firstj", "min_secondi", "max_firstj", "max_secondi"])
def test_index_semiring_with_unsorted_input(opname):
    """The smallest and largest indices are right if the first input is a new product.

    Without the workaround, this test fails in SuiteSparse:GraphBLAS 9.3.1 in non-blocking mode.
    In blocking mode, the indices of a product are always sorted.
    """
    m, n = 50, 100
    rng = np.random.default_rng(0)
    X = rng.random((m, n)) < 0.1
    perm = rng.permutation(n)
    P = Matrix.from_coo(np.arange(n), perm, 1, nrows=n, ncols=n)
    A = Matrix.from_dense(X.astype(int), missing_value=0).mxm(P).new()
    B = Matrix.from_scalar(1, nrows=n, ncols=6)
    C = A.mxm(B, getattr(semiring.ss, opname)).new()
    func = min if opname.startswith("min") else max
    expected = [func(perm[row]) if row.any() else -1 for row in X]
    assert_array_equal(C.to_dense(fill_value=-1), np.repeat(expected, 6).reshape(m, 6))


@pytest.mark.parametrize("n", [1, 100])  # With 100 elements, an object with one entry is sparse
@pytest.mark.parametrize("dtype", [bool, float, "udt"])
def test_delete_from_object_that_becomes_full(n, dtype):
    """An element can be deleted after the last missing elements were set one at a time.

    Without the workaround, this test crashes the process in non-blocking mode. In blocking mode,
    no element is ever pending.
    """

    def by_del(x, index):
        del x[index]

    def by_list(x, index):
        del x[[index] if x.ndim == 1 else ([index[0]], [index[1]])]

    def by_scalar(x, index):
        x[index] = Scalar(dtype)

    def by_cscalar(x, index):
        x[index] = Scalar(dtype, is_cscalar=True)

    def by_masked_scalar(x, index):
        # GraphBLAS ignores this mask, since it selects every element
        all_false = type(x).from_scalar(False, *x.shape)
        x(~all_false.V)[index] << Scalar(dtype, is_cscalar=False)  # pragma: is_grbscalar

    values = np.ones(n, bool) if dtype is bool else np.arange(n) + 0.5
    if dtype == "udt":  # deleted in another way; see udt_deletes.py
        np_dtype = np.dtype([("x", np.float64), ("y", np.int8)])
        values = np.array([(value, 1) for value in values], np_dtype)
        dtype = dtypes.register_anonymous(np_dtype)
    for x, indices in [
        (Vector(dtype, n), list(range(n))),
        (Matrix(dtype, 1, n), [(0, i) for i in range(n)]),
        (Matrix(dtype, n, 1), [(i, 0) for i in range(n)]),
    ]:
        x[indices[0]] = values[0]
        x.wait()
        for delete in [by_del, by_list, by_scalar, by_cscalar, by_masked_scalar]:
            y = x.dup()
            for index, value in zip(indices, values.tolist(), strict=True):
                y[index] = value
            for _ in range(2):  # the second time, there is nothing to delete
                delete(y, indices[-1])
                assert y.nvals == n - 1
                assert indices[-1] not in y
                assert_array_equal(y.to_coo()[-1], values[:-1])


def test_assign_rows_without_entries():
    """A row that is assigned without entries has no sum, nor has a column stored by column.

    Without the workaround, this test may crash the process instead of failing.
    """
    n = 100
    empty = Vector(int, n)
    rows = [Vector.from_dict(row, int, size=n) for row in [{1: 5, 3: 6}, {}, {0: 9, 7: 20}, {}]]
    ones = Vector.from_scalar(1, n)
    by_row = Matrix.from_csr([0] * (n + 1), [], [], dtype=int, ncols=n)
    by_col = Matrix.from_csc([0] * (n + 1), [], [], dtype=int, nrows=n)

    def check(A, sums):
        """Check A, and A.T stored by column."""
        assert A.reduce_rowwise(monoid.plus).new().to_dict() == sums
        assert A.reduce_rowwise(agg.count).new().nvals == len(sums)
        assert A.mxv(ones, semiring.plus_times).new().to_dict() == sums
        assert A.mxm(ones._as_matrix(), semiring.plus_times).new().nvals == len(sums)
        assert set(A.to_coo()[0].tolist()) == set(sums)

    def set_rows(A, rows):
        for i, row in enumerate(rows):
            A[i, :] << row

    A = by_row.dup()
    set_rows(A, rows)
    check(A, {0: 11, 2: 29})
    set_rows(A, rows[::-1])  # these rows were set before
    check(A, {1: 29, 3: 11})
    A = by_col.dup()
    for j, col in enumerate(rows):
        A[:, j] << col
    check(A.T, {0: 11, 2: 29})
    A = by_row.dup()
    set_rows(A, [empty] * 3)
    check(A, {})

    # Assign or delete a row with an empty Scalar
    empty_scalar = Scalar(int, is_cscalar=False)  # pragma: is_grbscalar
    for clear in [
        lambda A: A[1, :].update(empty_scalar),
        lambda A: A[[1], :].update(empty_scalar),
        lambda A: A.__delitem__(([1], slice(None))),
    ]:
        A = by_row.dup()
        A[0, :] << rows[0]
        clear(A)
        A[2, :] << rows[2]
        check(A, {0: 11, 2: 29})

    # More rows at once. The last block has more entries than rows
    blocks = [
        ([0, 2, 3], {5: 1, 7: 2, 8: 3}),
        ([1, 2, 4], {6: 1, 7: 2, 9: 3}),
        ([0, 0, 0, 1, 3, 4], {5: 6, 6: 4, 8: 5, 9: 6}),
    ]
    for block_rows, sums in blocks:
        k = len(block_rows)
        B = Matrix.from_coo(block_rows, range(k), range(1, k + 1), nrows=5, ncols=n)
        B_by_col = Matrix.from_csc(*B.to_csc(), nrows=5)
        for value in [B, B_by_col, B.T.new().T]:
            for index in [slice(5, 10), [5, 6, 7, 8, 9]]:
                A = by_row.dup()
                A[4, 0] = 7
                A[index, :] << value
                check(A, {4: 7, **sums})
                A = by_col.dup()
                A[0, 4] = 7
                A[:, index] << value.T
                check(A.T, {4: 7, **sums})

    # If a column is repeated, only the last one counts, so the entry in the first one is ignored
    cols = [0, *range(n)]
    A = by_row.dup()
    A[0, :] << rows[0]
    A[1, cols] << Vector.from_coo([0], [7], size=n + 1)
    A[2:4, cols] << Matrix.from_coo([0, 1], [0, 9], [7, 8], nrows=2, ncols=n + 1)
    check(A, {0: 11, 3: 8})
    A = by_col.dup()
    A[:, 0] << rows[0]
    A[cols, 1] << Vector.from_coo([0], [7], size=n + 1)
    A[cols, 2:4] << Matrix.from_coo([0, 9], [0, 1], [7, 8], nrows=n + 1, ncols=2)
    check(A.T, {0: 11, 3: 8})

    # A transposed value
    for k in [1, 3]:
        A = by_row.dup()
        A[0, :] << rows[0]
        A[1 : k + 1, :] << Matrix(int, n, k).T
        A[k + 1, :] << rows[2]
        check(A, {0: 11, k + 1: 29})
        A = by_col.dup()
        A[:, 0] << rows[0]
        A[:, 1 : k + 1] << Matrix(int, k, n).T
        A[:, k + 1] << rows[2]
        check(A.T, {0: 11, k + 1: 29})

    # GraphBLAS ignores these masks, since they select every element
    all_false = Matrix.from_scalar(False, n, n)
    for assign in [
        lambda A: A[1, :](~all_false[1, :].new().V) << empty,
        lambda A: A(~all_false.V)[1, :] << empty,
        lambda A: A(~all_false.V)[[1], :] << empty_scalar,
        lambda A: A(~all_false.V)[1:2, :] << by_row[1:2, :].new(),
        lambda A: A(~all_false.V)[1:2, :] << Matrix(int, n, 1).T,
    ]:
        A = by_row.dup()
        A[0, :] << rows[0]
        assign(A)
        A[2, :] << rows[2]
        check(A, {0: 11, 2: 29})

    # Other types
    dtype = dtypes.register_anonymous(np.dtype([("x", np.int64), ("y", np.int64)]))
    A = Matrix(dtype, n, n)
    A[0, 1] = (1, 2)
    A[1, :] << Vector(dtype, n)
    A[2, :] << A[0, :].new()
    assert A.reduce_rowwise(agg.count).new().to_dict() == {0: 1, 2: 1}


def test_delete_the_only_element_of_a_row():
    """A row with a single column has no sum after its element is deleted.

    Without the workaround, this test fails in SuiteSparse:GraphBLAS 9.3.1, even though there is
    no element to delete.
    """
    for A, reduce in [
        (Matrix.from_csr([0] * 41, [], [], dtype=int, ncols=1), "reduce_rowwise"),
        (Matrix.from_csc([0] * 41, [], [], dtype=int, nrows=1), "reduce_columnwise"),
    ]:
        del A[0, 0]
        for op in [monoid.plus, agg.count]:
            assert getattr(A, reduce)(op).new().nvals == 0


@pytest.mark.parametrize("dtypes", [("FP64", "INT64"), ("BOOL", "FP64"), ("FP32", "INT8")])
@pytest.mark.parametrize("name", ["plus_times", "min_plus", "plus_first", "plus_second"])
def test_accum_product_of_mixed_types(dtypes, name):
    """A product of two types is right if it is accumulated into an output with every entry.

    Without the workaround, the values of an input are read as if they had the other type.
    """
    x = np.array([[1, 0], [0, 1], [0, 1], [0, 0]])  # 0 is missing
    y = np.array([[10, 20], [30, 40]])
    left, right = dtypes
    op = getattr(semiring, name)
    accum = getattr(binary, name.split("_")[0])
    for first, second in [(left, right), (right, left)]:
        A = Matrix.from_dense(x, dtype=first, missing_value=0)
        B = Matrix.from_dense(y, dtype=second)
        v = B[0, :].new()
        A_by_column = A.T.new()
        B_by_column = B.T.new()
        for expr in [
            A.mxv(v, op),
            A_by_column.T.mxv(v, op),
            v.vxm(A.T, op),
            v.vxm(A_by_column, op),
            A.mxm(B, op),
            A.mxm(B_by_column.T, op),
            v.inner(v.dup(first), op),
        ]:
            product = expr.new()
            cls = type(product)
            for value in [100, 5]:
                shape = product.shape
                if product.ndim == 0:
                    output = Scalar.from_value(value, dtype=product.dtype)
                    expected = output.dup()
                else:
                    output = cls.from_scalar(value, *shape, dtype=product.dtype)
                    expected = output.dup()
                output(accum) << expr
                expected(accum) << product
                assert output.isequal(expected)


def test_accum_product_that_ignores_a_udt():
    """An input with a UDT may be accumulated if the operator does not use its values."""
    udt = dtypes.register_anonymous(np.dtype([("x", np.int64), ("y", np.int64)], align=True))
    U = Matrix.from_scalar((1, 1), 2, 2, dtype=udt)
    A = Matrix.from_dense([[1, 2], [3, 4]])
    for expr, expected in [
        (semiring.plus_pair(U @ A), [[9, 9], [9, 9]]),
        (semiring.plus_first["FP64"](A @ U), [[10, 10], [14, 14]]),
    ]:
        C = Matrix.from_scalar(7, 2, 2, dtype=expr.dtype)
        C(binary.plus) << expr
        assert_array_equal(C.to_dense(), expected)


def test_full_product_that_ignores_a_large_udt():
    """The values of a UDT are not copied to where a smaller type fits. This can crash."""
    # SuiteSparse:GraphBLAS allows at most 1024 bytes if it is built with MSVC, as on Windows
    dtype = dtypes.register_anonymous(np.dtype([("x", np.uint8, (1000,))]))
    value = np.ones((), dtype.np_type)
    U = Matrix(dtype, 2, 3)
    U[...] = value
    u = Vector(dtype, 3)
    u[...] = value
    A = Matrix.from_scalar(1, 2, 3)
    v = Vector.from_scalar(1, 3)
    plus_pair = semiring.plus_pair
    assert_array_equal(U.reduce_rowwise(agg.count).new().to_dense(), [3, 3])
    assert_array_equal(U.reduce_columnwise(agg.count).new().to_dense(), [2, 2, 2])
    for expr in [U.mxv(v, plus_pair), A.mxv(u, plus_pair), U.mxv(u, plus_pair)]:
        assert_array_equal(expr.new().to_dense(), [3, 3])
    for expr in [U.mxm(A.T, plus_pair), A.mxm(U.T, plus_pair), U.mxm(U.T, plus_pair)]:
        assert_array_equal(expr.new().to_dense(), [[3, 3], [3, 3]])
    assert u.vxm(A.T, plus_pair).new().to_dense().tolist() == [3, 3]
    assert u.inner(v, plus_pair).new() == 3
    assert_array_equal(U.mxv(v, semiring.plus_second["INT64"]).new().to_dense(), [3, 3])
    with pytest.raises(DomainMismatch):
        U.mxv(v, semiring.plus_first["INT64"]).new()


def test_accum_reduction_with_other_type():
    """A reduction to another type is right if it is accumulated into an output with every entry."""
    x = np.array([[1, 2], [0, 3], [4, 0]])
    for dtype in ["INT64", "FP32", "INT8"]:
        A = Matrix.from_dense(x, dtype=dtype, missing_value=0)
        for expr, axis in [
            (A.reduce_rowwise(monoid.plus["FP64"]), 1),
            (A.T.reduce_columnwise(monoid.plus["FP64"]), 1),
            (A.reduce_columnwise(monoid.plus["FP64"]), 0),
        ]:
            w = Vector.from_scalar(100.0, x.shape[1 - axis])
            w(binary.plus) << expr
            assert_array_equal(w.to_dense(), 100 + x.sum(axis))


@skip_on_emscripten("no subprocesses")
def test_masked_product_returns():
    """A product returns if its mask is dense and an operand has a row of more than 256 entries.

    Without the workaround, SuiteSparse:GraphBLAS loops forever, and cannot be interrupted. So
    try it first in a process that can be killed. It is then safe to do in this process.
    """
    repo_root = Path(__file__).resolve().parents[2]
    params = gb._init_params
    code = (
        "import graphblas as gb\n"
        f"gb.init({params['backend']!r}, blocking={params['blocking']})\n"
        "from graphblas.tests.test_suitesparse_bugs import check_masked_products\n"
        "check_masked_products()\n"
    )
    # The current directory comes first in the path, so it must not be another checkout
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    command = [sys.executable, "-c", code]
    subprocess.run(command, check=True, env=env, cwd=repo_root, timeout=120)
    check_masked_products()


def check_masked_products():
    def sparse(x):
        # from_dense would make it bitmap
        cls, sizes = (Vector, ["size"]) if x.ndim == 1 else (Matrix, ["nrows", "ncols"])
        return cls.from_coo(*x.nonzero(), x[x != 0], **dict(zip(sizes, x.shape, strict=True)))

    n = 10_000
    plus_times = semiring.plus_times
    methods = [{}]
    if suitesparse:
        methods += [{"axb_method": x} for x in ["hash", "saxpy", "gustavson", "dot"]]

    # A mask for every column, as a Vector, and one for 4 rows of n columns. ``full`` has every
    # entry, but some are false.
    selected = np.arange(4 * n).reshape(4, n) % 5 < 3
    bitmap = Matrix.from_dense(selected, missing_value=False)
    full = Matrix.from_dense(selected)
    # Few entries in all, but more than 256 in a row
    row = np.zeros(n, int)
    row[::33] = np.arange(1, 305)
    few = np.zeros((4, n), int)
    few[1] = row
    many = np.zeros((100, n), int)
    many[::3] = row
    B = np.zeros((4, 100), int)
    B[0, 3] = B[2, [6, 9]] = 1

    def check(expr, expected):
        masks = [(bitmap, False, "auto"), (bitmap, True, "auto"), (full, True, "auto")]
        if suitesparse:
            masks.append((full, True, "sparse"))
        for M, value, sparsity in masks:
            allowed = selected
            if expected.ndim == 1:
                M = M[0, :].new()
                allowed = selected[0]
            elif expected.shape != selected.shape:
                M = M.T.new()
                allowed = selected.T
            else:
                M = M.dup()
            if suitesparse:
                M.ss.config["sparsity_control"] = sparsity
            mask = M.V if value else M.S
            old = np.full(expected.shape, 7)
            for opts in methods:
                result = expr.new(mask=mask, **opts)
                assert_array_equal(result.to_dense(fill_value=0), np.where(allowed, expected, 0))
                result = type(M).from_dense(old)
                result(mask, binary.plus, **opts) << expr
                assert_array_equal(result.to_dense(), np.where(allowed, old + expected, old))
                result = type(M).from_dense(old)
                result(mask, replace=True, **opts) << expr
                assert_array_equal(result.to_dense(fill_value=0), np.where(allowed, expected, 0))

    A = sparse(few)
    v = sparse(np.array([0, 2, 0, 0]))
    w = sparse(row)
    check(plus_times(v @ A), 2 * row)
    check(plus_times(A.T @ v), 2 * row)
    check(A.reduce_columnwise(monoid.plus), row)
    check(A.T.reduce_rowwise(monoid.plus), row)
    check(v.outer(w), 2 * few)

    # With more to multiply, the workaround chooses another method
    A = sparse(many)
    by_output = sparse(many[:50].T)
    v = sparse(B[2])
    B = sparse(B)
    product = np.outer([1, 0, 2, 0], row)
    check(plus_times(v @ A), 2 * row)
    check(plus_times(by_output @ v[:50].new()), 2 * row)
    check(plus_times(B @ A), product)
    check(plus_times(A.T @ B.T), product.T)
    check(plus_times(Vector.from_scalar(1, 6) @ sparse(many[:6])), 2 * row)

    # GraphBLAS copies a mask that is stored by the other dimension, and the copy is bitmap. The
    # mask is not, if it was imported with a single value.
    A = sparse(few)
    B = Matrix.from_coo([0], [1], 1, nrows=4, ncols=4)
    expected = np.where(selected, few[[1, 0, 0, 0]], 0)
    by_col = Matrix.from_csc(*bitmap.to_csc()[:2], True, nrows=4)
    by_row = Matrix.from_csr(*bitmap.T.new().to_csr()[:2], True, ncols=4)
    result = plus_times(B @ A).new(mask=by_col.S)
    assert_array_equal(result.to_dense(fill_value=0), expected)
    result = plus_times(A.T @ B.T).new(mask=by_row.S)
    assert_array_equal(result.to_dense(fill_value=0), expected.T)
    if suitesparse:
        # This operand is still bitmap after its entries are deleted one by one, but a copy is not
        A = Matrix(int, 4, n)
        A.ss.config["format"] = "by_col"
        A << sparse(np.where((few == 0) & (np.arange(n) < 1000), 1, few))
        assert A.ss.format == "bitmapc"
        for i, j in np.argwhere(few[:, :1000] == 0).tolist():
            del A[i, j]
        result = plus_times(B @ A).new(mask=bitmap.S, axb_method="saxpy")
        assert_array_equal(result.to_dense(fill_value=0), expected)
        with pytest.raises(ValueError, match="bad_option"):
            plus_times(v @ sparse(many)).new(mask=bitmap[0, :].new().S, bad_option=1)


@pytest.mark.skipif("not suitesparse")
def test_masked_update_with_few_rows():
    """With the JIT on, a masked update is right if few rows of the output and result have entries.

    Without the workaround, SuiteSparse:GraphBLAS 9.4 to 10.3.0 loses entries, and it may crash.
    """
    control = gb.ss.config["jit_c_control"]
    try:
        if not gb.ss.fix_jit_config():
            pytest.skip("requires a C compiler for the JIT")
        check_masked_updates_with_few_rows()
    finally:
        gb.ss.config["jit_c_control"] = control


def check_masked_updates_with_few_rows():
    n = 100
    rng = np.random.default_rng(0)
    x = np.zeros((n, n), int)
    x[[40, 90]] = rng.integers(1, 9, (2, n))
    old = np.zeros((n, n), int)
    old[[7, 40], [5, 6]] = 9
    is_masked = rng.random((n, n)) < 0.1
    A = Matrix.from_dense(x, missing_value=0)
    A.ss.config["sparsity_control"] = "auto"
    eye = Matrix.from_coo(range(n), range(n), 1)
    output = Matrix.from_dense(old, missing_value=0)
    output.ss.config["sparsity_control"] = "auto"
    M = Matrix.from_dense(is_masked, missing_value=False)
    M.ss.config["sparsity_control"] = "sparse"
    M_by_col = M.dup()
    M_by_col.ss.config["format"] = "by_col"
    assert A.ss.format == output.ss.format == "hypercsr"
    for expr in [A.apply(unary.identity), A.ewise_add(output, binary.first), A.mxm(eye)]:
        expected = expr.new().to_dense(fill_value=0)
        for mask, selected in [(M.S, is_masked), (M_by_col.S, is_masked), (~M.S, ~is_masked)]:
            result = expr.new(mask=mask)
            assert_array_equal(result.to_dense(fill_value=0), np.where(selected, expected, 0))
            for accum, replace in itertools.product([None, binary.plus], [False, True]):
                result = output.dup()
                result(mask, accum=accum, replace=replace) << expr
                updated = expected if accum is None else old + expected
                assert_array_equal(
                    result.to_dense(fill_value=0),
                    np.where(selected, updated, 0 if replace else old),
                )
                assert result.ss.config["sparsity_control"] == {"auto"}


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("dtype", ["FP64", pytest.param("udt", marks=needs_udfs)])
def test_operator_with_c_definition_and_equal_entries(dtype):
    """With the JIT on, an accumulate or a Kronecker product may give entries that are all equal.

    Without the workaround, such a call raises JitError, and the JIT compiles nothing after it. An
    accumulate also leaves its output invalid.
    """
    if gb.ss.config["jit_use_cmake"]:
        pytest.skip("compiling a kernel with cmake takes about 10 seconds")
    if not gb.ss.fix_jit_config():
        skip_without_jit("the JIT cannot compile here")
    if dtype == "udt":
        dtype = dtypes.register_anonymous([("x", np.int64), ("y", np.float64)])
        op, value = binary.max, (5, 2.0)
    else:
        name = "max_for_equal_entries"
        op = binary.ss.register_new(
            name,
            f"void {name} (double *z, const double *x, const double *y) "
            "{ (*z) = (*x) > (*y) ? (*x) : (*y) ; }",
            *(["FP64"] * 3),
        )
        value = 5.0
    everywhere = Vector.from_scalar(value, 20, dtype)
    for sparsity in ["bitmap", "sparse"]:
        v = Vector(dtype, 20)
        v.ss.config["sparsity_control"] = sparsity
        v[[1, 3]] = value
        no_entries = v.dup()
        del no_entries[1]
        del no_entries[3]
        for w in [v.dup(), no_entries]:
            w(op) << v.apply(unary.identity)  # not an assign
            assert w.isequal(v, check_dtype=True)
            w(op) << v
            w(op)[[1, 3]] << value
            assert w.isequal(v)
            w(op) << value
            assert w.isequal(everywhere)
        A = Matrix(dtype, 2, 2)
        A.ss.config["sparsity_control"] = sparsity
        A[[0, 1], [0, 1]] = value
        del A[0, 1]
        expected = Matrix.from_scalar(value, 4, 4, dtype).select("tril").new()
        del expected[2, 1]
        assert A.kronecker(A, op).new().isequal(expected, check_dtype=True)
        assert A.T.kronecker(A.T, op).new().isequal(expected.T.new())
    assert gb.ss.config["jit_c_control"] == "on"


@pytest.mark.skipif("not suitesparse")
def test_workaround_uses_the_options(monkeypatch):
    """``nthreads`` applies to every call that a workaround makes."""
    n = 1200
    A = Matrix.from_coo(np.zeros(600, int), np.arange(600), 1.0, nrows=n, ncols=n)
    M = Matrix.from_scalar(True, n, n)
    del M[0, 0]
    C = Matrix(float, n, n)
    nthreads = gb.ss.config["nthreads"] + 1  # not the global setting
    seen = {}

    def spy(name):
        seen.setdefault(name, set()).add(gb.core.ss.context.threadlocal.context["nthreads"])
        return libget(name)

    monkeypatch.setattr(base, "libget", spy)
    C(M.S, nthreads=nthreads) << semiring.plus_times(A @ A)
    assert "GrB_mxv" in seen  # it counts the work
    assert "GrB_Matrix_wait" in seen
    assert {name: found for name, found in seen.items() if found != {nthreads}} == {}
    C(A.V, nthreads=nthreads) << 1
    assert seen["GrB_Matrix_apply"] == {nthreads}

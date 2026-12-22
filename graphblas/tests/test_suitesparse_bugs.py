"""Updates that are wrong, or crash, without the workarounds in core/suitesparse_bugs.py."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from graphblas import Matrix, Scalar, Vector, agg, backend, binary, dtypes, monoid, semiring
from graphblas.exceptions import DimensionMismatch, DomainMismatch, EmptyObject

from .conftest import op_items

suitesparse = backend == "suitesparse"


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

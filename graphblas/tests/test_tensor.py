import copy
import pickle

import numpy as np
import pytest

import graphblas as gb
from graphblas import (
    Matrix,
    Scalar,
    Tensor,
    Vector,
    agg,
    binary,
    dtypes,
    indexbinary,
    monoid,
    semiring,
)
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import tensor_einsum
from graphblas.core import tensor_layout as tl
from graphblas.core.operator.indexbinary import _has_idxbinop
from graphblas.exceptions import DimensionMismatch, IndexOutOfBound

from .conftest import autocompute

suitesparse = gb.backend == "suitesparse"
AGGREGATORS = [x for x in dir(agg) if x != "ss" and isinstance(getattr(agg, x), agg.Aggregator)]
rng = np.random.default_rng(0)


def random_array(shape, *, density=0.5, dtype=float):
    """A numpy array of small nonzero integers, with zeros where a Tensor has no entry."""
    values = rng.integers(1, 9, shape) * (rng.random(shape) < density)
    return np.asarray(values).astype(dtype)


def to_tensor(x, layout=None):
    T = Tensor.from_dense(x, missing_value=0)
    return T if layout is None else T.relayout(layout)


def random_layout(ndim):
    axes = rng.permutation(ndim).tolist()
    k = int(rng.integers(ndim + 1))
    return axes[:k], axes[k:]


def check(T, x):
    """``T`` has the shape of the array ``x`` and an entry wherever ``x`` is not 0."""
    assert T.shape == np.shape(x)
    assert T.nvals == np.count_nonzero(x)
    np.testing.assert_array_equal(T.to_dense(fill_value=0), x)


@pytest.fixture
def X():
    coords = [[0, 0, 1], [1, 2, 0], [3, 0, 2]]
    return Tensor.from_coo(coords, [1.0, 2.0, 3.0], shape=(2, 3, 4), name="X")


def test_coo(X):
    assert X.shape == (2, 3, 4)
    assert (X.ndim, X.size, X.nvals, X.dtype) == (3, 24, 3, dtypes.FP64)
    coords, values = X.to_coo()
    assert [c.tolist() for c in coords] == [[0, 0, 1], [1, 2, 0], [3, 0, 2]]
    assert values.tolist() == [1, 2, 3]
    assert X.to_coo(int)[1].dtype == np.int64
    # The shape is inferred, a scalar is the value of every entry, and an array of coordinates
    T = Tensor.from_coo(np.array([[1, 0], [0, 4]]), 7)
    assert T.shape == (2, 5)
    assert T.to_dense(fill_value=0).tolist() == [[0, 0, 0, 0, 7], [7, 0, 0, 0, 0]]
    assert Tensor.from_coo([np.array([255], np.uint8)], 1).shape == (256,)
    T = Tensor.from_coo([[1, 1], [2, 2]], [3, 4], shape=(2, 3), dup_op=binary.plus)
    assert T.to_coo()[1].tolist() == [7]
    T = Tensor.from_coo([], 5)
    assert T.shape == ()
    assert T.to_coo()[0] == ()
    assert Tensor.from_coo([[], []], [], int, shape=(0, 3)).nvals == 0
    assert Tensor.from_coo(*Tensor(int, ()).to_coo(), shape=()).nvals == 0


@pytest.mark.parametrize(
    ("shape", "layout"),
    [
        ((), ((), ())),
        ((4,), ((), (0,))),
        ((4, 4, 4), ((0, 1), (2,))),
        ((2, 3, 4), ((0, 1), (2,))),
        ((99, 3, 4), ((0,), (1, 2))),
    ],
)
def test_default_layout(shape, layout):
    """Neither group of axes is much larger than the other, and a tie gives the columns fewer."""
    assert Tensor(int, *shape).layout == layout


def test_from_coo_duplicates_of_a_scalar():
    assert Tensor.from_coo([[0, 0, 1], [1, 1, 0]], 5).to_coo()[1].tolist() == [5, 5]


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        (([[0, 0]], [1, 2]), {}, ValueError, "dup_op"),
        (([[0, 1], [0]],), {}, ValueError, "same length"),
        (([[0.5]],), {}, TypeError, "integers"),
        (([[[0]]],), {}, ValueError, "1-d arrays"),
        (([[]],), {}, ValueError, "Unable to infer shape"),
        (([[0]],), {"shape": (1, 1)}, ValueError, "2 axes"),
        (([[2]],), {"shape": (2,)}, IndexOutOfBound, "axis 0"),
        (([[0], [-1]],), {"shape": (2, 2)}, IndexOutOfBound, "axis 1"),
        (([[0]],), {"shape": (-1,)}, ValueError, "negative"),
        (([[0]],), {"shape": (1.5,)}, TypeError, "ints"),
    ],
)
def test_from_coo_errors(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        Tensor.from_coo(*args, **kwargs)


def test_dense():
    x = random_array((3, 4, 5))
    check(Tensor.from_dense(x, missing_value=0), x)
    full = Tensor.from_dense(x)
    assert full.nvals == 60
    np.testing.assert_array_equal(full.to_dense(), x)
    # A missing value of NaN means what it means for a Matrix
    x = [[1.0, np.nan]]
    values = Matrix.from_dense(x, np.nan).to_coo()[2]
    np.testing.assert_array_equal(Tensor.from_dense(x, np.nan).to_coo()[1], values)
    assert Tensor.from_dense(5).to_dense() == 5
    assert Tensor.from_dense(np.zeros((0, 2, 3))).to_dense().shape == (0, 2, 3)
    with pytest.raises(TypeError, match="fill_value"):
        Tensor(int, 2, 2).to_dense()
    # The last axes of the values are the elements of a dtype that is an array
    x = np.arange(24).reshape(2, 4, 3)
    T = Tensor.from_dense(x, dtype="INT64[3]")
    assert T.shape == (2, 4)
    np.testing.assert_array_equal(T.to_dense(), x)


def test_matrix_vector_scalar():
    A = Matrix.from_coo([0, 0, 1], [1, 2, 0], [5, 6, 7], nrows=2, ncols=4)
    T = Tensor.from_matrix(A)
    assert T.to_matrix().isequal(A, check_dtype=True)
    assert Tensor.from_matrix(A.T).to_matrix().isequal(A.T.new())
    A[0, 0] = 100  # T has a copy
    assert T.nvals == 3
    T.to_matrix().clear()
    assert T.nvals == 3
    v = Vector.from_coo([0, 3], [1, 2], size=5)
    assert Tensor.from_vector(v).shape == (5,)
    assert Tensor.from_vector(v).to_vector().isequal(v)
    assert Tensor.from_coo([[0, 3]], [1, 2], shape=(5,)).to_vector().isequal(v)
    assert Tensor.from_scalar(5).to_scalar().value == 5
    assert Tensor.from_scalar(Scalar.from_value(5), float).dtype == dtypes.FP64
    assert Tensor(int, ()).to_scalar().is_empty
    for method, x in [("from_matrix", v), ("from_vector", A)]:
        with pytest.raises(TypeError, match=method):
            getattr(Tensor, method)(x)
    for method in ["to_vector", "to_scalar"]:
        with pytest.raises(ValueError, match=method):
            getattr(T, method)()


def test_new_dup_pickle_repr(X):
    for args in [(int, 2, 3), (int, (2, 3)), ("INT64", [2, 3])]:
        T = Tensor(*args)
        assert (T.shape, T.dtype, T.nvals) == ((2, 3), dtypes.INT64, 0)
    assert X.dup().isequal(X, check_dtype=True)
    assert X.dup("INT8", name="Y").dtype == dtypes.INT8
    for T in [pickle.loads(pickle.dumps(X)), copy.copy(X), copy.deepcopy(X)]:
        assert T.isequal(X, check_dtype=True)
        assert T.name == "X"
    assert X.wait() is X
    assert repr(X) == (
        'gb.Tensor  "X"  nvals 3  shape (2, 3, 4)  dtype FP64\n'
        "  (0, 1, 3): 1.0\n  (0, 2, 0): 2.0\n  (1, 0, 2): 3.0"
    )
    assert repr(Tensor.from_scalar(5, name="s")).endswith("shape ()  dtype INT64\n  (): 5")
    assert "\n" not in repr(Tensor.from_dense(np.ones((3, 4))))  # too many entries to show
    with pytest.raises(ValueError, match=r"2\*\*60"):
        Tensor(int, 2**40, 2**40, 2**40)
    with pytest.raises(TypeError, match="__bool__"):
        bool(X)
    with pytest.raises(TypeError, match="isequal"):
        X == X  # noqa: B015


def test_isequal(X):
    assert X.isequal(X.dup(int))
    assert not X.isequal(X.dup(int), check_dtype=True)
    assert not X.isequal(Tensor(float, 2, 3, 4))
    assert not X.isequal(Tensor(float, 2, 3))
    Y = Tensor.from_coo(X.to_coo()[0], X.to_coo()[1] + 1e-12, shape=X.shape)
    assert X.isclose(Y)
    assert not X.isequal(Y)
    assert not X.isclose(Y, rel_tol=0, abs_tol=1e-15)
    A = Matrix.from_coo([0, 1], [1, 0], [5, 6])
    assert Tensor.from_matrix(A).isequal(A)
    assert Tensor.from_matrix(A).isequal(A.to_dense(fill_value=0)) is False
    assert Tensor.from_dense([1, 2]).isequal(Vector.from_dense([1, 2]))
    with pytest.raises(TypeError, match="isequal needs a Tensor"):
        X.isequal(5)


def test_shape_operations(X):
    x = X.to_dense(fill_value=0)
    check(X.permute_dims((2, 0, 1)), x.transpose(2, 0, 1))
    check(X.permute_dims((-1, 0, 1)), x.transpose(2, 0, 1))
    check(X.T, x.T)
    check(X.mT, np.swapaxes(x, 1, 2))
    check(X.expand_dims(), x[None])
    check(X.expand_dims((0, -1)), x[None, ..., None])
    check(X.expand_dims((0, 2)).squeeze(), x)
    check(X.expand_dims((0, 2)).squeeze(0), x[:, None])
    check(X.reshape(6, -1), x.reshape(6, -1))
    check(X.reshape((4, 3, 2)), x.reshape(4, 3, 2))
    check(X.reshape(-1), x.reshape(-1))
    check(X.relayout(((2, 0), (1,))), x)
    assert X.relayout(((2, 0), (1,))).layout == ((2, 0), (1,))
    # These only change the shape and the layout, and share the stored Matrix
    for T in [X.T, X.mT, X.expand_dims(1), X.expand_dims(1).squeeze(), X.dup()]:
        assert T._M is X._M
    assert X.reshape(6, 2, 2)._M is X._M
    assert X.reshape(3, 2, 4)._M is X._M
    Y = X.relayout(((0,), (1, 2)))
    assert Y.reshape(2, 6, 2)._M is Y._M
    assert Y.expand_dims((0, 2)).reshape(2, 6, 2)._M is Y._M
    assert Tensor(int, 2, 0, 3).reshape(0, 5).shape == (0, 5)


@pytest.mark.parametrize(
    ("func", "error", "match"),
    [
        (lambda X: X.permute_dims((0, 1)), ValueError, "each of the 3 axes"),
        (lambda X: X.permute_dims((0, 0, 1)), ValueError, "repeated"),
        (lambda X: X.permute_dims((0, 1, 3)), ValueError, "out of bounds"),
        (lambda X: X.permute_dims((0, 1, "2")), TypeError, "must be an int"),
        (lambda X: X.squeeze(0), ValueError, "size other than 1"),
        (lambda X: X.reshape(5, 5), ValueError, "size 24 into shape"),
        (lambda X: X.reshape(5, -1), ValueError, "size 24 into shape"),
        (lambda X: X.reshape(0, -1), ValueError, "size 24 into shape"),
        (lambda X: X.reshape(-1, -1), ValueError, "only one size"),
        (lambda X: X.relayout(((0,), (1,))), ValueError, "each of the 3 axes"),
        (lambda X: X.to_matrix(), ValueError, "rows is needed"),
        (lambda X: X.reshape(24).mT, ValueError, "at least 2 axes"),
    ],
)
def test_shape_errors(X, func, error, match):
    with pytest.raises(error, match=match):
        func(X)


@pytest.mark.parametrize("seed", range(10))
def test_random_shape_operations(seed):
    """Chains of shape operations, from any layout, give what numpy gives."""
    rng = np.random.default_rng(seed)
    x = random_array(rng.integers(1, 5, 4).tolist())
    T = to_tensor(x, random_layout(4))
    for _ in range(12):
        op = rng.choice(["permute", "relayout", "expand", "squeeze", "reshape", "split"])
        ndim = x.ndim
        if op == "permute":
            axes = rng.permutation(ndim).tolist()
            x, T = x.transpose(axes), T.permute_dims(axes)
        elif op == "relayout":
            T = T.relayout(random_layout(ndim))
        elif op == "expand":
            axis = int(rng.integers(ndim + 1))
            x, T = np.expand_dims(x, axis), T.expand_dims(axis)
        elif op == "squeeze":
            x, T = x.squeeze(), T.squeeze()
        elif op == "reshape":  # joins or splits the axes at other places
            shape = (next((n for n in (2, 3) if x.size % n == 0), 1), -1)
            x, T = x.reshape(shape), T.reshape(shape)
        elif ndim > 1:
            shape = (-1, *x.shape[2:])
            x, T = x.reshape(shape), T.reshape(shape)
        check(T, x)
    rows = tuple(rng.permutation(x.ndim)[:1].tolist())
    cols = [a for a in range(x.ndim) if a not in rows]
    A = T.reshape(x.shape).to_matrix(rows=rows) if x.ndim else T.to_matrix(())
    nrows = x.shape[rows[0]] if rows else 1
    np.testing.assert_array_equal(
        A.to_dense(fill_value=0), x.transpose([*rows, *cols]).reshape(nrows, -1)
    )
    coords, values = T.to_coo(sort=False)
    assert Tensor.from_coo(coords, values, shape=x.shape).isequal(T)


@pytest.mark.skipif("not suitesparse")
def test_no_new_build(monkeypatch):
    """A rotation of the axis order never needs a new build of the Matrix."""
    x = random_array((2, 3, 4, 5))
    T = to_tensor(x)
    monkeypatch.setattr(tl, "from_coords", None)
    for k in range(4):
        order = (*range(k, 4), *range(k))
        for n in range(5):
            check(T.relayout((order[:n], order[n:])).permute_dims((0, 1, 2, 3)), x)
    # If all axes go to one side, any rotation is right, and the present order costs nothing
    assert tl.move(T._M, T.shape, T.layout, set(), {0, 1, 2, 3})[1] == ((), (0, 1, 2, 3))
    # A monoid reduces one run of axes at a time
    for axes in [(0,), (3,), (1, 2), (0, 2), (1, 3), (0, 3)]:
        check(T.reduce(axis=axes).new(), x.sum(axis=axes))
    with pytest.raises(TypeError):
        T.relayout(((0, 2), (1, 3)))


def test_large_shapes():
    """The work depends on the number of entries, not on the shape."""
    n = 2**40
    T = Tensor.from_coo([[5, n - 1], [7, 3], [n - 2, 0]], [1, 2], shape=(n, 2**20, n))
    assert T.size == 2**100
    assert T.T.T.isequal(T)
    U = T.permute_dims((0, 2, 1)).reshape(2**20, 2**20, n, 2**20)
    assert [c.tolist() for c in U.to_coo()[0]] == [
        [0, 2**20 - 1], [5, 2**20 - 1], [n - 2, 0], [7, 3]
    ]  # fmt: skip
    assert U.reshape(n, n, 2**20).permute_dims((0, 2, 1)).isequal(T)
    with pytest.raises(ValueError, match=r"larger than 2\*\*60"):
        T.relayout(((0, 2), (1,)))
    with pytest.raises(ValueError, match=r"larger than 2\*\*60"):
        T.reshape(2**50, 2**50).reshape(2**30, 2**40, 2**30)
    # SuiteSparse cannot reshape a Matrix with 2**60 positions or more
    T = Tensor.from_coo([[1, 0], [2, 9], [0, 2], [7, 8]], [4, 5], shape=(2**31, 2**30, 3, 2**10))
    U = T.permute_dims((2, 0, 3, 1)).relayout(((1, 2), (3, 0)))
    assert [c.tolist() for c in U.to_coo()[0]] == [[0, 2], [1, 0], [7, 8], [2, 9]]
    assert T.reshape(2**20, 2**11, 2**30, 3 * 2**10).to_coo()[0][3].tolist() == [2 * 2**10 + 8, 7]
    # No Matrix can hold the axes of this Tensor in order, but to_coo and repr do sort them
    T = Tensor.from_coo([[1, 0], [2, 3], [3, 4], [1, 0]], [4, 5], shape=(2**20, 2**31, 2**40, 2))
    U = T.permute_dims((1, 2, 3, 0))
    assert U.to_coo()[0][0].tolist() == [2, 3]
    assert repr(U).endswith("  (2, 3, 1, 1): 4\n  (3, 4, 0, 0): 5")
    # A rotation where the transpose would need a Matrix with 2**61 rows
    T = Tensor.from_coo([[1], [2], [3]], [4], shape=(2**30, 2**31, 2**20))
    U = T.relayout(((0,), (1, 2))).relayout(((2, 0), (1,)))
    assert U.isequal(T)
    assert U.to_matrix(rows=(2, 0)).to_coo()[0].tolist() == [3 * 2**30 + 1]
    # The same for a Tensor without positions: its first two axes together have 2**80
    assert Tensor(int, n, n, 0).relayout(((2, 0), (1,))).layout == ((2, 0), (1,))


def test_reduce(X):
    x = X.to_dense(fill_value=0)
    check(X.reduce(axis=0).new(), x.sum(axis=0))
    check(X.reduce(monoid.max, axis=(0, -1)).new(), x.max(axis=(0, 2)))
    check(X.reduce("plus", axis=(1,), keepdims=True).new(), x.sum(axis=1, keepdims=True))
    check(X.reduce(keepdims=True).new(), x.sum(keepdims=True))
    check(X.reduce(axis=()).new(), x)
    T = X.reduce().new(name="total")
    assert (T.name, T.shape, T.to_scalar().value) == ("total", (), 6)
    assert X.reduce(agg.mean, axis=0).new(int).dtype == dtypes.INT64
    # The result has no entry where there was none to reduce
    assert X.reduce(axis=(0, 1)).new().to_coo()[0][0].tolist() == [0, 2, 3]
    assert Tensor(int, 2, 3).reduce().new().nvals == 0
    assert Tensor(int, 2, 0).reduce(axis=1).new().nvals == 0
    # More positions than a Matrix can have in one dimension
    n = 2**40
    T = Tensor.from_coo([[1, 1], [n - 1, 0], [2, 2]], [3, 4], shape=(n, n, 3))
    assert T.reduce().new().to_scalar().value == 7
    assert T.reduce(axis=(1, 2)).new().to_coo()[0][0].tolist() == [1]
    assert T.reduce(axis=(0, 1)).new().to_coo()[1].tolist() == [7]
    with pytest.raises(ValueError, match=r"2\*\*60"):
        T.reduce(agg.mean, axis=(0, 1)).new()
    # Reducing the first axis alone would leave 2**70 positions
    U = Tensor.from_coo([[0, 1], [5, 6], [7, 8]], [1, 2], shape=(2, n, 2**30))
    assert U.reduce(axis=(0, 2)).new().to_coo()[0][0].tolist() == [5, 6]
    with pytest.raises(ValueError, match=r"2\*\*60"):
        T.reduce(axis=2).new().reduce(agg.first).new()


@pytest.mark.parametrize("name", AGGREGATORS)
def test_reduce_aggregators(name):
    """Every aggregator gives what it gives for the rows of a Matrix, from any layout."""
    op = getattr(agg, name)
    x = random_array((3, 4, 2, 3), dtype=np.uint64)  # the bitwise aggregators need unsigned
    for axes in [(0,), (2,), (1, 3), (0, 1, 2), (0, 1, 2, 3)]:
        T = to_tensor(x, random_layout(4))
        if name in {"argmin", "argmax", "first_index", "last_index"} and len(axes) > 1:
            with pytest.raises(ValueError, match="index along one axis"):
                T.reduce(op, axis=axes)
            continue
        kept = tuple(a for a in range(4) if a not in axes)
        expected = T.to_matrix(rows=kept).reduce_rowwise(op).new()
        result = T.reduce(op, axis=axes).new()
        assert result.shape == tuple(x.shape[a] for a in kept)
        assert result.dtype == expected.dtype
        (indices,), values = result.reshape(-1).to_coo()
        expected_indices, expected_values = expected.to_coo()
        np.testing.assert_array_equal(indices, expected_indices)
        if name != "any_value":  # any of the values
            np.testing.assert_allclose(values, expected_values)


@pytest.mark.skipif(not supports_udfs, reason="needs Numba")
def test_reduce_udt():
    dtype = dtypes.lookup_dtype(np.dtype([("x", np.int64), ("y", np.float64)], align=True))
    x = np.array([[(1, 2), (3, 4)], [(5, 6), (7, 8)]], dtype=dtype.np_type)
    T = Tensor.from_dense(x)
    np.testing.assert_array_equal(T.T.to_dense(), x.T)
    np.testing.assert_array_equal(T.relayout(((), (1, 0))).reshape(4).to_dense(), x.reshape(4))
    assert T.reduce(agg.first, axis=0).new().to_dense().tolist() == [(1, 2), (3, 4)]
    assert T.reduce(monoid.plus, axis=0).new().to_dense().tolist() == [(6, 8), (10, 12)]


def test_expression(X):
    expr = X.reduce(axis=0)
    assert (expr.shape, expr.ndim, expr.size) == ((3, 4), 2, 12)
    assert expr.dtype == dtypes.FP64
    assert repr(expr) == (
        "gb.TensorExpression  shape (3, 4)  dtype FP64\nX.reduce(monoid.plus[FP64], axis=0)"
    )
    for func in [lambda: expr.nvals, lambda: expr.T, lambda: X.isequal(expr)]:
        with pytest.raises(TypeError, match="autocompute"):
            func()
    with pytest.raises(AttributeError, match="no attribute 'bad'"):
        expr.bad
    with pytest.raises(TypeError, match="__bool__"):
        bool(expr)
    with pytest.raises(TypeError, match="reduce_rowwise"):
        X.reduce(semiring.plus_times)


@autocompute
def test_autocompute(X):
    expr = X.reduce(axis=0)
    assert expr.nvals == 3
    assert expr.reduce().to_scalar().value == 6
    assert expr.new().isequal(expr)
    assert expr.new(int).dtype == dtypes.INT64


# Each kind of index: free, summed, in both operands and the output, or in one operand only
EINSUMS = [
    "ijk,kl->ijl", "ij,jk->ki", "ij,jk", "bij,bjk->bik", "abij,abjk->iakb", "ij,ij->ij",
    "ij,ji->i", "ijk,kji->", "i,j->ij", "ij,kl->ljik", "ijk,j->i", "ijk,l->kj", "ib,jb->ijb",
    ",ij->ji", "ijk->kj", "ijk->", "ij->ji", "ji", ",->",
]  # fmt: skip


@pytest.mark.parametrize("subscripts", EINSUMS)
def test_einsum(subscripts):
    """The same values as numpy, with an entry wherever two entries meet."""
    sizes = dict(zip("abijkl", (2, 3, 3, 4, 2, 5), strict=True))
    terms = subscripts.split("->")[0].split(",")
    for density in [(0.2, 0.9), (0.9, 0.2)]:
        arrays = [
            random_array([sizes[x] for x in term], density=d, dtype=int)
            for term, d in zip(terms, density, strict=False)
        ]
        tensors = [to_tensor(x, random_layout(x.ndim)) for x in arrays]
        expr = gb.einsum(subscripts, *tensors)
        expected = np.einsum(subscripts, *arrays)
        assert expr.shape == expected.shape
        check(expr.new(), expected)  # the values are positive, so no sum is 0
        n_products = np.einsum(subscripts, *(x != 0 for x in arrays), dtype=int)
        if len(terms) == 2:
            check(gb.einsum(subscripts, *tensors, op=semiring.plus_pair).new(), n_products)


@pytest.mark.parametrize(
    ("op", "a_dtype", "b_dtype", "first"),
    [
        (semiring.plus_times, "INT8", "INT8", True),
        (semiring.plus_times, "INT8", "FP64", True),
        (semiring.lor_land, "INT8", "FP64", True),
        (semiring.min_plus, "FP64", "INT8", True),
        (semiring.max_plus, "FP64", "FP64", True),
        (semiring.min_plus, "INT8", "INT8", False),
        (semiring.max_plus, "INT8", "INT8", False),
        (semiring.plus_pair, "FP64", "FP64", False),
    ],
)
def test_einsum_sums_first(op, a_dtype, b_dtype, first, monkeypatch):
    """An index of one operand is summed before the product where the result is the same."""
    values = np.random.default_rng(0)  # all of INT8, so that some sums wrap around
    A = Tensor.from_dense(values.integers(-128, 128, (3, 4, 2)), dtype=a_dtype)
    B = Tensor.from_dense(values.integers(-128, 128, (4, 5)), dtype=b_dtype)
    contract, layouts = tl.contract, []

    def spy(M, m_layout, N, n_layout, *args):
        layouts.append(sorted(sum((*m_layout, *n_layout), ())))
        return contract(M, m_layout, N, n_layout, *args)

    monkeypatch.setattr(tl, "contract", spy)
    result = gb.einsum("ija,jk->i", A, B, op=op).new()
    monkeypatch.setattr(tensor_einsum, "_can_sum_first", lambda op: False)
    assert result.isequal(gb.einsum("ija,jk->i", A, B, op=op).new(), check_dtype=True)
    every_axis = [0, 1, 1, 2, 3]
    assert layouts == [[0, 1, 1] if first else every_axis, every_axis]


@pytest.mark.parametrize(
    ("subscripts", "a_layout", "b_layout"),
    [
        ("bij,bjk->bik", ((0, 1), (2,)), ((0, 1), (2,))),  # B can stay as it is
        ("bij,bkj->bik", ((0, 1), (2,)), ((0, 2), (1,))),
        ("bij,bjk->bik", ((1,), (0, 2)), ((0, 2), (1,))),  # A can
        ("abij,abjk->abik", ((0, 1, 2), (3,)), ((0, 1, 2), (3,))),
        ("abij,abjk->abik", ((1, 0, 2), (3,)), ((1, 0, 2), (3,))),
    ],
)
@pytest.mark.parametrize("density", [(0.2, 0.9), (0.9, 0.2)])
def test_einsum_moves_one_operand(subscripts, a_layout, b_layout, density):
    """A stack of Matrix products builds one operand again and leaves the other as it is."""
    sizes = dict(zip("abijk", (2, 3, 4, 5, 6), strict=True))
    x, y = (
        random_array([sizes[letter] for letter in term], density=d)
        for term, d in zip(subscripts.split("->")[0].split(","), density, strict=True)
    )
    A, B = to_tensor(x, a_layout), to_tensor(y, b_layout)
    with gb.Recorder() as rec:
        result = gb.einsum(subscripts, A, B).new()
    assert len([call for call in rec.data if "build" in call or "transpose" in call]) == 1
    check(result, np.einsum(subscripts, x, y))


def test_einsum_batch_of_large_shapes():
    """An operand that could stay as it is moves if the other one would get too large."""
    A = Tensor.from_coo([[3], [2], [4]], 5, shape=(4, 3, 5))
    B = Tensor.from_coo([[3, 3], [2, 1], [2**59 - 1, 0]], 7, shape=(4, 3, 2**59))
    for result in [
        gb.einsum("bja,bjc->bac", A.relayout(((2,), (0, 1))), B.relayout(((2,), (0, 1)))).new(),
        gb.einsum("bjc,bja->bac", B, A.relayout(((0, 1), (2,)))).new(),
    ]:
        assert result.shape == (4, 5, 2**59)
        coords, values = result.to_coo()
        assert [c.tolist() for c in coords] == [[3], [4], [2**59 - 1]]
        assert values.tolist() == [35]


def test_einsum_semirings():
    """The multiply keeps the order of the operands, whichever of them has more entries."""
    x, y = random_array((2, 3, 4), density=0.3), random_array((2, 4, 5), density=0.9)
    for subscripts, a, b, a_wide, b_wide in [
        ("bij,bjk->bik", x, y, x[:, :, :, None], y[:, None]),
        ("bjk,bij->bik", y, x, y[:, None], x[:, :, :, None]),
    ]:
        found = (a_wide != 0) & (b_wide != 0)
        for op, func in [
            (semiring.min_plus, np.add),
            (semiring.min_first, lambda a, b: a + 0 * b),
            (semiring.min_second, lambda a, b: b + 0 * a),
            (semiring.min_minus, np.subtract),
        ]:
            result = gb.einsum(subscripts, to_tensor(a), to_tensor(b), op=op).new()
            expected = np.where(found, func(a_wide, b_wide), np.inf).min(axis=2)
            np.testing.assert_array_equal(result.to_dense(fill_value=np.inf), expected)
    # The multiply does not distribute over the sum, so a sum by hand gives another result
    T = Tensor.from_dense([[1, 1], [0, 1]], missing_value=0)
    v = T.reduce(axis=0).new()
    assert gb.einsum("ij,j->", T, v, op="plus_pair").new().to_scalar().value == 3


def test_einsum_operands(X):
    x = X.to_dense(fill_value=0)
    a = random_array((4, 5))
    A = Matrix.from_dense(a, missing_value=0)
    v = Vector.from_dense([1.0, 2.0, 3.0])
    check(gb.einsum("ijk,kl->ijl", X, A).new(), np.einsum("ijk,kl->ijl", x, a))
    check(gb.einsum("ijk,lk->ijl", X, A.T).new(), np.einsum("ijk,lk->ijl", x, a.T))
    check(gb.einsum("ijk,j->ik", X, v).new(), np.einsum("ijk,j->ik", x, [1, 2, 3]))
    half = Matrix.from_dense(a / 2, missing_value=0)
    check(gb.einsum("ijk,kl->ijl", X.dup(int), half).new(), np.einsum("ijk,kl->ijl", x, a / 2))
    # Every element of an array is an entry
    assert gb.einsum("ijk,kl->il", X, a).new().nvals == 10
    assert gb.einsum("ij,jk->ik", A, A.T, op=semiring.lor_land).new().dtype == dtypes.BOOL
    assert gb.einsum("ij->i", A.dup(bool), op=semiring.lor_land).new().dtype == dtypes.BOOL
    expr = gb.einsum("ijk,kl->ijl", X, A)
    assert repr(expr).startswith("gb.TensorExpression  shape (2, 3, 5)  dtype FP64\neinsum('ijk")
    assert ", X, " in repr(expr)
    n = 2**40
    T = Tensor.from_coo([[1, n - 1], [5, 6]], [2, 3], shape=(n, n))
    assert gb.einsum("ij,ij->ij", T, T).new().to_coo()[1].tolist() == [4, 9]
    assert gb.einsum("ij,ij->", T, T).new().to_scalar().value == 13
    with pytest.raises(ValueError, match=r"2\*\*60"):
        gb.einsum("bi,bj->bij", T, T).new()


@pytest.mark.parametrize(
    ("subscripts", "n", "error", "match"),
    [
        ("ij,jk->ik", 1, ValueError, "1 operands"),
        ("ij,jk,kl->il", 3, NotImplementedError, "one or two"),
        ("...i,ij->j", 2, NotImplementedError, "..."),
        ("ii->i", 1, NotImplementedError, "repeated"),
        ("ijk->i", 1, ValueError, "does not name"),
        ("i1->i", 1, ValueError, "does not name"),
        ("ij->ii", 1, ValueError, "bad output"),
        ("ij->k", 1, ValueError, "bad output"),
        ("ij,jk->ik", 2, DimensionMismatch, "sizes 3 and 2"),
        (5, 1, TypeError, "subscripts"),
    ],
)
def test_einsum_errors(subscripts, n, error, match):
    T = Tensor.from_dense(np.ones((2, 3)))
    with pytest.raises(error, match=match):
        gb.einsum(subscripts, *[T] * n)


@pytest.mark.parametrize("op", [semiring.plus_pair, semiring.any_pair, semiring.lor_land])
def test_einsum_one_operand_keeps_dtype(op):
    """One operand is not multiplied, so a semiring that returns another dtype would cast it."""
    T = Tensor.from_coo([[0, 0, 1], [0, 1, 0]], [1.5, 2.5, -3.7], shape=(2, 2))
    for subscripts in ["ij->i", "ij->ji"]:
        with pytest.raises(TypeError, match="does not multiply"):
            gb.einsum(subscripts, T, op=op)
    check(gb.einsum("ij->i", T, op=semiring.max_first).new(), [2.5, -3.7])


@pytest.mark.skipif(not supports_udfs or not _has_idxbinop, reason="needs an IndexBinaryOp")
def test_einsum_index_binary_op(X):
    """An IndexBinaryOp would read the row and column numbers of the stored Matrix."""
    op = indexbinary.register_anonymous(lambda x, ix, jx, y, iy, jy, theta: ix + jy, "row_plus_col")
    with pytest.raises(NotImplementedError, match="row and column numbers"):
        gb.einsum("ijk,ijl->kl", X, X, op=semiring.register_anonymous(monoid.max, op(0)))


def test_einsum_bad_operators(X):
    with pytest.raises(TypeError, match="needs a Semiring"):
        gb.einsum("ijk,ijk->", X, X, op=monoid.plus)
    with pytest.raises(TypeError, match="einsum needs a Tensor"):
        gb.einsum("ijk,->", X, 5)
    if suitesparse:
        with pytest.raises(NotImplementedError, match="row and column numbers"):
            gb.einsum("ijk,ijk->", X, X, op=semiring.ss.min_firsti)


def masked(kind, shape):
    """``(mask, allowed)``: a mask, and a bool array of the positions that it allows."""
    x = random_array(shape, density=0.7, dtype=int) % 3
    has_entry = rng.random(shape) < 0.7
    T = Tensor.from_coo(np.nonzero(has_entry), x[has_entry], shape=shape)
    T = T.relayout(random_layout(len(shape)))
    is_true = has_entry & (x != 0)
    return {
        "S": lambda: (T.S, has_entry),
        "V": lambda: (T.V, is_true),
        "~S": lambda: (~T.S, ~has_entry),
        "~V": lambda: (~T.V, ~is_true),
        "bool": lambda: (T.dup(bool), is_true),
    }[kind]()


@pytest.mark.parametrize("kind", ["S", "V", "~S", "~V", "bool"])
def test_masks(kind):
    """A mask, an accumulator and ``replace`` mean what they mean for a Matrix."""
    shape = (3, 4, 5)
    mask, allowed = masked(kind, shape)
    x, y = random_array(shape), random_array((3, 5, 4))
    old = random_array(shape)
    Y = to_tensor(y, random_layout(3))
    a = random_array((4, 4), density=0.9)
    for expr, new in [
        (to_tensor(x, random_layout(3)), x),
        (gb.einsum("ikj,jl->ilk", Y, to_tensor(a)), np.einsum("ikj,jl->ilk", y, a)),
        (Y.mT.expand_dims(2).reduce(axis=2), y.transpose(0, 2, 1)),
        (7, np.full(shape, 7)),
    ]:
        T = to_tensor(old, random_layout(3))
        T(mask) << expr
        check(T, np.where(allowed, new, old))
        T = to_tensor(old, random_layout(3))
        T(mask, replace=True) << expr
        check(T, np.where(allowed, new, 0))
        T = to_tensor(old, random_layout(3))
        T(mask, binary.plus) << expr
        check(T, np.where(allowed, old + new, old))
        T = to_tensor(old, random_layout(3))
        T(mask, accum=monoid.max, replace=True) << expr
        check(T, np.where(allowed, np.maximum(old, new), 0))
        if type(expr) not in {Tensor, int}:
            check(expr.new(mask=mask), np.where(allowed, new, 0))
            assert expr.new(int, mask=mask).dtype == dtypes.INT64
    if kind != "bool":
        check(mask.new(), allowed)


def test_update(X):
    x = X.to_dense(fill_value=0)
    T = Tensor(int, 2, 3, 4)
    T << X
    check(T, x)
    assert T.dtype == dtypes.INT64
    T(binary.plus) << X
    check(T, 2 * x)
    T("max") << 3
    check(T, np.maximum(2 * x, 3))
    T.update(X.permute_dims((1, 0, 2)).permute_dims((1, 0, 2)))
    check(T, x)
    T.clear()
    assert T.nvals == 0
    T = Tensor(float, 2, 4)
    T << X.reduce(axis=1)
    check(T, x.sum(axis=1))
    A = Matrix.from_dense(random_array((2, 4)), missing_value=0)
    T << A.T.new().T
    assert T.isequal(A)
    T(A.S, binary.plus) << A
    assert T.isequal(A.apply(binary.times, 2).new())
    T = Tensor(float, 3)
    T << Vector.from_dense([1.0, 2.0, 3.0])
    assert T.nvals == 3


@pytest.mark.parametrize("dtype", ["INT64", "FP32", "BOOL"])
@pytest.mark.parametrize("op", ["plus", "minus", "first", "second", "lt", "lor", "truediv"])
def test_accum(op, dtype):
    """``T(op) << X`` is what it is for a Matrix, also if ``op`` returns another dtype."""
    x, y = random_array((4, 6)), random_array((4, 6))
    A, B = Matrix.from_dense(x, 0).dup(dtype), Matrix.from_dense(y, 0).dup("INT64")
    op = getattr(binary, op)
    for other in [B, B.dup(dtype)]:
        T, U = Tensor.from_matrix(A), Tensor.from_matrix(other)
        try:
            expected = A.dup()
            expected(op) << other
        except KeyError:  # such as plus for BOOL
            with pytest.raises(KeyError):
                T(op) << U
            expected = A
        else:
            T(op) << U
        assert T.isequal(expected, check_dtype=True)
        assert U.isequal(other)


def test_an_update_leaves_views_unchanged(X):
    """Tensors that share a stored Matrix do not see each other's updates."""
    x = X.to_dense(fill_value=0)
    M = X._M
    view, copied = X.T, X.dup()
    X(binary.plus) << X
    X(X.S) << 5
    X << X.T.T
    check(X, 5 * (x != 0))
    X.clear()
    check(view, x.T)
    check(copied, x)
    assert view._M is M


@pytest.mark.parametrize(
    ("func", "error", "match"),
    [
        (lambda X, A: X << X.T, DimensionMismatch, "cannot store shape"),
        (lambda X, A: X(X.T.S) << X, DimensionMismatch, "a mask of shape"),
        (lambda X, A: X(X) << X, TypeError, "Mask must be boolean"),
        (lambda X, A: X << A.mxm(A), TypeError, "cannot store"),
        (lambda X, A: X << "abc", TypeError, "cannot store"),
        (lambda X, A: X << [1, 2], TypeError, "cannot store"),
        (lambda X, A: X(replace=True) << X, TypeError, "replace"),
        (lambda X, A: X(input_mask=X.S) << X, TypeError, "input_mask"),
        (lambda X, A: X(X.S).__setitem__((0, 0, 0), 1), TypeError, "assignment to an index"),
        (lambda X, A: X().__setitem__((0, 0, 0), 1), TypeError, "assignment to an index"),
        (lambda X, A: X(X.S).__delitem__((0, 0, 0)), TypeError, "assignment to an index"),
        # A Matrix or a Vector does not take a Tensor
        (lambda X, A: A(Tensor.from_matrix(A).S) << A, TypeError, "mask of a Matrix"),
        (lambda X, A: A.mxm(A).new(mask=Tensor.from_matrix(A).S), TypeError, "mask of a Matrix"),
        (lambda X, A: A[0, :].new(mask=X.reshape(24).S), TypeError, "mask of a Vector"),
        (lambda X, A: A.T[0, :].new(input_mask=X.S), TypeError, "mask of a TransposedMatrix"),
        (lambda X, A: A << Tensor.from_matrix(A), TypeError, "valid expression type"),
        (lambda X, A: A << X.reduce(axis=0), TypeError, "Bad type"),
        (lambda X, A: A | X, TypeError, "Bad type"),
        (lambda X, A: X @ A, TypeError, "Bad type"),
        (lambda X, A: A.mxm(X), TypeError, "Bad type"),
    ],
)
def test_update_errors(X, func, error, match):
    x = X.dup()
    A = Matrix.from_coo([0, 1], [1, 0], [5, 6], nrows=3, ncols=3)
    with pytest.raises(error, match=match):
        func(X, A)
    assert X.isequal(x)


def test_positional_accum(X):
    if suitesparse:
        with pytest.raises(NotImplementedError, match="row and column numbers"):
            X.dup(int)(binary.ss.firsti) << X
    if supports_udfs and _has_idxbinop:
        op = indexbinary.register_anonymous(lambda x, ix, jx, y, iy, jy, theta: ix + jy)
        with pytest.raises(NotImplementedError, match="row and column numbers"):
            X.dup(int)(op(0)) << X


def test_mask_repr(X):
    assert repr(X.S).startswith('gb.Tensor  "X.S"')
    assert X.S._repr_html_().startswith("<pre>gb.Tensor  &quot;X.S&quot;")
    assert X._repr_html_().startswith("<pre>gb.Tensor  &quot;X&quot;")


@pytest.mark.skipif("not suitesparse")
def test_columnwise_format():
    """The results are the same when SuiteSparse stores every new Matrix by column."""
    previous = gb.ss.config["format"]
    gb.ss.config["format"] = "by_col"
    try:
        for _ in range(5):
            x, y = random_array((3, 4, 5)), random_array((5, 4))
            T, U = to_tensor(x, random_layout(3)), to_tensor(y, random_layout(2))
            np.testing.assert_array_equal(T.to_coo()[0], np.nonzero(x))
            check(T.reshape(6, 10), x.reshape(6, 10))
            check(T.reduce(axis=1).new(), x.sum(axis=1))
            check(gb.einsum("ijk,kj->ij", T, U).new(), np.einsum("ijk,kj->ij", x, y))
            T(binary.plus) << T.dup()
            check(T, 2 * x)
    finally:
        gb.ss.config["format"] = previous

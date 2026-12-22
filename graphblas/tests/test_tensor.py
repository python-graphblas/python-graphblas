import copy
import pickle

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Scalar, Tensor, Vector, binary, dtypes
from graphblas.core import tensor_layout as tl
from graphblas.exceptions import IndexOutOfBound

suitesparse = gb.backend == "suitesparse"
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

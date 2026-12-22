import copy
import pickle

import numpy as np
import pytest

from graphblas import Matrix, Scalar, Tensor, Vector, binary, dtypes
from graphblas.exceptions import IndexOutOfBound

rng = np.random.default_rng(0)


def random_array(shape, *, density=0.5, dtype=float):
    """A numpy array of small nonzero integers, with zeros where a Tensor has no entry."""
    values = rng.integers(1, 9, shape) * (rng.random(shape) < density)
    return np.asarray(values).astype(dtype)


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

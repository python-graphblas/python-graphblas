import numpy as np
import pytest

from graphblas import backend, binary, monoid
from graphblas.dtypes import lookup_dtype

from graphblas import Matrix, Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("method", ["scan_rowwise", "scan_columnwise"])
@pytest.mark.parametrize("length", list(range(34)))
@pytest.mark.parametrize("do_random", [False, True])
def test_scan_matrix(method, length, do_random):
    if do_random:
        rng = np.random.default_rng()
        A = rng.integers(10, size=2 * length).reshape((2, length))
        mask = (A % 2).astype(bool)
        A[~mask] = 0
        M = Matrix.ss.import_bitmapr(values=A, bitmap=mask, name="A")
        expected = A.cumsum(axis=1)
        expected[~mask] = 0
    else:
        A = np.arange(2 * length).reshape((2, length))
        M = Matrix.ss.import_fullr(values=A, name="A")
        expected = A.cumsum(axis=1)

    if method == "scan_rowwise":
        R = M.ss.scan()
    else:
        M = M.T.new(name="A")
        R = M.ss.scan(binary.plus, order="col").T.new()

    result = R.to_dense(0)
    try:
        np.testing.assert_array_equal(result, expected)
    except Exception:  # pragma: no cover (debug)
        print(M)
        raise


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("length", list(range(34)))
@pytest.mark.parametrize("do_random", [False, True])
def test_scan_vector(length, do_random):
    if do_random:
        rng = np.random.default_rng()
        a = rng.integers(10, size=length)
        mask = (a % 2).astype(bool)
        a[~mask] = 0
        v = Vector.ss.import_bitmap(values=a, bitmap=mask)
        expected = a.cumsum()
        expected[~mask] = 0
    else:
        a = np.arange(length)
        v = Vector.ss.import_full(values=a)
        expected = a.cumsum()
    r = v.ss.scan()
    result = r.to_dense(0)
    try:
        np.testing.assert_array_equal(result, expected)
    except Exception:  # pragma: no cover (debug)
        print(v)
        raise


@pytest.mark.skipif("not suitesparse")
def test_cumprod():
    v = Vector.from_coo([1, 3, 4, 6], [2, 3, 4, 5])
    expected = Vector.from_coo([1, 3, 4, 6], [2, 6, 24, 120])
    r = v.ss.scan(monoid.times)
    assert r.isequal(expected)


@pytest.mark.skipif("not suitesparse")
def test_bad_scan():
    v = Vector.from_coo(range(10), range(10))
    with pytest.raises(TypeError, match="Bad type for argument `op`"):
        v.ss.scan(op=binary.first)


def _scan_operand(kind, indices, values, size, dtype):
    # A 1-by-size row, a size-by-1 column, or a Vector with entries at ``indices``: iso when
    # ``values`` is a scalar (assigned to every index), not iso when it is a list
    if isinstance(values, list):
        if kind == "vector":
            return Vector.from_coo(indices, values, dtype, size=size)
        zeros = [0] * len(indices)
        if kind == "rowwise":
            return Matrix.from_coo(zeros, indices, values, dtype, nrows=1, ncols=size)
        return Matrix.from_coo(indices, zeros, values, dtype, nrows=size, ncols=1)
    if kind == "vector":
        x = Vector(dtype, size)
        x[indices] = values
    elif kind == "rowwise":
        x = Matrix(dtype, 1, size)
        x[0, indices] = values
    else:
        x = Matrix(dtype, size, 1)
        x[indices, 0] = values
    x.wait()
    assert x.ss.is_iso
    return x


def _not_iso_operand(kind, values, dtype):
    # Entries at 0 and 1 stored without the iso flag, even when the values are equal. Before
    # SuiteSparse:GraphBLAS 10.5, GrB_Matrix_build stores equal values iso, so from_coo would
    # not do; an ss import given is_iso=False stores them as given.
    values = np.array(values, dtype=lookup_dtype(dtype).np_type)
    if kind == "vector":
        return Vector.ss.import_sparse(size=2, indices=[0, 1], values=values, is_iso=False)
    if kind == "rowwise":
        return Matrix.ss.import_hypercsr(
            nrows=1,
            ncols=2,
            rows=[0],
            indptr=[0, 2],
            col_indices=[0, 1],
            values=values,
            is_iso=False,
        )
    return Matrix.ss.import_hypercsc(
        nrows=2, ncols=1, cols=[0], indptr=[0, 2], row_indices=[0, 1], values=values, is_iso=False
    )


def _scan(x, kind, op):
    return x.ss.scan(op, order="columnwise") if kind == "columnwise" else x.ss.scan(op)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("kind", ["rowwise", "columnwise", "vector"])
def test_scan_iso_input(kind):
    # The scan of an iso input keeps the new values that plus and times give, so that
    # result is not iso. Whether SuiteSparse stores min's equal values iso is its choice.
    x = _scan_operand(kind, [0, 2, 3], 2, 5, "INT64")
    for op, values in [("plus", [2, 4, 6]), ("times", [2, 4, 8]), ("min", [2, 2, 2])]:
        expected = _scan_operand(kind, [0, 2, 3], values, 5, "INT64")
        result = _scan(x, kind, op)
        assert result.isequal(expected), op
        if op != "min":
            assert not result.ss.is_iso, op  # isequal does not compare it


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("kind", ["rowwise", "columnwise", "vector"])
def test_scan_iso_result(kind):
    # Two equal values that are not stored iso: an op such as min gives an iso result
    for op, dtype, value in [
        ("min", "INT64", 5),
        ("max", "INT64", 5),
        ("any", "INT64", 5),
        ("lor", "BOOL", True),
        ("land", "BOOL", True),
    ]:
        x = _not_iso_operand(kind, [value, value], dtype)
        assert not x.ss.is_iso
        expected = _scan_operand(kind, [0, 1], [value, value], 2, dtype)
        assert _scan(x, kind, op).isequal(expected), op

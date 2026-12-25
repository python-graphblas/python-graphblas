"""Vectors built by several threads, which SuiteSparse:GraphBLAS 10.0.0 to 10.5.3 can get wrong."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import graphblas as gb
from graphblas import backend, binary, semiring
from graphblas.exceptions import IndexOutOfBound, OutputNotEmpty

from graphblas import Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"


def test_from_coo_of_two_pieces():
    """Each value is at its own index, also if the indices are only out of order halfway.

    SuiteSparse:GraphBLAS 10.0.0 to 10.5.3 got this wrong if two or more threads built the Vector.
    It is a race, so try it often. This is the shortest Vector that two threads build by default.
    """
    n = 131_072
    indices = np.roll(np.arange(n), n // 2)
    repeated = np.arange(n)
    repeated[n // 2] -= 1
    expected = np.arange(n) + 1.0
    expected[n // 2 - 1 : n // 2 + 1] = [2 * expected[n // 2] - 1, 0]
    for _ in range(40):
        v = Vector.from_coo(indices, indices + 1.0)
        assert_array_equal(v.to_dense(), np.arange(n) + 1.0)
        v = Vector.from_coo(repeated, np.arange(n) + 1.0, dup_op=binary.plus)
        assert v.nvals == n - 1
        assert_array_equal(v.to_dense(fill_value=0), expected)
        with pytest.raises(ValueError, match="Duplicate indices found"):
            Vector.from_coo(repeated, expected)


def test_errors_of_large_builds():
    """What a long Vector accepts, and the errors it raises, are those of a short one."""
    for n in [10, 200_000]:
        indices = np.roll(np.arange(n), n // 2)
        v = Vector.from_coo(indices.reshape(2, -1), np.arange(n))
        assert v[n // 2].new() == 0
        for scalar in [False, True]:
            values = 1 if scalar else np.arange(n)
            with pytest.raises(IndexOutOfBound):
                Vector.from_coo(indices, values, size=n - 1)
        with pytest.raises(TypeError, match=r"in Vector\.build\("):
            Vector.from_coo(indices, np.arange(n), dup_op=semiring.plus_times)
        with pytest.raises(OutputNotEmpty):
            v.build(indices, np.arange(n))
        assert v.nvals == n


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("nthreads", [2, 4, 18])
@pytest.mark.parametrize("by_context", [False, True])
def test_from_coo_with_many_threads(nthreads, by_context):
    """The same with slices of a few indices, or only one, and with other values and sizes."""
    config = gb.ss.config
    old = config["nthreads"], config["chunk"]
    udt = np.dtype([("a", np.int64), ("b", np.int8)])
    context = None
    try:
        if by_context:
            context = gb.ss.Context(nthreads=nthreads, chunk=1)
        else:
            config["nthreads"] = nthreads
            config["chunk"] = 1
        for n in [2, 4, 5, 20, 40]:
            values = np.arange(n) + 1.0
            records = np.zeros(n, udt)
            records["a"] = values
            for indices in [np.roll(np.arange(n), n // 2), np.arange(n)[::-1]]:
                for _ in range(20):
                    v = Vector.from_coo(indices, values)
                    assert_array_equal(v.to_dense()[indices], values)
                    v = Vector.from_coo(indices, values, size=100 * n)  # sparse
                    assert [v.get(i) for i in indices.tolist()] == values.tolist()
                    v = Vector.from_coo(indices, 7, size=100 * n)
                    assert [v.get(i) for i in indices.tolist()] == [7] * n
                    v = Vector.from_coo(indices, records)
                    assert_array_equal(v.to_dense()["a"][indices], values)
                    # The last value of each index is the one that counts
                    twice = np.concatenate([indices, indices])
                    v = Vector.from_coo(twice, np.arange(2 * n), dup_op=binary.second)
                    assert v.nvals == n
                    assert_array_equal(v.to_dense()[indices], np.arange(n, 2 * n))
                    with pytest.raises(ValueError, match="Duplicate indices found"):
                        Vector.from_coo(twice, np.arange(2 * n))
            # Duplicates inside the slices do not make GraphBLAS sort
            pairs = np.repeat(np.arange(n), 2)
            indices = np.concatenate([pairs + n, pairs])
            for _ in range(20):
                v = Vector.from_coo(indices, np.arange(4 * n), dup_op=binary.first)
                assert v.nvals == 2 * n
                assert_array_equal(v.to_dense()[indices[::2]], np.arange(0, 4 * n, 2))
    finally:
        if context is not None:
            context.disengage()
        config["nthreads"], config["chunk"] = old

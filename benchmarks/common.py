"""Data for the benchmarks. The same arguments always give the same data."""

import numpy as np

from graphblas import Matrix, Vector, binary

# With about one entry per row, the result of mxm has about as many entries as its inputs
LARGE_N = LARGE_NNZ = 1_000_000


class LargeBenchmark:
    """Settings for a benchmark where one call takes milliseconds."""

    number = 1  # Calls per sample
    repeat = 5
    warmup_time = 0
    timeout = 300


def make_coo(n=LARGE_N, nnz=LARGE_NNZ, *, seed):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, nnz, dtype=np.uint64)
    cols = rng.integers(0, n, nnz, dtype=np.uint64)
    return rows, cols, rng.random(nnz)


def make_matrix(n=LARGE_N, nnz=LARGE_NNZ, *, seed):
    rows, cols, vals = make_coo(n, nnz, seed=seed)
    return Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dup_op=binary.plus)


def make_vector(size=LARGE_N, nnz=LARGE_NNZ, *, seed):
    indices, _, vals = make_coo(size, nnz, seed=seed)
    return Vector.from_coo(indices, vals, size=size, dup_op=binary.plus)


def make_dense(*shape, seed):
    return np.random.default_rng(seed).random(shape)

"""Time conversions of about a million values to and from numpy and scipy."""

import scipy.sparse as sp

from graphblas import Matrix, Vector, binary, io

from .common import LARGE_N, LargeBenchmark, make_coo, make_dense, make_matrix, make_vector


class MatrixConvert(LargeBenchmark):
    def setup(self):
        self.coo = make_coo(seed=1)
        self.A = make_matrix(seed=1)
        self.dense = make_dense(1000, 1000, seed=2)
        self.D = Matrix.from_dense(self.dense)
        self.scipy = sp.random(10_000, 10_000, density=0.01, format="csr", random_state=3)
        self.S = io.from_scipy_sparse(self.scipy)

    def time_from_coo(self):
        Matrix.from_coo(*self.coo, nrows=LARGE_N, ncols=LARGE_N, dup_op=binary.plus)

    def time_to_coo(self):
        self.A.to_coo()

    def time_from_dense(self):
        Matrix.from_dense(self.dense)

    def time_to_dense(self):
        self.D.to_dense()

    def time_from_scipy_sparse(self):
        io.from_scipy_sparse(self.scipy)

    def time_to_scipy_sparse(self):
        io.to_scipy_sparse(self.S, format="csr")


class VectorConvert(LargeBenchmark):
    def setup(self):
        self.v = make_vector(seed=4)
        self.coo = self.v.to_coo()
        self.dense = make_dense(LARGE_N, seed=5)
        self.d = Vector.from_dense(self.dense)

    def time_from_coo(self):
        Vector.from_coo(*self.coo, size=LARGE_N)

    def time_to_coo(self):
        self.v.to_coo()

    def time_from_dense(self):
        Vector.from_dense(self.dense)

    def time_to_dense(self):
        self.d.to_dense()

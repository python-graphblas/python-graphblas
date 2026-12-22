"""Time operations on about a million entries, which is mostly the C library."""

from graphblas import Vector, binary, monoid, semiring, unary

from .common import LARGE_N, LargeBenchmark, make_dense, make_matrix, make_vector


class VectorLarge(LargeBenchmark):
    def setup(self):
        self.v = make_vector(seed=1)
        self.u = make_vector(seed=2)

    def time_ewise_mult(self):
        self.v.ewise_mult(self.u, binary.times).new()

    def time_ewise_add(self):
        self.v.ewise_add(self.u, monoid.plus).new()

    def time_apply(self):
        self.v.apply(unary.abs).new()

    def time_reduce(self):
        self.v.reduce(monoid.plus).new()


class MatrixLarge(LargeBenchmark):
    def setup(self):
        self.A = make_matrix(seed=3)
        self.B = make_matrix(seed=4)
        self.x = Vector.from_dense(make_dense(LARGE_N, seed=5))

    def time_mxv(self):
        self.A.mxv(self.x, semiring.plus_times).new()

    def time_mxm(self):
        self.A.mxm(self.B, semiring.plus_times).new()

    def peakmem_mxm(self):
        self.A.mxm(self.B, semiring.plus_times).new()

    def time_ewise_add(self):
        self.A.ewise_add(self.B, monoid.plus).new()

    def time_reduce_rowwise(self):
        self.A.reduce_rowwise(monoid.plus).new()

    def time_reduce_scalar(self):
        self.A.reduce_scalar(monoid.plus).new()

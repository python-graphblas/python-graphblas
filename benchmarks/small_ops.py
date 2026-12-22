"""Time operations on small objects, which is mostly what Python adds to each call."""

from graphblas import Matrix, Vector, binary, monoid, semiring, unary

from .common import make_dense


class SmallVector:
    params = [10, 100, 1000]
    param_names = ["size"]

    def setup(self, size):
        self.v = Vector.from_dense(make_dense(size, seed=1))
        self.u = Vector.from_dense(make_dense(size, seed=2))
        self.w = Vector(float, size)

    def time_build_ewise_mult(self, size):
        self.v.ewise_mult(self.u, binary.times)  # Not computed

    def time_ewise_mult(self, size):
        self.v.ewise_mult(self.u, binary.times).new()

    def time_ewise_add(self, size):
        self.v.ewise_add(self.u, monoid.plus).new()

    def time_apply(self, size):
        self.v.apply(unary.abs).new()

    def time_apply_bind_scalar(self, size):
        self.v.apply(binary.plus, right=1.0).new()

    def time_reduce(self, size):
        self.v.reduce(monoid.plus).new()

    def time_update(self, size):
        self.w << self.v.ewise_mult(self.u, binary.times)


class SmallMatrix:
    params = [10, 100]
    param_names = ["dim"]

    def setup(self, dim):
        self.A = Matrix.from_dense(make_dense(dim, dim, seed=3))
        self.B = Matrix.from_dense(make_dense(dim, dim, seed=4))

    def time_ewise_mult(self, dim):
        self.A.ewise_mult(self.B, binary.times).new()

    def time_apply(self, dim):
        self.A.apply(unary.abs).new()

    def time_reduce_rowwise(self, dim):
        self.A.reduce_rowwise(monoid.plus).new()

    def time_reduce_scalar(self, dim):
        self.A.reduce_scalar(monoid.plus).new()

    def time_mxm(self, dim):
        self.A.mxm(self.B, semiring.plus_times).new()

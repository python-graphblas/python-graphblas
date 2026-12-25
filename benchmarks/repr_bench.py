"""Time reprs. The large ones show few of the values, so they should not take long."""

from graphblas import Matrix, Vector

from .common import make_matrix, make_vector


class ReprSmall:
    def setup(self):
        self.A = Matrix.from_coo([0, 1, 2], [0, 1, 2], [1.0, 2.0, 3.0], nrows=4, ncols=4)
        self.v = Vector.from_coo([0, 2], [1.0, 2.0], size=5)

    def time_repr_matrix(self):
        repr(self.A)

    def time_repr_vector(self):
        repr(self.v)

    def time_repr_html_matrix(self):
        self.A._repr_html_()

    def time_repr_html_vector(self):
        self.v._repr_html_()


class ReprLarge(ReprSmall):
    def setup(self):
        self.A = make_matrix(seed=1)
        self.v = make_vector(seed=2)

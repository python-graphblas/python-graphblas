"""Time access to one element, which is nearly all Python.

In each class, ``hit`` is the index of an element that is present and ``miss`` of one that is
not.
"""

import numpy as np

from graphblas import Scalar

from .common import make_matrix, make_vector


class ScalarObject:
    def setup(self):
        self.s = Scalar.from_value(3.14)

    def time_from_value(self):
        Scalar.from_value(3.14)

    def time_get_value(self):
        self.s.value

    def time_set_value(self):
        self.s.value = 2.0

    def time_dup(self):
        self.s.dup()


class VectorElement:
    def setup(self):
        self.x = make_vector(10_000, 1_000, seed=1)
        self.hit = 0
        self.miss = 1
        self.numpy_index = np.int64(self.hit)
        self.x[self.hit] = 1.0
        del self.x[self.miss]

    def time_index(self):
        self.x[self.hit]

    def time_index_numpy(self):
        self.x[self.numpy_index]

    def time_new_hit(self):
        self.x[self.hit].new()

    def time_new_miss(self):
        self.x[self.miss].new()

    def time_value_hit(self):
        self.x[self.hit].value

    def time_value_miss(self):
        self.x[self.miss].value

    def time_float(self):
        float(self.x[self.hit])

    def time_get_hit(self):
        self.x.get(self.hit)

    def time_get_miss(self):
        self.x.get(self.miss)

    def time_contains_hit(self):
        self.hit in self.x

    def time_contains_miss(self):
        self.miss in self.x

    def time_setitem(self):
        self.x[self.hit] = 5.0


class MatrixElement(VectorElement):
    def setup(self):
        self.x = make_matrix(10_000, 1_000, seed=2)
        self.hit = (0, 0)
        self.miss = (1, 1)
        self.numpy_index = (np.int64(0), np.int64(0))
        self.x[self.hit] = 1.0
        del self.x[self.miss]

    def time_get_hit(self):
        self.x.get(*self.hit)

    def time_get_miss(self):
        self.x.get(*self.miss)

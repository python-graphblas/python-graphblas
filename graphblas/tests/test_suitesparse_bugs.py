"""Updates that are wrong, or crash, without the workarounds in core/suitesparse_bugs.py."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from graphblas import Matrix, Scalar, Vector, binary
from graphblas.exceptions import DimensionMismatch, EmptyObject


def test_ewise_into_iso_output():
    """An element-wise update into an output whose values are all equal gives every result."""
    x = np.array([1.0, 2, 3, 4])
    y = np.array([20.0, 22, 24, 26])
    for cls, shape in [(Vector, (4,)), (Matrix, (2, 2))]:
        a = cls.from_dense(x.reshape(shape))
        b = cls.from_dense(y.reshape(shape))
        for expr in [
            a.ewise_add(b, binary.minus),
            a.ewise_mult(b, binary.minus),
            a.ewise_union(b, binary.minus, 0, 0),
            a - b,
        ]:
            c = cls.from_scalar(7.0, *shape)
            c << expr
            assert_array_equal(c.to_dense(), (x - y).reshape(shape))
        # An output that is also an input keeps its values for the call
        c = cls.from_scalar(7.0, *shape)
        c << b.ewise_add(c, binary.minus)
        assert_array_equal(c.to_dense(), (y - 7).reshape(shape))
        # A call that fails leaves the output as it was
        c = cls.from_scalar(7.0, *(n + 1 for n in shape))
        with pytest.raises(DimensionMismatch):
            c << a.ewise_add(b)
        assert c.isequal(cls.from_scalar(7.0, *c.shape))
        c = cls.from_scalar(7.0, *shape)
        with pytest.raises(EmptyObject):
            c << a.ewise_union(b, binary.minus, Scalar(float), 0)
        assert c.isequal(cls.from_scalar(7.0, *shape))
        with pytest.raises(ValueError, match="bad_option"):
            c(bad_option=1) << a.ewise_add(b)
        assert c.isequal(cls.from_scalar(7.0, *shape))
    A = Matrix.from_dense(x.reshape(2, 2))
    C = Matrix.from_scalar(7.0, 2, 2)
    C << A.T.ewise_mult(A, binary.minus)
    assert_array_equal(C.to_dense(), [[0, 1], [-1, 0]])
    C << 7
    C << C.T.ewise_add(A, binary.minus)
    assert_array_equal(C.to_dense(), [[6, 5], [4, 3]])

import operator

import numpy as np
import pytest

from graphblas import binary, dtypes, monoid, op, unary
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core.utils import output_type
from graphblas.exceptions import DimensionMismatch

from .conftest import autocompute

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)


@pytest.fixture
def v1():
    return Vector.from_coo([0, 2], [2.0, 5.0], name="v_1")


@pytest.fixture
def v2():
    return Vector.from_coo([1, 2], [3.0, 7.0], name="v_2")


@pytest.fixture
def A1():
    return Matrix.from_coo([0, 0], [0, 1], [0.0, 4.0], ncols=3, name="A_1")


@pytest.fixture
def A2():
    return Matrix.from_coo([0, 2], [0, 0], [6.0, 8.0], name="A_2")


@pytest.fixture
def s1():
    return Scalar.from_value(3, name="s_1")


@autocompute
def test_ewise(v1, v2, A1, A2):
    v1 = v1.dup(dtype=bool)
    v2 = v2.dup(dtype=bool)
    A1 = A1.dup(dtype=bool)
    A2 = A2.dup(dtype=bool)
    for left, right in [
        (v1, v2),
        (A1, A2.T),
        (A1.T, A1.T),
        (A1, A1),
    ]:
        expected = left.ewise_mult(right, monoid.land).new()
        expr = left & right
        assert expr.nvals == expected.nvals
        val = expr.new(name="val")
        assert val.name == "val"
        assert expected.isequal((left & right).new(dtype=float))
        assert expected.isequal(monoid.land(left & right).new())
        assert expected.isequal(monoid.land[float](left & right).new())
        assert expected.isequal((left & right).new())  # use `left.ewise_mult` default op
        if isinstance(left, Vector):
            assert (left & right).size == left.size
            assert (left | right).size == left.size
        else:
            assert (left & right).nrows == left.nrows
            assert (left | right).nrows == left.nrows
            assert (left & right).ncols == left.ncols
            assert (left | right).ncols == left.ncols

        expected = left.ewise_add(right, op.lor).new()
        assert expected.isequal(op.lor(left | right).new())
        assert expected.isequal(op.lor[float](left | right).new())
        assert expected.isequal((left | right).new())  # use `left.ewise_add` default op

        expected = left.ewise_mult(right, op.minus).new()
        assert expected.isequal(op.minus(left & right).new())

        expected = left.ewise_add(right, op.minus).new()
        assert expected.isequal(op.minus(left | right).new())
        expr = left | right
        assert expr.nvals == expr.nvals  # tests caching of ._value


def test_matmul(v1, v2, A1, A2):
    for method, left, right in [
        ("vxm", v2, A2),
        ("vxm", v2, A1.T),
        ("mxv", A1, v1),
        ("mxv", A2.T, v1),
        ("mxm", A1, A2),
        ("mxm", A1.T, A2.T),
        ("mxm", A1, A1.T),
        ("mxm", A2.T, A2),
        ("inner", v1, v2),
        ("inner", v1, v1),
    ]:
        expected = getattr(left, method)(right, op.plus_times).new()
        assert expected.isequal(op.plus_times(left @ right).new())
        assert expected.isequal(op.plus_times[float](left @ right).new())
        assert expected.isequal((left @ right).new())  # use default semiring
        if isinstance(left, Vector):
            if not isinstance(right, Vector):
                assert (left @ right).size == right.ncols
                assert op.plus_times(left @ right).size == right.ncols
        elif isinstance(right, Vector):
            assert (left @ right).size == left.nrows
            assert op.plus_times(left @ right).size == left.nrows
        else:
            assert (left @ right).nrows == left.nrows
            assert (left @ right).ncols == right.ncols


@autocompute
def test_bad_ewise(s1, v1, A1, A2):
    for left, right in [
        (v1, s1),
        (s1, v1),
        (v1, 1),
        (1, v1),
        (A1, s1),
        (s1, A1),
        (A1.T, s1),
        (s1, A1.T),
        (A1, 1),
        (1, A1),
        # A Scalar accepts a literal, but not any object, as `s1 + object()` does not
        (s1, object()),
        (object(), s1),
        (s1, "x"),
        (None, s1),
    ]:
        with pytest.raises(TypeError, match="Bad type for argument"):
            left | right
        with pytest.raises(TypeError, match="Bad type for argument"):
            left & right
    # These are okay now
    for left, right in [
        (A1, v1),
        (v1, A1.T),
    ]:
        left.ewise_add(right)
        left | right
        left.ewise_mult(right)
        left & right
        left.ewise_union(right, op.plus, 0, 0)
    # Wrong dimension; can't broadcast
    for left, right in [
        (v1, A1),
        (A1.T, v1),
    ]:
        with pytest.raises(DimensionMismatch):
            left | right
        with pytest.raises(DimensionMismatch):
            left & right
        with pytest.raises(DimensionMismatch):
            left.ewise_add(right)
        with pytest.raises(DimensionMismatch):
            left.ewise_mult(right)
        with pytest.raises(DimensionMismatch):
            left.ewise_union(right, op.plus, 0, 0)

    w = v1[: v1.size - 1].new()
    with pytest.raises(DimensionMismatch):
        v1 | w
    with pytest.raises(DimensionMismatch):
        v1 & w
    with pytest.raises(DimensionMismatch):
        A2 | A1
    with pytest.raises(DimensionMismatch):
        A2 & A1
    with pytest.raises(DimensionMismatch):
        A1.T | A1
    with pytest.raises(DimensionMismatch):
        A1.T & A1
    # With an infix expression on either side
    for left, right in [(v1 | v1, w), (w, v1 | v1), (A2 | A2, A1), (A1, A2 | A2)]:
        with pytest.raises(DimensionMismatch):
            left | right
    for left, right in [(v1 & v1, w), (w, v1 & v1), (A2 & A2, A1), (A1, A2 & A2)]:
        with pytest.raises(DimensionMismatch):
            left & right

    # These are okay now
    # with pytest.raises(TypeError):
    s1 | 1
    # with pytest.raises(TypeError):
    1 | s1
    # with pytest.raises(TypeError):
    s1 & 1
    # with pytest.raises(TypeError):
    1 & s1

    with pytest.raises(TypeError, match="not supported for FP64"):
        v1 |= v1
    with pytest.raises(TypeError, match="not supported for FP64"):
        A1 |= A1
    with pytest.raises(TypeError, match="not supported for FP64"):
        v1 &= v1
    with pytest.raises(TypeError, match="not supported for FP64"):
        A1 &= A1

    op.minus(v1 | v1)  # ok now
    with pytest.raises(TypeError, match="unexpected keyword argument 'require_monoid'"):
        op.minus(v1 & v1, require_monoid=False)
    with pytest.raises(TypeError, match="Bad dtype"):
        op.plus(v1 & v1, 1)


def test_bad_matmul(s1, v1, A1, A2):
    for left, right in [
        (v1, s1),
        (s1, v1),
        (v1, 1),
        (1, v1),
        (A1, s1),
        (s1, A1),
        (A1.T, s1),
        (s1, A1.T),
        (A1, 1),
        (1, A1),
    ]:
        with pytest.raises(TypeError, match="Bad type for argument"):
            left @ right

    with pytest.raises(DimensionMismatch):
        v1 @ A1
    with pytest.raises(DimensionMismatch):
        A1.T @ v1
    with pytest.raises(DimensionMismatch):
        A2 @ v1
    with pytest.raises(DimensionMismatch):
        v1 @ A2.T
    with pytest.raises(DimensionMismatch):
        A1 @ A1
    with pytest.raises(DimensionMismatch):
        A1.T @ A1.T
    with pytest.raises(DimensionMismatch):
        A1 @= A1
    # With an infix expression on either side
    for left, right in [
        (A1 @ A2, v1),
        (v1, A1 @ A2),
        (A2 @ A1, A2.T),
        (A2, A2 @ A1),
    ]:
        with pytest.raises(DimensionMismatch):
            left @ right
    with pytest.raises(TypeError):
        s1 @ 1
    with pytest.raises(TypeError):
        1 @ s1

    w = v1[:1].new()
    with pytest.raises(DimensionMismatch):
        w @ v1
    with pytest.raises(TypeError):
        v1 @= v1

    with pytest.raises(TypeError, match="Bad type when calling semiring.plus_times"):
        op.plus_times(A1)
    with pytest.raises(TypeError, match="Bad types when calling semiring.plus_times."):
        op.plus_times(A1, A2)
    with pytest.raises(TypeError, match="Bad types when calling semiring.plus_times."):
        op.plus_times(A1 @ A2, 1)


def test_apply_unary(v1, A1):
    expected = v1.apply(op.exp).new()
    assert expected.isequal(op.exp(v1).new())
    assert expected.isequal(op.exp[float](v1).new())

    expected = A1.apply(op.exp).new()
    assert expected.isequal(op.exp(A1).new())


@autocompute
def test_apply_unary_bad(s1, v1):
    with pytest.raises(TypeError, match="__call__"):
        op.exp(v1, 1)
    with pytest.raises(TypeError, match="__call__"):
        op.exp(1, v1)
    # with pytest.raises(TypeError, match="Bad type when calling unary.exp"):
    op.exp(s1)  # Okay now
    # with pytest.raises(TypeError, match="Bad type when calling unary.exp"):
    op.exp(1)  # Okay now
    with pytest.raises(TypeError, match="Bad dtype"):
        op.exp(v1 | v1)


def test_apply_binary(v1, A1):
    expected = v1.apply(monoid.plus, right=2).new()
    assert expected.isequal(monoid.plus(v1, 2).new())
    assert expected.isequal(monoid.plus[float](v1, 2).new())

    expected = v1.apply(op.minus, right=2).new()
    assert expected.isequal(op.minus(v1, 2).new())
    assert expected.isequal(op.minus[float](v1, 2).new())

    expected = v1.apply(op.minus, left=2).new()
    assert expected.isequal(op.minus(2, v1).new())

    expected = A1.apply(op.minus, right=2).new()
    assert expected.isequal(op.minus(A1, 2).new())

    expected = A1.apply(op.minus, left=2).new()
    assert expected.isequal(op.minus(2, A1).new())


def test_apply_binary_bad(v1):
    # with pytest.raises(TypeError, match="Bad types when calling binary.plus"):
    op.plus(1, 1)  # Okay now
    with pytest.raises(TypeError, match="Bad type when calling binary.plus"):
        op.plus(v1)
    with pytest.raises(TypeError, match="Bad type for keyword argument `right="):
        op.plus(v1, v1)
    with pytest.raises(TypeError, match="unexpected keyword argument 'require_monoid'"):
        op.plus(v1, 1, require_monoid=False)


def test_infix_op_of_two_infix_expressions():
    """An op over two ``|`` expressions of one type unions all four, as nested ewise_add."""
    A = Matrix.from_coo([0, 1], [1, 0], [1, 2])
    B = Matrix.from_coo([0, 1], [0, 0], [10, 20], nrows=2, ncols=2)
    C = Matrix.from_coo([0], [1], [100], nrows=2, ncols=2)
    D = Matrix.from_coo([1], [1], [1000], nrows=2, ncols=2)
    result = binary.plus((A | B) | (C | D)).new()
    expected = A.ewise_add(B).new().ewise_add(C.ewise_add(D).new()).new()
    assert result.isequal(expected, check_dtype=True)


def test_infix_nonscalars(v1, v2):
    # with pytest.raises(TypeError, match="refuse to guess"):
    assert (v1 + v2).new().isequal(op.plus(v1 | v2).new())
    # with pytest.raises(TypeError, match="refuse to guess"):
    assert (v1 - v2).new().isequal(v1.ewise_union(v2, "-", 0, 0).new())


@autocompute
def test_inplace_infix(s1, v1, v2, A1, A2):
    A = Matrix(float, nrows=3, ncols=3)
    A[:, :] = 1
    x = v1.dup()
    x @= A
    assert isinstance(x, Vector)
    assert x.isequal(v1 @ A)
    with pytest.raises(TypeError, match="not supported for FP64"):
        v1 |= v2
    with pytest.raises(TypeError, match="not supported for FP64"):
        A1 &= A2.T

    v1 = v1.dup(bool)
    v2 = v2.dup(bool)
    A1 = A1.dup(bool)
    A2 = A2.dup(bool)
    x = v1.dup()
    x |= v2
    assert isinstance(x, Vector)
    assert x.isequal(v1 | v2)
    x = v1.dup()
    x &= v2
    assert isinstance(x, Vector)
    assert x.isequal(v1 & v2)
    x = A1.dup()
    x |= A2.T
    assert isinstance(x, Matrix)
    assert x.isequal(A1 | A2.T)
    x = A1.dup()
    x &= A2.T
    assert isinstance(x, Matrix)
    assert x.isequal(A1 & A2.T)

    expr = v1 | v2
    with pytest.raises(TypeError, match="not supported"):
        expr |= v1
    with pytest.raises(TypeError, match="not supported"):
        expr &= v1
    with pytest.raises(TypeError, match="not supported"):
        expr @= A
    with pytest.raises(TypeError, match="not supported"):
        s1 @= v1


@autocompute
def test_infix_expr_value_types():
    """Test bug where `infix_expr._value` was used as MatrixExpression or Matrix."""
    from graphblas.core.matrix import MatrixExpression

    A = Matrix(int, 3, 3)
    A << 1
    expr = A @ A.T
    assert expr._expr is None
    assert expr._value is None
    assert type(expr._get_value()) is Matrix
    assert type(expr._expr) is MatrixExpression
    assert type(expr.new()) is Matrix
    assert expr._expr is not None
    assert expr._value is None
    assert type(expr.new()) is Matrix
    assert type(expr._get_value()) is Matrix
    assert expr._expr is not None
    assert expr._value is not None
    assert expr._expr._value is not None
    expr._value = None
    assert expr._value is None
    assert expr._expr._value is None


def test_multi_infix_vector():
    D0 = Vector.from_scalar(0, 3).diag()
    v1 = Vector.from_coo([0, 1], [1, 2], size=3)  # 1 2 .
    v2 = Vector.from_coo([1, 2], [1, 2], size=3)  # . 1 2
    v3 = Vector.from_coo([2, 0], [1, 2], size=3)  # 2 . 1
    # ewise_add
    result = binary.plus((v1 | v2) | v3).new()
    expected = Vector.from_scalar(3, size=3)
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | v3)).new()
    assert result.isequal(expected)
    # Both operands an expression: v1 + v2 is [1, 3, 2] and v2 + v3 is [2, 1, 3]
    result = binary.plus((v1 | v2) | (v2 | v3)).new()
    assert result.isequal(Vector.from_coo([0, 1, 2], [3, 4, 5]), check_dtype=True)
    result = binary.plus((v1 | v2) | (v2 | v3.dup(float))).new()
    assert result.isequal(Vector.from_coo([0, 1, 2], [3.0, 4.0, 5.0]), check_dtype=True)
    result = monoid.min(v1 | v2 | v3).new()
    expected = Vector.from_scalar(1, size=3)
    assert result.isequal(expected)
    # ewise_mult
    result = monoid.max((v1 & v2) & v3).new()
    expected = Vector(int, size=3)
    assert result.isequal(expected)
    result = monoid.max(v1 & (v2 & v3)).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & v2) & v1).new()
    expected = Vector.from_coo([1], [1], size=3)
    assert result.isequal(expected)
    # ewise_union
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10).new()
    expected = Vector.from_scalar(13, size=3)
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10.0).new()
    expected = Vector.from_scalar(13.0, size=3)
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)
    # inner
    assert op.plus_plus(v1 @ v1).new().value == 6
    assert op.plus_plus(v1 @ (v1 @ D0)).new().value == 6
    assert op.plus_plus((D0 @ v1) @ v1).new().value == 6
    # matrix-vector ewise_add
    result = binary.plus((D0 | v1) | v2).new()
    expected = binary.plus(binary.plus(D0 | v1).new() | v2).new()
    assert result.isequal(expected)
    result = binary.plus(D0 | (v1 | v2)).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | D0).new()
    assert result.isequal(expected.T)
    result = binary.plus(v1 | (v2 | D0)).new()
    assert result.isequal(expected.T)
    # matrix-vector ewise_mult
    result = binary.plus((D0 & v1) & v2).new()
    expected = binary.plus(binary.plus(D0 & v1).new() & v2).new()
    assert result.isequal(expected)
    assert result.nvals > 0
    result = binary.plus(D0 & (v1 & v2)).new()
    assert result.isequal(expected)
    result = binary.plus((v1 & v2) & D0).new()
    assert result.isequal(expected.T)
    result = binary.plus(v1 & (v2 & D0)).new()
    assert result.isequal(expected.T)
    # matrix-vector ewise_union
    kwargs = {"left_default": 10, "right_default": 20}
    result = binary.plus((D0 | v1) | v2, **kwargs).new()
    expected = binary.plus(binary.plus(D0 | v1, **kwargs).new() | v2, **kwargs).new()
    assert result.isequal(expected)
    result = binary.plus(D0 | (v1 | v2), **kwargs).new()
    expected = binary.plus(D0 | binary.plus(v1 | v2, **kwargs).new(), **kwargs).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | D0, **kwargs).new()
    expected = binary.plus(binary.plus(v1 | v2, **kwargs).new() | D0, **kwargs).new()
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | D0), **kwargs).new()
    expected = binary.plus(v1 | binary.plus(v2 | D0, **kwargs).new(), **kwargs).new()
    assert result.isequal(expected)
    # vxm, mxv
    result = op.plus_plus((D0 @ v1) @ D0).new()
    assert result.isequal(v1)
    result = op.plus_plus(D0 @ (v1 @ D0)).new()
    assert result.isequal(v1)
    result = op.plus_plus(v1 @ (D0 @ D0)).new()
    assert result.isequal(v1)
    result = op.plus_plus((D0 @ D0) @ v1).new()
    assert result.isequal(v1)
    result = op.plus_plus((v1 @ D0) @ D0).new()
    assert result.isequal(v1)
    result = op.plus_plus(D0 @ (D0 @ v1)).new()
    assert result.isequal(v1)

    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2).__ror__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1 | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__ror__(v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) | (v2 & v3)

    with pytest.raises(TypeError, match="Cannot mix"):
        v1 & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__rand__(v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2).__rand__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 & v3)

    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 | v2).ewise_mult(v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 | v2) + v3


@autocompute
def test_multi_infix_vector_auto():
    v1 = Vector.from_coo([0, 1], [1, 2], size=3)  # 1 2 .
    v2 = Vector.from_coo([1, 2], [1, 2], size=3)  # . 1 2
    v3 = Vector.from_coo([2, 0], [1, 2], size=3)  # 2 . 1
    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 | v2).ewise_mult(v3)


def test_multi_infix_matrix():
    # Adapted from test_multi_infix_vector
    D0 = Vector.from_scalar(0, 3).diag()
    v1 = Matrix.from_coo([0, 1], [0, 0], [1, 2], nrows=3)  # 1 2 .
    v2 = Matrix.from_coo([1, 2], [0, 0], [1, 2], nrows=3)  # . 1 2
    v3 = Matrix.from_coo([2, 0], [0, 0], [1, 2], nrows=3)  # 2 . 1
    # ewise_add
    result = binary.plus((v1 | v2) | v3).new()
    expected = Matrix.from_scalar(3, 3, 1)
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | v3)).new()
    assert result.isequal(expected)
    result = monoid.min(v1 | v2 | v3).new()
    expected = Matrix.from_scalar(1, 3, 1)
    assert result.isequal(expected)
    result = binary.plus(v1 | v1 | v1 | v1 | v1).new()
    expected = (5 * v1).new()
    assert result.isequal(expected)
    # ewise_mult
    result = monoid.max((v1 & v2) & v3).new()
    expected = Matrix(int, 3, 1)
    assert result.isequal(expected)
    result = monoid.max(v1 & (v2 & v3)).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & v2) & v1).new()
    expected = Matrix.from_coo([1], [0], [1], nrows=3)
    assert result.isequal(expected)
    result = binary.plus(v1 & v1 & v1 & v1 & v1).new()
    expected = (5 * v1).new()
    assert result.isequal(expected)
    # ewise_union
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10).new()
    expected = Matrix.from_scalar(13, 3, 1)
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10.0).new()
    expected = Matrix.from_scalar(13.0, 3, 1)
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)
    # mxm
    assert op.plus_plus(v1.T @ v1).new()[0, 0].new().value == 6
    assert op.plus_plus(v1 @ (v1.T @ D0)).new()[0, 0].new().value == 2
    assert op.plus_plus((v1.T @ D0) @ v1).new()[0, 0].new().value == 6
    assert op.plus_plus(D0 @ D0 @ D0 @ D0 @ D0).new().isequal(D0)

    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2).__ror__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1 | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__ror__(v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) | (v2 & v3)

    with pytest.raises(TypeError, match="Cannot mix"):
        v1 & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__rand__(v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2).__rand__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 & v3)

    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 | v2).ewise_mult(v3)


@autocompute
def test_multi_infix_matrix_auto():
    v1 = Matrix.from_coo([0, 1], [0, 0], [1, 2], nrows=3)  # 1 2 .
    v2 = Matrix.from_coo([1, 2], [0, 0], [1, 2], nrows=3)  # . 1 2
    v3 = Matrix.from_coo([2, 0], [0, 0], [1, 2], nrows=3)  # 2 . 1
    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 | v2).ewise_mult(v3)


def test_multi_infix_scalar():
    # Adapted from test_multi_infix_vector
    v1 = Scalar.from_value(1)
    v2 = Scalar.from_value(2)
    v3 = Scalar(int)
    # ewise_add
    result = binary.plus((v1 | v2) | v3).new()
    expected = 3
    assert result.isequal(expected)
    result = binary.plus((1 | v2) | v3).new()
    assert result.isequal(expected)
    result = binary.plus((1 | v2) | 0).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | 2) | v3).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | 2) | 0).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | 0).new()
    assert result.isequal(expected)

    result = binary.plus(v1 | (v2 | v3)).new()
    assert result.isequal(expected)
    result = binary.plus(1 | (v2 | v3)).new()
    assert result.isequal(expected)
    result = binary.plus(1 | (2 | v3)).new()
    assert result.isequal(expected)
    result = binary.plus(1 | (v2 | 0)).new()
    assert result.isequal(expected)
    result = binary.plus(v1 | (2 | v3)).new()
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | 0)).new()
    assert result.isequal(expected)

    result = monoid.min(v1 | v2 | v3).new()
    expected = 1
    assert result.isequal(expected)
    # ewise_mult
    result = monoid.max((v1 & v2) & v3).new()
    expected = None
    assert result.isequal(expected)
    result = monoid.max(v1 & (v2 & v3)).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & v2) & v1).new()
    expected = 1
    assert result.isequal(expected)

    result = monoid.min((1 & v2) & v1).new()
    assert result.isequal(expected)
    result = monoid.min((1 & v2) & 1).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & 2) & v1).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & 2) & 1).new()
    assert result.isequal(expected)
    result = monoid.min((v1 & v2) & 1).new()
    assert result.isequal(expected)

    result = monoid.min(1 & (v2 & v1)).new()
    assert result.isequal(expected)
    result = monoid.min(1 & (2 & v1)).new()
    assert result.isequal(expected)
    result = monoid.min(1 & (v2 & 1)).new()
    assert result.isequal(expected)
    result = monoid.min(v1 & (2 & v1)).new()
    assert result.isequal(expected)
    result = monoid.min(v1 & (v2 & 1)).new()
    assert result.isequal(expected)

    # ewise_union
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10).new()
    expected = 13
    assert result.isequal(expected)
    result = binary.plus((1 | v2) | v3, left_default=10, right_default=10).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | 2) | v3, left_default=10, right_default=10).new()
    assert result.isequal(expected)
    result = binary.plus((v1 | v2) | v3, left_default=10, right_default=10.0).new()
    assert result.isequal(expected)
    result = binary.plus(v1 | (v2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)
    result = binary.plus(1 | (v2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)
    result = binary.plus(1 | (2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)
    result = binary.plus(v1 | (2 | v3), left_default=10, right_default=10).new()
    assert result.isequal(expected)

    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2).__ror__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) | (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1 | (v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__ror__(v2 & v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) | (v2 & v3)

    with pytest.raises(TypeError, match="Cannot mix"):
        v1 & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        v1.__rand__(v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 & v2) & (v2 | v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & v3
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2).__rand__(v3)
    with pytest.raises(TypeError, match="Cannot mix"):
        (v1 | v2) & (v2 & v3)

    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="to automatically compute"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="Automatic computation"):
        (v1 | v2).ewise_mult(v3)


def test_scalar_infix_literal_keeps_its_side():
    # `op(2 & s)` applies op to 2 and s in that order, as `op(2, s)` does
    s = Scalar.from_value(5, dtype=dtypes.INT8)
    expr = 2 & s
    assert expr.left == 2
    assert expr.right is s
    for binop, expected, dtype in [
        (binary.minus, -3, dtypes.INT8),
        (binary.rminus, 3, dtypes.INT8),
        (binary.cdiv, 0, dtypes.INT8),
        (binary.rdiv, 2, dtypes.INT8),
        (binary.truediv, 0.4, dtypes.FP64),
        (binary.first, 2, dtypes.INT8),
        (binary.second, 5, dtypes.INT8),
        (binary.pow, 32, dtypes.INT8),
        (binary.lt, True, dtypes.BOOL),
        (binary.gt, False, dtypes.BOOL),
        (binary.isgt, 0, dtypes.INT8),
    ]:
        for expr in [2 & s, 2 | s]:
            result = binop(expr).new()
            assert result.value == expected
            assert result.dtype == dtype
            assert result.isequal(binop(2, s).new(), check_dtype=True)
    # Each default goes with its side
    empty = Scalar(dtypes.INT8)
    assert binary.minus(2 | empty, left_default=0, right_default=10).new().value == -8
    assert binary.minus(empty | 2, left_default=0, right_default=10).new().value == -2
    assert binary.minus(2 | s, left_default=0, right_default=10).new().value == -3
    # And so does each literal in a chain
    assert binary.minus(1 & (2 & s)).new().value == 4
    assert binary.minus((2 & s) & 1).new().value == -4
    assert binary.minus(1 | (2 | s)).new().value == 4

    # Once the op is known, a Python literal is typed as `-` types it with the Scalar (weak)
    f32 = Scalar.from_value(2.5, dtype=dtypes.FP32)
    t = Scalar.from_value(True)
    for lit, x in [(2, s), (0.5, s), (0.5, f32), (2, f32), (2, t)]:
        for expr in [lit & x, lit | x]:
            assert binary.minus(expr).new().isequal((lit - x).new(), check_dtype=True)
    assert binary.minus(0.5 & s).new().dtype == dtypes.FP64
    assert binary.minus(0.5 & f32).new().dtype == dtypes.FP32
    assert binary.first(False & t).new().dtype == dtypes.BOOL
    assert binary.lt(False | t).new().value is True
    # 300 does not fit INT8, which `-` reports, and `<` compares it as it is
    with pytest.raises(OverflowError):
        binary.minus(300 & s)
    assert binary.lt(300 & s).new().value is False
    assert binary.gt(300 | s).new().value is True

    # BOOL `&` and `|` with a literal compute themselves, by LAND and LOR
    for expr, expected in [
        (t & True, True),
        (False & t, False),
        (t | False, True),
        (False | t, True),
    ]:
        result = expr.new()
        assert result.dtype == dtypes.BOOL
        assert result.value is expected
    with pytest.raises(TypeError, match="The argument dtypes are INT64 and BOOL"):
        (1 & t).new()
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (s | 2).new()


@pytest.mark.skipif("not supports_udfs")
def test_scalar_infix_literal_keeps_its_side_udt():
    # The op types a literal with a UDT the same on the left as on the right: a lifted op as
    # numpy would, and `first` as an element of the UDT, which 0.5 does not fit
    udt = dtypes.register_anonymous(np.dtype((np.int8, (2,))), "_InfixLiteralI8")
    s = Scalar.from_value([5, 7], udt)
    result = binary.minus((1, 2) & s).new()
    assert result.dtype == udt
    np.testing.assert_array_equal(result.value, [-4, -5])
    result = binary.minus(0.5 | s).new()
    assert result.dtype.np_type == np.dtype((np.float64, (2,)))
    np.testing.assert_array_equal(result.value, [-4.5, -6.5])
    np.testing.assert_array_equal(binary.first([1, 2] & s).new().value, [1, 2])
    with pytest.raises(ValueError, match="does not fit"):
        binary.first(0.5 & s)
    with pytest.raises(TypeError, match="Bad type for argument `left`"):
        object() & s
    # 1e300 overflows a float32 leaf: the op warns once, as `+` does, and `&` does not
    f32s = Scalar.from_value(
        [1, 2], dtypes.register_anonymous(np.dtype((np.float32, (2,))), "_InfixLiteralF32")
    )
    expr = f32s & (1e300, 1.0)  # the tests turn warnings into errors
    with pytest.warns(RuntimeWarning, match="overflow") as record:
        result = binary.plus(expr).new()
    assert len(record) == 1
    np.testing.assert_array_equal(result.value, [np.inf, 3])


@autocompute
@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("INT8", [12, -3]),
        ("INT64", [3037000499, -(2**31) - 1]),  # inexact in FP64
        ("UINT64", [2**32 - 1, 2**32]),
        ("FP32", [0.1, np.inf]),
        ("FP64", [0.1, np.nan]),
    ],
)
def test_square_is_that_of_numpy(dtype, values):
    expected = np.array(values, dtypes.lookup_dtype(dtype).np_type) ** 2
    v = Vector.from_coo([0, 1], values, dtype=dtype)
    A = v.diag()
    for x in [A, A.T, A.apply(unary.identity), v, v[[0, 1]], v[1]]:
        result = (x**2).new()
        assert result.dtype == dtype
        nums = result.value if output_type(x) is Scalar else result.to_coo()[-1]
        np.testing.assert_array_equal(nums, expected[-1] if np.size(nums) == 1 else expected)
    A **= 2
    np.testing.assert_array_equal(A.to_coo()[-1], expected)


@autocompute
@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "INT64", "UINT64", "FP32", "FP64"])
def test_other_powers_are_those_of_numpy(dtype):
    """Only a real or integer base with the int 2 is squared; the rest uses ``binary.pow``."""
    values = np.array([0, 1, 3], dtypes.lookup_dtype(dtype).np_type)
    v = Vector.from_coo([0, 1, 2], values)
    A = v.diag()
    for power in [0, 1, 3, 2.0, 0.5, np.int64(2)]:
        expected = np.power(values, power)  # old versions of ``**`` ignore the type of np.int64
        if expected.dtype == np.int32:  # pragma: no cover (32-bit)
            # NumPy's default integer there, but Python ints make INT64 for us
            expected = expected.astype(np.int64)
        for x in [A, A.T, v]:
            result = (x**power).new()
            assert result.dtype == expected.dtype
            np.testing.assert_allclose(result.to_coo()[-1], expected, rtol=1e-6)
    np.testing.assert_array_equal((v**v).new().to_coo()[-1], [1, 1, 27 if dtype != "BOOL" else 1])
    np.testing.assert_array_equal((3**v).new().to_coo()[-1], [1, 3, 27 if dtype != "BOOL" else 3])
    # In place, the result is cast back, as in any update
    v **= 3
    assert v.dtype == dtype
    np.testing.assert_array_equal(v.to_coo()[-1], (values**3).astype(values.dtype))


@autocompute
def test_numpy_value_on_the_left():
    # numpy's operators defer to ours (__array_priority__), so a numpy scalar or 0-d array on
    # the left is a literal operand, as on the right, and numpy does not compute the result
    s = Scalar.from_value(5, dtype=dtypes.INT8)
    v = Vector.from_coo([0, 2], [5, 6], dtype=dtypes.INT8, size=3)
    A = Matrix.from_coo([0, 1], [1, 0], [5, 6], dtype=dtypes.INT8)
    ops = [
        (operator.add, binary.plus),
        (operator.sub, binary.minus),
        (operator.mul, binary.times),
        (operator.truediv, binary.truediv),
        (operator.pow, binary.pow),
        (operator.lt, binary.lt),
        (operator.le, binary.le),
        (operator.gt, binary.gt),
        (operator.ge, binary.ge),
    ]
    if supports_udfs:  # integer floordiv and numpy.mod are Numba functions
        ops += [(operator.floordiv, binary.floordiv), (operator.mod, binary.numpy.mod)]
    operands = [
        (s, s),
        (s.apply(unary.identity), s),
        (v[0], s),
        (v @ v, (v @ v).new()),
        (v, v),
        (v.apply(unary.identity), v),
        (v[[0, 1, 2]], v),
        (A, A),
        (A.T, A.T.new()),
        (A.apply(unary.identity), A),
        (A[:, :], A),
        (A @ A, (A @ A).new()),
    ]
    for x, computed in operands:
        is_scalar = output_type(x) is Scalar
        cases = ops if is_scalar else [*ops, (operator.eq, binary.eq), (operator.ne, binary.ne)]
        for lit in [np.int16(2), np.float32(0.5), np.array(3)]:
            for infix, binop in cases:
                expected = binop(lit, computed).new()
                assert infix(lit, x).new().isequal(expected, check_dtype=True)
        if is_scalar:
            # A Scalar's `==` is a bool, not numpy's np.bool_
            assert (np.int16(computed.value) == x) is True
            assert (np.int16(computed.value) != x) is False
            with pytest.raises(TypeError, match="unsupported operand"):
                np.int16(2) @ x
        else:
            with pytest.raises(TypeError, match="Bad type for argument `left`"):
                np.int16(2) @ x
            with pytest.raises(TypeError, match="Bad type for argument `left`"):
                np.ones(x.shape[0]) @ x
        # Regression: numpy computed these from s.__array__(), and raised for v and A
        with pytest.raises(TypeError, match="Bad type"):
            np.array([1, 2]) - x
        with pytest.raises(TypeError, match="unsupported operand"):
            np.int16(2) << x

    # `&`, `|` and `^` as with a Python literal
    t = Scalar.from_value(True)
    bv = Vector.from_coo([0, 2], [True, False], size=3)
    for infix in [operator.and_, operator.or_, operator.xor]:
        assert infix(np.False_, t).new().isequal(infix(False, t).new(), check_dtype=True)
    assert (np.True_ ^ bv).new().isequal((True ^ bv).new(), check_dtype=True)
    for infix in [operator.and_, operator.or_]:
        with pytest.raises(TypeError, match="Bad type for argument `left`"):
            infix(np.True_, bv)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (np.int16(2) & s).new()

    # In place, an array minus a Scalar raises too, and leaves the array alone
    arr = np.array([1, 2])
    with pytest.raises(TypeError, match="Bad type"):
        arr -= s
    np.testing.assert_array_equal(arr, [1, 2])
    # Ufuncs convert a Scalar with __array__
    assert np.sin(s) == np.sin(np.int8(5))
    np.testing.assert_array_equal(np.asarray(s), np.array(5, np.int8))
    result = np.subtract(np.int16(2), s)
    assert isinstance(result, np.int16)
    assert result == -3


@autocompute
def test_multi_infix_scalar_auto():
    v1 = Scalar.from_value(1)
    v2 = Scalar.from_value(2)
    v3 = Scalar(int)
    # We differentiate between infix and methods
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_add(v2 & v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_add(v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_union(v2 & v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 & v2).ewise_union(v3, binary.plus, left_default=1, right_default=1)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        v1.ewise_mult(v2 | v3)
    with pytest.raises(TypeError, match="only valid for BOOL"):
        (v1 | v2).ewise_mult(v3)

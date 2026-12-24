"""Functions that use GraphBLAS objects, compiled by Numba (see graphblas/core/compiled).

A function gives the same result with ``njit`` as without it, so most tests run both.
"""

import math
import os
import subprocess
import sys
import textwrap
from types import CellType, FunctionType

import numpy as np
import pytest

import graphblas as gb
from graphblas import (
    Matrix,
    Recorder,
    Vector,
    agg,
    binary,
    monoid,
    replace,
    select,
    semiring,
    unary,
)
from graphblas.exceptions import DimensionMismatch

numba = pytest.importorskip("numba")
from graphblas.compiled import njit  # noqa: E402 isort:skip
from graphblas.core import ffi, lib  # noqa: E402 isort:skip
from graphblas.core.compiled import runtime, types  # noqa: E402 isort:skip

N = 8


@pytest.fixture(autouse=True)
def _is_supported(request):
    if types.IS_SUPPORTED == request.node.name.startswith("test_unsupported"):
        pytest.skip("this needs another version of SuiteSparse:GraphBLAS, or another backend")


def test_unsupported_version():
    """Without the right SuiteSparse:GraphBLAS, the error says what is missing."""
    for func, args in [
        (lambda v: v.nvals, [Vector(int, 3)]),
        (lambda A: A.nvals, [Matrix(int, 3, 3)]),
        (lambda: Vector(int, 3).nvals, []),
    ]:
        with pytest.raises(numba.TypingError, match="only with the suitesparse backend and"):
            njit(func)(*args)


def make_matrix(dtype="INT64", density=0.4, seed=0, n=N):
    rng = np.random.default_rng(seed)
    rows, cols = np.nonzero(rng.random((n, n)) < density)
    values = rng.integers(-3, 4, len(rows)).astype(gb.dtypes.lookup_dtype(dtype).np_type)
    return Matrix.from_coo(rows, cols, values, nrows=n, ncols=n, dtype=dtype)


def make_vector(dtype="INT64", density=0.5, seed=1, n=N):
    rng = np.random.default_rng(seed)
    indices = np.flatnonzero(rng.random(n) < density)
    values = rng.integers(-3, 4, len(indices)).astype(gb.dtypes.lookup_dtype(dtype).np_type)
    return Vector.from_coo(indices, values, size=n, dtype=dtype)


def check(func, *args):
    """Compare ``func(*args)`` with what the compiled function gives for copies of the objects."""
    copies = [arg.dup() if isinstance(arg, (Matrix, Vector)) else arg for arg in args]
    expected = func(*args)
    result = njit(func)(*copies)
    if isinstance(expected, (Matrix, Vector)):
        assert result.isequal(expected, check_dtype=True), (result, expected)
    else:
        assert result == expected
    for arg, copy in zip(args, copies, strict=True):
        if isinstance(arg, (Matrix, Vector)):
            assert copy.isequal(arg, check_dtype=True)


def bfs_level(A, source):
    levels = Vector(int, A.nrows)
    q = Vector(bool, A.nrows)
    q[source] = True
    depth = 0
    while q.nvals > 0:
        levels(q.S) << depth
        q(~levels.S, replace) << semiring.any_pair(q @ A)
        depth += 1
    return levels


def test_bfs():
    """An algorithm with a loop, masks and new objects."""
    check(bfs_level, make_matrix("BOOL", 0.2, n=30), 0)


def test_identity():
    """An object from Python is the same object when it goes back, and a new one is made once."""

    @njit
    def same(v, A):
        w = Vector(float, 3)
        return v, A, w, w

    v, A = make_vector(), make_matrix()
    v2, A2, w1, w2 = same(v, A)
    assert v2 is v
    assert A2 is A
    assert w1 is w2
    assert w1.isequal(Vector(float, 3), check_dtype=True)
    before = sys.getrefcount(v)
    for _ in range(10):
        same(v, A)
    assert sys.getrefcount(v) == before


def test_attributes():
    def func(A, v):
        return A.nrows, A.ncols, A.nvals, v.size, v.nvals, v.get(0, -9), A.get(1, 2, -9)

    check(func, Matrix.from_coo([1], [2], 5, nrows=3, ncols=4), Vector.from_coo([1], 2, size=6))


VECTOR_EXPRESSIONS = [
    lambda w, m, u, v, A: semiring.min_plus(A @ u),
    lambda w, m, u, v, A: semiring.plus_times(A.T @ u),
    lambda w, m, u, v, A: semiring.any_pair(u @ A),
    lambda w, m, u, v, A: semiring.plus_minus(u @ A.T),
    lambda w, m, u, v, A: semiring.ss.min_secondi(A @ u),
    lambda w, m, u, v, A: monoid.max(u | v),
    lambda w, m, u, v, A: binary.minus(u & v),
    lambda w, m, u, v, A: unary.ainv(u),
    lambda w, m, u, v, A: binary.minus(u, 2),
    lambda w, m, u, v, A: binary.minus(2, u),
    lambda w, m, u, v, A: binary.plus(u, 0.5),
    lambda w, m, u, v, A: select.valuegt(u, 0),
    lambda w, m, u, v, A: semiring.ss.any_firsti(A @ u),
]
MATRIX_EXPRESSIONS = [
    lambda A, B: semiring.plus_times(A @ B),
    lambda A, B: semiring.max_plus(A.T @ B.T),
    lambda A, B: binary.minus(A | B),
    lambda A, B: monoid.times(A & B.T),
    lambda A, B: unary.ainv(A.T),
    lambda A, B: select.valuele(A, 1),
]


@pytest.mark.parametrize("i", range(len(VECTOR_EXPRESSIONS)))
def test_vector_expressions(i):
    expr = VECTOR_EXPRESSIONS[i]

    def new(w, m, u, v, A):
        return expr(w, m, u, v, A).new()

    def plain(w, m, u, v, A):
        w << expr(w, m, u, v, A)
        return w

    def masked(w, m, u, v, A):
        w(m.S, binary.plus) << expr(w, m, u, v, A)
        w(~m.V, replace) << expr(w, m, u, v, A)
        return w

    njit_expr = njit(expr)
    args = make_vector(seed=2), make_vector("BOOL"), make_vector(seed=3), make_vector(seed=4)
    for func in [new, plain, masked]:
        compiled_func = njit(_with_expr(func, njit_expr))
        copies = [x.dup() for x in args]
        result = compiled_func(*copies, make_matrix())
        assert result.isequal(func(*args, make_matrix()), check_dtype=True)


def _with_expr(func, expr):
    """Return ``func``, whose only closure variable is ``expr``, with another ``expr``."""
    closure = (CellType(expr),)
    return FunctionType(func.__code__, func.__globals__, func.__name__, None, closure)


@pytest.mark.parametrize("i", range(len(MATRIX_EXPRESSIONS)))
def test_matrix_expressions(i):
    expr = MATRIX_EXPRESSIONS[i]

    def masked(C, M, A, B):
        C(M.S, binary.plus) << expr(A, B)
        C(~M.S, replace) << expr(A, B)
        C << expr(A, B)
        return C

    args = [make_matrix(seed=k) for k in range(4)]
    copies = [x.dup() for x in args]
    result = njit(_with_expr(masked, njit(expr)))(*copies)
    assert result.isequal(masked(*args), check_dtype=True)


def test_store():
    def vector(w, m, u):
        w(m.S) << u
        w(~m.S, binary.plus) << 3
        w << 2
        w(m.V) << 1.5
        w << u
        w[1] = 7
        return w

    def matrix(C, M, A):
        C(M.S) << A.T
        C(~M.S, binary.plus) << A.T
        C(M.V) << 4
        C[1, 2] = 7
        return C

    check(vector, make_vector("FP64"), make_vector("BOOL"), make_vector())
    check(matrix, make_matrix("FP64"), make_matrix("BOOL", seed=3), make_matrix(seed=4))


def test_scalars():
    """A reduction gives a Scalar, whose value is None if there was nothing to reduce."""

    def func(u, v, A):
        a = u.reduce(monoid.plus).new()
        b = A.reduce_scalar(monoid.max).new()
        c = semiring.plus_times(u @ v).new()
        return a.value, b.value, c.value, a.get(-1)

    check(func, make_vector(), make_vector(seed=2), make_matrix())
    check(func, Vector(int, 4), Vector(int, 4), Matrix(int, 4, 4))


def test_get():
    """The default may be of another type than the elements, and indices may be negative."""

    def func(v, A):
        w = Vector(int, 3)
        w[-1] = 5
        w[-3] = v.get(-2, -1)
        return w, v.get(1, -1), v.get(1, math.inf), A.get(-1, -2, 0.5), A.get(0, 0, True)

    for dtype in ["BOOL", "INT8", "UINT8", "INT64", "FP32", "FP64"]:
        v = Vector.from_coo([0, 2], [1, 2], size=4, dtype=dtype)
        A = Matrix.from_coo([2], [1], 1, nrows=3, ncols=3, dtype=dtype)
        w, *expected = func(v, A)
        w2, *result = njit(func)(v, A)
        assert w2.isequal(w)
        assert result == expected


@pytest.mark.skipif("not gb.dtypes._supports_complex")
@pytest.mark.parametrize("dtype", ["FC32", "FC64"])
def test_complex(dtype):
    def func(u, v):
        w = semiring.plus_times(u @ v).new()
        x = binary.plus(u | v).new()
        x << binary.times(x, 2)
        return x, u.get(0, 0j), u.get(1, -1), u.reduce(monoid.plus).new().value, w.value

    u = Vector.from_coo([0, 2], [1 + 2j, 3 - 1j], size=3, dtype=dtype)
    v = Vector.from_coo([0, 1], [1j, 2], size=3, dtype=dtype)
    x, *expected = func(u, v)
    x2, *result = njit(func)(u, v)
    assert x2.isequal(x, check_dtype=True)
    assert result == expected


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "INT64", "UINT64", "FP32", "FP64"])
def test_select_by_value(dtype):
    """The number may not fit the dtype, and SuiteSparse 10.5.1 casts the elements wrongly."""

    @njit
    def func(v, x):
        return select.valuegt(v, x).new(), select.valueeq(v, x).new()

    v = Vector.from_coo([0, 1, 2], [0, 1, 100], size=4, dtype=dtype)
    for x in [1, 100, -1, 300, 2**53 + 1, 0.0, 0.5, 0.1, 1e30, math.inf, math.nan]:
        for result, op in zip(func(v, x), [select.valuegt, select.valueeq], strict=True):
            assert result.isequal(op(v, x).new(), check_dtype=True), x
    if dtype != "BOOL":  # a number that fits is not left to python-graphblas
        before = runtime.fallback.count
        func(v, 1)
        assert runtime.fallback.count == before
    A = make_matrix("INT8")
    check(lambda A, k: select.tril(A, k).new(), A, 300)


def _numbers_too_large():
    def set_element(v, x):
        v[0] = x

    def set_all(v, x):
        v << x

    def accumulate(v, x):
        v(binary.plus) << x

    def combine(v, x):
        binary.plus(v, x).new()

    return [set_element, set_all, accumulate, combine]


@pytest.mark.parametrize("func", _numbers_too_large())
def test_numbers_that_do_not_fit(func):
    """They raise as in Python, instead of wrapping around."""
    compiled_func = njit(func)
    for dtype, fits, too_large in [
        ("INT8", [-128, 127], [-129, 128, 2**40]),
        ("UINT8", [0, 255], [-1, 256]),
        ("UINT64", [0, 2**63 - 1], [-1]),
    ]:
        for x in fits:
            v = Vector.from_coo([0], 0, size=2, dtype=dtype)
            compiled_func(v, x)
        for x in too_large:
            v = Vector.from_coo([0], 0, size=2, dtype=dtype)
            for f in [func, compiled_func]:
                with pytest.raises(OverflowError, match="out of bounds|too large"):
                    f(v, x)


def test_floats_that_do_not_fit():
    @njit
    def func(v, x):
        v[0] = x

    for dtype, low, high in [("INT8", -129, 128), ("UINT8", -1, 256), ("INT64", -(2**63), 2**63)]:
        v = Vector(dtype, 2)
        for x in [low, high, math.inf, -math.inf]:
            if x == -(2**63):  # it fits
                x *= 1.001
            with pytest.raises(OverflowError):
                func(v, float(x))
        with pytest.raises(ValueError, match="NaN"):
            func(v, math.nan)
        assert v.nvals == 0
        for x in [low + 0.5 if dtype != "INT64" else low, math.nextafter(high, 0)]:
            func(v, float(x))
            assert v.get(0) == int(x)


def test_numbers_beside_a_small_dtype():
    """A comparison raises too, where Python would use another dtype."""

    @njit
    def less(v, x):
        return binary.lt(v, x).new()

    @njit
    def get(v, x):
        return v.get(1, x)

    v = Vector.from_coo([0], [1], size=2, dtype="UINT8")
    with pytest.raises(OverflowError):
        less(v, -1)
    assert get(v, -1) == -1
    v = Vector.from_coo([0], [1], size=2, dtype="UINT64")
    with pytest.raises(OverflowError):
        get(v, -1)


@njit
def _multiply(A, v):
    return semiring.plus_times(A @ v).new()


@njit
def _update_in_python(C, A, B):
    C(A.S, replace) << binary.times(A & B)


def test_errors():
    """An error of GraphBLAS raises the same exception as in Python."""

    @njit
    def set_value(v, i):
        v[i] = 1

    for i in [99, 3, -4]:
        with pytest.raises(IndexError, match="out of range"):
            set_value(Vector(int, 3), i)
    A = make_matrix()
    with pytest.raises(DimensionMismatch, match="GrB_mxv"):
        _multiply(A, Vector(int, 3))
    before = runtime.fallback.count
    with pytest.raises(DimensionMismatch):
        _update_in_python(A, A, Matrix(int, 3, 3))
    assert runtime.fallback.count == before + 1


def test_try_is_refused():
    """Numba can free an object twice, or not catch an error, if compiled code catches errors."""

    def catch(A, B):
        try:
            A << unary.abs(B)
        except Exception:
            return True
        return False

    def clean_up(A, B):
        try:
            A << unary.abs(B)
        finally:
            A.clear()

    def catch_in_inner(A, B):
        def inner():
            try:
                A << unary.abs(B)
            except Exception:
                return True
            return False

        return inner()

    for func in [catch, clean_up, catch_in_inner]:
        with pytest.raises(numba.core.errors.UnsupportedError, match="Catch the error in Python"):
            njit(func)(Matrix(int, 3, 3), Matrix(int, 2, 2))


def test_matrix_after_an_error():
    """SuiteSparse could free the text of the error twice. See test_error_text.py."""

    @njit
    def update(A, B):
        A << unary.abs(B)

    text = ffi.new("char**")
    for _ in range(3):
        A = Matrix(float, 1000, 1000)
        A[5, 7] = 1
        with pytest.raises(DimensionMismatch, match="output is 1000-by-1000"):
            update(A, Matrix(float, 4, 4))
        assert lib.GrB_Matrix_error(text, A.gb_obj[0]) == lib.GrB_SUCCESS
        assert ffi.string(text[0]) == b""
        assert A.mxv(Vector.from_scalar(1.0, 1000)).new().nvals == 1
        A[1, 1] = 2
        assert A.nvals == 2


def test_interrupt(monkeypatch):
    """Ctrl-C can come while python-graphblas does an update for compiled code."""

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runtime, "_combine", interrupt)
    A = make_matrix()
    with pytest.raises(KeyboardInterrupt):
        _update_in_python(A, A, A)
    assert A.isequal(make_matrix())


def test_user_defined_operators():
    """A user's operators work by name and without one, but such code is not cached on disk."""
    plus = monoid.plus

    def capped(x, y):
        return min(x + y, 4)

    op = gb.core.operator.BinaryOp.register_anonymous(capped, "capped")
    sr = gb.core.operator.Semiring.register_anonymous(plus, op, "plus_capped")

    def func(A, u):
        w = sr(A @ u).new()
        w(op) << sr(u @ A)
        w << op(w | u)
        return w

    check(func, make_matrix(), make_vector())


def _bad_update(w, m, A, u):
    w(m.S) << semiring.plus_times(A @ u)
    w(m.S, binary.plus) << semiring.plus_times(u @ A)
    return w


@pytest.mark.parametrize("density", [0.05, 1])
def test_large_masked_sums(density):
    """Here SuiteSparse might never return, so python-graphblas chooses the method."""
    n = 600
    A = make_matrix(density=0.02, n=n)
    A[3, :] = 1  # more than 256 entries
    before = runtime.fallback.count
    args = make_vector(n=n), make_vector("BOOL", 0.8, 7, n=n), A, make_vector(density=density, n=n)
    check(_bad_update, *args)
    assert runtime.fallback.count == before + 2


@pytest.mark.parametrize("ndim", [1, 2])
def test_large_masked_sums_with_few_entries(ndim):
    """A mask can be bitmap and have few entries, and SuiteSparse might never return here too."""
    n = 100_000
    cols = np.unique(np.concatenate([np.arange(1500) * 16, np.arange(1, n, 77)]))
    A = Matrix.from_coo(np.ones(cols.size, int), cols, 1, nrows=4, ncols=n)

    def func(w, m, v, A):
        w(m.S) << semiring.plus_times(v @ A)
        return w

    before = runtime.fallback.count
    if ndim == 1:
        m = Vector.from_coo(np.arange(1500) * 16, True, size=n)
        args = Vector(int, n), m, Vector.from_coo([1], [2], size=4), A
    else:
        m = Matrix.from_coo(np.zeros(1500, int), np.arange(1500) * 16, True, nrows=1, ncols=n)
        args = Matrix(int, 1, n), m, Matrix.from_coo([0], [1], [2], nrows=1, ncols=4), A
    m.ss.config["sparsity_control"] = "bitmap"
    result = njit(func)(*args)
    assert runtime.fallback.count == before + 1
    assert result.nvals == 1500


def test_left_to_python():
    """An update that needs a rare workaround is done by python-graphblas."""

    def func(C, A, B):
        C(A.S, replace) << binary.times(A & B)
        return C

    before = runtime.fallback.count
    check(func, make_matrix(seed=1), make_matrix(), make_matrix(seed=2))
    assert runtime.fallback.count == before + 1


def test_cache_in_another_process(tmp_path):
    """Numba can load a compiled function in another process, where all addresses differ.

    It compiles again if the version of this package is another one.
    """
    (tmp_path / "cached.py").write_text(textwrap.dedent("""
            import sys
            import graphblas as gb
            from graphblas import Matrix, binary, semiring
            from graphblas.compiled import njit
            from graphblas.core.compiled import types

            types.VERSION += sys.argv[1]

            @njit(cache=True)
            def new(n):
                v = gb.Vector(float, n)
                v[0] = 1
                return v

            @njit(cache=True)
            def func(A):
                v = new(A.nrows)
                v(v.S, binary.plus) << semiring.min_plus(A @ v)
                return v

            assert new(3).nvals == 1
            v = func(Matrix.from_coo([0, 1], [0, 1], 2.5))
            assert v.isequal(gb.Vector.from_coo([0], 4.5, size=2)), v
            print(*(sum(f.stats.cache_hits.values()) for f in [new, func]))
            """))
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "cache")}
    for version, hits in [("1", "0 0"), ("1", "1 1"), ("2", "0 0")]:
        result = subprocess.run(
            [sys.executable, str(tmp_path / "cached.py"), version],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == hits


def _store_and_update(w, u, x):
    def double(y):
        return 2 * y

    w << u
    w(w.S) << binary.plus(w, 1)
    w[0] = 9
    return double(x.sum())


def _store_before_view(w, u, x):
    v = Vector(int, u.size)
    m = v.S
    v[1] = 5
    y = np.array([2 * i for i in range(4)])
    w << u
    w(m) << 1
    return y.sum() + (x << 1).sum() + (x[0] << 2)


def _store_in_closure(w, u, x):
    def store(i):
        w[i] = i
        w(w.S) << binary.plus(w, 1)
        x[i] = 7
        return 1

    y = x
    return sum([store(i) for i in range(4)]) + y.sum()


@pytest.mark.parametrize("func", [_store_and_update, _store_before_view, _store_in_closure])
def test_updates_are_not_dead_code(func):
    """Nothing uses the result of ``w << u``, or ``w`` itself later, but Numba must not remove it.

    It does so in a function that has a function inside, or an array comprehension.
    """
    args = Vector(int, N), make_vector(), np.arange(4)
    copies = Vector(int, N), make_vector(), np.arange(4)
    assert njit(func)(*copies) == func(*args)
    assert copies[0].isequal(args[0], check_dtype=True)
    assert copies[1].isequal(args[1], check_dtype=True)
    assert args[0].nvals > 0


def _local_functions(w):
    def outer():
        def inner():
            two = lambda: 2  # noqa: E731
            w[two()] = 5
            w(binary.plus) << two()
            return two()

        w(binary.plus) << inner()
        return inner()

    w(binary.plus) << outer()
    return outer()


def _local_array(w):
    def fill():
        w << 1
        return np.array([2 * i for i in range(3)]).sum()

    return fill()


def _object_mode(w):
    with numba.objmode():
        two = lambda: 2  # noqa: E731
        w[two()] = 9
        w(binary.plus) << two()
    return 0


def _containers(w):
    one = lambda: 1  # noqa: E731
    vectors = [w.dup() for i in range(3)]
    vectors[1] << one()
    for i, x in enumerate(vectors):
        w(binary.plus) << binary.plus(x, i)
    for x, y in zip((w, vectors[0]), (5, 6)):  # noqa: B905
        x(binary.plus) << one() + y
    return len(vectors)


def _queue(w):
    todo, count = [w.dup(), w.dup()], 0
    while todo:
        w(binary.plus) << todo.pop()
        count += 1
    return count if not todo else -1


def _comprehensions(w):
    numbers = [2 * i for i in range(3)]
    vectors = [binary.plus(w, i).new() for i in numbers if i > 0]
    w(binary.plus) << vectors[-1]
    squares = {i: i * i for i in range(3)}
    i = sum([x.nvals for x in vectors])
    return i + len(numbers) + squares[2]


def _default_argument(w):
    def fill(x=w):
        one = lambda: 1  # noqa: E731
        x << one()
        return one()

    return fill()


@pytest.mark.parametrize(
    "func",
    [
        _local_functions,
        _local_array,
        _object_mode,
        _containers,
        _queue,
        _comprehensions,
        _default_argument,
    ],
)
def test_updates_in_other_code(func):
    """Numba removes dead code from these parts of a function by themselves."""
    check(func, make_vector())


def _delete_item(x):
    del x[0]


def _delete_slice(x):
    del x[:1]


def _assign_slice(x):
    x[:1] = [x[1], x[0]]


@pytest.mark.parametrize("func", [lambda x: x.pop(0), _delete_item, _delete_slice, _assign_slice])
def test_removing_items_is_refused(func):
    """If ``append`` follows one of these, Numba releases an item once too often, and can crash."""
    v = make_vector()
    with pytest.raises(numba.core.errors.UnsupportedError, match=r"Use `x\.pop\(\)`"):
        njit(func)([v, v])
    compiled = njit(func)
    njit(lambda n: compiled([n, n, n]))(1)  # a list of numbers is fine


# Numba removes the update from each of these if it compiles them without our step, since it removes
# dead code from a function that has a lambda
def _fill(x):
    one = lambda: 1  # noqa: E731
    x << 7
    return one()


def _fill_item(x):
    one = lambda: 1  # noqa: E731
    x[0] << 7
    return one()


def _fill_nested_item(x):
    one = lambda: 1  # noqa: E731
    x[0][0] << 7
    return one()


def _fill_each(x):
    one = lambda: 1  # noqa: E731
    for y in x:
        y << 7
    return one()


def _fill_first_of_each(x):
    one = lambda: 1  # noqa: E731
    for y, _ in x:
        y << 7
    return one()


def _overload(**options):
    def decorator(func):
        def overloaded(x):
            raise NotImplementedError

        numba.extending.overload(overloaded, **options)(lambda x: func)
        return overloaded

    return decorator


OTHER_DECORATORS = {
    "njit": numba.njit,
    "njit_inline": numba.njit(inline="always"),
    "register_jitable": numba.extending.register_jitable,
    "register_jitable_inline": numba.extending.register_jitable(inline="always"),
    "overload": _overload(),
    "overload_inline": _overload(inline="always"),
    "overload_may_inline": _overload(inline=lambda *args: True),
}
if hasattr(numba, "generated_jit"):  # not in recent versions of Numba
    OTHER_DECORATORS["generated_jit"] = lambda func: numba.generated_jit(lambda x: func)
WAYS_TO_PASS = {
    "object": (_fill, lambda fill: lambda w: fill(w)),  # noqa: PLW0108
    "updater": (_fill, lambda fill: lambda w: fill(w(binary.plus))),
    "star": (_fill, lambda fill: lambda w: fill(*(w,))),
    "tuple": (_fill_item, lambda fill: lambda w: fill((w, 1.5))),
    "nested_tuple": (_fill_nested_item, lambda fill: lambda w: fill(((w, 1), 1.5))),
    "list": (_fill_item, lambda fill: lambda w: fill([w])),
    "list_of_tuples": (_fill_nested_item, lambda fill: lambda w: fill([(w, 1.5)])),
    "iterator": (_fill_each, lambda fill: lambda w: fill(iter([w]))),
    "zip": (_fill_first_of_each, lambda fill: lambda w: fill(zip([w], [1]))),  # noqa: B905
}
REFUSED = r"Use `graphblas\.compiled\.njit`|cannot be in this"


@pytest.mark.parametrize("decorator", OTHER_DECORATORS)
@pytest.mark.parametrize("way", WAYS_TO_PASS)
def test_code_of_other_decorators(decorator, way):
    """No function that lacks our step gets an object, or it could lose an update."""
    fill, get_caller = WAYS_TO_PASS[way]
    caller = get_caller(OTHER_DECORATORS[decorator](fill))
    with pytest.raises(numba.core.errors.NumbaError, match=REFUSED):
        njit(caller)(make_vector())


def test_code_of_others_from_python():
    """The same for functions that ``numba.njit`` compiles and Python calls."""
    w = make_vector()
    make = njit(lambda n: Vector(int, n))
    make_tuple = njit(lambda n: (Vector(int, n), 1.5))
    fill, fill_item = numba.njit(_fill), numba.njit(_fill_item)
    call = numba.njit(lambda func, x: func(x))
    signature = numba.int64(numba.typeof(w))
    for func in [
        lambda: fill(w),
        lambda: fill_item((w, 1.5)),
        lambda: fill_item([w]),
        lambda: numba.njit(lambda n: fill(make(n)))(3),
        lambda: numba.njit(lambda n: make(n) is None)(3),
        lambda: numba.njit(lambda n: len(make_tuple(n)))(3),
        lambda: call(njit(_fill), w),
        lambda: numba.njit(signature)(_fill),
        lambda: numba.cfunc(signature)(_fill),
        lambda: numba.typed.List([w]),
        lambda: numba.experimental.jitclass([("w", numba.typeof(w))])(_Holder)(w),
    ]:
        with pytest.raises((numba.core.errors.NumbaError, TypeError), match=REFUSED):
            func()


@pytest.mark.parametrize("func", [lambda x: len(x.copy()), lambda x: x.reverse()])
def test_functions_of_numba(func):
    """Numba compiles these when they are used, so they cannot get an object either."""
    v = make_vector()
    with pytest.raises(numba.core.errors.NumbaError, match="with functions of its own"):
        njit(func)([v, v])
    compiled = njit(func)
    njit(lambda n: compiled([n, n]))(1)  # a list of numbers is fine


def test_code_without_types():
    """Numba compiles these in other ways, without our objects."""
    kernel = numba.stencil(lambda a, x: _fill(x) + a[0], standard_indexing=("x",))
    object_mode = numba.jit(forceobj=True)(_fill)
    for func in [lambda w: kernel(np.ones(3), w).sum(), lambda w: 1 + object_mode(w)]:
        w = make_vector()
        with pytest.raises(numba.core.errors.NumbaError):
            njit(func)(w)
        assert w.isequal(make_vector())


class _Holder:
    def __init__(self, w):
        self.w = w


def _fill_field(x):
    one = lambda: 1  # noqa: E731
    x.w << 7
    return one()


@pytest.mark.parametrize("name", [None, "Holder"])
def test_struct(name):
    """Numba does not say what a struct has when it gives one to a function."""
    from numba.experimental import structref

    @structref.register
    class HolderType(numba.types.StructRef):
        def __init__(self, fields):
            super().__init__(fields)
            self.name = name or self.name

    holder = HolderType([("w", numba.typeof(Vector(int, 3)))])
    fill = numba.extending.register_jitable(_fill_field)

    @njit
    def func(w):
        s = structref.new(holder)
        s.w = w
        return fill(s)

    with pytest.raises(numba.core.errors.NumbaError, match="cannot be in this"):
        func(Vector(int, 3))


def test_yield_is_refused():
    """Numba frees an object twice if Python runs a compiled generator to its end."""

    def generate(v):
        yield v

    with pytest.raises(numba.core.errors.UnsupportedError, match="cannot have `yield`"):
        njit(generate)(Vector(int, 3))


def _set_in_branch(v, k):
    if k:
        x = v.dup()
    return x.nvals


def _set_in_loop(v, k):
    for _ in range(k):
        x = v.dup()
    return x


def _tuple_in_branch(v, k):
    if k:
        x = (v, 1)
    return x[0].nvals


@pytest.mark.parametrize("func", [_set_in_branch, _set_in_loop, _tuple_in_branch])
def test_variable_without_a_value(func):
    """Python raises UnboundLocalError. Numba would use a null pointer."""
    v = make_vector()
    with pytest.raises(UnboundLocalError):
        func(v, 0)
    with pytest.raises(numba.core.errors.UnsupportedError, match="`x` may have no value"):
        njit(func)(v, 0)


@pytest.mark.parametrize("dtype", ["BOOL", "INT32", "UINT64", "FP32"])
def test_positional_operators(dtype):
    """These use no value, so the dtype of a number does not adapt to the other operand."""
    v = make_vector(dtype)
    for name in ["firsti", "firsti1", "firstj", "firstj1", "secondi", "secondi1", "secondj1"]:
        op = getattr(binary.ss, name)
        check(lambda v, op: op(v, 2).new(), v, op)
        check(lambda v, op: op(2, v).new(), v, op)
        check(lambda v, op: op(v, 2.5).new(), v, op["INT32"])


def test_needs_our_njit():
    """``numba.njit`` would remove updates, so it cannot compile functions with these objects."""

    def store(v):
        v[1] = 5
        return 1

    def new(n):
        return Vector(int, n).size

    def calls(func):
        def caller(x):
            return func(x)

        return njit(caller)

    v = Vector(int, 3)
    for decorator in [numba.njit, numba.njit(inline="always")]:
        store_compiled = decorator(store)
        for func, arg in [
            (store_compiled, v),
            (calls(store_compiled), v),
            (decorator(new), 3),
        ]:
            with pytest.raises(numba.core.errors.NumbaError, match=r"graphblas\.compiled\.njit"):
                func(arg)
    assert calls(njit(inline="always")(store))(v) == 1
    assert v.get(1) == 5
    code = """
import numba
from graphblas import Vector
try:
    numba.njit(lambda v: v.nvals)(Vector(int, 3))
except TypeError as exc:
    print(exc)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=300
    )
    assert "Use `graphblas.compiled.njit` instead" in result.stdout, result.stderr
    assert not result.stderr


some_vector = Vector.from_coo([0], 1)
UNSUPPORTED = [
    (lambda v, A: A.mxv(v), "cannot use `mxv` of a Matrix"),
    (lambda v, A: v[0].new(), "use `v.get"),
    (lambda v, A: v.get(0), "only as `v.get"),
    (lambda v, A: v.get(0, "a"), "only as `v.get"),
    (lambda v, A: v.dup(float), "only as `x.dup"),
    (lambda v, A: v.reduce(agg.sum).new(), "Use a monoid"),
    (lambda v, A: v.reduce(binary.minus).new(), "need a Monoid here"),
    (lambda v, A: (A @ v).new(), "only as `semiring.plus_times"),
    (lambda v, A: semiring.plus_times(A @ v).new(float), "only as `semiring.plus_times"),
    (lambda v, A: v << A @ v, "Choose an operator"),
    (lambda v, A: v << A, "cannot store"),
    (lambda v, A: binary.plus(A | v).new(), "cannot combine a Matrix and a Vector"),
    (lambda v, A: binary.plus(v | v, 1).new(), "Name each expression"),
    (lambda v, A: gb.indexunary.rowindex(v, 1).new(), "need a BinaryOp or a Monoid here"),
    (lambda v, A: Vector(int), r"only an empty `Vector\(dtype, size\)`"),
    (lambda v, A: v(A.S) << 1, "mask of a Vector must be a Vector"),
    (lambda v, A: v(replace) << 1, "needs a mask"),
    (lambda v, A: v(mask=v.S) << 1, "cannot use `mask=` here"),
    (lambda v, A: some_vector.nvals, "as an argument"),
]


def _set_all(v, A):
    v[:] = 1


def _set_masked(v, A):
    v(v.S)[:] = 1


@pytest.mark.parametrize(
    ("func", "message"),
    [*UNSUPPORTED, (_set_all, "use `w << x`"), (_set_masked, "use `w << x`")],
)
def test_not_available(func, message):
    """What compiled functions cannot do is an error that says what to do instead."""
    with pytest.raises(numba.TypingError, match=message):
        njit(func)(make_vector(), make_matrix())


def test_arguments_not_available():
    A = make_matrix()
    udt = Vector(gb.dtypes.lookup_dtype(np.dtype([("x", int)], align=True)), 3)
    for arg, message in [
        (A.T, "use `A.T` in the compiled function"),
        (A.S, "use `m.S`"),
        (gb.Scalar.from_value(1), "Pass the value"),
        (udt, "user-defined type"),
    ]:
        with pytest.raises((numba.TypingError, TypeError), match=message):
            njit(lambda x: None)(arg)


def test_user_defined_types():
    """They cannot come in through an operator or a dtype either."""
    udt = gb.dtypes.lookup_dtype(np.dtype([("x", int), ("y", float)], align=True))
    to_udt = gb.core.operator.UnaryOp.register_anonymous(
        lambda x: (x, 1.5), "to_udt", is_udt=True, ret_dtype=udt
    )
    for func in [lambda v: to_udt(v).new().nvals, lambda v: Vector(udt, v.size).nvals]:
        with pytest.raises(numba.TypingError, match="user-defined type"):
            njit(func)(Vector.from_coo([0], 1))


def test_operator_as_argument():
    def func(A, v, op, dtype):
        w = Vector(dtype, A.nrows)
        w << op(A @ v)
        return w

    for op in [semiring.min_plus, semiring.plus_times, semiring.plus_times["FP64"]]:
        check(func, make_matrix(), make_vector(), op, gb.dtypes.FP32)


def test_subclass():
    """In Python, objects of a subclass do not mix with others, and may do other things."""

    class SubVector(Vector):
        pass

    func = njit(lambda v: v.nvals)
    assert func(Vector(int, 3)) == 0
    for _ in range(2):
        with pytest.raises(TypeError, match=r"not a subclass \(SubVector\)"):
            func(SubVector(int, 3))


def test_parallel():
    """The threads of ``prange`` would share objects without a lock."""
    with pytest.raises(ValueError, match="with `prange` as a function of its own"):
        njit(parallel=True)


def test_recorder():
    """A Recorder does not see the calls of compiled code, and says so."""
    A = make_matrix()
    v = make_vector()
    _multiply(A, v)
    with Recorder() as rec:
        _multiply(A, v)
    assert [line.split(" is used by a compiled")[0] for line in rec.data] == [
        f"/* {A.name}",
        f"/* {v.name}",
    ]

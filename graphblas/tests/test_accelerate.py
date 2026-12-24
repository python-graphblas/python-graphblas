"""The optional C accelerator does what the Python code does. See ``core/accelerate.py``."""

import copy
import ctypes
import gc
import inspect
import itertools
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import tracemalloc
import weakref

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Scalar, Vector, binary, dtypes, monoid, semiring, unary
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import base, ffi, lib, suitesparse_bugs
from graphblas.core.accelerate import _accel
from graphblas.core.expr import Updater
from graphblas.core.matrix import TransposedMatrix
from graphblas.exceptions import DimensionMismatch, NullPointer, OutOfMemory

from .conftest import autocompute, skip_on_emscripten

pytestmark = pytest.mark.skipif(_accel is None, reason="needs the accelerator")


@pytest.fixture
def _no_recorder():
    if base._is_recording():
        pytest.skip("the accelerator leaves every call to Python while a Recorder runs")


# Each line runs on new objects; see ``get_outcomes``. Those of the accelerator must be the same as
# those of the Python code, also if they are errors.
CASES = """
v[1].value
v[-3].value
v[0].value
v[4]
v[-5]
v[True]
v[np.int8(1)].value
v[1.0]
v[1].new()
v[1].new(name="x").name
v[1].new(int)
v[1].new(is_cscalar=True)
v.get(1)
v.get(0)
v.get(0, 7)
v.get(9)
v.get(index=1)
b.get(1)
z.get(1)
A[0, 1].value
A[0, 0].value
A[0]
A[0, 5]
A.T[1, 0].value
A.get(0, 1)
A.get(0, 0, "none")
A.get(0)
1 in v
0 in v
9 in v
"a" in v
(0, 1) in A
(0, 0) in A
(0, 1, 2) in A
v[0] = 1.5
v[0] = 3
v[0] = True
v[0] = 1j
v[0] = np.float32(1.5)
v[0] = "a"
v[9] = 1
v[1] = Scalar(float)
b[0] = 5
b[0] = 0.5
z[0] = 1.5
u[0] = 200
u[0] = -1
u[0] = 100
u[0] = 1.5
u[0] = 2**70
A[0, 0] = 5
A[0, 0] = 2.5
A[0, 9] = 5
A[0] = 5
Vector()
Vector(int)
Vector(int, 3)
Vector("FP32", size=3)
Vector(np.int8, 3)
Vector(np.dtype("int8"), 3)
Vector(dtype=bool, size=3)
Vector(int, -1)
Vector(int, 2.5)
Vector(int, True)
Vector(int, 2**70)
Vector(int, 2**63)
Vector("nope", 3)
Vector([1, 2])
Vector(int, 3, 4)
Vector(int, 3, size=4)
Vector(int, 3, name="x").name
Vector(int, 3, nope=1)
Matrix()
Matrix(int, 2, 3)
Matrix(int, nrows=2, ncols=3)
Matrix(int, 2)
Matrix(int, 2, -1)
Matrix(int, 2, 3, name="x").name
v.dup()
v.dup(int)
v.dup(dtype=int)
v.dup(clear=True)
v.dup(int, clear=True)
v.dup(mask=m.S)
v.dup(name="x").name
v.dup(nope=1)
v.dup("nope")
A.dup()
A.dup(clear=True)
A.T.dup()
v.wait()
v.wait("complete")
v.wait("nope")
A.wait()
A.T.wait()
v.nvals
A.nvals
A.T.nvals
v.apply(unary.ainv)
v.apply(unary.ainv).new()
v.apply(unary.ainv).new(name="x").name
v.apply(unary.ainv).new(int)
v.apply(unary.ainv).new(mask=m.S)
v.apply(unary.ainv).new(nope=1)
v.apply(unary.sqrt).new()
v.apply(unary.ainv).nvals
v.apply(unary.ainv).get(1)
v.apply(binary.plus, right=1).new()
v.apply(binary.plus).new()
v.apply("nope")
A.T.apply(unary.ainv).new()
binary.plus(v | w).new()
binary.plus(v & w).new()
binary.minus(w | v).new()
binary.lt(v & w).new()
monoid.min(v | w).new()
binary.plus(v | long)
binary.plus(v | A).new()
binary.plus(A | A.T).new()
binary.plus(v @ w)
semiring.min_plus(A @ v).new()
semiring.min_plus(v @ A).new()
semiring.min_plus(A @ B).new()
semiring.min_plus(A @ B.T).new()
semiring.min_plus(A.T @ B).new()
semiring.min_plus(A @ long)
semiring.min_plus(A @ E).new()
semiring.min_plus(v @ w).new()
semiring.min_plus(v | w)
(A @ v).new()
v | long
A @ long
v.reduce()
v.reduce().new()
v.reduce(monoid.max).new()
v.reduce(monoid.max).value
v.reduce(monoid.max).get(0)
v.reduce(monoid.max).new(name="x").name
v.reduce(monoid.max).new(is_cscalar=True)
v.reduce(monoid.max, allow_empty=False).new()
v.reduce(binary.plus).value
v.reduce(binary.minus)
v.reduce(gb.agg.mean).value
v.reduce("nope")
empty.reduce().value
empty.reduce().get(0)
empty.reduce().get()
empty.reduce().is_empty
empty.reduce(allow_empty=False).value
A.reduce_scalar().value
A.T.reduce_scalar().value
A.reduce_rowwise().new()
A.reduce_columnwise().new()
A.reduce_rowwise(monoid.max).new()
A.reduce_columnwise(binary.plus).new()
A.T.reduce_rowwise().new()
A.reduce_rowwise(gb.agg.count).new()
A.reduce_rowwise(binary.minus).new()
E.reduce_rowwise().new()
Scalar.from_value(1)
Scalar.from_value(1.5)
Scalar.from_value(True)
Scalar.from_value(1, float)
Scalar.from_value(1, is_cscalar=True)
Scalar.from_value(2**70)
Scalar.from_value("a")
Scalar.from_value(1.5).get()
Scalar(int).get()
Scalar(int).get(3)
Scalar(int, is_cscalar=True).get(3)
Scalar(int).nvals
Scalar(int).is_empty
Scalar(int, is_cscalar=True).nvals
Scalar(int, is_cscalar=True).is_empty
Scalar.from_value(1).nvals
Scalar.from_value(1).is_empty
Scalar.from_value(1).value
v << w
v << long
v << A
v << z
v << w.apply(unary.ainv)
v << binary.plus(v | w)
v << binary.plus(v & w)
v << semiring.min_plus(A @ v)
v << v.apply(unary.ainv)
v << 1
v << 2.5
v << True
v << 1j
v << "a"
v << Scalar(float)
v << v[1]
v << v[[0, 1, 2, 3]]
v << A.reduce_rowwise()
v << v.reduce()
u << 200
u << -1
u << 1.5
u << w
b << w
A << B
A << A.T
A << 1
A << semiring.min_plus(A @ B)
A << semiring.min_plus(A @ E)
v.update(w)
v.update(w, nope=1)
v(m.S) << w
v(m.V) << w
v(~m.S) << w
v(~m.V) << w
v(m.S, replace=True) << w
v(gb.replace, m.S) << w
v(mask=m.V, accum=binary.plus, replace=True) << w
v(mask=m.V, accum=monoid.plus) << w
v(replace=True) << w
v(m) << w
v(v) << w
v(M.S) << w
v(m.S, mask=m.S) << w
v(m.S, m.S) << w
v(binary.plus) << w
v(monoid.plus) << w
v(binary.plus, accum=binary.plus) << w
v("+") << w
v("nope") << w
v(binary.plus[int]) << w
v(binary.lt) << w
v(semiring.plus_times) << w
v(None) << w
v(nope=1) << w
v(m.S, nthreads=1) << w
v(m.S).update(w)
v(m.S, binary.plus) << w.apply(unary.ainv)
v(m.S, binary.plus) << binary.plus(v | w)
v(m.S, binary.plus) << binary.plus(v & w)
v(m.S, binary.plus) << semiring.min_plus(A @ w)
v(m.S, binary.plus) << semiring.min_plus(w @ A)
v(~m.S, binary.plus) << semiring.min_plus(w @ A)
v(m.S, binary.plus) << A.reduce_rowwise()
v(m.S) << 1
v(~m.V) << 1
v(~m.V, replace=True) << 1
v(m.S, binary.plus) << 1
v(binary.plus) << 2.5
v(m.S) << long
v(long.S) << w
v(m.S)[:] << w
v(m.S)[1] << 5
v(input_mask=m.S) << w[:]
A(M.S) << B
A(~M.S, replace=True) << B
A(M.V, binary.plus) << B
A(m.S) << B
A(M.S, binary.plus) << semiring.min_plus(A @ B)
A(M.S, binary.plus) << binary.plus(A & B)
A(M.S, replace=True) << binary.plus(A & B)
A(M.S) << B.apply(unary.ainv)
A(~M.S) << 3
s << v.reduce()
s(binary.plus) << v.reduce()
s(m.S) << v.reduce()
sorted(v(m.S, binary.plus).kwargs)
v(m.S).kwargs["accum"]
v(m.S).opts
v(m.S).parent is v
bool(v(m.S))
Vector.from_coo(I, X)
Vector.from_coo(I, X, size=9)
Vector.from_coo(I, X, size=2)
Vector.from_coo(I, X, size=9, name="x").name
Vector.from_coo(I, X, int)
Vector.from_coo(I, X[:2])
Vector.from_coo(I, 1)
Vector.from_coo(I, X > 1)
Vector.from_coo(I, X.astype("f4"))
Vector.from_coo(I, X.astype(">f8"))
Vector.from_coo(I, X.astype("c8"))
Vector.from_coo(I, X.astype("f2"))
Vector.from_coo(I, np.array([[1, 2], [3, 4], [5, 6]]))
Vector.from_coo(I[::-1], X[::-1])
Vector.from_coo(I.astype("u8"), X)
Vector.from_coo(I.astype("i4"), X)
Vector.from_coo(I.astype(float), X)
Vector.from_coo(-I, X)
Vector.from_coo(-I, X, size=9)
Vector.from_coo(I // 4, X)
Vector.from_coo(I // 4, X, dup_op=binary.plus)
Vector.from_coo(I[:0], X[:0])
Vector.from_coo(I[:0], X[:0], size=3)
Vector.from_coo([0, 1], [1, 2])
Matrix.from_coo(I, I, X)
Matrix.from_coo(I, I, X, nrows=9, ncols=8)
Matrix.from_coo(I, I, X, nrows=2)
Matrix.from_coo(I, I, X[:2])
Matrix.from_coo(I // 4, I // 4, X)
Matrix.from_coo(I[:0], I[:0], X[:0], ncols=3)
v.to_coo()
v.to_coo(int)
v.to_coo(values=False)
b.to_coo()
z.to_coo()
empty.to_coo()
A.to_coo()
A.T.to_coo()
A.to_coo(sort=False)
v.apply(unary.ainv).to_coo()
v.ewise_add(w).new()
""".strip().splitlines()


def make_objects():
    index = np.array([0, 2, 4])
    values = np.array([1.5, 2.5, 3.5])
    return {
        "gb": gb,
        "np": np,
        "Matrix": Matrix,
        "Scalar": Scalar,
        "Vector": Vector,
        "binary": binary,
        "monoid": monoid,
        "semiring": semiring,
        "unary": unary,
        "I": index,
        "X": values,
        "v": Vector.from_coo([1, 2], [2.5, -1.0], size=4, name="v"),
        "w": Vector.from_coo([0, 1, 3], [10, 20, 30], size=4, name="w"),
        "u": Vector.from_coo([1], [7], "INT8", size=4, name="u"),
        "b": Vector.from_coo([1], [True], size=4, name="b"),
        "z": Vector.from_coo([1], [1 + 2j], size=4, name="z") if hasattr(dtypes, "FC64") else None,
        "m": Vector.from_coo([0, 1, 2], [True, False, True], size=4, name="m"),
        "long": Vector.from_coo([0], [1], size=9, name="long"),
        "empty": Vector(float, 4, name="empty"),
        "A": Matrix.from_coo([0, 1, 3], [1, 2, 0], [1, 2, 3], nrows=4, ncols=4, name="A"),
        "B": Matrix.from_coo([0, 1, 2], [1, 0, 3], [1.5, 2, 3], nrows=4, ncols=4, name="B"),
        "E": Matrix(float, 4, 4, name="E"),
        "M": Matrix.from_coo([0, 1], [1, 2], [True, False], nrows=4, ncols=4, name="M"),
        "s": Scalar.from_value(1.5, name="s"),
    }


def describe(x):
    """Say all about ``x`` that the accelerator could get wrong, but no automatic name."""
    if isinstance(x, tuple):
        return [describe(val) for val in x]
    if isinstance(x, np.ndarray):
        return [str(x.dtype), str(x.tolist())]
    text = [type(x).__name__]
    if isinstance(x, (Vector, Matrix)):
        return [*text, x.dtype.name, str(x.shape), *(str(a.tolist()) for a in x.to_coo())]
    if isinstance(x, Scalar):
        return [*text, x.dtype.name, x.is_cscalar, repr(x.value)]
    if hasattr(x, "output_type") and hasattr(x, "method_name"):
        return [*text, x.method_name, str(x.op), x.dtype.name, str(x.shape)]
    if hasattr(x, "new") or isinstance(x, TransposedMatrix):
        return text
    return [*text, repr(x)]


def get_outcomes():
    """Run ``CASES`` twice, since the accelerator learns from the first call of an operator."""
    rv = []
    for computes, case in itertools.product([True, False], CASES * 2):
        objects = make_objects()
        with gb.config.set(autocompute=computes):
            try:
                try:
                    code = compile(f"result = ({case})", "case", "exec")
                except SyntaxError:
                    code = compile(case, "case", "exec")
                exec(code, objects)  # noqa: S102
                outcome = describe(objects.get("result"))
            except Exception as exc:
                outcome = [type(exc).__name__, str(exc)]
        state = [describe(objects[name]) for name in ("v", "w", "u", "b", "A", "B", "M", "m", "s")]
        rv.append([computes, case, outcome, state])
    return rv


def run_cases(pure):
    # In a new process, since other tests change what some names mean, such as those of UDTs
    code = (
        "import json, graphblas as gb\n"
        f"gb.init({gb.backend!r})\n"
        "from graphblas.core.accelerate import _accel\n"
        "from graphblas.tests.test_accelerate import get_outcomes\n"
        f"assert (_accel is None) == {pure}\n"
        "print(json.dumps(get_outcomes()))"
    )
    return json.loads(run_in_new_process(code, choice=str(int(pure))))


def run_in_new_process(code, *, choice="0"):
    """Return the last line that ``code`` prints. ``choice`` is ``PYTHON_GRAPHBLAS_PURE``."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHON_GRAPHBLAS_PURE": choice},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()[-1]


def test_same_as_python():
    outcomes = run_cases(pure=False)
    expected = run_cases(pure=True)
    assert len(outcomes) == len(expected) == 4 * len(CASES)
    different = [(x, y) for x, y in zip(outcomes, expected, strict=True) if x != y]
    assert different == []


def make_update(cls, n, output, mask, accum, replace, operation):
    """Return new objects for ``C(mask, accum, replace) << expr``."""
    shape = (n,) * (1 if cls is Vector else 2)
    rng = np.random.default_rng(5)
    size = n ** len(shape)

    def make(density, dtype=float):
        x = cls(dtype, *shape)
        chosen = np.unique(rng.integers(0, size, max(1, int(density * size))))
        if density == 1:
            chosen = np.arange(size)
        indices = np.unravel_index(chosen, shape)
        x.build(*indices, rng.integers(0, 3, chosen.size).astype(dtype))
        return x

    a = make(0.6)
    b = make(0.6)
    if output == "iso":
        c = cls.from_scalar(7.0, *shape)
    else:
        c = make({"empty": 0.5, "sparse": 0.3, "full": 1}[output])
        if output == "empty":
            c.clear()
    if mask is not None:
        kind, parent = mask
        is_turned = parent == "by column"
        density = {"sparse": 0.4, "full": 1, "by column": 0.2}.get(parent)
        parent = c if density is None else make(density, bool)
        if is_turned and cls is Matrix:
            lib = suitesparse_bugs.ss_lib
            lib.GxB_Matrix_Option_set_INT32(parent.gb_obj[0], lib.GxB_FORMAT, lib.GxB_BY_COL)
        mask = getattr(parent, kind[-1])
        if kind[0] == "~":
            mask = ~mask
    A = a if cls is Matrix else Matrix.from_coo(*np.nonzero(rng.random((n, n)) < 0.9), 2.0)
    if A.shape != (n, n):
        A.resize(n, n)
    # Two rows have more than 256 entries if n is 300. The Vector has no entry for them, so a wrong
    # method gives the right answer here, and does not run forever.
    hubs = (
        Matrix.from_coo(np.repeat([0, 1], n - 20), np.tile(np.arange(n - 20), 2), 1.0)
        if (n > 20)
        else Matrix(float, n, n)
    )
    hubs.resize(n, n)
    few = Vector.from_coo([2, 3, 4], [1.0, 2.0, 3.0], size=n)
    expr = {
        "hubs": lambda: semiring.plus_times(few @ hubs),
        "add": lambda: binary.minus(a | b),
        "add output": lambda: binary.minus(c | b),
        "mult": lambda: binary.minus(a & b),
        "mult output": lambda: binary.minus(c & b),
        "apply": lambda: a.apply(unary.ainv),
        "apply output": lambda: c.apply(unary.ainv),
        "product": lambda: semiring.plus_times(A @ b),
        "product output": lambda: semiring.plus_times(A @ c),
        "reduce": lambda: A.reduce_rowwise(monoid.plus),
        "object": lambda: b,
        "number": lambda: 3,
    }[operation]()
    return c, mask, accum, replace and mask is not None, expr


# What ``quick_checks`` does about each function that ``avoid_bugs`` calls
WORKAROUNDS = {
    "_is_empty_result": "the accelerator looks for it",
    "_check_types": "the accelerator leaves UDTs to Python; see the test below",
    "_replace_ignored_udts": "the same",
    "_without_full_mask": "CHECK_FULL_MASK",
    "_may_accum_full": "LEAVE_TO_PYTHON before 10.1 with a mask and an accumulator",
    "_accum_in_two_steps": "the same",
    "_clear_iso_output": "CHECK_ISO_OUTPUT",
    "_sort_indices": "WAIT_FOR_INPUTS for apply; None for positional operators before 10.1",
    "_cast_inputs": "LEAVE_TO_PYTHON before 10.1 with an accumulator",
    "_get_method": "None for operators that return an index of the output; there are no options",
    "_is_hypersparse": "the same, and with _copy_output",
    "_avoid_dot_product": "the same",
    "_copy_output": "CHECK_REPLACED_INPUT",
    "_turn_mask": "LEAVE_TO_PYTHON for Matrices with a mask and an accumulator",
    "_removes_one_element": "not possible: the accelerator assigns no empty Scalar",
    "prepare_to_remove": "the same",
    "_fills_output": "update_with_number in _accel.c waits",
    "_may_never_return": "CHECK_LARGE_PRODUCT",
    "_avoid_hash_method": "the same",
}


def test_every_workaround_is_considered():
    """If this fails, change ``quick_checks`` for the new workaround, and then the list above."""
    functions = {
        name
        for name in suitesparse_bugs.avoid_bugs.__code__.co_names
        if inspect.isfunction(getattr(suitesparse_bugs, name, None))
    }
    assert functions == set(WORKAROUNDS)


@pytest.mark.usefixtures("_no_recorder")
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("semiring.plus_pair(U @ U)", 4),
        ("semiring.plus_pair(U @ B)", 4),
        ("semiring.plus_second(U @ B)", 8),
        ("semiring.plus_first(B @ U)", 8),
        ("semiring.plus_pair(U @ u)", 4),
        ("semiring.plus_second(U @ v)", 8),
        ("semiring.plus_first(v @ U)", 8),
        ("semiring.plus_pair(U.T @ B)", 4),
        ("binary.pair(U & U)", 1),
        ("binary.second(U & B)", 2),
        ("binary.first(v & u)", 2),
        ("U.apply(unary.one)", 1),
        ("u.apply(unary.one)", 1),
    ],
)
def test_udts_are_left_to_python(case, expected):
    """An operator may ignore an operand, so an expression with a UDT may have a built-in dtype."""
    if not supports_udfs and "pair" not in case:
        pytest.skip("only pair works on UDTs without Numba")
    dtype = dtypes.register_anonymous(np.dtype([("x", np.uint8, (100,))]))
    # Every element has the same value, as when ``_replace_ignored_udts`` is needed
    objects = {**make_objects(), "U": Matrix(dtype, 4, 4), "u": Vector(dtype, 4)}
    objects |= {"B": Matrix.from_scalar(2.0, 4, 4), "v": Vector.from_scalar(2.0, 4)}
    for name in "Uu":
        objects[name][...] = np.ones((), dtype.np_type)
    for _ in range(2):  # the second time, the accelerator would know the operator
        exec(f"expr = {case}", objects)  # noqa: S102
        expr = objects["expr"]
        assert not hasattr(expr, "_plan")
        output = type(expr.new())(float, *expr.shape)
        output << expr
        output(binary.plus) << expr
        assert np.array_equal(output.to_dense(), np.full(expr.shape, 2 * expected))
        assert np.array_equal(expr.new().to_dense(), np.full(expr.shape, expected))


@pytest.mark.usefixtures("_no_recorder")
@pytest.mark.parametrize("cls", [Vector, Matrix])
@pytest.mark.parametrize("version", ["this", "old", "9.4", "new"])
def test_workarounds(cls, version, monkeypatch):
    """The accelerator calls Python if ``avoid_bugs`` changes an update."""
    if version != "this":  # the workarounds of other versions do no harm
        for name in ("_IS_BEFORE_10_1", "_IS_BEFORE_10_6"):
            monkeypatch.setattr(suitesparse_bugs, name, version != "new")
        monkeypatch.setattr(suitesparse_bugs, "_HAS_WRONG_MASK_KERNEL", version == "9.4")
    _accel.forget_plans()
    calls = []
    python_update = Updater.__lshift__.__wrapped__

    def spy(updater, expr):
        calls.append(expr)
        python_update(updater, expr)

    update = _accel.method("update", spy, None, 1)
    fast = set()
    parents = ["sparse", "full", "output", "by column"]
    masks = [None, *itertools.product(["S", "V", "~S", "~V"], parents)]
    operations = ["add", "add output", "mult", "mult output", "apply", "apply output"]
    operations += ["product", "product output", "object", "number"]
    if cls is Vector:
        operations += ["reduce", "hubs"]
    for args in itertools.product(
        [5, 300] if cls is Vector else [5],
        ["empty", "sparse", "iso", "full"],
        masks,
        [None, binary.plus],
        [False, True],
        operations,
    ):
        n, _, mask, _, replace, operation = args
        if replace and mask is None or n == 300 and operation not in {"product", "hubs"}:
            continue
        expected, mask, accum, replace, expr = make_update(cls, *args)
        updater = expected(mask=mask, accum=accum, replace=replace)
        python_update(updater, expr)

        c, mask, accum, replace, expr = make_update(cls, *args)
        calls.clear()
        update(c(mask=mask, accum=accum, replace=replace), expr)
        assert c.isequal(expected, check_dtype=True), args
        if calls:
            continue
        fast.add((args[-1], mask is not None, accum is not None))
        if isinstance(expr, base.BaseExpression):
            c, mask, accum, replace, expr = make_update(cls, *args)
            typed = None if accum is None else accum[c.dtype]
            before, opts, nvals = expr.args, {}, c.nvals
            safe = suitesparse_bugs.avoid_bugs(c, expr, mask, typed, replace, opts)
            assert safe[0] is before, args
            assert safe[1] is mask, args
            assert safe[2] is opts, args
            assert c.nvals == nvals, args
    # It is of no use if it leaves everything to Python
    _accel.forget_plans()
    for operation, has_mask in itertools.product(operations, [False, True]):
        is_left_to_python = (
            suitesparse_bugs._HAS_WRONG_MASK_KERNEL
            and cls is Matrix
            and has_mask
            and operation not in {"object", "number"}
        )
        assert ((operation, has_mask, False) in fast) != is_left_to_python


@pytest.mark.usefixtures("_no_recorder")
def test_failed_update():
    """If GraphBLAS may have begun to change the output, the call is not made again."""
    v = Vector.from_coo([0, 1], [1.0, 2.0])
    w = Vector.from_coo([0, 1], [5.0, 6.0])
    codes = []

    @ctypes.CFUNCTYPE(ctypes.c_int, *[ctypes.c_void_p] * 6)
    def failing_function(*args):
        codes.append(code)
        return code

    address = ctypes.cast(failing_function, ctypes.c_void_p).value

    def make_expr():
        expr = v.apply(unary.ainv)
        handle = int(ffi.cast("uintptr_t", expr.op._carg))
        expr._plan = _accel.Plan(expr, 1, address, handle, (0, 0, 0, 0))
        return expr

    code = gb.core.lib.GrB_OUT_OF_MEMORY
    with pytest.raises(OutOfMemory):
        w << make_expr()
    assert codes == [code]
    assert w.to_coo()[1].tolist() == [5, 6]
    # Other errors come before any change, so Python makes the call again, which works here
    code = gb.core.lib.GrB_DIMENSION_MISMATCH
    w << make_expr()
    assert len(codes) == 2
    assert w.to_coo()[1].tolist() == [-1, -2]
    code = gb.core.lib.GrB_OUT_OF_MEMORY
    with pytest.raises(OutOfMemory):
        make_expr().new()


def test_changed_expression():
    """An expression is what its attributes say, also after the accelerator has made it."""
    v = Vector.from_coo([0, 1], [1.0, 2.0])
    w = Vector.from_coo([0, 1], [5.0, 6.0])
    for _ in range(2):
        expr = v.apply(unary.ainv)
        expr.args = [w]
        assert expr.new().to_coo()[1].tolist() == [-5, -6]
        expr = v.apply(unary.ainv)
        expr.op = unary.abs[float]
        assert expr.new().to_coo()[1].tolist() == [1, 2]
        updater = v(accum=binary.plus)
        updater.kwargs["accum"] = binary.times[float]
        updater << w
        assert v.to_coo()[1].tolist() == [5, 12]
        v << Vector.from_coo([0, 1], [1.0, 2.0])


@pytest.mark.skipif("not supports_udfs")
def test_operators_are_not_kept():
    v = Vector.from_coo([0, 1], [1, 2])
    op = unary.register_anonymous(lambda x: x + 1)
    assert v.apply(op).new().to_coo()[1].tolist() == [2, 3]
    ref = weakref.ref(op)
    del op
    gc.collect()
    assert ref() is None

    op = unary.register_new("test_accelerate_op", lambda x: x + 1)
    try:
        for _ in range(2):
            assert v.apply(op).op is op[int]
        del op[int]
        with pytest.raises(KeyError, match="does not work with INT64"):
            v.apply(op)
    finally:
        delattr(unary, "test_accelerate_op")
        delattr(gb.op, "test_accelerate_op")


class MyVector(Vector):
    freed = []

    def __del__(self):
        self.freed.append(self.name)


class MyMatrix(Matrix):
    pass


def test_subclasses():
    v = MyVector(float, 3, name="v")
    assert type(v) is MyVector
    v[1] = 2
    assert v.nvals == 1
    assert v.get(1) == 2
    assert type(MyVector.from_coo(np.array([1]), np.array([1.0]), name="w")) is MyVector
    assert v[1].new().value == 2
    assert v.reduce().new().value == 2
    assert v.apply(unary.ainv).new().get(1) == -2
    v.itself = v  # a cycle
    ref = weakref.ref(v)
    MyVector.freed.clear()
    del v
    gc.collect()
    assert ref() is None
    assert MyVector.freed == ["v"]
    A = MyMatrix.from_coo(np.array([1]), np.array([1]), np.array([1.0]))
    assert type(A) is MyMatrix
    assert A[1, 1].new().value == 1


def test_pickle():
    v = Vector.from_coo([0, 1], [1.0, 2.0], name="v")
    A = Matrix.from_coo([0, 1], [1, 0], [1.0, 2.0], name="A")
    for x in [v, A, v.dup(name="d"), Vector(int, 3), Scalar.from_value(1.5), v.reduce().new()]:
        y = pickle.loads(pickle.dumps(x))
        assert type(y) is type(x)
        assert y.name == x.name
        assert y.isequal(x, check_dtype=True)


def test_weakrefs():
    v = Vector.from_coo([0, 1], [1.0, 2.0])
    makes = [v.dup, lambda: v[0], lambda: v(v.S), lambda: v.apply(unary.ainv), lambda: v @ v]
    for make in [*makes, v[0].new, lambda: v(binary.plus)]:
        x = make()
        ref = weakref.ref(x)
        assert ref() is x
        del x
        assert ref() is None


def test_replace_gb_obj():
    v = Vector.from_coo([0, 1], [1.0, 2.0])
    for make in [v.dup, lambda: v.reduce().new()]:
        x = make()
        y = make()
        y_nvals = y.nvals
        x.gb_obj = y.gb_obj  # frees what ``x`` had
        assert x.nvals == y_nvals
        assert x.gb_obj is y.gb_obj
        x.gb_obj = make().gb_obj  # so that only one of them frees it


def test_gb_obj_outlives_the_object():
    for make in [
        lambda: Vector(float, 3),
        lambda: Matrix(float, 3, 3),
        lambda: Scalar.from_value(1.5, is_cscalar=False),  # pragma: is_grbscalar
    ]:
        x = make()
        pointer = x.gb_obj
        assert pointer is x.gb_obj
        assert pointer[0] != ffi.NULL
        del x
        assert pointer[0] == ffi.NULL


@pytest.fixture
def v():
    return Vector.from_coo([1, 3], [1.5, 2.5], size=5)


@pytest.fixture
def A():
    return Matrix.from_coo([0, 1, 4], [1, 3, 1], [1.0, 2.0, 3.0], nrows=5, ncols=5)


def test_methods_keep_their_documentation():
    assert Vector.get.__name__ == "get"
    assert "Get an element" in Vector.get.__doc__
    assert Vector.get.__wrapped__(Vector.from_coo([0], [7]), 0) == 7
    assert isinstance(vars(Vector)["nvals"].__wrapped__, property)
    assert Scalar.from_value.__self__ is Scalar
    assert Vector.nvals.__doc__ == vars(Vector)["nvals"].__wrapped__.__doc__


def test_bound_methods(v):
    get = v.get
    assert get(3) == 2.5
    assert get(2, "none") == "none"
    assert Vector.get(v, 3) == 2.5
    with pytest.raises(AttributeError):
        v.nvals = 3


@pytest.mark.parametrize("index", [3, -2, np.int8(3), np.uint64(3), np.int64(-2)])
@autocompute
def test_element(v, A, index):
    assert v.get(index) == 2.5
    assert v[index].value == 2.5
    assert A[1, index].value == 2.0
    assert A.get(1, index) == 2.0
    assert A.T[index, 1].value == 2.0


@pytest.mark.parametrize("index", [5, -6, 2**63, -(2**70)])
def test_index_out_of_bound(v, A, index):
    for func in (v.get, v.__getitem__, lambda i: A[0, i], lambda i: A.get(i, 0)):
        with pytest.raises(IndexError, match="out of range"):
            func(index)


@autocompute
def test_a_value_is_read_once(v):
    expr = v[3]
    assert expr.value == 2.5
    v[3] = 7.0
    assert expr.value == 2.5
    assert expr._value.value == 2.5
    assert v[3].value == 7.0
    assert v[2].value is None
    assert v[3].new(name="x").name == "x"
    assert expr.resolved_indexes.indices[0].index.value == 3


@pytest.mark.parametrize("value", [2, 2.5, True, 2**63 - 1, -(2**63), 1j, np.float32(1.5)])
@pytest.mark.parametrize("is_cscalar", [False, True])
def test_scalar(value, is_cscalar):
    s = Scalar.from_value(value, is_cscalar=is_cscalar, name="s")
    python = Scalar.from_value.__wrapped__.__func__(Scalar, value, is_cscalar=is_cscalar)
    assert s.name == "s"
    assert s.dtype == python.dtype
    assert s.is_cscalar is is_cscalar
    assert s.value == python.value == value
    assert type(s.value) is type(python.value)
    assert s.isequal(python, check_dtype=True)


def test_handle_moves_to_cffi(v):
    """Python may ask for the pointer at any time, and keep it."""
    w = v.apply(unary.ainv).new()
    assert w.nvals == 2
    gb_obj = w.gb_obj
    assert gb_obj is w.gb_obj
    assert w.nvals == 2
    n = ffi.new("GrB_Index*")
    assert lib.GrB_Vector_nvals(n, gb_obj[0]) == lib.GrB_SUCCESS
    assert n[0] == 2
    s = Scalar.from_value(3, is_cscalar=True)
    assert s.gb_obj[0] == 3
    s.gb_obj[0] = 4
    assert s.value == 4


@autocompute
def test_attributes_can_be_replaced_and_deleted(v):
    """They were ``__slots__`` before."""
    w = v.apply(unary.ainv).new()
    w.gb_obj = ffi.new("GrB_Vector*")  # this frees the handle that Python never saw
    assert w.gb_obj[0] == ffi.NULL
    w = v.apply(unary.ainv).new()
    for obj, name in [(w, "gb_obj"), (w, "name"), (v[3], "parent")]:
        getattr(obj, name)
        delattr(obj, name)
        with pytest.raises(AttributeError, match=f"has no attribute '{name}'"):
            getattr(obj, name)
    # Python code writes these attributes without calling the accelerator
    w = v.apply(unary.ainv).new()
    for source in (v, v.dup(), Vector(float, 5)):
        w.gb_obj = source.gb_obj
        w._parent = source  # so that ``w`` does not free it
        assert w.nvals == source.nvals
        assert w.get(3) == source.get(3)
    expr, other = v[3], v[1]
    expr.resolved_indexes = other.resolved_indexes
    assert expr.new().value == expr.value == 1.5
    expr._value = None  # read again
    v[1] = 8.0
    assert expr.value == 8.0
    missing = v[2]
    assert missing.value is None
    assert missing.value is None  # as it was read before
    assert missing._value.is_empty


def test_objects_die_with_their_last_reference(v, A):
    gc.disable()
    try:
        for make in (
            lambda: v.apply(unary.ainv).new(),
            lambda: A.apply(unary.ainv).new(),
            lambda: Scalar.from_value(2.0),
            lambda: v[3],
            lambda: v | v,
            lambda: binary.plus(v | v),
        ):
            obj = make()
            ref = weakref.ref(obj)
            del obj
            assert ref() is None
    finally:
        gc.enable()


def test_names(v):
    first, second = (v.apply(unary.ainv).new() for _ in range(2))
    assert first.name.startswith("v_")
    assert int(second.name[2:]) == int(first.name[2:]) + 1
    first.name = "mine"
    assert first.name == "mine"
    assert v.apply(unary.ainv).new(name="given").name == "given"


@pytest.mark.parametrize("op", [binary.plus, monoid.max, binary.first, binary.lt])
def test_ewise(v, A, op):
    for _ in range(2):  # learn a plan, then use it
        for x, y in [(v, v), (A, A), (A.T, A), (A, A.T)]:
            expected = (x.new() if x is A.T else x).ewise_mult(y, op).new()
            result = op(x & y).new()
            assert result.isequal(expected, check_dtype=True)
            assert op(x & y).op is x.ewise_mult(y, op).op


def test_products(v, A):
    for _ in range(2):
        for x, y, method in [(A, v, "mxv"), (v, A, "vxm"), (A.T, v, "mxv"), (A, A.T, "mxm")]:
            expr = semiring.plus_times(x @ y)
            assert expr.method_name == method
            assert expr.new().isequal(getattr(x, method)(y, semiring.plus_times).new())
    empty = Matrix(float, 5, 5)
    assert semiring.plus_times(A @ empty).new().nvals == 0
    assert semiring.plus_times(empty @ v).new().nvals == 0


def test_shapes_must_match(v, A):
    w = Vector(float, 4)
    for _ in range(2):
        with pytest.raises(DimensionMismatch):
            binary.plus(v | w, 0, 0)
        with pytest.raises(DimensionMismatch):
            v | w
        with pytest.raises(DimensionMismatch):
            A @ w


@skip_on_emscripten("no threads")
def test_second_thread_waits_for_a_native_read():
    """``_wait_for_reads`` sees no frame for a read of the accelerator, so it asks for a count."""
    if base._is_recording():
        pytest.skip("the accelerator leaves all calls to Python while a Recorder runs")
    before = base._threads_share, base._first_thread, base._sole[0]
    ident = threading.get_ident()
    base._threads_share, base._first_thread, base._sole[0] = False, ident, ident
    rng = np.random.default_rng(1)
    n = 3000
    rows, cols = rng.integers(0, n, (2, 60 * n))
    M = Matrix.from_coo(rows, cols, 1.0, nrows=n, ncols=n, dup_op=binary.plus)
    v = Vector.from_coo([0], [1.0])
    in_flight, after, stop = [], [], threading.Event()

    def second():
        while not (count := _accel.unlocked_reads()) and not stop.is_set():
            pass
        in_flight.append(count)
        assert v.nvals == 1  # the first use of GraphBLAS in this thread
        after.append(_accel.unlocked_reads())

    thread = threading.Thread(target=second)
    try:
        semiring.plus_times(M @ M)  # learn the plan
        thread.start()
        deadline = time.monotonic() + 60
        while thread.is_alive() and not after and time.monotonic() < deadline:
            semiring.plus_times(M @ M).new()  # without the GIL
        stop.set()
        thread.join(timeout=60)
        assert in_flight == [1]
        assert after == [0]
        assert base._sole[0] is None
        assert base._threads_share
    finally:
        stop.set()
        thread.join(timeout=60)
        base._threads_share, base._first_thread, base._sole[0] = before


def test_cycle_through_an_updater_is_collected():
    # Native classes that hold Python objects must show them to the garbage collector
    v = Vector(int, 3)
    updater = v(accum=binary.plus)
    updater.kwargs["updater"] = updater  # contrived, but nothing prevents it
    assigner = v(accum=binary.plus)[[0, 1]]
    assigner.updater.kwargs["assigner"] = assigner
    refs = [weakref.ref(v), weakref.ref(updater), weakref.ref(assigner)]
    del v, updater, assigner
    gc.collect()
    assert [ref() for ref in refs] == [None, None, None]


@pytest.mark.parametrize("update", [False, True])
def test_changed_operands(v, A, update):
    """GraphBLAS may take a Vector for a Matrix and give a wrong result, so it must not get one."""
    for make, i, other in [
        (lambda: binary.plus(v | v), 1, A),
        (lambda: binary.plus(A | A), 1, v),
        (lambda: semiring.plus_times(A @ v), 0, v),
        (lambda: semiring.plus_times(A @ A), 1, v),
        (lambda: v.apply(unary.ainv), 0, A),
        (A.reduce_rowwise, 0, v),
        (v.reduce, 0, A),
        (lambda: v.apply(unary.ainv), 0, None),
    ]:
        make().new()  # learn
        expr = make()
        expr.args[i] = other
        output = make().new()
        with pytest.raises((TypeError, NullPointer)):
            output << expr if update else expr.new()


@pytest.mark.parametrize(
    "expr",
    ["A", "A.apply(unary.ainv)", "binary.plus(A | B)", "binary.times(A & B)", "A @ B", "A @ B.T"],
)
def test_no_error_text_is_left(expr):
    """GraphBLAS may crash if a Matrix keeps the text of an error; see ``check_status_carg``.

    After a failed update in C, Python makes the same call, which raises and drops the text. If
    Python raises without that call, ``update_failed`` in ``_accel.c`` must drop the text.
    """
    objects = make_objects()
    C = objects["C"] = Matrix(float, 1000, 1000)
    C[5, 7] = 1
    text = ffi.new("char**")
    expr = f"semiring.plus_times({expr})" if "@" in expr else expr
    for output in ["C", "C(binary.plus)", "C(C.S)", "C(C.S, binary.plus)", "C(~C.S)"]:
        for _ in range(2):  # the first time, the accelerator may not know the operator
            with pytest.raises(DimensionMismatch):
                exec(f"{output} << {expr}", objects)  # noqa: S102
            assert lib.GrB_Matrix_error(text, C.gb_obj[0]) == lib.GrB_SUCCESS
            assert ffi.string(text[0]) == b""


# Some sizes are large, because Python never frees small integers, so their leaks do not show
LEAKS = """
v.nvals
v[1].value
v[1].new()
v.get(1)
1 in v
v[1] = 2.5
Vector(float, 4)
Vector(int, size=4, name="x")
Matrix(float, 4, 4)
v.dup()
v.dup(clear=True)
A.dup(name="x")
v.wait()
Scalar.from_value(1.5).get()
v.apply(unary.ainv).new()
v.apply(unary.ainv).nvals
binary.plus(v | w).new()
semiring.min_plus(A @ B).new()
semiring.min_plus(A @ E).new()
v.reduce().value
v.reduce().get(0)
A.reduce_rowwise().new()
v << w
v << 1
v(m.S) << w
v(m.S, binary.plus, replace=True) << w
v(m.S, binary.plus) << semiring.min_plus(A @ w)
v(m.S).kwargs
v(m.S).opts
A(M.S, binary.plus) << binary.plus(A & B)
Vector.from_coo(I, X)
Vector.from_coo(I, X, size=9)
Matrix.from_coo(I, I, X)
v.to_coo()
A.to_coo()
v[1].gb_obj
v.dup().gb_obj
v.dup().name
fails(lambda: Vector(int, -1))
fails(lambda: Vector.from_coo(I // 4, X))
fails(lambda: Vector.from_coo(I, X, size=2))
fails(lambda: Matrix.from_coo(I // 4, I // 4, X))
fails(lambda: v[9])
fails(lambda: v(m.S) << long)
fails(lambda: v(m.S) << binary.plus(long | long))
fails(lambda: semiring.min_plus(A @ long).new())
x = v.dup(); x.gb_obj = Vector(float, 4).dup().gb_obj; x.gb_obj = Vector(float, 4).gb_obj
x = Vector(float, int("1000")); x.dup(); x[np.int64(999)].new(); x[int("998")].resolved_indexes
x = Vector(float, int("1000")); x.apply(unary.ainv).new(); binary.plus(x | x).new(); x(x.S) << x
x = Matrix(float, int("1000"), int("1001")); x.dup(); x[int("998"), int("999")].new()
x = Matrix(float, int("1000"), int("1001")); x.apply(unary.ainv).new(); binary.plus(x & x).new()
x = Matrix(float, int("1000"), int("1001")); semiring.min_plus(x @ x.T).new(); x.T.new()
x = Matrix(float, int("1000"), int("1001")); x.reduce_rowwise().new(); x.reduce_columnwise().new()
x = gb.Recorder(); x.start(); v.nvals; x.stop()
gb.core.accelerate._accel.forget_plans(); v.apply(unary.ainv).new(); v(binary.plus) << w
""".strip().splitlines()
if gb.backend == "suitesparse":
    LEAKS += ["v.ss.format", "A.ss.format"]


def fails(func):
    with pytest.raises(Exception):  # noqa: B017, PT011
        func()


INTERRUPTS = """
import signal, time
from graphblas import Recorder, Vector, binary, unary
from graphblas.core.accelerate import _accel

v = Vector.from_coo([0, 2, 3], [1.0, 2, 3])
ops = [unary.ainv, unary.abs, unary.sqrt]
with Recorder():
    v.nvals
raised = arrived = 0
is_ready = False


def handler(signum, frame):
    global raised
    if is_ready:
        raised += 1
        raise KeyboardInterrupt


def read():
    v.nvals, v.nvals, v.nvals


def learn():
    for op in ops:
        v.apply(op)
        v(binary.plus)
    _accel.forget_plans()


signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, 0.001, 0.0007)
for func in (read, learn):
    end = time.monotonic() + 0.7
    while time.monotonic() < end:
        try:
            is_ready = True
            while True:
                func()
        except KeyboardInterrupt:
            is_ready = False
            arrived += 1
signal.setitimer(signal.ITIMER_REAL, 0)
print(raised > 100, raised - arrived)
"""


@pytest.mark.skipif("not hasattr(__import__('signal'), 'setitimer')")
def test_interrupts_arrive():
    """Ctrl-C raises, wherever the accelerator is, also after a Recorder was used."""
    code = f"import graphblas as gb\ngb.init({gb.backend!r})\n{INTERRUPTS}"
    assert run_in_new_process(code) == "True 0"


def test_pickle_and_copy_like_python(v, A):
    methods = [Vector.dup, Vector.apply, Vector.__getitem__, Vector.update, Matrix.update]
    methods += [Vector.__new__, Matrix.reduce_rowwise, Scalar.from_value, v[1].new.__func__]
    for method in methods:
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            assert pickle.loads(pickle.dumps(method, protocol)) == method
        assert copy.copy(method) == copy.deepcopy(method) == method
    assert pickle.loads(pickle.dumps(v.dup))().isequal(v)
    for prop in [Vector.nvals, Matrix.nvals, Scalar.value]:
        assert copy.copy(prop) is copy.deepcopy(prop) is prop

    makes = [lambda: v.apply(unary.ainv), lambda: binary.plus(A & A), v.reduce]
    makes += [lambda: v[1], lambda: v[2], lambda: A[1, 3]]
    for make in makes:
        for _ in range(2):  # learn, then use
            expr = make()
            expected = make().new()
            for func in (copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))):
                x = func(expr)
                assert type(x) is type(expr)
                assert x.new().isequal(expected, check_dtype=True)
                with gb.config.set(autocompute=True):
                    expr.value if x.ndim == 0 else expr.nvals  # now it has a value
                x = func(expr)
                assert x.new().isequal(expected, check_dtype=True)
    assert copy.copy(v[1]).parent is v
    updater = v(v.S, binary.plus, replace=True)
    x = copy.copy(updater)
    assert x.parent is v
    assert x.kwargs == updater.kwargs
    assert x.opts == {}
    x = pickle.loads(pickle.dumps(updater))
    x << v
    assert x.parent.isequal(binary.plus(v | v).new())


class MyIndexed(gb.core.expr.AmbiguousAssignOrExtract):
    pass


def test_subclass_with_del():
    """The accelerator frees objects without ``__del__``, but a subclass may call it."""
    code = (
        "import gc, weakref\n"
        "from graphblas import Matrix, Scalar, Vector\n"
        "closed = []\n"
        "class Mixin:\n"
        "    def __del__(self):\n"
        "        super().__del__()\n"
        "        closed.append(type(self).__name__)\n"
        "class V(Mixin, Vector): pass\n"
        "class W(V): pass\n"
        "class S(Mixin, Scalar): pass\n"
        "class A(Matrix):\n"
        "    def __del__(self):\n"
        "        super().__del__()\n"
        "        closed.append('A')\n"
        "x = [V(int, 5), W(int, 5), S(int), A(int, 2, 2), Vector(int, 3), Matrix(int, 2, 2)]\n"
        "V.from_coo([0], [1]).dup().nvals\n"
        "v = V.from_coo([0], [1])\n"
        "v.__del__()\n"
        "del x, v\n"
        "gc.collect()\n"
        "print(sorted(closed))\n"
    )
    expected = run_in_new_process(code, choice="1")
    assert expected.startswith("['A', 'S', 'V'")
    assert run_in_new_process(code) == expected


def test_copy_of_a_subclass(v):
    x = MyIndexed(v, v[1].resolved_indexes)
    x.mine = 5
    y = pickle.loads(pickle.dumps(x))
    assert type(y) is MyIndexed
    assert y.mine == 5
    assert y.parent.isequal(v)


@pytest.mark.usefixtures("_no_recorder")
@pytest.mark.parametrize("cls", [Vector, Matrix])
def test_dup_while_another_thread_resizes(cls, monkeypatch):
    """The copy must not use the sizes that ``resize`` has freed."""
    ndim = 1 if cls is Vector else 2
    # These sizes belong to ``x`` only, so ``resize`` frees them
    x = cls(float, *(int(size) for size in ["1000", "2000"][:ndim]))
    others = []

    def resize(obj):  # as another thread can while this one waits for a lock
        x.resize(*(int(size) for size in ["100000", "200000"][:ndim]))
        others.extend(10**6 + i for i in range(100))  # these use the memory again

    monkeypatch.setattr(base, "_threads_share", True)
    monkeypatch.setitem(base._FINISHERS, cls, resize)
    before = base._sole[0]
    base._sole[0] = None  # so that a read calls ``resize``
    try:
        y = x.dup()
    finally:
        base._sole[0] = before
    assert others
    assert y.shape == x.shape == (100_000, 200_000)[:ndim]


def test_calls_without_arguments():
    """C code that calls a function without arguments may pass a null pointer for them."""
    for cls in (Scalar, Vector, Matrix, Updater, base.BaseExpression, type(Vector(int, 1)[0])):
        for method in vars(cls).values():
            if type(method) is _accel.Method:
                with pytest.raises((TypeError, StopIteration)):
                    next(iter(method, None))


@pytest.mark.usefixtures("_no_recorder")
@pytest.mark.parametrize("cls", [Vector, Matrix])
def test_wrong_sizes(cls):
    """The accelerator leaves a mask of the wrong size to Python, since GraphBLAS accepts some."""
    ndim = 1 if cls is Vector else 2
    calls = []
    python_update = Updater.__lshift__.__wrapped__

    def spy(updater, right):
        calls.append(right)
        python_update(updater, right)

    fast_update = _accel.method("update", spy, None, 1)

    def make(*shape):
        return cls.from_scalar(2.0, *(shape or (5,) * ndim))

    shapes = [(4,), (6,)] if ndim == 1 else [(4, 5), (5, 6), (25, 1), (6, 6)]
    for shape, value, kind, accum, replace, how in itertools.product(
        shapes,
        [0.0, 1.0],
        ["S", "V", "~S", "~V"],
        [None, binary.plus],
        [False, True],
        ["apply", "object", "number", "add", "mult"],
    ):
        outcomes = []
        calls.clear()
        for update in [python_update, *[fast_update] * 3]:
            x = make()
            y = make()
            mask = getattr(cls.from_scalar(value, *shape), kind[-1])
            mask = ~mask if kind[0] == "~" else mask
            right = {
                "apply": y.apply(unary.ainv),
                "object": y,
                "number": 3.0,
                "add": binary.minus(y | y),
                "mult": binary.minus(y & y),
            }[how]
            try:
                update(x(mask, accum=accum, replace=replace), right)
                error = None
            except DimensionMismatch as exc:
                error = str(exc)
                assert x.isequal(make())
            outcomes.append([error, describe(x)])
        assert outcomes[1:] == outcomes[:1] * 3
        assert len(calls) == 3
        # SuiteSparse accepts value masks of any size if all values are false, and stored once
        assert outcomes[0][0] is not None or value == 0 and kind[-1] == "V"


def run_with_changes(changes, choice=""):
    """Import graphblas after ``changes`` to the C module. Return its state and the warnings."""
    code = (
        "import json, warnings\n"
        "import graphblas as gb\n"
        f"gb.init({gb.backend!r})\n"
        "import graphblas.core._accel as accel\n"
        f"{changes}\n"
        "with warnings.catch_warnings(record=True) as record:\n"
        "    warnings.simplefilter('always')\n"
        "    try:\n"
        "        from graphblas.core.accelerate import _accel\n"
        "        state = 'off' if _accel is None else 'on'\n"
        "        assert gb.Vector.from_coo([0], [1.5]).apply(gb.unary.ainv).new().get(0) == -1.5\n"
        "    except ImportError as exc:\n"
        "        state = str(exc)\n"
        "print(json.dumps([state, [str(w.message) for w in record if 'accel' in str(w.message)]]))"
    )
    return json.loads(run_in_new_process(code, choice=choice))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ("accel.SIGNATURES['GrB_mxm_nope'] = '(int)'", "GraphBLAS has no function GrB_mxm_nope"),
        ("accel.SIGNATURES['GrB_Vector_dup'] = '(void *)'", "GrB_Vector_dup is "),
        ("accel.SIGNATURES['GrB_Matrix_extractElement_'] = '(void *, void *)'", "BOOL is "),
        ("accel.SIGNATURES['GrB_Vector_wait'] = '(void *, uint64_t)'", "GrB_Vector_wait is "),
        ("accel.SIGNATURES['GrB_Scalar_setElement_FP64'] = '(void *, int64_t)'", "FP64 is "),
        ("accel.SIGNATURES['Unary'] = accel.SIGNATURES['Binary']", "GrB_Matrix_reduce_"),
        ("accel.NO_VALUE = 7", "return codes"),
        ("accel.SOURCE_HASH += 1", "it was compiled from another version of _accel.c"),
    ],
)
def test_unexpected_graphblas(changes, message):
    """The accelerator stays off if GraphBLAS is not what the C code was written for."""
    state, warned = run_with_changes(changes)
    assert state == "off"
    assert len(warned) == 1
    assert message in warned[0]
    state, warned = run_with_changes(changes, choice="0")  # then it is an error
    assert "PYTHON_GRAPHBLAS_PURE=0 requires the C accelerator" in state
    assert message in state


def test_missing_accelerator():
    assert run_with_changes("") == ["on", []]
    hide = "import sys; sys.modules['graphblas.core._accel'] = None"
    assert run_with_changes(hide) == ["off", []]  # it was not built, which is fine
    state, _ = run_with_changes(hide, choice="0")
    assert "PYTHON_GRAPHBLAS_PURE=0 requires the C accelerator" in state
    assert run_with_changes("", choice="1") == ["off", []]


def get_errors_without_memory(testcapi):
    """Let each allocation of a call fail, one at a time, and return the types of the errors.

    A call that gives no error must give its usual result. This leaves out from_coo and to_coo,
    which have no C code. NumPy 2.3 raises SystemError in them.
    """
    rv = set()
    gb.config.set(autocompute=True)
    for case in LEAKS:
        if case.startswith(("fails", "x = gb.Recorder")) or "_coo(" in case:
            continue
        objects = make_objects()
        statement = case if " = " in case else f"return {case}"
        exec(f"def func(): {statement}", objects)  # noqa: S102
        func = objects["func"]
        for _ in range(3):
            expected = type(func())
        for i in range(50):
            exc = result = None
            testcapi.set_nomemory(i, i + 1)
            try:
                result = func()
            except Exception as e:
                exc = e
            finally:
                testcapi.remove_mem_hooks()
            rv.add(type(exc).__name__)
            assert exc is not None or type(result) is expected, (case, i, result)
            if isinstance(exc, OutOfMemory):  # GraphBLAS may leave an invalid output
                objects.update(make_objects())
    assert _accel.unlocked_reads() == 0
    return sorted(rv)


@pytest.mark.skipif(
    sys.version_info < (3, 14),
    reason="Python 3.12 crashes without memory, also without the accelerator; 3.13 was not tried",
)
def test_no_memory():
    pytest.importorskip("_testcapi")
    code = (
        "import _testcapi, json\n"
        "import graphblas as gb\n"
        f"gb.init({gb.backend!r}, blocking=False)\n"
        "from graphblas.tests.test_accelerate import get_errors_without_memory\n"
        "print(json.dumps(get_errors_without_memory(_testcapi)))"
    )
    errors = json.loads(run_in_new_process(code))
    assert "MemoryError" in errors
    assert set(errors) <= {"MemoryError", "OutOfMemory", "NoneType"}


@pytest.mark.usefixtures("_no_recorder")
@pytest.mark.skipif("not hasattr(sys, 'getallocatedblocks')")
@pytest.mark.parametrize("case", LEAKS)
def test_no_leaks(case):
    objects = {**make_objects(), "fails": fails}
    code = compile(case, "case", "exec")
    kept = [dtypes.FP64, dtypes.INT64, binary.plus[float], monoid.plus[float], Vector, Matrix]
    kept += [cls._name_counter for cls in (Scalar, Vector, Matrix)]
    kept += [Scalar, Updater, type(objects["v"][0])]
    kept += [objects[name] for name in ("v", "w", "m", "A", "B", "M", "I", "X")]

    def count():
        gc.collect()
        # GraphBLAS allocates with numpy, which tells tracemalloc
        n_bytes = tracemalloc.get_traced_memory()[0]
        return sys.getallocatedblocks(), n_bytes // 8, *(sys.getrefcount(x) for x in kept)

    def repeat(n):
        for _ in range(n):
            exec(code, objects)  # noqa: S102

    # Something else may allocate memory for a while, also without the accelerator, but a leak adds
    # 500 or more in each round
    growth = []
    tracemalloc.start()
    try:
        with gb.config.set(autocompute=True):
            repeat(20)
            before = count()
            while len(growth) < 10 and (not growth or growth[-1] >= 100):
                repeat(500)
                after = count()
                growth.append(max(y - x for x, y in zip(before, after, strict=True)))
                before = after
    finally:
        tracemalloc.stop()
    assert growth[-1] < 100, growth


def test_switched_off():
    code = (
        "import graphblas as gb\n"
        "from graphblas.core.accelerate import _accel\n"
        "assert _accel is None\n"
        "assert gb.Vector.from_coo([1], [2.0]).reduce().value == 2\n"
        "assert gb.Vector.__del__ is not None"
    )
    env = {**os.environ, "PYTHON_GRAPHBLAS_PURE": "1"}
    subprocess.run([sys.executable, "-c", code], env=env, timeout=120, check=True)

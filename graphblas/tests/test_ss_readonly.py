"""``ss.freeze`` and ``ss.thaw``, which share the arrays of a Matrix or Vector with NumPy."""

import gc
import itertools
import pickle
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, agg, binary, semiring
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core.ss import readonly
from graphblas.exceptions import OutputIsReadonly

from .conftest import skip_on_emscripten

if gb.backend != "suitesparse":
    pytest.skip("not suitesparse backend", allow_module_level=True)


needs_readonly = pytest.mark.skipif(
    not readonly.HAS_READONLY, reason="needs SuiteSparse:GraphBLAS 10.0"
)
FORMATS = ["csr", "csc", "hypercsr", "hypercsc"]


def make_matrix(dtype=float, seed=0):
    rng = np.random.default_rng(seed)
    rows, cols = divmod(np.unique(rng.integers(0, 30 * 40, 60)), 40)
    values = rng.integers(1, 9, len(rows))
    if dtype == "udt":
        dtype = np.dtype([("x", np.int64), ("y", np.float32)], align=True)
        values = np.array([(x, x / 2) for x in values], dtype)
    elif dtype is bool:
        values = True  # iso
    else:
        values = values.astype(dtype)
    return Matrix.from_coo(rows, cols, values, nrows=30, ncols=40)


def assert_same_arrays(frozen, exported):
    assert frozen["is_iso"] == exported["is_iso"]
    for key, expected in exported.items():
        if isinstance(expected, np.ndarray):
            assert not frozen[key].flags.writeable
            if key != "values":
                assert frozen[key].dtype in {np.dtype(np.int32), np.dtype(np.int64)}
            elif exported["is_iso"]:
                assert len(frozen[key]) > 1
                expected = np.repeat(expected, len(frozen[key]))
            np.testing.assert_array_equal(frozen[key], expected)


@needs_readonly
@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("dtype", [float, bool, np.int8, "udt"])
def test_freeze_matrix(format, dtype):
    if dtype == "udt" and not supports_udfs:
        pytest.skip("comparing UDTs needs Numba")
    A = make_matrix(dtype)
    A.ss.config["sparsity_control"] = {"sparse", "bitmap"}
    assert A.ss.is_iso == (dtype is bool)
    original = A.dup()
    info = A.ss.freeze(format)
    assert A.ss.format == info["format"] == format
    assert A.ss.config["sparsity_control"] == {"sparse", "bitmap"}
    assert_same_arrays(info, original.ss.export(format, sort=True))
    assert A.isequal(original, check_dtype=True)
    assert Matrix.ss.import_any(**info).isequal(original, check_dtype=True)

    # The Matrix cannot change, and another call returns the same arrays
    with pytest.raises(OutputIsReadonly):
        del A[int(info["nrows"]) - 1, 0]
    with pytest.raises(OutputIsReadonly):
        A << original
    assert np.shares_memory(A.ss.freeze(format)["values"], info["values"])
    B = A.dup()
    B << original
    B.clear()

    # The arrays stay valid without the Matrix
    indptr = info["indptr"].copy()
    del A
    gc.collect()
    np.testing.assert_array_equal(info["indptr"], indptr)


@needs_readonly
@pytest.mark.parametrize("format", FORMATS)
def test_thaw_matrix(format):
    """``thaw`` copies only the arrays that something else still uses."""
    A = make_matrix()
    original = A.dup()
    A.ss.thaw()  # nothing to do
    info = A.ss.freeze(format)
    where = info["values"].ctypes.data
    del info
    A.ss.thaw()
    info = A.ss.freeze(format)
    assert info["values"].ctypes.data == where

    some_values = info["values"][3:9]
    expected = some_values.copy()
    del info
    A.ss.thaw()
    assert A.isequal(original, check_dtype=True)
    A << binary.plus(A, 1)
    assert A.isequal(binary.plus(original, 1).new())
    np.testing.assert_array_equal(some_values, expected)
    assert not np.shares_memory(A.ss.freeze(format)["values"], some_values)


@needs_readonly
@pytest.mark.parametrize("format", ["sparse", "full"])
@pytest.mark.parametrize("is_iso", [False, True])
def test_freeze_vector(format, is_iso):
    values = np.full(5, 3.5) if is_iso else np.arange(5.0)
    if format == "full":
        v = Vector.from_scalar(3.5, 5) if is_iso else Vector.from_dense(values)
    else:
        v = Vector.from_coo([1, 4, 6, 7, 10], 3.5 if is_iso else values, size=20)
    original = v.dup()
    info = v.ss.freeze(format)
    assert_same_arrays(info, original.ss.export(format, sort=True))
    np.testing.assert_array_equal(info["values"], values)
    assert Vector.ss.import_any(**info).isequal(original, check_dtype=True)
    with pytest.raises(OutputIsReadonly):
        v[0] = 1
    with pytest.raises(OutputIsReadonly, match="give_ownership=False"):
        v.ss.export(give_ownership=True)  # NumPy would free the arrays twice
    v.ss.thaw()
    v[0] = 1
    assert v.get(0) == 1
    np.testing.assert_array_equal(info["values"], values)


@needs_readonly
def test_freeze_finishes_deferred_work():
    A = make_matrix()
    B = A.mxm(A.T).new()  # its indices may be unsorted
    expected = B.dup()
    for x in [B, expected]:
        x[1, 2] = 100
        del x[1, 2]
        x[3, 4] = 200
    expected.wait()
    assert_same_arrays(B.ss.freeze(), expected.ss.export("csr", sort=True))


@needs_readonly
@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0), (5, 5)])
def test_freeze_without_entries(shape):
    for format in ["csr", "csc"]:
        A = Matrix(float, *shape)
        info = A.ss.freeze(format)
        assert info["values"].dtype == np.float64
        assert len(info["values"]) == 0
        assert info["indptr"][-1] == 0
        assert A.isequal(Matrix(float, *shape))
        A.ss.thaw()
        A.resize(6, 6)
        A[0, 0] = 1
        assert A.nvals == 1


@needs_readonly
def test_freeze_iso_without_entries():
    """SuiteSparse:GraphBLAS can keep the one value then, but no array of indices."""
    v = Vector.from_coo([], 1, dtype=int, size=5)
    A = Matrix.from_coo([], [], 1, dtype=int, nrows=5, ncols=5)
    for x in [v, A]:
        x(x.S, replace=True) << x.dup()
        for values in [x.ss.freeze()["values"], x.ss.freeze()["values"]]:
            assert values.dtype == np.int64
            assert len(values) == 0
        x.ss.thaw()
        x[...] = 1
        assert x.ss.freeze("full" if x.ndim == 1 else "csr")["values"].tolist() == [1] * x.nvals


@needs_readonly
def test_freeze_after_clear():
    """``clear`` makes a frozen Matrix writable, and leaves the arrays as they are."""
    A = make_matrix()
    values = A.ss.freeze()["values"]
    expected = values.copy()
    A.clear()
    A[0, 1] = 5
    assert A.ss.freeze()["values"].tolist() == [5]
    np.testing.assert_array_equal(values, expected)


@needs_readonly
def test_freeze_subclass():
    class SubMatrix(Matrix):
        pass

    A = SubMatrix(float, 3, 4)
    A[1, 2] = 5
    assert A.ss.freeze()["values"].tolist() == [5]
    with pytest.raises(OutputIsReadonly):
        A[0, 0] = 1
    A.ss.thaw()
    A[0, 0] = 1
    assert A.nvals == 2


def _interrupt(func, n):
    """Call ``func``, and raise KeyboardInterrupt before the n-th bytecode of readonly.py."""
    bytecodes = itertools.count()

    def trace(frame, event, arg):
        if frame.f_code.co_filename != readonly.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode" and next(bytecodes) == n:
            raise KeyboardInterrupt
        return trace

    sys._getframe().f_trace_opcodes = True  # else Python 3.12 traces no bytecodes the first time
    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        func()
    finally:
        sys.settrace(previous)


@needs_readonly
@pytest.mark.parametrize("name", ["freeze", "thaw"])
@pytest.mark.parametrize("format", ["csr", "hypercsc"])
def test_interrupt(name, format):
    """Ctrl-C can come at any time. The Matrix keeps its content, and can be frozen or change."""
    original = make_matrix()
    for n in itertools.count():
        A = original.dup()
        control = A.ss.config["sparsity_control"]
        if name == "thaw":
            some_values = A.ss.freeze(format)["values"][3:9]  # so thaw copies one array
        try:
            _interrupt(A.ss.thaw if name == "thaw" else partial(A.ss.freeze, format), n)
        except KeyboardInterrupt:
            pass
        else:
            break
        assert A.isequal(original, check_dtype=True)
        assert A.ss.config["sparsity_control"] == control
        info = A.ss.freeze(format)
        with pytest.raises(ValueError, match="WRITEABLE"):
            info["values"].flags.writeable = True
        A.ss.thaw()
        A[0, 0] = 9
        assert A.get(0, 0) == 9
        if name == "thaw":
            np.testing.assert_array_equal(some_values, info["values"][3:9])
        del info
    assert n > 100


@needs_readonly
def test_freeze_without_memory(monkeypatch):
    """``claim_buffer`` frees an array that it cannot claim, so the Matrix becomes empty."""

    def claim_buffer(*args):
        raise MemoryError

    A = make_matrix()
    with monkeypatch.context() as m:
        m.setattr(readonly, "claim_buffer", claim_buffer)
        with pytest.raises(MemoryError):
            A.ss.freeze()
    assert A.isequal(Matrix(float, 30, 40), check_dtype=True)
    A[29, 39] = 1
    assert A.ss.freeze()["values"].tolist() == [1]


@needs_readonly
def test_thaw_without_memory(monkeypatch):
    A = make_matrix()
    original = A.dup()
    in_use = A.ss.freeze()["col_indices"]  # so thaw copies it

    def copy(*args):
        raise MemoryError

    with monkeypatch.context() as m:
        m.setattr(readonly, "_ownable_copy", copy)
        with pytest.raises(MemoryError):
            A.ss.thaw()
    for array in A.ss.freeze().values():
        if isinstance(array, np.ndarray):
            with pytest.raises(ValueError, match="WRITEABLE"):
                array.flags.writeable = True
    with pytest.raises(OutputIsReadonly):
        A[0, 0] = 1
    A.ss.thaw()
    A[0, 0] = original[0, 0] = 1
    assert A.isequal(original, check_dtype=True)
    np.testing.assert_array_equal(in_use, original.ss.export("csr", sort=True)["col_indices"][1:])


@needs_readonly
@pytest.mark.parametrize("clear", [Matrix.clear, lambda A: A.build([0], [1], [2.0], clear=True)])
def test_clear_frees_the_arrays(clear):
    A = make_matrix()
    array = weakref.ref(A.ss.freeze()["values"].base)
    assert array() is not None
    clear(A)
    gc.collect()  # for PyPy
    assert array() is None


@needs_readonly
def test_freeze_vector_as_matrix():
    """The Vector keeps the arrays, which it reads too, when the view of it is gone."""
    v = Vector.from_coo([1, 4, 6], [1.5, 2.5, 3.5], size=9)
    original = v.dup()
    where = v._as_matrix().ss.freeze("csc")["values"].ctypes.data
    gc.collect()
    info = v.ss.freeze()
    assert info["values"].ctypes.data == where
    assert v.isequal(original, check_dtype=True)
    del info
    v._as_matrix().ss.thaw()
    v[0] = 1
    assert v.nvals == 4


@needs_readonly
@pytest.mark.parametrize("format", ["sparse", "full"])
def test_frozen_iso_output(format):
    """A workaround clears an iso output, which would make it writable."""
    u = Vector.from_coo([0, 1], [5, 6])
    A = Matrix.from_coo([0, 1], [0, 1], [3, 5])
    for expr in [
        u.ewise_add(u, binary.plus),
        u.ewise_mult(u, binary.plus),
        u.ewise_union(u, binary.plus, 0, 0),
        A.reduce_rowwise(agg.mean),
    ]:
        w = Vector.from_coo([0, 1], 1)
        assert w.ss.is_iso
        w.ss.freeze(format)
        with pytest.raises(OutputIsReadonly):
            w << expr
        assert w.to_coo()[1].tolist() == [1, 1]
        w.ss.thaw()
        w << expr
        assert w.isequal(expr.new(int))


def _outputs():
    """Each uses ``A`` as an output. ``True`` means that it works."""

    def assign_with_replace(A, B):
        A(B.S, replace=True) << B

    def accumulate(A, B):
        A(binary.plus) << B

    def product(A, B):
        A << semiring.plus_times(A @ B.T)

    def assign_scalar(A, B):
        A[:, :] = 1

    def assign_empty_mask(A, B):
        A(Matrix(bool, *A.shape).S) << B

    def set_element(A, B):
        A[0, 0] = 1

    def delete_element(A, B):
        i, j, _ = next(iter(zip(*B.to_coo(), strict=True)))
        del A[int(i), int(j)]

    def resize(A, B):
        A.resize(10, 10)

    def build(A, B):
        A.build(*B.to_coo())

    def build_after_clear(A, B):
        A.build(*B.to_coo(), clear=True)

    def clear(A, B):
        A.clear()

    def unpack(A, B):
        A.ss.unpack()

    def change_format(A, B):
        A.ss.config["format"] = "by_col"

    def sort_and_wait(A, B):
        A.ss.sort()
        A.wait()

    def copy(A, B):
        for C in [A.dup(), pickle.loads(pickle.dumps(A)), A.dup(dtype=float)]:
            assert C.isequal(B)
            C[0, 0] = 1
            C << B

    works = [build_after_clear, clear, sort_and_wait, copy]
    raises = [
        *[assign_with_replace, accumulate, product, assign_scalar, assign_empty_mask],
        *[set_element, delete_element, resize, build, unpack, change_format],
    ]
    return [(f, True) for f in works] + [(f, False) for f in raises]


@needs_readonly
@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize(("func", "works"), _outputs())
def test_frozen_matrix_as_output(func, works, format):
    """It raises or works, and the arrays never change."""
    A = make_matrix()
    B = A.dup()
    info = A.ss.freeze(format)
    arrays = {key: x.copy() for key, x in info.items() if isinstance(x, np.ndarray)}
    if works:
        func(A, B)
    else:
        for _ in range(2):
            with pytest.raises(OutputIsReadonly):
                func(A, B)
            assert A.isequal(B, check_dtype=True)
    A.wait()
    for key, expected in arrays.items():
        np.testing.assert_array_equal(info[key], expected)
    A.ss.thaw()
    A.clear()
    A[0, 0] = 5
    for key, expected in arrays.items():
        np.testing.assert_array_equal(info[key], expected)


@needs_readonly
@skip_on_emscripten("no threads")
def test_threads_share_a_frozen_matrix():
    """One thread freezes it, others read it and its arrays, and then it changes again."""
    A = make_matrix()
    del A[tuple(int(x[0]) for x in A.to_coo()[:2])]  # deferred work
    original = A.dup()
    square = semiring.plus_times(original.T @ original).new()
    with ThreadPoolExecutor(4) as pool:
        info = pool.submit(A.ss.freeze).result()
        barrier = threading.Barrier(4)

        def read(i):
            barrier.wait()
            for _ in range(20):
                assert semiring.plus_times(A.T @ A).new().isequal(square)
                assert A.ss.freeze()["values"].sum() == info["values"].sum()
                assert A.nvals == info["indptr"][-1] == original.nvals
            return True

        assert all(pool.map(read, range(4)))
        expected = info["values"].copy()
        pool.submit(A.ss.thaw).result()
        A << binary.plus(A, 1)
    assert A.isequal(binary.plus(original, 1).new())
    np.testing.assert_array_equal(info["values"], expected)


def test_freeze_errors():
    A = make_matrix()
    with pytest.raises(ValueError, match="format must be one of csr"):
        A.ss.freeze("bitmapr")
    with pytest.raises(ValueError, match="format must be one of sparse"):
        Vector(int, 3).ss.freeze("csr")
    if not readonly.HAS_READONLY:
        with pytest.raises(NotImplementedError, match="10.0"):
            A.ss.freeze()
        A.ss.thaw()
        return
    with pytest.raises(ValueError, match="stores this Vector as"):
        Vector.from_coo([1], 2).ss.freeze("full")
    A.ss.freeze("csr")
    with pytest.raises(ValueError, match="frozen as csr"):
        A.ss.freeze("csc")


@needs_readonly
def test_freeze_borrowed_scipy_array():
    """A Matrix that reads the arrays of scipy in place is frozen already."""
    ss = pytest.importorskip("scipy.sparse")
    a = ss.csr_array([[1.0, 0, 2], [0, 3, 0]])
    A = gb.io.from_scipy_sparse(a, copy=False)
    info = A.ss.freeze()
    assert np.shares_memory(info["values"], a.data)
    assert not info["values"].flags.writeable
    assert a.data.flags.writeable
    A.ss.thaw()
    A[0, 0] = 9
    assert a.data[0] == 1
    # and scipy can read the arrays of a Matrix
    info = A.ss.freeze()
    b = ss.csr_array((info["values"], info["col_indices"], info["indptr"]), shape=A.shape)
    assert np.shares_memory(b.data, info["values"])
    assert np.shares_memory(b.indices, info["col_indices"])
    assert np.shares_memory(b.indptr, info["indptr"])
    assert b.sum() == 14

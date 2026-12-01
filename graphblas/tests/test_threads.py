"""Threads that read the same Matrix or Vector at once.

SuiteSparse:GraphBLAS defers some work on an object (unsorted indices, deleted entries,
inserted entries) and the next read finishes it in place; ``graphblas.core.base`` finishes it
under a lock while more than one thread runs (see ``_finish_pending``).
"""

import contextlib
import os
import pathlib
import subprocess
import sys
import threading

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector
from graphblas.core import base, lib

from .conftest import autocompute

suitesparse = gb.backend == "suitesparse"
# SuiteSparse 9 cannot say whether an object has deferred work
has_will_wait = suitesparse and hasattr(lib, "GxB_WILL_WAIT")


@contextlib.contextmanager
def another_thread():
    """Keep a second thread alive, idle, for the duration."""
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def will_wait(obj):
    """Whether ``obj`` has deferred work that a read would finish (``GxB_WILL_WAIT``)."""
    val = gb.core.ffi.new("int32_t*")
    get = lib.GrB_Matrix_get_INT32 if obj.ndim == 2 else lib.GrB_Vector_get_INT32
    assert get(obj._carg, val, lib.GxB_WILL_WAIT) == lib.GrB_SUCCESS
    return bool(val[0])


def deleted_matrix(n=20):
    """A sparse Matrix with entries deleted but not yet removed (zombies), in either mode."""
    A = Matrix.from_coo(np.arange(n), np.arange(n), np.arange(1.0, n + 1), name="deleted")
    for i in range(0, n, 3):
        del A[i, i]
    return A


def deleted_vector(size=1000):
    v = Vector.from_coo(np.arange(0, size, 50), 1.0, size=size, dtype=float, name="deleted")
    for i in range(0, size, 150):
        del v[i]
    return v


def handle(obj):
    """The address of the GraphBLAS object that ``obj`` (or a view of it) reads."""
    return int(gb.core.ffi.cast("uintptr_t", obj._carg))


@pytest.fixture
def finishers(monkeypatch):
    """Record the handle of each object the guard is handed, and finish it as before."""
    seen = []
    for typ, finish in list(base._FINISHERS.items()):

        def spy(obj, _finish=finish):
            seen.append(handle(obj))
            _finish(obj)

        monkeypatch.setitem(base._FINISHERS, typ, spy)
    return seen


@pytest.mark.skipif("not has_will_wait")
def test_one_thread_leaves_deferred_work():
    """With one thread, a read that can skip the deferred work leaves it (zombies) in place."""
    if (len(base._limbo) + len(base._threads)) > 1:
        pytest.skip("another thread is running")
    A = deleted_matrix()
    v = deleted_vector()
    assert will_wait(A)
    assert will_wait(v)
    assert A.get(1, 1) == 2
    assert A.nvals == 13
    assert v.get(50) == 1
    assert v.nvals == 13
    assert will_wait(A)
    assert will_wait(v)


@pytest.mark.skipif("not has_will_wait")
def test_reads_finish_deferred_work_while_threads_run():
    """With another thread running, the same reads finish the deferred work first."""
    A = deleted_matrix()
    v = deleted_vector()
    with another_thread():
        assert A.get(1, 1) == 2
        assert v.get(50) == 1
    assert not will_wait(A)
    assert not will_wait(v)
    B = deleted_matrix()
    w = deleted_vector()
    with another_thread():
        assert B.nvals == 13
        assert w.nvals == 13
    assert not will_wait(B)
    assert not will_wait(w)


def _matrix_reads(A, other):
    """Ways to read ``A`` in place, each a callable; ``other`` has A's shape and type."""
    C = Matrix(A.dtype, *A.shape)
    reads = {
        "nvals": lambda: A.nvals,
        "_nvals": lambda: A._nvals,
        "isequal": lambda: A.isequal(other),
        "isclose": lambda: A.isclose(other),
        "to_coo": A.to_coo,
        "to_dense": lambda: A.to_dense(fill_value=0),
        "reduce_rowwise": lambda: A.reduce_rowwise().new(),
        "reduce_scalar": lambda: A.reduce_scalar().new(),
        "mxm": lambda: A.mxm(other).new(),
        "ewise_mult": lambda: other.ewise_mult(A).new(),
        "transpose": A.T.new,
        "transposed_input": lambda: other.mxm(A.T).new(),
        "mask": lambda: C(A.S).__lshift__(other),
        "dup": A.dup,
        "extract": A[:2, :].new,
        "element": A[0, 0].new,
        "get": lambda: A.get(0, 0),
        "contains": lambda: (0, 0) in A,
        "wait": A.wait,
    }
    if suitesparse:
        reads.update(
            {
                "export": A.ss.export,
                "iteritems": lambda: list(A.ss.iteritems()),
                "serialize": A.ss.serialize,
                "sort": A.ss.sort,
                "concat": lambda: gb.ss.concat([[A, other]]),
                "head": A.ss.head,
            }
        )
    return reads


def _vector_reads(v, other):
    w = Vector(v.dtype, v.size)
    reads = {
        "nvals": lambda: v.nvals,
        "_nvals": lambda: v._nvals,
        "isequal": lambda: v.isequal(other),
        "to_coo": v.to_coo,
        "reduce": lambda: v.reduce().new(),
        "ewise_add": lambda: other.ewise_add(v).new(),
        "mask": lambda: w(v.S).__lshift__(other),
        "element": v[1].new,
        "get": lambda: v.get(1),
        "contains": lambda: 1 in v,
        "wait": v.wait,
    }
    if suitesparse:
        reads.update(
            {
                "iteritems": lambda: list(v.ss.iteritems()),
                "serialize": v.ss.serialize,
                "sort": v.ss.sort,
                "concat": lambda: gb.ss.concat([v, other]),
            }
        )
    return reads


@autocompute
def test_every_read_hands_the_object_to_the_guard(finishers):
    """Each way of reading a Matrix or Vector passes it to the guard while threads run.

    The spy records the objects the guard sees, by handle, so a view such as the Matrix that
    ``concat`` makes of a Vector counts; with one thread it sees none.
    """
    A = deleted_matrix()
    other = A.dup()
    v = deleted_vector()
    w = v.dup()
    cases = [(A, name, read) for name, read in _matrix_reads(A, other).items()]
    cases += [(v, name, read) for name, read in _vector_reads(v, w).items()]
    if (len(base._limbo) + len(base._threads)) == 1:
        for _obj, _name, read in cases:
            read()
        assert finishers == []
    missed = []
    with another_thread():
        for obj, name, read in cases:
            finishers.clear()
            read()
            if handle(obj) not in finishers:
                missed.append(f"{obj.name} {name}")
    assert missed == []


# Run in a child process: on main it gives wrong results or crashes. Each round makes an
# object with deferred work of one kind, then 8 threads read it at once; every result must
# equal one computed from a copy whose work was finished first.
_RACE_SCRIPT = """
import sys, threading
import numpy as np
import graphblas as gb

gb.init(sys.argv[1], blocking=False)
from graphblas import Matrix, binary, semiring

kind, rounds = sys.argv[2], int(sys.argv[3])
if gb.backend == "suitesparse":
    gb.ss.config["jit_c_control"] = "off"
rng = np.random.default_rng(0)
n = 3000
bad = 0
for _ in range(rounds):
    rows, cols = rng.integers(0, n, (2, 30000))
    B = Matrix.from_coo(rows, cols, rng.random(30000), nrows=n, ncols=n, dup_op=binary.plus)
    if kind in {"jumbled", "isequal"}:
        A = B.mxm(B.T, semiring.plus_times).new()
    elif kind == "zombies":
        A = B.dup()
        r, c, _ = A.to_coo()
        for i in range(0, r.size, 3):
            del A[int(r[i]), int(c[i])]
    else:  # pending tuples
        A = B.dup()
        for i, j in zip(*rng.integers(0, n, (2, 5000))):
            A[int(i), int(j)] = 1.0
    ref = A.dup()
    ref.wait()
    other = ref.dup()
    expected = ref.reduce_rowwise().new()
    barrier = threading.Barrier(8)
    results = []

    def read():
        barrier.wait()
        for _ in range(3):
            if kind == "isequal":
                results.append(A.isequal(other))
            else:
                results.append(A.reduce_rowwise().new().isequal(expected))

    threads = [threading.Thread(target=read) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bad += results.count(False)
    bad += not A.isequal(ref)
print(f"{kind}: {bad} wrong in {rounds} rounds")
sys.exit(1 if bad else 0)
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kind", "rounds"), [("jumbled", 2), ("isequal", 2), ("zombies", 10), ("pending", 3)]
)
def test_threads_reading_deferred_work_at_once(kind, rounds):
    """Threads that read an object with deferred work at once get right results, no crash.

    Without the guard each thread finishes the work in place at the same time: the object
    becomes invalid, results are wrong, and with pending tuples the process crashes.
    """
    package_root = pathlib.Path(gb.__file__).resolve().parents[1]
    pythonpath = os.pathsep.join(filter(None, [str(package_root), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _RACE_SCRIPT, gb.backend, kind, str(rounds)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
        env=dict(os.environ, PYTHONPATH=pythonpath),
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

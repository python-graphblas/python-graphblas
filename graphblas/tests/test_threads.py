"""Threads that read the same Matrix or Vector at once.

SuiteSparse:GraphBLAS defers some work on an object (unsorted indices, deleted entries,
inserted entries) and the next read finishes it in place; ``graphblas.core.base`` finishes it
under a lock once a second thread has used GraphBLAS (see ``_finish_pending``).
"""

import contextlib
import ctypes
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time
import types
from functools import partial

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Recorder, Vector
from graphblas.core import _supports_udfs as supports_udfs  # noqa: F401
from graphblas.core import base, ffi, lib, matrix
from graphblas.core.descriptor import call_in_context
from graphblas.core.ss.jit_config import jit_lock
from graphblas.core.utils import libget

from .conftest import autocompute, skip_on_emscripten

pytestmark = skip_on_emscripten("no threads")
suitesparse = gb.backend == "suitesparse"
# SuiteSparse 9 cannot say whether an object has deferred work
has_will_wait = suitesparse and hasattr(lib, "GxB_WILL_WAIT")


def share(threads_share, first_thread, sole):
    base._threads_share = threads_share
    base._first_thread = first_thread
    base._sole[0] = sole


@pytest.fixture
def sole_thread():
    """Let this thread be the only one that has used GraphBLAS; restore the state afterwards."""
    before = base._threads_share, base._first_thread, base._sole[0]
    share(False, threading.get_ident(), threading.get_ident())
    yield
    share(*before)


def run_in_thread(func):
    thread = threading.Thread(target=func)
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive()


def use_another_thread():
    """Use GraphBLAS in a second thread, after which every read is guarded."""
    run_in_thread(lambda: Vector.from_coo([0], 1).nvals)
    assert base._sole[0] is None
    assert base._threads_share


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
def test_one_thread_leaves_deferred_work(sole_thread, finishers):
    """With one thread the guard is not consulted, and deferred work stays where it may.

    Another thread that does not use GraphBLAS makes no difference, as in Jupyter.

    SuiteSparse decides what each read finishes: ``nvals`` leaves deleted entries in place
    in every version tested (9.3 to 10.5), and ``get`` removes them before 10.5. So only
    ``nvals`` is checked for the deleted entries.
    """
    stop = threading.Event()
    idle = threading.Thread(target=stop.wait, daemon=True)
    idle.start()
    A = deleted_matrix()
    v = deleted_vector()
    assert will_wait(A)
    assert will_wait(v)
    assert A.nvals == 13
    assert v.nvals == 13
    assert will_wait(A)
    assert will_wait(v)
    assert A.get(1, 1) == 2
    assert v.get(50) == 1
    stop.set()
    idle.join()
    assert finishers == []


@pytest.mark.skipif("not has_will_wait")
def test_reads_finish_deferred_work_after_a_second_thread(sole_thread):
    """Once another thread has used GraphBLAS, the same reads finish the deferred work first."""
    A = deleted_matrix()
    v = deleted_vector()
    B = deleted_matrix()
    w = deleted_vector()
    use_another_thread()
    assert A.get(1, 1) == 2
    assert v.get(50) == 1
    assert not will_wait(A)
    assert not will_wait(v)
    assert B.nvals == 13
    assert w.nvals == 13
    assert not will_wait(B)
    assert not will_wait(w)


@pytest.mark.skipif("not has_will_wait")
def test_reads_finish_deferred_work_of_a_subclass(sole_thread):
    class SubMatrix(Matrix):
        pass

    class SubVector(Vector):
        pass

    A = SubMatrix(float, 20, 20)
    A[1, 1] = A[1, 2] = 1
    A.wait()
    del A[1, 1]
    v = SubVector(float, 1000)
    v[1] = v[2] = 1
    v.wait()
    del v[1]
    use_another_thread()
    assert will_wait(A)
    assert will_wait(v)
    assert A.nvals == 1
    assert v.nvals == 1
    assert not will_wait(A)
    assert not will_wait(v)


def test_the_first_thread_registers_itself(sole_thread, finishers):
    """The first thread to use GraphBLAS becomes the one that reads without the guard."""
    share(False, None, 0)
    A = deleted_matrix()
    assert A.nvals == 13
    assert base._sole[0] == threading.get_ident()
    assert not base._threads_share
    assert finishers == []


def test_second_thread_waits_for_a_read_that_has_begun(sole_thread, monkeypatch):
    """The first thread takes no lock until a second one comes, which waits for its last read.

    A third thread waits as well, and the first one can go on reading.
    """
    A = deleted_matrix()
    B = deleted_matrix()
    lock = threading.Lock()
    started, may_read, may_end = threading.Event(), threading.Event(), threading.Event()
    done = []

    def slow_libget(name):  # ``call`` uses it after its check; the C call takes the lock
        if name != "slow":
            return libget(name)
        started.set()
        return lock.acquire

    monkeypatch.setattr(base, "libget", slow_libget)

    def first():
        share(False, threading.get_ident(), threading.get_ident())
        base.call("slow", [])
        may_read.wait()
        done.append(("first", B.nvals))
        may_end.wait()

    lock.acquire()
    threads = [threading.Thread(target=first)]
    threads[0].start()
    started.wait()
    for name in ("second", "third"):
        threads.append(threading.Thread(target=lambda name=name: done.append((name, A.nvals))))
        threads[-1].start()
    threads[1].join(timeout=0.3)
    assert done == []
    assert base._sole[0] is None
    assert not base._threads_share
    lock.release()
    for thread in threads[1:]:
        thread.join(timeout=30)
    assert sorted(done) == [("second", 13), ("third", 13)]
    assert base._threads_share
    may_read.set()
    may_end.set()
    threads[0].join(timeout=30)
    assert done[-1] == ("first", 13)


# The second thread knows a read by the ``_sole`` in it
_READ = """
def read(func, *args):
    _sole
    func(*args)
"""


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("options", [{}, {"nthreads": 2}])
def test_second_thread_waits_for_a_slow_read_in_context(sole_thread, monkeypatch, options):
    """The C call then runs in ``call_in_context`` or ``Context._call``, and may take long."""
    # The second thread waits without a pause, so its patience would end soon
    monkeypatch.setattr(base, "time", types.SimpleNamespace(sleep=lambda seconds: None))
    A = deleted_matrix()
    desc = gb.core.descriptor.lookup(**options)
    namespace = {"_sole": base._sole}
    exec(_READ, namespace)  # noqa: S102
    lock = threading.Lock()
    done = []

    def first():
        share(False, threading.get_ident(), threading.get_ident())
        namespace["read"](call_in_context, desc, lock.acquire)

    threads = [
        threading.Thread(target=first),
        threading.Thread(target=lambda: done.append(A.nvals)),
    ]
    with lock:
        for thread in threads:
            thread.start()
            thread.join(timeout=0.5)
        done_early = list(done)
    for thread in threads:
        thread.join(timeout=30)
    assert done_early == []
    assert done == [13]


@pytest.mark.skipif("not supports_udfs")
def test_second_thread_waits_without_the_jit_lock(sole_thread):
    """The read that the second thread waits for may need the lock that pauses the JIT.

    The second thread takes that lock too, to delete an entry of a UDT. If it held it while it
    waits, neither thread would go on for a while.
    """
    udt = gb.dtypes.register_anonymous(np.dtype([("x", np.int64), ("y", np.int8)]), "JitLock")
    v = Vector.from_coo([0, 1], np.zeros(2, udt.np_type), dtype=udt)
    namespace = {"_sole": base._sole}
    exec(_READ, namespace)  # noqa: S102
    lock = threading.Lock()

    def first():
        share(False, threading.get_ident(), threading.get_ident())
        namespace["read"](lock.acquire)

    threads = [threading.Thread(target=first), threading.Thread(target=lambda: v.__delitem__(0))]
    with lock:
        for thread in threads:
            thread.start()
            thread.join(timeout=0.3)
        waits = threads[1].is_alive()
        is_free = jit_lock.acquire(blocking=False)
        if is_free:
            jit_lock.release()
    for thread in threads:
        thread.join(timeout=30)
    assert waits
    assert is_free
    assert v.nvals == 1


@pytest.mark.parametrize("record", [False, True])
def test_something_on_top_of_a_read(sole_thread, monkeypatch, record):
    """A finalizer or a signal handler can run between the check of the first thread and its C call.

    The second thread waits for it, but not forever, since it may wait for the second thread.
    """
    A = deleted_matrix()
    done = []
    second = threading.Thread(target=lambda: done.append(A.nvals))

    # Nothing can run between the check of the accelerator and its C call, so call the Python method
    nvals = vars(Matrix)["_nvals"]
    nvals = getattr(nvals, "__wrapped__", nvals)
    # What runs between the check and the C call: ``nvals`` uses ``call`` only for a Recorder
    module, name = (base, "libget") if record else (matrix, "ffi_new")
    original = getattr(module, name)

    def on_top(arg):
        monkeypatch.setattr(module, name, original)
        second.start()
        second.join(timeout=0.2)
        assert done == []
        second.join(timeout=30)
        assert done == [13]
        return original(arg)

    monkeypatch.setattr(module, name, on_top)
    if record:
        with Recorder():
            assert A.nvals == 13
    else:
        assert nvals.fget(A) == 13
    assert done == [13]


def slow_op(func):
    """Return a unary operator for FP64 whose C function calls ``func()``, and gives 7."""

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double))
    def c_func(z, x):
        func()
        z[0] = 7

    # Called this way since cffi and Numba cannot make such a function here
    gb_obj = ffi.new("GrB_UnaryOp*")
    address = ffi.cast("void*", ctypes.cast(c_func, ctypes.c_void_p).value)
    fp64 = gb.dtypes.FP64._carg
    assert lib.GrB_UnaryOp_new(gb_obj, address, fp64, fp64) == lib.GrB_SUCCESS
    ainv = gb.unary.ainv["FP64"]
    op = type(ainv)(ainv.parent, "slow", ainv.type, ainv.return_type, gb_obj[0], "slow")
    return op, (c_func, gb_obj)  # what must stay alive


@skip_on_emscripten("no threads")
@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_second_thread_waits_while_graphblas_reads(sole_thread, record, update):
    """The first thread takes no lock for a read, but no other thread reads at the same time.

    A Recorder makes the accelerator leave the call to Python, so this tests both.
    """
    v = Vector.from_coo([0], [1.0])
    w = Vector(float, 1)
    done = []
    seen = []
    second = threading.Thread(target=lambda: done.append(v.nvals))

    def during_the_read():
        if second.ident is None:  # GraphBLAS may call the function more than once
            second.start()
            second.join(timeout=0.2)
            seen.append(list(done))

    op, _alive = slow_op(during_the_read)
    with Recorder() if record else contextlib.nullcontext():
        if update:
            w << v.apply(op)
        else:
            w = v.apply(op).new()
    second.join(timeout=30)
    assert seen == [[]]
    assert done == [1]
    assert w.to_coo()[1].tolist() == [7]
    assert base._sole[0] is None  # two threads have used GraphBLAS


def test_second_thread_does_not_wait_for_other_functions(sole_thread):
    """The first thread waits in ``from_edgelist``, which is no read, for the second one."""
    A = deleted_matrix()
    edges = queue.SimpleQueue()

    def second():
        time.sleep(0.1)  # until the first thread waits; if it does not yet, nothing is tested
        edges.put((0, A.nvals))
        edges.put(None)

    thread = threading.Thread(target=second)
    thread.start()
    # A partial has no frame of its own, so ``from_edgelist`` is the innermost one
    B = Matrix.from_edgelist(iter(partial(edges.get, timeout=30), None), values=1.0)
    thread.join()
    assert B.to_coo()[1].tolist() == [13]


def test_after_the_first_thread_has_ended(sole_thread, finishers):
    """The next thread to use GraphBLAS is then the only one, as after a thread that loads data."""
    share(False, None, 0)
    run_in_thread(lambda: Vector.from_coo([0], 1).nvals)
    assert deleted_matrix().nvals == 13
    assert base._sole[0] == threading.get_ident()
    assert not base._threads_share
    assert finishers == []


def test_first_thread_reads_while_the_second_waits(sole_thread, finishers):
    """The first thread takes the locks as soon as a second one comes, without waiting for it."""
    A = deleted_matrix()
    base._sole[0] = None  # as while the second thread waits
    assert A.nvals == 13
    assert finishers == [handle(A)]
    assert not base._threads_share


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
        "mask_literal": lambda: C(A.S).__lshift__(1.0),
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
                "format": lambda: A.ss.format,
                "orientation": lambda: A.ss.orientation,
                "is_iso": lambda: A.ss.is_iso,
                "nbytes": lambda: A.ss.nbytes,
                "sizeof": lambda: sys.getsizeof(A),
                "config": lambda: A.ss.config["sparsity_status"],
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
        "mask_literal": lambda: w(v.S).__lshift__(1.0),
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
                "format": lambda: v.ss.format,
                "is_iso": lambda: v.ss.is_iso,
                "nbytes": lambda: v.ss.nbytes,
                "sizeof": lambda: sys.getsizeof(v),
                "config": lambda: v.ss.config["sparsity_status"],
            }
        )
    return reads


@autocompute
def test_every_read_hands_the_object_to_the_guard(sole_thread, finishers):
    """Each way of reading a Matrix or Vector passes it to the guard once threads share.

    The spy records the objects the guard sees, by handle, so a view such as the Matrix that
    ``concat`` makes of a Vector counts; with one thread it sees none.
    """
    A = deleted_matrix()
    other = A.dup()
    v = deleted_vector()
    w = v.dup()
    cases = [(A, name, read) for name, read in _matrix_reads(A, other).items()]
    cases += [(v, name, read) for name, read in _vector_reads(v, w).items()]
    for _obj, _name, read in cases:
        read()
    assert finishers == []
    use_another_thread()
    handed = {}
    for obj, name, read in cases:
        finishers.clear()
        read()
        handed[f"{obj.name} {name}"] = handle(obj) in finishers
    assert [key for key, seen in handed.items() if not seen] == []


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize(
    "read",
    [
        lambda v, **opts: v.reduce().new(**opts),
        lambda v, **opts: v.ss.sort(**opts),
        lambda v, **opts: v.ss.serialize(**opts),
        lambda v, **opts: v.diag().ss.sort(**opts),
        lambda v, **opts: v.diag().ss.serialize(**opts),
    ],
    ids=["reduce", "vector_sort", "vector_serialize", "matrix_sort", "matrix_serialize"],
)
def test_the_guard_uses_the_options_of_the_call(sole_thread, monkeypatch, read):
    """``nthreads`` applies to deferred work too, which may take longer than the call itself."""
    seen = set()
    for typ, finish in list(base._FINISHERS.items()):

        def spy(obj, _finish=finish):
            seen.add(gb.core.ss.context.threadlocal.context["nthreads"])
            _finish(obj)

        monkeypatch.setitem(base._FINISHERS, typ, spy)
    v = deleted_vector(20)
    n = gb.ss.config["nthreads"] + 1  # not the global setting
    use_another_thread()
    read(v)
    seen.clear()
    read(v, nthreads=n)
    assert n in seen


def test_dimensions_skip_the_guard(sole_thread, finishers):
    """``nrows``, ``ncols`` and ``size`` leave deferred work alone, even once threads share.

    Dimensions never depend on it, and ``if k < A.nrows: A[k, k] = x`` in a loop would
    otherwise insert each entry at once.
    """
    A = deleted_matrix()
    v = deleted_vector()
    use_another_thread()
    finishers.clear()
    assert (A.nrows, A.ncols, v.size) == (20, 20, 1000)
    assert finishers == []
    if has_will_wait:
        assert will_wait(A)
        assert will_wait(v)


def test_a_wait_holds_only_its_stripe(sole_thread):
    """A wait on one object does not hold up a read of another object.

    One thread holds the lock of an object's stripe, as while it finishes that object; a read
    of an object in another stripe, with no deferred work, does not wait for it.
    """
    A = Matrix.from_coo([0], [0], [1.0])
    others = [Matrix.from_coo([0], [0], [2.0]) for _ in range(8)]
    stripe = hash(A.gb_obj[0]) % base._PENDING_STRIPES
    B = next(B for B in others if hash(B.gb_obj[0]) % base._PENDING_STRIPES != stripe)
    done = []
    with base._pending_locks[stripe]:
        run_in_thread(lambda: done.append(B.nvals))
        assert done == [1]


def test_a_read_waits_out_a_wait_on_its_stripe(sole_thread):
    """A read that comes while its object's stripe is locked waits, then finds the work done.

    The main thread takes the stripe's lock and finishes the object itself, as another
    thread's wait would; the reader must not return before the lock is free, and then must
    not wait again.
    """
    A = deleted_matrix()
    lock = base._pending_locks[hash(A.gb_obj[0]) % base._PENDING_STRIPES]
    nvals = []
    reader = threading.Thread(target=lambda: nvals.append(A.nvals))
    with lock:
        reader.start()
        reader.join(timeout=0.5)
        assert nvals == []  # blocked on the lock, not done
        assert lib.GrB_Matrix_wait(A._carg, lib.GrB_MATERIALIZE) == lib.GrB_SUCCESS
    reader.join(timeout=30)
    assert nvals == [13]
    if has_will_wait:
        assert not will_wait(A)


def test_a_null_handle_is_left_to_the_call(sole_thread):
    """The guard skips an object with no GraphBLAS handle; the call reports the error."""
    M = Matrix._from_obj(gb.core.ffi.new("GrB_Matrix*"), gb.dtypes.FP64, 2, 2, name="null")
    use_another_thread()
    with pytest.raises(gb.exceptions.NullPointer):
        M.nvals


@pytest.mark.skipif("not hasattr(os, 'register_at_fork')")  # Windows locks lack the reset
def test_reinit_frees_held_locks(sole_thread):
    """``_reinit_after_fork``, which a forked child runs, frees a lock left held."""
    lock = base._pending_locks[0]
    lock.acquire()  # as the parent's thread, which the child does not have, held it
    try:
        base._reinit_after_fork()
        assert not lock.locked()
    finally:
        if lock.locked():  # pragma: no cover (safety: keep later tests from waiting on it)
            lock.release()


_FORK_SCRIPT = """
import os, sys, threading, warnings
warnings.simplefilter("ignore", DeprecationWarning)  # fork() of a process with threads
import graphblas as gb

gb.init(sys.argv[1], blocking=False)
from graphblas import Matrix, Recorder, Vector
from graphblas.core import base, ffi, lib

held, stop = threading.Event(), threading.Event()


def hold():
    # As threads finishing objects, and one that is the second to use GraphBLAS, at the fork
    Vector.from_coo([0], 1).nvals
    for lock in (base._sole_lock, *base._pending_locks):
        lock.acquire()
    held.set()
    stop.wait()


Vector.from_coo([0], 1).nvals
threading.Thread(target=hold, daemon=True).start()
held.wait()
assert base._threads_share
pid = os.fork()
if pid == 0:
    A = Matrix.from_coo(list(range(20)), list(range(20)), 1.0)
    for i in range(0, 20, 3):
        del A[i, i]
    # The child has one thread, so a read leaves the deleted entries
    one_thread = base._sole[0] == threading.get_ident()
    field = getattr(lib, "GxB_WILL_WAIT", None) if gb.backend == "suitesparse" else None
    if field is not None:
        A.nvals
        val = ffi.new("int32_t*")
        lib.GrB_Matrix_get_INT32(A._carg, val, field)
        one_thread = one_thread and val[0] == 1
    out = []
    reader = threading.Thread(target=lambda: out.append(A.reduce_scalar().new().value))
    reader.start()
    reader.join(timeout=30)
    os._exit(4 if not one_thread else 0 if out == [13.0] else 3)
_, status = os.waitpid(pid, 0)
stop.set()
print("child exit", os.waitstatus_to_exitcode(status))
"""


@pytest.mark.skipif("not hasattr(os, 'fork')")
def test_fork_while_a_thread_holds_a_lock():
    """A child forked while another thread holds a stripe lock can still read with threads.

    The child gets the locks as they were, held by a thread it does not have; without
    ``os.register_at_fork`` its first threaded read of an object would wait forever. Two threads
    of the parent have used GraphBLAS, but the child has one, so its reads leave deferred work.
    """
    package_root = pathlib.Path(gb.__file__).resolve().parents[1]
    pythonpath = os.pathsep.join(filter(None, [str(package_root), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _FORK_SCRIPT, gb.backend],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=pythonpath),
    )
    report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.returncode == 0, report
    assert "child exit 0" in result.stdout, report


@pytest.mark.skipif("not hasattr(os, 'fork')")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # fork() of a process with threads
def test_fork_while_another_thread_reads(sole_thread):
    """The child has no thread that reads, so its own threads must not wait for one."""
    v = Vector.from_coo([0], [1.0])
    status = []

    def fork():
        pid = os.fork()
        if pid == 0:  # pragma: no cover (coverage does not see the child)
            done = [v.nvals]  # this thread is the first of the child to use GraphBLAS
            thread = threading.Thread(target=lambda: done.append(v.nvals), daemon=True)
            thread.start()
            thread.join(timeout=10)
            os._exit(0 if done == [1, 1] else 3)
        status.append(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))

    def during_the_read():
        if not status:
            thread = threading.Thread(target=fork)
            thread.start()
            thread.join(timeout=60)

    op, _alive = slow_op(during_the_read)
    v.apply(op)  # the accelerator learns the operator
    assert v.apply(op).new().get(0) == 7
    assert status == [0]


# Run in a child process: on main it gives wrong results or crashes. Each round makes an
# object with deferred work of one kind, then 8 threads read it at once; every result must
# equal one computed from a copy whose work was finished first.
_RACE_SCRIPT = """
import sys, threading
import numpy as np
import graphblas as gb

gb.init(sys.argv[1], blocking=False)
from graphblas import Matrix, binary, semiring
from graphblas.core import ffi, lib

kind, rounds = sys.argv[2], int(sys.argv[3])
if gb.backend == "suitesparse":
    gb.ss.config["jit_c_control"] = "off"
n = 10_000_000 if kind == "hyper_hash" else 3000
bad = 0


def make(seed):
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(0, n, (2, 30000))
    B = Matrix.from_coo(rows, cols, rng.random(30000), nrows=n, ncols=n, dup_op=binary.plus)
    if kind in {"jumbled", "isequal"}:
        return B.mxm(B.T, semiring.plus_times).new()
    if kind == "hyper_hash":
        return B  # hypersparse, and not edited
    A = B.dup()
    if kind == "zombies":
        r, c, _ = A.to_coo()
        for i in range(0, r.size, 3):
            del A[int(r[i]), int(c[i])]
    else:  # pending tuples
        for i, j in zip(*rng.integers(0, n, (2, 5000))):
            A[int(i), int(j)] = 1.0
    return A


def will_wait(A):
    if not hasattr(lib, "GxB_WILL_WAIT"):
        return True  # SuiteSparse 9 cannot say
    val = ffi.new("int32_t*")
    lib.GrB_Matrix_get_INT32(A._carg, val, lib.GxB_WILL_WAIT)
    return bool(val[0])


for seed in range(rounds):
    # The reference is made apart from A, since on SuiteSparse 9 ``A.dup()`` would finish
    # A's deferred work in place and leave the threads nothing to race on
    ref = make(seed)
    ref.wait()
    A = make(seed)
    assert will_wait(A), "no deferred work to race on"
    other = ref.dup()
    expected = ref.reduce_rowwise().new()
    barrier = threading.Barrier(8)
    results = []

    def read():
        barrier.wait()
        for _ in range(3):
            if kind == "isequal":
                results.append(A.isequal(other))
            elif kind == "hyper_hash":  # only the second operand needs it
                results.append(other.isequal(A))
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
    ("kind", "rounds"),
    [("jumbled", 2), ("isequal", 2), ("zombies", 10), ("pending", 3), ("hyper_hash", 3)],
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

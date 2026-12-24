import os
import pathlib
import subprocess
import sys

import pytest

from graphblas import backend

from .conftest import skip_on_emscripten

suitesparse = backend == "suitesparse"

# SuiteSparse:GraphBLAS before 10.6 removes deleted entries of every user-defined type with the
# JIT kernel of the first one. Load that kernel for elements of two numbers, then delete elements
# of three numbers in each way, and compare with the same without the JIT.
_SCRIPT = """
import sys
import numpy as np
import graphblas as gb
gb.init("suitesparse", blocking=sys.argv[1] == "True")
from graphblas import Matrix, Scalar, Vector, binary, dtypes, semiring
from graphblas.core import _supports_udfs, lib
from graphblas.core.ss.jit_config import _enable_jit_for_udt

print("package:", gb.__file__)
N = 100
config = gb.ss.config

def matrix(k, seed, density=0.02):
    rng = np.random.default_rng(seed)
    rows, cols = np.nonzero(rng.random((N, N)) < density)
    return Matrix.from_coo(rows, cols, rng.random((rows.size, k)), nrows=N, ncols=N)

def vector(k, seed):
    rng = np.random.default_rng(seed)
    indices, = np.nonzero(rng.random(1000) < 0.02)
    return Vector.from_coo(indices, rng.random((indices.size, k)), size=1000)

def load_kernel(k):
    A = matrix(k, 0)
    row, col = (int(x[0]) for x in A.to_coo(values=False)[:2])
    expected = A.to_coo()[2][1:]
    lib.GrB_Matrix_removeElement(A.gb_obj[0], row, col)  # without our workaround
    lib.GrB_Matrix_wait(A.gb_obj[0], lib.GrB_MATERIALIZE)
    return np.array_equal(A.to_coo()[2], expected)

# Through cmake (on Windows) each kernel would take several seconds
usable = not config["jit_use_cmake"] and _enable_jit_for_udt()
print("usable:", usable)
if not usable:
    raise SystemExit
load_kernel(2)
print("shows the bug:", not load_kernel(3))

def first(x):
    return tuple(int(i[0]) for i in x.to_coo(values=False)[:x.ndim])

def last(x):
    return tuple(int(i[-1]) for i in x.to_coo(values=False)[:x.ndim])

def delete(x):
    for index in (first(x), last(x)):
        del x[index if x.ndim == 2 else index[0]]

def delete_and_set(C):
    i, j = last(C)
    value = C[i, j].new()
    del C[first(C)]
    C[i, j] = value  # stored
    C[0, 0] = value  # new
    del C[i, j]

def delete_and_export(C):
    del C[first(C)]
    d = C.ss.export("csr", give_ownership=True)
    return Matrix.ss.import_any(**d)

def delete_and_cast(w):
    delete(w)
    return w._as_matrix().dup()

def delete_from_full(w):
    # Before 10.4, this is done in another way if every element is present
    w = Vector.from_coo(range(50), np.arange(150.0).reshape(50, 3))
    w.ss.config["sparsity_control"] = "sparse"
    w[[49]] = Scalar(w.dtype, is_cscalar=False)  # pragma: is_grbscalar
    return w

def delete_after_outer(w):
    expr = w.outer(w, binary.eq)
    delete(w)
    expr.new()

def update(**kwargs):
    def func(C):
        C(M.S, **kwargs) << A
    return func

def dot(**kwargs):
    def func(C):
        C(M.S, axb_method="dot", **kwargs) << A.T.mxm(A, semiring.plus_times)
    return func

A, M = matrix(3, 1), matrix(1, 2, 0.05)
cases = dict(
    delete=delete,
    delete_and_set=delete_and_set,
    delete_and_export=delete_and_export,
    empty_scalar=lambda C: C.__setitem__(first(C), Scalar(C.dtype)),
    row=lambda C: C.__setitem__((first(C)[0], slice(None)), Scalar(C.dtype)),
    indices=lambda C: C.__setitem__((slice(50), slice(50)), A[:50, :50].new()),
    mask=update(),
    mask_accum_replace=update(accum=binary.plus, replace=True),
    dot=dot(),
    dot_accum=dot(accum=binary.plus),
    vector=delete,
    vector_mask=lambda w: w(vector(1, 5).S) << vector(3, 6),
    vector_cast=delete_and_cast,
    vector_full=delete_from_full,
    vector_outer=delete_after_outer,
)

def few_columns(by):
    # SuiteSparse uses a hypersparse format, since most columns are empty
    rng = np.random.default_rng(1)
    rows, cols = rng.choice(N, 40, replace=False), 7 * rng.integers(0, 3, 40)
    B = Matrix.from_coo(rows, cols, rng.random((40, 3)), nrows=N, ncols=N)
    B.ss.config["format"] = by
    B.wait()
    return B

def product(C):  # deletes entries without a mask
    C.ss.config["format"] = "by_col"
    return few_columns("by_row").T.mxm(C, semiring.plus_times).new(axb_method="dot")

def vector_product(w):
    rng = np.random.default_rng(3)
    x = Vector.from_coo(rng.choice(N, 3, replace=False), rng.random((3, 3)), size=N)
    return few_columns("by_col").T.mxv(x, semiring.plus_times).new()

cases.update(product=product, vector_product=vector_product)
if not _supports_udfs:  # these use operators on a user-defined type, which need Numba
    for name in "mask_accum_replace dot dot_accum product vector_product vector_outer".split():
        del cases[name]

def run(name, control):
    C = vector(3, 4) if name.startswith("vector") else matrix(3, 3)
    config["jit_c_control"] = control
    result = cases[name](C)
    if result is None:
        result = C
    values = [x.tolist() for x in result.to_coo()]
    if config["jit_c_control"] != control:
        print("control changed:", name)
    config["jit_c_control"] = "on"
    return values

for name in cases:
    if run(name, "on") != run(name, "pause"):
        print("wrong:", name)
print("done:", True)
"""


@skip_on_emscripten("no subprocesses")
@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("blocking", [False, True])
def test_deleted_entries_of_udts_are_removed_correctly(blocking, tmp_path):
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(repo_root), os.environ.get("PYTHONPATH")]))
    # The wrong kernel must not get into the user's cache
    env = dict(os.environ, PYTHONPATH=pythonpath, GRAPHBLAS_CACHE_PATH=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(blocking)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=600,
    )
    report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.returncode == 0, report
    lines = dict(line.split(": ", 1) for line in result.stdout.splitlines() if ": " in line)
    assert lines["package"] == str(repo_root / "graphblas" / "__init__.py"), report
    if lines["usable"] == "False":
        pytest.skip("The JIT does not work here")
    assert "done" in lines, report
    assert "wrong" not in lines, report
    assert "control changed" not in lines, report


_FORK_SCRIPT = """
import os, signal, sys, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)  # fork() of a process with threads
import numpy as np
import graphblas as gb
from graphblas import Vector
from graphblas.core.udt_deletes import jit_paused

v = Vector.from_coo([0, 1], np.zeros((2, 3)), size=3)
gb.ss.config["jit_c_control"] = sys.argv[1]
control = gb.ss.config["jit_c_control"]  # "run" if SuiteSparse was built without the JIT
paused = threading.Event()

def pause():
    with jit_paused():
        paused.set()
        time.sleep(0.5)

thread = threading.Thread(target=pause)
thread.start()
paused.wait()
pid = os.fork()
if pid == 0:
    signal.alarm(30)  # ends the child if it waits for the lock
    del v[0]
    ok = v.nvals == 1
    if control != "run":
        ok = ok and gb.ss.config["jit_c_control"] == control
    os._exit(0 if ok else 3)
_, status = os.waitpid(pid, 0)
thread.join()
print("child exit", os.waitstatus_to_exitcode(status))
"""


@skip_on_emscripten("no subprocesses")
@pytest.mark.skipif("not suitesparse or not hasattr(os, 'fork')")
@pytest.mark.parametrize("control", ["run", "load"])
def test_fork_while_the_jit_is_paused(control):
    """The child has neither the lock of the parent's thread nor its pause of the JIT."""
    if control == "load" and sys.platform == "linux":
        pytest.skip("With LLVM's OpenMP, SuiteSparse crashes when the child looks for a kernel")
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(repo_root), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _FORK_SCRIPT, control],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ, PYTHONPATH=pythonpath),
        timeout=120,
    )
    assert "child exit 0" in result.stdout, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

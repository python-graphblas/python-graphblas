import atexit
import contextlib
import functools
import itertools
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import graphblas as gb
from graphblas.core import _supports_udfs as supports_udfs

try:
    from numpy._core._multiarray_umath import _set_numpy_warn_if_no_mem_policy
except ImportError:  # pragma: no cover (it is private, so it may go away)
    _set_numpy_warn_if_no_mem_policy = None

# Under ``pytest -n`` (xdist), give each worker its own JIT cache, so workers
# compiling the same kernel at once do not write the same files. SuiteSparse
# reads ``GRAPHBLAS_CACHE_PATH`` when GraphBLAS initializes, and
# ``import graphblas`` does not initialize it, so setting it here is in time.
#
# The path depends only on the SuiteSparse version and the worker id, as in
# ``~/.SuiteSparse_xdist/GrB10.5.3/gw0``, so the cache persists across runs and
# later runs load most kernels instead of compiling them. The version keeps
# environments on different SuiteSparse versions apart, as it does in
# SuiteSparse's own default, ``~/.SuiteSparse/GrB10.5.3``. Two ``pytest -n``
# runs at once share these directories and can race on a kernel; a directory
# per run would avoid that but compile every kernel anew.
#
# The version is that of the library loaded, since SuiteSparse names its
# default cache by it. The ``GxB_IMPLEMENTATION_*`` constants of
# suitesparse_graphblas name the headers it was built against instead, and
# conda-forge can pair it with a later patch release of the library
# (python-suitesparse-graphblas 10.5.2.0 with graphblas 10.5.3). The library
# reports its version only once GraphBLAS is initialized, and this process
# must set the path before then, so a child process asks it. The child gets a
# throwaway cache, since GraphBLAS writes its JIT sources (about 3.5 MB) into
# the cache when it initializes, and workers sharing SuiteSparse's default
# would write the same files at once.
_LIBRARY_VERSION_SCRIPT = """
from suitesparse_graphblas import ffi, initialize, lib

initialize()
version = ffi.new("int32_t[3]")
lib.GxB_Global_Option_get_INT32(lib.GxB_LIBRARY_VERSION, version)
print(*version, sep=".")
"""
if (
    _xdist_worker := os.environ.get("PYTEST_XDIST_WORKER")
) and "GRAPHBLAS_CACHE_PATH" not in os.environ:
    _home = os.environ.get("HOME") or os.environ.get("LOCALAPPDATA") or str(Path.cwd())
    with tempfile.TemporaryDirectory() as _child_cache:
        _version = subprocess.run(
            [sys.executable, "-c", _LIBRARY_VERSION_SCRIPT],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            timeout=60,
            env={**os.environ, "GRAPHBLAS_CACHE_PATH": _child_cache},
        ).stdout.strip()
    os.environ["GRAPHBLAS_CACHE_PATH"] = str(
        Path(_home) / ".SuiteSparse_xdist" / f"GrB{_version}" / _xdist_worker
    )

# Matrix and Vector reprs come from pandas. With ``display.max_columns`` at 0
# (its default in a terminal), pandas fits a repr to the terminal width, which
# it reads from ``COLUMNS`` and not from ``display.width``. Tests that compare
# reprs expect 80 columns, the width pandas falls back to when ``COLUMNS`` is
# unset and pytest captures output, so drop a wide terminal's ``COLUMNS``.
# test_formatting.py also sets 80 itself; this covers any other test that
# renders a repr.
os.environ.pop("COLUMNS", None)


orig_binaryops = set()
orig_semirings = set()


def op_items(module):
    """Yield ``(name, value)`` for each name in an operator namespace such as ``gb.binary``.

    With the suitesparse backend, this includes the built-in operators in the ``ss``
    namespace, with names such as ``"ss.firsti"``. Operators that tests register in
    ``ss``, such as JIT operators, are left out. Resolve a name with :func:`getop`.
    """
    for key in dir(module):
        if key != "ss":
            yield key, getattr(module, key)
    if gb.backend == "suitesparse":
        from graphblas.core.operator.base import _SS_OPERATORS

        for key in sorted(vars(module.ss).keys() & _SS_OPERATORS):
            yield f"ss.{key}", getattr(module.ss, key)


def getop(module, name):
    """Get an operator by a name from :func:`op_items`, such as ``"ss.firsti"``."""
    return functools.reduce(getattr, name.split("."), module)


pypy = platform.python_implementation() == "PyPy"

# Pyodide (WebAssembly, wasm32) has no subprocesses and no threads, so tests that need them
# skip there (``skip_on_emscripten``), as do tests that hit a limit of wasm32 or a bug there.
# NumPy's default integer is int32 there, so a test that builds a NumPy array of integers
# for its values gives the array a dtype (Python ints make INT64 on every platform).
emscripten = sys.platform == "emscripten"


def skip_on_emscripten(reason):
    """Skip a test under Pyodide (WebAssembly); ``reason`` says why it cannot run there."""
    return pytest.mark.skipif(emscripten, reason=f"Pyodide (WebAssembly): {reason}")


def pytest_configure(config):
    # Under ``pytest -n`` (xdist), each worker runs ``pytest_configure``. The
    # workers must make the same random choices (backend, blocking, mapnumpy),
    # or they collect different tests and xdist aborts with "Different tests
    # were collected between gw0 and gw2". So the controller picks the seed and
    # passes it to the workers in ``GRAPHBLAS_TEST_SEED``. Set that variable to
    # reproduce a run: ``GRAPHBLAS_TEST_SEED=<n> pytest ...``.
    seed_str = os.environ.get("GRAPHBLAS_TEST_SEED")
    if seed_str is None:
        seed = int.from_bytes(os.urandom(8), "big")
        os.environ["GRAPHBLAS_TEST_SEED"] = str(seed)
    else:
        seed = int(seed_str)
    rng = np.random.default_rng(seed)
    randomly = config.getoption("--randomly", None)
    if randomly is None:  # pragma: no cover
        options_unavailable = True
        randomly = True
        config.addinivalue_line("markers", "slow: Skipped unless --runslow passed")
    else:
        options_unavailable = False
    backend = config.getoption("--backend", None)
    if backend is None:
        if randomly:
            backend = "suitesparse" if rng.random() < 0.5 else "suitesparse-vanilla"
        else:
            backend = "suitesparse"
    blocking = config.getoption("--blocking", None)
    if blocking is None:  # pragma: no branch
        blocking = rng.random() < 0.5 if randomly else True
    record = config.getoption("--record", False)
    if record is None:  # pragma: no branch
        record = rng.random() < 0.5 if randomly else False
    mapnumpy = config.getoption("--mapnumpy", None)
    if mapnumpy is None:
        mapnumpy = rng.random() < 0.5 if randomly else False
    runslow = config.getoption("--runslow", None)
    if runslow is None:
        runslow = options_unavailable
    config.runslow = runslow

    gb.config.set(autocompute=False, mapnumpy=mapnumpy)

    gb.init(backend, blocking=blocking)
    print(
        f"Running tests with {backend!r} backend, blocking={blocking}, "
        f"record={record}, mapnumpy={mapnumpy}, runslow={runslow}, seed={seed}"
    )
    if record:
        rec = gb.Recorder()
        rec.start()

        def save_records():
            with Path("record.txt").open("w") as f:  # pragma: no cover (???)
                f.write("\n".join(rec.data))

        # I'm sure there's a `pytest` way to do this...
        atexit.register(save_records)
    orig_semirings.update(
        key
        for key, val in op_items(gb.semiring)
        if isinstance(val, (gb.core.operator.Semiring, gb.core.operator.ParameterizedSemiring))
    )
    orig_binaryops.update(
        key
        for key, val in op_items(gb.binary)
        if isinstance(val, (gb.core.operator.BinaryOp, gb.core.operator.ParameterizedBinaryOp))
    )
    for mod in [gb.unary, gb.binary, gb.monoid, gb.semiring, gb.op]:
        for name in list(mod._delayed):
            getattr(mod, name)


def pytest_runtest_setup(item):
    if "slow" in item.keywords and not item.config.runslow:
        pytest.skip("need --runslow option to run")


@pytest.fixture(autouse=True)
def _reset_name_counters():
    """Reset automatic names for each test for easier comparison of record.txt."""
    gb.Matrix._name_counter = itertools.count()
    gb.Vector._name_counter = itertools.count()
    gb.Scalar._name_counter = itertools.count()


@pytest.fixture(autouse=True)
def _jit_c_control(request):
    """Run tests of UDTs with SuiteSparse's JIT on, and put its control back after each test.

    Building an operator for a UDT turns the JIT on for the rest of the process. The tests
    named for UDTs start with it on, so what they cover does not depend on which test ran
    first. Other tests would only compile C kernels that they do not need.
    """
    if gb.backend != "suitesparse" or "jit_c_control" not in gb.ss.config:
        yield
        return
    before = gb.ss.config["jit_c_control"]
    if "udt" in request.node.name or "subarray" in request.node.name:
        from graphblas.core.ss.jit_config import _enable_jit_for_udt

        # This does nothing where the JIT does not work, or where the user chose a control.
        _enable_jit_for_udt()
    yield
    if gb.ss.config["jit_c_control"] != before:
        gb.ss.config["jit_c_control"] = before


@pytest.fixture(autouse=True)
def _stop_a_leaked_recorder():
    """Fail a test that leaves a Recorder running, and stop that Recorder.

    A running Recorder records every later call, and the fast paths for element
    access are off while one runs, so every test after a leak would test the
    full path.
    """
    from graphblas.core import base

    def running():
        return base._recorder.get(base._prev_recorder)

    before = running()  # the session's own Recorder under --record, else None
    yield
    rec = running()
    if rec is not None and rec is not before:  # pragma: no cover (only on failure)
        while rec is not None and rec is not before:
            rec.stop()
            if running() is rec:
                break
            rec = running()
        pytest.fail("The test left a Recorder running; stop it, or use `with Recorder():`")


@pytest.fixture(scope="session", autouse=True)
def _warn_if_no_memory_handler():
    """Fail a test that frees an array that owns its data but has no memory handler.

    NumPy frees such data with libc ``free``, which is right only if libc's
    ``malloc`` made it; GraphBLAS's allocator is NumPy's. NumPy warns about
    this only when asked, and ``filterwarnings = error`` makes the warning fail
    the test. suitesparse-graphblas before 10.5.1.1 (which lacks
    ``can_unclaim_buffer``) exports arrays with no handler, so it would fail
    every export.
    """
    try:
        from suitesparse_graphblas import utils
    except ImportError:  # pragma: no cover (import)
        utils = None  # a backend that does not need it
    if _set_numpy_warn_if_no_mem_policy is None or not hasattr(utils, "can_unclaim_buffer"):
        yield
        return
    prev = _set_numpy_warn_if_no_mem_policy(True)
    yield
    _set_numpy_warn_if_no_mem_policy(prev)


@pytest.fixture(scope="session", autouse=True)
def ic():  # pragma: no cover (debug)
    """Make `ic` available everywhere during testing for easier debugging."""
    try:
        import icecream
    except ImportError:
        return
    icecream.install()
    # icecream.ic.disable()  # This disables icecream; do ic.enable() to re-enable
    return icecream.ic


@contextlib.contextmanager
def burble():  # pragma: no cover (debug)
    """Show the burble diagnostics within a context."""
    if gb.backend != "suitesparse":
        yield
        return
    prev = gb.ss.config["burble"]
    gb.ss.config["burble"] = True
    try:
        yield
    finally:
        gb.ss.config["burble"] = prev


@pytest.fixture(scope="session")
def burble_all():  # pragma: no cover (debug)
    """Show the burble diagnostics for the entire test."""
    with burble():
        yield burble


def autocompute(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        with gb.config.set(autocompute=True):
            return func(*args, **kwargs)

    return inner


def compute(x):
    return x


def skip_without_jit(reason):
    """Skip a test the SuiteSparse JIT cannot run here, or fail it where it must run.

    CI's pytest_jit job sets GRAPHBLAS_REQUIRE_JIT, so a setup there that stops
    compiling turns the job red instead of skipping the JIT tests and losing their
    coverage.
    """
    __tracebackhide__ = True  # report the skip at the test's line, not this one
    if os.environ.get("GRAPHBLAS_REQUIRE_JIT"):
        pytest.fail(f"GRAPHBLAS_REQUIRE_JIT is set, but {reason}", pytrace=False)
    pytest.skip(reason)


def shouldhave(module, opname):
    """Whether an "operator" module should have the given operator."""
    return supports_udfs or hasattr(module, opname)


def dprint(*args, **kwargs):  # pragma: no cover (debug)
    """Print to stderr for debugging purposes."""
    kwargs["file"] = sys.stderr
    kwargs["flush"] = True
    print(*args, **kwargs)

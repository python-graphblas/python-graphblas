import os as _os
import sys as _sys
from importlib.util import find_spec as _find_spec
from pathlib import Path as _Path


def _keep_numba_off_a_second_openmp(config, environ, package_dir):
    """Put numba's "omp" threading layer last if suitesparse-graphblas brings its own libomp.

    A macOS wheel of suitesparse-graphblas bundles libomp, which loads with GraphBLAS. If
    numba's "omp" layer then finds another libomp (one beside a conda Python, say), the second
    OpenMP runtime aborts the process ("OMP: Error #15") at the first parallel numba function:
    ours (``ss.compactify``, ``ss.scan``, ``ss.export("coor")``) or the user's. numba picks one
    layer for the whole process, so with the wheel's libomp loaded, "omp" can only abort or
    fail to load, and it goes last; numba then uses "tbb" or "workqueue", as it does when it
    finds no libomp. Runs where graphblas first imports numba, right after GraphBLAS loads. A
    layer or priority set in the environment is left alone. Returns whether the priority
    changed.
    """
    if "NUMBA_THREADING_LAYER" in environ or "NUMBA_THREADING_LAYER_PRIORITY" in environ:
        return False
    if config.THREADING_LAYER != "default" or package_dir is None:
        return False
    priority = list(config.THREADING_LAYER_PRIORITY)
    if "omp" not in priority or "workqueue" not in priority:
        return False
    if priority.index("omp") > priority.index("workqueue"):
        return False  # already after the layer that always loads
    try:
        bundled = [path.name for path in (_Path(package_dir) / ".dylibs").iterdir()]  # delocate's
    except OSError:
        return False
    if not any(name.startswith(("libomp", "libiomp")) for name in bundled):
        return False
    config.THREADING_LAYER_PRIORITY = [name for name in priority if name != "omp"] + ["omp"]
    return True


def _suitesparse_graphblas_dir():
    """The folder of the suitesparse_graphblas package, without importing it; None if absent."""
    if (module := _sys.modules.get("suitesparse_graphblas")) is not None:
        return _Path(module.__file__).parent
    spec = _find_spec("suitesparse_graphblas")
    if spec is None or not spec.submodule_search_locations:
        return None
    return _Path(next(iter(spec.submodule_search_locations)))


try:
    import numba
except ImportError:
    _has_numba = _supports_udfs = False
else:
    _has_numba = _supports_udfs = True
    _keep_numba_off_a_second_openmp(numba.config, _os.environ, _suitesparse_graphblas_dir())
    del numba


def __getattr__(name):
    if name in {"ffi", "lib", "NULL"}:
        from .. import _autoinit

        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

import os
import sys
import sysconfig

from setuptools import Extension, setup

# The C accelerator, which makes small calls faster (see graphblas/core/accelerate.py), is optional:
# if it does not compile, setuptools warns and goes on. PYTHON_GRAPHBLAS_PURE=1 leaves it out, which
# gives a wheel for every platform, and with PYTHON_GRAPHBLAS_PURE=0 the build fails without it.
#
# It uses only the limited API, so what is built with any Python works with 3.12 and later. It needs
# the GIL.
choice = os.environ.get("PYTHON_GRAPHBLAS_PURE") or None
can_build = (
    sys.implementation.name == "cpython"
    and not sysconfig.get_config_var("Py_GIL_DISABLED")
    and "emscripten" not in sysconfig.get_platform()
)
ext_modules = []
options = {}
if choice == "0" and not can_build:
    sys.exit("PYTHON_GRAPHBLAS_PURE=0 requires the C accelerator, which needs CPython with the GIL")
if choice in {None, "0"} and can_build:
    ext_modules.append(
        Extension(
            "graphblas.core._accel",
            ["graphblas/core/_accel.c"],
            optional=choice is None,
            py_limited_api=True,
        )
    )
    options["bdist_wheel"] = {"py_limited_api": "cp312"}

setup(ext_modules=ext_modules, options=options)

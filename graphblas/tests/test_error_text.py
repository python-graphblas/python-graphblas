import os
import subprocess
import sys
from pathlib import Path

import pytest

import graphblas as gb
from graphblas import Matrix
from graphblas.core import ffi, lib
from graphblas.exceptions import DimensionMismatch

from .conftest import skip_on_emscripten


def error_text(A):
    text = ffi.new("char**")
    assert lib.GrB_Matrix_error(text, A.gb_obj[0]) == lib.GrB_SUCCESS
    return ffi.string(text[0]).decode()


def test_a_matrix_does_not_keep_the_text_of_an_error():
    # SuiteSparse:GraphBLAS can free the text twice if the Matrix keeps it; see the last test
    A = Matrix(float, 1000, 1000)
    A[5, 7] = 1  # still pending when the calls fail
    with pytest.raises(DimensionMismatch, match="output is 1000-by-1000"):
        A << Matrix(float, 4, 4).apply(gb.unary.abs)
    assert error_text(A) == ""
    with pytest.raises(DimensionMismatch, match="output is 1000-by-1000"):
        A(gb.binary.plus) << Matrix(float, 4, 4).T
    assert error_text(A) == ""
    assert A.isequal(Matrix.from_coo([5], [7], [1.0], nrows=1000, ncols=1000), check_dtype=True)


def test_each_error_has_its_own_text():
    A = Matrix(float, 1000, 1000)
    B = Matrix(float, 2000, 2000)
    texts = []
    for C in [A, B, A]:
        with pytest.raises(DimensionMismatch) as exc:
            C << Matrix(float, 4, 4).apply(gb.unary.abs)
        texts.append(str(exc.value))
    assert "output is 1000-by-1000" in texts[0]
    assert "output is 2000-by-2000" in texts[1]
    assert texts[2] == texts[0]


_ERROR_THEN_DOT_PRODUCT = """
import sys

import graphblas as gb

gb.init(sys.argv[1])

from graphblas import Matrix, Vector

print("package: " + gb.__file__)
v = Vector.from_scalar(1.0, 1000)
D = Matrix.from_scalar(1.0, 1000, 1000)
functions = [
    lambda A: A.mxv(v).new(),
    lambda A: A.reduce_rowwise().new(),
    lambda A: D.mxm(A.T).new(),
]
for f in functions:
    for has_an_entry in [False, True]:
        for update in [False, True]:
            for _ in range(10):
                A = Matrix(float, 1000, 1000)
                if has_an_entry:
                    A[5, 7] = 1
                try:
                    A << Matrix(float, 4, 4).apply(gb.unary.abs)
                except gb.exceptions.DimensionMismatch:
                    pass
                else:
                    raise AssertionError("The sizes do not match")
                f(A)
                if update:
                    A[1, 1] = 2
                del A
print("done: yes")
"""


@skip_on_emscripten("no subprocesses")
def test_dot_product_with_a_hypersparse_matrix_after_an_error():
    # Regression: the process aborted with "pointer being freed was not allocated". It runs in a
    # process of its own, so that an abort fails this test and does not end the whole run.
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    result = subprocess.run(
        [sys.executable, "-c", _ERROR_THEN_DOT_PRODUCT, gb.backend],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.returncode == 0, report
    lines = dict(line.split(": ", 1) for line in result.stdout.splitlines() if ": " in line)
    assert lines.get("package") == str(repo_root / "graphblas" / "__init__.py"), report
    assert lines.get("done") == "yes", report

import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, binary
from graphblas.core.mask import Mask


@pytest.mark.parametrize("as_matrix", [False, True])
def test_mask_new(as_matrix):
    for dtype, mask_dtype in itertools.product([None, bool, int], [bool, int]):
        v1 = Vector(mask_dtype, size=10)
        v1[3:6] = 0
        v1[:3] = 10
        v2 = Vector(mask_dtype, size=10)
        v2[1::3] = 0
        v2[::3] = 10
        if as_matrix:
            v1 = v1._as_matrix()
            v2 = v2._as_matrix()
        name = "howdy"
        masks = [v1.S, v1.V, ~v1.S, ~v1.V, v2.S, v2.V, ~v2.S, ~v2.V]
        for m1, m2 in itertools.product(masks, masks):
            expected = Vector(bool if dtype is None else dtype, size=10)
            if as_matrix:
                expected = expected._as_matrix()
            expected[...] << True
            expected = expected.dup(mask=m1).dup(mask=m2)
            result = m1.new(dtype, mask=m2, name=name)
            assert result.name == name
            assert result.isequal(expected, check_dtype=True)
            # Complemented
            expected(~expected.S, replace=True) << True
            result = m1.new(dtype, mask=m2, complement=True, name=name)
            assert result.name == name
            assert result.isequal(expected, check_dtype=True)
        # w/o second mask
        for m in masks:
            expected.clear()
            expected[...] << True
            expected = expected.dup(mask=m)
            result = m.new(dtype, name=name)
            assert result.name == name
            assert result.isequal(expected, check_dtype=True)
            # Complemented
            expected(~expected.S, replace=True) << True
            result = m.new(dtype, complement=True, name=name)
            assert result.name == name
            assert result.isequal(expected, check_dtype=True)
        with pytest.raises(TypeError, match="Invalid mask"):
            m.new(mask=object())
        if v1.dtype == bool:
            m.new(mask=v1)  # now okay
        else:
            with pytest.raises(TypeError, match="Mask must be"):
                m.new(mask=v1)


@pytest.mark.parametrize("as_matrix", [False, True])
def test_mask_or(as_matrix):
    for mask_dtype in [bool, int]:
        v1 = Vector(mask_dtype, size=10)
        v1[3:6] = 0
        v1[:3] = 10
        v2 = Vector(mask_dtype, size=10)
        v2[1::3] = 0
        v2[::3] = 10
        if as_matrix:
            v1 = v1._as_matrix()
            v2 = v2._as_matrix()
        masks = [v1.S, v1.V, ~v1.S, ~v1.V, v2.S, v2.V, ~v2.S, ~v2.V]
        for m1, m2 in itertools.product(masks, masks):
            expected = Vector(bool, size=10)
            if as_matrix:
                expected = expected._as_matrix()
            expected(m1) << True
            expected(m2) << True
            result = (m1 | m2).new()
            assert result.isequal(expected, check_dtype=True)
        with pytest.raises(TypeError, match="Invalid mask"):
            m1 | object()
        with pytest.raises(TypeError, match="Invalid mask"):
            object() | m1
        if v1.dtype == bool:
            assert isinstance(m1 | v1, Mask)
            assert isinstance(v1 | m1, Mask)
        else:
            with pytest.raises(TypeError, match="Mask must be"):
                m1 | v1
            with pytest.raises(TypeError, match="Mask must be"):
                v1 | m1


@pytest.mark.parametrize("as_matrix", [False, True])
def test_mask_and(as_matrix):
    for mask_dtype in [bool, int]:
        v1 = Vector(mask_dtype, size=10)
        v1[3:6] = 0
        v1[:3] = 10
        v2 = Vector(mask_dtype, size=10)
        v2[1::3] = 0
        v2[::3] = 10
        if as_matrix:
            v1 = v1._as_matrix()
            v2 = v2._as_matrix()
        masks = [v1.S, v1.V, ~v1.S, ~v1.V, v2.S, v2.V, ~v2.S, ~v2.V]
        for m1, m2 in itertools.product(masks, masks):
            expected = Vector(bool, size=10)
            if as_matrix:
                expected = expected._as_matrix()
            expected[...] << True
            expected = expected.dup(mask=m1).dup(mask=m2)
            result = (m1 & m2).new()
            assert result.isequal(expected, check_dtype=True)
        with pytest.raises(TypeError, match="Invalid mask"):
            m1 & object()
        with pytest.raises(TypeError, match="Invalid mask"):
            object() & m1
        if v1.dtype == bool:
            assert isinstance(m1 & v1, Mask)
            assert isinstance(v1 & m1, Mask)
        else:
            with pytest.raises(TypeError, match="Mask must be"):
                m1 & v1
            with pytest.raises(TypeError, match="Mask must be"):
                v1 & m1


# Run in a subprocess: SuiteSparse:GraphBLAS 10.5.3 segfaults on C<M> += A with a
# full M (assign method 08n) once a row of M has more than 32 times the entries of
# A's, so a regression crashes the process instead of failing the test.
_FULL_MASK_ACCUM_PROBE = """
import sys

import numpy as np

import graphblas as gb

gb.init(sys.argv[1], blocking=sys.argv[2] == "blocking")
from graphblas import Matrix, Vector, binary, unary

print("package: " + gb.__file__)
# More than 32 positions per row against one entry per row of A, and few enough
# entries (2 of 100) that GraphBLAS keeps C sparse, not bitmap
n = 100


def every_position_pending():
    M = Matrix(bool, 1, n)
    for j in range(n):
        M[0, j] = True  # a pending tuple until a wait, which makes M full
    return M


M = Matrix.from_dense(np.ones((1, n), bool))
m = Vector.from_dense(np.ones(n, bool))
A = Matrix.from_coo([0], [n - 1], [2], nrows=1, ncols=n)
Acol = Matrix.from_coo([n - 1], [0], [2], nrows=n, ncols=1)
B = Matrix.from_coo([0], [n - 1], [2], nrows=n, ncols=n)
u = Vector.from_coo([n - 1], [2], size=n)
matrix_cases = {
    "C(M.S, plus) << A": lambda C: C(M.S, binary.plus).update(A),
    "M from_coo": lambda C: C(
        Matrix.from_coo([0] * n, range(n), True, nrows=1, ncols=n).S, binary.plus
    ).update(A),
    "M pending": lambda C: C(every_position_pending().S, binary.plus).update(A),
    "apply": lambda C: C(M.S, binary.plus).update(A.apply(unary.ainv)),
    "ewise_add": lambda C: C(M.S, binary.plus).update(A.ewise_add(A)),
    "transpose": lambda C: C(M.S, binary.plus).update(Acol.T),
    "extract": lambda C: C(M.S, binary.plus).update(B[[0], :]),
    "subassign": lambda C: C[:, :](M.S, binary.plus).update(A),
    "row assign, Vector mask": lambda C: C(m.S, binary.plus)[0, :].update(u),
    "row subassign": lambda C: C[0, :](m.S, binary.plus).update(u),
}
vector_cases = {
    "w(m.S, plus) << u": lambda w: w(m.S, binary.plus).update(u),
    "apply": lambda w: w(m.S, binary.plus).update(u.apply(unary.ainv)),
    "row extract": lambda w: w(m.S, binary.plus).update(B[0, :]),
}
unmasked = {
    "C(M.S, plus) << A": lambda C: C(binary.plus).update(A),
    "M from_coo": lambda C: C(binary.plus).update(A),
    "M pending": lambda C: C(binary.plus).update(A),
    "apply": lambda C: C(binary.plus).update(A.apply(unary.ainv)),
    "ewise_add": lambda C: C(binary.plus).update(A.ewise_add(A)),
    "transpose": lambda C: C(binary.plus).update(Acol.T),
    "extract": lambda C: C(binary.plus).update(B[[0], :]),
    "subassign": lambda C: C(binary.plus).update(A),
    "row assign, Vector mask": lambda C: C(binary.plus)[0, :].update(u),
    "row subassign": lambda C: C(binary.plus)[0, :].update(u),
}
vector_unmasked = {
    "w(m.S, plus) << u": lambda w: w(binary.plus).update(u),
    "apply": lambda w: w(binary.plus).update(u.apply(unary.ainv)),
    "row extract": lambda w: w(binary.plus).update(B[0, :]),
}
for name, update in matrix_cases.items():
    C = Matrix.from_coo([0, 0], [0, n - 1], [1, 1], nrows=1, ncols=n)
    expected = C.dup()
    unmasked[name](expected)
    update(C)
    assert C.isequal(expected), name
    print("ok: " + name)
for name, update in vector_cases.items():
    w = Vector.from_coo([0, n - 1], [1, 1], size=n)
    expected = w.dup()
    vector_unmasked[name](expected)
    update(w)
    assert w.isequal(expected), name
    print("ok: Vector " + name)
C = Matrix.from_coo([0, 0], [0, n - 1], [1, 1], nrows=1, ncols=n)
C(M.S, binary.plus) << A
assert C.isequal(Matrix.from_coo([0, 0], [0, n - 1], [1, 3], nrows=1, ncols=n))
print("done")
"""


@pytest.mark.parametrize("blocking", ["blocking", "nonblocking"])
def test_full_structural_mask_with_accum(blocking):
    # A structural mask with a value at every position selects every position, so
    # C(M.S, accum) << expr is C(accum) << expr, for every kind of update.
    repo_root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(repo_root), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _FULL_MASK_ACCUM_PROBE, gb.backend, blocking],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ, PYTHONPATH=pythonpath, PYTHONUNBUFFERED="1"),
        timeout=120,
    )
    report = f"returncode: {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.returncode == 0, report
    lines = dict(line.split(": ", 1) for line in result.stdout.splitlines() if ": " in line)
    assert lines.get("package") == str(repo_root / "graphblas" / "__init__.py"), report
    assert result.stdout.splitlines()[-1] == "done", report


def test_full_mask_with_accum_keeps_mask_kinds():
    # Only a structural, uncomplemented mask that stores every position is the same
    # as no mask. These keep their meaning; none of them reaches the crash above.
    n = 8
    C = Matrix.from_coo([0, 0], [0, n - 1], [1, 1], nrows=1, ncols=n)
    A = Matrix.from_coo([0, 0], [0, n - 1], [2, 2], nrows=1, ncols=n)
    full = Matrix.from_dense(np.ones((1, n), bool))
    # Complemented: ~M.S selects no position, so C is unchanged
    D = C.dup()
    D(~full.S, binary.plus) << A
    assert D.isequal(C)
    # Valued: a False value at a stored position masks that position out
    values = np.ones((1, n), bool)
    values[0, n - 1] = False
    valued = Matrix.from_dense(values)
    D = C.dup()
    D(valued.V, binary.plus) << A
    assert D.isequal(Matrix.from_coo([0, 0], [0, n - 1], [3, 1], nrows=1, ncols=n))
    D = C.dup()
    D(~valued.V, binary.plus) << A
    assert D.isequal(Matrix.from_coo([0, 0], [0, n - 1], [1, 3], nrows=1, ncols=n))
    # Structural but one position short: that position keeps its value
    short = Matrix.from_coo([0] * (n - 1), range(n - 1), True, nrows=1, ncols=n)
    D = C.dup()
    D(short.S, binary.plus) << A
    assert D.isequal(Matrix.from_coo([0, 0], [0, n - 1], [3, 1], nrows=1, ncols=n))
    # A 2-row structural mask that stores only its first row (n of 2n positions)
    first_row = Matrix.from_coo([0] * n, range(n), True, nrows=2, ncols=n)
    C2 = Matrix.from_coo([0, 1], [0, 0], [1, 1], nrows=2, ncols=n)
    C2(first_row.S, binary.plus) << Matrix.from_coo([0, 1], [0, 0], [2, 2], nrows=2, ncols=n)
    assert C2.isequal(Matrix.from_coo([0, 1], [0, 0], [3, 1], nrows=2, ncols=n))
    # Replace with a full structural mask removes nothing
    D = C.dup()
    D(full.S, binary.plus, replace=True) << A
    assert D.isequal(Matrix.from_coo([0, 0], [0, n - 1], [3, 3], nrows=1, ncols=n))
    # Without an accumulator, C<M.S> = A with a full M is C = A
    D = C.dup()
    D(full.S) << Matrix.from_coo([0], [3], [5], nrows=1, ncols=n)
    assert D.isequal(Matrix.from_coo([0], [3], [5], nrows=1, ncols=n))

import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, binary, dtypes
from graphblas.core.mask import Mask
from graphblas.exceptions import DomainMismatch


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
# More than 32 positions per row against at most two entries per row of A, and few
# enough entries (2 of 100) that GraphBLAS keeps C sparse, not bitmap
n = 100


def every_position_pending():
    M = Matrix(bool, 1, n)
    for j in range(n):
        M[0, j] = True  # a pending tuple until a wait, which makes M full
    return M


def C_new():
    return Matrix.from_coo([0, 0], [0, n - 1], [1, 1], nrows=1, ncols=n)


def w_new():
    return Vector.from_coo([0, n - 1], [1, 1], size=n)


M = Matrix.from_dense(np.ones((1, n), bool))
m = Vector.from_dense(np.ones(n, bool))
# Full value masks that select all but column 5: bool, int and float. A value mask
# tests the bytes of a value, so NaN and -0.0 (column 7) select.
some = np.ones(n, bool)
some[5] = False
Mb = Matrix.from_dense(some[None, :])
Mi = Matrix.from_dense(np.where(some, 2, 0)[None, :])
floats = np.where(some, np.nan, 0.0)
floats[7] = -0.0
Mf = Matrix.from_dense(floats[None, :])
mb = Vector.from_dense(some)
A = Matrix.from_coo([0], [n - 1], [2], nrows=1, ncols=n)
A2 = Matrix.from_coo([0, 0], [5, n - 1], [2, 2], nrows=1, ncols=n)
A3 = Matrix.from_coo([0, 0, 0], [5, 7, n - 1], [2, 2, 2], nrows=1, ncols=n)
Acol = Matrix.from_coo([n - 1], [0], [2], nrows=n, ncols=1)
B = Matrix.from_coo([0], [n - 1], [2], nrows=n, ncols=n)
u = Vector.from_coo([n - 1], [2], size=n)
u2 = Vector.from_coo([5, n - 1], [2, 2], size=n)


def replaced(C, mask, T):
    # C(mask, plus, replace=True) << T without the masked accumulate
    E = C.dup(mask=mask)
    E(binary.plus) << T.dup(mask=mask)
    return E


plus = binary.plus
cases = {
    # Structural masks that store every position: the same as no mask
    "C(M.S, plus) << A": (C_new, lambda C: C(M.S, plus).update(A), lambda C: C(plus).update(A)),
    "M from_coo": (
        C_new,
        lambda C: C(
            Matrix.from_coo([0] * n, range(n), True, nrows=1, ncols=n).S, plus
        ).update(A),
        lambda C: C(plus).update(A),
    ),
    "M pending": (
        C_new,
        lambda C: C(every_position_pending().S, plus).update(A),
        lambda C: C(plus).update(A),
    ),
    "apply": (
        C_new,
        lambda C: C(M.S, plus).update(A.apply(unary.ainv)),
        lambda C: C(plus).update(A.apply(unary.ainv)),
    ),
    "ewise_add": (
        C_new,
        lambda C: C(M.S, plus).update(A.ewise_add(A)),
        lambda C: C(plus).update(A.ewise_add(A)),
    ),
    "transpose": (C_new, lambda C: C(M.S, plus).update(Acol.T), lambda C: C(plus).update(Acol.T)),
    "extract": (
        C_new,
        lambda C: C(M.S, plus).update(B[[0], :]),
        lambda C: C(plus).update(B[[0], :]),
    ),
    "subassign": (C_new, lambda C: C[:, :](M.S, plus).update(A), lambda C: C(plus).update(A)),
    "row assign, Vector mask": (
        C_new,
        lambda C: C(m.S, plus)[0, :].update(u),
        lambda C: C(plus)[0, :].update(u),
    ),
    "row subassign": (
        C_new,
        lambda C: C[0, :](m.S, plus).update(u),
        lambda C: C(plus)[0, :].update(u),
    ),
    "Vector w(m.S, plus) << u": (
        w_new,
        lambda w: w(m.S, plus).update(u),
        lambda w: w(plus).update(u),
    ),
    "Vector apply": (
        w_new,
        lambda w: w(m.S, plus).update(u.apply(unary.ainv)),
        lambda w: w(plus).update(u.apply(unary.ainv)),
    ),
    "Vector row extract": (
        w_new,
        lambda w: w(m.S, plus).update(B[0, :]),
        lambda w: w(plus).update(B[0, :]),
    ),
    # Replace into an empty C: GraphBLAS drops replace there, so this is 08n too
    "replace, empty C": (
        lambda: Matrix(int, 1, n),
        lambda C: C(M.S, plus, replace=True).update(A),
        lambda C: C(plus).update(A),
    ),
    "replace, empty C, subassign": (
        lambda: Matrix(int, 1, n),
        lambda C: C[:, :](M.S, plus, replace=True).update(A),
        lambda C: C(plus).update(A),
    ),
    "replace, empty Vector": (
        lambda: Vector(int, n),
        lambda w: w(m.S, plus, replace=True).update(u),
        lambda w: w(plus).update(u),
    ),
    # Value masks that store every position, all true: the same as no mask
    "C(M.V, plus) << A": (C_new, lambda C: C(M.V, plus).update(A), lambda C: C(plus).update(A)),
    "bool Matrix as the mask": (C_new, lambda C: C(M, plus).update(A), lambda C: C(plus).update(A)),
    "M.V pending": (
        C_new,
        lambda C: C(every_position_pending().V, plus).update(A),
        lambda C: C(plus).update(A),
    ),
    "Vector w(m.V, plus) << u": (
        w_new,
        lambda w: w(m.V, plus).update(u),
        lambda w: w(plus).update(u),
    ),
    # Value masks that store every position, one false: position 5 is masked out
    "bool value mask": (
        C_new,
        lambda C: C(Mb.V, plus).update(A2),
        lambda C: C(plus).update(A2.dup(mask=Mb.V)),
    ),
    "int value mask": (
        C_new,
        lambda C: C(Mi.V, plus).update(A2),
        lambda C: C(plus).update(A2.dup(mask=Mi.V)),
    ),
    "float value mask (NaN and -0.0 select)": (
        C_new,
        lambda C: C(Mf.V, plus).update(A3),
        lambda C: C(plus).update(A3.dup(mask=Mf.V)),
    ),
    "value mask, apply": (
        C_new,
        lambda C: C(Mb.V, plus).update(A2.apply(unary.ainv)),
        lambda C: C(plus).update(A2.apply(unary.ainv).new(mask=Mb.V)),
    ),
    "value mask, subassign": (
        C_new,
        lambda C: C[:, :](Mb.V, plus).update(A2),
        lambda C: C(plus).update(A2.dup(mask=Mb.V)),
    ),
    "value mask, replace": (
        C_new,
        lambda C: C(Mb.V, plus, replace=True).update(A2),
        lambda C: C.update(replaced(C, Mb.V, A2)),
    ),
    "value mask, replace, empty C": (
        lambda: Matrix(int, 1, n),
        lambda C: C(Mb.V, plus, replace=True).update(A2),
        lambda C: C(plus).update(A2.dup(mask=Mb.V)),
    ),
    "Vector value mask": (
        w_new,
        lambda w: w(mb.V, plus).update(u2),
        lambda w: w(plus).update(u2.dup(mask=mb.V)),
    ),
}
for name, (make, update, expected_update) in cases.items():
    C = make()
    expected = C.dup()
    expected_update(expected)
    update(C)
    assert C.isequal(expected), name
    print("ok: " + name)
C = C_new()
C(M.S, plus) << A
assert C.isequal(Matrix.from_coo([0, 0], [0, n - 1], [1, 3], nrows=1, ncols=n))
C = C_new()
C(Mb.V, plus) << A2
assert C.isequal(Matrix.from_coo([0, 0], [0, n - 1], [1, 3], nrows=1, ncols=n))
C = C_new()
C(Mf.V, plus) << A3
assert C.isequal(Matrix.from_coo([0, 0, 0], [0, 7, n - 1], [1, 2, 3], nrows=1, ncols=n))
print("done")
"""


@pytest.mark.parametrize("blocking", ["blocking", "nonblocking"])
def test_full_mask_with_accum(blocking):
    # A mask with a value at every position selects every position (structural) or
    # the positions whose value is true (valued), so C(mask, accum) << expr equals an
    # update that GraphBLAS can do without that mask.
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
    package = lines.get("package")
    assert package, report
    assert Path(package).samefile(repo_root / "graphblas" / "__init__.py"), report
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


@pytest.mark.skipif("gb.backend != 'suitesparse'")
@pytest.mark.parametrize("output_format", ["by_row", "by_col"])
@pytest.mark.parametrize("mask_format", ["by_row", "by_col"])
@pytest.mark.parametrize("mask_dtype", ["FP64", "FP32", "FC64"])
def test_full_value_mask_with_accum_reads_like_graphblas(
    monkeypatch, output_format, mask_format, mask_dtype
):
    # A full value mask turned into a structural one selects what GraphBLAS's value mask
    # would, in every orientation of the output and the mask. SuiteSparse 10.5.3 reads -0.0
    # in a non-iso mask by its bytes when the two share an orientation and as false otherwise.
    import graphblas.core.base

    n = 4  # small enough that GraphBLAS needs no workaround for the reference
    values = np.ones((2, n))
    values[0, 1] = -0.0
    values[1, 2] = 0.0
    values[1, 3] = np.nan
    M = Matrix.from_dense(values, dtype=mask_dtype)
    M.ss.config["format"] = mask_format
    A = Matrix.from_coo([0, 0, 1, 1], [1, 3, 2, 3], [5, 5, 5, 5], nrows=2, ncols=n)

    def update():
        C = Matrix.from_coo([0, 1], [0, 0], [1, 1], nrows=2, ncols=n)
        C.ss.config["format"] = output_format
        C(M.V, binary.plus) << A
        return C

    result = update()
    monkeypatch.setattr(graphblas.core.base, "_mask_for_accum", lambda mask, *args: mask)
    expected = update()
    assert result.isequal(expected)


@pytest.mark.skipif("gb.backend != 'suitesparse'")
@pytest.mark.parametrize("output_format", ["by_row", "by_col"])
@pytest.mark.parametrize("line", ["row", "column"])
@pytest.mark.parametrize("iso", [False, True])
@pytest.mark.parametrize("mask_dtype", ["FP64", "FC64"])
def test_full_vector_value_mask_row_assign_reads_like_graphblas(
    monkeypatch, output_format, line, iso, mask_dtype
):
    # A row or column assign reads its Vector mask along that row or column of the output,
    # so a -0.0 in a non-iso mask selects only when the line runs along the output's
    # orientation; an iso -0.0 mask selects either way. The workaround reads it the same way.
    import graphblas.core.base

    n = 4  # small enough that GraphBLAS needs no workaround for the reference
    if iso:
        m = Vector(mask_dtype, n)
        m[:] = -0.0
    else:
        m = Vector.from_coo(range(n), [1.0, -0.0, 0.0, np.nan], mask_dtype, size=n)
    u = Vector.from_coo(range(n), 5, size=n)

    def update():
        C = Matrix.from_coo([0, 1], [0, 0], [1, 1], nrows=n, ncols=n)
        C.ss.config["format"] = output_format
        if line == "row":
            C(m.V, binary.plus)[2, :] << u
        else:
            C(m.V, binary.plus)[:, 2] << u
        return C

    result = update()
    monkeypatch.setattr(graphblas.core.base, "_mask_for_accum", lambda mask, *args: mask)
    expected = update()
    assert result.isequal(expected)


def test_full_value_mask_with_accum():
    """A full value mask with an accumulator selects the positions whose value is true.

    The objects are too small for the crash in ``test_full_mask_with_accum``, so this runs in
    process, on both backends. A float mask counts NaN as true and 0.0 as false, for a Matrix
    and a Vector; a mask true at every position is the same as no mask, with or without
    replace; and a UDT mask raises the error it raises without an accumulator. How -0.0 reads
    depends on orientation; ``test_full_value_mask_with_accum_reads_like_graphblas`` checks it.
    """
    n = 8
    C = Matrix.from_coo([0, 0, 0], [0, 3, n - 1], [1, 1, 1], nrows=1, ncols=n)
    A = Matrix.from_coo([0, 0, 0], [3, 6, n - 1], [2, 2, 2], nrows=1, ncols=n)
    floats = np.ones(n)
    floats[3] = 0.0
    floats[6] = np.nan
    D = C.dup()
    D(Matrix.from_dense(floats[None, :]).V, binary.plus) << A
    expected = Matrix.from_coo([0, 0, 0, 0], [0, 3, 6, n - 1], [1, 1, 2, 3], nrows=1, ncols=n)
    assert D.isequal(expected)
    w = Vector.from_coo([0, 3, n - 1], [1, 1, 1], size=n)
    w(Vector.from_dense(floats).V, binary.plus) << Vector.from_coo([3, 6, n - 1], [2, 2, 2], size=n)
    assert w.isequal(Vector.from_coo([0, 3, 6, n - 1], [1, 1, 2, 3], size=n))
    everywhere = Matrix.from_dense(np.ones((1, n), bool))
    expected = C.dup()
    expected(binary.plus) << A
    for replace in [False, True]:
        D = C.dup()
        D(everywhere.V, binary.plus, replace=replace) << A
        assert D.isequal(expected)
    udt = dtypes.register_anonymous(np.dtype([("x", np.int32)]), "_FullValueMaskUDT")
    U = Matrix.from_dense(np.ones((1, n), udt.np_type), dtype=udt)
    with pytest.raises(DomainMismatch) as without_accum:
        C.dup()(U.V) << A
    with pytest.raises(DomainMismatch, match="cannot be typecast to boolean") as with_accum:
        C.dup()(U.V, binary.plus) << A
    assert str(with_accum.value) == str(without_accum.value)

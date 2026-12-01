"""graphblas.array_api: the semiring= extension of matmul, tensordot and vecdot, and einsum."""

import numpy as np
import pytest

import graphblas as gb
import graphblas.array_api as xp

from .test_array_api_elementwise import check_invariants, make

rng = np.random.default_rng(58)


def _rand(shape, fill, dtype=np.float64, density=0.5):
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        a = rng.random(shape) < 0.5
    elif dtype.kind in "iu":
        a = rng.integers(0, 9, shape)
    else:
        a = np.round(rng.normal(size=shape) * 4, 1)
    return np.where(rng.random(shape) < density, a, fill).astype(dtype)


def assert_close(x, expected, fill=None):
    expected = np.asarray(expected)
    check_invariants(x)
    assert x.dtype == expected.dtype, (x.dtype, expected.dtype)
    assert x.shape == expected.shape, (x.shape, expected.shape)
    if fill is not None and x.ndim:
        assert x.fill_value == fill or (np.isnan(fill) and np.isnan(x.fill_value))
    got = x.todense()
    if got.dtype.kind in "fc":
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
    else:
        np.testing.assert_array_equal(got, expected)


# name: (numpy reduction for the add monoid, numpy multiply, identity), for the oracles
SEMIRINGS = {
    "min_plus": (np.min, np.add, np.inf),
    "max_plus": (np.max, np.add, -np.inf),
    "min_max": (np.min, np.maximum, np.inf),
    "max_min": (np.max, np.minimum, -np.inf),
}


def semiring_einsum(subscripts, *arrays, reduce, mult):
    """The numpy oracle: each term's operands combined by ``mult``, then ``reduce`` over the
    summed indices (every index spelled out, so each operand broadcasts over all of them).
    """
    inputs, output = subscripts.replace(" ", "").split("->")
    terms = inputs.split(",")
    letters = sorted(set("".join(terms)))
    total = None
    for term, a in zip(terms, arrays, strict=True):
        a = np.asarray(a)
        perm = [term.index(c) for c in letters if c in term]
        a = np.transpose(a, perm)
        shape = [a.shape[sorted(term, key=letters.index).index(c)] if c in term else 1
                 for c in letters]  # fmt: skip
        a = a.reshape(shape)
        total = a if total is None else mult(total, a)
    with np.errstate(invalid="ignore"):
        summed = tuple(i for i, c in enumerate(letters) if c not in output)
        out = reduce(total, axis=summed) if summed else total
    kept = [c for c in letters if c in output]
    return np.transpose(out, [kept.index(c) for c in output])


@pytest.mark.parametrize("name", list(SEMIRINGS))
@pytest.mark.parametrize(
    "shapes",
    [((3, 4), (4, 5)), ((4,), (4, 5)), ((3, 4), (4,)), ((4,), (4,)), ((2, 1, 3, 4), (3, 4, 2))],
    ids=str,
)
def test_matmul_semirings(name, shapes):
    reduce, mult, e = SEMIRINGS[name]
    for dtype in [np.float64, np.float32]:
        a, b = _rand(shapes[0], e, dtype), _rand(shapes[1], e, dtype)
        x1, x2 = make(a, e, rng), make(b, e)
        a2 = a[None] if a.ndim == 1 else a
        b2 = b[:, None] if b.ndim == 1 else b
        expected = reduce(mult(a2[..., :, :, None], b2[..., None, :, :]), axis=-2)
        if a.ndim == 1:
            expected = expected[..., 0, :]
        if b.ndim == 1:
            expected = expected[..., 0]
        expected = np.asarray(expected, dtype)
        for sr in [name, gb.semiring.from_string(name)]:
            assert_close(xp.matmul(x1, x2, semiring=sr), expected, e)
            assert_close(xp.linalg.matmul(x1, x2, semiring=sr), expected, e)
        # Stored values equal to the fill do not change the answer
        assert_close(xp.matmul(make(a, e, rng), make(b, e, rng), semiring=name), expected, e)


def test_matmul_semiring_dtypes():
    a, b = _rand((3, 4), np.inf, np.float32), _rand((4, 2), np.inf)
    expected = np.min(a[:, :, None] + b[None], axis=1)
    R = xp.matmul(make(a, np.inf), make(b, np.inf), semiring="min_plus")
    assert_close(R, expected.astype(np.float64), np.inf)
    # A typed semiring keeps its type
    R = xp.matmul(make(a, np.inf), make(b, np.inf), semiring=gb.semiring.min_plus["FP32"])
    assert_close(R, expected.astype(np.float32), np.inf)
    # Bools: lor_land (the default), and plus_times is the same thing
    p, q = _rand((3, 4), False, bool), _rand((4, 5), False, bool)
    for sr in [None, "lor_land", "plus_times", gb.semiring.lor_land]:
        assert_close(xp.matmul(make(p, False), make(q, False), semiring=sr), p @ q, False)
    # land_lor's identity is True
    expected = np.all(p[:, :, None] | q[None], axis=1)
    R = xp.matmul(make(p, True), make(q, True), semiring="land_lor")
    assert_close(R, expected, True)
    # Numbers through a bool semiring: nonzero values are True
    f, g = _rand((3, 4), 0.0), _rand((4, 2), 0.0)
    R = xp.matmul(make(f, 0.0), make(g, 0.0), semiring="lor_land")
    assert_close(R, (f != 0).astype(int) @ (g != 0).astype(int) > 0, False)
    # Unsigned max_times and plus_min: 0 annihilates times and min there
    u, v = _rand((3, 4), 0, np.uint8), _rand((4, 5), 0, np.uint8)
    expected = np.max(u[:, :, None] * v[None], axis=1)
    assert_close(xp.matmul(make(u, 0), make(v, 0), semiring="max_times"), expected, 0)
    expected = np.sum(np.minimum(u[:, :, None], v[None]), axis=1, dtype=np.uint8)
    assert_close(xp.matmul(make(u, 0), make(v, 0), semiring="plus_min"), expected, 0)
    # An explicit plus_times is the default, nonzero fills included
    for fa, fb in [(0, 0), (1, 0), (2, 3)]:
        a, b = _rand((3, 4), fa), _rand((4, 2), fb)
        assert_close(xp.matmul(make(a, fa), make(b, fb), semiring="plus_times"), a @ b)
    # Integer plus_times (any fill 0)
    i, j = _rand((3, 4), 0, np.int16), _rand((4, 2), 0, np.int16)
    assert_close(xp.matmul(make(i, 0), make(j, 0), semiring="plus_times"), i @ j, 0)


def test_contraction_skips_structurally():
    # Just as plus_times skips 0 * inf at an unstored zero, min_plus skips -inf + inf at an
    # unstored inf, so no NaN
    a = make(np.array([[-np.inf, np.inf]]), np.inf)
    b = make(np.array([[np.inf], [-np.inf]]), np.inf)
    assert a.nnz == b.nnz == 1
    assert_close(xp.matmul(a, b, semiring="min_plus"), [[np.inf]], np.inf)
    # numpy: inf + -inf is NaN
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.min(a.todense()[:, :, None] + b.todense()[None], axis=1)).all()


@pytest.mark.parametrize(
    ("xshape", "yshape", "axes"),
    [
        ((3, 4, 5), (5, 6), 1),
        ((3, 4, 5), (4, 5, 2), 2),
        ((3, 4, 5), (5, 6, 3), ([0, 2], [2, 0])),
        ((3, 4), (2, 5), 0),
        ((4,), (4,), 1),
    ],
    ids=str,
)
def test_tensordot_semirings(xshape, yshape, axes):
    for name, (reduce, mult, e) in SEMIRINGS.items():
        a, b = _rand(xshape, e), _rand(yshape, e)
        if isinstance(axes, int):
            a_axes, b_axes = list(range(len(xshape) - axes, len(xshape))), list(range(axes))
        else:
            a_axes, b_axes = axes
        la = "abcde"[: len(xshape)]
        lb = list("vwxyz"[: len(yshape)])
        for i, j in zip(a_axes, b_axes, strict=True):
            lb[j] = la[i]
        lb = "".join(lb)
        out = "".join(c for c in la if c not in lb) + "".join(c for c in lb if c not in la)
        subs = f"{la},{lb}->{out}"
        expected = semiring_einsum(subs, a, b, reduce=reduce, mult=mult)
        R = xp.tensordot(make(a, e), make(b, e, rng), axes=axes, semiring=name)
        assert_close(R, expected, e)
        assert_close(xp.linalg.tensordot(make(a, e), make(b, e), axes=axes, semiring=name),
                     expected, e)  # fmt: skip


@pytest.mark.parametrize(
    ("xshape", "yshape", "axis"),
    [((3, 4), (3, 4), -1), ((3, 4), (4,), -1), ((2, 3, 4), (3, 4), -2), ((3, 1, 4), (5, 4), -1)],
    ids=str,
)
def test_vecdot_semirings(xshape, yshape, axis):
    for name, (reduce, mult, e) in SEMIRINGS.items():
        a, b = _rand(xshape, e), _rand(yshape, e)
        a_b, b_b = np.broadcast_arrays(a, b)
        expected = reduce(mult(a_b, b_b), axis=axis)
        for func in [xp.vecdot, xp.linalg.vecdot]:
            R = func(make(a, e, rng), make(b, e), axis=axis, semiring=name)
            assert_close(R, expected, e)
    # lor_land of bools is the default's any(x1 & x2)
    p, q = _rand((3, 4), False, bool), _rand((3, 4), False, bool)
    assert_close(xp.vecdot(make(p, False), make(q, False), semiring="lor_land"),
                 np.any(p & q, axis=-1), False)  # fmt: skip


EINSUMS = [
    ("ij,jk->ik", [(3, 4), (4, 5)]),
    ("ik,jk->ij", [(3, 4), (5, 4)]),
    ("ij,jk,kl->il", [(3, 4), (4, 5), (5, 2)]),
    ("ijk,jr,kr->ir", [(3, 4, 5), (4, 2), (5, 2)]),
    ("ij,ij->i", [(3, 4), (3, 4)]),
    ("i,j->ij", [(3,), (4,)]),
    ("bij,bjk->bik", [(2, 3, 4), (2, 4, 5)]),
    ("ij->ji", [(3, 4)]),
    ("ij->i", [(3, 4)]),
    ("ijk->", [(2, 3, 4)]),
    ("ij,jk", [(3, 4), (4, 5)]),
    ("ij,j->i", [(3, 4), (4,)]),
]


@pytest.mark.parametrize(("subscripts", "shapes"), EINSUMS, ids=[s for s, _ in EINSUMS])
def test_einsum(subscripts, shapes):
    # The default: numpy's einsum, zero fills structural, other fills densely through numpy
    for dtype in [np.float64, np.int64, np.bool_, np.complex128]:
        for fills in [(0,) * len(shapes), (1,) + (0,) * (len(shapes) - 1)]:
            if np.dtype(dtype).kind == "b" and any(fills):
                fills = (True,) * len(shapes)
            arrays = [_rand(s, f, dtype) for s, f in zip(shapes, fills, strict=True)]
            expected = np.einsum(subscripts, *arrays)
            R = xp.einsum(subscripts, *[make(a, f) for a, f in zip(arrays, fills, strict=True)])
            assert_close(R, expected)
    # Semirings
    full = subscripts if "->" in subscripts else subscripts + "->ik"
    for name, (reduce, mult, e) in SEMIRINGS.items():
        arrays = [_rand(s, e) for s in shapes]
        expected = semiring_einsum(full, *arrays, reduce=reduce, mult=mult)
        R = xp.einsum(subscripts, *[make(a, e, rng) for a in arrays], semiring=name)
        assert_close(R, np.asarray(expected), e)


def test_einsum_operands_and_errors():
    a = _rand((3, 4), 0.0)
    x = make(a, 0.0)
    # numpy operands, empty operands and sizes
    assert_close(xp.einsum("ij,kj->ik", a, x), a @ a.T)
    assert_close(xp.einsum("ij,jk->ik", x, xp.zeros((4, 2))), np.zeros((3, 2)))
    assert_close(xp.einsum("ij,jk->ik", xp.zeros((3, 0)), xp.zeros((0, 2))), np.zeros((3, 2)))
    R = xp.einsum("ij,jk->ik", xp.full((3, 0), np.inf), xp.full((0, 2), np.inf),
                  semiring="min_plus")  # fmt: skip
    assert_close(R, np.full((3, 2), np.inf), np.inf)
    # A 0-d operand
    assert_close(xp.einsum(",ij->ij", xp.asarray(2.0), x), 2 * a)
    assert_close(xp.einsum(",ij->ij", xp.asarray(0.0), x), 0 * a)
    with pytest.raises(TypeError, match="subscripts"):
        xp.einsum(x, x)
    with pytest.raises(ValueError, match="at least one"):
        xp.einsum("ij")
    with pytest.raises(TypeError, match="Arrays"):
        xp.einsum("ij->ij", [[1.0]])
    with pytest.raises(ValueError, match="fill is inf"):
        xp.einsum("ij,jk->ik", x, x.T, semiring="min_plus")
    with pytest.raises(ValueError, match="operand 1"):
        xp.einsum("ij,jk->ik", xp.full((3, 4), np.inf), x.T, semiring="min_plus")
    # One operand only sums: the identity is all its fill needs
    b = _rand((3, 4), -np.inf)
    R = xp.einsum("ij->i", make(b, -np.inf), semiring="max_times")
    assert_close(R, np.max(b, axis=1), -np.inf)
    with gb.config.set(array_api_densify_limit=5), pytest.raises(xp.DensifyError):
        xp.einsum("ij,jk->ik", make(a, 1.0), x.T)


# numpy's subscript rules: "...", repeated indices, size-1 broadcasting, implicit output
NUMPY_EINSUMS = [
    ("...j,...j->...", [(2, 1, 4), (3, 4)]),
    ("...j,...j", [(2, 1, 4), (3, 4)]),
    ("ij...,jk...->ik...", [(2, 3, 5), (3, 4, 1)]),
    ("ij...,jk...->...ik", [(2, 3, 5), (3, 4, 1)]),
    ("...ij,...jk", [(2, 3), (7, 3, 4)]),
    ("...a,...a", [(2, 3), (1, 3)]),
    ("ij->ji...", [(2, 3)]),
    ("...", [(3,)]),
    ("...,...", [(), (3,)]),
    ("ii", [(3, 3)]),
    ("ii->i", [(3, 3)]),
    ("iij->ij", [(3, 3, 2)]),
    ("iji->ij", [(3, 2, 3)]),
    ("iii->i", [(3, 3, 3)]),
    ("ijji", [(2, 3, 3, 2)]),
    ("ii...->...i", [(3, 3, 2)]),
    ("ij,jj->i", [(2, 3), (3, 3)]),
    ("ii,jj->ij", [(3, 3), (2, 2)]),
    ("i,i", [(3,), (1,)]),
    ("ij,ij->ij", [(3, 1), (3, 4)]),
    ("ij,j->ij", [(3, 1), (1,)]),
    ("i,i->i", [(0,), (1,)]),
    ("Ab,bC", [(2, 3), (3, 4)]),
]


@pytest.mark.parametrize(("subscripts", "shapes"), NUMPY_EINSUMS, ids=[s for s, _ in NUMPY_EINSUMS])
def test_einsum_numpy_subscripts(subscripts, shapes):
    """The namespace's einsum follows numpy's subscripts: "...", an index repeated in one
    operand (a diagonal, or a trace when summed), an index of size 1 against another size,
    and implicit output.
    """
    for dtype in [np.float64, np.int64, np.bool_]:
        for fill in [0, 1]:
            fill = np.dtype(dtype).type(fill)
            arrays = [_rand(shape, fill, dtype) for shape in shapes]
            expected = np.einsum(subscripts, *arrays)
            R = xp.einsum(subscripts, *[make(a, fill) for a in arrays])
            assert_close(R, expected)
    # A pending result of "..." slices and multiplies as any contraction's does
    a, b = _rand((2, 3, 4), 0.0), _rand((2, 4, 5), 0.0)
    R = xp.einsum("...ij,...jk->...ik", make(a, 0.0), make(b, 0.0))
    assert_close(R[1, :, 2:], np.matmul(a, b)[1, :, 2:])
    assert_close(R, np.matmul(a, b))


def test_einsum_semirings_with_numpy_subscripts():
    """A semiring works with "..." and with diagonals, as with explicit indices."""
    a = make(_rand((2, 3, 4), np.inf), np.inf)
    b = make(_rand((2, 4, 5), np.inf), np.inf)
    R = xp.einsum("...ij,...jk->...ik", a, b, semiring="min_plus")
    assert_close(R, xp.matmul(a, b, semiring="min_plus").todense(), np.inf)
    d = _rand((4, 4), np.inf)
    R = xp.einsum("ii->i", make(d, np.inf), semiring="min_plus")
    assert_close(R, np.diagonal(d), np.inf)
    v = _rand((4,), np.inf)
    R = xp.einsum("ii,i->", make(d, np.inf), make(v, np.inf), semiring="min_plus")
    assert_close(R, np.min(np.diagonal(d) + v))


def test_einsum_sublists_and_subscript_errors():
    """The sublist form gives numpy's results, and invalid subscripts raise ValueError where
    numpy's einsum does.
    """
    a, b, c = _rand((2, 3), 0.0), _rand((3, 4), 0.0), _rand((3, 3), 0.0)
    x, y, z = make(a, 0.0), make(b, 0.0), make(c, 0.0)
    for args, xargs in [
        ((a, [0, 1], b, [1, 2], [0, 2]), (x, [0, 1], y, [1, 2], [0, 2])),
        ((a, [0, 1], b, [1, 2]), (x, [0, 1], y, [1, 2])),
        ((a, [1, 0]), (x, [1, 0])),
        ((a, [27, 0]), (x, [27, 0])),  # (labels order the implicit output as ints)
        ((a, [Ellipsis, 0], b[:, 0], [0]), (x, [Ellipsis, 0], y[:, 0], [0])),
        ((c, (5, 5)), (z, (5, 5))),
        ((c, [np.int64(0), 0], [0]), (z, [np.int64(0), 0], [0])),
    ]:
        assert_close(xp.einsum(*xargs), np.einsum(*args))
    for args in [(x, [52]), (x, [-1, 0])]:
        with pytest.raises(ValueError, match="not in"):
            xp.einsum(*args)
    with pytest.raises(TypeError, match="sublist label"):
        xp.einsum(x, [0, "a"])
    with pytest.raises(TypeError, match="subscripts"):
        xp.einsum(x)
    for subscripts, shapes in [
        ("...j,...j->j", [(2, 1, 4), (3, 4)]),
        ("ij...->ji", [(2, 3, 1)]),
        ("ii->i", [(3, 4)]),
        ("ij->iz", [(2, 3)]),
        ("ij->ii", [(2, 3)]),
        ("i.j", [(2, 3)]),
        ("i..j", [(2, 3)]),
        ("......", [(2,)]),
        ("ij", [(2, 3, 4)]),
        ("i...", [()]),
        ("i,i", [(3,), (2,)]),
        ("ij,jk", [(2, 3)]),
        ("i1,1j", [(2, 2), (2, 2)]),
    ]:
        arrays = [np.ones(shape) for shape in shapes]
        with pytest.raises(ValueError):  # noqa: PT011 (numpy's messages vary by version)
            np.einsum(subscripts, *arrays)
        with pytest.raises(ValueError, match="einsum"):
            xp.einsum(subscripts, *[xp.asarray(a) for a in arrays])
    # numpy's "..." may stand for more axes than there are letters; here it may not
    assert xp.einsum("ab...", xp.zeros((1,) * 52)).shape == (1,) * 52
    with pytest.raises(ValueError, match="unused letters"):
        xp.einsum("...", xp.zeros((1,) * 53))


def test_semiring_errors():
    a = make(_rand((3, 4), np.inf), np.inf)
    b = make(_rand((4, 2), np.inf), np.inf)
    z = make(_rand((4, 2), 0.0), 0.0)
    # Fills that are not the identity
    with pytest.raises(ValueError, match="x2 has the fill 0.0"):
        xp.matmul(a, z, semiring="min_plus")
    with pytest.raises(ValueError, match="x1 has the fill inf"):
        xp.tensordot(a, z, axes=1, semiring="max_plus")
    with pytest.raises(ValueError, match="fill is -inf"):
        xp.vecdot(a, a, semiring="max_plus")
    with pytest.raises(ValueError, match="fill is inf"):
        xp.matmul(make(_rand((3, 4), np.nan), np.nan), b, semiring="min_plus")
    with pytest.raises(ValueError, match="fill_value=xp.inf"):
        xp.matmul(z.T, z, semiring="min_plus")
    with pytest.raises(ValueError, match="fill_value=-xp.inf"):
        xp.matmul(z.T, z, semiring="max_plus")
    t = xp.zeros((4, 2), dtype=xp.bool)
    with pytest.raises(ValueError, match="fill_value=True"):
        xp.matmul(t.T, t, semiring="land_lor")
    # Semirings whose identity does not annihilate the multiply: no fill works
    for sr, dtype in [
        ("max_times", np.float64),
        ("plus_pair", np.float64),
        ("any_pair", np.float64),
        ("min_first", np.float64),
        ("plus_first", np.float64),
        ("min_plus", np.int64),
        ("max_plus", np.uint8),
        ("min_times", np.uint16),
        ("lor_eq", np.float64),
    ]:
        e = np.asarray(0).astype(dtype)
        x = make(_rand((3, 4), e, dtype), e)
        y = make(_rand((4, 2), e, dtype), e)
        with pytest.raises(ValueError, match="cannot skip"):
            xp.matmul(x, y, semiring=sr)
        with pytest.raises(ValueError, match="cannot skip"):
            xp.einsum("ij,jk->ik", x, y, semiring=sr)
    with pytest.raises(ValueError, match="cannot skip"):
        xp.matmul(a, b, semiring=gb.semiring.ss.min_firsti)
    with pytest.raises(ValueError, match="unknown semiring"):
        xp.matmul(a, b, semiring="min.nope")
    with pytest.raises(TypeError, match="Semiring or its name"):
        xp.matmul(a, b, semiring=gb.binary.plus)
    with pytest.raises(TypeError, match="does not work with complex128"):
        xp.matmul(xp.astype(a, xp.complex128), b, semiring="min_plus")
    with pytest.raises(TypeError, match="does not work with bool"):
        xp.vecdot(xp.zeros(3, dtype=xp.bool), xp.zeros(3, dtype=xp.bool), semiring="min_plus")


def test_probes():
    from graphblas.array_api._linalg import _probes

    for dt in ["bool", "int8", "uint64", "float32", "complex64"]:
        p = _probes(np.dtype(dt))
        assert p.dtype == np.dtype(dt)
        if p.dtype.kind in "fc":
            assert np.isfinite(p).all()
    assert {-128, 127, 0} <= set(_probes(np.dtype("int8")).tolist())


def test_explicit_fills_do_not_change_values():
    # A stored entry equal to the fill contributes no term with an inf, just as an unstored
    # position contributes none
    a = xp.from_coo(([0], [0]), [0.0], (1, 1))
    b = make(np.array([[np.inf]]), 0.0)
    assert_close(a @ b, [[0.0]])
    assert_close(xp.prune(a) @ b, [[0.0]])
    a = xp.from_coo(([0], [0]), [np.inf], (1, 1), fill_value=np.inf)
    b = make(np.array([[-np.inf]]), np.inf)
    for x in [a, xp.prune(a)]:
        assert_close(xp.matmul(x, b, semiring="min_plus"), [[np.inf]], np.inf)
    # with no inf or NaN anywhere, explicit fills stay (nothing to prune)
    a = xp.from_coo(([0, 0], [0, 1]), [0.0, 2.0], (1, 2))
    b = make(np.array([[1.0], [3.0]]), 0.0)
    assert_close(a @ b, [[6.0]])


def test_nan_propagates_through_min_and_max():
    # A stored NaN term makes the min or max NaN, as numpy's do, although SuiteSparse's fmin
    # and fmax skip it; positions it does not reach keep their values
    inf = np.inf
    a = np.array([[np.nan, 5.0], [inf, 2.0]])
    b = np.array([[1.0, inf], [3.0, 4.0]])
    A, B = make(a, inf), make(b, inf)
    for name, (reduce, mult, e) in [("min_plus", SEMIRINGS["min_plus"]),
                                    ("min_max", SEMIRINGS["min_max"])]:  # fmt: skip
        with np.errstate(invalid="ignore"):
            expected = reduce(mult(a[:, :, None], b[None]), axis=1)
        # (a NaN with an unstored inf is no term, so [0, 1] keeps its value)
        expected[0, 1] = reduce(mult(a[0, 1], b[1, 1]))
        assert_close(xp.matmul(A, B, semiring=name), expected, e)
        assert_close(xp.tensordot(A, B, axes=1, semiring=name), expected, e)
        assert_close(xp.einsum("ij,jk->ik", A, B, semiring=name), expected, e)
    m = make(np.array([[np.nan, 5.0]]), -inf)
    n = make(np.array([[1.0], [3.0]]), -inf)
    assert_close(xp.matmul(m, n, semiring="max_plus"), [[np.nan]], -inf)
    assert_close(xp.vecdot(m, xp.matrix_transpose(n), semiring="max_plus"), [np.nan], -inf)
    x = make(np.array([2.0, np.nan, 1.0]), inf)
    assert_close(xp.einsum("b->", x, semiring="min_max"), np.array(np.nan))
    assert_close(xp.einsum("b->", make(np.array([2.0, 1.0]), inf), semiring="min_max"),
                 np.array(1.0))  # fmt: skip


def test_fully_stored_operands_take_the_identity():
    # An operand that stores every position never shows its fill: a semiring accepts it
    # whatever its fill, when its dtype can represent the identity
    a = np.array([[1.0, 2.0], [np.inf, 3.0]])
    b = np.array([[0.5, 1.0], [2.0, 4.0]])
    A, B = make(a, 0.0), make(b, 0.0)
    assert A.nnz == A.size
    expected = np.min(a[:, :, None] + b[None], axis=1)
    for R in [
        xp.matmul(A, B, semiring="min_plus"),
        xp.tensordot(A, B, axes=1, semiring="min_plus"),
        xp.einsum("ij,jk->ik", A, B, semiring="min_plus"),
        xp.vecdot(A[:, :, None], B[None], axis=1, semiring="min_plus"),
    ]:
        assert_close(R, expected, np.inf)
    # (the inf entry is an explicit fill once relabeled; a NaN elsewhere still propagates)
    a2 = a.copy()
    a2[0, 0] = np.nan
    R = xp.matmul(make(a2, 0.0), B, semiring="min_plus")
    assert np.isnan(R.todense()[0]).all()
    # An integer operand cannot represent inf, so it is refused
    i = make(np.array([[1, 2], [3, 4]]), 0)
    with pytest.raises(ValueError, match="needs operands whose fill"):
        xp.matmul(i, make(b, np.inf), semiring="min_plus")
    # An operand that does not store every position, with fill 0: refused
    with pytest.raises(ValueError, match="needs operands whose fill"):
        xp.matmul(make(np.array([[0.0, 1.0]]), 0.0), B, semiring="min_plus")


def test_soundness_is_cached_per_semiring_object():
    # Two semirings of one name are checked separately
    from graphblas.core.operator import Semiring

    s1 = Semiring.register_anonymous(gb.monoid.min, gb.binary.plus, name="same_name")
    s2 = Semiring.register_anonymous(gb.monoid.min, gb.binary.minus, name="same_name")
    a = make(np.array([[1.0, 2.0]]), np.inf)
    b = make(np.array([[1.0], [3.0]]), np.inf)
    assert_close(xp.matmul(a, b, semiring=s1), [[2.0]], np.inf)
    with pytest.raises(ValueError, match="cannot skip"):
        xp.matmul(a, b, semiring=s2)


def test_vecdot_plus_times_conjugates():
    # The default semiring, given or not, conjugates x1
    x = make(np.array([1j, 2.0]), 0j)
    y = make(np.array([1j, 1.0]), 0j)
    for semiring in [None, "plus_times"]:
        assert_close(xp.vecdot(x, y, semiring=semiring), np.array(3 + 0j))


def test_einsum_with_scalars_and_ones_stays_sparse():
    # A 0-d operand is a scalar factor, and a small operand with a finite nonzero fill (a
    # vector of ones: row sums) is stored in full, not densified with the rest
    rng = np.random.default_rng(18)
    n = 400
    a = np.zeros((n, n))
    a[rng.integers(0, n, 600), rng.integers(0, n, 600)] = rng.random(600) + 0.5
    A = xp.from_coo(np.nonzero(a), a[np.nonzero(a)], (n, n))
    two, ones = xp.asarray(2.0), xp.ones(n)
    with gb.config.set(array_api_densify_limit=10 * n):
        outs = [
            xp.einsum("ij,j->i", A, ones),
            A @ ones,
            xp.tensordot(A, ones, axes=1),
            xp.einsum("ij,->ij", A, two),
            xp.einsum(",ij,->ji", two, A, two),
            xp.einsum("ij,", A, two),
        ]
    for out, expected in zip(
        outs, [a.sum(1), a.sum(1), a.sum(1), 2 * a, 4 * a.T, 2 * a], strict=True
    ):
        assert_close(out, expected)
    assert_close(xp.einsum(",->", two, xp.asarray(3.0)), np.array(6.0))
    # a non-finite fill that shows is computed densely, as numpy computes it (inf * 0 is NaN)
    c = np.array([[1.0, np.inf], [np.inf, 2.0]])
    d = np.array([[0.0, 1.0], [1.0, 0.0]])
    with np.errstate(invalid="ignore"):
        assert_close(xp.einsum("ij,->", make(d, 0.0), xp.asarray(np.inf)),
                     np.einsum("ij,->", d, np.inf))  # fmt: skip
    with np.errstate(invalid="ignore"):
        expected = np.einsum("ij,jk->ik", c, d)
    assert_close(xp.einsum("ij,jk->ik", make(c, np.inf), make(d, 0.0)), expected)


@pytest.mark.parametrize(
    ("subscripts", "operands"),
    [
        ("i,->", [np.array([True, True]), np.float64(2.0)]),
        ("i,->", [np.array([True, True]), np.int8(1)]),
        ("ij,j,->i", [np.array([[True, True], [True, False]]), np.array([True, True]), 1.5]),
        (",bc->", [np.float32(1.0), np.array([[1, 1], [1, 127]], np.int8)]),
        (",d,->", [np.uint8(255), np.array([0, 1]), np.uint8(2)]),
    ],
)
def test_einsum_with_a_scalar_computes_in_the_promoted_dtype(subscripts, operands):
    """A nonzero 0-d operand factors out of the sum, but the sum and the factors are computed
    in the dtype numpy's einsum promotes every operand to: bools are counted, not or-ed, and
    int8 or uint8 values do not wrap before a wider factor.
    """
    expected = np.einsum(subscripts, *operands)
    R = xp.einsum(subscripts, *(xp.asarray(x) for x in operands))
    assert R.dtype == expected.dtype
    np.testing.assert_array_equal(R.todense(), expected)


def test_einsum_applies_its_0d_factors_one_at_a_time():
    """The 0-d factors multiply the sum of the other operands one by one, as numpy's terms
    multiply them, so their own product's overflow does not reach the result.
    """
    big = np.float32(1e30)
    for v in [np.array([0.0, 1e-30], np.float32), np.zeros(1, np.float32)]:
        expected = np.einsum("d,,->", v, big, big)
        assert np.isfinite(expected)
        R = xp.einsum("d,,->", xp.asarray(v), xp.asarray(big), xp.asarray(big))
        assert R.dtype == expected.dtype
        np.testing.assert_allclose(R.todense(), expected, rtol=1e-6)


def test_einsum_takes_a_zero_0d_operand_as_a_zero_fill():
    """A 0-d operand whose value is 0 is a zero fill, so every term is skipped, whether or not
    another 0-d operand is nonzero: a stored NaN times it gives no term.
    """
    v = xp.from_coo(([1],), np.array([np.nan]), shape=(2,), fill_value=0.0)
    zero, two = xp.asarray(0.0), xp.asarray(2.0)
    for subscripts, operands, shape in [
        ("i,->", (v, zero), ()),
        ("i,,->", (v, zero, two), ()),
        ("i,,->", (v, two, zero), ()),
        ("i,->i", (v, zero), (2,)),
        ("i,,->i", (v, zero, two), (2,)),
    ]:
        R = xp.einsum(subscripts, *operands)
        assert R.shape == shape
        assert R.dtype == np.float64
        assert R.nnz == 0
        np.testing.assert_array_equal(R.todense(), np.zeros(shape))


def test_einsum_with_a_scalar_computes_densely_as_numpy_does():
    """A finite 0-d operand is factored out of a sparse einsum, but when the einsum computes
    densely, numpy gets every operand, so a sum of infinities of both signs comes out as in
    numpy's einsum. With zero fills the 0-d factor keeps the result sparse, storing every
    value the operand stores, -0.0 included.
    """
    d = np.array([[0.0, 1.0]])
    c = np.array([-np.inf, 0.0])
    R = xp.einsum("da,,b->db", xp.asarray(d), xp.asarray(3.0), make(c, -np.inf))
    with np.errstate(invalid="ignore"):
        expected = np.einsum("da,,b->db", d, 3.0, c)
    np.testing.assert_array_equal(R.todense(), expected)
    # With zero fills, the 0-d factor still keeps the result sparse: it stores what the
    # operand stores, -0.0 included, since -0.0 is a value and not the fill 0.0.
    # np.count_nonzero counts -0.0 as zero, so it is not the count.
    a = np.array([[0.0, -9.8, -2.4, 2.9], [-2.3, 0.0, 1.6, -3.7], [0.0, 1.6, 0.0, -0.0]])
    X = make(a, 0.0)
    R = xp.einsum("ij,->ij", X, xp.asarray(2.0))
    assert X.nnz == 8
    assert R.nnz == X.nnz
    assert_close(R, 2.0 * a)
    assert np.signbit(R.todense()[2, 3])

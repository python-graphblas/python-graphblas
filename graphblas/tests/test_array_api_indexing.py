"""graphblas.array_api indexing (get and set), take and take_along_axis against numpy."""

import itertools
import math

import numpy as np
import pytest

import graphblas.array_api as xp
from graphblas.array_api import _utils

from .test_array_api_elementwise import assert_array_equal, inputs, make

rng = np.random.default_rng(0)
A = np.arange(60).reshape(3, 4, 5)
MASK = (A % 7) < 3


def _keys():
    return [
        [0, 2],
        np.array([2, -1, 0, 0]),
        ([1, 0], [3, 3]),
        ([[0], [2]], [1, 0, 1], [4, 4, 0]),
        (2, [1, 3]),
        ([1], 2, [0, 4]),
        (0, Ellipsis, [4, 1]),
        ([0, 1], slice(None), [1, 3]),
        (slice(None), [2, 0], [1, 1]),
        (slice(1, None), [3, 0, 3]),
        (slice(None, None, -1), slice(1, 3), np.array([[0, 1], [2, 3]])),
        (None, [1], slice(None), 2),
        ([2, 1], None, 0),
        (Ellipsis, [3, 0]),
        MASK,
        MASK[:, :, 0],
        (slice(None), MASK[0]),
        (MASK[:, 0, :].any(axis=1),),
        (MASK[:, 0, 0], 1),
        True,
        False,
        (np.array([], dtype=np.int64),),
        (np.zeros((3, 4, 5), bool),),
        (Ellipsis, None),
    ]


@pytest.mark.parametrize("key", range(len(_keys())))
def test_getitem_advanced(key):
    key = _keys()[key]
    for dtype in [np.dtype("float64"), np.dtype("int16"), np.dtype("bool"), np.dtype("complex64")]:
        for dense, x in inputs(dtype, (3, 4, 5), seed=3):
            assert_array_equal(x[key], dense[key])
            # index arrays given as Arrays
            if (
                isinstance(key, np.ndarray)
                or isinstance(key, tuple)
                and any(isinstance(k, np.ndarray) for k in key)
            ):
                k2 = key if not isinstance(key, np.ndarray) else (key,)
                k2 = tuple(xp.asarray(k) if isinstance(k, np.ndarray) else k for k in k2)
                assert_array_equal(x[k2], dense[key])


def test_boolean_mask_from_comparison():
    for fill in [0.0, 1.5]:
        a = np.where(rng.random((4, 5)) < 0.5, fill, np.round(rng.normal(size=(4, 5)), 1))
        x = make(a, fill)
        for mask in [x > 0, x < 0.5, x == fill, xp.isnan(x)]:
            assert_array_equal(x[mask], a[mask.todense()])
        assert_array_equal(x[x > 100], a[a > 100])
    big = xp.zeros((10**5, 10**5))
    mask = big != 0
    assert big[mask].shape == (0,)


def test_getitem_errors():
    x = make(A.astype(float), 0.0)
    with pytest.raises(IndexError):
        x[[0, 3]]
    with pytest.raises(IndexError):
        x[[0], [-5]]
    with pytest.raises(IndexError):
        x[MASK[:2]]
    with pytest.raises(IndexError):
        xp.zeros((0, 0))[np.zeros((0, 1), bool)]
    assert xp.zeros((2, 3))[np.zeros((0, 3), bool)].shape == (0,)
    with pytest.raises(IndexError):
        x[np.array([0.5])]
    with pytest.raises(IndexError):
        x[xp.asarray([0.5])]
    with pytest.raises(IndexError):
        x["a"]
    with pytest.raises(IndexError):
        x[..., 0, ...]
    with pytest.raises(IndexError):
        x[MASK, 0]
    with pytest.raises(IndexError):
        x[xp.asarray(1.5)]


SET_CASES = [
    ((0, 1), 9.0),
    ((0, [1, 2]), 9.0),
    (([0, 1], [0, 2]), 7.0),
    (([0, 1, 0], [0, 2, 0], [1, 1, 1]), np.array([1.0, 2.0, 3.0])),
    ((slice(None), [0, 0], 1), np.array([5.0, 6.0])),
    (([1], slice(1, 3)), 0.0),
    ((Ellipsis, 1), -1.0),
    ((1,), np.arange(20.0).reshape(4, 5)),
    ((slice(None), slice(1, 3)), np.array([1.0, 0.0, 2.0, 0.0, 3.0])),
    ((slice(None, None, -1), 2), 0.0),
    (([2, 0, 2],), np.arange(20.0).reshape(4, 5) * 0),
    (MASK, 0.0),
    (MASK, 4.0),
    (MASK[:, :, 0], np.array([1.0, 0.0, 2.0, 0.0, 3.0])),
    (([0, 2], [1, 3]), np.array([[1.0], [2.0]])),
    ((), 3.5),
    ((Ellipsis,), np.zeros(5)),
    ((None, 0), 1.0),
]


@pytest.mark.parametrize("case", range(len(SET_CASES)))
def test_setitem(case):
    key, value = SET_CASES[case]
    for fill in [0.0, 2.5, -0.0]:
        dense = np.where(A % 3 == 0, fill, A.astype(float))
        x = make(dense, fill)
        expected = dense.copy()
        expected[key] = value
        for v in [value, make(np.asarray(value), 0.0), make(np.asarray(value), fill)]:
            y = make(dense, fill)
            y[key] = v
            assert_array_equal(y, expected)
            assert y.fill_value == x.fill_value
    y = make(dense, fill)
    y[MASK.tolist()] = 1.0  # (a nested list is an index array too)
    expected = dense.copy()
    expected[MASK] = 1.0
    assert_array_equal(y, expected)


@pytest.mark.parametrize("key", ["slice", "index array", "boolean mask", "two index arrays"])
def test_setitem_drops_cached_facts(key):
    # A write clears what the Array has cached about its stored values: after x[0, 0] = inf,
    # x * y has numpy's NaN (inf * 0) at y's unstored zeros, though the first x * y cached
    # that x was finite. A stale "finite" would make the product skip those positions. A
    # slice and one index array assign a region; a mask and two index arrays scatter.
    x = xp.asarray([[1.0, 2.0], [3.0, 4.0]])
    y = xp.asarray([[0.0, 5.0], [0.0, 6.0]])
    assert_array_equal(x * y, np.array([[0.0, 10.0], [0.0, 24.0]]))
    assert x._facts.get("finite") is True
    keys = {
        "slice": (slice(0, 1), slice(0, 1)),
        "index array": (xp.asarray([0]), slice(0, 1)),
        "boolean mask": xp.asarray(np.array([[True, False], [False, False]])),
        "two index arrays": (xp.asarray([0]), xp.asarray([0])),
    }
    x[keys[key]] = np.inf
    with np.errstate(invalid="ignore"):
        expected = x.todense() * y.todense()
    assert np.isnan(expected[0, 0])
    assert_array_equal(x * y, expected)


def test_setitem_dtypes_and_errors():
    x = make(np.array([1, 0, 3], np.int8), 0)
    x[0] = 1.9
    assert_array_equal(x, np.array([1, 0, 3], np.int8))
    with pytest.raises(OverflowError):
        x[1] = 300
    with pytest.raises(TypeError, match="complex"):
        x[1] = 1j
    with pytest.raises(ValueError, match="cannot assign"):
        x[:2] = xp.asarray([1, 2, 3])
    with pytest.raises(ValueError, match="cannot assign"):
        x[[0, 1]] = xp.asarray([1, 2, 3])
    y = make(np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError, match="cannot assign"):
        y[[0, 1], [0, 1]] = np.ones(3)
    z = xp.asarray(1.5)
    z[False] = 3.0
    assert_array_equal(z, np.array(1.5))
    z[True] = 2.5
    assert_array_equal(z, np.array(2.5))
    q = make(np.array([1.0, 2.0]), 0.0)
    q[False] = 3.0
    assert_array_equal(q, np.array([1.0, 2.0]))
    z[()] = 2.0
    assert_array_equal(z, np.array(2.0))
    with pytest.raises(ValueError, match="0-d"):
        z[...] = xp.asarray([1.0])
    # the cached summary of the values does not survive an assignment
    w = make(np.array([1.0, 0.0, 2.0]), 0.0)
    assert_array_equal(w * make(np.array([0.0, 3.0, 0.0]), 0.0), np.zeros(3))
    w[0] = -1.0
    assert_array_equal(w * make(np.array([0.0, 3.0, 0.0]), 0.0), np.array([-0.0, 0.0, 0.0]))
    # an assignment does not change another array that shares its data
    a = make(np.array([1.0, 0.0, 2.0]), 0.0)
    b = xp.asarray(a, copy=True)
    c = a[:]
    a[[0, 2]] = 5.0
    assert_array_equal(b, np.array([1.0, 0.0, 2.0]))
    assert_array_equal(c, np.array([1.0, 0.0, 2.0]))


@pytest.mark.parametrize("axis", [0, 1, -1, None])
def test_take(axis):
    for dtype in [np.dtype("float64"), np.dtype("uint8"), np.dtype("bool")]:
        shape = (7,) if axis is None else (3, 4)
        for dense, x in inputs(dtype, shape, seed=2):
            n = dense.shape[0 if axis is None else axis]
            for idx in [np.array([0, n - 1, 1, 1]), np.array([-1, 0]), np.array([], np.int64)]:
                expected = np.take(dense, idx, axis=axis)
                assert_array_equal(xp.take(x, xp.asarray(idx), axis=axis), expected)
                assert_array_equal(xp.take(x, idx, axis=axis), expected)
            with pytest.raises(IndexError):
                xp.take(x, xp.asarray([n]), axis=axis)
    with pytest.raises(ValueError, match="axis"):
        xp.take(xp.zeros((2, 2)), xp.asarray([0]))
    with pytest.raises(TypeError, match="integer"):
        xp.take(xp.zeros(2), xp.asarray([0.0]))


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_take_along_axis(axis):
    for dense, x in inputs(np.dtype("float32"), (3, 4), seed=5):
        n = dense.shape[axis]
        idx = np.argsort(dense, axis=axis)
        assert_array_equal(
            xp.take_along_axis(x, xp.asarray(idx), axis=axis),
            np.take_along_axis(dense, idx, axis=axis),
        )
        shape = [3, 4]
        shape[axis] = 2
        idx = rng.integers(-n, n, shape)
        assert_array_equal(
            xp.take_along_axis(x, xp.asarray(idx), axis=axis),
            np.take_along_axis(dense, idx, axis=axis),
        )
        bshape = [1, 1]
        bshape[axis] = 5
        idx = rng.integers(0, n, bshape)
        assert_array_equal(
            xp.take_along_axis(x, idx, axis=axis), np.take_along_axis(dense, idx, axis=axis)
        )
    with pytest.raises(ValueError, match="dimensions"):
        xp.take_along_axis(xp.zeros((2, 2)), xp.asarray([0]))


def _index_patterns():
    """Keys mixing ints, slices, integer arrays, ``...`` and ``None`` with at least one
    integer array, as numpy accepts them for a 4-d array.
    """
    parts = [slice(None), 1, np.array([0, 2]), np.array([[1], [0]]), Ellipsis, None, slice(0, 2)]
    for n in range(1, 5):
        for key in itertools.product(parts, repeat=n):
            if not any(isinstance(k, np.ndarray) for k in key):
                continue
            if sum(k is Ellipsis for k in key) > 1:
                continue
            yield key


def test_mixed_keys_order_axes_as_numpy():
    # As in numpy, the advanced axes go first when the advanced indices are apart (also when a
    # "..." that covers no axis separates them), and stay in place when they are adjacent
    checked = []
    for a, key in itertools.chain(
        ((np.arange(36.0).reshape(3, 4, 3) + 1, k) for k in _index_patterns()),
        ((np.arange(108.0).reshape(3, 4, 3, 3) + 1, k) for k in _index_patterns()),
    ):
        x = make(a, 0.0)
        try:
            expected = a[key]
        except IndexError:
            continue
        checked.append(key)
        assert_array_equal(x[key], expected)
        vshapes = [expected.shape]
        if any(k is None for k in key):
            # Values without the selection's first axis, or of all ones, broadcast as in numpy
            vshapes += [expected.shape[1:], (1,) * expected.ndim]
        for vshape in vshapes:
            b = a.copy()
            value = np.arange(math.prod(vshape), dtype=np.float64).reshape(vshape) - 50
            b[key] = value
            y = make(a, 0.0)
            y[key] = make(value, 0.0) if value.ndim else xp.asarray(value)
            assert_array_equal(y, b)
    assert len(checked) > 2000
    x = make(np.arange(24.0).reshape(2, 3, 4), 0.0)
    expected = np.array([[4.0, 16.0], [6.0, 18.0]])
    for index in [[0, 2], np.array([0, 2]), xp.asarray([0, 2])]:
        assert_array_equal(x[:, 1, ..., index], expected)
        y = make(np.arange(24.0).reshape(2, 3, 4), 0.0)
        y[:, 1, ..., index] = make(-expected, 0.0)
        b = np.arange(24.0).reshape(2, 3, 4)
        b[:, 1, ..., [0, 2]] = -expected
        assert_array_equal(y, b)


@pytest.mark.parametrize("selected_grid", [False, True])
def test_boolean_scalars_with_index_arrays_as_numpy(selected_grid, monkeypatch):
    """With index arrays in the key, a 0-d boolean indexes a new axis of length 1 by [0]
    (True) or [] (False), which broadcast with the other index arrays, as in numpy; alone, it
    adds an axis. getitem, setitem and the IndexError of shapes that do not broadcast agree
    with numpy, also when setitem lays the selection out on a grid of the selected
    coordinates, as it does for a large array.
    """
    if selected_grid:
        monkeypatch.setattr(_utils, "_MAX_INTP", 0)
    a = np.arange(24.0).reshape(3, 4, 2) + 1
    parts = [slice(None), 1, np.array([0, 2]), np.array([[1], [0]]), Ellipsis, None, True, False]
    checked = []
    for n in range(1, 4):
        for key in itertools.product(parts, repeat=n):
            if not any(k is True or k is False for k in key):
                continue
            if sum(k is Ellipsis for k in key) > 1:
                continue
            try:
                expected = a[key]
            except IndexError:
                x = make(a, 0.0)
                with pytest.raises(IndexError):
                    x[key]
                with pytest.raises(IndexError):
                    x[key] = 1.0
                continue
            checked.append(key)
            x = make(a, 0.0)
            assert_array_equal(x[key], expected)
            value = np.arange(expected.size, dtype=np.float64).reshape(expected.shape) - 50
            b = a.copy()
            b[key] = value
            x[key] = make(value, 0.0) if value.ndim else xp.asarray(value)
            assert_array_equal(x, b)
    assert len(checked) > 250
    x = make(a, 0.0)
    assert x[[0, 2], True].shape == (2, 4, 2)
    assert x[xp.asarray(True), [0, 2]].shape == (2, 4, 2)
    assert x[np.array(True), [0, 2]].shape == (2, 4, 2)
    with pytest.raises(IndexError, match="shape mismatch"):
        x[[0, 2], [0, 1, 2]]


@pytest.mark.parametrize("selected_grid", [False, True])
def test_assigning_to_an_empty_selection_checks_the_value(selected_grid, monkeypatch):
    """A value must broadcast to the selection even when the selection is empty, as in
    numpy: through index arrays, a boolean mask with no True, or a False index.
    """
    if selected_grid:
        monkeypatch.setattr(_utils, "_MAX_INTP", 0)
    a = np.arange(12.0).reshape(3, 4)
    for key in [
        ([], [0]),
        (np.zeros((3, 4), bool),),
        (False,),
        (slice(None), False),
        (None, False, 1),
        (slice(None), slice(None), Ellipsis, False),  # (a "..." that covers no axis)
        (np.array([], int),),
        (slice(0, 0), [0, 1]),
    ]:
        shape = a[key].shape
        assert math.prod(shape) == 0
        for vshape in [shape, (1,) * len(shape), shape[1:], (2,), (5,), (2, 3, 4)]:
            value = np.ones(vshape)
            b = a.copy()
            x = make(a, 0.0)
            try:
                b[key] = value
            except (ValueError, TypeError):  # (TypeError for a mask and a 3-d value)
                with pytest.raises(ValueError, match="cannot assign"):
                    x[key] = xp.asarray(value)
            else:
                x[key] = xp.asarray(value)
                assert_array_equal(x, a)
    # The empty selection's shape does not need numpy to make an array of x's shape, which
    # numpy refuses for 2**63 positions or more
    x = xp.full((2**31, 2**32), 0.0)
    x[False] = xp.ones((1, 2**32))
    x[:, None, False] = xp.ones((2**31, 1, 0, 2**32))
    assert x.nnz == 0
    with pytest.raises(ValueError, match="cannot assign"):
        x[False] = xp.ones(3)


def test_scatter_assignment_memory_follows_the_selection():
    """Assigning a few positions through index arrays costs memory for those positions, not
    an np.arange of each of x's axes: 256 MiB for an x of 2**24 x 2**24, and 32 GiB for one of
    2**31 x 2**31.
    """
    import tracemalloc

    x = xp.zeros((2**24, 2**24))
    tracemalloc.start()
    try:
        x[[0, 1], [2, 3]] = 1.0
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**23
    assert x.nnz == 2
    y = xp.zeros((2**31, 2**31))
    y[[0, 2**31 - 1], [5, 2**30]] = xp.asarray([5.0, 6.0])
    y[[[1]], [0, 1]] = 7.0
    coords, values = y.to_coo()
    assert [c.tolist() for c in coords] == [[0, 1, 1, 2**31 - 1], [5, 0, 1, 2**30]]
    assert values.tolist() == [5.0, 7.0, 7.0, 6.0]
    with pytest.raises(ValueError, match="cannot assign"):
        y[[], [0]] = xp.ones(3)


def test_scatter_assignment_past_the_densify_limit_allocates_nothing():
    """An assignment whose selection is past the densify limit raises DensifyError before it
    makes the selection's coordinates (112 MiB here).
    """
    import tracemalloc

    import graphblas as gb

    x = xp.zeros((4, 2**21, 2))
    tracemalloc.start()
    try:
        with gb.config.set(array_api_densify_limit=10**6), pytest.raises(xp.DensifyError):
            x[[0, 1], :, [0, 1]] = 1.0
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**23
    assert x.nnz == 0


def test_empty_scatter_selection_makes_no_coordinates():
    """An empty selection through index arrays, beside a slice of a long axis, makes none of
    that axis's coordinates (128 MiB of them here, 8 TiB for an axis of 2**40): its shape
    alone is checked.
    """
    import tracemalloc

    z = xp.zeros((2**24, 3, 4))
    tracemalloc.start()
    try:
        z[:, [], []] = 1.0
        z[:, [], []] = xp.ones((2**24, 0))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**23
    assert z.nnz == 0
    with pytest.raises(ValueError, match="cannot assign"):
        z[:, [], []] = xp.ones(3)


def test_setitem_with_new_axes():
    # The value for a basic key with None may be shaped like numpy's selection, new axes
    # included
    parts = [slice(None), 1, slice(0, 2), Ellipsis, None]
    count = 0
    for a in [np.arange(12.0).reshape(3, 4) + 1, np.arange(24.0).reshape(2, 3, 4) + 1]:
        for n in range(1, 5):
            for key in itertools.product(parts, repeat=n):
                if None not in key or sum(k is Ellipsis for k in key) > 1:
                    continue
                try:
                    shape = a[key].shape
                except IndexError:
                    continue
                for vshape in [shape, shape[1:], (1,) * len(shape)]:
                    value = np.arange(math.prod(vshape), dtype=np.float64).reshape(vshape) - 50
                    b = a.copy()
                    b[key] = value
                    y = make(a, 0.0)
                    y[key] = make(value, 0.0) if value.ndim else xp.asarray(value)
                    assert_array_equal(y, b)
                    count += 1
    assert count > 300
    z = xp.asarray(1.0)
    z[None] = xp.asarray([5.0])
    assert_array_equal(z, np.array(5.0))
    x = make(np.ones((3, 4)), 0.0)
    with pytest.raises(ValueError, match="new axes"):
        x[None] = xp.ones((2, 3, 4))
    # A new axis of an advanced key also has length 1 (the selections are (1, 2, 4), (2, 1)
    # and (1, 2, 1, 4))
    for key, vshape in [
        ((None, [0, 2]), (2, 2, 4)),
        (([0, 2], None, 1), (2, 2)),
        ((None, [[0], [2]], slice(None)), (2, 2, 1, 4)),
    ]:
        with pytest.raises(ValueError, match="broadcast"):
            np.ones((3, 4))[key] = np.ones(vshape)
        with pytest.raises(ValueError, match="cannot assign an array of shape"):
            x[key] = xp.ones(vshape)

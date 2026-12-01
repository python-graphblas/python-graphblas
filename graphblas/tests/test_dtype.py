import itertools
import os
import pathlib
import pickle
import string
import subprocess
import sys
import warnings

import numpy as np
import pytest

import graphblas as gb
from graphblas import core, dtypes
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import lib
from graphblas.core.operator.udt_codegen import _has_jit_set
from graphblas.core.utils import values_to_numpy_buffer
from graphblas.dtypes import lookup_dtype

try:
    import ml_dtypes
except ImportError:  # optional
    ml_dtypes = None

suitesparse = gb.backend == "suitesparse"

all_dtypes = [
    dtypes.BOOL,
    dtypes.INT8,
    dtypes.INT16,
    dtypes.INT32,
    dtypes.INT64,
    dtypes.UINT8,
    dtypes.UINT16,
    dtypes.UINT32,
    dtypes.UINT64,
    dtypes.FP32,
    dtypes.FP64,
]
if dtypes._supports_complex:
    all_dtypes.append(dtypes.FC32)
    all_dtypes.append(dtypes.FC64)


def test_names():
    assert dtypes.BOOL.name == "BOOL"
    assert dtypes.INT8.name == "INT8"
    assert dtypes.INT16.name == "INT16"
    assert dtypes.INT32.name == "INT32"
    assert dtypes.INT64.name == "INT64"
    assert dtypes.UINT8.name == "UINT8"
    assert dtypes.UINT16.name == "UINT16"
    assert dtypes.UINT32.name == "UINT32"
    assert dtypes.UINT64.name == "UINT64"
    assert dtypes.FP32.name == "FP32"
    assert dtypes.FP64.name == "FP64"


def test_ctype():
    assert dtypes.BOOL.c_type == "_Bool"
    assert dtypes.INT8.c_type == "int8_t"
    assert dtypes.INT16.c_type == "int16_t"
    assert dtypes.INT32.c_type == "int32_t"
    assert dtypes.INT64.c_type == "int64_t"
    assert dtypes.UINT8.c_type == "uint8_t"
    assert dtypes.UINT16.c_type == "uint16_t"
    assert dtypes.UINT32.c_type == "uint32_t"
    assert dtypes.UINT64.c_type == "uint64_t"
    assert dtypes.FP32.c_type == "float"
    assert dtypes.FP64.c_type == "double"


def test_gbtype():
    assert dtypes.BOOL.gb_obj == lib.GrB_BOOL
    assert dtypes.INT8.gb_obj == lib.GrB_INT8
    assert dtypes.INT16.gb_obj == lib.GrB_INT16
    assert dtypes.INT32.gb_obj == lib.GrB_INT32
    assert dtypes.INT64.gb_obj == lib.GrB_INT64
    assert dtypes.UINT8.gb_obj == lib.GrB_UINT8
    assert dtypes.UINT16.gb_obj == lib.GrB_UINT16
    assert dtypes.UINT32.gb_obj == lib.GrB_UINT32
    assert dtypes.UINT64.gb_obj == lib.GrB_UINT64
    assert dtypes.FP32.gb_obj == lib.GrB_FP32
    assert dtypes.FP64.gb_obj == lib.GrB_FP64


def test_lookup_by_name():
    for dt in all_dtypes:
        assert lookup_dtype(dt.name) is dt


def test_lookup_by_ctype():
    for dt in all_dtypes:
        if dt.c_type == "float":
            # Choose 'float' to match numpy/Python, not C (where 'float' means FP32)
            assert lookup_dtype(dt.c_type) is dtypes.FP64
        else:
            assert lookup_dtype(dt.c_type) is dt


def test_lookup_by_gbtype():
    for dt in all_dtypes:
        assert lookup_dtype(dt.gb_obj) is dt


def test_lookup_by_dtype():
    assert lookup_dtype(bool) == dtypes.BOOL
    assert lookup_dtype(int) == dtypes.INT64
    assert lookup_dtype(float) == dtypes.FP64
    with pytest.raises(TypeError, match="Bad dtype"):
        lookup_dtype(None)


def test_unify_dtypes():
    assert dtypes.unify(dtypes.BOOL, dtypes.BOOL) == dtypes.BOOL
    assert dtypes.unify(dtypes.BOOL, dtypes.INT16) == dtypes.INT16
    assert dtypes.unify(dtypes.INT16, dtypes.BOOL) == dtypes.INT16
    assert dtypes.unify(dtypes.INT16, dtypes.INT8) == dtypes.INT16
    assert dtypes.unify(dtypes.UINT32, dtypes.UINT8) == dtypes.UINT32
    assert dtypes.unify(dtypes.UINT32, dtypes.FP32) == dtypes.FP64
    assert dtypes.unify(dtypes.INT32, dtypes.FP32) == dtypes.FP64
    assert dtypes.unify(dtypes.FP64, dtypes.UINT8) == dtypes.FP64
    assert dtypes.unify(dtypes.FP64, dtypes.FP32) == dtypes.FP64
    assert dtypes.unify(dtypes.INT16, dtypes.UINT16) == dtypes.INT32
    assert dtypes.unify(dtypes.UINT64, dtypes.INT8) == dtypes.FP64


def test_dtype_bad_comparison():
    with pytest.raises(TypeError):
        assert dtypes.BOOL == object()
    with pytest.raises(TypeError):
        assert object() != dtypes.BOOL


def test_dtypes_match_numpy():
    for key, val in core.dtypes._registry.items():
        try:
            if key is int or (isinstance(key, str) and key == "int"):
                # For win64, numpy treats int as int32, not int64
                # graphblas won't allow this craziness
                npval = np.int64
            else:
                npval = np.dtype(key)
        except Exception:
            continue
        assert dtypes.lookup_dtype(npval) == val, f"{key} of type {type(key)}"


def test_pickle():
    for val in core.dtypes._registry.values():
        s = pickle.dumps(val)
        val2 = pickle.loads(s)
        if val._is_udt:  # pragma: no cover
            assert val.np_type == val2.np_type
            assert val.name == val2.name
        else:
            assert val == val2
    s = pickle.dumps(dtypes._INDEX)
    val2 = pickle.loads(s)
    assert dtypes._INDEX == val2


def test_unify_matches_numpy():
    for type1, type2 in itertools.product(all_dtypes, all_dtypes):
        gb_type = dtypes.unify(type1, type2)
        np_type = type(type1.np_type.type(0) + type2.np_type.type(0))
        assert gb_type is lookup_dtype(np_type), f"({type1}, {type2}) -> {gb_type}"


def test_lt_dtypes():
    expected = [
        dtypes.BOOL,
        dtypes.FP32,
        dtypes.FP64,
        dtypes.INT8,
        dtypes.INT16,
        dtypes.INT32,
        dtypes.INT64,
        dtypes.UINT8,
        dtypes.UINT16,
        dtypes.UINT32,
        dtypes.UINT64,
    ]
    if dtypes._supports_complex:
        expected.insert(1, dtypes.FC32)
        expected.insert(2, dtypes.FC64)
    assert sorted(all_dtypes) == expected
    assert dtypes.BOOL < "FP32"
    with pytest.raises(TypeError):
        assert dtypes.BOOL < 5


def test_bad_register():
    record_dtype = np.dtype([("x", np.object_), ("y", np.float64)], align=True)
    with pytest.raises(ValueError, match="Python object"):
        dtypes.register_new("has_object", record_dtype)
    record_dtype = np.dtype([("x", np.bool_), ("y", np.float64)], align=True)
    with pytest.raises(ValueError, match="identifier"):
        dtypes.register_new("$", record_dtype)
    with pytest.raises(ValueError, match="builtin"):
        dtypes.register_new("is_builtin", np.int8)
    udt = dtypes.register_anonymous(record_dtype)
    assert udt.name is not None
    with pytest.raises(ValueError, match="name"):
        dtypes.register_new("register_new", record_dtype)
    with pytest.raises(ValueError, match="name"):
        dtypes.register_new("UINT8", record_dtype)


def test_auto_register():
    rng = np.random.default_rng()
    n = rng.integers(10, 64, endpoint=True)
    np_type = np.dtype(f"({n},)int16")
    assert lookup_dtype(np_type).np_type == np_type


def test_default_names():
    from graphblas.core.dtypes import _default_name

    assert _default_name(np.dtype([("x", np.int32), ("y", np.float64)], align=True)) == (
        "{'x': INT32, 'y': FP64}"
    )
    assert _default_name(np.dtype("(29,)uint8")) == "UINT8[29]"
    assert _default_name(np.dtype("(3,4)bool")) == "BOOL[3, 4]"
    assert _default_name(np.dtype((np.dtype([("x", np.int32)]), (6,)))) == "{'x': INT32}[6]"
    assert _default_name(np.dtype("S5")) == "dtype('S5')"


def test_nested_subarrays_register_flat():
    """An array-of-arrays dtype registers as the flat array UDT with its layout.

    numpy keeps ``np.dtype((np.dtype((np.float32, (7,))), (3,)))`` layered and
    compares it unequal to ``np.dtype((np.float32, (3, 7)))``, but nothing else
    tells the two apart: same bytes, same expanded ``(..., 3, 7)`` array, same
    Numba type. As two DataTypes they would have separate GrB_Types, which
    SuiteSparse refuses to mix, and the layered one breaks code that reads
    ``subdtype`` as ``(scalar, shape)``.
    """
    flat = np.dtype((np.float32, (3, 7)))
    layered = np.dtype((np.dtype((np.float32, (7,))), (3,)))
    assert layered != flat
    udt = lookup_dtype(layered)
    assert udt.np_type == flat
    assert udt.name == "FP32[3, 7]"
    assert lookup_dtype(flat) is udt
    assert dtypes.register_anonymous(layered) is udt
    assert udt == layered
    assert pickle.loads(pickle.dumps(udt)) is udt
    if _has_jit_set:
        assert udt.jit_c_definition is not None

    deeper = np.dtype((np.dtype((np.dtype((np.int16, (7,))), (2,))), (3,)))
    assert lookup_dtype(deeper).np_type == np.dtype((np.int16, (3, 2, 7)))


def test_nested_subarrays_register_flat_in_records():
    """Record fields flatten too, keeping offsets, itemsize, alignment, and titles."""
    point = np.dtype((np.float32, (5,)))
    layered = np.dtype([("fl_id", np.int16), ("fl_tri", point, (3,))], align=True)
    flat = np.dtype([("fl_id", np.int16), ("fl_tri", np.float32, (3, 5))], align=True)
    udt = lookup_dtype(layered)
    assert udt.np_type == flat
    assert udt.np_type.isalignedstruct
    assert lookup_dtype(flat) is udt

    packed = np.dtype([("fl_a", np.int8), ("fl_b", point, (2,))])
    assert lookup_dtype(packed).np_type == np.dtype(
        [("fl_a", np.int8), ("fl_b", np.float32, (2, 5))]
    )

    titled = np.dtype({"names": ["fl_t"], "formats": [(point, (4,))], "titles": ["Tee"]})
    assert lookup_dtype(titled).np_type == np.dtype(
        {"names": ["fl_t"], "formats": [(np.float32, (4, 5))], "titles": ["Tee"]}
    )

    # An array of records whose field nests subarrays.
    assert lookup_dtype(np.dtype((layered, (2,)))).np_type == np.dtype((flat, (2,)))


def test_nested_subarray_record_values_load_intact():
    """Values whose record dtype nests subarrays load into the flattened UDT intact.

    numpy casts between a field of two ``FP64[3]`` elements and an
    ``FP64[2, 3]`` field wrongly in both directions: ``astype``,
    ``np.array(..., dtype=)``, and item assignment all scramble the values. The
    bytes already match, so ingest views such values instead of casting them.
    """
    point = np.dtype((np.float64, (3,)))
    layered = np.dtype([("li_k", np.int64), ("li_pts", point, (2,))], align=True)
    udt = lookup_dtype(layered)
    vals = np.zeros(2, layered)
    vals["li_k"] = [1, 2]
    vals["li_pts"] = np.arange(12.0).reshape(2, 2, 3)

    # Inferring the dtype views the values too, so the pair agrees.
    arr, dtype = values_to_numpy_buffer(vals)
    assert dtype is udt
    assert arr.dtype == udt.np_type
    np.testing.assert_array_equal(arr["li_pts"], vals["li_pts"])

    s = gb.Scalar.from_value(vals[0], dtype=udt)
    np.testing.assert_array_equal(s.value["li_pts"], vals["li_pts"][0])

    # Off SuiteSparse, ``build`` uses ``binary.any`` as its ``dup_op``, which a
    # UDT gets only by compiling it with Numba.
    if suitesparse or supports_udfs:
        v = gb.Vector.from_coo([0, 1], vals, dtype=udt)
        np.testing.assert_array_equal(v[1].new().value["li_pts"], vals["li_pts"][1])
        v = gb.Vector.from_coo([0, 1], vals)
        assert v.dtype is udt
        np.testing.assert_array_equal(v[1].new().value["li_pts"], vals["li_pts"][1])
        v[0] = vals[1]
        np.testing.assert_array_equal(v[0].new().value["li_pts"], vals["li_pts"][1])


@pytest.mark.skipif("not supports_udfs")
def test_lookup_numba_type_goes_through_numpy_dtype():
    """A UDT's Numba type resolves through its numpy dtype, not a registry key.

    Regression: two dtypes sharing a Numba type resolved to whichever
    registered last, and an unregistered layout did not resolve.
    """
    import numba

    nb_type = numba.typeof(np.dtype((np.int32, (2, 9)))).dtype
    udt = lookup_dtype(nb_type)
    assert udt.np_type == np.dtype((np.int32, (2, 9)))
    assert lookup_dtype(np.dtype((np.dtype((np.int32, (9,))), (2,)))) is udt
    assert lookup_dtype(nb_type) is udt

    rec = dtypes.register_anonymous(np.dtype([("nb_q", np.int32), ("nb_r", np.float32)]))
    assert lookup_dtype(numba.typeof(rec.np_type).dtype) is rec


def test_record_dtype_from_dict():
    dtype = dtypes.lookup_dtype({"x": int, "y": float})
    assert dtype.name == "{'x': INT64, 'y': FP64}"


def test_record_dtype_from_dict_of_strings():
    """A dict whose first value is a string registers as a record, as one starting with a type."""
    dtype = dtypes.register_anonymous({"dict_s_pos": "FP64[3]", "dict_s_id": int})
    assert dtype.np_type == np.dtype(
        [("dict_s_pos", np.float64, (3,)), ("dict_s_id", np.int64)], align=True
    )
    dtype = dtypes.register_anonymous({"dict_s_a": "INT8", "dict_s_b": "f4"})
    assert dtype.np_type == np.dtype([("dict_s_a", np.int8), ("dict_s_b", np.float32)], align=True)
    with pytest.raises(ValueError, match="Unknown dtype"):
        dtypes.register_anonymous({"dict_s_c": "not a dtype"})


def test_register_anonymous_from_dataclass():
    """A ``@dataclass`` (class or instance) registers as a record UDT, fields and all."""
    from dataclasses import dataclass

    @dataclass
    class DcEdge:
        weight: float
        count: int

    # The class gives the UDT its name.
    udt = dtypes.register_anonymous(DcEdge)
    assert udt.name == "DcEdge"
    assert "weight" in udt.np_type.names
    assert "count" in udt.np_type.names

    # The same np.dtype gives the same DataType, renamed to the name given.
    udt2 = dtypes.register_anonymous(DcEdge, "_DcEdgeAlias")
    assert udt2 is udt
    assert udt.name == "_DcEdgeAlias"

    # An instance works too.
    e = DcEdge(weight=1.5, count=10)
    udt3 = dtypes.register_anonymous(e, "_DcEdgeFromInst")
    assert udt3 is udt

    # Empty dataclasses are rejected; a zero-field record UDT isn't useful.
    @dataclass
    class _Empty:
        pass

    with pytest.raises(ValueError, match="at least one field"):
        dtypes.register_anonymous(_Empty)


def test_register_anonymous_zero_size():
    for dtype in [str, bytes, np.dtype("U"), np.dtype([]), np.dtype((np.int64, (0,)))]:
        with pytest.raises(ValueError, match="size of 0"):
            dtypes.register_anonymous(dtype)
    with pytest.raises(ValueError, match="Unknown dtype"):
        dtypes.lookup_dtype(str)


def test_register_anonymous_array_numba_cannot_type():
    # Numba cannot type an array of these, alone, in a record or in an array of records.
    # Numba's own error, kept as the cause, is an AttributeError such as
    # "'Boolean' object has no attribute 'bitwidth'".
    for np_type, element, instead in [
        (np.dtype((np.bool_, (2,))), "bool", "uint8"),
        (np.dtype(([("_nbt_e", np.bool_, (2,))], (3,))), "bool", "uint8"),
        (np.dtype(("M8[s]", (2, 3))), "datetime64", "int64"),
        (np.dtype([("_nbt_a", np.int8), ("_nbt_b", "m8[ns]", (2,))]), "timedelta64", "int64"),
        (np.dtype(("U3", (2,))), "str", "uint32"),
        (np.dtype([("_nbt_c", [("_nbt_d", "S2", (2,))])]), "bytes", "uint8"),
    ]:
        if not supports_udfs:
            # Without Numba nothing types it, so it registers
            assert dtypes.register_anonymous(np_type).np_type == np_type
            continue
        match = f"cannot type an array of {element}.*use an array of {instead}"
        with pytest.raises(ValueError, match=match) as exc_info:
            dtypes.register_anonymous(np_type)
        assert isinstance(exc_info.value.__cause__, AttributeError)
        assert np_type not in core.dtypes._registry


def test_register_anonymous_from_dataclass_deferred_annotations():
    """Dataclass fields annotated as strings (PEP 563 / 649) resolve through ``lookup_dtype``."""
    from dataclasses import make_dataclass

    _DcDeferred = make_dataclass("_DcDeferred", [("deferred_x", "int"), ("deferred_y", "float")])
    udt = dtypes.register_anonymous(_DcDeferred)
    assert udt.np_type.names == ("deferred_x", "deferred_y")
    assert udt.np_type.fields["deferred_x"][0] == np.int64
    assert udt.np_type.fields["deferred_y"][0] == np.float64


def test_register_new_from_dataclass():
    """``register_new(MyDataclass)`` infers the dtype name from the class name."""
    from dataclasses import dataclass

    @dataclass
    class _DcRegNew:
        a: int
        b: float

    udt = dtypes.register_new(_DcRegNew)
    assert udt.name == "_DcRegNew"
    assert udt is dtypes._DcRegNew
    # A name and a dtype work too.

    @dataclass
    class _DcRegNew2:
        x: int

    udt2 = dtypes.register_new("_DcRegNewAlias", _DcRegNew2)
    assert udt2.name == "_DcRegNewAlias"
    # A single argument that is not a dataclass is a TypeError.
    with pytest.raises(TypeError, match="requires both"):
        dtypes.register_new(np.dtype([("x", np.int64)]))


def test_register_anonymous_from_dataclass_instance_default_name():
    """``register_anonymous(instance)`` without ``name=`` defaults to the class name."""
    from dataclasses import dataclass

    @dataclass
    class _DcInstName:
        v: float

    inst = _DcInstName(v=1.5)
    udt = dtypes.register_anonymous(inst)
    assert udt.name == "_DcInstName"


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.skipif("not _has_jit_set")
def test_udt_with_macro_field_name_falls_back_to_cfunc():
    """A field named like a C macro (``M_PI``) gets no C definition, and lifting warns once.

    The preprocessor would expand ``M_PI`` to a number inside the ``typedef``,
    and the kernel would not compile; ``_C_RESERVED`` lists such names. More
    macros are in ``test_udt_field_named_like_a_standard_macro_skips_the_jit``
    in ``test_ssjit.py``.
    """
    from graphblas.core.ss import jit_config
    from graphblas.exceptions import NoJITWarning

    record_dtype = np.dtype([("M_PI", np.float64), ("other", np.float64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "_MacroFieldUdt")
    assert udt.jit_c_name is None
    assert udt.jit_c_definition is None

    jit_config._warned_no_jit_for.discard(("plus", udt.name))
    with pytest.warns(NoJITWarning, match="without JIT"):
        plus_udt = gb.binary.plus[udt]
    assert plus_udt.jit_c_source is None
    # Once per (op, dtype): the same pair again is silent
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jit_config._maybe_warn_no_jit(op_name="plus", dtype_name=udt.name)


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.skipif("not _has_jit_set")
def test_udt_with_c_reserved_field_name_falls_back_to_cfunc():
    """A field named with a C reserved word gets no C definition; lifted ops warn and run."""
    from graphblas.core.ss import jit_config
    from graphblas.exceptions import NoJITWarning

    # ``class`` is a C++ reserved word and is in our ``_C_RESERVED`` set.
    record_dtype = np.dtype([("class", np.int64), ("ok_field", np.int64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "_CReservedUdt")

    assert udt.jit_c_name is None
    assert udt.jit_c_definition is None

    # The warning comes once per (op, dtype); forget an earlier one, whatever
    # the test order.
    jit_config._warned_no_jit_for.discard(("plus", udt.name))
    with pytest.warns(NoJITWarning, match="without JIT") as record:
        plus_udt = gb.binary.plus[udt]
    # It blames the UDT; see test_no_jit_warning_blames_the_udt_not_the_host_jit_state.
    assert "not expressible as a C struct" in str(record[0].message)
    assert plus_udt.jit_c_source is None
    # ``eq`` has its own C codegen (a BOOL result from leaf comparisons), so check it too.
    assert gb.binary.eq[udt].jit_c_source is None
    v = gb.Vector(udt, size=2)
    v[0] = (1, 10)
    v[1] = (2, 20)
    w = gb.Vector(udt, size=2)
    w[0] = (100, 1000)
    w[1] = (200, 2000)
    result = v.ewise_mult(w, plus_udt).new()
    assert tuple(result[0].new().value) == (101, 1010)
    assert tuple(result[1].new().value) == (202, 2020)


@pytest.mark.skipif("not supports_udfs")
@pytest.mark.skipif("not _has_jit_set")
def test_no_jit_warning_blames_the_udt_not_the_host_jit_state():
    """A NoJITWarning for a UDT with no C definition blames the UDT, whatever the host's JIT state.

    Where the JIT probe fails, init leaves ``jit_c_control`` at ``'run'`` and
    caches the probe's ``False``. Neither kept this UDT from a C definition, so
    a message naming either points at a setting that cannot fix it.
    Regression: on such a host the message blamed ``jit_c_control``.
    """
    from graphblas.core.ss import jit_config
    from graphblas.exceptions import NoJITWarning

    # ``switch`` is a C reserved word; the field names are unique to this test
    # because ``register_anonymous`` caches one DataType per ``np.dtype``.
    record_dtype = np.dtype([("switch", np.int64), ("plain", np.int64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "_ProbeFailedUdt")

    prev_control = gb.ss.config["jit_c_control"]
    prev_enabled = jit_config._jit_enabled_for_udt
    try:
        gb.ss.config["jit_c_control"] = "run"
        jit_config._jit_enabled_for_udt = False
        jit_config._warned_no_jit_for.discard(("plus", udt.name))
        with pytest.warns(NoJITWarning, match="not expressible as a C struct") as record:
            gb.binary.plus[udt]
    finally:
        gb.ss.config["jit_c_control"] = prev_control
        jit_config._jit_enabled_for_udt = prev_enabled
    assert not any("jit_c_control" in str(w.message) for w in record)


@pytest.mark.skipif("not _has_jit_set")
def test_udt_jit_c_info_pinned_at_first_register():
    """A renamed UDT keeps the C name and definition of its first registration.

    SuiteSparse takes ``GxB_JIT_C_DEFINITION`` only once per ``GrB_Type``, so
    registering the same ``np.dtype`` under a new name changes ``name`` but not
    the C name the kernels use. ``jit_c_name`` and ``jit_c_definition`` report
    what SuiteSparse has.
    """
    # Field names unique to this test, so no other test registers this np.dtype first.
    record_dtype = np.dtype([("pin_a", np.int64), ("pin_b", np.int64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "_PinUDT_first")
    assert udt.jit_c_name == "gbudt__PinUDT_first"

    udt2 = dtypes.register_anonymous(record_dtype, "_PinUDT_renamed")
    assert udt2 is udt
    assert udt.name == "_PinUDT_renamed"
    assert udt.jit_c_name == "gbudt__PinUDT_first"
    assert "_PinUDT_first" in udt.jit_c_definition


@pytest.mark.skipif("not _has_jit_set")
def test_udt_layouts_under_one_name_get_their_own_jit_c_names():
    """Two UDT layouts registered under one name get distinct C names.

    SuiteSparse's JIT knows a type by its C name alone. Regression: the second
    layout ran kernels compiled for the first, giving wrong values or heap
    corruption.
    """
    small = dtypes.register_anonymous(np.dtype((np.int16, (1, 3, 1))), "_SameJitName")
    big = dtypes.register_anonymous(np.dtype((np.int16, (2, 1, 7))), "_SameJitName")
    assert small.jit_c_name == "gbudt__SameJitName"
    assert big.jit_c_name != small.jit_c_name
    assert big.jit_c_name in big.jit_c_definition
    # Nor may a typedef registered in C take a name a UDT already has.
    with pytest.raises(ValueError, match="unavailable"):
        dtypes.ss.register_new(
            small.jit_c_name, f"typedef struct {{ int8_t q ; }} {small.jit_c_name} ;"
        )
    # The rest compiles kernels for both layouts, which needs a C compiler the JIT can use.
    # Asked under 'on': a 'run' the session set (GRAPHBLAS_JIT_C_CONTROL) would answer no.
    from graphblas.core.ss.jit_config import _enable_jit_for_udt

    jit_c_control = gb.ss.config["jit_c_control"]
    gb.ss.config["jit_c_control"] = "on"
    try:
        if not _enable_jit_for_udt():
            pytest.skip("the JIT cannot compile here (no usable C compiler)")
        for udt in [small, big]:
            shape = udt.np_type.shape
            one = np.full(shape, 1, np.int16)
            two = np.full(shape, 2, np.int16)
            v = gb.Vector(udt, size=4)
            v[0] = one
            v[1] = one  # iso
            v[2] = two  # no longer iso: SuiteSparse expands the iso value
            values = [v[i].new().value.tolist() for i in range(3)]
            assert values == [one.tolist(), one.tolist(), two.tolist()]
    finally:
        gb.ss.config["jit_c_control"] = jit_c_control


def test_dtype_to_from_string():
    types = [dtypes.BOOL, dtypes.FP64]
    for c in string.ascii_letters:
        if c == "T":
            # See NEP 55 about StringDtype "T". Notably, this doesn't work:
            # >>> np.dtype(np.dtype("T").str)
            continue
        if c == "a":
            # Data type alias 'a' was deprecated in NumPy 2.0. Use the 'S' alias instead.
            continue
        try:
            dtype = np.dtype(c)
            types.append(dtype)
        except Exception:
            pass
    for dtype in types:
        s = core.dtypes._dtype_to_string(dtype)
        try:
            dtype2 = core.dtypes._string_to_dtype(s)
        except Exception:
            with pytest.raises(ValueError, match="Unknown dtype"):
                lookup_dtype(dtype)
        else:
            assert dtype == dtype2


def test_dtype_to_string_aligned_outer_packed_inner():
    """An aligned record with a packed record field round-trips through ``_dtype_to_string``.

    numpy cannot rebuild ``str(np_type)``: it applies the outer alignment to the
    inner record and rejects the record field's offset, so ``_dtype_to_string``
    spells out the offsets instead (see the comment there). Regression: this raised
    ``ValueError: Unable to reliably convert dtype to string and back``, and so
    did ``register_anonymous``.
    """
    packed_inner = np.dtype([("inner_a", np.int32), ("inner_b", np.float64)])
    outer = np.dtype([("flag", np.int32), ("coord", packed_inner)], align=True)
    s = core.dtypes._dtype_to_string(outer)
    rt = core.dtypes._string_to_dtype(s)
    rt_np = rt.np_type
    assert rt_np == outer
    assert outer.fields["flag"] == rt_np.fields["flag"]
    assert outer.fields["coord"] == rt_np.fields["coord"]
    udt = dtypes.register_anonymous(outer, "_NestedAlignPacked")
    assert udt.np_type == outer


def test_has_complex():
    """Only SuiteSparse has complex."""
    assert dtypes._supports_complex == suitesparse


def test_has_ss_attribute():
    if suitesparse:
        assert dtypes.ss is not None
    else:
        with pytest.raises(AttributeError):
            dtypes.ss


def test_dir():
    must_have = {"DataType", "lookup_dtype", "register_anonymous", "register_new", "ss", "unify"}
    must_have.update({"FP32", "FP64", "INT8", "INT16", "INT32", "INT64"})
    must_have.update({"BOOL", "UINT8", "UINT16", "UINT32", "UINT64"})
    if dtypes._supports_complex:
        must_have.update({"FC32", "FC64"})
    assert set(dir(dtypes)) & must_have == must_have


def _ml_dtypes_types():
    """Every numpy scalar type that ml_dtypes defines (bfloat16, float8_e4m3fn, int4, ...)."""
    return [
        typ
        for name in dir(ml_dtypes)
        if isinstance(typ := getattr(ml_dtypes, name), type) and issubclass(typ, np.generic)
    ]


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_storage_types():
    """Each ml_dtypes type is stored as the smallest built-in type that represents it."""
    storage_type = core.dtypes._ml_dtypes_storage_type
    expected = {
        "float": dtypes.FP32,
        "int": dtypes.INT8,
        "uint": dtypes.UINT8,
        # The backend without complex types has nowhere to store complex32 or bcomplex32
        "complex": dtypes.FC32 if dtypes._supports_complex else None,
    }
    typs = _ml_dtypes_types()
    assert ml_dtypes.bfloat16 in typs
    assert ml_dtypes.int4 in typs
    for typ in typs:
        name = typ.__name__
        if "complex" in name:
            kind = "complex"
        elif "int" in name:
            kind = "uint" if name.startswith("uint") else "int"
        else:
            kind = "float"
        assert storage_type(np.dtype(typ)) is expected[kind], name
    # numpy's float16 stays a UDT (docs/technical_notes/udt_types.rst)
    assert storage_type(np.dtype(np.float16)) is None
    assert storage_type(None) is None

    np_type = core.dtypes._ml_dtypes_np_type
    bf16 = np.dtype(ml_dtypes.bfloat16)
    assert np_type(ml_dtypes.bfloat16) == bf16
    assert np_type(bf16) == bf16
    assert np_type("bfloat16") == bf16
    for not_ml in [None, "FP32", dtypes.FP32, np.float32, "float32", int, {"x": int}]:
        assert np_type(not_ml) is None, not_ml


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.skipif("not supports_udfs")
def test_ml_dtypes_complex_without_complex_types(monkeypatch):
    """Without complex types, complex32 and bcomplex32 are unknown dtypes, as numpy's are.

    That is the suitesparse-vanilla backend, imitated here on either one. They have no
    built-in type to be stored in, and with Numba they cannot be UDTs either.
    """
    monkeypatch.setattr(core.dtypes, "_supports_complex", False)
    for typ in [ml_dtypes.complex32, ml_dtypes.bcomplex32]:
        assert core.dtypes._ml_dtypes_storage_type(np.dtype(typ)) is None
        with pytest.raises(ValueError, match="Unknown dtype") as exc_info:
            lookup_dtype(typ)
        assert "stored as" not in str(exc_info.value)


def test_dtype_to_string_of_a_dtype_numpy_cannot_name():
    """A dtype numpy reads back neither by its ``str`` nor by its name still gets a string.

    It is the layout fallback, as before ml_dtypes' names were looked up. numpy's own test
    dtype ``rational`` is one: its ``str`` is "<V8", and "rational" is no name numpy knows.
    """
    rational = pytest.importorskip("numpy._core._rational_tests").rational
    np_type = np.dtype(rational)
    expected = repr(core.dtypes._dtype_to_explicit_dict(np_type))
    assert core.dtypes._dtype_to_string(np_type) == expected


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_every_value_round_trips():
    """A Vector stores every value of each ml_dtypes type exactly and returns it unchanged.

    ``from_dense`` stores the values as numpy converts them to the built-in type, and
    ``to_dense(dtype=...)`` converts them back unchanged: the same bits in the built-in
    type, NaN payloads aside. The complex types take every value of each half.
    """
    for typ in _ml_dtypes_types():
        with np.errstate(invalid="ignore"):  # numpy warns on a signaling NaN of float16
            _check_every_value_round_trips(typ)


def _check_every_value_round_trips(typ):
    """Check ``test_ml_dtypes_every_value_round_trips`` for one type."""
    np_type = np.dtype(typ)
    storage = core.dtypes._ml_dtypes_storage_type(np_type)
    if storage is None:
        return  # complex32 or bcomplex32 where there are no complex types
    if np_type.itemsize < 4:
        raw = np.arange(256**np_type.itemsize, dtype=f"u{np_type.itemsize}")
    else:
        half = np.arange(2**16, dtype=np.uint16)
        raw = np.stack([half, half[::-1]], axis=-1).ravel()
    values = raw.view(np_type)
    v = gb.Vector.from_dense(values)
    assert v.dtype == storage, typ
    expected = values.astype(storage.np_type)
    stored = v.to_dense()
    bits = f"u{storage.np_type.itemsize}"
    assert (stored.view(bits) == expected.view(bits)).all(), typ
    back = v.to_dense(dtype=typ)
    assert back.dtype == np_type
    nan = np.isnan(expected) if expected.dtype.kind in "fc" else np.zeros(expected.size, bool)
    assert (back.astype(storage.np_type).view(bits) == expected.view(bits))[~nan].all(), typ
    assert np.isnan(back.astype(storage.np_type))[nan].all(), typ


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.parametrize("name", ["bfloat16", "float8_e4m3fn", "float8_e5m2", "int4", "uint4"])
def test_ml_dtypes_values_become_builtin(name):
    """Arrays, lists and scalars of an ml_dtypes type make objects of the built-in type.

    float8_e5m2 has numpy kind "f" and the others kind "V", so both kinds are covered.
    """
    np_type = np.dtype(getattr(ml_dtypes, name))
    storage = core.dtypes._ml_dtypes_storage_type(np_type)
    values = np.array([1, 2, 0, 3], np_type)
    v = gb.Vector.from_dense(values)
    assert v.dtype == storage
    assert v.to_dense().tolist() == [1, 2, 0, 3]
    assert gb.Vector.from_dense(values, missing_value=values[2]).to_coo()[0].tolist() == [0, 1, 3]
    expected = gb.Vector.from_coo([0, 2], [1, 2], storage)
    assert gb.Vector.from_coo([0, 2], values[:2]).isequal(expected, check_dtype=True)
    assert gb.Vector.from_coo([0, 2], list(values[:2])).isequal(expected, check_dtype=True)
    assert gb.Vector.from_dict({0: values[0], 2: values[1]}).isequal(expected, check_dtype=True)
    assert gb.Vector.from_coo([0, 2], values[1]).dtype == storage  # one value at each index
    assert gb.Vector.from_scalar(values[1], 2).dtype == storage

    A = gb.Matrix.from_dense(values.reshape(2, 2), missing_value=0)  # [[1, 2], [0, 3]]
    expected = gb.Matrix.from_coo([0, 0, 1], [0, 1, 1], [1, 2, 3], storage)
    assert A.isequal(expected, check_dtype=True)
    assert gb.Matrix.from_coo([0, 0, 1], [0, 1, 1], values[[0, 1, 3]]).isequal(
        expected, check_dtype=True
    )
    assert gb.Matrix.from_csr([0, 2, 3], [0, 1, 1], values[[0, 1, 3]]).isequal(
        expected, check_dtype=True
    )
    # Extra dimensions infer an array UDT, as for values of the built-in type
    array, dtype = values_to_numpy_buffer(values.reshape(2, 2), subarray_after=1)
    assert array.dtype == storage.np_type
    assert dtype.np_type == np.dtype((storage.np_type, (2,)))

    s = gb.Scalar.from_value(values[1])
    assert s.dtype == storage
    assert s.value == 2
    w = gb.Vector.from_coo([0, 1], [5, 6], storage)
    w[0] = values[3]
    assert w[0].new().value == 3
    assert (
        (w + values[1]).new().isequal(gb.Vector.from_coo([0, 1], [5, 8], storage), check_dtype=True)
    )


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.skipif("not suitesparse")
def test_ml_dtypes_ss_import():
    """``ss.import_*`` stores ml_dtypes values as the built-in type and leaves the array alone.

    With ``take_ownership=True``, GraphBLAS takes the converted copy, not the caller's array.
    """
    bf16 = np.dtype(ml_dtypes.bfloat16)
    v = gb.Vector.ss.import_full(np.array([1.5, -2, 0], bf16))
    assert v.dtype == dtypes.FP32
    assert v.to_dense().tolist() == [1.5, -2, 0]
    values = np.array([1.5, -2, 3], bf16)
    A = gb.Matrix.ss.import_csr(
        nrows=2,
        ncols=2,
        indptr=[0, 1, 3],
        col_indices=[0, 0, 1],
        values=values,
        take_ownership=True,
    )
    assert A.dtype == dtypes.FP32
    assert A.to_coo()[2].tolist() == [1.5, -2, 3]
    assert values.flags.owndata
    assert values.flags.writeable
    assert values.astype(np.float32).tolist() == [1.5, -2, 3]
    B = gb.Matrix.ss.import_fullc(np.array([[1, 2], [3, 4]], bf16))
    assert B.dtype == dtypes.FP32
    assert B.to_dense().tolist() == [[1, 2], [3, 4]]


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_export():
    """``dtype=`` an ml_dtypes type converts the values at the end, as numpy's astype does."""
    bf16 = np.dtype(ml_dtypes.bfloat16)
    values = np.array([1.1, 2.5, -3.3, 1e-40])  # all but 2.5 round as bfloat16

    def check(method, *args, **kwargs):
        """``method(..., dtype=bf16)`` returns the values ``method(...)`` returns, as bfloat16."""
        plain = method(*args, **kwargs)
        converted = method(*args, dtype=bf16, **kwargs)
        plain = plain if isinstance(plain, np.ndarray) else plain[-1]
        converted = converted if isinstance(converted, np.ndarray) else converted[-1]
        assert converted.dtype == bf16
        assert converted.shape == plain.shape
        assert (converted.view(np.uint16) == plain.astype(bf16).view(np.uint16)).all()

    v = gb.Vector.from_coo([0, 2, 3, 4], values, size=5)  # FP64
    converted = v.to_coo(dtype=ml_dtypes.bfloat16)[1]
    assert (converted.view(np.uint16) == values.astype(bf16).view(np.uint16)).all()
    check(v.to_coo)
    check(v.to_dense, fill_value=0)
    assert v.to_dense(fill_value=7, dtype=bf16)[1] == 7
    check(gb.Vector.from_dense(values).to_dense)
    check(gb.Vector.from_scalar(1.1, 3).to_dense)  # iso
    if suitesparse:
        check(v.ss.head, 2)  # fewer than nvals
        check(v.ss.head, 9)

    A = gb.Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], values)  # full, FP64
    for method in [A.to_coo, A.to_edgelist, A.to_csr, A.to_csc, A.to_dcsr, A.to_dcsc]:
        check(method)
    check(A.to_dense)
    check(A.T.to_coo)
    check(A.T.to_dense)
    del A[0, 1]
    check(A.to_dense, fill_value=0)
    if suitesparse:
        check(A.ss.head, 2)

    i8 = gb.Vector.from_coo([0, 1], [-8, 7], dtypes.INT8)
    int4 = i8.to_coo(dtype=ml_dtypes.int4)[1]
    assert int4.dtype == np.dtype(ml_dtypes.int4)
    assert int4.tolist() == [-8, 7]


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_are_not_graphblas_types():
    """An ml_dtypes type cannot be an object's dtype, and the error says what to do instead."""
    with pytest.raises(
        ValueError, match="GraphBLAS has no bfloat16 type. Values of it are stored as FP32"
    ):
        gb.Vector(ml_dtypes.bfloat16, 3)
    with pytest.raises(ValueError, match="GraphBLAS has no int4 type. .* as INT8"):
        gb.Vector.from_coo([0], [1], dtype=ml_dtypes.int4)
    with pytest.raises(ValueError, match=r"to_dense\(dtype=bfloat16\) or to_coo"):
        gb.Vector.from_coo([0], [1.5]).apply(gb.unary.identity).new(dtype="bfloat16")


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_lookup_finds_a_registered_udt(monkeypatch):
    """``lookup_dtype`` gives the UDT registered for an ml_dtypes type, by class or name.

    Only ``register_anonymous`` without Numba makes one, so a stand-in takes its place
    in the registry here.
    """
    typ = ml_dtypes.float8_e4m3b11fnuz
    stand_in = object()
    monkeypatch.setitem(core.dtypes._registry, np.dtype(typ), stand_in)
    assert lookup_dtype(typ) is stand_in
    assert lookup_dtype("float8_e4m3b11fnuz") is stand_in


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.skipif("supports_udfs")
def test_ml_dtypes_registered_as_udt_without_numba():
    """Without Numba, ``register_anonymous`` makes an ml_dtypes type an opaque UDT.

    ``lookup_dtype`` then finds that UDT by the type's name or class too, and an
    element stored in it keeps its bytes. Values of the type with no ``dtype=`` still
    make objects of the built-in type. This test registers a type no other test looks
    up, since a UDT stays registered.
    """
    typ = ml_dtypes.float8_e4m3fnuz
    udt = dtypes.register_anonymous(np.dtype(typ), "_MlFloat8e4m3fnuz")
    assert lookup_dtype(typ) is udt
    assert lookup_dtype("float8_e4m3fnuz") is udt
    values = np.array([1, 2], typ)
    assert gb.Vector.from_dense(values).dtype == dtypes.FP32
    v = gb.Vector(typ, 2)
    assert v.dtype is udt
    v[0] = values[0]
    v[1] = values[1]
    assert (v.to_coo()[1].view(np.uint8) == values.view(np.uint8)).all()


@pytest.mark.skipif("not ml_dtypes")
def test_ml_dtypes_udt_string_names_the_type():
    """A UDT of an ml_dtypes type is stored and serialized by the type's name.

    Its numpy ``str`` is a void type ("<V1" for float8_e3m4), which would read back as V1,
    or one numpy cannot read: "<f1" for float8_e5m2 and "<W4" for complex32.
    """
    np_type = np.dtype(ml_dtypes.float8_e3m4)
    assert np_type.str == "<V1"
    assert core.dtypes._dtype_to_string(np_type) == "float8_e3m4"
    for typ in _ml_dtypes_types():
        name = core.dtypes._dtype_to_string(np.dtype(typ))
        assert name == typ.__name__
        assert np.dtype(name) == np.dtype(typ)


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.skipif("supports_udfs")
@pytest.mark.skipif("not suitesparse")
def test_ml_dtypes_udt_serializes_without_numba():
    """A Vector of an ml_dtypes UDT deserializes with that UDT, as pickle keeps it.

    This test registers a type no other test looks up, since a UDT stays registered.
    """
    typ = ml_dtypes.float8_e3m4
    udt = dtypes.register_anonymous(np.dtype(typ), "_MlFloat8e3m4")
    assert core.dtypes._string_to_dtype(core.dtypes._dtype_to_string(udt)) is udt
    values = np.array([1.5, -2], typ)
    v = gb.Vector(udt, 3)
    v[0] = values[0]
    v[2] = values[1]
    w = gb.Vector.ss.deserialize(v.ss.serialize())
    assert w.dtype is udt
    assert w.to_coo()[0].tolist() == [0, 2]
    assert (w.to_coo()[1].view(np.uint8) == values.view(np.uint8)).all()


_ML_BLOB_SCRIPT = """
import sys
import numpy as np
import ml_dtypes
import graphblas as gb

udt = gb.dtypes.register_anonymous(np.dtype(ml_dtypes.bfloat16), "_MlBlobBfloat16")
v = gb.Vector(udt, 2)
v[0] = np.array(1.5, ml_dtypes.bfloat16)
with open(sys.argv[1], "wb") as f:
    f.write(v.ss.serialize().tobytes())
"""


@pytest.mark.skipif("not ml_dtypes")
@pytest.mark.skipif("not supports_udfs")
def test_ml_dtypes_udt_name_with_numba_says_why(tmp_path):
    """With Numba, the name of an ml_dtypes type gives ValueError: Numba cannot type it.

    That is also the error for a Vector of such a UDT, serialized without Numba, where
    Numba's NumbaNotImplementedError came out before. A C name numpy reads as a type Numba
    cannot type ("c", numpy's S1) gives ValueError too, which ``_resolve_serialized_dtype``
    catches to fall back on the blob's ``GrB_NAME``.
    """
    with pytest.raises(ValueError, match="UDT of bfloat16: Numba, which .* cannot type it"):
        core.dtypes._string_to_dtype("bfloat16")
    if np.dtype("c") not in core.dtypes._registry:  # pragma: no branch (another test's S1 UDT)
        # Once some test registers an S1 UDT, "c" finds it instead
        with pytest.raises(ValueError, match="cannot type it"):
            core.dtypes._string_to_dtype("c")
    if not suitesparse:
        return
    # A blob written in a process without Numba: hide it behind a module that fails to import
    blocker = tmp_path / "numba"
    blocker.mkdir()
    (blocker / "__init__.py").write_text('raise ModuleNotFoundError("numba blocked")\n')
    package_root = pathlib.Path(gb.__file__).resolve().parents[1]
    paths = [str(tmp_path), str(package_root), os.environ.get("PYTHONPATH")]
    blob = tmp_path / "bfloat16.blob"
    subprocess.run(
        [sys.executable, "-c", _ML_BLOB_SCRIPT, str(blob)],
        check=True,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths))),
    )
    data = np.frombuffer(blob.read_bytes(), np.uint8)
    with pytest.raises(ValueError, match="UDT of bfloat16: Numba"):
        gb.Vector.ss.deserialize(data)


def test_lookup_dtype_old_alias_when_warnings_are_errors():
    """A numpy alias that warns, such as "a4", gets lookup_dtype's ValueError under -W error.

    The check for an ml_dtypes type calls ``np.dtype`` first, and must not let the
    DeprecationWarning out in place of that error.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Unknown dtype"):
            lookup_dtype("a4")

import contextvars
import threading

import pytest

import graphblas as gb
from graphblas.core.formatting import CSS_STYLE
from graphblas.core.recorder import skip_record
from graphblas.exceptions import OutOfMemory

from .conftest import skip_on_emscripten

suitesparse = gb.backend == "suitesparse"


@pytest.fixture
def switch():
    return gb.Scalar.from_value(5)._is_cscalar


def test_recorder():
    A = gb.Matrix.from_coo([0, 1], [1, 1], [1, 2], name="A")
    B = gb.Matrix.from_coo([0, 1], [0, 1], [3, 4], name="B")
    with gb.Recorder() as rec:
        assert rec.is_recording
        C = A.mxm(B).new(name="C")
    assert not rec.is_recording
    with rec:
        assert rec.is_recording
        rec.start()  # no-op
        D = A.mxm(B.T, gb.semiring.min_plus).new(name="D")
        C(D.S) << A.T.ewise_mult(B)
    A.mxm(B).new(name="E")  # not recorded
    rec.stop()  # no-op

    assert len(rec.data) == 5
    assert list(rec) == [
        "GrB_Matrix_new(&C, GrB_INT64, 2, 2);",
        "GrB_mxm(C, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_INT64, A, B, NULL);",
        "GrB_Matrix_new(&D, GrB_INT64, 2, 2);",
        "GrB_mxm(D, NULL, NULL, GrB_MIN_PLUS_SEMIRING_INT64, A, B, GrB_DESC_T1);",
        "GrB_Matrix_eWiseMult_BinaryOp(C, D, NULL, GrB_TIMES_INT64, A, B, GrB_DESC_ST0);",
    ]
    rec.clear()
    assert not list(rec)


def test_record_novalue(switch):
    A = gb.Matrix(int, 3, 3, name="A")
    rec = gb.Recorder(start=True)
    A[0, 0].new(name="c")
    if switch:
        assert rec.data == ["GrB_Matrix_extractElement_INT64(&c, A, 0, 0);"]
    else:
        assert rec.data == [
            "GrB_Scalar_new(&c, GrB_INT64);",
            "GrB_Matrix_extractElement_Scalar(c, A, 0, 0);",
        ]
    rec.stop()


def test_record_only_after_start():
    A = gb.Matrix(int, 3, 3, name="A")
    rec = gb.Recorder(start=False)
    assert not rec.is_recording
    A.dup(name="B")
    assert rec.data == []
    with rec:
        assert rec.is_recording
        A.dup(name="C")
    assert not rec.is_recording
    assert rec.data == ["GrB_Matrix_dup(&C, A);"]


def test_record_scalars(switch):
    A = gb.Matrix(int, 3, 3, name="A")
    with gb.Recorder() as rec:
        A[0, 0] = 5
        A.apply(gb.binary.lt, right=10).new(name="B")
    if switch:
        assert list(rec) == [
            # assign
            "GrB_Scalar_new(&s_temp, GrB_INT64);",
            "GrB_Scalar_setElement_INT64(s_temp, 5);",
            "GrB_Matrix_setElement_Scalar(A, s_temp, 0, 0);",
            # apply
            "GrB_Scalar_new(&s_temp, GrB_INT64);",
            "GrB_Scalar_setElement_INT64(s_temp, 10);",
            "GrB_Matrix_new(&B, GrB_BOOL, 3, 3);",
            "GrB_Matrix_apply_BinaryOp2nd_Scalar(B, NULL, NULL, GrB_LT_INT64, A, s_temp, NULL);",
        ]
    else:
        assert list(rec) == [
            "GrB_Matrix_setElement_INT64(A, 5, 0, 0);",
            "GrB_Matrix_new(&B, GrB_BOOL, 3, 3);",
            "GrB_Matrix_apply_BinaryOp2nd_INT64(B, NULL, NULL, GrB_LT_INT64, A, 10, NULL);",
        ]


def test_record_repr(switch):
    A = gb.Matrix(int, 3, 3, name="A")
    rec = gb.Recorder(start=True)
    A[0, 0].new(name="c0")
    if switch:
        assert repr(rec) == (
            "gb.Recorder (recording)\n"
            "-----------------------\n"
            "  GrB_Matrix_extractElement_INT64(&c0, A, 0, 0);"
        )
    else:
        assert repr(rec) == (
            "gb.Recorder (recording)\n"
            "-----------------------\n"
            "  GrB_Scalar_new(&c0, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c0, A, 0, 0);"
        )
    rec.stop()
    if switch:
        assert repr(rec) == (
            "gb.Recorder (not recording)\n"
            "---------------------------\n"
            "  GrB_Matrix_extractElement_INT64(&c0, A, 0, 0);"
        )
    else:
        assert repr(rec) == (
            "gb.Recorder (not recording)\n"
            "---------------------------\n"
            "  GrB_Scalar_new(&c0, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c0, A, 0, 0);"
        )
    rec.start()
    rec.max_rows = 10
    for i in range(1, 20):
        A[0, 0].new(name=f"c{i}")
    n = len(rec.data) - rec.max_rows
    if switch:
        assert repr(rec) == (
            "gb.Recorder (recording)\n"
            "-----------------------\n"
            "  GrB_Matrix_extractElement_INT64(&c0, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c1, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c2, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c3, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c4, A, 0, 0);\n"
            "\n"
            f"  // {n} rows not shown; set `recorder.max_rows` attribute to show more (or less)\n"
            "\n"
            "  GrB_Matrix_extractElement_INT64(&c15, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c16, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c17, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c18, A, 0, 0);\n"
            "  GrB_Matrix_extractElement_INT64(&c19, A, 0, 0);"
        )
    else:
        assert repr(rec) == (
            "gb.Recorder (recording)\n"
            "-----------------------\n"
            "  GrB_Scalar_new(&c0, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c0, A, 0, 0);\n"
            "  GrB_Scalar_new(&c1, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c1, A, 0, 0);\n"
            "  GrB_Scalar_new(&c2, GrB_INT64);\n"
            "\n"
            f"  // {n} rows not shown; set `recorder.max_rows` attribute to show more (or less)\n"
            "\n"
            "  GrB_Matrix_extractElement_Scalar(c17, A, 0, 0);\n"
            "  GrB_Scalar_new(&c18, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c18, A, 0, 0);\n"
            "  GrB_Scalar_new(&c19, GrB_INT64);\n"
            "  GrB_Matrix_extractElement_Scalar(c19, A, 0, 0);"
        )
    rec.stop()


def test_record_repr_markdown(switch):
    A = gb.Matrix(int, 3, 3, name="A")
    rec = gb.Recorder()
    rec.start()
    A[0, 0].new(name="c")
    if switch:
        text = "GrB_Matrix_extractElement_INT64(&c, A, 0, 0);\n"
    else:
        text = "GrB_Scalar_new(&c, GrB_INT64);\nGrB_Matrix_extractElement_Scalar(c, A, 0, 0);\n"
    assert rec._repr_markdown_() == (
        "<div>\n"
        f"{CSS_STYLE}\n"
        '<details open class="gb-arg-details">\n'
        '<summary class="gb-arg-summary">\n'
        '<table class="gb-info-table" style="display: inline-block; vertical-align: middle;">\n'
        "<tr><td>\n"
        "<tt>gb.Recorder</tt>\n"
        '<div style="height: 12px; width: 12px; display: inline-block; vertical-align: middle; '
        'margin-left: 2px; background-color: red; border-radius: 50%;"></div>\n'
        "</td></tr>\n"
        "</table>\n"
        "</summary>\n"
        '<blockquote class="gb-expr-blockquote" style="margin-left: -8px;">\n'
        "\n"
        "```C\n"
        f"{text}"
        "```\n"
        "</blockquote>\n"
        "</details>\n"
        "</div>"
    )
    rec.stop()
    if switch:
        text = "GrB_Matrix_extractElement_INT64(&c, A, 0, 0);\n"
    else:
        text = "GrB_Scalar_new(&c, GrB_INT64);\nGrB_Matrix_extractElement_Scalar(c, A, 0, 0);\n"
    assert rec._repr_markdown_() == (
        "<div>\n"
        f"{CSS_STYLE}\n"
        '<details open class="gb-arg-details">\n'
        '<summary class="gb-arg-summary">\n'
        '<table class="gb-info-table" style="display: inline-block; vertical-align: middle;">\n'
        "<tr><td>\n"
        "<tt>gb.Recorder</tt>\n"
        '<div style="height: 12px; width: 12px; display: inline-block; vertical-align: middle; '
        'margin-left: 2px; border-right: 5px solid gray; border-left: 5px solid gray;"></div>\n'
        "</td></tr>\n"
        "</table>\n"
        "</summary>\n"
        '<blockquote class="gb-expr-blockquote" style="margin-left: -8px;">\n'
        "\n"
        "```C\n"
        f"{text}"
        "```\n"
        "</blockquote>\n"
        "</details>\n"
        "</div>"
    )


def test_record_repr_html():
    A = gb.Matrix(int, 3, 3, name="A")
    with gb.Recorder() as rec:
        A[0, 0].new(name="c")
    try:
        import IPython  # noqa: F401
    except ImportError:
        with pytest.raises(NotImplementedError):
            rec._repr_html_()
    else:  # pragma: no cover (import)
        assert isinstance(rec._repr_html_(), str)


@skip_on_emscripten(
    "GraphBLAS truncates the size of a 4 GiB or larger request to 32 bits and crashes, "
    "instead of raising OutOfMemory"
)
def test_record_failed_call():
    BIG = gb.Vector(int, size=2**55)
    small = gb.Vector(int, size=2**55)
    BIG[:] = 1
    small[0] = 2
    with gb.Recorder() as rec:
        try:
            BIG.ewise_add(small).new()
        except OutOfMemory:
            pass
    assert "ERROR: OutOfMemory" in rec.data[-1]


@skip_on_emscripten("no threads")
def test_repr_in_two_threads_at_once():
    """Each thread skips recording for its own ``repr`` only.

    With one state for all threads, a ``repr`` that ended during that of another thread
    raised ValueError, and what the other thread recorded was lost.
    """
    v = gb.Vector.from_coo([0, 1], [1, 2], name="v")
    expected = repr(v), v._repr_html_()
    results = []

    def run():
        with gb.Recorder() as rec:
            v.dup(name="w")
            results.append((repr(v), v._repr_html_()))
            v.dup(name="x")
        results.append(rec.data)

    thread = threading.Thread(target=run)
    with skip_record():  # as during a ``repr`` in this thread
        thread.start()
        thread.join()
    assert results[0] == expected
    assert len(results[1]) == 2  # the two dups, and nothing from repr


@pytest.mark.skipif("not suitesparse")
def test_ss_record_inner(switch):
    v = gb.Vector.from_coo([0, 1, 2], 1, size=3)
    with gb.Recorder() as rec:
        (v @ v).new(name="s_0")
    if switch:
        assert repr(rec) == (
            "gb.Recorder (not recording)\n"
            "---------------------------\n"
            "  GrB_Vector_new(&v_1, GrB_INT64, 1);\n"
            "  GrB_vxm(v_1, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_INT64, v_0, "
            "(GrB_Matrix)v_0, NULL);\n"
            "  GrB_Vector_extractElement_INT64(&s_temp, v_1, 0);"
        )
    else:
        assert repr(rec) == (
            "gb.Recorder (not recording)\n"
            "---------------------------\n"
            "  GrB_Scalar_new(&s_0, GrB_INT64);\n"
            "  GrB_vxm((GrB_Vector)s_0, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_INT64, v_0, "
            "(GrB_Matrix)v_0, NULL);"
        )


def _in_thread(func):
    thread = threading.Thread(target=func)
    thread.start()
    thread.join()


def _check_stopped(*recorders):
    """Check that nothing records any more, here or in another thread."""
    from graphblas.core import base

    counts = [len(rec.data) for rec in recorders]
    gb.Vector(int, 3)
    _in_thread(lambda: gb.Vector(int, 3))
    assert [len(rec.data) for rec in recorders] == counts
    assert not any(rec.is_recording for rec in recorders)
    # so the fast paths are on again (unless the tests run with ``--record``)
    assert base._recorder.get(base._prev_recorder) not in recorders


@skip_on_emscripten("no threads")
def test_stop_outer_recorder_first():
    a = gb.Recorder()
    b = gb.Recorder()
    a.stop()
    gb.Vector(int, 3)
    assert not a.data
    assert len(b.data) == 1
    b.stop()
    _check_stopped(a, b)


@skip_on_emscripten("no threads")
@pytest.mark.parametrize("nested", [False, True])
def test_stopped_recorder_hands_calls_to_the_running_one(nested):
    """The next call goes to the outer Recorder, or else to one of another thread.

    Regression: with an outer one, it went to the other thread's too.
    """
    A = gb.Matrix(int, 4, 2, name="A")
    outer = gb.Recorder(start=False)
    others = []

    def run():
        if nested:
            outer.start()
        stopped = gb.Recorder()
        _in_thread(stopped.stop)
        _in_thread(lambda: others.append(gb.Recorder()))
        expected, unused = (outer, others[0]) if nested else (others[0], outer)
        A.dup(name="B")
        assert expected.data == ["GrB_Matrix_dup(&B, A);"]
        if suitesparse:
            # ``split`` first records the declaration of an array, which is no GraphBLAS call
            expected.clear()
            stopped.start()
            _in_thread(stopped.stop)
            others[0].start()
            A.ss.split([2, 2])
            declaration, call = expected.data[:2]
            assert declaration == "GrB_Matrix tiles[2];"
            assert call.startswith("GxB_Matrix_split(tiles, 2, 1, ")
        assert not stopped.data
        assert not unused.data
        others[0].stop()
        outer.stop()

    contextvars.Context().run(run)  # An empty context: ``--record`` starts a Recorder in this one
    _check_stopped(outer, *others)


@skip_on_emscripten("no threads")
def test_recorders_overlap_in_two_threads():
    started = threading.Event()
    stopped = threading.Event()
    recorders = []

    def run():
        with gb.Recorder() as rec:
            recorders.append(rec)
            started.set()
            assert stopped.wait(30)

    with gb.Recorder() as outer:  # goes on, and then records for other threads again
        with gb.Recorder() as rec:
            thread = threading.Thread(target=run)
            thread.start()
            assert started.wait(30)
        stopped.set()
        thread.join()
        _in_thread(lambda: gb.Vector(int, 3))
        assert len(outer.data) == 1
        assert not rec.data
    _check_stopped(outer, rec, *recorders)


@skip_on_emscripten("no threads")
@pytest.mark.parametrize("run", [_in_thread, lambda func: contextvars.copy_context().run(func)])
def test_stop_recorder_in_another_context(run):
    """Such as in another thread, or in the notebook cell after one that has ``await``."""
    rec = gb.Recorder()
    gb.Vector(int, 3)
    run(rec.stop)
    assert not rec.is_recording
    assert len(rec.data) == 1
    _check_stopped(rec)
    rec.start()
    gb.Vector(int, 3)
    rec.stop()
    assert len(rec.data) == 2
    _check_stopped(rec)


@skip_on_emscripten("no threads")
def test_stop_recorder_during_call_in_another_thread():
    in_record = threading.Event()
    stopped = threading.Event()

    class SlowList(list):
        def append(self, item):
            super().append(item)
            in_record.set()
            assert stopped.wait(30)

    rec = gb.Recorder()
    rec.data = SlowList()
    thread = threading.Thread(target=lambda: gb.Vector(int, 3))
    thread.start()
    assert in_record.wait(30)
    rec.stop()
    stopped.set()
    thread.join()
    assert len(rec.data) == 1
    _check_stopped(rec)

import builtins
import contextlib
import types

import numpy as np
import pytest

from graphblas import backend, dtypes, unary
from graphblas.core import formatting
from graphblas.core.formatting import CSS_STYLE

from .conftest import autocompute

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)

try:
    import pandas as pd
except ImportError:  # pragma: no cover (import)
    pd = None


if backend != "suitesparse":
    pytest.skip("Formatting tests only work with suitesparse backend", allow_module_level=True)


def repr_html(x):
    return x._repr_html_()


def _printer(text, name, repr_name, indent):
    to_print = []
    _print = to_print.append
    indent = " " * indent
    _print(f"{indent}assert {repr_name}({name}) == (")
    lines = text.split("\n")
    prev_line = ""
    count = 0
    in_style = False
    is_style = False
    for line in lines[:-1]:
        if in_style:
            if line.startswith("</style>"):
                # line = f"f'{{CSS_STYLE}}'"
                in_style = False
                is_style = True
            else:
                continue  # FLAKY COVERAGE
        if repr_name == "repr_html" and line.startswith("<style>"):
            prev_line = prev_line[:-1]  # remove "\n"
            in_style = True
            continue

        line = line + "\n"
        if line == prev_line:
            count += 1
        else:
            if count == 1:
                _print(f"{indent}    {prev_line!r}")
            elif count > 1:
                if to_print[-1][-1] == "+":
                    _print(f"{indent}    {prev_line!r} * {count} +")
                else:
                    _print(f"{indent}  + {prev_line!r} * {count} +")
            if is_style:
                _print(f"{indent}   f'{{CSS_STYLE}}'")
                count = 0
                is_style = False
            else:
                count = 1
            prev_line = line
    if count == 1:
        _print(f"{indent}    {prev_line!r}")
    elif count > 1:  # pragma: no cover
        _print(f"{indent}    {prev_line!r} * {count}")
    _print(f"{indent}    {lines[-1]!r}")
    _print(f"{indent})")
    print("\n".join(to_print))


def repr_printer(x, name="", indent=4):
    return _printer(repr(x), name, "repr", indent)


def html_printer(x, name="", indent=4):
    return _printer(repr_html(x), name, "repr_html", indent)


@contextlib.contextmanager
def display_options(*args):
    """Set display options as ``pd.option_context`` does, with or without pandas.

    The renderer reads pandas' display options when pandas is installed and its own
    copy of their defaults otherwise. Setting both lets a test expect the same output
    in either environment.
    """
    with pytest.MonkeyPatch.context() as mp:
        for key, val in zip(args[::2], args[1::2], strict=True):
            mp.setitem(formatting._DISPLAY_DEFAULTS, key.removeprefix("display."), val)
        with pd.option_context(*args) if pd is not None else contextlib.nullcontext():
            yield


@pytest.fixture(autouse=True)
def _rowwise_matrices():
    """Store new matrices by row, as the expected reprs assume, whatever the session sets."""
    import graphblas as gb

    if backend != "suitesparse":
        yield
        return
    prev = gb.ss.config["format"]
    gb.ss.config["format"] = "by_row"
    try:
        yield
    finally:
        gb.ss.config["format"] = prev


@pytest.fixture(autouse=True)
def _stable_repr_width(monkeypatch):
    """Set the terminal width to the 80 columns that the expected reprs assume.

    pandas fits Matrix and Vector reprs to the terminal width; see the ``COLUMNS``
    comment in conftest.py.
    """
    monkeypatch.setenv("COLUMNS", "80")


@pytest.fixture
def A():
    return Matrix.from_coo([0, 0, 0], [0, 2, 4], [0, 1, 2], nrows=1, ncols=5, name="A_1")


@pytest.fixture
def B():
    return Matrix.from_coo([0, 2, 4], [0, 0, 0], [10, 20, 30], nrows=5, ncols=1, name="B_1")


@pytest.fixture
def C():
    return Matrix.from_coo(
        [0, 9, 60, 69, 0, 9, 60, 69],
        [4, 4, 4, 4, 72, 72, 72, 72],
        [0, 2, 3, 4, 5, 6, 7, 8],
        nrows=70,
        ncols=77,
        name="C",
    )


@pytest.fixture
def D():
    return Matrix.from_coo(
        [0, 9, 60, 69],
        [4, 4, 4, 4],
        [True, False, True, False],
        nrows=70,
        name="D_skinny_in_one_dim",
    )


@pytest.fixture
def v():
    return Vector.from_coo([0, 2, 4], [0.0, 1.1, 2.2], name="v")


@pytest.fixture
def w():
    return Vector.from_coo([0, 5, 64, 69], [1, 2, 3, 4], size=77, name="w")


@pytest.fixture
def s():
    return Scalar.from_value(42, name="s_1")


@pytest.fixture
def t():
    return Scalar(int, name="t")


def test_no_pandas_repr(A, C, v, w):
    # The repr does not need pandas: with pandas marked absent, the output is
    # byte-identical to the output with pandas, data grid and all. (Without pandas
    # installed, both take the same path, which this still tests.)
    objs = [A, A.T, C, C.S, ~C.V, v, v.S, ~w.V, w]
    expected = [repr(x) for x in objs]
    has_pandas_prev = formatting.has_pandas
    formatting.has_pandas = False
    try:
        actual = [repr(x) for x in objs]
    finally:
        formatting.has_pandas = has_pandas_prev
    assert actual == expected
    # The data grid is rendered, not only the header
    lines = repr(A).split("\n")
    assert lines[2].startswith("----")
    assert lines[-1] == "0  0    1    2"


def test_matrix_repr_small(A, B):
    repr_printer(A, "A")
    assert repr(A) == (
        '"A_1"      nvals  nrows  ncols  dtype   format\n'
        "gb.Matrix      3      1      5  INT64  bitmapr\n"
        "----------------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  0    1    2"
    )
    repr_printer(B, "B")
    assert repr(B) == (
        '"B_1"      nvals  nrows  ncols  dtype   format\n'
        "gb.Matrix      3      5      1  INT64  bitmapc\n"
        "----------------------------------------------\n"
        "    0\n"
        "0  10\n"
        "1    \n"
        "2  20\n"
        "3    \n"
        "4  30"
    )
    repr_printer(B.T, "B.T")
    assert repr(B.T) == (
        '"B_1.T"              nvals  nrows  ncols  dtype   format\n'
        "gb.TransposedMatrix      3      1      5  INT64  bitmapr\n"
        "--------------------------------------------------------\n"
        "    0 1   2 3   4\n"
        "0  10    20    30"
    )


def test_matrix_mask_repr_small(A):
    repr_printer(A.S, "A.S")
    assert repr(A.S) == (
        '"A_1.S"         nvals  nrows  ncols  dtype   format\n'
        "StructuralMask\n"
        "of gb.Matrix        3      1      5  INT64  bitmapr\n"
        "---------------------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  1    1    1"
    )
    repr_printer(A.V, "A.V")
    assert repr(A.V) == (
        '"A_1.V"       nvals  nrows  ncols  dtype   format\n'
        "ValueMask   \n"
        "of gb.Matrix      3      1      5  INT64  bitmapr\n"
        "-------------------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  0    1    1"
    )
    repr_printer(~A.S, "~A.S")
    assert repr(~A.S) == (
        '"~A_1.S"                    nvals  nrows  ncols  dtype   format\n'
        "ComplementedStructuralMask\n"
        "of gb.Matrix                    3      1      5  INT64  bitmapr\n"
        "---------------------------------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  0    0    0"
    )
    repr_printer(~A.V, "~A.V")
    assert repr(~A.V) == (
        '"~A_1.V"               nvals  nrows  ncols  dtype   format\n'
        "ComplementedValueMask\n"
        "of gb.Matrix               3      1      5  INT64  bitmapr\n"
        "----------------------------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  1    0    0"
    )


@pytest.mark.skipif("not pd")
def test_matrix_repr_large(C, D):
    with pd.option_context("display.max_columns", 24, "display.width", 100):
        repr_printer(C, "C", indent=8)
        assert repr(C) == (
            '"C"        nvals  nrows  ncols  dtype    format\n'
            "gb.Matrix      8     70     77  INT64  hypercsr\n"
            "-----------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "0               0                       ...                       5            \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4                                       ...                                    \n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "65                                      ...                                    \n"
            "66                                      ...                                    \n"
            "67                                      ...                                    \n"
            "68                                      ...                                    \n"
            "69              4                       ...                       8            "
        )
        repr_printer(C.T, "C.T", indent=8)
        assert repr(C.T) == (
            '"C.T"                nvals  nrows  ncols  dtype    format\n'
            "gb.TransposedMatrix      8     77     70  INT64  hypercsc\n"
            "---------------------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 58 59 60 61 62 63 64 65 66 67 68 69\n"
            "0                                       ...                                    \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4   0                          2        ...        3                          4\n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "72  5                          6        ...        7                          8\n"
            "73                                      ...                                    \n"
            "74                                      ...                                    \n"
            "75                                      ...                                    \n"
            "76                                      ...                                    "
        )
        repr_printer(D, "D", indent=8)
        assert repr(D) == (
            '"D_skinny_in_one_dim"  nvals  nrows  ncols  dtype    format\n'
            "gb.Matrix                  4     70      5   BOOL  hypercsr\n"
            "-----------------------------------------------------------\n"
            "   0  1  2  3       4\n"
            "0                True\n"
            "1                    \n"
            "2                    \n"
            "3                    \n"
            "4                    \n"
            ".. .. .. .. ..    ...\n"
            "65                   \n"
            "66                   \n"
            "67                   \n"
            "68                   \n"
            "69              False"
        )
        repr_printer(D.T, "D.T", indent=8)
        assert repr(D.T) == (
            '"D_skinny_in_one_dim.T"  nvals  nrows  ncols  dtype    format\n'
            "gb.TransposedMatrix          4      5     70   BOOL  hypercsc\n"
            "-------------------------------------------------------------\n"
            "     0  1  2  3  4  5  6  7  8      9  10 11  ... 58 59    60 61 62 63 64 65 66 67 68     69\n"
            "0                                             ...                                           \n"
            "1                                             ...                                           \n"
            "2                                             ...                                           \n"
            "3                                             ...                                           \n"
            "4  True                          False        ...        True                          False"
        )


@pytest.mark.skipif("not pd")
def test_matrix_mask_repr_large(C):
    with pd.option_context("display.max_columns", 24, "display.width", 100):
        repr_printer(C.S, "C.S", indent=8)
        assert repr(C.S) == (
            '"C.S"           nvals  nrows  ncols  dtype    format\n'
            "StructuralMask\n"
            "of gb.Matrix        8     70     77  INT64  hypercsr\n"
            "----------------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "0               1                       ...                       1            \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4                                       ...                                    \n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "65                                      ...                                    \n"
            "66                                      ...                                    \n"
            "67                                      ...                                    \n"
            "68                                      ...                                    \n"
            "69              1                       ...                       1            "
        )
        repr_printer(C.V, "C.V", indent=8)
        assert repr(C.V) == (
            '"C.V"         nvals  nrows  ncols  dtype    format\n'
            "ValueMask   \n"
            "of gb.Matrix      8     70     77  INT64  hypercsr\n"
            "--------------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "0               0                       ...                       1            \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4                                       ...                                    \n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "65                                      ...                                    \n"
            "66                                      ...                                    \n"
            "67                                      ...                                    \n"
            "68                                      ...                                    \n"
            "69              1                       ...                       1            "
        )
        repr_printer(~C.S, "~C.S", indent=8)
        assert repr(~C.S) == (
            '"~C.S"                      nvals  nrows  ncols  dtype    format\n'
            "ComplementedStructuralMask\n"
            "of gb.Matrix                    8     70     77  INT64  hypercsr\n"
            "----------------------------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "0               0                       ...                       0            \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4                                       ...                                    \n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "65                                      ...                                    \n"
            "66                                      ...                                    \n"
            "67                                      ...                                    \n"
            "68                                      ...                                    \n"
            "69              0                       ...                       0            "
        )
        repr_printer(~C.V, "~C.V", indent=8)
        assert repr(~C.V) == (
            '"~C.V"                 nvals  nrows  ncols  dtype    format\n'
            "ComplementedValueMask\n"
            "of gb.Matrix               8     70     77  INT64  hypercsr\n"
            "-----------------------------------------------------------\n"
            "   0  1  2  3  4  5  6  7  8  9  10 11  ... 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "0               1                       ...                       0            \n"
            "1                                       ...                                    \n"
            "2                                       ...                                    \n"
            "3                                       ...                                    \n"
            "4                                       ...                                    \n"
            ".. .. .. .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. .. .. ..\n"
            "65                                      ...                                    \n"
            "66                                      ...                                    \n"
            "67                                      ...                                    \n"
            "68                                      ...                                    \n"
            "69              0                       ...                       0            "
        )


def test_vector_repr_small(v):
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3     5   FP64  bitmap\n"
        "-------------------------------------\n"
        "index    0 1    2 3    4\n"
        "value  0.0    1.1    2.2"
    )


@pytest.mark.skipif("not pd")
def test_vector_repr_large(w):
    with pd.option_context("display.max_columns", 26, "display.width", 100):
        repr_printer(w, "w", indent=8)
        assert repr(w) == (
            '"w"        nvals  size  dtype  format\n'
            "gb.Vector      4    77  INT64  bitmap\n"
            "-------------------------------------\n"
            "index 0  1  2  3  4  5  6  7  8  9  10 11 12  ... 64 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "value  1              2                       ...  3              4                     "
        )


def test_vector_mask_repr_small(v):
    repr_printer(v.S, "v.S")
    assert repr(v.S) == (
        '"v.S"           nvals  size  dtype  format\n'
        "StructuralMask\n"
        "of gb.Vector        3     5   FP64  bitmap\n"
        "------------------------------------------\n"
        "index  0 1  2 3  4\n"
        "value  1    1    1"
    )
    repr_printer(v.V, "v.V")
    assert repr(v.V) == (
        '"v.V"         nvals  size  dtype  format\n'
        "ValueMask   \n"
        "of gb.Vector      3     5   FP64  bitmap\n"
        "----------------------------------------\n"
        "index  0 1  2 3  4\n"
        "value  0    1    1"
    )
    repr_printer(~v.S, "~v.S")
    assert repr(~v.S) == (
        '"~v.S"                      nvals  size  dtype  format\n'
        "ComplementedStructuralMask\n"
        "of gb.Vector                    3     5   FP64  bitmap\n"
        "------------------------------------------------------\n"
        "index  0 1  2 3  4\n"
        "value  0    0    0"
    )
    repr_printer(~v.V, "~v.V")
    assert repr(~v.V) == (
        '"~v.V"                 nvals  size  dtype  format\n'
        "ComplementedValueMask\n"
        "of gb.Vector               3     5   FP64  bitmap\n"
        "-------------------------------------------------\n"
        "index  0 1  2 3  4\n"
        "value  1    0    0"
    )


@pytest.mark.skipif("not pd")
def test_vector_mask_repr_large(w):
    with pd.option_context("display.max_columns", 26, "display.width", 100):
        repr_printer(w.S, "w.S", indent=8)
        assert repr(w.S) == (
            '"w.S"           nvals  size  dtype  format\n'
            "StructuralMask\n"
            "of gb.Vector        4    77  INT64  bitmap\n"
            "------------------------------------------\n"
            "index 0  1  2  3  4  5  6  7  8  9  10 11 12  ... 64 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "value  1              1                       ...  1              1                     "
        )
        repr_printer(w.V, "w.V", indent=8)
        assert repr(w.V) == (
            '"w.V"         nvals  size  dtype  format\n'
            "ValueMask   \n"
            "of gb.Vector      4    77  INT64  bitmap\n"
            "----------------------------------------\n"
            "index 0  1  2  3  4  5  6  7  8  9  10 11 12  ... 64 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "value  1              1                       ...  1              1                     "
        )
        repr_printer(~w.S, "~w.S", indent=8)
        assert repr(~w.S) == (
            '"~w.S"                      nvals  size  dtype  format\n'
            "ComplementedStructuralMask\n"
            "of gb.Vector                    4    77  INT64  bitmap\n"
            "------------------------------------------------------\n"
            "index 0  1  2  3  4  5  6  7  8  9  10 11 12  ... 64 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "value  0              0                       ...  0              0                     "
        )
        repr_printer(~w.V, "~w.V", indent=8)
        assert repr(~w.V) == (
            '"~w.V"                 nvals  size  dtype  format\n'
            "ComplementedValueMask\n"
            "of gb.Vector               4    77  INT64  bitmap\n"
            "-------------------------------------------------\n"
            "index 0  1  2  3  4  5  6  7  8  9  10 11 12  ... 64 65 66 67 68 69 70 71 72 73 74 75 76\n"
            "value  0              0                       ...  0              0                     "
        )


def test_scalar_repr(s, t):
    repr_printer(s, "s")
    assert repr(s) == ('"s_1"      value  dtype\ngb.Scalar     42  INT64')
    assert repr(t) == ('"t"        value  dtype\ngb.Scalar   None  INT64')


def test_no_pandas_repr_html(A, C, v, w):
    # _repr_html_ does not need pandas either: with pandas marked absent, the output is
    # byte-identical to the output with pandas, data table and all.
    objs = [A, A.T, C, C.S, ~C.V, v, v.S, ~w.V, w]
    expected = [repr_html(x) for x in objs]
    has_pandas_prev = formatting.has_pandas
    formatting.has_pandas = False
    try:
        actual = [repr_html(x) for x in objs]
    finally:
        formatting.has_pandas = has_pandas_prev
    assert actual == expected
    # The data table is rendered, not a note to install pandas
    html = repr_html(A)
    assert "install" not in html.lower()
    assert '<table border="1" class="dataframe">' in html


def test_display_defaults_in_a_jupyter_kernel(monkeypatch):
    """Without pandas, display.max_columns defaults to 20 in a Jupyter kernel, as in pandas."""
    try:
        from pandas.core.config_init import is_terminal
    except ImportError:  # pragma: no cover (no pandas, or pandas moved it)
        is_terminal = None
    kernel = types.SimpleNamespace(kernel=object())
    for get_ipython, in_terminal in [
        (None, True),
        (types.SimpleNamespace, True),
        (lambda: kernel, False),
    ]:
        if get_ipython is None:
            monkeypatch.delattr(builtins, "get_ipython", raising=False)
        else:
            monkeypatch.setattr(builtins, "get_ipython", get_ipython, raising=False)
        assert formatting._in_terminal() is in_terminal
        if is_terminal is not None:
            assert is_terminal() is in_terminal
    monkeypatch.undo()
    assert formatting._DISPLAY_DEFAULTS["max_columns"] == (0 if formatting._in_terminal() else 20)


def test_matrix_repr_html_small(A, B):
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A<sub>1</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>2</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(B, "B")
    assert repr_html(B) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>B<sub>1</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>1</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapc</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>10</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "      <td></td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>2</th>\n"
        "      <td>20</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>3</th>\n"
        "      <td></td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>4</th>\n"
        "      <td>30</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(B.T, "B.T")
    assert repr_html(B.T) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>B<sub>1</sub>.T</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.TransposedMatrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>10</td>\n"
        "      <td></td>\n"
        "      <td>20</td>\n"
        "      <td></td>\n"
        "      <td>30</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_matrix_mask_repr_html_small(A):
    html_printer(A.S, "A.S")
    assert repr_html(A.S) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A<sub>1</sub>.S</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>StructuralMask\n'
        "of\n"
        "gb.Matrix</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(A.V, "A.V")
    assert repr_html(A.V) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A<sub>1</sub>.V</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ValueMask\n'
        "of\n"
        "gb.Matrix</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(~A.S, "~A.S")
    assert repr_html(~A.S) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~A<sub>1</sub>.S</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedStructuralMask\n'
        "of\n"
        "gb.Matrix</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(~A.V, "~A.V")
    assert repr_html(~A.V) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~A<sub>1</sub>.V</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedValueMask\n'
        "of\n"
        "gb.Matrix</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


@pytest.mark.skipif("not pd")
def test_matrix_repr_html_large(C, D):
    with pd.option_context("display.max_columns", 20):
        html_printer(C, "C", indent=8)
        assert repr_html(C) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>C</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>70</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>5</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>4</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>8</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(C.T, "C.T", indent=8)
        assert repr_html(C.T) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>C.T</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.TransposedMatrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>77</td>\n"
            "    <td>70</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsc</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>60</th>\n"
            "      <th>61</th>\n"
            "      <th>62</th>\n"
            "      <th>63</th>\n"
            "      <th>64</th>\n"
            "      <th>65</th>\n"
            "      <th>66</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            "      <td>0</td>\n" + "      <td></td>\n" * 8 + "      <td>2</td>\n"
            "      <td>...</td>\n"
            "      <td>3</td>\n" + "      <td></td>\n" * 8 + "      <td>4</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>72</th>\n"
            "      <td>5</td>\n" + "      <td></td>\n" * 8 + "      <td>6</td>\n"
            "      <td>...</td>\n"
            "      <td>7</td>\n" + "      <td></td>\n" * 8 + "      <td>8</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>73</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>74</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>75</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>76</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(D, "D", indent=8)
        assert repr_html(D) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>D<sub>skinny_in_one_dim</sub></tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>70</td>\n"
            "    <td>5</td>\n"
            "    <td>BOOL</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n" + "      <td></td>\n" * 4 + "      <td>True</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n" + "      <td></td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n" + "      <td></td>\n" * 4 + "      <td>False</td>\n"
            "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(D.T, "D.T", indent=8)
        assert repr_html(D.T) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>D<sub>skinny_in_one_dim</sub>.T</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.TransposedMatrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>5</td>\n"
            "    <td>70</td>\n"
            "    <td>BOOL</td>\n"
            "    <td>hypercsc</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>60</th>\n"
            "      <th>61</th>\n"
            "      <th>62</th>\n"
            "      <th>63</th>\n"
            "      <th>64</th>\n"
            "      <th>65</th>\n"
            "      <th>66</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            "      <td>True</td>\n" + "      <td></td>\n" * 8 + "      <td>False</td>\n"
            "      <td>...</td>\n"
            "      <td>True</td>\n" + "      <td></td>\n" * 8 + "      <td>False</td>\n"
            "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


@pytest.mark.skipif("not pd")
def test_matrix_mask_repr_html_large(C):
    with pd.option_context("display.max_columns", 20):
        html_printer(C.S, "C.S", indent=8)
        assert repr_html(C.S) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>C.S</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>StructuralMask\n'
            "of\n"
            "gb.Matrix</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>70</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(C.V, "C.V", indent=8)
        assert repr_html(C.V) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>C.V</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ValueMask\n'
            "of\n"
            "gb.Matrix</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>70</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(~C.S, "~C.S", indent=8)
        assert repr_html(~C.S) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~C.S</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedStructuralMask\n'
            "of\n"
            "gb.Matrix</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>70</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(~C.V, "~C.V", indent=8)
        assert repr_html(~C.V) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~C.V</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedValueMask\n'
            "of\n"
            "gb.Matrix</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>8</td>\n"
            "    <td>70</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>3</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>4</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 21 + "    </tr>\n"
            "    <tr>\n"
            "      <th>65</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>66</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>67</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>68</th>\n"
            + "      <td></td>\n" * 10
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 10
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>69</th>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 5
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_vector_repr_html_small(v):
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>0.0</td>\n"
        "      <td></td>\n"
        "      <td>1.1</td>\n"
        "      <td></td>\n"
        "      <td>2.2</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


@pytest.mark.skipif("not pd")
def test_vector_repr_html_large(w):
    with pd.option_context("display.max_columns", 20):
        html_printer(w, "w", indent=8)
        assert repr_html(w) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>w</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>bitmap</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th></th>\n"
            "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>2</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 2
            + "      <td>4</td>\n"
            + "      <td></td>\n" * 7
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_vector_mask_repr_html_small(v):
    html_printer(v.S, "v.S")
    assert repr_html(v.S) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v.S</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>StructuralMask\n'
        "of\n"
        "gb.Vector</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(v.V, "v.V")
    assert repr_html(v.V) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v.V</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ValueMask\n'
        "of\n"
        "gb.Vector</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>1</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(~v.S, "~v.S")
    assert repr_html(~v.S) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~v.S</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedStructuralMask\n'
        "of\n"
        "gb.Vector</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(~v.V, "~v.V")
    assert repr_html(~v.V) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~v.V</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedValueMask\n'
        "of\n"
        "gb.Vector</pre></td>\n"
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>1</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>0</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


@pytest.mark.skipif("not pd")
def test_vector_mask_repr_html_large(w):
    with pd.option_context("display.max_columns", 20):
        html_printer(w.S, "w.S", indent=8)
        assert repr_html(w.S) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>w.S</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>StructuralMask\n'
            "of\n"
            "gb.Vector</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>bitmap</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th></th>\n"
            "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 2
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 7
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(w.V, "w.V", indent=8)
        assert repr_html(w.V) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>w.V</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ValueMask\n'
            "of\n"
            "gb.Vector</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>bitmap</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th></th>\n"
            "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 2
            + "      <td>1</td>\n"
            + "      <td></td>\n" * 7
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(~w.S, "~w.S", indent=8)
        assert repr_html(~w.S) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~w.S</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedStructuralMask\n'
            "of\n"
            "gb.Vector</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>bitmap</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th></th>\n"
            "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 2
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 7
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
        html_printer(~w.V, "~w.V", indent=8)
        assert repr_html(~w.V) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>~w.V</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>ComplementedValueMask\n'
            "of\n"
            "gb.Vector</pre></td>\n"
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>4</td>\n"
            "    <td>77</td>\n"
            "    <td>INT64</td>\n"
            "    <td>bitmap</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>2</th>\n"
            "      <th>3</th>\n"
            "      <th>4</th>\n"
            "      <th>5</th>\n"
            "      <th>6</th>\n"
            "      <th>7</th>\n"
            "      <th>8</th>\n"
            "      <th>9</th>\n"
            "      <th>...</th>\n"
            "      <th>67</th>\n"
            "      <th>68</th>\n"
            "      <th>69</th>\n"
            "      <th>70</th>\n"
            "      <th>71</th>\n"
            "      <th>72</th>\n"
            "      <th>73</th>\n"
            "      <th>74</th>\n"
            "      <th>75</th>\n"
            "      <th>76</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th></th>\n"
            "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 4
            + "      <td>...</td>\n"
            + "      <td></td>\n" * 2
            + "      <td>0</td>\n"
            + "      <td></td>\n" * 7
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_scalar_repr_html(s, t):
    html_printer(s, "s")
    assert repr_html(s) == (
        f"{CSS_STYLE}"
        '<div class="gb-scalar"><tt>s<sub>1</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Scalar</pre></td>\n'
        "    <td><pre>value</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>42</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</div>"
    )
    html_printer(t, "t")
    assert repr_html(t) == (
        f"{CSS_STYLE}"
        '<div class="gb-scalar"><tt>t</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Scalar</pre></td>\n'
        "    <td><pre>value</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>None</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</div>"
    )


def test_apply_repr(v):
    repr_printer(v.apply(unary.one), "v.apply(unary.one)")
    assert repr(v.apply(unary.one)) == (
        "gb.VectorExpression       size  dtype\n"
        "v.apply(unary.one[FP64])     5   FP64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )


def test_apply_repr_html(v):
    html_printer(v.apply(unary.one), "v.apply(unary.one)")
    assert repr_html(v.apply(unary.one)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v.apply(unary.one[FP64])</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_mxm_repr(A, B):
    repr_printer(A.mxm(B), "A.mxm(B)")
    assert repr(A.mxm(B)) == (
        "gb.MatrixExpression                          nrows  ncols  dtype\n"
        "A_1.mxm(B_1, op=semiring.plus_times[INT64])      1      1  INT64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )


def test_mxm_repr_html(A, B):
    html_printer(A.mxm(B), "A.mxm(B)")
    assert repr_html(A.mxm(B)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub>.mxm(B<sub>1</sub>, op=semiring.plus_times[INT64])</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>1</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_mxv_repr(A, v):
    repr_printer(A.mxv(v), "A.mxv(v)")
    assert repr(A.mxv(v)) == (
        "gb.VectorExpression                       size  dtype\n"
        "A_1.mxv(v, op=semiring.plus_times[FP64])     1   FP64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )


def test_mxv_repr_html(A, v):
    html_printer(A.mxv(v), "A.mxv(v)")
    assert repr_html(A.mxv(v)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub>.mxv(v, op=semiring.plus_times[FP64])</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_matrix_reduce_columns_repr_html(A):
    # This is implemented using the transpose of A, so make sure we're oriented correctly!
    html_printer(A.reduce_columnwise(), "A.reduce_columnwise()")
    assert repr_html(A.reduce_columnwise()) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub>.reduce_columnwise(monoid.plus[INT64])</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_matrix_reduce_repr(C, v):
    repr_printer(C.reduce_scalar(), "C.reduce_scalar()")
    assert repr(C.reduce_scalar()) == (
        "gb.ScalarExpression                  dtype\n"
        "C.reduce_scalar(monoid.plus[INT64])  INT64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )


def test_matrix_reduce_repr_html(C, v):
    html_printer(C.reduce_scalar(), "C.reduce_scalar()", indent=8)
    assert repr_html(C.reduce_scalar()) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>C.reduce_scalar(monoid.plus[INT64])</pre></td>\n'
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_matrix_huge():
    M = Matrix(int, nrows=2**60, ncols=2**60, name="M")
    repr_printer(M, "M")
    assert repr(M) == (
        '"M"        nvals                nrows                ncols  dtype    format\n'
        "gb.Matrix      0  1152921504606846976  1152921504606846976  INT64  hypercsr\n"
        "---------------------------------------------------------------------------\n"
        "                    0                    ... 1152921504606846975\n"
        "0                                        ...                    \n"
        "1                                        ...                    \n"
        "2                                        ...                    \n"
        "3                                        ...                    \n"
        "4                                        ...                    \n"
        "...                                 ...  ...                 ...\n"
        "1152921504606846971                      ...                    \n"
        "1152921504606846972                      ...                    \n"
        "1152921504606846973                      ...                    \n"
        "1152921504606846974                      ...                    \n"
        "1152921504606846975                      ...                    "
    )
    assert 2**60 - 1 == 1152921504606846975  # sanity
    M2 = M[0:, 0:].new()
    assert M.isequal(M2)


def test_matrix_huge_html():
    M = Matrix(int, nrows=2**60, ncols=2**60, name="M")
    html_printer(M, "M")
    assert repr_html(M) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>M</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>0</td>\n" + "    <td>1152921504606846976</td>\n" * 2 + "    <td>INT64</td>\n"
        "    <td>hypercsr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "      <th>5</th>\n"
        "      <th>6</th>\n"
        "      <th>7</th>\n"
        "      <th>8</th>\n"
        "      <th>9</th>\n"
        "      <th>10</th>\n"
        "      <th>11</th>\n"
        "      <th>12</th>\n"
        "      <th>13</th>\n"
        "      <th>14</th>\n"
        "      <th>15</th>\n"
        "      <th>16</th>\n"
        "      <th>17</th>\n"
        "      <th>18</th>\n"
        "      <th>19</th>\n"
        "      <th>20</th>\n"
        "      <th>21</th>\n"
        "      <th>22</th>\n"
        "      <th>23</th>\n"
        "      <th>24</th>\n"
        "      <th>25</th>\n"
        "      <th>26</th>\n"
        "      <th>27</th>\n"
        "      <th>28</th>\n"
        "      <th>29</th>\n"
        "      <th>30</th>\n"
        "      <th>31</th>\n"
        "      <th>32</th>\n"
        "      <th>33</th>\n"
        "      <th>34</th>\n"
        "      <th>35</th>\n"
        "      <th>36</th>\n"
        "      <th>37</th>\n"
        "      <th>38</th>\n"
        "      <th>39</th>\n"
        "      <th>...</th>\n"
        "      <th>1152921504606846936</th>\n"
        "      <th>1152921504606846937</th>\n"
        "      <th>1152921504606846938</th>\n"
        "      <th>1152921504606846939</th>\n"
        "      <th>1152921504606846940</th>\n"
        "      <th>1152921504606846941</th>\n"
        "      <th>1152921504606846942</th>\n"
        "      <th>1152921504606846943</th>\n"
        "      <th>1152921504606846944</th>\n"
        "      <th>1152921504606846945</th>\n"
        "      <th>1152921504606846946</th>\n"
        "      <th>1152921504606846947</th>\n"
        "      <th>1152921504606846948</th>\n"
        "      <th>1152921504606846949</th>\n"
        "      <th>1152921504606846950</th>\n"
        "      <th>1152921504606846951</th>\n"
        "      <th>1152921504606846952</th>\n"
        "      <th>1152921504606846953</th>\n"
        "      <th>1152921504606846954</th>\n"
        "      <th>1152921504606846955</th>\n"
        "      <th>1152921504606846956</th>\n"
        "      <th>1152921504606846957</th>\n"
        "      <th>1152921504606846958</th>\n"
        "      <th>1152921504606846959</th>\n"
        "      <th>1152921504606846960</th>\n"
        "      <th>1152921504606846961</th>\n"
        "      <th>1152921504606846962</th>\n"
        "      <th>1152921504606846963</th>\n"
        "      <th>1152921504606846964</th>\n"
        "      <th>1152921504606846965</th>\n"
        "      <th>1152921504606846966</th>\n"
        "      <th>1152921504606846967</th>\n"
        "      <th>1152921504606846968</th>\n"
        "      <th>1152921504606846969</th>\n"
        "      <th>1152921504606846970</th>\n"
        "      <th>1152921504606846971</th>\n"
        "      <th>1152921504606846972</th>\n"
        "      <th>1152921504606846973</th>\n"
        "      <th>1152921504606846974</th>\n"
        "      <th>1152921504606846975</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>2</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>3</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>4</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>...</th>\n" + "      <td>...</td>\n" * 81 + "    </tr>\n"
        "    <tr>\n"
        "      <th>1152921504606846971</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>1152921504606846972</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>1152921504606846973</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>1152921504606846974</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "    <tr>\n"
        "      <th>1152921504606846975</th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_vector_huge():
    v = Vector(int, size=2**60)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v_0"      nvals                 size  dtype  format\n'
        "gb.Vector      0  1152921504606846976  INT64  sparse\n"
        "----------------------------------------------------\n"
        "index 0                    ... 1152921504606846975\n"
        "value                      ...                    "
    )
    v2 = v[0:].new()
    assert v2.isequal(v)


def test_vector_huge_html():
    v = Vector(int, size=2**60)
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v<sub>0</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>0</td>\n"
        "    <td>1152921504606846976</td>\n"
        "    <td>INT64</td>\n"
        "    <td>sparse</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "      <th>5</th>\n"
        "      <th>6</th>\n"
        "      <th>7</th>\n"
        "      <th>8</th>\n"
        "      <th>9</th>\n"
        "      <th>10</th>\n"
        "      <th>11</th>\n"
        "      <th>12</th>\n"
        "      <th>13</th>\n"
        "      <th>14</th>\n"
        "      <th>15</th>\n"
        "      <th>16</th>\n"
        "      <th>17</th>\n"
        "      <th>18</th>\n"
        "      <th>19</th>\n"
        "      <th>20</th>\n"
        "      <th>21</th>\n"
        "      <th>22</th>\n"
        "      <th>23</th>\n"
        "      <th>24</th>\n"
        "      <th>25</th>\n"
        "      <th>26</th>\n"
        "      <th>27</th>\n"
        "      <th>28</th>\n"
        "      <th>29</th>\n"
        "      <th>30</th>\n"
        "      <th>31</th>\n"
        "      <th>32</th>\n"
        "      <th>33</th>\n"
        "      <th>34</th>\n"
        "      <th>35</th>\n"
        "      <th>36</th>\n"
        "      <th>37</th>\n"
        "      <th>38</th>\n"
        "      <th>39</th>\n"
        "      <th>...</th>\n"
        "      <th>1152921504606846936</th>\n"
        "      <th>1152921504606846937</th>\n"
        "      <th>1152921504606846938</th>\n"
        "      <th>1152921504606846939</th>\n"
        "      <th>1152921504606846940</th>\n"
        "      <th>1152921504606846941</th>\n"
        "      <th>1152921504606846942</th>\n"
        "      <th>1152921504606846943</th>\n"
        "      <th>1152921504606846944</th>\n"
        "      <th>1152921504606846945</th>\n"
        "      <th>1152921504606846946</th>\n"
        "      <th>1152921504606846947</th>\n"
        "      <th>1152921504606846948</th>\n"
        "      <th>1152921504606846949</th>\n"
        "      <th>1152921504606846950</th>\n"
        "      <th>1152921504606846951</th>\n"
        "      <th>1152921504606846952</th>\n"
        "      <th>1152921504606846953</th>\n"
        "      <th>1152921504606846954</th>\n"
        "      <th>1152921504606846955</th>\n"
        "      <th>1152921504606846956</th>\n"
        "      <th>1152921504606846957</th>\n"
        "      <th>1152921504606846958</th>\n"
        "      <th>1152921504606846959</th>\n"
        "      <th>1152921504606846960</th>\n"
        "      <th>1152921504606846961</th>\n"
        "      <th>1152921504606846962</th>\n"
        "      <th>1152921504606846963</th>\n"
        "      <th>1152921504606846964</th>\n"
        "      <th>1152921504606846965</th>\n"
        "      <th>1152921504606846966</th>\n"
        "      <th>1152921504606846967</th>\n"
        "      <th>1152921504606846968</th>\n"
        "      <th>1152921504606846969</th>\n"
        "      <th>1152921504606846970</th>\n"
        "      <th>1152921504606846971</th>\n"
        "      <th>1152921504606846972</th>\n"
        "      <th>1152921504606846973</th>\n"
        "      <th>1152921504606846974</th>\n"
        "      <th>1152921504606846975</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        + "      <td></td>\n" * 40
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_sparse_vector_repr():
    v = Vector.from_coo([100 * i for i in range(100)], [10 * i for i in range(100)], name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector    100  9901  INT64  sparse\n"
        "-------------------------------------\n"
        "    index  val\n"
        "0       0    0\n"
        "1     100   10\n"
        "2     200   20\n"
        "3     300   30\n"
        "4     400   40\n"
        "5     500   50\n"
        "6     600   60\n"
        "7     700   70\n"
        "8     800   80\n"
        "9     900   90\n"
        "...   ...  ..."
    )
    repr_printer(v.S, "v.S")
    assert repr(v.S) == (
        '"v.S"           nvals  size  dtype  format\n'
        "StructuralMask\n"
        "of gb.Vector      100  9901  INT64  sparse\n"
        "------------------------------------------\n"
        "    index  val\n"
        "0       0    1\n"
        "1     100    1\n"
        "2     200    1\n"
        "3     300    1\n"
        "4     400    1\n"
        "5     500    1\n"
        "6     600    1\n"
        "7     700    1\n"
        "8     800    1\n"
        "9     900    1\n"
        "...   ...  ..."
    )
    repr_printer(~v.S, "~v.S")
    assert repr(~v.S) == (
        '"~v.S"                      nvals  size  dtype  format\n'
        "ComplementedStructuralMask\n"
        "of gb.Vector                  100  9901  INT64  sparse\n"
        "------------------------------------------------------\n"
        "    index  val\n"
        "0       0    0\n"
        "1     100    0\n"
        "2     200    0\n"
        "3     300    0\n"
        "4     400    0\n"
        "5     500    0\n"
        "6     600    0\n"
        "7     700    0\n"
        "8     800    0\n"
        "9     900    0\n"
        "...   ...  ..."
    )
    repr_printer(v.V, "v.V")
    assert repr(v.V) == (
        '"v.V"         nvals  size  dtype  format\n'
        "ValueMask   \n"
        "of gb.Vector    100  9901  INT64  sparse\n"
        "----------------------------------------\n"
        "    index  val\n"
        "0     100    1\n"
        "1     200    1\n"
        "2     300    1\n"
        "3     400    1\n"
        "4     500    1\n"
        "5     600    1\n"
        "6     700    1\n"
        "7     800    1\n"
        "8     900    1\n"
        "9    1000    1\n"
        "...   ...  ..."
    )
    repr_printer(~v.V, "~v.V")
    assert repr(~v.V) == (
        '"~v.V"                 nvals  size  dtype  format\n'
        "ComplementedValueMask\n"
        "of gb.Vector             100  9901  INT64  sparse\n"
        "-------------------------------------------------\n"
        "    index  val\n"
        "0     100    0\n"
        "1     200    0\n"
        "2     300    0\n"
        "3     400    0\n"
        "4     500    0\n"
        "5     600    0\n"
        "6     700    0\n"
        "7     800    0\n"
        "8     900    0\n"
        "9    1000    0\n"
        "...   ...  ..."
    )
    v2 = v[:2000].new(name="v2")
    repr_printer(v2, "v2")
    assert repr(v2) == (
        '"v2"       nvals  size  dtype  format\n'
        "gb.Vector     20  2000  INT64  sparse\n"
        "-------------------------------------\n"
        "    index  val\n"
        "0       0    0\n"
        "1     100   10\n"
        "2     200   20\n"
        "3     300   30\n"
        "4     400   40\n"
        "5     500   50\n"
        "6     600   60\n"
        "7     700   70\n"
        "8     800   80\n"
        "9     900   90\n"
        "10   1000  100\n"
        "11   1100  110\n"
        "12   1200  120\n"
        "13   1300  130\n"
        "14   1400  140\n"
        "15   1500  150\n"
        "16   1600  160\n"
        "17   1700  170\n"
        "18   1800  180\n"
        "19   1900  190"
    )
    repr_printer(v2.V, "v2.V")
    assert repr(v2.V) == (
        '"v2.V"        nvals  size  dtype  format\n'
        "ValueMask   \n"
        "of gb.Vector     20  2000  INT64  sparse\n"
        "----------------------------------------\n"
        "    index  val\n"
        "0     100    1\n"
        "1     200    1\n"
        "2     300    1\n"
        "3     400    1\n"
        "4     500    1\n"
        "5     600    1\n"
        "6     700    1\n"
        "7     800    1\n"
        "8     900    1\n"
        "9    1000    1\n"
        "10   1100    1\n"
        "11   1200    1\n"
        "12   1300    1\n"
        "13   1400    1\n"
        "14   1500    1\n"
        "15   1600    1\n"
        "16   1700    1\n"
        "17   1800    1\n"
        "18   1900    1"
    )


def test_matrix_repr_stored_by_column():
    """A Matrix stored by column shows the table it shows by row; only its format differs.

    The fixture above stores every other Matrix here by row.
    """
    for A in [
        Matrix.from_coo([0, 1, 3], [1, 0, 2], [1, 2, 3], nrows=4, ncols=3, name="A"),
        Matrix.from_coo(range(0, 4000, 40), range(100), 1, nrows=4000, ncols=4000, name="A"),
    ]:
        B = A.dup(name="A")
        B.ss.config["format"] = "by_col"
        assert A.ss.format.endswith("r")
        assert B.ss.format.endswith("c")
        by_row, by_col = repr(A).splitlines(), repr(B).splitlines()
        assert by_col[1] == by_row[1].replace(A.ss.format, B.ss.format)
        assert by_col[:1] + by_col[2:] == by_row[:1] + by_row[2:]


def test_sparse_matrix_repr():
    A = Matrix.from_coo(
        [100 * i for i in range(100)], [10 * i for i in range(100)], list(range(100)), name="A"
    )
    repr_printer(A, "A")
    assert repr(A) == (
        '"A"        nvals  nrows  ncols  dtype    format\n'
        "gb.Matrix    100   9901    991  INT64  hypercsr\n"
        "-----------------------------------------------\n"
        "     row  col  val\n"
        "0      0    0    0\n"
        "1    100   10    1\n"
        "2    200   20    2\n"
        "3    300   30    3\n"
        "4    400   40    4\n"
        "5    500   50    5\n"
        "6    600   60    6\n"
        "7    700   70    7\n"
        "8    800   80    8\n"
        "9    900   90    9\n"
        "...  ...  ...  ..."
    )
    repr_printer(A.T, "A.T")
    assert repr(A.T) == (
        '"A.T"                nvals  nrows  ncols  dtype    format\n'
        "gb.TransposedMatrix    100    991   9901  INT64  hypercsc\n"
        "---------------------------------------------------------\n"
        "     row  col  val\n"
        "0      0    0    0\n"
        "1     10  100    1\n"
        "2     20  200    2\n"
        "3     30  300    3\n"
        "4     40  400    4\n"
        "5     50  500    5\n"
        "6     60  600    6\n"
        "7     70  700    7\n"
        "8     80  800    8\n"
        "9     90  900    9\n"
        "...  ...  ...  ..."
    )
    repr_printer(A.S, "A.S")
    assert repr(A.S) == (
        '"A.S"           nvals  nrows  ncols  dtype    format\n'
        "StructuralMask\n"
        "of gb.Matrix      100   9901    991  INT64  hypercsr\n"
        "----------------------------------------------------\n"
        "     row  col  val\n"
        "0      0    0    1\n"
        "1    100   10    1\n"
        "2    200   20    1\n"
        "3    300   30    1\n"
        "4    400   40    1\n"
        "5    500   50    1\n"
        "6    600   60    1\n"
        "7    700   70    1\n"
        "8    800   80    1\n"
        "9    900   90    1\n"
        "...  ...  ...  ..."
    )
    repr_printer(~A.S, "~A.S")
    assert repr(~A.S) == (
        '"~A.S"                      nvals  nrows  ncols  dtype    format\n'
        "ComplementedStructuralMask\n"
        "of gb.Matrix                  100   9901    991  INT64  hypercsr\n"
        "----------------------------------------------------------------\n"
        "     row  col  val\n"
        "0      0    0    0\n"
        "1    100   10    0\n"
        "2    200   20    0\n"
        "3    300   30    0\n"
        "4    400   40    0\n"
        "5    500   50    0\n"
        "6    600   60    0\n"
        "7    700   70    0\n"
        "8    800   80    0\n"
        "9    900   90    0\n"
        "...  ...  ...  ..."
    )
    repr_printer(A.V, "A.V")
    assert repr(A.V) == (
        '"A.V"         nvals  nrows  ncols  dtype    format\n'
        "ValueMask   \n"
        "of gb.Matrix    100   9901    991  INT64  hypercsr\n"
        "--------------------------------------------------\n"
        "      row  col  val\n"
        "0     100   10    1\n"
        "1     200   20    1\n"
        "2     300   30    1\n"
        "3     400   40    1\n"
        "4     500   50    1\n"
        "5     600   60    1\n"
        "6     700   70    1\n"
        "7     800   80    1\n"
        "8     900   90    1\n"
        "9    1000  100    1\n"
        "...   ...  ...  ..."
    )
    repr_printer(~A.V, "~A.V")
    assert repr(~A.V) == (
        '"~A.V"                 nvals  nrows  ncols  dtype    format\n'
        "ComplementedValueMask\n"
        "of gb.Matrix             100   9901    991  INT64  hypercsr\n"
        "-----------------------------------------------------------\n"
        "      row  col  val\n"
        "0     100   10    0\n"
        "1     200   20    0\n"
        "2     300   30    0\n"
        "3     400   40    0\n"
        "4     500   50    0\n"
        "5     600   60    0\n"
        "6     700   70    0\n"
        "7     800   80    0\n"
        "8     900   90    0\n"
        "9    1000  100    0\n"
        "...   ...  ...  ..."
    )
    A2 = A[:2000, :].new(name="A2")
    repr_printer(A2, "A2")
    assert repr(A2) == (
        '"A2"       nvals  nrows  ncols  dtype    format\n'
        "gb.Matrix     20   2000    991  INT64  hypercsr\n"
        "-----------------------------------------------\n"
        "     row  col  val\n"
        "0      0    0    0\n"
        "1    100   10    1\n"
        "2    200   20    2\n"
        "3    300   30    3\n"
        "4    400   40    4\n"
        "5    500   50    5\n"
        "6    600   60    6\n"
        "7    700   70    7\n"
        "8    800   80    8\n"
        "9    900   90    9\n"
        "10  1000  100   10\n"
        "11  1100  110   11\n"
        "12  1200  120   12\n"
        "13  1300  130   13\n"
        "14  1400  140   14\n"
        "15  1500  150   15\n"
        "16  1600  160   16\n"
        "17  1700  170   17\n"
        "18  1800  180   18\n"
        "19  1900  190   19"
    )
    repr_printer(A2.V, "A2.V")
    assert repr(A2.V) == (
        '"A2.V"        nvals  nrows  ncols  dtype    format\n'
        "ValueMask   \n"
        "of gb.Matrix     20   2000    991  INT64  hypercsr\n"
        "--------------------------------------------------\n"
        "     row  col  val\n"
        "0    100   10    1\n"
        "1    200   20    1\n"
        "2    300   30    1\n"
        "3    400   40    1\n"
        "4    500   50    1\n"
        "5    600   60    1\n"
        "6    700   70    1\n"
        "7    800   80    1\n"
        "8    900   90    1\n"
        "9   1000  100    1\n"
        "10  1100  110    1\n"
        "11  1200  120    1\n"
        "12  1300  130    1\n"
        "13  1400  140    1\n"
        "14  1500  150    1\n"
        "15  1600  160    1\n"
        "16  1700  170    1\n"
        "17  1800  180    1\n"
        "18  1900  190    1"
    )


def test_sparse_float_repr():
    # A sparse float object whose nvals fit in display.max_rows is shown in COO form
    # with a float column: every value gets the same number of decimals, less the
    # trailing zeros they all share, and NaN shows as "NaN" where the dense grid shows
    # "nan".
    indices = [100, 161, 222, 283, 344, 405, 466]
    values = [1.5, -2.25, 0.0, 100.0, np.nan, np.inf, -np.inf]
    v = Vector.from_coo(indices, values, size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      7  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index     val\n"
        "0    100    1.50\n"
        "1    161   -2.25\n"
        "2    222    0.00\n"
        "3    283  100.00\n"
        "4    344     NaN\n"
        "5    405     inf\n"
        "6    466    -inf"
    )
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>7</td>\n"
        "    <td>1000</td>\n"
        "    <td>FP64</td>\n"
        "    <td>sparse</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>index</th>\n"
        "      <th>val</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>100</td>\n"
        "      <td>1.50</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "      <td>161</td>\n"
        "      <td>-2.25</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>2</th>\n"
        "      <td>222</td>\n"
        "      <td>0.00</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>3</th>\n"
        "      <td>283</td>\n"
        "      <td>100.00</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>4</th>\n"
        "      <td>344</td>\n"
        "      <td>NaN</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>5</th>\n"
        "      <td>405</td>\n"
        "      <td>inf</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>6</th>\n"
        "      <td>466</td>\n"
        "      <td>-inf</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    A = Matrix.from_coo(
        [3, 104, 205, 306, 407, 508, 609],
        [900, 811, 722, 633, 544, 455, 366],
        values,
        nrows=1000,
        ncols=1000,
        name="A",
    )
    repr_printer(A, "A")
    assert repr(A) == (
        '"A"        nvals  nrows  ncols  dtype    format\n'
        "gb.Matrix      7   1000   1000   FP64  hypercsr\n"
        "-----------------------------------------------\n"
        "   row  col     val\n"
        "0    3  900    1.50\n"
        "1  104  811   -2.25\n"
        "2  205  722    0.00\n"
        "3  306  633  100.00\n"
        "4  407  544     NaN\n"
        "5  508  455     inf\n"
        "6  609  366    -inf"
    )
    v = Vector.from_coo([100, 161, 222], [1.0, -2.0, 30.0], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index   val\n"
        "0    100   1.0\n"
        "1    161  -2.0\n"
        "2    222  30.0"
    )
    v = Vector.from_coo(
        [100, 161, 222, 283], [0.1, 1 / 3, -2.5, np.nan], dtype="FP32", size=1000, name="v"
    )
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      4  1000   FP32  sparse\n"
        "-------------------------------------\n"
        "   index       val\n"
        "0    100  0.100000\n"
        "1    161  0.333333\n"
        "2    222 -2.500000\n"
        "3    283       NaN"
    )


def test_sparse_float_repr_scientific():
    # Scientific notation when a value is smaller than the precision shows, or when
    # one is above 1e6 and the fixed-point column would be too wide.
    v = Vector.from_coo([100, 161, 222], [1e-8, 2.5, -3.0], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index           val\n"
        "0    100  1.000000e-08\n"
        "1    161  2.500000e+00\n"
        "2    222 -3.000000e+00"
    )
    v = Vector.from_coo([100, 161, 222], [1.5e10, 2.0, -0.125], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index           val\n"
        "0    100  1.500000e+10\n"
        "1    161  2.000000e+00\n"
        "2    222 -1.250000e-01"
    )
    # Too wide for fixed point but not large: stays fixed point
    v = Vector.from_coo([100, 161, 222], [123456.789, 0.5, -7.0], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index         val\n"
        "0    100  123456.789\n"
        "1    161       0.500\n"
        "2    222      -7.000"
    )
    v = Vector.from_coo(
        [100, 161, 222, 283], [1e-3, 12345.678, -9.5e5, np.nan], size=1000, name="v"
    )
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      4  1000   FP64  sparse\n"
        "-------------------------------------\n"
        "   index         val\n"
        "0    100       0.001\n"
        "1    161   12345.678\n"
        "2    222 -950000.000\n"
        "3    283         NaN"
    )
    v = Vector.from_coo([100, 161, 222], [1.23456, -0.5, 1e-4], size=1000, name="v")
    with display_options("display.precision", 3):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index        val\n"
            "0    100  1.235e+00\n"
            "1    161 -5.000e-01\n"
            "2    222  1.000e-04"
        )


@pytest.mark.skipif("not dtypes._supports_complex")
def test_sparse_complex_repr():
    values = [
        1 + 2j,
        -1.5 - 0.25j,
        3j,
        complex(np.nan, 1),
        complex(1, np.nan),
        complex(np.nan, -2),
        complex(np.nan, np.nan),
        1 + 100j,
    ]
    v = Vector.from_coo([100, 161, 222, 283, 344, 405, 466, 527], values, size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      8  1000   FC64  sparse\n"
        "-------------------------------------\n"
        "   index           val\n"
        "0    100  1.00+  2.00j\n"
        "1    161 -1.50-  0.25j\n"
        "2    222  0.00+  3.00j\n"
        "3    283   NaN+  1.00j\n"
        "4    344  1.00+   NaNj\n"
        "5    405   NaN-  2.00j\n"
        "6    466   NaN+   NaNj\n"
        "7    527  1.00+100.00j"
    )
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>8</td>\n"
        "    <td>1000</td>\n"
        "    <td>FC64</td>\n"
        "    <td>sparse</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>index</th>\n"
        "      <th>val</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>100</td>\n"
        "      <td>1.00+&nbsp;&nbsp;2.00j</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "      <td>161</td>\n"
        "      <td>-1.50-&nbsp;&nbsp;0.25j</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>2</th>\n"
        "      <td>222</td>\n"
        "      <td>0.00+&nbsp;&nbsp;3.00j</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>3</th>\n"
        "      <td>283</td>\n"
        "      <td>NaN+&nbsp;&nbsp;1.00j</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>4</th>\n"
        "      <td>344</td>\n"
        "      <td>1.00+&nbsp;&nbsp; NaNj</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>5</th>\n"
        "      <td>405</td>\n"
        "      <td>NaN-&nbsp;&nbsp;2.00j</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>6</th>\n"
        "      <td>466</td>\n"
        "      <td>NaN+&nbsp;&nbsp; NaNj</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>7</th>\n"
        "      <td>527</td>\n"
        "      <td>1.00+100.00j</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    v = Vector.from_coo([100, 161], [1e-8 + 1j, 2 - 3j], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      2  1000   FC64  sparse\n"
        "-------------------------------------\n"
        "   index       val\n"
        "0    100  0.0+1.0j\n"
        "1    161  2.0-3.0j"
    )
    v = Vector.from_coo([100, 161], [0.1 + 0.2j, -1 - 1j], dtype="FC32", size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      2  1000   FC32  sparse\n"
        "-------------------------------------\n"
        "   index       val\n"
        "0    100  0.1+0.2j\n"
        "1    161 -1.0-1.0j"
    )


def test_sparse_repr_chop_threshold():
    # A value no larger than display.chop_threshold shows as zero. Whether the column
    # uses scientific notation is decided from the values before they are chopped.
    v = Vector.from_coo([100, 161, 222, 283], [1e-8, 0.5, -1e-9, np.nan], size=1000, name="v")
    with display_options("display.chop_threshold", 1e-6):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      4  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index           val\n"
            "0    100  0.000000e+00\n"
            "1    161  5.000000e-01\n"
            "2    222  0.000000e+00\n"
            "3    283           NaN"
        )
    v = Vector.from_coo([100, 161], [1.5, -0.25], size=1000, name="v")
    with display_options("display.chop_threshold", 1e-6):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index   val\n"
            "0    100  1.50\n"
            "1    161 -0.25"
        )


@pytest.mark.skipif("not dtypes._supports_complex")
def test_sparse_repr_chop_threshold_complex():
    # A complex value is compared by its magnitude, so a small part is not chopped
    v = Vector.from_coo([100, 161], [1e-8 + 1j, 2 - 1e-9j], size=1000, name="v")
    with display_options("display.chop_threshold", 1e-6):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FC64  sparse\n"
            "-------------------------------------\n"
            "   index       val\n"
            "0    100  0.0+1.0j\n"
            "1    161  2.0-0.0j"
        )


def test_repr_float_format():
    # A float_format callable replaces the fixed-point and scientific formatting.
    # A missing value is "NaN" in COO form; the dense grid already holds it as "nan".
    v = Vector.from_coo([100, 161, 222], [1234.5, np.nan, -0.001], size=1000, name="v")
    with display_options("display.float_format", "{:,.2f}".format):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index      val\n"
            "0    100 1,234.50\n"
            "1    161      NaN\n"
            "2    222    -0.00"
        )
    v = Vector.from_coo([0, 1, 3], [1234.5, np.nan, -0.001], size=4, name="v")
    with display_options("display.float_format", "{:,.2f}".format):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3     4   FP64  bitmap\n"
            "-------------------------------------\n"
            "index        0    1 2     3\n"
            "value 1,234.50  nan   -0.00"
        )


@pytest.mark.skipif("not dtypes._supports_complex")
def test_repr_float_format_complex():
    v = Vector.from_coo([100, 161], [1 + 2j, complex(np.nan, 1)], size=1000, name="v")
    with display_options("display.float_format", "{:.2f}".format):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FC64  sparse\n"
            "-------------------------------------\n"
            "   index        val\n"
            "0    100 1.00+2.00j\n"
            "1    161        NaN"
        )


@pytest.mark.skipif("not dtypes._supports_complex")
def test_repr_complex_with_nan_part_truncated():
    # Past display.max_rows the COO form is an object column, where a complex value with
    # a NaN part shows as "NaN", as pandas shows it, in the text and the HTML
    vals = [1 + 2j, complex(np.nan, 1), complex(1, np.nan), complex(np.nan, np.nan), 3, 4]
    v = Vector.from_coo([100, 161, 222, 283, 344, 405], vals, size=1000, name="v")
    with display_options("display.max_rows", 5, "display.min_rows", 4):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      6  1000   FC64  sparse\n"
            "-------------------------------------\n"
            "    index     val\n"
            "0     100  (1+2j)\n"
            "1     161     NaN\n"
            "2     222     NaN\n"
            "3     283     NaN\n"
            "...   ...     ..."
        )
        assert repr_html(v).count("<td>NaN</td>") == 3


def test_sparse_bool_repr():
    v = Vector.from_coo([100, 161, 222], [True, False, True], size=1000, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      3  1000   BOOL  sparse\n"
        "-------------------------------------\n"
        "   index    val\n"
        "0    100   True\n"
        "1    161  False\n"
        "2    222   True"
    )


def test_sparse_float_repr_truncated():
    # Past display.max_rows the COO form ends in a "..." row, which makes every column
    # an object column: each float is formatted on its own, and NaN shows as "NaN".
    v = Vector.from_coo(
        [100, 161, 222, 283, 344], [np.nan, 1.5, 2.0, 3.0, 4.0], size=1000, name="v"
    )
    with display_options("display.max_rows", 4, "display.min_rows", 2):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      5  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "    index  val\n"
            "0     100  NaN\n"
            "1     161  1.5\n"
            "...   ...  ..."
        )
        html_printer(v, "v")
        assert repr_html(v) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>5</td>\n"
            "    <td>1000</td>\n"
            "    <td>FP64</td>\n"
            "    <td>sparse</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>index</th>\n"
            "      <th>val</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            "      <td>100</td>\n"
            "      <td>NaN</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            "      <td>161</td>\n"
            "      <td>1.5</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 2 + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_repr_max_colwidth():
    # Cells wider than display.max_colwidth are cut short with "..."
    v = Vector.from_coo([100, 161], [1e10, -0.5], size=1000, name="v")
    with display_options("display.max_colwidth", 8):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index      val\n"
            "0    100  1.00...\n"
            "1    161 -5.00..."
        )
    # With a max_colwidth of 3 or less, integer labels are narrowed but not cut
    v = Vector.from_coo([0, 1, 11], [1, 2, 3], size=12, name="v")
    with display_options("display.max_colwidth", 2):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3    12  INT64  bitmap\n"
            "-------------------------------------\n"
            "index  0  1 2 3 4 5 6 7 8 9 10 11\n"
            "value  1  2                     3"
        )
    # The row labels are still padded to one width, so the "..." label of truncated rows
    # keeps all three dots
    A = Matrix.from_coo(
        [0, 9999, 9999], [9999, 1, 9999], [1, 2, 3], nrows=10000, ncols=10000, name="A"
    )
    small = ("display.max_rows", 4, "display.min_rows", 4, "display.max_columns", 4)
    with display_options("display.max_colwidth", 3, *small):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype    format\n'
            "gb.Matrix      3  10000  10000  INT64  hypercsr\n"
            "-----------------------------------------------\n"
            "     0  1   ... 9998 9999\n"
            "0           ...        1 \n"
            "1           ...          \n"
            "...  .. ..  ...  ..   .. \n"
            "9998        ...          \n"
            "9999     2  ...        3 "
        )
    # Longer integer labels are cut short as cells are, counting the sign column pandas
    # gives them, in the text and the HTML
    A = Matrix(int, 10**6, 10**6, name="A")
    A[:, :] << 1
    with display_options("display.max_colwidth", 6, *small):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"                nvals    nrows    ncols  dtype       format\n'
            "gb.Matrix  1000000000000  1000000  1000000  INT64  fullr (iso)\n"
            "--------------------------------------------------------------\n"
            "      0     1      ... 99... 99...\n"
            "0         1     1  ...     1     1\n"
            "1         1     1  ...     1     1\n"
            "...     ...   ...  ...   ...   ...\n"
            "99...     1     1  ...     1     1\n"
            "99...     1     1  ...     1     1"
        )
        html_printer(A, "A")
        assert repr_html(A) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>1000000000000</td>\n" + "    <td>1000000</td>\n" * 2 + "    <td>INT64</td>\n"
            "    <td>fullr (iso)</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>0</th>\n"
            "      <th>1</th>\n"
            "      <th>...</th>\n" + "      <th>99...</th>\n" * 2 + "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            + "      <td>1</td>\n" * 2
            + "      <td>...</td>\n"
            + "      <td>1</td>\n" * 2
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            + "      <td>1</td>\n" * 2
            + "      <td>...</td>\n"
            + "      <td>1</td>\n" * 2
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 5 + "    </tr>\n"
            "    <tr>\n"
            "      <th>99...</th>\n"
            + "      <td>1</td>\n" * 2
            + "      <td>...</td>\n"
            + "      <td>1</td>\n" * 2
            + "    </tr>\n"
            "    <tr>\n"
            "      <th>99...</th>\n"
            + "      <td>1</td>\n" * 2
            + "      <td>...</td>\n"
            + "      <td>1</td>\n" * 2
            + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_repr_colheader_justify():
    v = Vector.from_coo([100, 161], [1.5, -2.25], size=1000, name="v")
    with display_options("display.colheader_justify", "left"):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index  val \n"
            "0  100    1.50\n"
            "1  161   -2.25"
        )
    with display_options("display.colheader_justify", "center"):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index   val\n"
            "0   100   1.50\n"
            "1   161  -2.25"
        )
        html_printer(v, "v")
        assert repr_html(v) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>2</td>\n"
            "    <td>1000</td>\n"
            "    <td>FP64</td>\n"
            "    <td>sparse</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: center;">\n'
            "      <th></th>\n"
            "      <th>index</th>\n"
            "      <th>val</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            "      <td>100</td>\n"
            "      <td>1.50</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            "      <td>161</td>\n"
            "      <td>-2.25</td>\n"
            "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_repr_html_no_mathjax():
    v = Vector.from_coo([100, 161], [1.5, -2.25], size=1000, name="v")
    with display_options("display.html.use_mathjax", False):
        html_printer(v, "v")
        assert repr_html(v) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>size</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>2</td>\n"
            "    <td>1000</td>\n"
            "    <td>FP64</td>\n"
            "    <td>sparse</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe tex2jax_ignore mathjax_ignore">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>index</th>\n"
            "      <th>val</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            "      <td>100</td>\n"
            "      <td>1.50</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            "      <td>161</td>\n"
            "      <td>-2.25</td>\n"
            "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_repr_html_ignores_notebook_repr_html(v):
    # Deliberately not pandas' output: with display.notebook_repr_html off, pandas'
    # DataFrame._repr_html_ returns None, but the table is shown either way.
    expected = repr_html(v)
    with display_options("display.notebook_repr_html", False):
        assert repr_html(v) == expected


def test_repr_wraps_wide_frame():
    # A frame wider than display.width wraps into blocks, each but the last ending in a
    # backslash column. With expand_frame_repr off it is never wrapped.
    A = Matrix.from_coo(
        [0, 0, 1, 1], [0, 11, 3, 7], [1.5, -2.0, 1e3, 0.25], nrows=2, ncols=12, name="A"
    )
    with display_options("display.max_columns", 30, "display.width", 40):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      4      2     12   FP64  bitmapr\n"
            "----------------------------------------------\n"
            "    0  1  2       3  4  5  6     7   \\\n"
            "0  1.5                                \n"
            "1             1000.0           0.25   \n"
            "\n"
            "  8  9  10   11  \n"
            "0          -2.0  \n"
            "1                "
        )
    with display_options("display.max_columns", 30, "display.width", 20):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      4      2     12   FP64  bitmapr\n"
            "----------------------------------------------\n"
            "    0  1  2   \\\n"
            "0  1.5         \n"
            "1              \n"
            "\n"
            "       3  4  5   \\\n"
            "0                 \n"
            "1  1000.0         \n"
            "\n"
            "  6     7  8  9   \\\n"
            "0                  \n"
            "1     0.25         \n"
            "\n"
            "  10   11  \n"
            "0    -2.0  \n"
            "1          "
        )
    with display_options("display.max_columns", 30, "display.expand_frame_repr", False):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      4      2     12   FP64  bitmapr\n"
            "----------------------------------------------\n"
            "    0  1  2       3  4  5  6     7  8  9  10   11\n"
            "0  1.5                                       -2.0\n"
            "1             1000.0           0.25              "
        )


def test_repr_max_rows_zero(monkeypatch):
    # display.max_rows=0 fits the rows to the terminal's height (LINES), less three
    # lines for the header, the dots and the prompt.
    v = Vector.from_coo([100, 161, 222], [1.5, -2.25, np.nan], size=1000, name="v")
    monkeypatch.setenv("LINES", "30")
    with display_options("display.max_rows", 0):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index   val\n"
            "0    100  1.50\n"
            "1    161 -2.25\n"
            "2    222   NaN"
        )
    v = Vector.from_coo(
        [100 + 61 * i for i in range(14)], [1.5 * i for i in range(14)], size=1000, name="v"
    )
    monkeypatch.setenv("LINES", "8")
    with display_options("display.max_rows", 0):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector     14  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "    index   val\n"
            "0     100   0.0\n"
            "1     161   1.5\n"
            "..    ...   ...\n"
            "9     649  13.5\n"
            "...   ...   ..."
        )
    # A terminal with room for one row leaves none to show (pandas raises TypeError on a
    # frame truncated to no rows).
    v = Vector.from_coo([100, 161, 222], [1.5, -1.0, 2.5], size=1000, name="v")
    monkeypatch.setenv("LINES", "4")
    with display_options("display.max_rows", 0):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      3  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "    index  val\n"
            "..    ...  ..."
        )
    # A Matrix shown as a grid reads the rows that fit, not min_rows of them
    rows = [0, 1, 2, 3, 36, 37, 38, 39]
    A = Matrix.from_coo(
        rows, [0, 1, 2, 0, 1, 2, 0, 1], [r * 10 + 1 for r in rows], nrows=40, ncols=3, name="A"
    )
    monkeypatch.setenv("LINES", "8")
    with display_options("display.max_rows", 0):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      8     40      3  INT64  bitmapr\n"
            "----------------------------------------------\n"
            "      0    1 2 \n"
            "0     1        \n"
            "1         11   \n"
            "..  ...  ... ..\n"
            "38  381        \n"
            "39       391   "
        )


def test_repr_max_rows_one():
    # With room for a single row, the first row is shown instead of a head and a tail
    v = Vector.from_coo(
        [100 + 61 * i for i in range(14)], [1.5 * i for i in range(14)], size=1000, name="v"
    )
    with display_options("display.max_rows", 1, "display.min_rows", 1):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector     14  1000   FP64  sparse\n"
            "-------------------------------------\n"
            "   index  val\n"
            "0    100  0.0\n"
            "..   ...  ..."
        )
    # display.min_rows=1 leaves room for one row too, so the first max_rows rows are shown
    B = Matrix.from_coo(
        [0, 1, 3, 20, 39], [0, 1, 2, 0, 2], [1, 2, 3, 4, 5], nrows=40, ncols=3, name="B"
    )
    with display_options("display.max_rows", 5, "display.min_rows", 1):
        repr_printer(B, "B")
        assert repr(B) == (
            '"B"        nvals  nrows  ncols  dtype    format\n'
            "gb.Matrix      5     40      3  INT64  hypercsr\n"
            "-----------------------------------------------\n"
            "    0  1  2\n"
            "0   1      \n"
            "1      2   \n"
            "2          \n"
            "3         3\n"
            "4          \n"
            ".. .. .. .."
        )


def test_repr_max_rows_below_min_rows():
    # The rows shown are the first and last half of min(min_rows, max_rows), or of
    # max_rows when min_rows is 0, so only those rows are read, each under its label
    rows = [0, 1, 2, 3, 36, 37, 38, 39]
    A = Matrix.from_coo(
        rows, [0, 1, 2, 0, 1, 2, 0, 1], [r * 10 + 1 for r in rows], nrows=40, ncols=3, name="A"
    )
    with display_options("display.max_rows", 4):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      8     40      3  INT64  bitmapr\n"
            "----------------------------------------------\n"
            "      0    1 2 \n"
            "0     1        \n"
            "1         11   \n"
            "..  ...  ... ..\n"
            "38  381        \n"
            "39       391   "
        )
    with display_options("display.max_rows", 6, "display.min_rows", 0):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      8     40      3  INT64  bitmapr\n"
            "----------------------------------------------\n"
            "      0    1    2\n"
            "0     1          \n"
            "1         11     \n"
            "2              21\n"
            "..  ...  ...  ...\n"
            "37            371\n"
            "38  381          \n"
            "39       391     "
        )
    # Fewer rows than min_rows
    C = Matrix.from_coo([0, 1, 2], [0, 1, 2], [1, 2, 3], nrows=3, ncols=3, name="C")
    with display_options("display.max_rows", 2):
        repr_printer(C, "C")
        assert repr(C) == (
            '"C"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      3      3      3  INT64  bitmapr\n"
            "----------------------------------------------\n"
            "    0 1   2\n"
            "0   1      \n"
            ".. .. .. ..\n"
            "2         3"
        )
    # A dense Matrix stays a grid: the COO form would show no more rows than the grid
    vals = np.arange(5, dtype=np.int64)[:, None] * 1000 + np.arange(4)[None, :] + 1
    D = Matrix.from_dense(vals, name="D")
    with display_options("display.max_rows", 3, "display.max_columns", 2):
        repr_printer(D, "D")
        assert repr(D) == (
            '"D"        nvals  nrows  ncols  dtype  format\n'
            "gb.Matrix     20      5      4  INT64   fullr\n"
            "---------------------------------------------\n"
            "       0  ...     3\n"
            "0      1  ...     4\n"
            "..   ...  ...   ...\n"
            "4   4001  ...  4004"
        )


@pytest.mark.parametrize("use_pandas", [True, False])
def test_repr_display_options_none(monkeypatch, use_pandas):
    # pandas takes None for max_rows, min_rows and max_columns as no limit. A repr shows up
    # to 150 rows or columns instead, and the first and last 75 of more: max_rows=None is
    # max_rows=151 with min_rows=150, so the COO form can show 150 entries and its "..." row.
    # A min_rows of None is max_rows, as in pandas.
    if use_pandas and pd is None:  # pragma: no cover (no pandas)
        pytest.skip("needs pandas")
    if not use_pandas:
        monkeypatch.setattr(formatting, "has_pandas", False)

    def lines(x):
        return repr(x).split("\n")[3:]  # skip the info header

    A = Matrix.from_coo([0, 1], [0, 1], [1, 2], nrows=100, ncols=3, name="A")
    with display_options("display.max_rows", None):
        assert len(lines(A)) == 1 + 100  # every row, though min_rows is 10
    # Past 151 rows, the rows shown are read, and the rest are not shown
    A = Matrix.from_dense(np.arange(152 * 2).reshape(152, 2), name="A")
    with display_options("display.max_rows", None):
        rows = lines(A)
        assert len(rows) == 1 + 75 + 1 + 75
        assert rows[1].split() == ["0", "0", "1"]
        assert rows[75].split() == ["74", "148", "149"]
        assert rows[76].split() == ["..", "...", "..."]
        assert rows[77].split() == ["77", "154", "155"]
        assert rows[-1].split() == ["151", "302", "303"]
        text, html = repr(A), repr_html(A)
    with display_options("display.max_rows", 151, "display.min_rows", 150):
        assert repr(A) == text
        assert repr_html(A) == html
    with display_options("display.max_rows", None):
        assert len(lines(A[:151, :].new(name="A"))) == 1 + 151
    # The COO form of more entries than 151
    v = Vector.from_coo(np.arange(0, 10000, 10), np.arange(1000), size=10000, name="v")
    with display_options("display.max_rows", None):
        rows = lines(v)
        assert len(rows) == 1 + 150 + 1
        assert rows[-2].split() == ["149", "1490", "149"]
        assert rows[-1].split() == ["...", "...", "..."]

    # The columns shown: 0 to 74 and 125 to 199
    expected = [*map(str, range(75)), "...", *map(str, range(125, 200))]
    B = Matrix.from_dense(np.arange(2 * 200).reshape(2, 200), name="B")
    with display_options("display.max_columns", None, "display.expand_frame_repr", False):
        assert lines(B)[0].split() == expected
        html = repr_html(B)
        header = html[html.index('class="dataframe"') :].split("</thead>")[0]
        assert header.count("<th>") == 1 + 151
        text = repr(B)
    with display_options("display.max_columns", 150, "display.expand_frame_repr", False):
        assert repr(B) == text
    # As with any max_columns, a wide frame wraps at display.width
    with display_options("display.max_columns", None, "display.width", 80):
        assert len(lines(B)) > 3

    # min_rows=None is max_rows, as pandas has it, for the grid and the COO form
    w = Vector.from_coo(np.arange(0, 10000, 100), np.arange(100), size=10000, name="w")
    for x in [A, w]:
        with display_options("display.max_rows", 6, "display.min_rows", None):
            text, html = repr(x), repr_html(x)
        with display_options("display.max_rows", 6, "display.min_rows", 6):
            assert repr(x) == text
            assert repr_html(x) == html

    # A Matrix too large to read whole
    C = Matrix(int, 2**60, 2**60, name="C")
    C[0, 0] = 1
    C[2**60 - 1, 2**60 - 1] = 2
    options = ("display.max_rows", None, "display.min_rows", None, "display.max_columns", None)
    with display_options(*options, "display.expand_frame_repr", False):
        rows = lines(C)
        assert len(rows) == 1 + 75 + 1 + 75
        assert rows[0].split()[75] == "..."
        assert rows[1].split()[:2] == ["0", "1"]
        assert rows[-1].split()[-1] == "2"


def test_repr_max_columns_one():
    # With room for a single column, the first column is shown instead of both ends
    A = Matrix.from_coo(
        [100, 300, 500], [0, 0, 0], [1.5, -2.25, np.nan], nrows=1000, ncols=1, name="A"
    )
    with display_options("display.max_columns", 1):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype  format\n'
            "gb.Matrix      3   1000      1   FP64     csc\n"
            "---------------------------------------------\n"
            "   row  ...\n"
            "0  100  ...\n"
            "1  300  ...\n"
            "2  500  ..."
        )
        html_printer(A, "A")
        assert repr_html(A) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>3</td>\n"
            "    <td>1000</td>\n"
            "    <td>1</td>\n"
            "    <td>FP64</td>\n"
            "    <td>csc</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>row</th>\n"
            "      <th>...</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            "      <td>100</td>\n"
            "      <td>...</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            "      <td>300</td>\n"
            "      <td>...</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>2</th>\n"
            "      <td>500</td>\n"
            "      <td>...</td>\n"
            "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )
    # The same for a Matrix and a Vector shown as a grid
    A = Matrix.from_coo(
        [0, 1, 2, 0, 2], [0, 0, 0, 3, 4], [1, 2, 3, 4, 5], nrows=3, ncols=5, name="A"
    )
    with display_options("display.max_columns", 1):
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols  dtype   format\n'
            "gb.Matrix      5      3      5  INT64  bitmapr\n"
            "----------------------------------------------\n"
            "   0  ...\n"
            "0  1  ...\n"
            "1  2  ...\n"
            "2  3  ..."
        )
    v = Vector.from_coo([0, 4], [1, 2], size=5, name="v")
    with display_options("display.max_columns", 1):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size  dtype  format\n'
            "gb.Vector      2     5  INT64  bitmap\n"
            "-------------------------------------\n"
            "index  0  ...\n"
            "value  1  ..."
        )


def test_infix_expr_repr_html(A, B, v):
    html_printer(v & v, "v & v")
    assert repr_html(v & v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorEwiseMultExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>VectorExpression</tt> for <tt>ewise_mult</tt>.<br>For example: <code>times(v & v)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v & v</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(v | v, "v | v")
    assert repr_html(v | v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorEwiseAddExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>VectorExpression</tt> for <tt>ewise_add</tt>.<br>For example: <code>plus(v | v)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v | v</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A @ v, "A @ v")
    assert repr_html(A @ v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorMatMulExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>VectorExpression</tt> for <tt>mxv</tt>.<br>For example: <code>plus_times(A<sub>1</sub> @ v)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> @ v</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>INT64</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(v @ A.T, "v @ A.T")
    assert repr_html(v @ A.T) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorMatMulExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>VectorExpression</tt> for <tt>vxm</tt>.<br>For example: <code>plus_times(v @ A<sub>1</sub>.T)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v @ A<sub>1</sub>.T</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>FP64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A & B.T, "A & B.T")
    assert repr_html(A & B.T) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixEwiseMultExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>ewise_mult</tt>.<br>For example: <code>times(A<sub>1</sub> & B<sub>1</sub>.T)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> & B<sub>1</sub>.T</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A | A, "A | A")
    assert repr_html(A | A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixEwiseAddExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>ewise_add</tt>.<br>For example: <code>plus(A<sub>1</sub> | A<sub>1</sub>)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> | A<sub>1</sub></pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    # Operands of two dtypes, so each dtype must sit under its own side's label
    F = Matrix.from_coo([0], [1], [2.5], nrows=1, ncols=5, name="F")
    html_printer(A | F, "A | F")
    assert repr_html(A | F) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixEwiseAddExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>ewise_add</tt>.<br>For example: <code>plus(A<sub>1</sub> | F)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> | F</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A @ B, "A @ B")
    assert repr_html(A @ B) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixMatMulExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>mxm</tt>.<br>For example: <code>plus_times(A<sub>1</sub> @ B<sub>1</sub>)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> @ B<sub>1</sub></pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>1</td>\n"
        "    <td>INT64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A.T @ B.T, "A.T @ B.T")
    assert repr_html(A.T @ B.T) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixMatMulExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>mxm</tt>.<br>For example: <code>plus_times(A<sub>1</sub>.T @ B<sub>1</sub>.T)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub>.T @ B<sub>1</sub>.T</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(v @ v, "v @ v")
    assert repr_html(v @ v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarMatMulExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>ScalarExpression</tt> for <tt>inner</tt>.<br>For example: <code>plus_times(v @ v)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v @ v</pre></td>\n'
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>FP64</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_infix_expr_repr(A, B, v):
    repr_printer(v & v, "v & v")
    assert repr(v & v) == (
        "gb.VectorEwiseMultExpr  size  left_dtype  right_dtype\n"
        "v & v                      5        FP64         FP64\n"
        "\n"
        "Do op(expr) to create a VectorExpression for ewise_mult.\n"
        "For example: times(v & v)"
    )
    repr_printer(v | v, "v | v")
    assert repr(v | v) == (
        "gb.VectorEwiseAddExpr  size  left_dtype  right_dtype\n"
        "v | v                     5        FP64         FP64\n"
        "\n"
        "Do op(expr) to create a VectorExpression for ewise_add.\n"
        "For example: plus(v | v)"
    )
    repr_printer(A @ v, "A @ v")
    assert repr(A @ v) == (
        "gb.VectorMatMulExpr  size  left_dtype  right_dtype\n"
        "A_1 @ v                 1       INT64         FP64\n"
        "\n"
        "Do op(expr) to create a VectorExpression for mxv.\n"
        "For example: plus_times(A_1 @ v)"
    )
    repr_printer(v @ A.T, "v @ A.T")
    assert repr(v @ A.T) == (
        "gb.VectorMatMulExpr  size  left_dtype  right_dtype\n"
        "v @ A_1.T               1        FP64        INT64\n"
        "\n"
        "Do op(expr) to create a VectorExpression for vxm.\n"
        "For example: plus_times(v @ A_1.T)"
    )
    repr_printer(A & B.T, "A & B.T")
    assert repr(A & B.T) == (
        "gb.MatrixEwiseMultExpr  nrows  ncols  left_dtype  right_dtype\n"
        "A_1 & B_1.T                 1      5       INT64        INT64\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for ewise_mult.\n"
        "For example: times(A_1 & B_1.T)"
    )
    repr_printer(A | A, "A | A")
    assert repr(A | A) == (
        "gb.MatrixEwiseAddExpr  nrows  ncols  left_dtype  right_dtype\n"
        "A_1 | A_1                  1      5       INT64        INT64\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for ewise_add.\n"
        "For example: plus(A_1 | A_1)"
    )
    repr_printer(A @ B, "A @ B")
    assert repr(A @ B) == (
        "gb.MatrixMatMulExpr  nrows  ncols  left_dtype  right_dtype\n"
        "A_1 @ B_1                1      1       INT64        INT64\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for mxm.\n"
        "For example: plus_times(A_1 @ B_1)"
    )
    repr_printer(A.T @ B.T, "A.T @ B.T")
    assert repr(A.T @ B.T) == (
        "gb.MatrixMatMulExpr  nrows  ncols  left_dtype  right_dtype\n"
        "A_1.T @ B_1.T            5      5       INT64        INT64\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for mxm.\n"
        "For example: plus_times(A_1.T @ B_1.T)"
    )
    repr_printer(v @ v, "v @ v")
    assert repr(v @ v) == (
        "gb.ScalarMatMulExpr  left_dtype  right_dtype\n"
        "v @ v                      FP64         FP64\n"
        "\n"
        "Do op(expr) to create a ScalarExpression for inner.\n"
        "For example: plus_times(v @ v)"
    )


def test_scalar_infix_expr_repr_literal():
    # A literal shows its value and its own type, as it has no dtype until an op types it
    s = Scalar.from_value(5, dtype=dtypes.INT8, name="s_1")
    repr_printer(s & 1, "s & 1")
    assert repr(s & 1) == (
        "gb.ScalarEwiseMultExpr  left_dtype  right_dtype\n"
        "s_1 & 1                       INT8          int\n"
        "\n"
        "Do op(expr) to create a ScalarExpression for ewise_mult.\n"
        "For example: times(s_1 & 1)"
    )
    repr_printer(0.5 | s, "0.5 | s")
    assert repr(0.5 | s) == (
        "gb.ScalarEwiseAddExpr  left_dtype  right_dtype\n"
        "0.5 | s_1                   float         INT8\n"
        "\n"
        "Do op(expr) to create a ScalarExpression for ewise_add.\n"
        "For example: plus(0.5 | s_1)"
    )
    html = repr_html(s & 1)
    assert "<pre>s<sub>1</sub> & 1</pre>" in html
    assert "<td>INT8</td>\n    <td>int</td>" in html


@autocompute
def test_scalar_infix_expr_repr_auto():
    # As for Vector, only BOOL `x & y` and `x | y` compute without an op, to show the result
    s = Scalar.from_value(5, dtype=dtypes.INT8, name="s_1")
    repr_printer(s & s, "s & s")
    assert repr(s & s) == (
        "gb.ScalarEwiseMultExpr  left_dtype  right_dtype\n"
        "s_1 & s_1                     INT8         INT8\n"
        "\n"
        "Do op(expr) to create a ScalarExpression for ewise_mult.\n"
        "For example: times(s_1 & s_1)"
    )
    assert "Result" not in repr(s | 1)
    assert '<div class="gb-scalar">' not in repr_html(s & s)
    t = Scalar.from_value(True, name="t")
    repr_printer(t & True, "t & True")
    assert repr(t & True) == (
        "gb.ScalarEwiseMultExpr  left_dtype  right_dtype\n"
        "t & True                      BOOL         bool\n"
        "\n"
        '"Result"   value  dtype\n'
        "gb.Scalar   True   BOOL\n"
        "\n"
        "Do op(expr) to create a ScalarExpression for ewise_mult.\n"
        "For example: times(t & True)"
    )
    html = repr_html(False | t)
    assert '<div class="gb-scalar">' in html
    assert "<td>True</td>\n    <td>BOOL</td>" in html


def test_inner_outer_repr_html(v):
    html_printer(v.inner(v), "v.inner(v)")
    assert repr_html(v.inner(v)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v.inner(v, op=semiring.plus_times[FP64])</pre></td>\n'
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(v.outer(v), "v.outer(v)")
    assert repr_html(v.outer(v)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v.outer(v, op=semiring.any_times[FP64])</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>5</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_inner_outer_repr(v):
    # XXX: hmm, having `(GrB_Matrix)` here isn't so pretty
    repr_printer(v.inner(v), "v.inner(v)")
    assert repr(v.inner(v)) == (
        "gb.ScalarExpression                                   dtype\n"
        "v.inner((GrB_Matrix)v, op=semiring.plus_times[FP64])   FP64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )
    repr_printer(v.outer(v), "v.outer(v)")
    assert repr(v.outer(v)) == (
        "gb.MatrixExpression                                              nrows  ncols  dtype\n"
        "(GrB_Matrix)v.outer((GrB_Matrix)v, op=semiring.any_times[FP64])      5      5   FP64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )


@autocompute
def test_autocompute(A, B, v):
    repr_printer(A & A, "A & A")
    assert repr(A & A) == (
        "gb.MatrixEwiseMultExpr  nrows  ncols  left_dtype  right_dtype\n"
        "A_1 & A_1                   1      5       INT64        INT64\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for ewise_mult.\n"
        "For example: times(A_1 & A_1)"
    )
    repr_printer(A.ewise_add(A), "A.ewise_add(A)")
    assert repr(A.ewise_add(A)) == (
        "gb.MatrixExpression                        nrows  ncols  dtype\n"
        "A_1.ewise_add(A_1, op=monoid.plus[INT64])      1      5  INT64\n"
        "\n"
        '"Result"   nvals  nrows  ncols  dtype\n'
        "gb.Matrix      3      1      5  INT64\n"
        "-------------------------------------\n"
        "   0 1  2 3  4\n"
        "0  0    2    4\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )

    BIG = Vector(int, size=2**55)
    small = Vector(int, size=2**55)
    BIG[:] = 1
    small[0] = 2
    # The column count and a width those columns fit in are fixed, so the repr is the same
    # with or without pandas, and under any pandas version.
    with display_options("display.max_columns", 4, "display.width", 100):
        repr_printer(BIG.ewise_mult(small), "BIG.ewise_mult(small)")
        assert repr(BIG.ewise_mult(small)) == (
            "gb.VectorExpression                                       size  dtype\n"
            "v_0.ewise_mult(v_1, op=binary.times[INT64])  36028797018963968  INT64\n"
            "\n"
            '"Result"   nvals               size  dtype\n'
            "gb.Vector      1  36028797018963968  INT64\n"
            "------------------------------------------\n"
            "index 0                 1                  ... 36028797018963966 36028797018963967\n"
            "value                 2                    ...                                    \n"
            "\n"
            "Do expr.new() or other << expr to calculate the expression."
        )
    repr_printer(BIG.ewise_add(small), "BIG.ewise_add(small)")
    assert repr(BIG.ewise_add(small)) == (
        "gb.VectorExpression                                     size  dtype\n"
        "v_0.ewise_add(v_1, op=monoid.plus[INT64])  36028797018963968  INT64\n"
        "\n"
        "Result is too large to compute!\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )
    BIG_bool = BIG.dup(dtype=bool)
    small_bool = small.dup(dtype=bool)
    small_bool[0] = False
    repr_printer(BIG_bool | small_bool, "BIG_bool | small_bool")
    assert repr(BIG_bool | small_bool) == (
        "gb.VectorEwiseAddExpr               size  left_dtype  right_dtype\n"
        "v_6 | v_7              36028797018963968        BOOL         BOOL\n"
        "\n"
        "Result is too large to compute!\n"
        "\n"
        "Do op(expr) to create a VectorExpression for ewise_add.\n"
        "For example: plus(v_6 | v_7)"
    )
    C = A.dup(dtype=bool)
    repr_printer(C & C, "C & C")
    assert repr(C & C) == (
        "gb.MatrixEwiseMultExpr  nrows  ncols  left_dtype  right_dtype\n"
        "M_2 & M_2                   1      5        BOOL         BOOL\n"
        "\n"
        '"Result"   nvals  nrows  ncols  dtype\n'
        "gb.Matrix      3      1      5   BOOL\n"
        "-------------------------------------\n"
        "       0 1     2 3     4\n"
        "0  False    True    True\n"
        "\n"
        "Do op(expr) to create a MatrixExpression for ewise_mult.\n"
        "For example: times(M_2 & M_2)"
    )


@autocompute
def test_autocompute_html(A, B, v):
    html_printer(A & A, "A & A")
    assert repr_html(A & A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixEwiseMultExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>ewise_mult</tt>.<br>For example: <code>times(A<sub>1</sub> & A<sub>1</sub>)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub> & A<sub>1</sub></pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A.ewise_add(A), "A.ewise_add(A)")
    assert repr_html(A.ewise_add(A)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt><b>gb.MatrixExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A<sub>1</sub>.ewise_add(A<sub>1</sub>, op=monoid.plus[INT64])</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>0</td>\n"
        "      <td></td>\n"
        "      <td>2</td>\n"
        "      <td></td>\n"
        "      <td>4</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )

    BIG = Vector(int, size=2**55)
    small = Vector(int, size=2**55)
    BIG[:] = 1
    small[0] = 2
    html_printer(BIG.ewise_mult(small), "BIG.ewise_mult(small)")
    assert repr_html(BIG.ewise_mult(small)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt><b>gb.VectorExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v<sub>0</sub>.ewise_mult(v<sub>1</sub>, op=binary.times[INT64])</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>36028797018963968</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "      <th>5</th>\n"
        "      <th>6</th>\n"
        "      <th>7</th>\n"
        "      <th>8</th>\n"
        "      <th>9</th>\n"
        "      <th>10</th>\n"
        "      <th>11</th>\n"
        "      <th>12</th>\n"
        "      <th>13</th>\n"
        "      <th>14</th>\n"
        "      <th>15</th>\n"
        "      <th>16</th>\n"
        "      <th>17</th>\n"
        "      <th>18</th>\n"
        "      <th>19</th>\n"
        "      <th>20</th>\n"
        "      <th>21</th>\n"
        "      <th>22</th>\n"
        "      <th>23</th>\n"
        "      <th>24</th>\n"
        "      <th>25</th>\n"
        "      <th>26</th>\n"
        "      <th>27</th>\n"
        "      <th>28</th>\n"
        "      <th>29</th>\n"
        "      <th>30</th>\n"
        "      <th>31</th>\n"
        "      <th>32</th>\n"
        "      <th>33</th>\n"
        "      <th>34</th>\n"
        "      <th>35</th>\n"
        "      <th>36</th>\n"
        "      <th>37</th>\n"
        "      <th>38</th>\n"
        "      <th>39</th>\n"
        "      <th>...</th>\n"
        "      <th>36028797018963928</th>\n"
        "      <th>36028797018963929</th>\n"
        "      <th>36028797018963930</th>\n"
        "      <th>36028797018963931</th>\n"
        "      <th>36028797018963932</th>\n"
        "      <th>36028797018963933</th>\n"
        "      <th>36028797018963934</th>\n"
        "      <th>36028797018963935</th>\n"
        "      <th>36028797018963936</th>\n"
        "      <th>36028797018963937</th>\n"
        "      <th>36028797018963938</th>\n"
        "      <th>36028797018963939</th>\n"
        "      <th>36028797018963940</th>\n"
        "      <th>36028797018963941</th>\n"
        "      <th>36028797018963942</th>\n"
        "      <th>36028797018963943</th>\n"
        "      <th>36028797018963944</th>\n"
        "      <th>36028797018963945</th>\n"
        "      <th>36028797018963946</th>\n"
        "      <th>36028797018963947</th>\n"
        "      <th>36028797018963948</th>\n"
        "      <th>36028797018963949</th>\n"
        "      <th>36028797018963950</th>\n"
        "      <th>36028797018963951</th>\n"
        "      <th>36028797018963952</th>\n"
        "      <th>36028797018963953</th>\n"
        "      <th>36028797018963954</th>\n"
        "      <th>36028797018963955</th>\n"
        "      <th>36028797018963956</th>\n"
        "      <th>36028797018963957</th>\n"
        "      <th>36028797018963958</th>\n"
        "      <th>36028797018963959</th>\n"
        "      <th>36028797018963960</th>\n"
        "      <th>36028797018963961</th>\n"
        "      <th>36028797018963962</th>\n"
        "      <th>36028797018963963</th>\n"
        "      <th>36028797018963964</th>\n"
        "      <th>36028797018963965</th>\n"
        "      <th>36028797018963966</th>\n"
        "      <th>36028797018963967</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>2</td>\n"
        + "      <td></td>\n" * 39
        + "      <td>...</td>\n"
        + "      <td></td>\n" * 40
        + "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    html_printer(BIG.ewise_add(small), "BIG.ewise_add(small)")
    assert repr_html(BIG.ewise_add(small)) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v<sub>0</sub>.ewise_add(v<sub>1</sub>, op=monoid.plus[INT64])</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>36028797018963968</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        '</summary><span style="color: red">Result is too large to compute!</span></details></div>'
    )
    BIG_bool = BIG.dup(dtype=bool)
    small_bool = small.dup(dtype=bool)
    small_bool[0] = False
    html_printer(BIG_bool | small_bool, "BIG_bool | small_bool")
    assert repr_html(BIG_bool | small_bool) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorEwiseAddExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>VectorExpression</tt> for <tt>ewise_add</tt>.<br>For example: <code>plus(v<sub>6</sub> | v<sub>7</sub>)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v<sub>6</sub> | v<sub>7</sub></pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>left_dtype</pre></td>\n"
        "    <td><pre>right_dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>36028797018963968</td>\n" + "    <td>BOOL</td>\n" * 2 + "  </tr>\n"
        "</table>\n"
        "</div>\n"
        '</summary><span style="color: red">Result is too large to compute!</span></details></div>'
    )
    C = A.dup(dtype=bool)
    html_printer(C & C, "C & C")
    assert repr_html(C & C) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt><b>gb.MatrixEwiseMultExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>op(expr)</code> to create a <tt>MatrixExpression</tt> for <tt>ewise_mult</tt>.<br>For example: <code>times(M<sub>2</sub> & M<sub>2</sub>)</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>M<sub>2</sub> & M<sub>2</sub></pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>3</td>\n"
        "    <td>1</td>\n"
        "    <td>5</td>\n"
        "    <td>BOOL</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>False</td>\n"
        "      <td></td>\n"
        "      <td>True</td>\n"
        "      <td></td>\n"
        "      <td>True</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_display_nan():
    v = Vector.from_coo([0, 1], [1.0, np.nan], size=3, name="v")
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size  dtype  format\n'
        "gb.Vector      2     3   FP64  bitmap\n"
        "-------------------------------------\n"
        "index    0    1 2\n"
        "value  1.0  nan  "
    )
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>2</td>\n"
        "    <td>3</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmap</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>1.0</td>\n"
        "      <td>nan</td>\n"
        "      <td></td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    A = Matrix.from_coo([0, 0], [0, 1], [1.0, np.nan], ncols=3, nrows=2, name="A")
    repr_printer(A, "A")
    assert repr(A) == (
        '"A"        nvals  nrows  ncols  dtype   format\n'
        "gb.Matrix      2      2      3   FP64  bitmapr\n"
        "----------------------------------------------\n"
        "     0    1 2\n"
        "0  1.0  nan  \n"
        "1            "
    )
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n" + "    <td>2</td>\n" * 2 + "    <td>3</td>\n"
        "    <td>FP64</td>\n"
        "    <td>bitmapr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>1.0</td>\n"
        "      <td>nan</td>\n"
        "      <td></td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n" + "      <td></td>\n" * 3 + "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_large_iso():
    A = Matrix(int, nrows=2**60, ncols=2**60)
    A[:, :] << 1
    repr_printer(A, "A")
    assert repr(A) == (
        '"M_0"                    nvals                nrows                ncols  dtype       format\n'
        "gb.Matrix  9223372036854775807  1152921504606846976  1152921504606846976  INT64  fullr (iso)\n"
        "--------------------------------------------------------------------------------------------\n"
        "                    0                    ... 1152921504606846975\n"
        "0                                     1  ...                   1\n"
        "1                                     1  ...                   1\n"
        "2                                     1  ...                   1\n"
        "3                                     1  ...                   1\n"
        "4                                     1  ...                   1\n"
        "...                                 ...  ...                 ...\n"
        "1152921504606846971                   1  ...                   1\n"
        "1152921504606846972                   1  ...                   1\n"
        "1152921504606846973                   1  ...                   1\n"
        "1152921504606846974                   1  ...                   1\n"
        "1152921504606846975                   1  ...                   1"
    )
    repr_printer(A.T, "A.T")
    assert repr(A.T) == (
        '"M_0.T"                            nvals                nrows                ncols  dtype       format\n'
        "gb.TransposedMatrix  9223372036854775807  1152921504606846976  1152921504606846976  INT64  fullc (iso)\n"
        "------------------------------------------------------------------------------------------------------\n"
        "                    0                    ... 1152921504606846975\n"
        "0                                     1  ...                   1\n"
        "1                                     1  ...                   1\n"
        "2                                     1  ...                   1\n"
        "3                                     1  ...                   1\n"
        "4                                     1  ...                   1\n"
        "...                                 ...  ...                 ...\n"
        "1152921504606846971                   1  ...                   1\n"
        "1152921504606846972                   1  ...                   1\n"
        "1152921504606846973                   1  ...                   1\n"
        "1152921504606846974                   1  ...                   1\n"
        "1152921504606846975                   1  ...                   1"
    )
    repr_printer(A.S, "A.S")
    assert repr(A.S) == (
        '"M_0.S"                       nvals                nrows                ncols  dtype       format\n'
        "StructuralMask\n"
        "of gb.Matrix    9223372036854775807  1152921504606846976  1152921504606846976  INT64  fullr (iso)\n"
        "-------------------------------------------------------------------------------------------------\n"
        "                    0                    ... 1152921504606846975\n"
        "0                                     1  ...                   1\n"
        "1                                     1  ...                   1\n"
        "2                                     1  ...                   1\n"
        "3                                     1  ...                   1\n"
        "4                                     1  ...                   1\n"
        "...                                 ...  ...                 ...\n"
        "1152921504606846971                   1  ...                   1\n"
        "1152921504606846972                   1  ...                   1\n"
        "1152921504606846973                   1  ...                   1\n"
        "1152921504606846974                   1  ...                   1\n"
        "1152921504606846975                   1  ...                   1"
    )
    v = Vector(int, size=2**60)
    v[:] = 1
    repr_printer(v, "v")
    assert repr(v) == (
        '"v_0"                    nvals                 size  dtype      format\n'
        "gb.Vector  1152921504606846976  1152921504606846976  INT64  full (iso)\n"
        "----------------------------------------------------------------------\n"
        "index 0                    ... 1152921504606846975\n"
        "value                   1  ...                   1"
    )
    repr_printer(v.S, "v.S")
    assert repr(v.S) == (
        '"v_0.S"                       nvals                 size  dtype      format\n'
        "StructuralMask\n"
        "of gb.Vector    1152921504606846976  1152921504606846976  INT64  full (iso)\n"
        "---------------------------------------------------------------------------\n"
        "index 0                    ... 1152921504606846975\n"
        "value                   1  ...                   1"
    )


def test_index_expr_vector(v):
    repr_printer(v[0], "v[0]")
    assert repr(v[0]) == (
        "gb.ScalarIndexExpr  dtype\n"
        "v[0]                 FP64\n"
        "\n"
        "This expression may be used to extract or assign a Scalar.\n"
        "Example extract: v[0].new()\n"
        "Example assign: v[0] << s"
    )
    repr_printer(v[[0, 1]], "v[[0, 1]]")
    assert repr(v[[0, 1]]) == (
        "gb.VectorIndexExpr  size  dtype\n"
        "v[[0, 1]]              2   FP64\n"
        "\n"
        "This expression may be used to extract or assign a Vector.\n"
        "Example extract: v[[0, 1]].new()\n"
        "Example assign: v[[0, 1]] << v"
    )
    repr_printer(v[1:3], "v[1:3]")
    assert repr(v[1:3]) == (
        "gb.VectorIndexExpr  size  dtype\n"
        "v[1:3]                 2   FP64\n"
        "\n"
        "This expression may be used to extract or assign a Vector.\n"
        "Example extract: v[1:3].new()\n"
        "Example assign: v[1:3] << v"
    )
    repr_printer(v[::2], "v[::2]")
    assert repr(v[::2]) == (
        "gb.VectorIndexExpr  size  dtype\n"
        "v[::2]                 3   FP64\n"
        "\n"
        "This expression may be used to extract or assign a Vector.\n"
        "Example extract: v[::2].new()\n"
        "Example assign: v[::2] << v"
    )
    repr_printer(v[[0] * 50], "v[[0] * 50]")
    assert repr(v[[0] * 50]) == (
        "gb.VectorIndexExpr  size  dtype\n"
        "v[[0, 0, 0, ...]]     50   FP64\n"
        "\n"
        "This expression may be used to extract or assign a Vector.\n"
        "Example extract: v[[0, 0, 0, ...]].new()\n"
        "Example assign: v[[0, 0, 0, ...]] << v"
    )


def test_index_expr_vector_html(v):
    html_printer(v[0], "v[0]")
    assert repr_html(v[0]) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarIndexExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>This expression may be used to extract or assign a <tt>Scalar</tt>.<br>Example extract: <code>v[0].new()</code><br>Example assign: <code>v[0] << s</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v[0]</pre></td>\n'
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(v[[0, 1]], "v[[0, 1]]")
    assert repr_html(v[[0, 1]]) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.VectorIndexExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>This expression may be used to extract or assign a <tt>Vector</tt>.<br>Example extract: <code>v[[0, 1]].new()</code><br>Example assign: <code>v[[0, 1]] << v</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v[[0, 1]]</pre></td>\n'
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>2</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_index_expr_matrix(A):
    repr_printer(A[0, 1], "A[0, 1]")
    assert repr(A[0, 1]) == (
        "gb.ScalarIndexExpr  dtype\n"
        "A_1[0, 1]           INT64\n"
        "\n"
        "This expression may be used to extract or assign a Scalar.\n"
        "Example extract: A_1[0, 1].new()\n"
        "Example assign: A_1[0, 1] << s"
    )
    repr_printer(A[:2, [1, 2]], "A[:2, [1, 2]]")
    assert repr(A[:2, [1, 2]]) == (
        "gb.MatrixIndexExpr  nrows  ncols  dtype\n"
        "A_1[:, [1, 2]]          1      2  INT64\n"
        "\n"
        "This expression may be used to extract or assign a Matrix.\n"
        "Example extract: A_1[:, [1, 2]].new()\n"
        "Example assign: A_1[:, [1, 2]] << M"
    )


def test_index_expr_matrix_html(A):
    html_printer(A[0, 1], "A[0, 1]")
    assert repr_html(A[0, 1]) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarIndexExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>This expression may be used to extract or assign a <tt>Scalar</tt>.<br>Example extract: <code>A_1[0, 1].new()</code><br>Example assign: <code>A_1[0, 1] << s</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A_1[0, 1]</pre></td>\n'
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )
    html_printer(A[:2, [1, 2]], "A[:2, [1, 2]]")
    assert repr_html(A[:2, [1, 2]]) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.MatrixIndexExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>This expression may be used to extract or assign a <tt>Matrix</tt>.<br>Example extract: <code>A_1[:, [1, 2]].new()</code><br>Example assign: <code>A_1[:, [1, 2]] << M</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>A_1[:, [1, 2]]</pre></td>\n'
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>2</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


def test_scalar_as_vector():
    s = Scalar.from_value(5, is_cscalar=False)  # pragma: is_grbscalar
    v = s._as_vector()
    repr_printer(v, "v")
    assert repr(v) == (
        '"(GrB_Vector)s_0"  nvals  size  dtype      format\n'
        "gb.Vector              1     1  INT64  full (iso)\n"
        "-------------------------------------------------\n"
        "index  0\n"
        "value  5"
    )
    expr = v.reduce()
    repr_printer(expr, "expr")
    assert repr(expr) == (
        "gb.ScalarExpression                         dtype\n"
        "(GrB_Vector)s_0.reduce(monoid.plus[INT64])  INT64\n"
        "\n"
        "Do expr.new() or other << expr to calculate the expression."
    )
    html_printer(v, "v")
    assert repr_html(v) == (
        f"{CSS_STYLE}"
        '<div class="gb-scalar"><tt>s<sub>0</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Scalar</pre></td>\n'
        "    <td><pre>value</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</div>"
    )
    html_printer(expr, "expr")
    assert repr_html(expr) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details"><summary class="gb-expr-summary"><tt><b>gb.ScalarExpression</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression.</em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>s<sub>0</sub>.reduce(monoid.plus[INT64])</pre></td>\n'
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>INT64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary></details></div>"
    )


@autocompute
def test_index_expr_autocompute(v):
    html_printer(v[[0, 1]], "v[[0, 1]]")
    assert repr_html(v[[0, 1]]) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt><b>gb.VectorIndexExpr</b></tt>&nbsp;<span class="expr-tooltip"><span class="tooltip-circle">?</span><span class="tooltip-text"><em>This expression may be used to extract or assign a <tt>Vector</tt>.<br>Example extract: <code>v[[0, 1]].new()</code><br>Example assign: <code>v[[0, 1]] << v</code></em></span></span><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>v[[0, 1]]</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>2</td>\n"
        "    <td>FP64</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td>0.0</td>\n"
        "      <td></td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_udt():
    record_dtype = np.dtype([("x", np.bool_), ("y", np.int64)], align=True)
    udt = dtypes.register_anonymous(record_dtype, "record_dtype")
    v = Vector(udt, size=2)
    v[:] = (False, 2)
    v[1] = (True, 3)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v_0"      nvals  size         dtype  format\n'
        "gb.Vector      2     2  record_dtype    full\n"
        "--------------------------------------------\n"
        "index           0          1\n"
        "value  (False, 2)  (True, 3)"
    )
    A = Matrix(udt, nrows=1, ncols=3)
    A[:, :2] = 0
    repr_printer(A, "A")
    assert repr(A) == (
        '"M_0"      nvals  nrows  ncols         dtype         format\n'
        "gb.Matrix      2      1      3  record_dtype  bitmapr (iso)\n"
        "-----------------------------------------------------------\n"
        "            0           1 2\n"
        "0  (False, 0)  (False, 0)  "
    )
    np_dtype = np.dtype("(3,)uint16")
    udt2 = dtypes.register_anonymous(np_dtype, "has_subdtype")
    v = Vector(udt2, size=2)
    v[:] = (1, 2, 3)
    v[1] = (3, 2, 1)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v_1"      nvals  size         dtype  format\n'
        "gb.Vector      2     2  has_subdtype    full\n"
        "--------------------------------------------\n"
        "index          0          1\n"
        "value  [1, 2, 3]  [3, 2, 1]"
    )
    A = Matrix(udt2, nrows=1, ncols=3)
    A[:, :2] = 1
    repr_printer(A, "A")
    assert repr(A) == (
        '"M_1"      nvals  nrows  ncols         dtype         format\n'
        "gb.Matrix      2      1      3  has_subdtype  bitmapr (iso)\n"
        "-----------------------------------------------------------\n"
        "           0          1 2\n"
        "0  [1, 1, 1]  [1, 1, 1]  "
    )


def test_udt_one_field_repr():
    # A record with one field shows as a 1-tuple, trailing comma included
    udt = dtypes.register_anonymous(np.dtype([("one_field_x", np.int16)]), "one_field")
    v = Vector(udt, size=3, name="v")
    v[0] = (5,)
    v[2] = (-7,)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size      dtype  format\n'
        "gb.Vector      2     3  one_field  bitmap\n"
        "-----------------------------------------\n"
        "index     0 1      2\n"
        "value  (5,)    (-7,)"
    )
    # In COO form too (pandas raises TypeError on the record column)
    v = Vector(udt, size=1000, name="v")
    v[100] = (5,)
    v[500] = (-7,)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size      dtype  format\n'
        "gb.Vector      2  1000  one_field  sparse\n"
        "-----------------------------------------\n"
        "   index    val\n"
        "0    100   (5,)\n"
        "1    500  (-7,)"
    )


def test_truncated_udt_repr():
    # The rows and columns shown are read with extract and assign, which need no
    # operator, so a UDT object too large to show whole also shows without Numba
    udt = dtypes.register_anonymous(np.dtype([("tr_x", np.int16)]), "tr_rec")
    v = Vector(udt, size=300, name="v")
    v[:] = (1,)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size   dtype      format\n'
        "gb.Vector    300   300  tr_rec  full (iso)\n"
        "------------------------------------------\n"
        "index   0     1     2     3     4     5    ...   294   295   296   297   298   299\n"
        "value  (1,)  (1,)  (1,)  (1,)  (1,)  (1,)  ...  (1,)  (1,)  (1,)  (1,)  (1,)  (1,)"
    )
    A = Matrix(udt, nrows=100, ncols=300, name="A")
    A[0, :] = (2,)
    A[99, 299] = (3,)
    repr_printer(A, "A")
    assert repr(A) == (
        '"A"        nvals  nrows  ncols   dtype    format\n'
        "gb.Matrix    301    100    300  tr_rec  hypercsr\n"
        "------------------------------------------------\n"
        "     0     1     2     3     4     5    ...   294   295   296   297   298   299\n"
        "0   (2,)  (2,)  (2,)  (2,)  (2,)  (2,)  ...  (2,)  (2,)  (2,)  (2,)  (2,)  (2,)\n"
        "1                                       ...                                    \n"
        "2                                       ...                                    \n"
        "3                                       ...                                    \n"
        "4                                       ...                                    \n"
        "..   ...   ...   ...   ...   ...   ...  ...   ...   ...   ...   ...   ...   ...\n"
        "95                                      ...                                    \n"
        "96                                      ...                                    \n"
        "97                                      ...                                    \n"
        "98                                      ...                                    \n"
        "99                                      ...                                (3,)"
    )
    repr_printer(A.T, "A.T")
    assert repr(A.T) == (
        '"A.T"                nvals  nrows  ncols   dtype    format\n'
        "gb.TransposedMatrix    301    300    100  tr_rec  hypercsc\n"
        "----------------------------------------------------------\n"
        "       0  1  2  3  4  5  6  7  8  9  10  ... 89 90 91 92 93 94 95 96 97 98    99\n"
        "0    (2,)                                ...                                    \n"
        "1    (2,)                                ...                                    \n"
        "2    (2,)                                ...                                    \n"
        "3    (2,)                                ...                                    \n"
        "4    (2,)                                ...                                    \n"
        "..    ... .. .. .. .. .. .. .. .. .. ..  ... .. .. .. .. .. .. .. .. .. ..   ...\n"
        "295  (2,)                                ...                                    \n"
        "296  (2,)                                ...                                    \n"
        "297  (2,)                                ...                                    \n"
        "298  (2,)                                ...                                    \n"
        "299  (2,)                                ...                                (3,)"
    )


def test_sparse_array_udt_repr():
    # An array UDT in COO form shows a list per entry, as the dense grid does
    udt = dtypes.register_anonymous(np.dtype((np.int8, (3,))), "int8x3")
    v = Vector(udt, size=1000, name="v")
    v[100] = (1, 2, 3)
    v[500] = (-1, 0, 1)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v"        nvals  size   dtype  format\n'
        "gb.Vector      2  1000  int8x3  sparse\n"
        "--------------------------------------\n"
        "   index         val\n"
        "0    100   [1, 2, 3]\n"
        "1    500  [-1, 0, 1]"
    )
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>2</td>\n"
        "    <td>1000</td>\n"
        "    <td>int8x3</td>\n"
        "    <td>sparse</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>index</th>\n"
        "      <th>val</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>100</td>\n"
        "      <td>[1, 2, 3]</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "      <td>500</td>\n"
        "      <td>[-1, 0, 1]</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    A = Matrix(udt, nrows=1000, ncols=1000, name="A")
    A[100, 5] = (1, 2, 3)
    A[300, 7] = (4, -5, 6)
    repr_printer(A, "A")
    assert repr(A) == (
        '"A"        nvals  nrows  ncols   dtype    format\n'
        "gb.Matrix      2   1000   1000  int8x3  hypercsr\n"
        "------------------------------------------------\n"
        "   row  col         val\n"
        "0  100    5   [1, 2, 3]\n"
        "1  300    7  [4, -5, 6]"
    )
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>2</td>\n" + "    <td>1000</td>\n" * 2 + "    <td>int8x3</td>\n"
        "    <td>hypercsr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>row</th>\n"
        "      <th>col</th>\n"
        "      <th>val</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "      <td>100</td>\n"
        "      <td>5</td>\n"
        "      <td>[1, 2, 3]</td>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "      <td>300</td>\n"
        "      <td>7</td>\n"
        "      <td>[4, -5, 6]</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_sparse_udt_repr_past_max_rows():
    # More values than display.max_rows: the first min_rows are read with an iterator
    rec = dtypes.register_anonymous(
        np.dtype([("rh_x", np.int16), ("rh_y", np.float32)]), "rec_head"
    )
    arr = dtypes.register_anonymous(np.dtype((np.int8, (3,))), "int8x3")
    v = Vector(rec, size=1000, name="v")
    A = Matrix(arr, nrows=1000, ncols=1000, name="A")
    for i in range(5):
        v[100 + 100 * i] = (i, i / 2)
        A[100 + 100 * i, i] = (i, -i, 2 * i)
    with display_options("display.max_rows", 4, "display.min_rows", 2):
        repr_printer(v, "v")
        assert repr(v) == (
            '"v"        nvals  size     dtype  format\n'
            "gb.Vector      5  1000  rec_head  sparse\n"
            "----------------------------------------\n"
            "    index       val\n"
            "0     100  (0, 0.0)\n"
            "1     200  (1, 0.5)\n"
            "...   ...       ..."
        )
        repr_printer(A, "A")
        assert repr(A) == (
            '"A"        nvals  nrows  ncols   dtype    format\n'
            "gb.Matrix      5   1000   1000  int8x3  hypercsr\n"
            "------------------------------------------------\n"
            "     row  col         val\n"
            "0    100    0   [0, 0, 0]\n"
            "1    200    1  [1, -1, 2]\n"
            "...  ...  ...         ..."
        )
        html_printer(A, "A")
        assert repr_html(A) == (
            "<div>"
            f"{CSS_STYLE}"
            '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
            '<table class="gb-info-table">\n'
            "  <tr>\n"
            '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
            "    <td><pre>nvals</pre></td>\n"
            "    <td><pre>nrows</pre></td>\n"
            "    <td><pre>ncols</pre></td>\n"
            "    <td><pre>dtype</pre></td>\n"
            "    <td><pre>format</pre></td>\n"
            "  </tr>\n"
            "  <tr>\n"
            "    <td>5</td>\n" + "    <td>1000</td>\n" * 2 + "    <td>int8x3</td>\n"
            "    <td>hypercsr</td>\n"
            "  </tr>\n"
            "</table>\n"
            "</div>\n"
            "</summary><div>\n"
            "<style scoped>\n"
            "    .dataframe tbody tr th:only-of-type {\n"
            "        vertical-align: middle;\n"
            "    }\n"
            "\n"
            "    .dataframe tbody tr th {\n"
            "        vertical-align: top;\n"
            "    }\n"
            "\n"
            "    .dataframe thead th {\n"
            "        text-align: right;\n"
            "    }\n"
            "</style>\n"
            '<table border="1" class="dataframe">\n'
            "  <thead>\n"
            '    <tr style="text-align: right;">\n'
            "      <th></th>\n"
            "      <th>row</th>\n"
            "      <th>col</th>\n"
            "      <th>val</th>\n"
            "    </tr>\n"
            "  </thead>\n"
            "  <tbody>\n"
            "    <tr>\n"
            "      <th>0</th>\n"
            "      <td>100</td>\n"
            "      <td>0</td>\n"
            "      <td>[0, 0, 0]</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>1</th>\n"
            "      <td>200</td>\n"
            "      <td>1</td>\n"
            "      <td>[1, -1, 2]</td>\n"
            "    </tr>\n"
            "    <tr>\n"
            "      <th>...</th>\n" + "      <td>...</td>\n" * 3 + "    </tr>\n"
            "  </tbody>\n"
            "</table>\n"
            "</div></details></div>"
        )


def test_empty():
    v = Vector(int, 0)
    repr_printer(v, "v")
    assert repr(v) == (
        '"v_0"      nvals  size  dtype  format\n'
        "gb.Vector      0     0  INT64  sparse\n"
        "-------------------------------------"
    )
    A = Matrix(int, 0, 0)
    repr_printer(A, "A")
    assert repr(A) == (
        '"M_0"      nvals  nrows  ncols  dtype  format\n'
        "gb.Matrix      0      0      0  INT64     csr\n"
        "---------------------------------------------"
    )
    A = Matrix(int, 0, 5)
    repr_printer(A, "A")
    assert repr(A) == (
        '"M_1"      nvals  nrows  ncols  dtype  format\n'
        "gb.Matrix      0      0      5  INT64     csr\n"
        "---------------------------------------------"
    )


def test_empty_repr_html():
    # The text repr of an object with no rows or columns stops at the header; the
    # HTML repr still shows the table, with its row and column labels.
    A = Matrix(int, 0, 5, name="A")
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n" + "    <td>0</td>\n" * 2 + "    <td>5</td>\n"
        "    <td>INT64</td>\n"
        "    <td>csr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "      <th>2</th>\n"
        "      <th>3</th>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    A = Matrix(int, 5, 0, name="A")
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>A</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Matrix</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>nrows</pre></td>\n"
        "    <td><pre>ncols</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>0</td>\n"
        "    <td>5</td>\n"
        "    <td>0</td>\n"
        "    <td>INT64</td>\n"
        "    <td>hypercsr</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th>0</th>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>1</th>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>2</th>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>3</th>\n"
        "    </tr>\n"
        "    <tr>\n"
        "      <th>4</th>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )
    v = Vector(int, 0, name="v")
    html_printer(v, "v")
    assert repr_html(v) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v</tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n" + "    <td>0</td>\n" * 2 + "    <td>INT64</td>\n"
        "    <td>sparse</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


def test_vector_as_matrix():
    # Built iso with build_scalar, since the repr below names the format and
    # from_coo with equal values is not iso on SuiteSparse 10.5 (see
    # ``_iso_vector`` in test_ss_utils.py)
    v = Vector(int, 2, name="v_A")
    v.ss.build_scalar([1], 2)
    A = v._as_matrix()
    repr_printer(A, "A")
    assert repr(A) == (
        '"(GrB_Matrix)v_A"  nvals  nrows  ncols  dtype         format\n'
        "gb.Matrix              1      2      1  INT64  bitmapc (iso)\n"
        "------------------------------------------------------------\n"
        "   0\n"
        "0   \n"
        "1  2"
    )
    html_printer(A, "A")
    assert repr_html(A) == (
        "<div>"
        f"{CSS_STYLE}"
        '<details open class="gb-arg-details"><summary class="gb-arg-summary"><tt>v<sub>A</sub></tt><div>\n'
        '<table class="gb-info-table">\n'
        "  <tr>\n"
        '    <td rowspan="2" class="gb-info-name-cell"><pre>gb.Vector</pre></td>\n'
        "    <td><pre>nvals</pre></td>\n"
        "    <td><pre>size</pre></td>\n"
        "    <td><pre>dtype</pre></td>\n"
        "    <td><pre>format</pre></td>\n"
        "  </tr>\n"
        "  <tr>\n"
        "    <td>1</td>\n"
        "    <td>2</td>\n"
        "    <td>INT64</td>\n"
        "    <td>bitmap (iso)</td>\n"
        "  </tr>\n"
        "</table>\n"
        "</div>\n"
        "</summary><div>\n"
        "<style scoped>\n"
        "    .dataframe tbody tr th:only-of-type {\n"
        "        vertical-align: middle;\n"
        "    }\n"
        "\n"
        "    .dataframe tbody tr th {\n"
        "        vertical-align: top;\n"
        "    }\n"
        "\n"
        "    .dataframe thead th {\n"
        "        text-align: right;\n"
        "    }\n"
        "</style>\n"
        '<table border="1" class="dataframe">\n'
        "  <thead>\n"
        '    <tr style="text-align: right;">\n'
        "      <th></th>\n"
        "      <th>0</th>\n"
        "      <th>1</th>\n"
        "    </tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr>\n"
        "      <th></th>\n"
        "      <td></td>\n"
        "      <td>2</td>\n"
        "    </tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "</div></details></div>"
    )


@pytest.mark.skipif("not pd")
@pytest.mark.skipif("not dtypes._supports_complex")
@pytest.mark.parametrize(
    ("dtype", "big_str", "small_str"),
    [
        ("FC32", "3.402823e+38+3.402823e+38j", "1.000000e-07+0.000000e+00j"),
        ("FC64", "1.797693e+308+1.797693e+308j", "1.000000e-07+ 0.000000e+00j"),
    ],
)
def test_chop_threshold_complex(dtype, big_str, small_str):
    # The COO (long) form formats complex columns through the float column
    # formatter, where display.chop_threshold compares each value's magnitude.
    big = float(np.finfo(dtypes.lookup_dtype(dtype).np_type).max)
    v = Vector.from_coo(
        [10_000, 500_000], [complex(big, big), complex(1e-7, 0)], size=10**6, dtype=dtype
    )
    with pd.option_context("display.chop_threshold", 1e-8):
        # abs() of a python complex overflows for FC64 components near the
        # float max; numpy's abs is inf, so nothing chops and this must render.
        # Byte-identical to the pandas renderer, verified against 6f1eb02.
        r = repr(v)
        assert big_str in r
        assert small_str in r
        v._repr_html_()
        # A value below the threshold chops to complex zero. pandas 3.0.3
        # itself crashes on this input (its own _trim_zeros_complex cannot
        # parse the float zero its chop substitutes into a complex column),
        # so rendering at all is deliberately better than byte-identity.
        w = Vector.from_coo(
            [10_000, 500_000], [complex(1.0, 1.0), complex(5e-9, 0)], size=10**6, dtype=dtype
        )
        r = repr(w)
        assert "1.000000e+00+1.000000e+00j" in r
        assert "0.000000e+00+0.000000e+00j" in r
        w._repr_html_()

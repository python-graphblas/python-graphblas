# The reprs show the values in a table that looks like a pandas DataFrame, but pandas is not
# needed. If it is installed, its display options apply (see _DISPLAY_DEFAULTS for which).
import builtins
import html
import shutil
from typing import NamedTuple

import numpy as np

from .. import _config_bool, backend, unary
from ..dtypes import BOOL
from ..exceptions import OutOfMemory
from .infix import _is_literal
from .matrix import Matrix, TransposedMatrix
from .vector import Vector

try:
    import pandas as pd

    has_pandas = True
except ImportError:  # pragma: no cover (import)
    has_pandas = False

# The display options of pandas that apply, with their defaults. pandas shows as many columns
# as fit in a terminal, but 20 in a Jupyter kernel, which it recognizes in this way.
_ipython = getattr(builtins, "get_ipython", None)
_DISPLAY_DEFAULTS = {
    "max_rows": 60,
    "min_rows": 10,
    "max_columns": 20 if hasattr(_ipython and _ipython(), "kernel") else 0,
    "width": 80,
    "expand_frame_repr": True,
    "precision": 6,
    "max_colwidth": 50,
    "float_format": None,
}
# The most rows or columns to show when an option says that there is no limit
_NO_LIMIT = 150

# This was written by a complete novice at CSS.
# If you can help make it better, please do!
CSS_STYLE = """
<style>
table.gb-info-table {
    border: 1px solid black;
    max-width: 100%;
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 0px;
}

td.gb-info-name-cell {
    white-space: nowrap;
}

details.gb-arg-details {
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 5px;
    margin-left: 10px;
}

summary.gb-arg-summary {
    display: list-item;
    outline: none;
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 0px;
    margin-left: -10px;
}

details.gb-expr-details {
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 5px;
}

summary.gb-expr-summary {
    display: list-item;
    outline: none;
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 0px;
}

blockquote.gb-expr-blockquote {
    margin-top: 5px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 0px;
    margin-left: 15px;
}

.gb-scalar {
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 5px;
}

/* modify pandas dataframe */
table.dataframe {
    margin-top: 0px;
    margin-bottom: 0px;
    padding-top: 0px;
    padding-bottom: 0px;
}

/* expression tooltips */
.expr-tooltip .tooltip-circle {
    background: #9a9cc6;
    color: #fff;
    border-radius: 50%;
    width: 40px;
    height: 40px;
    padding-left: 4px;
    padding-right: 4px;
}
.expr-tooltip .tooltip-text {
    visibility: hidden;
    position: absolute;
    width: 450px;
    background: #eef;
    border: 1px solid #99a;
    text-align: left;
    border-radius: 6px;
    padding: 3px 3px 3px 8px;
    margin-left: 6px;
}
.expr-tooltip:hover .tooltip-text {
    visibility: visible;
}
.expr-tooltip code {
    background-color: #f8ffed;
}
</style>
"""


# What pandas writes before the rows of a DataFrame in a notebook
_TABLE_START = """<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>"""


def _update_matrix_array(arr, matrix, rows, row_offset, columns, column_offset, *, mask=None):
    if rows is None and columns is None:
        if mask is None:
            submatrix = matrix
        else:
            submatrix = Matrix("UINT8", matrix._nrows, matrix._ncols, name="")
            if mask.structure:
                submatrix(matrix.S)[...] = 0 if mask.complement else 1
            else:
                submatrix(matrix.S)[...] = 1 if mask.complement else 0
                submatrix(matrix.V)[...] = 0 if mask.complement else 1
    else:
        if rows is None:
            rows = slice(None)
        if columns is None:
            columns = slice(None)
        if type(matrix) is TransposedMatrix:
            parent = matrix._matrix
            submatrix = Matrix(parent.dtype, parent._nrows, parent._ncols, name="")
            submatrix[columns, rows] = parent[columns, rows].new(name="")
            if row_offset is not None or column_offset is not None:
                submatrix = submatrix[column_offset:, row_offset:].new(name="")
            submatrix = submatrix.T
        else:
            if mask is None:
                # Extract and assign need no operator, which a UDT lacks without Numba
                submatrix = Matrix(matrix.dtype, matrix._nrows, matrix._ncols, name="")
                submatrix[rows, columns] = matrix[rows, columns].new(name="")
            else:
                submatrix = Matrix("UINT8", matrix._nrows, matrix._ncols, name="")
                if mask.structure:
                    submatrix(matrix.S)[rows, columns] = 0 if mask.complement else 1
                else:
                    submatrix(matrix.S)[rows, columns] = 1 if mask.complement else 0
                    submatrix(matrix.V)[rows, columns] = 0 if mask.complement else 1
            if row_offset is not None or column_offset is not None:
                submatrix = submatrix[row_offset:, column_offset:].new(name="")
    rows, cols, vals = submatrix.to_coo()
    np_type = submatrix.dtype.np_type
    if submatrix.dtype._is_udt and np_type.subdtype is not None:
        vals = vals.tolist()
    if isinstance(vals, np.ndarray) and vals.dtype.names is not None:
        # Structured array: convert numpy.void elements to tuples for consistent display
        arr[rows, cols] = [tuple(v) for v in vals]
    else:
        arr[rows, cols] = vals
    if np.issubdtype(np_type, np.inexact):
        nulls = np.isnan(vals)
        arr[rows[nulls], cols[nulls]] = "nan"


def _update_vector_array(arr, vector, columns, column_offset, *, mask=None):
    if columns is None:
        if mask is None:
            subvector = vector
        else:
            subvector = Vector("UINT8", vector._size, name="")
            if mask.structure:
                subvector(vector.S)[...] = 0 if mask.complement else 1
            else:
                subvector(vector.S)[...] = 1 if mask.complement else 0
                subvector(vector.V)[...] = 0 if mask.complement else 1
    else:
        if mask is None:
            # Extract and assign need no operator, which a UDT lacks without Numba
            subvector = Vector(vector.dtype, vector._size, name="")
            subvector[columns] = vector[columns].new(name="")
        else:
            subvector = Vector("UINT8", vector._size, name="")
            if mask.structure:
                subvector(vector.S)[columns] = 0 if mask.complement else 1
            else:
                subvector(vector.S)[columns] = 1 if mask.complement else 0
                subvector(vector.V)[columns] = 0 if mask.complement else 1
        if column_offset is not None:
            subvector = subvector[column_offset:].new(name="")
    cols, vals = subvector.to_coo()
    np_type = subvector.dtype.np_type
    if subvector.dtype._is_udt and np_type.subdtype is not None:
        vals = vals.tolist()
    if isinstance(vals, np.ndarray) and vals.dtype.names is not None:
        # Structured array: convert numpy.void elements to tuples for consistent display
        arr[0, cols] = [tuple(v) for v in vals]
    else:
        arr[0, cols] = vals
    if np.issubdtype(np_type, np.inexact):
        arr[0, cols[np.isnan(vals)]] = "nan"


class _Table(NamedTuple):
    """The text of a repr's table: what a pandas DataFrame was used for."""

    index: list  # The corner, then the label of each row
    columns: list  # For each column, a list of its header and its cells
    row_dots: int | None = None  # The row that "..." goes before, if rows are left out
    col_dots: int | None = None


def _display_option(name):
    """Return pandas' display.<name> option, or its default when pandas is not installed."""
    if has_pandas:
        return pd.get_option(f"display.{name}")
    return _DISPLAY_DEFAULTS[name]


def _display_limits():
    """Return the most rows to show whole, the rows to show of more, and the most columns.

    pandas takes None as no limit, but a repr cannot read all 2**60 rows of a Matrix.
    """
    max_rows = _display_option("max_rows")
    min_rows = _display_option("min_rows")
    max_columns = _display_option("max_columns")
    if max_rows is None:
        max_rows = min_rows = _NO_LIMIT
    elif max_rows == 0:  # As many as fit the terminal, with the header, dots and prompt
        max_rows = min_rows = max(shutil.get_terminal_size().lines - 3, 1)
    # A max_columns of 0 is as many as fit the terminal, which is for the renderer to work out
    return max_rows, min(min_rows or max_rows, max_rows), max_columns or _NO_LIMIT


def _get_chunk(length, max_length, num_shown):
    """Return which of ``length`` rows or columns to show, and how to read them.

    If there are more than ``max_length``, these are the first and last ``num_shown // 2``.
    Returns their positions, the groups to read as (positions, offset into the table), and
    the place of the dots.
    """
    if length <= max_length:
        return list(range(length)), [(None, None)], None
    half = num_shown // 2
    if half == 0:
        return [0], [([0], None)], 1
    first = list(range(half))
    last = list(range(length - half, length))
    return first + last, [(first, None), (last, length - 2 * half)], half


def _to_str(val):
    """Like ``str(val)``, but NumPy scalars in a list, tuple or array show as plain numbers."""
    if isinstance(val, (list, np.ndarray)):
        return f"[{', '.join(map(_to_str, val))}]"
    if isinstance(val, tuple):
        return f"({', '.join(map(_to_str, val))}{',' * (len(val) == 1)})"
    return str(val).translate({9: r"\t", 10: r"\n", 13: r"\r"})


def _format_cells(vals):
    """Format each value by itself. None is a missing value."""
    precision = _display_option("precision")
    float_format = _display_option("float_format")
    rv = []
    for val in vals:
        if val is None:
            cell = ""
        elif isinstance(val, (float, complex)) and val != val:
            cell = " NaN"
        elif not isinstance(val, float):
            cell = f" {_to_str(val)}"
        elif float_format is not None:
            cell = float_format(val)
        else:
            cell = f"{val: .{precision}f}"
            if "." in cell:
                cell = cell.rstrip("0")
                if cell.endswith("."):
                    cell += "0"
        rv.append(cell)
    return rv


def _format_inexact(vals):
    """Format an array of floats or complex numbers alike, by the rules of pandas.

    They get the fewest decimals that lose none of the ``display.precision`` digits, or
    scientific notation if a number is too small for that, or too large and long.
    """
    if (float_format := _display_option("float_format")) is not None:
        return ["NaN" if val != val else float_format(val) for val in vals]
    precision = _display_option("precision")
    is_complex = vals.dtype.kind == "c"
    numbers = [*vals.real.tolist(), *vals.imag.tolist()] if is_complex else vals.tolist()

    def format_as(kind):
        rv = ["NaN" if x != x else f"{x: .{precision}{kind}}" for x in numbers]
        decimals = [s for s in rv if "." in s and "e" not in s]
        if zeros := min((len(s) - len(s.rstrip("0")) for s in decimals), default=0):
            rv = [s[:-zeros] if "." in s else s for s in rv]
            rv = [f"{s}0" if s.endswith(".") else s for s in rv]
        if is_complex:
            width = max(map(len, rv)) - 1
            rv = [
                f"{real}{'-' if imag[0] == '-' else '+'}{imag.lstrip(' -'):>{width}}j"
                for real, imag in zip(rv[: vals.size], rv[vals.size :], strict=True)
            ]
        return rv

    rv = format_as("f")
    size = np.abs(vals)
    if ((size > 0) & (size < 10.0**-precision)).any() or (
        (size > 1e6).any() and max(map(len, rv)) > precision + 6
    ):
        rv = format_as("e")
    return rv


def _make_column(header, cells):
    max_width = _display_option("max_colwidth")
    if max_width is not None and max_width > 3:
        cells = [s if len(s) <= max_width else f"{s[: max_width - 3]}..." for s in cells]
    return [header, *cells]


def _make_dense_table(arr, rows, columns, row_dots, col_dots):
    width = max((len(str(j)) for j in columns), default=0)
    return _Table(
        ["", *map(str, rows)],
        [
            _make_column(str(j).ljust(width), _format_cells(vals))
            for j, vals in zip(columns, arr.T, strict=True)
        ],
        row_dots,
        col_dots,
    )


def _make_coo_table(arrays, is_truncated):
    columns = []
    for name, vals in arrays.items():
        # With dots or the values of a UDT, a column is not one of numbers
        kind = "O" if is_truncated or vals.ndim > 1 else vals.dtype.kind
        if kind in "fc":
            cells = _format_inexact(vals)
        elif kind in "iu":
            cells = [f"{val: d}" for val in vals.tolist()]
        else:
            cells = _format_cells(vals.tolist() + ["..."] * is_truncated)
        columns.append(_make_column(f" {name}" if kind in "biufc" else name, cells))
    index = ["", *map(str, range(vals.shape[0]))]
    if is_truncated:
        index.append("...")
    return _Table(index, columns)


def _get_text_columns(table):
    """Return the index and columns with dots where some are left out, each padded to a width."""
    columns = [table.index, *table.columns]
    if table.col_dots is not None:
        columns.insert(table.col_dots + 1, [" ..."] * len(table.index))
    rv = []
    for i, column in enumerate(columns):
        justify = str.rjust if i else str.ljust
        width = max(map(len, column))
        column = [justify(s, width) for s in column]
        if table.row_dots is not None:
            column.insert(table.row_dots + 1, justify("..." if width > 3 else "..", width))
            column = [s.ljust(2) for s in column]  # The dots may be the widest
        rv.append(column)
    return rv


def _limit_columns(table, num_shown):
    """Leave out middle columns if there are more than ``num_shown``."""
    if num_shown >= len(table.columns):
        return table
    half = num_shown // 2
    return table._replace(columns=table.columns[:half] + table.columns[-half:], col_dots=half)


def _render_text(table):
    expand = _display_option("expand_frame_repr")
    fit = _display_option("max_columns") == 0
    if fit:
        terminal_width = shutil.get_terminal_size().columns
        table = _limit_columns(table, terminal_width)
        if expand:
            # Leave out middle columns until the table is narrower than the terminal
            widths = [len(column[0]) for column in _get_text_columns(table)]
            excess = sum(widths) + len(widths) - terminal_width
            while excess > 0 and len(widths) > 1:
                excess -= widths.pop(round(len(widths) / 2)) + 1
            table = _limit_columns(table, max(len(widths) - 1, 2))
    index, *columns = _get_text_columns(table)
    blocks = [[index]]
    if expand and not fit:
        # Put the columns that do not fit in display.width below the others
        limit = _display_option("width") or shutil.get_terminal_size().columns
        room = limit - len(index[0]) - 1
        used = 0
        for i, column in enumerate(columns, 1):
            width = len(column[0]) + 1
            used += width
            if i > 1 and used + (1 if i == len(columns) else 2) > room:
                blocks[-1].append([" \\"] + ["  "] * (len(index) - 1))
                blocks.append([index])
                used = width
            blocks[-1].append(column)
        if len(blocks) > 1:
            blocks[-1].append([" "] * len(index))
    else:
        blocks[0].extend(columns)
    return "\n\n".join("\n".join(map(" ".join, zip(*block, strict=True))) for block in blocks)


def _render_html(table):
    if _display_option("max_columns") == 0:
        table = _limit_columns(table, shutil.get_terminal_size().columns)
    lines = []

    def add_row(cells, num_labels, attrs=""):
        lines.append(f"    <tr{attrs}>")
        for i, cell in enumerate(cells):
            tag = "th" if i < num_labels else "td"
            cell = html.escape(cell.strip(), quote=False).replace("  ", "&nbsp;&nbsp;")
            lines.append(f"      <{tag}>{cell}</{tag}>")
        lines.append("    </tr>")

    header, *rows = zip(*_get_text_columns(table), strict=True)
    if table.row_dots is not None:
        rows[table.row_dots] = ["..."] * len(header)
    add_row(header, len(header), ' style="text-align: right;"')
    lines.extend(["  </thead>", "  <tbody>"])
    for row in rows:
        add_row(row, 1)
    return "\n".join([_TABLE_START, *lines, "  </tbody>", "</table>", "</div>"])


def _get_matrix_table(matrix, *, mask=None):
    max_rows, min_rows, max_columns = _display_limits()
    rows, row_groups, row_dots = _get_chunk(matrix._nrows, max_rows, min_rows)
    columns, column_groups, col_dots = _get_chunk(matrix._ncols, max_columns, max_columns)
    arr = np.full((len(rows), len(columns)), None, dtype=object)
    for row_group, row_offset in row_groups:
        for column_group, column_offset in column_groups:
            _update_matrix_array(
                arr,
                matrix,
                row_group,
                row_offset,
                column_group,
                column_offset,
                mask=mask,
            )
    is_truncated = row_dots is not None or col_dots is not None
    num_entries = sum(val is not None for val in arr.flat)
    if (
        (mask is None or mask.structure)
        and is_truncated
        and min(matrix._nvals, max_rows if matrix._nvals <= max_rows else min_rows)
        > 2 * num_entries
    ):
        # The data is sparse and it's better to show in COO format.
        num_rows = matrix._nvals if matrix._nvals <= max_rows else min_rows
        if matrix._is_transposed:
            cols, rows, vals = _head(matrix._matrix, num_rows)
        else:
            rows, cols, vals = _head(matrix, num_rows)
        if mask is not None:
            if mask.complement:
                vals = np.zeros(len(vals), dtype=np.uint8)
            else:
                vals = np.ones(len(vals), dtype=np.uint8)
        return _make_coo_table({"row": rows, "col": cols, "val": vals}, num_rows < matrix._nvals)
    if mask is not None and not mask.structure and is_truncated:
        # This performs more calculation and uses more memory than I would prefer.
        # Perhaps we could use the efficient "constant vector or matrix" trick.
        nonzero = matrix.apply(unary.one["UINT8"]).new(mask=matrix.V, name="")
        num_rows = matrix._nvals if matrix._nvals <= max_rows else min_rows
        if min(nonzero._nvals, num_rows) > 2 * num_entries:
            rows, cols, vals = _head(nonzero, num_rows)
            if mask.complement:
                if not vals.flags.writeable:  # pragma: no cover (safety)
                    vals = vals.copy()
                vals[:] = 0
            return _make_coo_table(
                {"row": rows, "col": cols, "val": vals}, num_rows < nonzero._nvals
            )
    return _make_dense_table(arr, rows, columns, row_dots, col_dots)


def _get_vector_table(vector, *, mask=None):
    max_rows, min_rows, max_columns = _display_limits()
    columns, column_groups, col_dots = _get_chunk(vector._size, max_columns, max_columns)
    arr = np.full((1, len(columns)), None, dtype=object)
    for column_group, column_offset in column_groups:
        _update_vector_array(arr, vector, column_group, column_offset, mask=mask)
    is_truncated = col_dots is not None
    num_entries = sum(val is not None for val in arr.flat)
    if (
        (mask is None or mask.structure)
        and is_truncated
        and min(vector._nvals, max_rows if vector._nvals <= max_rows else min_rows)
        > 2 * num_entries
    ):
        # The data is sparse and it's better to show in COO format.
        num_rows = vector._nvals if vector._nvals <= max_rows else min_rows
        indices, vals = _head(vector, num_rows)
        if mask is not None:
            if mask.complement:
                vals = np.zeros(len(vals), dtype=np.uint8)
            else:
                vals = np.ones(len(vals), dtype=np.uint8)
        return _make_coo_table({"index": indices, "val": vals}, num_rows < vector._nvals)
    if mask is not None and not mask.structure and is_truncated:
        # This performs more calculation and uses more memory than I would prefer.
        # Perhaps we could use the efficient "constant vector or matrix" trick.
        nonzero = vector.apply(unary.one["UINT8"]).new(mask=vector.V, name="")
        num_rows = vector._nvals if vector._nvals <= max_rows else min_rows
        if min(nonzero._nvals, num_rows) > 2 * num_entries:
            indices, vals = _head(nonzero, num_rows)
            if mask.complement:
                if not vals.flags.writeable:  # pragma: no cover (safety)
                    vals = vals.copy()
                vals[:] = 0
            return _make_coo_table({"index": indices, "val": vals}, num_rows < nonzero._nvals)
    return _make_dense_table(arr, [""], columns, None, col_dots)


def _head(x, n):
    """Return the first ``n`` entries of a Matrix or Vector as sorted ``to_coo`` arrays."""
    # SS, SuiteSparse-specific: head
    if backend == "suitesparse":
        return x.ss.head(n, sort=True)
    # Vanilla has no head, so read every entry and keep the first n
    return tuple(array[:n] for array in x.to_coo(sort=True))


def get_format(x, is_transposed=False):
    # SS, SuiteSparse-specific: format (ends with "r" or "c"), and is_iso
    fmt = x.ss.format
    if is_transposed:
        fmt = fmt[:-1] + ("c" if fmt[-1] == "r" else "r")
    if x.ss.is_iso:
        return f"{fmt} (iso)"
    return fmt


def matrix_info(matrix, *, mask=None, expr=None, for_html=True):
    if mask is not None:
        if for_html:
            name = f"{type(mask).__name__}\nof\ngb.{type(matrix).__name__}"
        else:
            name = [f"{type(mask).__name__}", f"of gb.{type(matrix).__name__}"]
    else:
        name = f"gb.{type(matrix).__name__}"
    keys = ["nvals", "nrows", "ncols", "dtype"]
    vals = [matrix._nvals, matrix._nrows, matrix._ncols, matrix.dtype.name]
    if expr is None and backend == "suitesparse":
        keys.append("format")
        if not matrix._is_transposed:
            vals.append(get_format(matrix))
        else:  # TransposedMatrix
            vals.append(get_format(matrix._matrix, is_transposed=True))
    return name, keys, vals


def vector_info(vector, *, mask=None, expr=None, for_html=True):
    if mask is not None:
        if for_html:
            name = f"{type(mask).__name__}\nof\ngb.{type(vector).__name__}"
        else:
            name = [f"{type(mask).__name__}", f"of gb.{type(vector).__name__}"]
    else:
        name = f"gb.{type(vector).__name__}"
    keys = ["nvals", "size", "dtype"]
    vals = [vector._nvals, vector._size, vector.dtype.name]
    if expr is None and backend == "suitesparse":
        keys.append("format")
        vals.append(get_format(vector))
    return name, keys, vals


def create_header_html(name, keys, vals):
    text = [
        '<div>\n<table class="gb-info-table">\n'
        "  <tr>\n"
        f'    <td rowspan="2" class="gb-info-name-cell"><pre>{name}</pre></td>\n'
    ]
    text.extend(f"    <td><pre>{key}</pre></td>\n" for key in keys)
    text.append("  </tr>\n  <tr>\n")
    text.extend(f"    <td>{val}</td>\n" for val in vals)
    text.append("  </tr>\n</table>\n</div>\n")
    return "".join(text)


def matrix_header_html(matrix, *, mask=None):
    name, keys, vals = matrix_info(matrix, mask=mask, for_html=True)
    return create_header_html(name, keys, vals)


def matrix_expression_header_html(matrix, expr):
    _, keys, vals = matrix_info(matrix, expr=expr, for_html=True)
    name = expr._format_expr_html()
    return create_header_html(name, keys, vals)


def vector_header_html(vector, *, mask=None):
    name, keys, vals = vector_info(vector, mask=mask, for_html=True)
    return create_header_html(name, keys, vals)


def vector_expression_header_html(matrix, expr):
    _, keys, vals = vector_info(matrix, expr=expr, for_html=True)
    name = expr._format_expr_html()
    return create_header_html(name, keys, vals)


def _format_html(name, header, table, collapse):
    state = "" if collapse else " open"
    return (
        "<div>"
        f"{CSS_STYLE}"
        f'<details{state} class="gb-arg-details">'
        '<summary class="gb-arg-summary">'
        f"<tt>{name}</tt>{header}"
        "</summary>"
        f"{_render_html(table)}"
        "</details>"
        "</div>"
    )


def format_matrix_html(matrix, *, mask=None, collapse=False, expr=None):
    if expr is not None:
        header = matrix_expression_header_html(matrix, expr)
        name = "__EXPR__"
    else:
        header = matrix_header_html(matrix, mask=mask)
        name = (matrix if mask is None else mask)._name_html
    return _format_html(name, header, _get_matrix_table(matrix, mask=mask), collapse)


def format_vector_html(vector, *, mask=None, collapse=False, expr=None):
    if expr is not None:
        header = vector_expression_header_html(vector, expr)
        name = "__EXPR__"
    else:
        header = vector_header_html(vector, mask=mask)
        name = (vector if mask is None else mask)._name_html
    return _format_html(name, header, _get_vector_table(vector, mask=mask), collapse)


def format_scalar_html(scalar, expr=None):
    top_name = scalar._name_html if expr is None else "__EXPR__"
    box_name = "gb.Scalar" if expr is None else expr._format_expr_html()
    header = create_header_html(box_name, ["value", "dtype"], [scalar.value, scalar.dtype])
    return f'{CSS_STYLE}<div class="gb-scalar"><tt>{top_name}</tt>{header}</div>'


def format_scalar(scalar, expr=None):
    return create_header(
        "gb.Scalar",
        ["value", "dtype"],
        [scalar.value, scalar.dtype],
        name=scalar.name,
    )


def get_expr_result(expr, html=False):
    try:
        val = expr.new()
    except OutOfMemory:
        arg_string = "Result is too large to compute!"
        if html:
            arg_string = f'<span style="color: red">{arg_string}</span>'
    else:
        name = val.name
        val.name = "Result"
        if html:
            arg_string = f"{val._repr_html_(expr=expr)}"
        else:
            arg_string = val.__repr__(expr=expr)
        val.name = name
    return arg_string


def _format_expression(expr, header):
    topline = (
        f"<tt><b>gb.{type(expr).__name__}</b></tt>"
        '&nbsp;<span class="expr-tooltip">'
        '<span class="tooltip-circle">?</span>'
        '<span class="tooltip-text"><em>'
        "Do <code>expr.new()</code> or <code>other << expr</code> to calculate the expression."
        "</em></span></span>"
    )

    computed = ""
    if _config_bool("autocompute"):
        computed = get_expr_result(expr, html=True)
        if "__EXPR__" in computed:
            return computed.replace("<tt>__EXPR__</tt>", topline)

    return (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details">'
        '<summary class="gb-expr-summary">'
        f"{topline}"
        f"{header}"
        "</summary>"
        f"{computed}"
        "</details>"
        "</div>"
    )


def format_matrix_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(
        expr_html, ["nrows", "ncols", "dtype"], [expr._nrows, expr._ncols, expr.dtype]
    )
    return _format_expression(expr, header)


def get_result_string(expr):
    if _config_bool("autocompute"):
        arg_string = get_expr_result(expr)
        arg_string += "\n\n"
    else:
        arg_string = ""
    return arg_string


def format_matrix_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(
        expr_repr,
        ["nrows", "ncols", "dtype"],
        [expr._nrows, expr._ncols, expr.dtype],
        name=name,
        quote=False,
    )
    arg_string = get_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        "Do expr.new() or other << expr to calculate the expression."
    )


def format_vector_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(expr_html, ["size", "dtype"], [expr._size, expr.dtype])
    return _format_expression(expr, header)


def format_vector_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(
        expr_repr, ["size", "dtype"], [expr._size, expr.dtype], name=name, quote=False
    )
    arg_string = get_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        "Do expr.new() or other << expr to calculate the expression."
    )


def format_scalar_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(expr_html, ["dtype"], [expr.dtype])
    return _format_expression(expr, header)


def format_scalar_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(expr_repr, ["dtype"], [expr.dtype], name=name, quote=False)
    arg_string = get_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        "Do expr.new() or other << expr to calculate the expression."
    )


def create_header(type_name, keys, vals, *, lower_border=False, name="", quote=True):
    vals = [str(x) for x in vals]
    if name and quote:
        name = f'"{name}"'
    key_text = []
    val_text = []
    for key, val in zip(keys, vals, strict=True):
        width = max(len(key), len(val)) + 2
        key_text.append(key.rjust(width))
        val_text.append(val.rjust(width))
    if isinstance(type_name, str):
        name_width = max(len(type_name), len(name))
        lines = [
            f"{name.ljust(name_width)}{''.join(key_text)}",
            f"{type_name.ljust(name_width)}{''.join(val_text)}",
        ]
    else:
        name_width = max(map(len, type_name))
        name_width = max(name_width, len(name))
        lines = [f"{name.ljust(name_width)}{''.join(key_text)}"]
        lines.extend(line.ljust(name_width) for line in type_name)
        lines[-1] += "".join(val_text)
    if lower_border:
        lines.append("-" * len(lines[0]))
    return "\n".join(lines)


def format_matrix(matrix, *, mask=None, expr=None):
    name, keys, vals = matrix_info(matrix, mask=mask, expr=expr, for_html=False)
    header = create_header(
        name,
        keys,
        vals,
        lower_border=True,
        name=matrix.name if mask is None else mask.name,
    )
    if 0 in matrix.shape:
        return header
    return f"{header}\n{_render_text(_get_matrix_table(matrix, mask=mask))}"


def format_vector(vector, *, mask=None, expr=None):
    name, keys, vals = vector_info(vector, mask=mask, expr=expr, for_html=False)
    header = create_header(
        name,
        keys,
        vals,
        lower_border=True,
        name=vector.name if mask is None else mask.name,
    )
    if vector._size == 0:
        return header
    table = _get_vector_table(vector, mask=mask)
    if table.index == ["", ""]:  # One row, as opposed to the COO form
        table = table._replace(index=["index", "value"])
    return f"{header}\n{_render_text(table)}"


def _format_infix_expression(expr, header, expr_name):
    topline = (
        f"<tt><b>gb.{type(expr).__name__}</b></tt>"
        '&nbsp;<span class="expr-tooltip">'
        '<span class="tooltip-circle">?</span>'
        '<span class="tooltip-text"><em>'
        f"Do <code>op(expr)</code> to create a <tt>{expr.output_type.__name__}</tt>"
        f" for <tt>{expr.method_name}</tt>."
        f"<br>For example: <code>{expr._example_op}({expr_name})</code>"
        "</em></span></span>"
    )

    computed = ""
    if _config_bool("autocompute") and _computes_itself(expr):
        computed = get_expr_result(expr, html=True)
        if "__EXPR__" in computed:
            return computed.replace("<tt>__EXPR__</tt>", topline)

    return (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details">'
        '<summary class="gb-expr-summary">'
        f"{topline}"
        f"{header}"
        "</summary>"
        f"{computed}"
        "</details>"
        "</div>"
    )


def _operand_dtype(operand):
    """The dtype to show for an operand of a Scalar infix expression.

    A literal, as in ``s & 1``, has no dtype until an op types it, so its own
    type is shown.
    """
    if _is_literal(operand):
        return type(operand).__name__
    return operand.dtype


def _computes_itself(expr):
    """Whether infix ``expr`` computes without an op, as ``x @ y`` and BOOL ``x & y`` do."""
    if expr.method_name not in {"ewise_add", "ewise_mult"}:
        return True
    # A literal with a Scalar, as in `s & True`, counts as BOOL if it is a bool
    return all(
        type(x) in {bool, np.bool_} if _is_literal(x) else x.dtype == BOOL
        for x in (expr.left, expr.right)
    )


def format_scalar_infix_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(
        expr_repr,
        ["left_dtype", "right_dtype"],
        [_operand_dtype(expr.left), _operand_dtype(expr.right)],
        name=name,
        quote=False,
    )
    arg_string = get_infix_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        f"Do op(expr) to create a {expr.output_type.__name__} for {expr.method_name}.\n"
        f"For example: {expr._example_op}({expr_repr})"
    )


def format_scalar_infix_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(
        expr_html,
        ["left_dtype", "right_dtype"],
        [_operand_dtype(expr.left), _operand_dtype(expr.right)],
    )
    return _format_infix_expression(expr, header, expr_html)


def get_infix_result_string(expr):
    if _computes_itself(expr):
        arg_string = get_result_string(expr)
    else:
        arg_string = ""
    return arg_string


def format_vector_infix_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(
        expr_repr,
        ["size", "left_dtype", "right_dtype"],
        [expr._size, expr.left.dtype, expr.right.dtype],
        name=name,
        quote=False,
    )
    arg_string = get_infix_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        f"Do op(expr) to create a {expr.output_type.__name__} for {expr.method_name}.\n"
        f"For example: {expr._example_op}({expr_repr})"
    )


def format_vector_infix_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(
        expr_html,
        ["size", "left_dtype", "right_dtype"],
        [expr._size, expr.left.dtype, expr.right.dtype],
    )
    return _format_infix_expression(expr, header, expr_html)


def format_matrix_infix_expression(expr):
    expr_repr = expr._format_expr()
    name = f"gb.{type(expr).__name__}"
    header = create_header(
        expr_repr,
        ["nrows", "ncols", "left_dtype", "right_dtype"],
        [expr._nrows, expr._ncols, expr.left.dtype, expr.right.dtype],
        name=name,
        quote=False,
    )
    arg_string = get_infix_result_string(expr)
    return (
        f"{header}\n\n"
        f"{arg_string}"
        f"Do op(expr) to create a {expr.output_type.__name__} for {expr.method_name}.\n"
        f"For example: {expr._example_op}({expr_repr})"
    )


def format_matrix_infix_expression_html(expr):
    expr_html = expr._format_expr_html()
    header = create_header_html(
        expr_html,
        ["nrows", "ncols", "left_dtype", "right_dtype"],
        [expr._nrows, expr._ncols, expr.left.dtype, expr.right.dtype],
    )
    return _format_infix_expression(expr, header, expr_html)


def format_index_expression(expr):
    name = f"gb.{type(expr).__name__}"
    expr_repr = expr._format_expr()
    keys = []
    values = []
    if expr.output_type is Vector:
        keys.append("size")
        values.append(expr._size)
    elif expr.output_type is Matrix:
        keys.extend(["nrows", "ncols"])
        values.extend([expr._nrows, expr._ncols])
    keys.append("dtype")
    values.append(expr.dtype)
    header = create_header(
        expr_repr,
        keys,
        values,
        name=name,
        quote=False,
    )
    arg_string = get_result_string(expr)
    c = expr.output_type.__name__[0]
    return (
        f"{header}\n\n"
        f"{arg_string}"
        f"This expression may be used to extract or assign a {expr.output_type.__name__}.\n"
        f"Example extract: {expr_repr}.new()\n"
        f"Example assign: {expr_repr} << {'M' if c == 'M' else c.lower()}"
    )


def format_index_expression_html(expr):
    expr_repr = expr._format_expr()
    c = expr.output_type.__name__[0]
    c = "M" if c == "M" else c.lower()
    topline = (
        f"<tt><b>gb.{type(expr).__name__}</b></tt>"
        '&nbsp;<span class="expr-tooltip">'
        '<span class="tooltip-circle">?</span>'
        '<span class="tooltip-text"><em>'
        f"This expression may be used to extract or assign a <tt>{expr.output_type.__name__}</tt>."
        f"<br>Example extract: <code>{expr_repr}.new()</code>"
        f"<br>Example assign: <code>{expr_repr} << {'M' if c == 'M' else c.lower()}</code>"
        "</em></span></span>"
    )

    computed = ""
    if _config_bool("autocompute"):
        computed = get_expr_result(expr, html=True)
        if "__EXPR__" in computed:
            return computed.replace("<tt>__EXPR__</tt>", topline)
        # BRANCH NOT COVERED

    keys = []
    values = []
    if expr.output_type is Vector:
        keys.append("size")
        values.append(expr._size)
    elif expr.output_type is Matrix:
        keys.extend(["nrows", "ncols"])
        values.extend([expr._nrows, expr._ncols])
    keys.append("dtype")
    values.append(expr.dtype)
    header = create_header_html(
        expr_repr,
        keys,
        values,
    )
    return (
        "<div>"
        f"{CSS_STYLE}"
        '<details class="gb-expr-details">'
        '<summary class="gb-expr-summary">'
        f"{topline}"
        f"{header}"
        "</summary>"
        f"{computed}"
        "</details>"
        "</div>"
    )

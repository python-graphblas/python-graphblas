import threading
from contextlib import contextmanager

from ..dtypes import DataType
from . import base, lib
from .base import _recorder
from .mask import Mask
from .matrix import TransposedMatrix
from .operator import TypedOpBase
from .scalar import Scalar


def gbstr(arg):
    """Convert arg to a string as an argument in a GraphBLAS call."""
    if arg is None:
        return "NULL"
    if isinstance(arg, (int, float)):
        return repr(arg)
    if isinstance(arg, TypedOpBase):
        name = arg.gb_name
    elif isinstance(arg, Mask):
        name = arg.parent.name
    elif type(arg) is TransposedMatrix:
        name = arg._matrix.name
    elif type(arg) is DataType:
        name = arg.gb_name
    else:
        name = arg.name
    if not name:
        if type(arg) is Scalar and arg._is_cscalar:
            return repr(arg.value)
        c = type(arg).__name__[0]
        return f"{'M' if c == 'M' else c.lower()}_temp"
    return name


# The Recorders that were started and not stopped yet. The last one is ``base._prev_recorder``,
# which also records in contexts (threads, or cells of a notebook) that did not start one.
_running = []
_lock = threading.Lock()


class Recorder:
    """Record GraphBLAS C calls.

    The recorder can use ``.start()`` and ``.stop()`` to enable/disable recording,
    or it can be used as a context manager.

    For example,

    >>> with Recorder() as rec:
    ...     C = A.mxm(B).new()
    >>> rec.data[0]
    'GrB_mxm(C, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_INT64, A, B, NULL)'

    Currently, only one recorder will record at a time within a context.
    """

    __slots__ = "data", "_token", "max_rows", "_is_running", "__weakref__"

    def __init__(self, *, start=True, max_rows=20):
        self.data = []
        self._token = None
        self._is_running = False
        self.max_rows = max_rows
        if start:
            self.start()

    def record(self, cfunc_name, args, *, exc=None):
        if not self._is_running:
            # It was stopped in another context, or a moment ago
            if (rec := _find_running()) is not None:
                rec.record(cfunc_name, args, exc=exc)
            return
        if not hasattr(lib, cfunc_name):
            cfunc_name = f"GxB_{cfunc_name[4:]}"
        val = f'{cfunc_name}({", ".join(gbstr(x) for x in args)});'
        if exc is not None:
            val += f" /* ERROR: {type(exc).__name__} */"
        self.data.append(val)

    def record_raw(self, text):
        if not self._is_running:
            if (rec := _find_running()) is not None:
                rec.record_raw(text)
            return
        self.data.append(text)

    def start(self):
        with _lock:
            if self._is_running:
                _running.remove(self)
            else:
                _drop_stopped()
                self._token = _recorder.set(self)
                self._is_running = True
            _running.append(self)
            base._prev_recorder = self

    def stop(self):
        with _lock:
            if self._is_running:
                _running.remove(self)
                base._prev_recorder = _running[-1] if _running else None
                self._is_running = False  # last, since ``record`` may then turn to the other one
            _drop_stopped()

    def clear(self):
        self.data.clear()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, type_, value, traceback):
        self.stop()

    def __iter__(self):
        yield from self.data

    @property
    def is_recording(self):
        return self._is_running and _recorder.get(base._prev_recorder) is self

    def _repr_base_(self):
        from .formatting import CSS_STYLE

        status = (
            '<div style="'
            "height: 12px; "
            "width: 12px; "
            "display: inline-block; "
            "vertical-align: middle; "
            "margin-left: 2px; "
            "%s"
            '"></div>'
        )
        if self.is_recording:
            # red circle for recording
            status = status % ("background-color: red; border-radius: 50%;")
        else:
            # two vertical bars for paused
            status = status % ("border-right: 5px solid gray; border-left: 5px solid gray;")
        head = [
            "<div>",
            f"{CSS_STYLE}",
            '<details open class="gb-arg-details">',
            '<summary class="gb-arg-summary">',
            '<table class="gb-info-table" style="display: inline-block; vertical-align: middle;">',
            "<tr><td>",
            "<tt>gb.Recorder</tt>",
            status,
            "</td></tr>",
            "</table>",
            "</summary>",
            '<blockquote class="gb-expr-blockquote" style="margin-left: -8px;">',
        ]
        tail = "\n</blockquote>\n</details>\n</div>"
        return "\n".join(head), tail

    def _repr_html_(self):
        try:
            from IPython.display import Code
        except ImportError as exc:  # pragma: no cover (import)
            raise NotImplementedError from exc
        lines = self._get_repr_lines()
        code = Code("\n".join(lines), language="C")
        head, tail = self._repr_base_()
        return head + code._repr_html_() + tail

    def _repr_markdown_(self):
        # Syntax highlighting from github-flavored markdown looks better than
        # using IPython.display.Code or pygments
        lines = self._get_repr_lines()
        code = "\n\n```C\n" + "\n".join(lines) + "\n```"
        head, tail = self._repr_base_()
        return head + code + tail

    def _get_repr_lines(self, indent=""):
        lines = []
        if self.max_rows is not None and len(self.data) > self.max_rows:
            lines.extend(f"{indent}{line}" for line in self.data[: self.max_rows // 2])
            lines.append("")
            lines.append(
                f"{indent}// {len(self.data) - self.max_rows} rows not shown; "
                # f"{indent}// {len(self.data) - self.max_rows} rows not shown; "
                "set `recorder.max_rows` attribute to show more (or less)"
            )
            lines.append("")
            lines.extend(f"{indent}{line}" for line in self.data[-((self.max_rows + 1) // 2) :])
        else:
            lines.extend(f"{indent}{line}" for line in self.data)
        return lines

    def __repr__(self):
        lines = [f'gb.Recorder ({"" if self.is_recording else "not "}recording)']
        lines.append("-" * len(lines[0]))
        lines.extend(self._get_repr_lines(indent="  "))
        return "\n".join(lines)


def _find_running():
    """Return the Recorder that records in this context now, or None."""
    _drop_stopped()
    rec = _recorder.get(None)
    return rec if rec is not None and rec._is_running else base._prev_recorder


def _drop_stopped():
    """Remove Recorders from this context that were stopped, also those stopped before an inner one.

    One that was started in another context stays there until its next call, but records no more.
    """
    while (rec := _recorder.get(None)) is not None and not rec._is_running:
        try:
            _recorder.reset(rec._token)
        except (ValueError, RuntimeError):  # this context is a copy of the one with the token
            break


@contextmanager
def skip_record():
    """Do not record the calls made in this block. Other threads record as before."""
    token = _recorder.set(None)
    try:
        yield
    finally:
        _recorder.reset(token)

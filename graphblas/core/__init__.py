try:
    import numba
except ImportError:
    _has_numba = _supports_udfs = False
else:
    _has_numba = _supports_udfs = True
    del numba


def __getattr__(name):
    if name in {"ffi", "lib", "NULL"}:
        from .. import _autoinit

        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _numba_missing(feature):
    """Return the message for an error raised because ``feature`` needs numba, which is missing."""
    return (
        f"{feature} needs numba, which is not installed. Install it with "
        "`pip install numba` or `conda install -c conda-forge numba`"
    )

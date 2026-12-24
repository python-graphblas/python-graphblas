"""Compile functions that use Matrix, Vector and operators with Numba. This is experimental.

Use :func:`njit` as you would use ``numba.njit``::

    from graphblas.compiled import njit
"""

from .core import _has_numba

if _has_numba:
    from .core.compiled.pipeline import njit
else:

    def njit(func=None, **options):
        """Raise ImportError, since Numba is not installed."""
        raise ImportError("graphblas.compiled.njit needs Numba, which is not installed")

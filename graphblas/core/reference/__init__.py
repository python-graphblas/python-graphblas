"""A small GraphBLAS in Python and numpy, written from the C API specification 2.1.

It is a backend of python-graphblas, ``graphblas.init("reference")``, that shares no code with
SuiteSparse:GraphBLAS. It is made to be right and easy to check, not to be fast: use it to compare
results, and as an example of what a backend has to provide.

- ``operations.py`` has the operations, on the objects of ``storage.py``, without the C API.
- ``capi.py`` gives them the names, handles and error codes of the C API.
"""

from types import SimpleNamespace

from . import capi

ffi = capi.ffi
lib = SimpleNamespace(**capi.lib)

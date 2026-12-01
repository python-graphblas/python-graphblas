
Data Types
==========

Each collections must have a single data type, indicated by the ``.dtype`` attribute.

Defined data types are:

  - BOOL
  - UINT8
  - UINT16
  - UINT32
  - UINT64
  - INT8
  - INT16
  - INT32
  - INT64
  - FP32 (float32)
  - FP64 (float64)
  - FC32 (complex float32) (*not supported on Windows*)
  - FC64 (complex float64)  (*not supported on Windows*)

The ``graphblas.dtypes`` namespace contains objects for each of these data types.

Each of these defined types has a string representation (accessed by ``.name``),
a corresponding numpy dtype (accessed by ``.np_type``), and a corresponding
numba dtype (accessed by ``.numba_type``).

When a data type is needed in an API call, a string or numpy or numba dtype may be used
instead of the actual data type object. Additionally, the Python builtin
``bool``, ``int``, and ``float`` may be used. ``int`` indicates INT64 and ``float`` indicates FP64.

.. _python_numbers:

Python numbers in operations
----------------------------

A Python ``bool``, ``int``, ``float`` or ``complex`` used as an operand, such as the ``1``
in ``v + 1``, is typed as in numpy 2 (NEP 50). It takes the data type of the other
operand when that type can hold its kind of number: a ``bool`` takes any type, an ``int``
an integer, float or complex type, a ``float`` a float or complex type, and a ``complex`` a
complex type. Otherwise an ``int`` is INT64, a ``float`` FP64, and a ``complex`` FC64 (FC32
with an FP32 operand). With an INT8 Vector ``v``:

.. code-block:: python

    (v + 1).new()  # INT8
    (v * 0.5).new()  # FP64
    (v * 2).new()  # INT8, so an element of 100 wraps to -56, as in numpy
    # (v + 300).new()  raises OverflowError: 300 is out of range for INT8

A numpy scalar or a ``Scalar`` keeps its own type: ``v + np.int64(1)`` is INT64. Use
one to compute in a wider type. python-graphblas applies these rules itself, so they do
not depend on the installed version of numpy. The full rules, for comparisons, typed
operators, thunks and user-defined types too, are in :ref:`tn_python_numbers`.

.. _ml_dtypes:

Types from ml_dtypes
--------------------

`ml_dtypes <https://github.com/jax-ml/ml_dtypes>`_ adds bfloat16, float8, int4 and other
small types to numpy. GraphBLAS has none of them, so python-graphblas stores values of
these types in the smallest built-in type that represents each exactly: FP32 for the
floating point types, INT8 or UINT8 for the integer types, and FC32 for complex32 and
bcomplex32. This
applies wherever values come in: an array or list for ``from_dense``, ``from_coo`` or
``ss.import_*``, and a scalar for ``Scalar.from_value`` or as an operand. To get the
values back in an ml_dtypes type, pass it as ``dtype=`` to ``to_dense``, ``to_coo`` or the
other ``to_*`` methods, which convert as numpy's ``astype`` does:

.. code-block:: python

    import graphblas as gb
    import ml_dtypes
    import numpy as np

    w = np.array([[0, 1.5], [-2, 0]], dtype=ml_dtypes.bfloat16)
    A = gb.Matrix.from_dense(w, missing_value=0)  # FP32
    B = (A @ A).new()
    B.to_dense(fill_value=0, dtype=ml_dtypes.bfloat16)  # a bfloat16 array

An ml_dtypes type is not a GraphBLAS type, so ``Vector(ml_dtypes.bfloat16, 3)`` and
``.new(dtype=ml_dtypes.bfloat16)`` raise ``ValueError``. Only the ml_dtypes types themselves
convert, not a record or array dtype made from one. ml_dtypes is optional, and
python-graphblas does not import it.

User-defined Types
------------------

python-graphblas supports user-defined types.

First create a custom numpy dtype. Then register it in the ``graphblas.dtypes`` namespace.

.. code-block:: python

    NP_Point = np.dtype([("x", np.int64), ("y", np.int64)], align=True)
    Point = gb.dtypes.register_new("Point", NP_Point)
    # Create a 10-element sparse vector holding Points
    v = gb.Vector(Point, size=10)

See :doc:`udt` for more.

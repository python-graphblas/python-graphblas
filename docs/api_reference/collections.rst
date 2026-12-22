Collections
-----------

Matrix
~~~~~~

.. autoclass:: graphblas.Matrix
    :members:
    :special-members: __getitem__, __setitem__, __delitem__, __contains__, __iter__

Vector
~~~~~~

.. autoclass:: graphblas.Vector
    :members:
    :special-members: __getitem__, __setitem__, __delitem__, __contains__, __iter__

Scalar
~~~~~~

.. autoclass:: graphblas.Scalar
    :members:
    :special-members: __eq__, __bool__

Tensor
~~~~~~

Experimental. See :ref:`the user guide <tensor>`.

.. autoclass:: graphblas.Tensor
    :members:

.. autofunction:: graphblas.einsum

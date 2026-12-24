Numba
=====

An algorithm that makes many small GraphBLAS calls spends most of its time in Python. `Numba
<https://numba.pydata.org>`_ can help in two ways: with a loop over the arrays of a Matrix, or by
compiling the function that calls GraphBLAS.

A Loop over the Arrays
----------------------

For graphs that are deep and narrow, such as road networks, grids and long paths, this is the right
tool. A search takes many steps there, and each does little work, while every GraphBLAS call has a
fixed cost, also in C:

.. code-block:: python

    import numpy as np
    from numba import njit

    @njit
    def bfs_level_loop(indptr, indices, source):
        n = len(indptr) - 1
        levels = np.full(n, -1)
        queue = np.empty(n, np.int64)
        levels[source] = 0
        queue[0] = source
        begin, end = 0, 1
        while begin < end:
            i = queue[begin]
            begin += 1
            for j in indices[indptr[i] : indptr[i + 1]]:
                if levels[j] < 0:
                    levels[j] = levels[i] + 1
                    queue[end] = j
                    end += 1
        return levels

    indptr, indices, _ = A.to_csr()
    levels = bfs_level_loop(indptr, indices, 0)

Compiled GraphBLAS Calls (Experimental)
---------------------------------------

``graphblas.compiled.njit`` compiles a function that uses GraphBLAS, with Numba. The code stays the
same, and a call then costs about what it does in C. Without ``njit``, the same function runs in
Python, which helps to debug it. `What Is Different`_ lists where the two differ:

.. code-block:: python

    from graphblas import Matrix, Vector, replace, semiring
    from graphblas.compiled import njit

    @njit
    def bfs_level(A, source):
        levels = Vector(int, A.nrows)
        q = Vector(bool, A.nrows)
        q[source] = True
        depth = 0
        while q.nvals > 0:
            levels(q.S) << depth
            q(~levels.S, replace) << semiring.any_pair(q @ A)
            depth += 1
        return levels

This is experimental, and may change or go away. It needs the ``suitesparse`` backend with
SuiteSparse:GraphBLAS 10.1 or later. Otherwise, a call of the function raises an error that says so.

Functions that use a Matrix or a Vector need this ``njit``, not the one of Numba, which would remove
``w << expression`` as code without effect. The same is true of ``register_jitable``, ``overload``
and other decorators of Numba. All of them raise an error for a function that is given a Matrix or a
Vector, also in a tuple or a list, or that makes one.

**They raise no error for an object that the function gets in another way**, and can then drop an
update, as Numba does for any Python object. This is so if the Matrix or the Vector is:

- a variable of the function around it, which is an easy mistake
- a global variable, also if it is in a list, a tuple or a module
- a default argument
- used in a block ``with numba.objmode()``

It is also so for every object in a function with ``forceobj=True``. With our ``njit``, the first
three raise an error, and updates in such a block are kept.

Functions with our ``njit`` can call each other, and functions of ``numba.njit`` that use only
numbers and arrays. It takes the options of ``numba.njit``, but no signature.

These are the times of both on a laptop, and of ``bfs_level`` without ``njit``:

=========================  =========  ======  =======  ========  =======
Undirected graph           Nodes      Steps   Python   Compiled  Loop
=========================  =========  ======  =======  ========  =======
path                       10,000     10,000  100 ms   14 ms     0.02 ms
grid of 300 x 300          90,000     599     9 ms     3 ms      0.3 ms
random, few edges          1,000      6       0.09 ms  0.03 ms   0.005 ms
social network (R-MAT)     1,000,000  6       13 ms    12 ms     50 ms
=========================  =========  ======  =======  ========  =======

So compile the GraphBLAS calls if you have an algorithm in GraphBLAS and want to keep it, and its
graphs are small. It makes no difference if GraphBLAS does most of the work in a few large steps.

What Compiled Functions Can Use
-------------------------------

- a Matrix or a Vector of a built-in dtype as an argument, a result or a new object:
  ``Vector(float, n)``, ``Matrix(int, nrows, ncols)``, ``v.dup()``, ``v.clear()``
- ``A.T``, ``A.nrows``, ``A.ncols``, ``v.size``, ``v.nvals``
- ``@``, ``|`` and ``&`` with an operator, as in ``semiring.min_plus(A @ v)``
- an operator with one object, or with an object and a number: ``unary.abs(v)``,
  ``binary.times(v, 2)``, ``select.valuegt(v, 0)``
- ``C(mask, accum, replace) << expression``, with ``.S``, ``.V`` and ``~`` for masks, and also
  ``expression.new()``
- ``v.reduce(monoid.plus).new()``, ``A.reduce_scalar(monoid.plus).new()`` and
  ``semiring.plus_times(u @ v).new()``, with ``.value`` or ``.get(default)`` of the result
- elements: ``v[i] = x``, ``A[i, j] = x``, ``v.get(i, default)`` and ``A.get(i, j, default)``
- operators as global variables or arguments, also your own from ``register_new`` or
  ``register_anonymous``

User-defined types, aggregators, arithmetic such as ``u + v``, index lists, slices, arrays, subclasses
and options such as ``nthreads=`` are not supported. They raise an error. So do ``try``, ``yield``,
and a Matrix or a Vector in a container of Numba, such as ``numba.typed.List`` or a ``jitclass``.
Tuples can have them, and so can lists that have nothing else, but not lists of tuples.

Such a list can be used in ``for x in todo``, ``while todo`` and comprehensions, with an index or a
slice, as in ``todo[1:]``, and with ``append``, ``insert``, ``extend``, ``pop()`` and ``clear``. It has
no ``copy`` and ``reverse``. Also not supported are ``todo.pop(i)``, ``del todo[i]`` and assignment to a
slice, since Numba can crash after them, and to return a Matrix or a Vector from a block, as in
``with numba.objmode(x=...)``. These raise an error too. For a list of arrays, Numba has the same
problem and there is no error.

What Is Different
-----------------

- Numba compiles a function when it is first called with new types, which takes a fraction of a
  second. With ``njit(cache=True)`` it keeps the result on disk, unless the function uses an
  operator that Numba compiled too: your own, and a few of ours, such as ``binary.floordiv``.
- **Numbers follow the rules of Numba.** An int has 64 bits and wraps around, and ``2 ** -1`` is 0.
  A variable has one type, so ``v.get(i, 0.5)`` gives 1.0 instead of True for a BOOL Vector.
- A variable that may have no value, such as one that is set only in a branch, raises an error when
  the function is compiled if it is a Matrix or a Vector. A number has any value then, and there is
  no error.
- Errors about dtypes are raised when the function is compiled, also for code that would not run. An
  expression that nothing uses is not computed, so it raises no error if its shapes do not match.
- ``njit(nogil=True)`` releases the GIL. Then several threads of Python can run a function at the
  same time, also with the same Matrix as an argument. As always, no thread may change an object
  that another one uses.
- ``njit(parallel=True)`` raises an error, since Numba's own threads take no locks. Compile the loop
  with ``prange`` as a function of its own that takes arrays, with ``numba.njit``, or use
  ``nogil=True`` and threads of Python.
- An integer that does not fit the dtype raises OverflowError, as in Python. But this also happens in
  ``binary.lt(v, -1)`` for a UINT8 Vector, where Python uses a larger dtype.
- GraphBLAS puts off some work, such as inserting the elements that you set one by one. A compiled
  function finishes this for its arguments when it is called. So put a loop of ``v[i] = x`` in the
  function, and do not call a function that sets one element in a loop.
- **An exception leaks memory.** The objects that the function was using, also its arguments, are
  never freed. The same is true of the arrays in a function compiled by Numba. So check for what
  can go wrong before the call, and do not use exceptions for what happens often.
- A function cannot catch an error with ``try``, since that can crash in Numba. Catch it in Python,
  around the call of the compiled function. It cannot be a generator for the same reason. Python
  3.12 and later compile a comprehension with a hidden ``try``, and the error can also name that
  one, but only in a local function. Use a loop with ``append`` there.
- A compiled function cannot be sent to another process, as ``multiprocessing`` does with the function
  it is given. Give it a Python function that calls the compiled one.
- ``graphblas.Recorder`` does not see the calls that a compiled function makes. It records which
  objects were given to one.

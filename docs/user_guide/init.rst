
GraphBLAS Initialization
========================

GraphBLAS must be initialized before it can be used. This is done with the
``graphblas.init`` function. The backend and the mode must be specified.

.. code-block:: python

    import graphblas as gb

    # Context initialization must happen before any other imports
    gb.init("suitesparse", blocking=False)

    # Now we can import other items from graphblas
    from graphblas import binary, semiring
    from graphblas import Matrix, Vector, Scalar


Supported Backends
------------------

The only supported backend is current ``suitesparse``, although the plan is to support
additional backends in the future.

GraphBLAS Modes
---------------

The GraphBLAS spec contains the idea of **BLOCKING** vs. **NONBLOCKING** modes of operation.

Blocking mode requires immediate execution, while nonblocking mode allows for some aspects of
a function call to be delayed. Error checking on the inputs, compatibility with the output, etc
must be checked immediately, but the actual computation is allowed to be delayed. The hope is
that some GraphBLAS implementations will find optimizations if they see a string of computations
and realize that the output of an intermediate computation is not used and there is a way to
fuse operations together.

Thus far, this mechanism hasn't been fully realized. The only known usages are with adding or
removing a single element at a time. In nonblocking mode, this is much more efficient as the
element additions are queued up and the object container is fully computed at the last possible
moment.

Default Initialization
----------------------

If submodules are imported before calling ``graphblas.init``, a default initialization occurs.
The default backend is ``suitesparse`` and the default mode is ``nonblocking``.

If ``graphblas.init`` is called after the default initialization with different parameters,
an error will be raised.

Duplicate Initialization
------------------------

If ``graphblas.init`` is called multiple times with the same arguments, no error will be
raised. However, if the arguments do not match, an error will be raised.

There is no mechanism to change the initialization arguments after graphblas has been
initialized the first time.

.. _suitesparse_jit:

The SuiteSparse:GraphBLAS JIT
-----------------------------

SuiteSparse:GraphBLAS ships precompiled kernels for common operations. For the rest it
can compile a kernel with a C compiler (its JIT), or else run a generic kernel that is
often several times slower. The JIT control, ``gb.ss.config["jit_c_control"]``, is
``"run"`` by default: run only kernels already loaded in the process, and compile nothing.
Built-in operators on user-defined types, and types and operators registered from C
source, raise this default to ``"on"`` the first time they need a kernel, for the rest of
the process and for every operation (see :doc:`udt`). Where SuiteSparse compiles through
cmake, as conda-forge's does on Windows, they do not: only an ``"on"`` that you set
compiles. To opt in for everything, set the control to ``"on"`` (compile, load and run):

.. code-block:: bash

    export GRAPHBLAS_JIT_C_CONTROL=on

.. code-block:: python

    import graphblas as gb

    gb.config.set(jit_c_control="on")  # before graphblas initializes
    gb.ss.config["jit_c_control"] = "on"  # or later, for the rest of the process

``graphblas.config["jit_c_control"]`` is read once, when graphblas initializes. It can be
``"on"``, ``"load"`` (load and run cached kernels, never compile), ``"run"``, ``"pause"``
(run no JIT kernels) or ``"off"`` (run none, and unload them). Set it with the
``GRAPHBLAS_JIT_C_CONTROL`` environment variable, with ``gb.config.set`` before graphblas
initializes, or in a YAML file in ``~/.config/graphblas/``. A value configured this way is
kept, so to keep built-in operators on user-defined types from compiling, configure
``"run"``. After initialization, ``"load"`` or ``"off"`` set in ``gb.ss.config`` does the
same; a ``"run"`` set there is not always kept.

Where the JIT cannot work, a configured ``"on"`` becomes ``"run"``, with no error: for
example, SuiteSparse built without the JIT (as in the PyPI wheels), or no working C
compiler (in an activated conda environment, ``conda install c-compiler`` provides one).
``gb.ss.fix_jit_config()`` repairs the compiler setting where it can and checks it. On
Windows, where conda-forge's SuiteSparse compiles kernels through cmake, ``"on"`` needs
cmake (``conda install cmake``) and Visual Studio or its Build Tools. The exact rules, for
``"run"`` and for an ``"on"`` set after initialization too, are in :ref:`tn_jit_control`.

With the JIT on:

- **Do not share one cache directory between processes running at the same time** on
  SuiteSparse 10.1.1 or later, which no longer locks the cache. They race when they
  compile the same new kernel, and calls fail with ``JitError``, leave their outputs
  invalid or cleared, return wrong values with no error, or hang
  (`GraphBLAS issue #449 <https://github.com/DrTimothyAldenDavis/GraphBLAS/issues/449>`_).
  At the default, the first built-in operator on a user-defined type that needs a kernel
  normally turns the JIT on, so such processes race too. With multiprocessing, dask, pytest-xdist
  and the like, set ``GRAPHBLAS_JIT_C_CONTROL=run`` in the environment the workers start
  in, so that none of them compiles. That costs user-defined types their compiled
  kernels: their built-in operators call Numba functions instead, often several times
  slower, and registering types or operators from C source fails. To keep the kernels,
  give each process its own cache instead, by setting the ``GRAPHBLAS_CACHE_PATH``
  environment variable before graphblas initializes.
- The first use of each new kernel compiles it, typically in 0.2 to 1 second (longer through
  cmake; see :ref:`tn_jit_control`). Kernels are cached on disk, in
  ``gb.ss.config["jit_cache_path"]`` (by default under ``~/.SuiteSparse`` on Linux and
  macOS), so later runs load them instead.
- The cache is keyed only on the SuiteSparse:GraphBLAS version, so two builds of one
  version (a conda build and a source build, say) can load each other's kernels, and get
  wrong results or errors if their internals differ. Give each build its own cache path.

If you hit a bug, freeze or crash that may involve the JIT, set
``GRAPHBLAS_JIT_C_CONTROL=run`` and delete the cache directory, then try again. Please
`report it <https://github.com/python-graphblas/python-graphblas/issues>`_ either way. The
``suitesparse-vanilla`` backend leaves the control as the SuiteSparse build sets it.

.. _threads:

Threads
-------

Several threads may read the same Matrix or Vector at once, each computing into objects of its
own. A thread that changes an object while other threads use it must be kept apart from them,
for example with a lock.

Use graphblas once before you start the threads, for example ``gb.Matrix``. The first use
imports and initializes it, and can raise an error if several threads do that at once.

SuiteSparse:GraphBLAS defers some work on an object. In nonblocking mode, entries set one at a
time are inserted later and the indices of a result may be left unsorted; in either mode, deleted
entries are removed later, and a lookup table for a very sparse Matrix is built later, even if the
Matrix is new and unchanged. The next operation that reads the object does that work in place. If
several threads read the object at once, each would do it at the same time, and the object would
be corrupted. So once a second thread uses python-graphblas, that work is done once, under a
lock, before GraphBLAS reads the object. ``wait()`` does the work ahead of time. The first use by a
second thread waits until an operation that the first thread is running has ended.

As long as only one thread uses python-graphblas, nothing changes, even if other threads run, as
they do in Jupyter. After a second thread has used it, and until the program ends, each read of a
Matrix or Vector first asks SuiteSparse whether it has deferred work, which takes a fraction of a
microsecond, and then does all of it: unsorted indices are sorted and deleted entries removed,
even for an operation that could have read around them. So a loop that deletes an entry and then
reads the Matrix, such as ``del A[i, j]`` followed by ``A.get(k, l)``, removes each deleted entry
at once. That takes time proportional to the size of the Matrix, in each step of the loop. Only
the dimensions (``nrows``, ``ncols``, ``size``) are read without it.

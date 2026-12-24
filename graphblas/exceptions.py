from .core import ffi as _ffi
from .core import lib as _lib
from .core.utils import _Pointer
from .core.utils import libget as _libget


class GraphblasException(Exception):
    pass


class NoValue(GraphblasException):
    pass


class UninitializedObject(GraphblasException):
    pass


class InvalidObject(GraphblasException):
    """One of the collection objects (input or output)
    is in an invalid state due to a previous error.
    """


class NullPointer(GraphblasException):
    pass


class InvalidValue(GraphblasException):
    pass


class InvalidIndex(GraphblasException):
    """Provided index specifies a location outside the dimensions.

    This error is always raised immediately, even in non-blocking mode.
    """


class DomainMismatch(GraphblasException):
    """The domains (i.e. data types) of the inputs or outputs
    are incompatible for the operation.
    """


class DimensionMismatch(GraphblasException):
    """The input or output dimensions (i.e. shape) are not compatible."""


class OutputNotEmpty(GraphblasException):
    """Attempt to call :meth:`~graphblas.Matrix.build` on a non-empty object."""


class OutOfMemory(GraphblasException):
    """GraphBLAS ran out of memory when allocating space for the operation."""


class InsufficientSpace(GraphblasException):
    pass


class IndexOutOfBound(GraphblasException):
    """A provided index falls outside the dimensions.

    In non-blocking mode, this error can be deferred.
    """


class Panic(GraphblasException):
    """Unknown internal GraphBLAS error."""


class EmptyObject(GraphblasException):
    """A provided Scalar object is empty, but requires a value.

    This could happen, for example, if an empty Scalar is provided as the
    ``right`` argument to :meth:`~graphblas.Matrix.apply`.
    """


class NotImplementedException(GraphblasException):
    """The backend GraphBLAS implementation does not support
    the operation for the provided inputs.
    """


class AlreadySet(GraphblasException):
    """A setting that may be set only once was set again.

    For example, the name (``GrB_NAME``) of a type or operator.
    """


# SuiteSparse errors
class JitError(GraphblasException):
    """SuiteSparse:GraphBLAS error using JIT."""


class GpuError(GraphblasException):
    """SuiteSparse:GraphBLAS error using a GPU, which only its CUDA builds can raise."""


class OutputIsReadonly(GraphblasException):
    """SuiteSparse:GraphBLAS cannot write to an output whose data it does not own."""


# Our errors
class UdfParseError(GraphblasException):
    """Numba could not compile a user-defined function for the operand types.

    Registering a function for built-in types raises it when Numba can compile the
    function for none of them. With ``is_udt=True``, it is raised when the operator is
    compiled for the operand types, for example for a field the record does not have,
    or for a return value that does not fit the result type. See :ref:`tn_udf_compile`
    and :ref:`tn_udt_udf_returns`.
    """


# Warnings
class NoJITWarning(UserWarning):
    """A lifted operator on a UDT runs without the SuiteSparse:GraphBLAS JIT.

    Issued the first time an operator such as ``binary.plus[udt]`` is typed for
    a UDT that has no C definition, once for each operator and UDT. The operator
    still works, by calling its Numba function for each element, which is often
    several times slower. :ref:`tn_jit_skipped` lists the causes.

    A subclass of ``UserWarning``; silence it with
    ``warnings.filterwarnings("ignore", category=NoJITWarning)``.
    """


class _ErrorCodeLookup(dict):
    """The exception class for each GrB_Info code.

    A code with no class of its own, such as one that a newer GraphBLAS adds, gets
    GraphblasException, so ``raise _error_code_lookup[info](text)`` raises the message and
    not a KeyError.
    """

    def __missing__(self, info):
        return GraphblasException


_error_code_lookup = _ErrorCodeLookup(
    {
        # Warning
        _lib.GrB_NO_VALUE: NoValue,
        # API Errors
        _lib.GrB_UNINITIALIZED_OBJECT: UninitializedObject,
        _lib.GrB_INVALID_OBJECT: InvalidObject,
        _lib.GrB_NULL_POINTER: NullPointer,
        _lib.GrB_INVALID_VALUE: InvalidValue,
        _lib.GrB_INVALID_INDEX: InvalidIndex,
        _lib.GrB_DOMAIN_MISMATCH: DomainMismatch,
        _lib.GrB_DIMENSION_MISMATCH: DimensionMismatch,
        _lib.GrB_OUTPUT_NOT_EMPTY: OutputNotEmpty,
        _lib.GrB_EMPTY_OBJECT: EmptyObject,
        _lib.GrB_ALREADY_SET: AlreadySet,
        # Execution Errors
        _lib.GrB_OUT_OF_MEMORY: OutOfMemory,
        _lib.GrB_INSUFFICIENT_SPACE: InsufficientSpace,
        _lib.GrB_INDEX_OUT_OF_BOUNDS: IndexOutOfBound,
        _lib.GrB_PANIC: Panic,
        _lib.GrB_NOT_IMPLEMENTED: NotImplementedException,
    }
)
GrB_SUCCESS = _lib.GrB_SUCCESS
GrB_NO_VALUE = _lib.GrB_NO_VALUE

# SuiteSparse-specific errors
_error_code_lookup[_lib.GxB_EXHAUSTED] = StopIteration
if hasattr(_lib, "GxB_JIT_ERROR"):  # Added in 9.4
    _error_code_lookup[_lib.GxB_JIT_ERROR] = JitError
if hasattr(_lib, "GxB_GPU_ERROR"):  # Added in 10.0
    _error_code_lookup[_lib.GxB_GPU_ERROR] = GpuError
if hasattr(_lib, "GxB_OUTPUT_IS_READONLY"):  # Added in 10.0
    _error_code_lookup[_lib.GxB_OUTPUT_IS_READONLY] = OutputIsReadonly


def check_status(response_code, args):
    if response_code == GrB_SUCCESS:
        return
    if response_code == GrB_NO_VALUE:
        return NoValue
    if isinstance(args, list):
        arg = args[0]
    else:
        arg = args
    if hasattr(arg, "_exc_arg"):
        arg = arg._exc_arg
    if type(arg) is _Pointer:
        arg = arg.val
    type_name = _error_type_name(type(arg))
    carg = arg._carg
    return check_status_carg(response_code, type_name, carg)


def _error_type_name(cls):
    """The type name whose ``GrB_<name>_error`` reports on objects of ``cls``.

    A subclass of Matrix or Vector has no error function of its own, so it uses that of
    the nearest base class that has one. Only the classes of graphblas.core count, which
    is where every such type is: another class, such as a user's mixin, may share a
    GraphBLAS type's name. Any other class keeps its own name.
    """
    # Every object a failing call can hand check_status is a Matrix, Vector, Scalar,
    # Descriptor or Context, or a subclass of one, so the walk finds a match. Only
    # BuiltinDescriptor and GlobalContext pass a class without an error function on the
    # way, and their calls cannot fail.
    for base in cls.__mro__:
        if not base.__module__.startswith("graphblas.core."):
            continue
        try:
            _libget(f"GrB_{base.__name__}_error")
        except AttributeError:  # pragma: no cover (defensive)
            continue
        return base.__name__
    return cls.__name__  # pragma: no cover (defensive)


def check_status_carg(response_code, type_name, carg):
    if response_code == GrB_SUCCESS:
        return
    if response_code == GrB_NO_VALUE:  # pragma: no cover (safety)
        return NoValue
    try:
        error_func = _libget(f"GrB_{type_name}_error")
    except AttributeError:  # pragma: no cover (sanity)
        text = (
            f"Unable to get the error string for type {type_name}.  "
            "This is most likely a bug in graphblas.  Please report this as an issue at:\n"
            "    https://github.com/python-graphblas/python-graphblas/issues\n"
            "Thanks (and sorry)!"
        )
    else:
        string = _ffi.new("char**")
        error_func(string, carg)
        if type_name == "Matrix" and string[0][0] != b"\0":
            # Copy the text and make the Matrix drop its own, since SuiteSparse:GraphBLAS (7.4.0
            # to 10.5.3 at least) can free it twice and abort the process: once in a dot product
            # with the Matrix, if it is hypersparse, as by ``A.mxv(v)``, and again when the
            # Matrix is next updated or freed. With GrB_COMPLETE, wait leaves pending work
            # alone. Only a failed update leaves a text, so threads that only read a Matrix
            # do not get here.
            string = [_ffi.new("char[]", _ffi.string(string[0]))]
            _lib.GrB_Matrix_wait(carg, _lib.GrB_COMPLETE)
        text = _ffi.string(string[0]).decode()
    exc_class = _error_code_lookup[response_code]
    if exc_class is GraphblasException:
        # No class names this code, and GraphBLAS's message is often empty
        text = f"GrB_Info {response_code}: {text}" if text else f"GrB_Info {response_code}"
    elif exc_class is OutputIsReadonly and not text:
        text = (
            f"The {type_name} reads arrays it does not own, so it cannot change; its dup() can, "
            "and ss.thaw() lets it change again"
        )
    raise exc_class(text)

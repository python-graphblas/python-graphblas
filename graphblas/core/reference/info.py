"""The values of GrB_Info, and an exception for each error. See section 3.5 of the C API."""

SUCCESS = 0
NO_VALUE = 1


class Error(Exception):
    """An error of the C API, raised here and returned as its code by the C names in capi.py."""

    code = None


def _make(name, code):
    cls = type(name, (Error,), {"code": code, "__doc__": f"GrB_Info {code}"})
    cls.__module__ = __name__
    return cls


# API errors: the arguments are wrong, and nothing has changed
UninitializedObject = _make("UninitializedObject", -1)
NullPointer = _make("NullPointer", -2)
InvalidValue = _make("InvalidValue", -3)
InvalidIndex = _make("InvalidIndex", -4)
DomainMismatch = _make("DomainMismatch", -5)
DimensionMismatch = _make("DimensionMismatch", -6)
OutputNotEmpty = _make("OutputNotEmpty", -7)
NotImplementedYet = _make("NotImplementedYet", -8)
AlreadySet = _make("AlreadySet", -9)
# Execution errors
Panic = _make("Panic", -101)
OutOfMemory = _make("OutOfMemory", -102)
InsufficientSpace = _make("InsufficientSpace", -103)
InvalidObject = _make("InvalidObject", -104)
IndexOutOfBounds = _make("IndexOutOfBounds", -105)
EmptyObject = _make("EmptyObject", -106)

CODES = {
    "GrB_SUCCESS": SUCCESS,
    "GrB_NO_VALUE": NO_VALUE,
    "GrB_UNINITIALIZED_OBJECT": UninitializedObject.code,
    "GrB_NULL_POINTER": NullPointer.code,
    "GrB_INVALID_VALUE": InvalidValue.code,
    "GrB_INVALID_INDEX": InvalidIndex.code,
    "GrB_DOMAIN_MISMATCH": DomainMismatch.code,
    "GrB_DIMENSION_MISMATCH": DimensionMismatch.code,
    "GrB_OUTPUT_NOT_EMPTY": OutputNotEmpty.code,
    "GrB_NOT_IMPLEMENTED": NotImplementedYet.code,
    "GrB_ALREADY_SET": AlreadySet.code,
    "GrB_PANIC": Panic.code,
    "GrB_OUT_OF_MEMORY": OutOfMemory.code,
    "GrB_INSUFFICIENT_SPACE": InsufficientSpace.code,
    "GrB_INVALID_OBJECT": InvalidObject.code,
    "GrB_INDEX_OUT_OF_BOUNDS": IndexOutOfBounds.code,
    "GrB_EMPTY_OBJECT": EmptyObject.code,
}

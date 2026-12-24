"""The types of the reference backend, and how a value of one is cast to another."""

import numpy as np

from .info import DomainMismatch


class Type:
    """A built-in type, or a user-defined one, of which only the size is known."""

    __slots__ = "name", "np_type", "is_builtin", "size", "strings"

    def __init__(self, name, np_type, *, is_builtin=True):
        self.name = name
        self.np_type = np.dtype(np_type)
        self.size = self.np_type.itemsize
        self.is_builtin = is_builtin
        self.strings = {}  # what GrB_Type_set_String gave it, such as its GrB_NAME

    def __repr__(self):
        return self.name

    def array(self, value):
        """Return an array with one element, from a number."""
        return np.array([value], self.np_type)


BOOL = Type("BOOL", np.bool_)
INT8 = Type("INT8", np.int8)
INT16 = Type("INT16", np.int16)
INT32 = Type("INT32", np.int32)
INT64 = Type("INT64", np.int64)
UINT8 = Type("UINT8", np.uint8)
UINT16 = Type("UINT16", np.uint16)
UINT32 = Type("UINT32", np.uint32)
UINT64 = Type("UINT64", np.uint64)
FP32 = Type("FP32", np.float32)
FP64 = Type("FP64", np.float64)
FC32 = Type("FC32", np.complex64)
FC64 = Type("FC64", np.complex128)

INTEGERS = (INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64)
FLOATS = (FP32, FP64)
REALS = (BOOL, *INTEGERS, *FLOATS)
COMPLEX = (FC32, FC64)
BUILTINS = {t.name: t for t in (*REALS, *COMPLEX)}


def user_type(size):
    return Type(f"UDT{size}", f"V{size}", is_builtin=False)


def check_cast(from_type, to_type, what="a value"):
    """Raise unless GraphBLAS casts ``from_type`` to ``to_type``.

    All built-in types cast to each other. A user-defined type is only compatible with itself.
    """
    if from_type is not to_type and not (from_type.is_builtin and to_type.is_builtin):
        raise DomainMismatch(f"{what} of type {from_type} cannot be cast to {to_type}")


def cast(values, from_type, to_type):
    """Cast an array as C does. Where C leaves the result undefined, do as SuiteSparse does.

    That is the case for a float that an integer type cannot hold: it saturates, and NaN is 0.
    """
    if from_type is to_type:
        return values
    check_cast(from_type, to_type)
    if to_type is BOOL:
        return values != 0
    if values.dtype.kind == "c" and to_type.np_type.kind != "c":
        values = values.real
    if values.dtype.kind == "f" and to_type.np_type.kind in "iu":
        limits = np.iinfo(to_type.np_type)
        low = values <= limits.min
        high = values >= limits.max
        rv = np.where(low | high | np.isnan(values), 0, values).astype(to_type.np_type)
        rv[low] = limits.min
        rv[high] = limits.max
        return rv
    with np.errstate(all="ignore"):
        return values.astype(to_type.np_type)

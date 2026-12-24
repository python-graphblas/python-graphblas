/* Optional accelerator for small GraphBLAS calls.
 *
 * The Python code is the specification, and works without this module. ``accelerate.py`` puts the
 * functions here in front of chosen methods. Each handles the common case of its method, and
 * returns FALLBACK for anything else, before it has changed anything: the wrapper then calls the
 * original Python method with the same arguments. So user-defined types, options, recording,
 * subclasses, and all errors take the Python path. If a GraphBLAS call fails, the Python method
 * makes it again and raises the error, unless the call may have changed an object that existed
 * before (see ``update_failed``).
 *
 * What the C code knows about operators it learned from Python: the first time a method gets an
 * operator with some dtypes, the Python method builds the expression, and a ``Plan`` keeps what
 * it chose (see ``make_plan`` in accelerate.py).
 *
 * This module does not link to GraphBLAS. ``setup`` gets the addresses of the functions that
 * suitesparse_graphblas has loaded.
 */
#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030C0000 /* one binary works for Python 3.12 and later */
#endif
#include <Python.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* What a fast function returns when it leaves the call to the Python method */
#define FALLBACK ((PyObject *)&fallback_marker)
static char fallback_marker;

/* The limited API lacks these. All types here are heap types with GC, so ``PyType_GenericAlloc``
 * and ``PyObject_GC_Del`` are what ``tp_alloc`` and ``tp_free`` are. */
#define TYPE_OF(obj) Py_TYPE((PyObject *)(obj))
#define REPLACE(var, val)                                                                         \
    do {                                                                                          \
        PyObject *old_ = (PyObject *)(var);                                                       \
        *(PyObject **)&(var) = (PyObject *)(val);                                                 \
        Py_XDECREF(old_);                                                                         \
    } while (0)

static PyObject *method_type; /* types.MethodType */

static inline PyObject *
call_one(PyObject *func, PyObject *arg)
{
    return PyObject_Vectorcall(func, &arg, 1, NULL);
}

static inline PyObject *
bind(PyObject *func, PyObject *obj)
{
    PyObject *args[2] = {func, obj};
    return PyObject_Vectorcall(method_type, args, 2, NULL);
}

static inline PyObject *
call_descr_get(PyObject *descr, PyObject *obj, PyObject *type)
{
    return ((descrgetfunc)PyType_GetSlot(TYPE_OF(descr), Py_tp_descr_get))(descr, obj, type);
}

/* accelerate.py compares these with GraphBLAS */
typedef int Info;
enum { SUCCESS = 0, NO_VALUE = 1 };

/* ------------------------------------------------------------------------------------------- */
/* State. There is one GraphBLAS per process, so one state                                      */

/* The GraphBLAS functions that are called here, with handles as void*. No other place has their
 * parameters, and accelerate.py compares them with what cffi knows (``SIGNATURES``). */
#define VALUE_FUNCTIONS(X, TYPE, type)                                                            \
    X(GrB_Scalar_setElement_##TYPE, (void *, type))
#define FUNCTIONS(X)                                                                              \
    X(GrB_Scalar_new, (void **, void *))                                                          \
    X(GrB_Vector_new, (void **, void *, uint64_t))                                                \
    X(GrB_Matrix_new, (void **, void *, uint64_t, uint64_t))                                      \
    X(GrB_Scalar_free, (void **))                                                                 \
    X(GrB_Vector_free, (void **))                                                                 \
    X(GrB_Matrix_free, (void **))                                                                 \
    VALUE_FUNCTIONS(X, BOOL, bool)                                                                \
    VALUE_FUNCTIONS(X, INT64, int64_t)                                                            \
    VALUE_FUNCTIONS(X, FP64, double)
/* These exist for each type, whose name comes last */
#define TYPED_FUNCTIONS(X)                                                                        \
    X(GrB_Scalar_extractElement_, (void *, void *))
#define DECLARE(name, args) static Info(*name) args;
FUNCTIONS(DECLARE)
#undef DECLARE

/* The built-in types, in the order of ``TYPE_NAMES`` */
enum {
    T_BOOL, T_INT8, T_INT16, T_INT32, T_INT64, T_UINT8, T_UINT16, T_UINT32, T_UINT64,
    T_FP32, T_FP64, T_FC32, T_FC64, T_COUNT
};
static const char *const TYPE_NAMES[T_COUNT] = {
    "BOOL", "INT8", "INT16", "INT32", "INT64", "UINT8", "UINT16", "UINT32", "UINT64",
    "FP32", "FP64", "FC32", "FC64"};
static const unsigned char TYPE_SIZES[T_COUNT] = {1, 1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 8, 16};

static struct {
    PyObject *dtype; /* NULL if this GraphBLAS or backend does not have the type */
    PyObject *ctype; /* cffi type of a pointer to a value */
    void *grb;       /* GrB_Type */
#define DECLARE(name, args) Info(*name) args;
    TYPED_FUNCTIONS(DECLARE)
#undef DECLARE
} types[T_COUNT];

enum { K_UNKNOWN, K_SCALAR, K_VECTOR, K_MATRIX, K_TRANSPOSED };

static PyTypeObject *Handle_Type, *Method_Type, *ClassMethod_Type, *Property_Type;

/* From ``setup`` in accelerate.py */
static PyTypeObject *cdata_base;
static PyObject *ffi_new, *ct_voidp, *ct_handles[4]; /* by kind */
static char *(*cffi_to_c_pointer)(PyObject *, PyObject *);

/* From ``install`` in accelerate.py, by their names there */
#define OBJECTS(X)                                                                                \
    X(PyTypeObject, Scalar) X(PyTypeObject, Vector) X(PyTypeObject, Matrix)                       \
    X(PyObject, index_dtype) X(PyObject, dtypes_by_key)                                           \
    X(PyObject, base_vars) X(PyObject, get_recorder)
#define DECLARE(type, name) static type *name;
OBJECTS(DECLARE)
#undef DECLARE
static int is_cscalar_default;

/* The strings ``str_*`` */
#define STRINGS(X)                                                                                \
    X(ndim) X(gb_obj) X(name) X(is_cscalar) X(_name_counter) X(_prev_recorder)                    \
    X(dtype) X(size) X(nrows) X(ncols)
#define DECLARE(name) static PyObject *str_##name;
STRINGS(DECLARE)
#undef DECLARE

/* Whether a Recorder is active, as ``base._is_recording``. This runs no Python code, so there is no
 * signal handler whose exception could get lost here. */
static int may_record; /* whether there ever was a Recorder */

static int
recording(void)
{
    if (!may_record)
        return 0;
    PyObject *previous = PyDict_GetItemWithError(base_vars, str__prev_recorder); /* borrowed */
    PyObject *rv = previous == NULL ? NULL : call_one(get_recorder, previous);
    if (rv == NULL) {
        PyErr_Clear(); /* out of memory; let Python find out */
        return 1;
    }
    Py_DECREF(rv);
    return rv != Py_None;
}

/* ------------------------------------------------------------------------------------------- */
/* Values                                                                                       */

typedef union {
    void *handle;
    bool b;
    int8_t i8;
    int16_t i16;
    int32_t i32;
    int64_t i64;
    uint8_t u8;
    uint16_t u16;
    uint32_t u32;
    uint64_t u64;
    float f32;
    double f64;
    float fc32[2];
    double fc64[2];
} Store;

static PyObject *
value_to_python(int code, const Store *x)
{
    switch (code) {
    case T_BOOL: return PyBool_FromLong(x->b);
    case T_INT8: return PyLong_FromLong(x->i8);
    case T_INT16: return PyLong_FromLong(x->i16);
    case T_INT32: return PyLong_FromLong(x->i32);
    case T_INT64: return PyLong_FromLongLong(x->i64);
    case T_UINT8: return PyLong_FromLong(x->u8);
    case T_UINT16: return PyLong_FromLong(x->u16);
    case T_UINT32: return PyLong_FromUnsignedLong(x->u32);
    case T_UINT64: return PyLong_FromUnsignedLongLong(x->u64);
    case T_FP32: return PyFloat_FromDouble(x->f32);
    case T_FP64: return PyFloat_FromDouble(x->f64);
    case T_FC32: return PyComplex_FromDoubles(x->fc32[0], x->fc32[1]);
    case T_FC64: return PyComplex_FromDoubles(x->fc64[0], x->fc64[1]);
    }
    PyErr_SetString(PyExc_SystemError, "unknown type");
    return NULL;
}

/* The code of a built-in DataType; -1 for a UDT, or anything else */
static inline int
type_code(PyObject *dtype)
{
    if (dtype == NULL)
        return -1;
    if (dtype == types[T_FP64].dtype)
        return T_FP64;
    for (int i = 0; i < T_COUNT; i++)
        if (dtype == types[i].dtype)
            return i;
    return dtype == index_dtype ? T_UINT64 : -1;
}

/* Get a size, such as ``v._size``. Return 0 if it is not a plain int in range. */
static inline int
get_size(PyObject *obj, uint64_t *size)
{
    if (obj == NULL || !PyLong_CheckExact(obj))
        return 0;
    long long val = PyLong_AsLongLong(obj);
    if (val < 0) {
        PyErr_Clear();
        return 0;
    }
    *size = (uint64_t)val;
    return 1;
}

/* ------------------------------------------------------------------------------------------- */
/* Handle: the base class of BaseType, so of Scalar, Vector and Matrix                          */

/* Python reads ``gb_obj`` and ``name`` all the time, so they are plain slots, which CPython reads
 * fast. They are NULL until they are used: ``__getattr__`` makes them then. Python also writes them
 * without a call here, so ``where`` is only right for the ``gb_obj`` in ``seen``. */
typedef struct {
    PyObject_HEAD
    void *where;      /* the handle or C scalar in the memory of ``seen``; NULL: ask Python */
    Store store;      /* the handle or C scalar of an object made here, if ``has_store`` */
    PyObject *gb_obj; /* a cffi pointer to the handle, or DeletedEntries */
    PyObject *seen;
    PyObject *dtype;
    PyObject *name;
    PyObject *number; /* of a generated name */
    PyObject *parent; /* ``_parent`` */
    PyObject *a;      /* ``_size``, ``_nrows`` or ``_empty`` */
    PyObject *b;      /* ``_ncols`` or ``_is_cscalar`` */
    PyObject *weakrefs;
    char kind;
    char has_store;   /* until Python uses ``gb_obj`` */
} Handle;

static inline int
handle_kind(Handle *self)
{
    if (self->kind == K_UNKNOWN) {
        PyObject *ndim = PyObject_GetAttr((PyObject *)TYPE_OF(self), str_ndim);
        long val = ndim == NULL ? -1 : PyLong_AsLong(ndim);
        Py_XDECREF(ndim);
        PyErr_Clear();
        if (val >= 0 && val <= 2)
            self->kind = (char)(K_SCALAR + val);
    }
    return self->kind;
}

/* The address in a cffi pointer; NULL if it is NULL, or not a cffi object */
static void *
cdata_address(PyObject *cdata)
{
    if (cdata_base == NULL || !PyObject_TypeCheck(cdata, cdata_base))
        return NULL;
    void *rv = cffi_to_c_pointer(cdata, ct_voidp);
    if (rv == NULL)
        PyErr_Clear();
    return rv;
}

static void
free_handle(int kind, void **where)
{
    Info (*func)(void **) = kind == K_VECTOR   ? GrB_Vector_free
                            : kind == K_MATRIX ? GrB_Matrix_free
                            : kind == K_SCALAR ? GrB_Scalar_free
                                               : NULL;
    if (func == NULL || where == NULL || *where == NULL)
        return;
    if (kind == K_SCALAR)
        func(where);
    else {
        Py_BEGIN_ALLOW_THREADS
        func(where);
        Py_END_ALLOW_THREADS
    }
}

/* Free the handle in ``store``, which nobody else can have */
static void
drop_store(Handle *self)
{
    void *handle = self->store.handle;
    int has_store = self->has_store;
    self->has_store = 0;
    if (has_store && !(self->kind == K_SCALAR && self->b == Py_True))
        free_handle(self->kind, &handle);
}

/* Python has set ``gb_obj`` since the last time */
static void
look_at_gb_obj(Handle *self)
{
    self->where = cdata_address(self->gb_obj);
    REPLACE(self->seen, Py_NewRef(self->gb_obj));
    drop_store(self);
}

/* Where the handle (or the value of a C scalar) is, or NULL if only Python knows */
static inline void *
handle_where(Handle *self)
{
    if (self->gb_obj == NULL)
        return self->has_store ? &self->store : NULL;
    if (self->gb_obj != self->seen)
        look_at_gb_obj(self);
    return self->where;
}

/* The GraphBLAS object, or NULL */
static inline void *
get_handle(Handle *self)
{
    void **where = handle_where(self);
    return where == NULL ? NULL : *where;
}

static inline int
is_same_name(PyObject *name, PyObject *interned)
{
    return name == interned || (PyUnicode_Check(name) && PyUnicode_Compare(name, interned) == 0);
}

static PyObject *
missing(const char *name)
{
    PyErr_SetString(PyExc_AttributeError, name);
    return NULL;
}

/* Move what is in ``store`` to memory of cffi, so that no pointer outlives what it points to */
static PyObject *
make_gb_obj(Handle *self)
{
    size_t size = sizeof(void *);
    PyObject *ctype = ct_handles[(int)self->kind];
    if (self->kind == K_SCALAR && self->b == Py_True) {
        int code = type_code(self->dtype);
        if (code < 0)
            return missing("gb_obj");
        size = TYPE_SIZES[code];
        ctype = types[code].ctype;
    }
    PyObject *cdata = call_one(ffi_new, ctype);
    if (cdata == NULL)
        return NULL;
    void *where = cdata_address(cdata);
    if (where == NULL) {
        Py_DECREF(cdata);
        PyErr_SetString(PyExc_SystemError, "no address in cffi pointer");
        return NULL;
    }
    memcpy(where, &self->store, size);
    self->has_store = 0;
    self->where = where;
    REPLACE(self->seen, Py_NewRef(cdata));
    REPLACE(self->gb_obj, cdata);
    return Py_NewRef(cdata);
}

/* ``__getattr__(name)``, which Python calls for an attribute that it does not find */
static PyObject *
handle_getattr(PyObject *op, PyObject *name)
{
    Handle *self = (Handle *)op;
    if (self->gb_obj == NULL && self->has_store && is_same_name(name, str_gb_obj))
        return make_gb_obj(self);
    if (self->name == NULL && self->number != NULL && is_same_name(name, str_name)) {
        PyObject *rv = PyUnicode_FromFormat("%c_%S", " svM"[(int)self->kind], self->number);
        if (rv == NULL)
            return NULL;
        Py_CLEAR(self->number);
        REPLACE(self->name, Py_NewRef(rv));
        return rv;
    }
    return PyObject_GenericGetAttr(op, name); /* it raises */
}

/* The parent stays, since it says that the handle is not ours to free. It cannot be all of a
 * cycle: that also needs the ``__dict__`` of a subclass, which is cleared. */
static int
handle_clear(PyObject *op)
{
    Handle *self = (Handle *)op;
    Py_CLEAR(self->dtype);
    Py_CLEAR(self->name);
    Py_CLEAR(self->number);
    Py_CLEAR(self->seen);
    return 0;
}

static int
handle_traverse(PyObject *op, visitproc visit, void *arg)
{
    Handle *self = (Handle *)op;
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(self->gb_obj);
    Py_VISIT(self->seen);
    Py_VISIT(self->dtype);
    Py_VISIT(self->name);
    Py_VISIT(self->number);
    Py_VISIT(self->parent);
    Py_VISIT(self->a);
    Py_VISIT(self->b);
    return 0;
}

static void
handle_dealloc(PyObject *op)
{
    Handle *self = (Handle *)op;
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    if (self->weakrefs != NULL)
        PyObject_ClearWeakRefs(op);
    PyObject *exc = PyErr_GetRaisedException();
    int kind = handle_kind(self);
    if (self->gb_obj != NULL)
        drop_store(self);
    int is_cscalar = kind == K_SCALAR && (self->b == NULL || PyObject_IsTrue(self->b));
    if ((self->parent == NULL || self->parent == Py_None) && !is_cscalar) {
        void **where = handle_where(self);
        PyObject *inner = NULL;
        if (where == NULL && self->gb_obj != NULL) {
            /* ``DeletedEntries`` holds the pointer */
            inner = PyObject_GetAttr(self->gb_obj, str_gb_obj);
            if (inner != NULL)
                where = cdata_address(inner);
            PyErr_Clear();
        }
        free_handle(kind, where);
        Py_XDECREF(inner);
    }
    PyErr_SetRaisedException(exc);
    handle_clear(op);
    Py_CLEAR(self->gb_obj);
    Py_CLEAR(self->parent);
    Py_CLEAR(self->a);
    Py_CLEAR(self->b);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyMemberDef handle_members[] = {
    {"gb_obj", Py_T_OBJECT_EX, offsetof(Handle, gb_obj), 0, NULL},
    {"dtype", Py_T_OBJECT_EX, offsetof(Handle, dtype), 0, NULL},
    {"name", Py_T_OBJECT_EX, offsetof(Handle, name), 0, NULL},
    {"__weaklistoffset__", Py_T_PYSSIZET, offsetof(Handle, weakrefs), Py_READONLY, NULL},
    {NULL}};
static PyMethodDef handle_methods[] = {
    {"__getattr__", handle_getattr, METH_O, "Make ``gb_obj`` or ``name`` when it is first used."},
    {NULL}};
static PyType_Slot handle_slots[] = {
    {Py_tp_doc, "Holds a GraphBLAS object, and frees it."},
    {Py_tp_dealloc, handle_dealloc},
    {Py_tp_traverse, handle_traverse},
    {Py_tp_clear, handle_clear},
    {Py_tp_members, handle_members},
    {Py_tp_methods, handle_methods},
    {0, NULL}};
static PyType_Spec handle_spec = {
    .name = "graphblas.core._accel.Handle",
    .basicsize = sizeof(Handle),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .slots = handle_slots};

/* The attributes that only some of the classes have. The Python classes take the descriptors. */
static PyMemberDef class_members[] = {
    {"_size", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_nrows", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_ncols", Py_T_OBJECT_EX, offsetof(Handle, b), 0, NULL},
    {"_empty", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_is_cscalar", Py_T_OBJECT_EX, offsetof(Handle, b), 0, NULL},
    {"_parent", Py_T_OBJECT_EX, offsetof(Handle, parent), 0, NULL},
    {NULL}};

/* Make a Scalar, Vector or Matrix, which owns ``handle``. A NULL ``name`` generates one. */
static PyObject *
new_handle(int kind, void *handle, PyObject *dtype, PyObject *a, PyObject *b, PyObject *name)
{
    PyTypeObject *type = kind == K_VECTOR ? Vector : kind == K_MATRIX ? Matrix : Scalar;
    PyObject *number = NULL;
    if (name == NULL) {
        PyObject *counter = PyObject_GetAttr((PyObject *)type, str__name_counter);
        if (counter == NULL)
            goto error;
        number = PyIter_Next(counter);
        Py_DECREF(counter);
        if (number == NULL)
            goto error;
    }
    Handle *self = (Handle *)PyType_GenericAlloc(type, 0);
    if (self == NULL)
        goto error;
    self->kind = (char)kind;
    self->store.handle = handle;
    self->has_store = 1;
    self->dtype = Py_NewRef(dtype);
    self->name = Py_XNewRef(name);
    self->number = number;
    self->a = Py_XNewRef(a);
    self->b = Py_XNewRef(b);
    if (kind != K_SCALAR)
        self->parent = Py_NewRef(Py_None);
    return (PyObject *)self;
error:
    Py_XDECREF(number);
    free_handle(kind, &handle);
    return NULL;
}

/* Make a C scalar from ``value``, or an empty one if it is NULL */
static PyObject *
new_cscalar(PyObject *dtype, const Store *value, PyObject *name)
{
    PyObject *rv =
        new_handle(K_SCALAR, NULL, dtype, value == NULL ? Py_True : Py_False, Py_True, name);
    if (rv != NULL && value != NULL)
        ((Handle *)rv)->store = *value;
    return rv;
}

/* ------------------------------------------------------------------------------------------- */
/* Wrappers: a fast function in front of a Python method, classmethod or property               */

typedef struct Wrapper Wrapper;
typedef PyObject *(*FastFunction)(Wrapper *, PyObject *const *, Py_ssize_t, PyObject *);
typedef PyObject *(*FastGetter)(Wrapper *, PyObject *);

struct Wrapper {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject *fallback; /* the Python function, classmethod or property */
    PyObject *bound;    /* ClassMethod: what ``owner.name`` is */
    PyObject *owner;    /* ClassMethod: the class; a subclass uses the Python classmethod */
    PyObject *extra;    /* what the function needs, such as the default of an argument */
    FastFunction function;
    FastGetter getter;
    int arg;
};

static int
wrapper_traverse(PyObject *op, visitproc visit, void *arg)
{
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(((Wrapper *)op)->fallback);
    Py_VISIT(((Wrapper *)op)->bound);
    Py_VISIT(((Wrapper *)op)->owner);
    Py_VISIT(((Wrapper *)op)->extra);
    return 0;
}

static int
wrapper_clear(PyObject *op)
{
    Py_CLEAR(((Wrapper *)op)->fallback);
    Py_CLEAR(((Wrapper *)op)->bound);
    Py_CLEAR(((Wrapper *)op)->owner);
    Py_CLEAR(((Wrapper *)op)->extra);
    return 0;
}

static void
wrapper_dealloc(PyObject *op)
{
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    wrapper_clear(op);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyObject *
wrapper_vectorcall(PyObject *op, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    Wrapper *self = (Wrapper *)op;
    PyObject *rv = self->function(self, args, PyVectorcall_NARGS(nargsf), kwnames);
    if (rv != FALLBACK)
        return rv;
    return PyObject_Vectorcall(self->fallback, args, nargsf, kwnames);
}

static PyObject *
method_get(PyObject *op, PyObject *obj, PyObject *type)
{
    if (obj == NULL || obj == Py_None)
        return Py_NewRef(op);
    return bind(op, obj);
}

static PyObject *
classmethod_get(PyObject *op, PyObject *obj, PyObject *type)
{
    Wrapper *self = (Wrapper *)op;
    if (type == self->owner)
        return Py_NewRef(self->bound);
    return call_descr_get(self->fallback, obj, type);
}

static PyObject *
property_get(PyObject *op, PyObject *obj, PyObject *type)
{
    Wrapper *self = (Wrapper *)op;
    if (obj == NULL || obj == Py_None)
        return Py_NewRef(op);
    PyObject *rv = self->getter(self, obj);
    if (rv != FALLBACK)
        return rv;
    return call_descr_get(self->fallback, obj, type);
}

static int
property_set(PyObject *op, PyObject *obj, PyObject *val)
{
    PyObject *fallback = ((Wrapper *)op)->fallback;
    return ((descrsetfunc)PyType_GetSlot(TYPE_OF(fallback), Py_tp_descr_set))(fallback, obj, val);
}

/* ``__doc__``, ``__name__``, ``fget`` and so on are those of the Python method */
static PyObject *
wrapper_getattro(PyObject *op, PyObject *name)
{
    PyObject *fallback = ((Wrapper *)op)->fallback;
    if (PyUnicode_CompareWithASCIIString(name, "__wrapped__") == 0)
        return Py_NewRef(fallback);
    if (PyUnicode_CompareWithASCIIString(name, "__class__") == 0)
        return PyObject_GenericGetAttr(op, name);
    return PyObject_GetAttr(fallback, name);
}

static PyMemberDef method_members[] = {
    {"__vectorcalloffset__", Py_T_PYSSIZET, offsetof(Wrapper, vectorcall), Py_READONLY, NULL},
    {NULL}};
static PyType_Slot method_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, method_get},
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_members, method_members},
    {0, NULL}};
static PyType_Spec method_spec = {
    .name = "graphblas.core._accel.Method",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL
             | Py_TPFLAGS_METHOD_DESCRIPTOR | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = method_slots};
static PyType_Slot classmethod_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, classmethod_get},
    {0, NULL}};
static PyType_Spec classmethod_spec = {
    .name = "graphblas.core._accel.ClassMethod",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = classmethod_slots};
static PyType_Slot property_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, property_get},
    {Py_tp_descr_set, property_set},
    {0, NULL}};
static PyType_Spec property_spec = {
    .name = "graphblas.core._accel.Property",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = property_slots};

/* ------------------------------------------------------------------------------------------- */
/* Scalars and elements                                                                         */

/* The number in ``value`` as a type that needs no conversion. Return -1 for anything else. */
static int
exact_value(PyObject *value, Store *x)
{
    if (PyFloat_CheckExact(value)) {
        x->f64 = PyFloat_AsDouble(value);
        return T_FP64;
    }
    if (PyBool_Check(value)) {
        x->b = value == Py_True;
        return T_BOOL;
    }
    if (PyLong_CheckExact(value)) {
        int overflow;
        x->i64 = PyLong_AsLongLongAndOverflow(value, &overflow);
        return overflow ? -1 : T_INT64;
    }
    return -1;
}

static Info
set_scalar(void *handle, int code, const Store *x)
{
    switch (code) {
    case T_FP64: return GrB_Scalar_setElement_FP64(handle, x->f64);
    case T_BOOL: return GrB_Scalar_setElement_BOOL(handle, x->b);
    case T_INT64: return GrB_Scalar_setElement_INT64(handle, x->i64);
    }
    return -1;
}

/* Scalar.from_value(value, dtype=None, *, is_cscalar=False, name=None) */
static PyObject *
scalar_from_value(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Store x;
    PyObject *name = NULL;
    int is_cscalar = is_cscalar_default;
    if (nargs < 1 || nargs > 2 || recording())
        return FALLBACK;
    int code = exact_value(args[0], &x);
    if (code < 0)
        return FALLBACK;
    if (nargs == 2 && args[1] != Py_None && args[1] != types[code].dtype)
        return FALLBACK;
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_Size(kwnames);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i), *val = args[nargs + i];
        if (key == str_name) {
            if (val != Py_None)
                name = val;
        }
        else if (key == str_is_cscalar && (val == Py_False || val == Py_True || val == Py_None))
            is_cscalar = val != Py_False;
        else
            return FALLBACK;
    }
    PyObject *dtype = types[code].dtype;
    if (is_cscalar)
        return new_cscalar(dtype, &x, name);
    void *handle = NULL;
    if (GrB_Scalar_new(&handle, types[code].grb) != SUCCESS)
        return FALLBACK;
    if (set_scalar(handle, code, &x) != SUCCESS) {
        GrB_Scalar_free(&handle);
        return FALLBACK;
    }
    return new_handle(K_SCALAR, handle, dtype, NULL, Py_False, name);
}

/* Scalar.value */
static PyObject *
scalar_value(Wrapper *w, PyObject *obj)
{
    Handle *self = (Handle *)obj;
    if (TYPE_OF(obj) != Scalar || recording())
        return FALLBACK;
    int code = type_code(self->dtype);
    void *where = code < 0 ? NULL : handle_where(self);
    if (where == NULL)
        return FALLBACK;
    if (self->b == Py_True) {
        if (self->a == Py_True)
            Py_RETURN_NONE;
        return self->a == Py_False ? value_to_python(code, where) : FALLBACK;
    }
    void *handle = *(void **)where;
    if (self->b != Py_False || handle == NULL)
        return FALLBACK;
    Store x;
    Info info = types[code].GrB_Scalar_extractElement_(&x, handle);
    if (info == NO_VALUE)
        Py_RETURN_NONE;
    return info == SUCCESS ? value_to_python(code, &x) : FALLBACK;
}

/* Scalar.nvals and _nvals; Scalar.is_empty and _is_empty if ``extra`` is given */
static PyObject *
scalar_nvals(Wrapper *w, PyObject *obj)
{
    Handle *self = (Handle *)obj;
    int nvals;
    if (TYPE_OF(obj) != Scalar || recording())
        return FALLBACK;
    if (self->b == Py_True) {
        if (self->a != Py_True && self->a != Py_False)
            return FALLBACK;
        nvals = self->a == Py_False;
    }
    else {
        Store x;
        int code = type_code(self->dtype);
        void *handle = code < 0 || self->b != Py_False ? NULL : get_handle(self);
        if (handle == NULL)
            return FALLBACK;
        Info info = types[code].GrB_Scalar_extractElement_(&x, handle);
        if (info != SUCCESS && info != NO_VALUE)
            return FALLBACK;
        nvals = info == SUCCESS;
    }
    return w->extra == NULL ? PyLong_FromLong(nvals) : PyBool_FromLong(!nvals);
}

/* ------------------------------------------------------------------------------------------- */
/* New Vectors and Matrices                                                                     */

/* Get a DataType and its code from a DataType or the usual ways to name one. Borrowed. */
static inline int
get_dtype(PyObject *arg, PyObject **dtype)
{
    int code = type_code(arg);
    if (code < 0 && (TYPE_OF(arg) == &PyType_Type || PyUnicode_CheckExact(arg))) {
        arg = PyDict_GetItemWithError(dtypes_by_key, arg);
        PyErr_Clear();
        code = type_code(arg);
    }
    *dtype = arg;
    return code;
}

static PyObject *
make_empty(int is_matrix, int code, PyObject *dtype, PyObject *a, PyObject *b, PyObject *name)
{
    uint64_t n, m = 0;
    void *handle = NULL;
    if (!get_size(a, &n) || (is_matrix && !get_size(b, &m)))
        return FALLBACK;
    Info info = is_matrix ? GrB_Matrix_new(&handle, types[code].grb, n, m)
                          : GrB_Vector_new(&handle, types[code].grb, n);
    if (info != SUCCESS)
        return FALLBACK;
    return new_handle(is_matrix ? K_MATRIX : K_VECTOR, handle, dtype, a, b, name);
}

/* Vector(dtype=FP64, size=0, *, name=None) and Matrix(dtype=FP64, nrows=0, ncols=0, *, name=None),
 * as ``__new__`` */
static PyObject *
new_object(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int is_matrix = w->arg;
    PyObject *vals[3] = {NULL, NULL, NULL}, *name = NULL, *dtype = types[T_FP64].dtype;
    if (nargs < 1 || nargs > 3 + is_matrix || recording()
        || args[0] != (PyObject *)(is_matrix ? Matrix : Vector))
        return FALLBACK;
    for (Py_ssize_t i = 1; i < nargs; i++)
        vals[i - 1] = args[i];
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_Size(kwnames);
    for (Py_ssize_t k = 0; k < nkw; k++) {
        PyObject *key = PyTuple_GetItem(kwnames, k), *val = args[nargs + k];
        int i = key == str_dtype                              ? 0
                : key == (is_matrix ? str_nrows : str_size) ? 1
                : is_matrix && key == str_ncols             ? 2
                                                              : -1;
        if (key == str_name)
            name = val == Py_None ? NULL : val;
        else if (i < 0 || vals[i] != NULL)
            return FALLBACK;
        else
            vals[i] = val;
    }
    int code = vals[0] == NULL ? T_FP64 : get_dtype(vals[0], &dtype);
    if (code < 0)
        return FALLBACK;
    PyObject *zero = PyLong_FromLong(0);
    if (zero == NULL)
        return NULL;
    PyObject *rv = make_empty(is_matrix, code, dtype, vals[1] == NULL ? zero : vals[1],
                              !is_matrix ? NULL : vals[2] == NULL ? zero : vals[2], name);
    Py_DECREF(zero);
    return rv;
}

/* ------------------------------------------------------------------------------------------- */
/* Module                                                                                       */

#define FAST_FUNCTIONS(X)                                                                         \
    X(scalar_from_value) X(new_object)
#define FAST_GETTERS(X)                                                                           \
    X(scalar_value) X(scalar_nvals)

static PyObject *
new_wrapper(PyTypeObject *type, PyObject *fallback, int arg, PyObject *extra)
{
    Wrapper *self = (Wrapper *)PyType_GenericAlloc(type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = wrapper_vectorcall;
    self->fallback = Py_NewRef(fallback);
    self->arg = arg;
    self->extra = Py_XNewRef(extra);
    return (PyObject *)self;
}

/* method(name, python_function, arg=0, extra=None) */
static PyObject *
module_method(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *extra = NULL;
    int arg = 0;
    FastFunction function = NULL;
    if (!PyArg_ParseTuple(args, "sO|iO:method", &name, &fallback, &arg, &extra))
        return NULL;
#define FIND(func)                                                                                \
    if (strcmp(name, #func) == 0)                                                                 \
        function = func;
    FAST_FUNCTIONS(FIND)
#undef FIND
    if (function == NULL)
        return PyErr_Format(PyExc_ValueError, "no fast function %s", name);
    PyObject *rv = new_wrapper(Method_Type, fallback, arg, extra);
    if (rv != NULL)
        ((Wrapper *)rv)->function = function;
    return rv;
}

/* classmethod(name, python_classmethod, cls, arg=0) */
static PyObject *
module_classmethod(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *cls;
    int arg = 0;
    if (!PyArg_ParseTuple(args, "sOO|i:classmethod", &name, &fallback, &cls, &arg))
        return NULL;
    PyObject *bound = call_descr_get(fallback, NULL, cls);
    if (bound == NULL)
        return NULL;
    PyObject *method = PyObject_CallMethod(module, "method", "sOi", name, bound, arg);
    Py_DECREF(bound);
    if (method == NULL)
        return NULL;
    PyObject *rv = new_wrapper(ClassMethod_Type, fallback, 0, NULL);
    if (rv == NULL) {
        Py_DECREF(method);
        return NULL;
    }
    ((Wrapper *)rv)->bound = method;
    ((Wrapper *)rv)->owner = Py_NewRef(cls);
    return rv;
}

/* property(name, python_property, extra=None, arg=0) */
static PyObject *
module_property(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *extra = NULL;
    int arg = 0;
    FastGetter getter = NULL;
    if (!PyArg_ParseTuple(args, "sO|Oi:property", &name, &fallback, &extra, &arg))
        return NULL;
#define FIND(func)                                                                                \
    if (strcmp(name, #func) == 0)                                                                 \
        getter = func;
    FAST_GETTERS(FIND)
#undef FIND
    if (getter == NULL)
        return PyErr_Format(PyExc_ValueError, "no fast getter %s", name);
    PyObject *rv = new_wrapper(Property_Type, fallback, arg, extra);
    if (rv != NULL)
        ((Wrapper *)rv)->getter = getter;
    return rv;
}

static int
get_item_as(PyObject *dict, const char *name, PyObject **var)
{
    PyObject *val = PyDict_GetItemString(dict, name); /* borrowed */
    if (val == NULL) {
        PyErr_Format(PyExc_KeyError, "%s", name);
        return -1;
    }
    REPLACE(*var, Py_NewRef(val));
    return 0;
}

/* Set the function pointer at ``var`` to the address in ``functions``, if there is one */
static int
get_address(PyObject *functions, const char *name, const char *type, void *var)
{
    PyObject *key = PyUnicode_FromFormat("%s%s", name, type);
    PyObject *val = key == NULL ? NULL : PyDict_GetItemWithError(functions, key); /* borrowed */
    Py_XDECREF(key);
    uintptr_t address = val == NULL ? 0 : (uintptr_t)PyLong_AsUnsignedLongLong(val);
    if (PyErr_Occurred())
        return -1;
    memcpy(var, &address, sizeof(address));
    return 0;
}

/* setup(objects, functions): before the first Handle is made. ``functions`` has the address of each
 * function in ``SIGNATURES``. */
static PyObject *
module_setup(PyObject *module, PyObject *args)
{
    PyObject *objects, *functions, *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O!O!:setup", &PyDict_Type, &objects, &PyDict_Type, &functions))
        return NULL;
#define GET(name, args)                                                                           \
    if (get_address(functions, #name, "", &name) < 0)                                             \
        return NULL;
    FUNCTIONS(GET)
#undef GET
    for (int i = 0; i < T_COUNT; i++) {
#define GET(name, args)                                                                           \
    if (get_address(functions, #name, TYPE_NAMES[i], &types[i].name) < 0)                         \
        return NULL;
        TYPED_FUNCTIONS(GET)
#undef GET
    }
    if (get_item_as(objects, "ffi_new", &ffi_new) < 0
        || get_item_as(objects, "void*", &ct_voidp) < 0
        || get_item_as(objects, "GrB_Scalar*", &ct_handles[K_SCALAR]) < 0
        || get_item_as(objects, "GrB_Vector*", &ct_handles[K_VECTOR]) < 0
        || get_item_as(objects, "GrB_Matrix*", &ct_handles[K_MATRIX]) < 0
        || get_item_as(objects, "CData", (PyObject **)&cdata_base) < 0
        || get_item_as(objects, "cffi_api", &capsule) < 0)
        return NULL;
    /* The functions that every module made with cffi uses; see _cffi_include.h of cffi */
    void **api = PyCapsule_GetPointer(capsule, "cffi");
    Py_DECREF(capsule);
    if (api == NULL)
        return NULL;
    memcpy(&cffi_to_c_pointer, &api[11], sizeof(void *));
    Py_RETURN_NONE;
}

/* install(objects, types): when all classes are defined */
static PyObject *
module_install(PyObject *module, PyObject *args)
{
    PyObject *objects, *type_info, *default_ = NULL;
    if (!PyArg_ParseTuple(args, "O!O!:install", &PyDict_Type, &objects, &PyDict_Type, &type_info))
        return NULL;
#define GET(type, name)                                                                           \
    if (get_item_as(objects, #name, (PyObject **)&name) < 0)                                      \
        return NULL;
    OBJECTS(GET)
#undef GET
    if (get_item_as(objects, "is_cscalar", &default_) < 0)
        return NULL;
    is_cscalar_default = default_ == Py_True;
    Py_DECREF(default_);
    for (int i = 0; i < T_COUNT; i++) {
        PyObject *info = PyDict_GetItemString(type_info, TYPE_NAMES[i]); /* borrowed */
        PyObject *dtype, *ctype;
        unsigned long long grb;
        if (info == NULL)
            continue; /* no complex types on the vanilla backend */
        if (!PyArg_ParseTuple(info, "OOK", &dtype, &ctype, &grb))
            return NULL;
        types[i].dtype = Py_NewRef(dtype);
        types[i].ctype = Py_NewRef(ctype);
        types[i].grb = (void *)(uintptr_t)grb;
    }
    Py_RETURN_NONE;
}

static PyObject *
module_note_recorder(PyObject *module, PyObject *ignored)
{
    may_record = 1;
    Py_RETURN_NONE;
}

static PyMethodDef module_methods[] = {
    {"setup", module_setup, METH_VARARGS, "Give the functions and cffi objects."},
    {"install", module_install, METH_VARARGS, "Give the classes and dtypes."},
    {"method", module_method, METH_VARARGS, "Put a fast function in front of a method."},
    {"classmethod", module_classmethod, METH_VARARGS,
     "Put a fast function in front of a classmethod."},
    {"property", module_property, METH_VARARGS, "Put a fast function in front of a property."},
    {"note_recorder", module_note_recorder, METH_NOARGS, "From now on, look for a Recorder."},
    {NULL}};

static int
add_type(PyObject *module, PyType_Spec *spec, PyTypeObject **type)
{
    *type = (PyTypeObject *)PyType_FromModuleAndSpec(module, spec, NULL);
    return *type == NULL ? -1 : PyModule_AddType(module, *type);
}

static int
module_exec(PyObject *module)
{
    PyObject *types_module = PyImport_ImportModule("types");
    if (types_module == NULL)
        return -1;
    method_type = PyObject_GetAttrString(types_module, "MethodType");
    Py_DECREF(types_module);
    if (method_type == NULL)
        return -1;
#define INTERN(name)                                                                              \
    if ((str_##name = PyUnicode_InternFromString(#name)) == NULL)                                 \
        return -1;
    STRINGS(INTERN)
#undef INTERN
    if (add_type(module, &handle_spec, &Handle_Type) < 0
        || add_type(module, &method_spec, &Method_Type) < 0
        || add_type(module, &classmethod_spec, &ClassMethod_Type) < 0
        || add_type(module, &property_spec, &Property_Type) < 0)
        return -1;
    PyObject *names = PyList_New(0), *signatures = PyDict_New();
    if (names == NULL || signatures == NULL
        || PyModule_AddObjectRef(module, "TYPE_NAMES", names) < 0
        || PyModule_AddObjectRef(module, "SIGNATURES", signatures) < 0)
        return -1;
    Py_DECREF(names); /* the module has them now */
    Py_DECREF(signatures);
    for (int i = 0; i < T_COUNT; i++) {
        PyObject *name = PyUnicode_FromString(TYPE_NAMES[i]);
        if (name == NULL || PyList_Append(names, name) < 0)
            return -1;
        Py_DECREF(name);
    }
#define ADD(name, args)                                                                           \
    {                                                                                             \
        PyObject *text = PyUnicode_FromString(#args);                                             \
        if (text == NULL || PyDict_SetItemString(signatures, #name, text) < 0)                    \
            return -1;                                                                            \
        Py_DECREF(text);                                                                          \
    }
    FUNCTIONS(ADD) TYPED_FUNCTIONS(ADD)
#undef ADD
#define CONSTANT(name)                                                                            \
    if (PyModule_AddIntConstant(module, #name, name) < 0)                                         \
        return -1;
    CONSTANT(SUCCESS) CONSTANT(NO_VALUE)
#undef CONSTANT
    for (PyMemberDef *member = class_members; member->name != NULL; member++) {
        PyObject *descr = PyDescr_NewMember(Handle_Type, member);
        if (descr == NULL || PyModule_AddObjectRef(module, member->name, descr) < 0)
            return -1;
        Py_DECREF(descr);
    }
    return 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, module_exec},
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
    {0, NULL}};
static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "graphblas.core._accel",
    .m_doc = "Fast versions of common methods; see accelerate.py.",
    .m_size = 0,
    .m_methods = module_methods,
    .m_slots = module_slots,
};

PyMODINIT_FUNC
PyInit__accel(void)
{
    return PyModuleDef_Init(&module_def);
}

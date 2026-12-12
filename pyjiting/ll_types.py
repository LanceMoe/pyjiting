# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportOptionalSubscript=false, reportGeneralTypeIssues=false

import ctypes
from typing import Any

import numpy as np
from llvmlite import ir

from .object_runtime import ObjectPointer, from_pointer, retain
from .string_runtime import (StringDescriptor, StringPointer, begin_call, end_call,
                             keep_alive, make_string, take_pending_exception,
                             to_python, watch_array)
from .types import TupleType, bool_t


ERROR_DIVISION_BY_ZERO = 1
ERROR_RANGE_STEP_ZERO = 2
ERROR_ARRAY_DIMENSION_MISMATCH = 3
ERROR_INDEX_OUT_OF_BOUNDS = 4
ERROR_SLICE_STEP_ZERO = 5
ERROR_ORD_LENGTH = 6
ERROR_CHR_RANGE = 7
ERROR_MATH_DOMAIN = 8
ERROR_MATH_RANGE = 9
ERROR_ARRAY_READONLY = 10
ERROR_PYTHON_CALLBACK = 11
ERROR_INT_OVERFLOW = 12


class NativeOverflow(OverflowError):
    """A checked integer operation exceeded the native specialization."""

ARRAY_WRITEABLE = 1 << 0
ARRAY_ALIGNED = 1 << 1
ARRAY_C_CONTIGUOUS = 1 << 2
ARRAY_F_CONTIGUOUS = 1 << 3


_scalar_ctypes = {1: ctypes.c_int8, 8: ctypes.c_int8, 16: ctypes.c_int16, 32: ctypes.c_int32, 64: ctypes.c_int64}
_array_dtypes = frozenset(map(np.dtype, ('bool', 'int8', 'uint8', 'int16', 'uint16', 'uint32', 'uint64',
                                          'int32', 'int64', 'float32', 'float64')))
_tuple_ctypes = {}


def type_repr(ty) -> str:
    from .types import GenericType, InstanceType, TupleType, array_t, list_t
    if isinstance(ty, InstanceType):
        return f'instance_{id(ty.cls):x}' + ''.join('_' + type_repr(t) for _, t in ty.fields)
    if isinstance(ty, GenericType) and ty.a == array_t:
        rank = '' if ty.ndim is None else f'_{ty.ndim}d'
        return f'arr_{ty.storage or type_repr(ty.b)}{rank}'
    if isinstance(ty, GenericType): return f'{type_repr(ty.a)}_{type_repr(ty.b)}'
    if isinstance(ty, TupleType): return 'tuple_' + '_'.join(type_repr(element) for element in ty.elements) + '_end'
    return {'Int32': 'i32', 'Int64': 'i64', 'Bool': 'bool', 'Float': 'f32', 'Double': 'f64',
            'String': 'str', 'Void': 'void'}.get(str(ty), str(ty).lower())


def mangler(fname, signature): return fname + '__' + '_'.join(type_repr(ty) for ty in signature)


def wrap_type(llvm_type) -> Any:
    if isinstance(llvm_type, ir.IntType): return _scalar_ctypes[llvm_type.width]
    if isinstance(llvm_type, ir.DoubleType): return ctypes.c_double
    if isinstance(llvm_type, ir.FloatType): return ctypes.c_float
    if isinstance(llvm_type, ir.VoidType): return None
    if isinstance(llvm_type, ir.PointerType): return ctypes.POINTER(wrap_type(llvm_type.pointee))
    if isinstance(llvm_type, ir.LiteralStructType):
        key = str(llvm_type)
        if key not in _tuple_ctypes:
            fields = [(f'item_{index}', wrap_type(element)) for index, element in enumerate(llvm_type.elements[:-1])]
            fields.append(('owner', ObjectPointer))
            name = f'pyjiting_tuple_{len(_tuple_ctypes)}'
            _tuple_ctypes[key] = type(name, (ctypes.Structure,), {'_fields_': fields, '_pyjiting_tuple': True})
        return _tuple_ctypes[key]
    if isinstance(llvm_type, ir.IdentifiedStructType):
        if llvm_type.name == 'pyjiting.object': return ObjectPointer._type_
        if llvm_type.name == 'pyjiting.string': return StringDescriptor
        cached = getattr(llvm_type, '_pyjiting_ctype', None)
        if cached is not None: return cached
        fields = [
            ('data', wrap_type(llvm_type.elements[0])),
            ('ndim', ctypes.c_int64),
            ('shape', ctypes.POINTER(ctypes.c_int64)),
            ('strides', ctypes.POINTER(ctypes.c_int64)),
            ('itemsize', ctypes.c_int64),
            ('flags', ctypes.c_int64),
            ('owner', ObjectPointer),
        ]
        ctype = type(llvm_type.name.replace('.', '_'), (ctypes.Structure,), {
            '_fields_': fields,
            '_pyjiting_array': True,
        })
        setattr(llvm_type, '_pyjiting_ctype', ctype)
        return ctype
    raise RuntimeError(f'Unknown LLVM type {llvm_type}')


def wrap_ndarray(value):
    dtype = np.dtype(value.dtype)
    if dtype not in _array_dtypes: raise TypeError(f'unsupported ndarray dtype {dtype}')
    data = ctypes.cast(value.ctypes.data, ctypes.POINTER(ctypes.c_int8))
    shape = (ctypes.c_int64 * value.ndim)(*value.shape)
    strides = (ctypes.c_int64 * value.ndim)(*value.strides)
    flags = 0
    if value.flags.writeable: flags |= ARRAY_WRITEABLE
    if value.flags.aligned: flags |= ARRAY_ALIGNED
    if value.flags.c_contiguous: flags |= ARRAY_C_CONTIGUOUS
    if value.flags.f_contiguous: flags |= ARRAY_F_CONTIGUOUS
    return data, value.ndim, shape, strides, value.dtype.itemsize, flags


def wrap_arg(arg, value):
    if arg == ObjectPointer:
        return ctypes.cast(retain(value), ObjectPointer)
    if isinstance(value, np.ndarray):
        data, ndim, shape, strides, itemsize, flags = wrap_ndarray(value)
        watch_array(value)
        owner = ctypes.cast(retain(value), ObjectPointer)
        return arg._type_(data, ndim, shape, strides, itemsize, flags, owner)
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, str): return make_string(value)
    if isinstance(value, tuple): return wrap_tuple(arg, value)
    return value


def wrap_tuple(pointer_type, value):
    structure_type = pointer_type._type_
    fields = structure_type._fields_[:-1]
    if len(value) != len(fields): raise TypeError('tuple argument length does not match specialization')
    converted = []
    for item, (_, field_type) in zip(value, fields):
        if item is not None and field_type == StringPointer:
            converted.append(make_string(item))
        elif field_type == ObjectPointer:
            converted.append(ctypes.cast(retain(item), ObjectPointer))
        elif isinstance(item, tuple) and issubclass(field_type, ctypes._Pointer):
            converted.append(wrap_tuple(field_type, item))
        else:
            converted.append(bool(item) if isinstance(item, np.bool_) else item)
    converted.append(ctypes.cast(retain(value), ObjectPointer))
    structure = structure_type(*converted); pointer = ctypes.pointer(structure)
    keep_alive(structure, pointer)
    return pointer


def unwrap_tuple(pointer, core_type=None):
    if not pointer: return ()
    if pointer.contents.owner:
        return from_pointer(pointer.contents.owner)
    result = []
    for index, (name, field_type) in enumerate(pointer._type_._fields_[:-1]):
        value = getattr(pointer.contents, name)
        element_type = core_type.elements[index] if isinstance(core_type, TupleType) else None
        if field_type == StringPointer: result.append(to_python(value))
        elif field_type == ObjectPointer: result.append(from_pointer(value))
        elif issubclass(field_type, ctypes._Pointer) and getattr(field_type._type_, '_pyjiting_tuple', False):
            result.append(unwrap_tuple(value, element_type))
        elif element_type == bool_t: result.append(bool(value))
        else: result.append(value)
    return tuple(result)


def wrap_function(func, engine):
    args, ret_type = func.type.pointee.args, func.type.pointee.return_type
    cfunc = ctypes.CFUNCTYPE(wrap_type(ret_type), *(wrap_type(arg) for arg in args))(engine.get_function_address(func.name))
    cfunc.__name__ = func.name
    return cfunc


def dispatcher(fn, user_arg_count, return_type=None):
    def call(*args):
        begin_call()
        try:
            error = ctypes.c_int32(0)
            values = [wrap_arg(arg, value) for arg, value in zip(fn._argtypes_[:user_arg_count], args)]
            result = fn(*values, ctypes.byref(error))
            if error.value == ERROR_DIVISION_BY_ZERO: raise ZeroDivisionError('division by zero')
            if error.value == ERROR_RANGE_STEP_ZERO: raise ValueError('range() arg 3 must not be zero')
            if error.value == ERROR_ARRAY_DIMENSION_MISMATCH:
                raise ValueError('array index count does not match array dimensions')
            if error.value == ERROR_INDEX_OUT_OF_BOUNDS: raise IndexError('index out of range')
            if error.value == ERROR_SLICE_STEP_ZERO: raise ValueError('slice step cannot be zero')
            if error.value == ERROR_ORD_LENGTH: raise TypeError('ord() expected a character')
            if error.value == ERROR_CHR_RANGE: raise ValueError('chr() arg not in range(0x110000)')
            if error.value == ERROR_MATH_DOMAIN: raise ValueError('math domain error')
            if error.value == ERROR_MATH_RANGE: raise OverflowError('math range error')
            if error.value == ERROR_INT_OVERFLOW: raise NativeOverflow('integer result exceeds native range')
            if error.value == ERROR_ARRAY_READONLY: raise ValueError('assignment destination is read-only')
            if error.value == ERROR_PYTHON_CALLBACK:
                pending = take_pending_exception()
                if pending is None:
                    raise RuntimeError('registered callback failed without a Python exception')
                raise pending
            if fn._restype_ == StringPointer: return to_python(result)
            if fn._restype_ == ObjectPointer: return from_pointer(result)
            if (isinstance(fn._restype_, type) and issubclass(fn._restype_, ctypes._Pointer) and
                    getattr(fn._restype_._type_, '_pyjiting_tuple', False)):
                return unwrap_tuple(result, return_type)
            if (isinstance(fn._restype_, type) and issubclass(fn._restype_, ctypes._Pointer) and
                    getattr(fn._restype_._type_, '_pyjiting_array', False)):
                raise RuntimeError('internal ndarray descriptors cannot cross the Python return boundary')
            return bool(result) if return_type == bool_t else result
        finally:
            end_call()
    call.__name__ = fn.__name__
    return call


def wrap_module(sig, llfunc, engine, return_type=None):
    return dispatcher(wrap_function(llfunc, engine), len(sig), return_type)

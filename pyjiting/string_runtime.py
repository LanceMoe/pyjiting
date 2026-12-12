import ctypes
import threading


class StringDescriptor(ctypes.Structure):
    pass


StringDescriptor._fields_ = [
    ('data', ctypes.POINTER(ctypes.c_uint32)),
    ('length', ctypes.c_int64),
]
StringPointer = ctypes.POINTER(StringDescriptor)
ErrorPointer = ctypes.POINTER(ctypes.c_int32)
ERROR_PYTHON_CALLBACK = 11

_state = threading.local()
_callbacks = {}
_literals = {}
_allocator = None
_callback_counts = {}


def begin_call():
    stack = getattr(_state, 'arenas', None)
    if stack is None:
        stack = _state.arenas = []
        _state.array_guards = []
    stack.append([])
    _state.array_guards.append([])
    pending = getattr(_state, 'pending_exceptions', None)
    if pending is None:
        pending = _state.pending_exceptions = []
    pending.append(None)


def end_call():
    _state.array_guards.pop()
    _state.pending_exceptions.pop()
    _state.arenas.pop()


def watch_array(value):
    _state.array_guards[-1].append((value, value.ctypes.data, value.dtype, value.shape,
                                    value.strides, value.flags.writeable))


def validate_arrays():
    # Native code has already loaded the descriptor. Never resume with a
    # pointer, layout or write permission invalidated by user Python code.
    for value, address, dtype, shape, strides, writable in _state.array_guards[-1]:
        if writable and not value.flags.writeable:
            raise ValueError('assignment destination is read-only')
        if (value.shape != shape or value.strides != strides or value.dtype != dtype
                or value.ctypes.data != address):
            raise ValueError('array layout changed during a JIT callback')


def set_pending_exception(exception):
    pending = getattr(_state, 'pending_exceptions', None)
    if not pending:
        raise RuntimeError('callback exception created outside a JIT dispatch')
    pending[-1] = exception


def take_pending_exception():
    pending = getattr(_state, 'pending_exceptions', None)
    if not pending:
        return None
    exception = pending[-1]
    pending[-1] = None
    return exception


def _callback_failed(error, exception):
    set_pending_exception(exception)
    error[0] = ERROR_PYTHON_CALLBACK


def _arena():
    arenas = getattr(_state, 'arenas', None)
    if not arenas:
        raise RuntimeError('string value created outside a JIT dispatch')
    return arenas[-1]


def keep_alive(*values):
    _arena().extend(values)


def allocation_address():
    global _allocator
    if _allocator is None:
        callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int64, ErrorPointer)

        @callback_type
        def allocate(size, error):
            try:
                buffer = ctypes.create_string_buffer(max(1, size))
                keep_alive(buffer)
                return ctypes.addressof(buffer)
            except BaseException as exception:
                _callback_failed(error, exception)
                return None
        _allocator = allocate
    return ctypes.cast(_allocator, ctypes.c_void_p).value


def make_string(value):
    codepoints = [ord(char) for char in value]
    buffer = (ctypes.c_uint32 * max(1, len(codepoints)))(*codepoints)
    descriptor = StringDescriptor(ctypes.cast(buffer, ctypes.POINTER(ctypes.c_uint32)), len(codepoints))
    pointer = ctypes.pointer(descriptor)
    _arena().append((buffer, descriptor, pointer))
    return pointer


def literal_address(value):
    cached = _literals.get(value)
    if cached is None:
        codepoints = [ord(char) for char in value]
        buffer = (ctypes.c_uint32 * max(1, len(codepoints)))(*codepoints)
        descriptor = StringDescriptor(ctypes.cast(buffer, ctypes.POINTER(ctypes.c_uint32)), len(codepoints))
        pointer = ctypes.pointer(descriptor)
        cached = _literals[value] = (buffer, descriptor, pointer)
    return ctypes.cast(cached[2], ctypes.c_void_p).value


def to_python(pointer):
    if not pointer:
        return ''
    value = pointer.contents
    return ''.join(chr(value.data[index]) for index in range(value.length))


def _binary_string(fn):
    callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, StringPointer, StringPointer, ErrorPointer)

    @callback_type
    def callback(left, right, error):
        try:
            return ctypes.cast(make_string(fn(to_python(left), to_python(right))), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def _query(fn):
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int64, StringPointer, StringPointer, ErrorPointer)

    @callback_type
    def callback(left, right, error):
        try:
            return int(fn(to_python(left), to_python(right)))
        except BaseException as exception:
            _callback_failed(error, exception)
            return 0
    return callback


def _unary_string(fn):
    callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, StringPointer, ErrorPointer)

    @callback_type
    def callback(value, error):
        try:
            return ctypes.cast(make_string(fn(to_python(value))), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def _unary_query(fn):
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int64, StringPointer, ErrorPointer)

    @callback_type
    def callback(value, error):
        try:
            return int(fn(to_python(value)))
        except BaseException as exception:
            _callback_failed(error, exception)
            return 0
    return callback


def _replace():
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_void_p, StringPointer, StringPointer, StringPointer, ErrorPointer)

    @callback_type
    def callback(value, old, new, error):
        try:
            result = to_python(value).replace(to_python(old), to_python(new))
            return ctypes.cast(make_string(result), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def _repeat():
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_void_p, StringPointer, ctypes.c_int64, ErrorPointer)

    @callback_type
    def callback(value, count, error):
        try:
            return ctypes.cast(make_string(to_python(value) * count), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def _index():
    callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, StringPointer, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32))

    @callback_type
    def callback(value, index, error):
        text = to_python(value)
        try:
            result = text[index]
        except IndexError:
            error[0] = 4
            result = ''
        return ctypes.cast(make_string(result), ctypes.c_void_p).value
    return callback


def _slice():
    callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, StringPointer, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.POINTER(ctypes.c_int32))

    @callback_type
    def callback(value, has_lower, lower, has_upper, upper, has_step, step, error):
        try:
            start = lower if has_lower else None
            stop = upper if has_upper else None
            stride = step if has_step else None
            if stride == 0:
                error[0] = 5
                result = ''
            else:
                result = to_python(value)[start:stop:stride]
            return ctypes.cast(make_string(result), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def _ord():
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int64, StringPointer, ctypes.POINTER(ctypes.c_int32))

    @callback_type
    def callback(value, error):
        try:
            text = to_python(value)
            if len(text) != 1:
                error[0] = 6
                return 0
            return ord(text)
        except BaseException as exception:
            _callback_failed(error, exception)
            return 0
    return callback


def _chr():
    callback_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32))

    @callback_type
    def callback(value, error):
        try:
            if not 0 <= value <= 0x10FFFF:
                error[0] = 7
                result = ''
            else:
                result = chr(value)
            return ctypes.cast(make_string(result), ctypes.c_void_p).value
        except BaseException as exception:
            _callback_failed(error, exception)
            return None
    return callback


def callback_address(name):
    if not _callbacks:
        _callbacks.update({
            'concat': _binary_string(lambda left, right: left + right),
            'repeat': _repeat(),
            'index': _index(),
            'slice': _slice(),
            'compare': _query(lambda left, right: (left > right) - (left < right)),
            'startswith': _query(str.startswith),
            'endswith': _query(str.endswith),
            'find': _query(str.find),
            'count': _query(str.count),
            'contains': _query(lambda needle, value: needle in value),
            'upper': _unary_string(str.upper),
            'lower': _unary_string(str.lower),
            'strip': _unary_string(str.strip),
            'lstrip': _unary_string(str.lstrip),
            'rstrip': _unary_string(str.rstrip),
            'replace': _replace(),
            'isalpha': _unary_query(str.isalpha),
            'isalnum': _unary_query(str.isalnum),
            'isdigit': _unary_query(str.isdigit),
            'isspace': _unary_query(str.isspace),
            'ord': _ord(),
            'chr': _chr(),
        })
    callback = _callbacks[name]
    counted = _callbacks.get(f'counted:{name}')
    if counted is None:
        prototype = type(callback)

        @prototype
        def counted(*args):
            _callback_counts[name] = _callback_counts.get(name, 0) + 1
            return callback(*args)
        _callbacks[f'counted:{name}'] = counted
    return ctypes.cast(_callbacks[f'counted:{name}'], ctypes.c_void_p).value


def literal_count():
    return len(_literals)


def callback_stats():
    return dict(_callback_counts)

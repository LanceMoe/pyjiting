# pyright: reportArgumentType=false

import ast as py_ast
import __future__
from collections.abc import Iterator, Mapping, MappingView
import copy
import functools
import hashlib
import inspect
import itertools
import os
import sys
import threading
from time import perf_counter_ns, time_ns
from types import MappingProxyType, MemberDescriptorType
from typing import Any, Callable, ParamSpec, TypeVar, overload
import warnings

import llvmlite.binding as llvm
import numpy as np
from llvmlite import ir

from .codegen import LLVMCodeGen
from .disk_cache import DiskCache
from .errors import (CodegenError, CompileError, ContextMismatchError, FallbackWarning, InferError, RuntimeClosedError,
                     RuntimeResourceError, SpecializationLimitError)
from .infer import TypeInferencer
from .ll_types import NativeOverflow, mangler, wrap_module
from .list_runtime import numeric_list_candidates, pack_numeric_lists
from .parser import ASTVisitor
from .registry import (callback_count, callback_stats as registered_callback_stats,
                       get as get_registered, register, unregister,
                       registration_id, signatures)
from .string_runtime import callback_stats, literal_count
from .types import (BOXED_TYPES, InstanceType, TupleType, bool_t, contains_array, double64_t, float32_t,
                    int32_t, int64_t, make_array_type, object_t, str_t, tuple_t, user_class)


DEFAULT_MAX_SPECIALIZATIONS = 64
DEBUG = False
P = ParamSpec('P')
R = TypeVar('R')
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()


class RuntimeState:
    def __init__(self, *, max_specializations=None, max_modules=None, cache_dir=None, cache_max_bytes=None):
        if cache_max_bytes is not None and (type(cache_max_bytes) is not int or cache_max_bytes < 1):
            raise ValueError('cache_max_bytes must be a positive integer or None')
        if (max_specializations is not None and
                (not isinstance(max_specializations, int) or max_specializations < 1)):
            raise ValueError('max_specializations must be a positive integer or None')
        if max_modules is not None and (not isinstance(max_modules, int) or max_modules < 1):
            raise ValueError('max_modules must be a positive integer or None')
        self.cache_lock = threading.RLock()
        self.compile_lock = self.cache_lock
        self.engine_lock = threading.RLock()
        self.compilation_unit_ids = itertools.count(1)
        self.symbol_counts = {}
        self.function_cache = {}
        self.function_signatures = {}
        self.compilation_states = {}
        self.waiting_for = {}
        self.specialization_generations = {}
        self.retained_modules = []
        self.runtime_counters = {
            'compile_hits': 0, 'compile_misses': 0, 'compile_failures': 0,
            'failure_cache_hits': 0, 'compile_waits': 0,
        }
        self.specialization_metrics = {}
        self.specialization_ir = {}
        self.failure_cache = {}
        self.failure_details = {}
        self.max_specializations = max_specializations
        self.max_modules = max_modules
        self.closed = False
        self.active_calls = 0
        self.registered_functions = []
        self.target_machine = llvm.Target.from_default_triple().create_target_machine()
        self.engine = llvm.create_mcjit_compiler(llvm.parse_assembly(''), self.target_machine)
        if cache_dir is None:
            cache_dir = os.environ.get('PYJITING_CACHE_DIR')
        self.disk_cache = DiskCache(cache_dir, self.engine, cache_max_bytes) if cache_dir else None

    def ensure_open(self):
        if self.closed:
            raise RuntimeClosedError('JIT runtime is closed')


default_runtime = RuntimeState()
function_cache = default_runtime.function_cache
function_signatures = default_runtime.function_signatures
cache_lock = default_runtime.cache_lock
compile_lock = cache_lock
engine_lock = default_runtime.engine_lock
compilation_unit_ids = default_runtime.compilation_unit_ids
compilation_states = default_runtime.compilation_states
specialization_generations = default_runtime.specialization_generations
retained_modules = default_runtime.retained_modules
runtime_counters = default_runtime.runtime_counters
specialization_metrics = default_runtime.specialization_metrics
specialization_ir = default_runtime.specialization_ir
target_machine = default_runtime.target_machine
engine = default_runtime.engine


def debug(*values):
    if DEBUG: print(*values)


def validate_specialization_limit(value):
    if value is not None and (not isinstance(value, int) or value < 1):
        raise ValueError('max_specializations must be a positive integer or None')


def reg(fn: Callable[P, R]) -> Callable[P, R]:
    return register(fn)


class _UnsupportedType(TypeError):
    pass


_ARRAY_ELEMENTS = {np.dtype(name): element for name, element in (
    ('int32', int32_t), ('int64', int64_t), ('float32', float32_t), ('float64', double64_t),
    ('bool', bool_t), ('int8', int64_t), ('int16', int64_t), ('uint8', int64_t),
    ('uint16', int64_t), ('uint32', int64_t), ('uint64', int64_t))}


def arg_pytype(arg, annotation=None):
    if annotation == object_t:
        return object_t
    if isinstance(annotation, InstanceType):
        if not isinstance(arg, annotation.cls):
            raise _UnsupportedType(f'expected {annotation.cls.__name__}, got {type(arg).__name__}')
        return annotation
    if isinstance(arg, tuple):
        if annotation == tuple_t or type(arg) is not tuple:
            return tuple_t
        try:
            elements = [arg_pytype(element) for element in arg]
        except _UnsupportedType:
            return tuple_t
        if any(contains_array(element) for element in elements):
            return tuple_t
        return TupleType(elements)
    if isinstance(arg, np.ndarray):
        dtype = arg.dtype
        if type(arg) is not np.ndarray or dtype not in _ARRAY_ELEMENTS:
            return object_t
        narrow = dtype.kind in 'bu' or dtype.kind == 'i' and dtype.itemsize < 4
        return make_array_type(_ARRAY_ELEMENTS[dtype], ndim=arg.ndim,
                               storage=dtype.str[1:] if narrow else None)
    if isinstance(arg, np.generic) and type(arg) not in (np.int32, np.int64, np.float32, np.float64, np.bool_):
        return object_t
    # Preserve overridden methods, equality and enum identity across the ABI.
    if user_class(type(arg)) and isinstance(arg, (int, float, str)):
        return InstanceType(type(arg))
    if isinstance(arg, (bool, np.bool_)): return bool_t
    if isinstance(arg, np.int32): return int32_t
    if isinstance(arg, np.int64): return int64_t
    if isinstance(arg, np.float32): return float32_t
    if isinstance(arg, np.floating) or isinstance(arg, float): return double64_t
    if isinstance(arg, int) and -sys.maxsize - 1 <= arg <= sys.maxsize: return int64_t
    if isinstance(arg, str): return str_t
    for kind, core_type in BOXED_TYPES.items():
        if isinstance(arg, kind):
            return core_type
    if user_class(type(arg)): return InstanceType(type(arg))
    if callable(arg) or isinstance(arg, (Iterator, Mapping, MappingView)): return object_t
    raise _UnsupportedType(f'Unsupported type: {type(arg).__name__}')


def typeinfer(tree, arg_types, registry=None, jit_resolver=None, reg_resolver=None):
    return TypeInferencer(arg_types, registry or signatures(), jit_resolver, reg_resolver).visit(tree)


def _slot_candidates(tree):
    # Arbitrary descriptors and calls can mutate a field between reads. Only
    # specialize pure expressions on a single receiver with ordinary slots.
    if tree.python_features or len(tree.args) != 1 or len(tree.definition.body) != 1:
        return ()
    statement = tree.definition.body[0]
    if not isinstance(statement, py_ast.Return):
        return ()
    names = set()
    for node in py_ast.walk(statement):
        if isinstance(node, py_ast.Attribute):
            if not isinstance(node.value, py_ast.Name) or node.value.id != tree.args[0].id:
                return ()
            names.add(node.attr)
        elif not isinstance(node, (py_ast.Return, py_ast.BinOp, py_ast.operator, py_ast.Name,
                                   py_ast.Load, py_ast.Constant)):
            return ()
    return tuple(sorted(names))


def _guard_slots(value, ty, names):
    cls = type(value)
    if cls.__getattribute__ is not object.__getattribute__:
        return ty
    fields = []
    for name in names:
        descriptor = inspect.getattr_static(cls, name, None)
        if not isinstance(descriptor, MemberDescriptorType):
            return ty
        hint = vars(descriptor.__objclass__).get('__annotations__', {}).get(name)
        try:
            item = descriptor.__get__(value, cls)
        except AttributeError:
            return ty
        kind = type(item)
        if kind not in (int, float, bool, str) or hint not in (kind, kind.__name__):
            return ty
        if kind is int and not -sys.maxsize - 1 <= item <= sys.maxsize:
            return ty
        fields.append((name, arg_pytype(item)))
    return InstanceType(ty.cls, tuple(fields))


def _prepare_call(tree, args):
    types = [tuple_t if i in tree.numeric_lists and type(value) is tuple
             else arg_pytype(value, parameter.annotation)
             for i, (value, parameter) in enumerate(zip(args, tree.args))]
    for index in tree.scalar_returns:
        if isinstance(args[index], np.generic):
            types[index] = object_t
    if tree.slot_candidates and isinstance(types[0], InstanceType):
        types[0] = _guard_slots(args[0], types[0], tree.slot_candidates)
    packed, native = pack_numeric_lists(tree.numeric_lists, args, types)
    if native is not types:
        try:
            return compile_specialization(tree, native), packed, native
        except (InferError, CodegenError):
            # This is a speculative optimization. Typing can still require
            # object semantics, e.g. a list element compared with None.
            pass
    return compile_specialization(tree, types), args, types


def _fingerprint_value(value):
    """Serialize Core AST fields without depending on CPython's ``ast.dump``."""
    if isinstance(value, py_ast.AST):
        fields = getattr(value, '_fields', ())
        serialized_fields = ','.join(
            f'{name}={_fingerprint_value(getattr(value, name, None))}'
            for name in fields)
        return f'{type(value).__module__}.{type(value).__qualname__}({serialized_fields})'
    if isinstance(value, list):
        return '[' + ','.join(_fingerprint_value(item) for item in value) + ']'
    if isinstance(value, tuple):
        return '(' + ','.join(_fingerprint_value(item) for item in value) + ')'
    return f'{type(value).__module__}.{type(value).__qualname__}:{value!r}'


def ensure_compilation_unit(tree):
    """Assign a process-unique identity to one decorated/parsed function tree."""
    unit_id = getattr(tree, 'compilation_unit_id', None)
    if unit_id is not None:
        return unit_id
    state = getattr(tree, 'runtime_state', default_runtime)
    state.ensure_open()
    with state.compile_lock:
        unit_id = getattr(tree, 'compilation_unit_id', None)
        if unit_id is None:
            unit_id = next(state.compilation_unit_ids)
            tree.compilation_unit_id = unit_id
            fingerprint_source = _fingerprint_value(tree)
            tree.semantic_fingerprint = hashlib.sha256(fingerprint_source.encode()).hexdigest()
            base_symbol = getattr(tree, 'symbol', tree.fname)
            stem = f'{base_symbol}_{tree.semantic_fingerprint[:12]}'
            ordinal = unit_id
            if state.disk_cache:
                # Stable across processes even when unrelated functions are
                # decorated in a different order. Keep local duplicates unique.
                ordinal = state.symbol_counts.get(stem, 0) + 1
                state.symbol_counts[stem] = ordinal
            tree.symbol = f'{stem}_u{ordinal:x}'
    return unit_id


def specialization_key(tree, arg_types):
    return ensure_compilation_unit(tree), tuple(arg_types)


def native_symbol(tree, arg_types):
    ensure_compilation_unit(tree)
    key = specialization_key(tree, arg_types)
    state = getattr(tree, 'runtime_state', default_runtime)
    with state.cache_lock:
        generation = state.specialization_generations.get(key, 0)
    return mangler(f'{tree.symbol}_g{generation}', arg_types)


def visible_binding(tree, name):
    cell = tree.closure_cells.get(name)
    if cell is not None:
        try:
            return cell.cell_contents
        except ValueError:
            return None
    return getattr(tree, 'namespace', {}).get(name)


def compile_specialization(tree, arg_types):
    state = getattr(tree, 'runtime_state', default_runtime)
    state.ensure_open()
    key = specialization_key(tree, arg_types)
    owner = threading.get_ident()
    with state.cache_lock:
        state.ensure_open()
        while key in state.compilation_states:
            compilation = state.compilation_states[key]
            # Follow pending dependencies only. A notified thread may not yet
            # have reacquired the lock to remove its wait edge.
            dependency = compilation
            while dependency is not None:
                other = dependency['owner']
                if other == owner:
                    raise InferError('mutual recursion is not supported by the current MCJIT backend', tree)
                dependency = state.compilation_states.get(state.waiting_for.get(other))
            state.runtime_counters['compile_waits'] += 1
            state.waiting_for[owner] = key
            try:
                compilation['condition'].wait()
            finally:
                del state.waiting_for[owner]
            state.ensure_open()
            if key in state.function_cache:
                state.runtime_counters['compile_hits'] += 1
                return state.function_cache[key]
        if key in state.function_cache:
            state.runtime_counters['compile_hits'] += 1
            return state.function_cache[key]
        if key in state.failure_cache:
            state.runtime_counters['failure_cache_hits'] += 1
            error_type, error_args = state.failure_cache[key]
            raise error_type(*error_args)
        maximum = getattr(tree, 'max_specializations', DEFAULT_MAX_SPECIALIZATIONS)
        existing = sum(1 for cached_key in state.function_cache if cached_key[0] == key[0])
        pending = sum(1 for pending_key in state.compilation_states if pending_key[0] == key[0])
        if maximum is not None and existing + pending >= maximum:
            raise SpecializationLimitError(
                f'{tree.fname} reached its specialization limit ({maximum})', tree)
        reserved = len(state.function_cache) + len(state.compilation_states)
        if state.max_specializations is not None and reserved >= state.max_specializations:
            raise RuntimeResourceError(
                f'JIT runtime reached its specialization limit ({state.max_specializations})')
        reserved_modules = len(state.retained_modules) + len(state.compilation_states)
        if state.max_modules is not None and reserved_modules >= state.max_modules:
            raise RuntimeResourceError(f'JIT runtime reached its module limit ({state.max_modules})')
        state.runtime_counters['compile_misses'] += 1
        condition = threading.Condition(state.cache_lock)
        state.compilation_states[key] = {'owner': owner, 'condition': condition}

    started_ns = perf_counter_ns()
    try:
        specialized = copy.deepcopy(tree)
        with state.cache_lock:
            generation = state.specialization_generations.get(key, 0)
        specialized.symbol = f'{tree.symbol}_g{generation}'
        symbol = mangler(specialized.symbol, arg_types)

        def resolve_jit(name, call_arg_types):
            candidate = visible_binding(tree, name)
            callee_tree = getattr(candidate, '__pyjiting_tree__', None)
            if callee_tree is None: return None, None
            if getattr(callee_tree, 'runtime_state', default_runtime) is not state:
                raise ContextMismatchError('JIT functions from different runtime contexts cannot call each other', tree)
            if (callee_tree.python_features or callee_tree.mode == 'python' or
                    getattr(callee_tree, 'direct_positional_count', None) != len(call_arg_types)):
                return None, candidate
            compile_specialization(callee_tree, call_arg_types)
            callee_key = specialization_key(callee_tree, call_arg_types)
            with state.cache_lock:
                return state.function_signatures[callee_key], native_symbol(callee_tree, call_arg_types)

        def resolve_reg(name):
            candidate = visible_binding(tree, name)
            identifier = registration_id(candidate) if candidate is not None else None
            registered = get_registered(identifier if identifier is not None else name)
            if registered is None:
                return None, None
            if getattr(registered[0], '__pyjiting_context__', state) is not state:
                raise ContextMismatchError('callbacks from different runtime contexts cannot be linked', tree)
            return registered[1], registration_id(registered[0])

        function_type = typeinfer(specialized, arg_types, jit_resolver=resolve_jit,
                                  reg_resolver=resolve_reg)
        module = ir.Module(name=f'pyjiting.{symbol}')
        module.triple = llvm.get_default_triple()
        generator = LLVMCodeGen(module, function_type.return_type, arg_types)
        llfunc = generator.visit(specialized)
        unoptimized_ir = str(module)
        with state.engine_lock:
            binding_module = llvm.parse_assembly(unoptimized_ir)
            binding_module.verify()
            setattr(binding_module, 'python_roots', getattr(module, 'python_roots', ()))
            cache = state.disk_cache
            status = 'disabled'
            path = optimized_ir = cached = None
            if cache:
                path, optimized_ir, cached = cache.lookup(unoptimized_ir, binding_module)
                status = 'process-local' if path is None else 'miss'
            if cached is None:
                pto = llvm.create_pipeline_tuning_options(speed_level=3)
                pto.loop_vectorization = True
                pass_builder = llvm.create_pass_builder(state.target_machine, pto)
                pass_builder.getModulePassManager().run(binding_module, pass_builder)
                optimized_ir = str(binding_module)
            setattr(binding_module, 'cache_path', path)
            setattr(binding_module, 'cached_object', cached)
            state.engine.add_module(binding_module)
            state.engine.finalize_object()
            wrapper = wrap_module(arg_types, llfunc, state.engine, function_type.return_type)
            # Only a pure numeric trial can be discarded on overflow. No
            # callbacks, external calls, or user-owned writable array storage.
            wrapper.retry_overflow = (
                generator.checked and not generator.python_operations
                and 'inttoptr' not in unoptimized_ir
                and all(not f.is_declaration or f.name.startswith('llvm.') for f in module.functions)
                and all(ty in (int64_t, bool_t, double64_t)
                        or getattr(ty, 'ndim', 1) is None for ty in arg_types))
            if cache and path is not None:
                data = getattr(binding_module, 'compiled_object', None)
                if getattr(binding_module, 'cache_hit', False):
                    status = 'hit'
                elif not data or not cache.store(path, optimized_ir, data):
                    status = 'write-failed'
                setattr(binding_module, 'cached_object', None)
                setattr(binding_module, 'compiled_object', None)
        with state.cache_lock:
            state.retained_modules.append(binding_module)
            state.function_signatures[key] = function_type
            state.function_cache[key] = wrapper
            state.specialization_ir[key] = (unoptimized_ir, optimized_ir)
            state.specialization_metrics[key] = {
                'argument_types': tuple(map(str, arg_types)),
                'return_type': str(function_type.return_type),
                'native_symbol': symbol,
                'disk_cache': status,
                'python_operations': tuple(sorted(generator.python_operations)),
                'compile_time_ns': perf_counter_ns() - started_ns,
                'compile_count': 1,
                'execution_time_ns': 0,
                'vectorized': any(f'<{width} x ' in (optimized_ir or "") for width in (2, 4, 8, 16, 32, 64)),
                'generation': generation,
                'calls': 0,
            }
            compilation = state.compilation_states.pop(key)
            compilation['condition'].notify_all()
            debug(module)
            return wrapper
    except BaseException as error:
        with state.cache_lock:
            state.runtime_counters['compile_failures'] += 1
            state.specialization_generations[key] = state.specialization_generations.get(key, 0) + 1
            if key not in state.function_cache:
                state.function_signatures.pop(key, None)
            if isinstance(error, CompileError) and not isinstance(error, SpecializationLimitError):
                state.failure_cache[key] = (type(error), error.args)
                state.failure_details[key] = {
                    'function': tree.fname,
                    'argument_types': tuple(map(str, arg_types)),
                    'stage': ('codegen' if isinstance(error, CodegenError) else
                              'inference' if isinstance(error, InferError) else 'frontend'),
                    'error_type': type(error).__name__,
                    'message': str(error),
                    'timestamp_ns': time_ns(),
                }
            compilation = state.compilation_states.pop(key, None)
            if compilation is not None:
                compilation['condition'].notify_all()
        raise


def fallback_reason(error):
    if isinstance(error, CodegenError): return 'codegen'
    if isinstance(error, InferError): return 'inference'
    return 'frontend'


def validate_mode(mode):
    if mode not in ('native', 'python'):
        raise ValueError("mode must be 'native' or 'python'")


def validate_fallback_warning(value):
    if value not in ('once', 'always', 'ignore'):
        raise ValueError("fallback_warning must be 'once', 'always', or 'ignore'")


def emit_fallback_warning(policy, warned, function, error, *, stacklevel):
    if policy != 'ignore' and (policy == 'always' or not warned):
        warnings.warn(
            FallbackWarning(function, fallback_reason(error), error), stacklevel=stacklevel)
    return warned or policy != 'ignore'


def _protect_context(state, function):
    if state is default_runtime:
        return function

    @functools.wraps(function)
    def protected(*args, **kwargs):
        with state.cache_lock:
            state.ensure_open()
            state.active_calls += 1
        try:
            return function(*args, **kwargs)
        finally:
            with state.cache_lock:
                state.active_calls -= 1
    return protected


def _wrapper_for_tree(tree, fn, fallback=False, max_specializations=DEFAULT_MAX_SPECIALIZATIONS,
                      fallback_warning='once'):
    validate_specialization_limit(max_specializations)
    validate_fallback_warning(fallback_warning)
    if tree.mode == 'python' and not fallback:
        fallback, fallback_warning = True, 'ignore'
    tree.max_specializations = max_specializations
    ensure_compilation_unit(tree)
    warned = False
    state = tree.runtime_state
    signature = inspect.signature(fn)
    python_features = tree.python_features
    tree.python_calls = 0
    tree.fallback_calls = 0
    tree.last_fallback = None
    tree.last_unsupported = None
    tree.numeric_lists = numeric_list_candidates(tree)
    tree.slot_candidates = _slot_candidates(tree)
    tree.scalar_returns = ()
    last_scalar = None
    if not python_features:
        returned = {n.value.id for n in py_ast.walk(tree.definition)
                    if isinstance(n, py_ast.Return) and isinstance(n.value, py_ast.Name)}
        tree.scalar_returns = tuple(i for i, arg in enumerate(tree.args)
                                    if arg.id in returned and arg.annotation is None)

    def warn_fallback(error):
        nonlocal warned
        tree.last_fallback = f'{type(error).__name__}: {error}'
        warned = emit_fallback_warning(
            fallback_warning, warned, tree.fname, error, stacklevel=3)

    if not python_features and not fallback:
        for parameter, declared in zip(signature.parameters.values(), tree.args):
            if parameter.default is not inspect.Parameter.empty:
                try:
                    arg_pytype(parameter.default, declared.annotation)
                except TypeError as error:
                    raise CompileError(
                        f'unsupported default value for parameter {parameter.name!r}: {error}') from error

    def normalize_args(args, kwargs):
        if not kwargs and len(args) == tree.direct_positional_count:
            return args
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            if (not kwargs and tree.direct_positional_count is not None
                    and all(p.default is inspect.Parameter.empty for p in signature.parameters.values())):
                raise TypeError(
                    f'{tree.fname}() takes {len(tree.args)} positional arguments but {len(args)} were given') from None
            raise
        bound.apply_defaults()
        return tuple(bound.arguments[name] for name in signature.parameters)

    def wrapper(*args, **kwargs):
        nonlocal last_scalar
        state.ensure_open()
        if python_features:
            frontend_error = getattr(tree, 'frontend_error', None)
            if frontend_error:
                warn_fallback(frontend_error)
            with state.cache_lock:
                if frontend_error:
                    tree.fallback_calls += 1
                else:
                    tree.python_calls += 1
            return fn(*args, **kwargs)
        normalized = normalize_args(args, kwargs)
        # A one-entry cache avoids repeating type inference and guard setup
        # for ordinary scalar calls. Keep the dispatcher cache authoritative.
        scalar = all(type(arg) is float or type(arg) is bool or
                     type(arg) is int and -sys.maxsize - 1 <= arg <= sys.maxsize
                     for arg in normalized)
        kinds = tuple(map(type, normalized)) if scalar else None
        cached = last_scalar
        compiled = key = None
        if cached is not None and kinds == cached[0]:
            key = cached[1]
            with state.cache_lock:
                compiled = state.function_cache.get(key)
                if compiled is not None:
                    state.runtime_counters['compile_hits'] += 1
        try:
            try:
                if compiled is None:
                    compiled, normalized, arg_types = _prepare_call(tree, normalized)
                    key = specialization_key(tree, arg_types)
                    if scalar:
                        last_scalar = (kinds, key)
            except _UnsupportedType as error:
                tree.last_unsupported = str(error)
                if not fallback:
                    raise
                raise InferError(str(error)) from error
        except CompileError as error:
            if isinstance(error, (SpecializationLimitError, ContextMismatchError)):
                raise
            if not fallback:
                raise
            warn_fallback(error)
            with state.cache_lock:
                tree.fallback_calls += 1
        if compiled is None:
            return fn(*args, **kwargs)
        started = perf_counter_ns()
        try:
            result = compiled(*normalized)
        except NativeOverflow as error:
            if not getattr(compiled, 'retry_overflow', False):
                raise
            with state.cache_lock:
                tree.last_fallback = str(error)
                tree.fallback_calls += 1
        else:
            elapsed = perf_counter_ns() - started
            with state.cache_lock:
                if state.function_cache.get(key) is compiled:
                    metrics = state.specialization_metrics[key]
                    metrics['calls'] += 1
                    metrics['execution_time_ns'] += elapsed
            return result
        return fn(*args, **kwargs)

    functools.update_wrapper(wrapper, fn)
    wrapper.__signature__ = signature
    if inspect.iscoroutinefunction(fn):
        inspect.markcoroutinefunction(wrapper)
    wrapper.__pyjiting_tree__ = tree

    def specialize(*args, **kwargs):
        state.ensure_open()
        if python_features:
            raise CompileError(f'{tree.fname} uses the CPython backend and has no LLVM specialization')
        normalized = normalize_args(args, kwargs)
        _, _, arg_types = _prepare_call(tree, normalized)
        key = specialization_key(tree, arg_types)
        with state.cache_lock:
            return MappingProxyType(dict(state.specialization_metrics[key]))

    wrapper.specialize = specialize
    wrapper.warmup = specialize
    wrapper.__pyjiting_normalize_args__ = normalize_args
    return _protect_context(state, wrapper)


def _jit_with_state(state, fn: Any = None, *, mode: str = 'native', fallback: bool | None = None,
                    max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS,
                    fallback_warning: str = 'once') -> Any:
    state.ensure_open()
    validate_specialization_limit(max_specializations)
    validate_fallback_warning(fallback_warning)
    validate_mode(mode)
    if fn is None:
        return lambda decorated: _jit_with_state(
            state, decorated, mode=mode, fallback=fallback, max_specializations=max_specializations,
            fallback_warning=fallback_warning)
    if isinstance(fn, str):
        return _jit_from_source_with_state(state, fn, mode=mode, max_specializations=max_specializations,
                                           fallback=bool(fallback), fallback_warning=fallback_warning)
    automatic = fallback is None
    if automatic:
        fallback, fallback_warning = True, 'ignore'
    try:
        if automatic and hasattr(fn, '__wrapped__'):
            raise CompileError('preserving the existing function wrapper')
        tree = ASTVisitor(mode, guarded=automatic)(fn)
        tree.guarded = automatic and mode == 'native'
    except CompileError as error:
        if not fallback and mode == 'native':
            raise
        from .ast import Fun
        fallback_error = error
        tree = Fun(fn.__name__, [], [])
        tree.runtime_state = state
        tree.mode = mode
        tree.python_features = ('frontend fallback',)
        tree.python_calls = tree.fallback_calls = 0
        setattr(tree, 'last_fallback', f'{type(error).__name__}: {error}')
        ensure_compilation_unit(tree)
        warned = False

        @functools.wraps(fn)
        def fallback_wrapper(*args, **kwargs):
            nonlocal warned
            state.ensure_open()
            warned = emit_fallback_warning(
                fallback_warning if fallback else 'ignore', warned, fn.__qualname__, fallback_error, stacklevel=2)
            with state.cache_lock:
                tree.fallback_calls += 1
            return fn(*args, **kwargs)

        if inspect.iscoroutinefunction(fn):
            inspect.markcoroutinefunction(fallback_wrapper)
        setattr(fallback_wrapper, '__pyjiting_tree__', tree)
        return _protect_context(state, fallback_wrapper)
    identity = '\0'.join((fn.__module__ or '', fn.__qualname__, fn.__code__.co_filename,
                          str(fn.__code__.co_firstlineno))).encode()
    tree.symbol = 'jit_' + hashlib.sha256(identity).hexdigest()[:16]
    tree.namespace = fn.__globals__
    tree.runtime_state = state
    return _wrapper_for_tree(tree, fn, fallback, max_specializations, fallback_warning)


@overload
def jit(fn: Callable[P, R], *, mode: str = 'native', fallback: bool | None = None,
        max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS,
        fallback_warning: str = 'once') -> Callable[P, R]: ...


@overload
def jit(fn: None = None, *, mode: str = 'native', fallback: bool | None = None,
        max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS, fallback_warning: str = 'once'
        ) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


@overload
def jit(fn: str, *, mode: str = 'native', fallback: bool | None = None,
        max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS,
        fallback_warning: str = 'once') -> Any: ...


def jit(fn: Any = None, *, mode: str = 'native', fallback: bool | None = None,
        max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS,
        fallback_warning: str = 'once') -> Any:
    return _jit_with_state(default_runtime, fn, mode=mode, fallback=fallback,
                           max_specializations=max_specializations, fallback_warning=fallback_warning)


def _jit_from_source_with_state(state, source, *, namespace=None, mode='native',
                                max_specializations=DEFAULT_MAX_SPECIALIZATIONS,
                                fallback=False, fallback_warning='once'):
    state.ensure_open()
    validate_specialization_limit(max_specializations)
    validate_mode(mode)
    validate_fallback_warning(fallback_warning)
    visitor = ASTVisitor(mode, allow_fallback=fallback)
    tree = visitor(source, namespace=namespace)
    tree.symbol = f'jit_source_{hashlib.sha256(source.encode()).hexdigest()[:16]}'
    tree.namespace = visitor._namespace
    tree.runtime_state = state
    # Use Python to evaluate defaults once and create the real source signature.
    # The public entry point owns decoration and annotations are read by the parser.
    definition = copy.copy(tree.definition)
    definition.decorator_list = []
    imports = py_ast.Module(body=tree.source_imports, type_ignores=[])
    if imports.body:
        exec(compile(imports, '<jit source>', 'exec', dont_inherit=True), tree.namespace)
    locals_ = {}
    module = py_ast.Module(body=[definition], type_ignores=[])
    executable = compile(module, '<jit source>', 'exec', flags=__future__.annotations.compiler_flag,
                         dont_inherit=True)
    exec(executable, tree.namespace, locals_)
    fn = locals_[tree.fname]
    wrapper = _wrapper_for_tree(tree, fn, fallback, max_specializations, fallback_warning)
    tree.namespace.setdefault(tree.fname, wrapper)
    return wrapper


def jit_from_source(source, *, namespace=None, mode='native', fallback=False, fallback_warning='once',
                    max_specializations=DEFAULT_MAX_SPECIALIZATIONS):
    return _jit_from_source_with_state(
        default_runtime, source, namespace=namespace, mode=mode, fallback=fallback,
        fallback_warning=fallback_warning, max_specializations=max_specializations)


setattr(jit, 'from_source', jit_from_source)


def runtime_stats(function=None):
    tree = getattr(function, '__pyjiting_tree__', None) if function is not None else None
    if function is not None and tree is None:
        raise TypeError('runtime_stats expects a @jit function or None')
    state = getattr(tree, 'runtime_state', default_runtime)
    with state.compile_lock:
        if function is None:
            keys = list(state.function_cache)
        else:
            unit_id = ensure_compilation_unit(tree)
            keys = [key for key in state.function_cache if key[0] == unit_id]
        units = {key[0] for key in keys}
        if tree is not None:
            backend = 'cpython' if tree.python_features else 'llvm'
            if tree.fallback_calls:
                backend = 'mixed' if keys else 'cpython'
            return {
                'specializations': len(keys),
                'compilation_units': len(units),
                'compile_time_ns': sum(state.specialization_metrics[key]['compile_time_ns'] for key in keys),
                'calls': tree.python_calls + tree.fallback_calls + sum(state.specialization_metrics[key]['calls'] for key in keys),
                'fallback_calls': tree.fallback_calls,
                'last_fallback': tree.last_fallback,
                'last_unsupported': getattr(tree, 'last_unsupported', None),
                'backend': backend,
                'mode': tree.mode,
                'python_features': tree.python_features,
                'signatures': tuple(MappingProxyType(dict(state.specialization_metrics[key])) for key in keys),
                'failures': tuple(
                    MappingProxyType(dict(details))
                    for key, details in state.failure_details.items()
                    if key[0] == unit_id
                ),
            }
        return {
            'specializations': len(state.function_cache),
            'compilation_units': len(units),
            'retained_modules': len(state.retained_modules),
            'closed': state.closed,
            'registered_callbacks': callback_count(),
            'registered_callback_calls': registered_callback_stats(),
            'string_literals': literal_count(),
            'string_callbacks': callback_stats(),
            'recent_failures': tuple(
                MappingProxyType(dict(details))
                for details in state.failure_details.values()
            ),
            **state.runtime_counters,
        }


def clear_cache(function=None):
    """Forget cached dispatch entries without claiming to free MCJIT code memory."""
    tree = getattr(function, '__pyjiting_tree__', None) if function is not None else None
    if function is not None and tree is None:
        raise TypeError('clear_cache expects a @jit function or None')
    state = getattr(tree, 'runtime_state', default_runtime)
    state.ensure_open()
    with state.compile_lock:
        if function is None:
            targets = list(state.function_cache.keys() | state.failure_cache.keys())
        else:
            unit_id = ensure_compilation_unit(tree)
            targets = [
                key for key in state.function_cache.keys() | state.failure_cache.keys()
                if key[0] == unit_id
            ]
        for key in targets:
            state.function_cache.pop(key, None)
            state.function_signatures.pop(key, None)
            state.specialization_metrics.pop(key, None)
            state.specialization_ir.pop(key, None)
            state.failure_cache.pop(key, None)
            state.failure_details.pop(key, None)
            state.specialization_generations[key] = state.specialization_generations.get(key, 0) + 1
        return len(targets)


def explain(function):
    """Describe lowering decisions without compiling or executing the function."""
    if function is None:
        raise TypeError('explain expects a @jit function')
    stats = runtime_stats(function)
    reasons = list(stats['python_features'])
    if stats['last_fallback']:
        reasons.append(stats['last_fallback'])
    elif stats['last_unsupported']:
        reasons.append(stats['last_unsupported'])
    for failure in stats['failures']:
        message = f"{failure['error_type']}: {failure['message']}"
        if message not in reasons:
            reasons.append(message)
    signatures = stats['signatures']
    calls = sum(entry['calls'] for entry in signatures)
    elapsed = sum(entry['execution_time_ns'] for entry in signatures)
    backend = stats['backend']
    if not signatures and backend == 'llvm':
        backend = 'failed' if reasons else 'pending'
    return {'mode': stats['mode'], 'backend': backend,
            'compile_time_ns': stats['compile_time_ns'],
            'average_execution_ns': elapsed // calls if calls else None,
            'vectorized': any(entry['vectorized'] for entry in signatures),
            'reasons': tuple(reasons), 'fallback_calls': stats['fallback_calls'],
            'python_operations': tuple(sorted({op for sig in signatures for op in sig['python_operations']})),
            'signatures': signatures}


def precompile(function, *samples):
    """Prepare positional signatures from argument tuples without calling user code."""
    if not hasattr(function, '__pyjiting_tree__') or not hasattr(function, 'specialize'):
        raise TypeError('precompile requires a specializable @jit function')
    if not all(isinstance(args, tuple) for args in samples):
        raise TypeError('each precompile sample must be an argument tuple')
    compiled = {}
    for args in samples:
        entry = function.specialize(*args)
        compiled[entry['native_symbol']] = entry
    return tuple(compiled.values())


def inspect_specializations(function):
    return runtime_stats(function)['signatures']


def get_llvm_ir(function, *sample_args, optimized=False, **sample_kwargs):
    tree = getattr(function, '__pyjiting_tree__', None)
    if tree is None:
        raise TypeError('get_llvm_ir expects a @jit function')
    if tree.python_features:
        raise CompileError(f'{tree.fname} uses the CPython backend and has no LLVM IR')
    _, _, arg_types = _prepare_call(tree, function.__pyjiting_normalize_args__(sample_args, sample_kwargs))
    key = specialization_key(tree, arg_types)
    state = getattr(tree, 'runtime_state', default_runtime)
    with state.cache_lock:
        return state.specialization_ir[key][1 if optimized else 0]


class JITContext:
    """Own an isolated MCJIT engine and its specialization resources."""

    def __init__(self, *, max_specializations=None, max_modules=None, cache_dir=None, cache_max_bytes=None):
        self._state = RuntimeState(
            max_specializations=max_specializations, max_modules=max_modules, cache_dir=cache_dir,
            cache_max_bytes=cache_max_bytes)

    def jit(self, fn=None, *, mode: str = 'native', fallback: bool | None = None,
            max_specializations: int | None = DEFAULT_MAX_SPECIALIZATIONS,
            fallback_warning: str = 'once'):
        return _jit_with_state(self._state, fn, mode=mode, fallback=fallback,
                               max_specializations=max_specializations,
                               fallback_warning=fallback_warning)

    def from_source(self, source, *, namespace=None, mode='native', fallback=False, fallback_warning='once',
                    max_specializations=DEFAULT_MAX_SPECIALIZATIONS):
        return _jit_from_source_with_state(
            self._state, source, namespace=namespace, mode=mode, fallback=fallback, fallback_warning=fallback_warning,
            max_specializations=max_specializations)

    def reg(self, fn):
        with self._state.cache_lock:
            self._state.ensure_open()
            if any(fn is existing for existing in self._state.registered_functions):
                return fn
            registered = register(fn, context=self._state)
            self._state.registered_functions.append(registered)
            return registered

    def stats(self):
        with self._state.cache_lock:
            return {
                'specializations': len(self._state.function_cache),
                'retained_modules': len(self._state.retained_modules),
                'closed': self._state.closed,
                'active_calls': self._state.active_calls,
                **self._state.runtime_counters,
            }

    def close(self):
        with self._state.cache_lock:
            if self._state.closed:
                return
            if self._state.compilation_states:
                raise RuntimeError('cannot close a JIT context while compilation is active')
            if self._state.active_calls:
                raise RuntimeError('cannot close a JIT context while calls are active')
            self._state.closed = True
            self._state.function_cache.clear()
            self._state.function_signatures.clear()
            self._state.specialization_metrics.clear()
            self._state.specialization_ir.clear()
            self._state.failure_cache.clear()
            self._state.failure_details.clear()
            for function in self._state.registered_functions:
                unregister(function)
            self._state.registered_functions.clear()
            # All active dispatches have drained. MCJIT owns its modules, so
            # dispose of the engine before dropping the Python callback roots.
            with self._state.engine_lock:
                self._state.engine.close()
                self._state.retained_modules.clear()
            self._state.specialization_generations.clear()
            self._state.symbol_counts.clear()
        return None

    def __enter__(self):
        self._state.ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def codegen(module, ast, specializer=None, return_type=None, args=None):
    """Compatibility entry point used by external callers."""
    if args is None: raise InferError('codegen requires concrete argument types')
    function_type = typeinfer(ast, args)
    return LLVMCodeGen(module, return_type or function_type.return_type, args).visit(ast)

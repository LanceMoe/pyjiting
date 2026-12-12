# pyright: reportOptionalMemberAccess=false, reportAttributeAccessIssue=false

import ast as py_ast
import ctypes
import sys
from typing import Any

from llvmlite import ir

from . import ast as core
from .errors import CodegenError
from .intrinsics import (MATH_INTRINSICS, STRING_INTRINSICS, STRING_PREDICATES,
                         STRING_TRANSFORMS)
from .object_runtime import callback_address as object_callback_address
from .ll_types import ERROR_INT_OVERFLOW, mangler, wrap_type
from .registry import get as get_registered, keep_callback, record_callback
from .types import (PYTHON_TYPES, InstanceType, TupleType, bool_t, double64_t, float32_t, int32_t, int64_t,
                    is_array, is_boxable, is_boxed, is_float, is_integer, is_string, is_tuple,
                    none_t, object_t, shape_t, str_t, tuple_t, void_t)
from .string_runtime import (StringPointer, allocation_address, callback_address,
                             literal_address, make_string, set_pending_exception,
                             to_python, validate_arrays)


ir_i1 = ir.IntType(1)
ir_i8 = ir.IntType(8)
ir_i32 = ir.IntType(32)
ir_i64 = ir.IntType(64)
ir_f32 = ir.FloatType()
ir_f64 = ir.DoubleType()
ir_void = ir.VoidType()
object_pointer = ir.PointerType(ir.global_context.get_identified_type('pyjiting.object'))

ERROR_NONE = 0
ERROR_DIVISION_BY_ZERO = 1
ERROR_RANGE_STEP_ZERO = 2
ERROR_ARRAY_DIMENSION_MISMATCH = 3
ERROR_INDEX_OUT_OF_BOUNDS = 4
ERROR_MATH_DOMAIN = 8
ERROR_MATH_RANGE = 9
ERROR_ARRAY_READONLY = 10

ARRAY_WRITEABLE = 1 << 0


def array_type(element):
    name = f'pyjiting.ndarray.{element}'
    struct = ir.global_context.get_identified_type(name)
    if not struct.elements:
        struct.set_body(ir.PointerType(ir_i8), ir_i64, ir.PointerType(ir_i64),
                        ir.PointerType(ir_i64), ir_i64, ir_i64, object_pointer)
    return ir.PointerType(struct)


def string_type():
    struct = ir.global_context.get_identified_type('pyjiting.string')
    if not struct.elements:
        struct.set_body(ir.PointerType(ir_i32), ir_i64)
    return ir.PointerType(struct)


TYPE_MAP = {
    int32_t: ir_i32, int64_t: ir_i64, bool_t: ir_i64, float32_t: ir_f32,
    double64_t: ir_f64, void_t: ir_void,
    str_t: string_type(),
}


def to_lltype(ty):
    if is_boxed(ty): return object_pointer
    if is_array(ty): return array_type(to_lltype(ty.b))
    if is_tuple(ty):
        fields = [to_lltype(element) for element in ty.elements]
        return ir.PointerType(ir.LiteralStructType([*fields, object_pointer]))
    try: return TYPE_MAP[ty]
    except KeyError as error: raise CodegenError(f'no LLVM type for {ty}') from error


def determined(ty): return ty is not None


class LLVMCodeGen:
    def __init__(self, module, return_type, args):
        self.module, self.return_type, self.args = module, return_type, args
        self.python_operations = set()
        self.function = self.builder = None
        self.locals, self.arrays, self.shapes = {}, {}, {}
        self.local_types = {}
        self.break_blocks, self.continue_blocks = [], []
        self.exit_block = self.return_slot = None
        self.error_ptr = None
        self.org_func_name = None
        self.counter = 0

    def new_block(self, prefix):
        self.counter += 1
        return self.function.append_basic_block(f'{prefix}_{self.counter}')

    def set_block(self, block): self.builder.position_at_end(block)
    def terminated(self): return self.builder.block.terminator is not None

    def alloca(self, ty, name):
        raise CodegenError(f'local {name} was not allocated during function setup')

    def start_function(self, name):
        arg_types = [to_lltype(ty) for ty in self.args] + [ir.PointerType(ir_i32)]
        self.function = ir.Function(self.module, ir.FunctionType(to_lltype(self.return_type), arg_types), name)
        entry = self.function.append_basic_block('entry')
        self.exit_block = self.function.append_basic_block('exit')
        self.builder = ir.IRBuilder(entry)

    def finish_function(self):
        if not self.terminated(): self.builder.branch(self.exit_block)
        self.set_block(self.exit_block)
        if self.return_type == void_t: self.builder.ret_void()
        else: self.builder.ret(self.builder.load(self.return_slot))

    def visit(self, node):
        if isinstance(node, list):
            result = None
            for item in node:
                if self.terminated(): break
                result = self.visit(item)
            return result
        method = getattr(self, f'visit_{type(node).__name__}', None)
        if method is None: raise CodegenError(f'no code generator for {type(node).__name__}', node)
        return method(node)

    def const(self, value, ty=None):
        ty = ty or (ir_i64 if isinstance(value, int) else ir_f64)
        return ir.Constant(ty, value)

    def cast(self, value, source, target):
        if source == target: return value
        target_ll = to_lltype(target)
        if target == object_t: return self._box(value, source)
        if isinstance(target, InstanceType):
            return self._object_call('require_type', object_pointer,
                                     [self._box(value, source), self._literal_object(target.cls)])
        if target == tuple_t and is_tuple(source): return self._box(value, source)
        if is_tuple(target) and source in (tuple_t, object_t):
            return self._unbox_tuple(value, target)
        if source == object_t:
            if is_boxed(target):
                kind = self._literal_object(PYTHON_TYPES[target])
                return self._object_call('require_type', object_pointer, [value, kind])
            if target == bool_t: return self.truthy(value, source, normalize=True)
            if target in (int32_t, int64_t):
                integer = self._object_call('unbox_int', ir_i64, [value])
                return self.cast(integer, int64_t, target)
            if target in (float32_t, double64_t):
                number = self._object_call('unbox_float', ir_f64, [value])
                return self.cast(number, double64_t, target)
            if target == str_t: return self._object_call('unbox_str', string_type(), [value])
        if source == bool_t:
            source = int64_t
            if source == target: return value
        if target == bool_t: return self.truthy(value, source, normalize=True)
        if is_integer(source) and is_integer(target):
            return self.builder.sext(value, target_ll) if value.type.width < target_ll.width else self.builder.trunc(value, target_ll)
        if is_integer(source) and is_float(target): return self.builder.sitofp(value, target_ll)
        if is_float(source) and is_float(target):
            return self.builder.fpext(value, target_ll) if source == float32_t else self.builder.fptrunc(value, target_ll)
        raise CodegenError(f'cannot cast {source} to {target}')

    def truthy(self, value, ty, normalize=False):
        if ty == bool_t or is_integer(ty): result = self.builder.icmp_signed('!=', value, ir.Constant(value.type, 0))
        elif is_float(ty): result = self.builder.fcmp_unordered('!=', value, ir.Constant(value.type, 0.0))
        elif is_string(ty):
            length = self.builder.load(self.builder.gep(value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
            result = self.builder.icmp_signed('!=', length, ir.Constant(ir_i64, 0))
        elif is_tuple(ty): result = ir.Constant(ir_i1, int(bool(ty.elements)))
        elif is_boxed(ty):
            truth = self._object_call('bool', ir_i64, [value])
            result = self.builder.icmp_signed('!=', truth, self.const(0))
        else: raise CodegenError(f'cannot use {ty} as a condition')
        return self.builder.zext(result, ir_i64) if normalize else result

    def guard_nonzero(self, value, ty, error_code):
        if is_float(ty):
            is_nonzero = self.builder.fcmp_unordered('!=', value, ir.Constant(value.type, 0.0))
        else:
            is_nonzero = self.builder.icmp_signed('!=', value, ir.Constant(value.type, 0))
        continue_block = self.new_block('nonzero')
        error_block = self.new_block('runtime_error')
        self.builder.cbranch(is_nonzero, continue_block, error_block)
        self.set_block(error_block)
        self.builder.store(ir.Constant(ir_i32, error_code), self.error_ptr)
        self.builder.branch(self.exit_block)
        self.set_block(continue_block)

    def guard(self, condition, error_code):
        continue_block = self.new_block('guard_pass')
        error_block = self.new_block('runtime_error')
        self.builder.cbranch(condition, continue_block, error_block)
        self.set_block(error_block)
        self.builder.store(ir.Constant(ir_i32, error_code), self.error_ptr)
        self.builder.branch(self.exit_block)
        self.set_block(continue_block)

    def propagate_error(self):
        clean_block = self.new_block('error_clear')
        error_block = self.new_block('error_propagate')
        is_clean = self.builder.icmp_signed('==', self.builder.load(self.error_ptr), ir.Constant(ir_i32, ERROR_NONE))
        self.builder.cbranch(is_clean, clean_block, error_block)
        self.set_block(error_block)
        self.builder.branch(self.exit_block)
        self.set_block(clean_block)

    def visit_Fun(self, node):
        self.checked = getattr(node, 'guarded', False) and not any(
            is_array(arg) and arg.ndim is not None for arg in self.args)
        self.org_func_name = node.fname
        self.python_scope = (getattr(node, 'namespace', {}), node.closure_cells)
        self.runtime_state = getattr(node, 'runtime_state', None)
        self.start_function(mangler(node.symbol, self.args))
        for arg in node.args:
            if not is_array(arg.type):
                self.local_types[arg.id] = arg.type

        def add_local(name, ty):
            previous = self.local_types.get(name)
            if (previous is not None and previous != ty
                    and (is_boxed(previous) or is_boxed(ty))
                    and is_boxable(previous) and is_boxable(ty)):
                ty = object_t
            self.local_types[name] = ty

        checked = set()
        for item in self.walk_nodes(node):
            if isinstance(item, core.Var) and getattr(item, 'check_bound', False):
                checked.add(item.id)
            if isinstance(item, core.Assign): add_local(item.ref, item.type)
            elif isinstance(item, core.UnpackAssign):
                for name, ty in zip(item.refs, item.ref_types): add_local(name, ty)
            elif isinstance(item, core.Loop): add_local(item.var.id, item.var.type)
            elif isinstance(item, core.ForEach): add_local(item.var.id, item.var.type)
        if self.return_type != void_t:
            self.return_slot = self.builder.alloca(to_lltype(self.return_type), name='retval')
        for name in checked:
            self.local_types[name] = object_t
        for name, ty in self.local_types.items():
            self.locals[name] = self.builder.alloca(to_lltype(ty), name=name)
            if name in checked:
                from .object_runtime import UNBOUND
                self.builder.store(self._literal_object(UNBOUND), self.locals[name])
        self.error_ptr = self.function.args[-1]
        self.error_ptr.name = 'error'
        if self.return_type != void_t:
            initial = (self._literal_object(None) if self.return_type in (object_t, none_t)
                       else ir.Constant(to_lltype(self.return_type), None))
            self.builder.store(initial, self.return_slot)
        for core_arg, ll_arg, ty in zip(node.args, self.function.args, self.args):
            ll_arg.name = core_arg.id
            if is_array(core_arg.type):
                self.locals[core_arg.id] = ll_arg
                zero = ir.Constant(ir_i32, 0)
                data = self.builder.gep(ll_arg, [zero, zero]); ndim = self.builder.gep(ll_arg, [zero, ir.Constant(ir_i32, 1)])
                shape = self.builder.gep(ll_arg, [zero, ir.Constant(ir_i32, 2)]); strides = self.builder.gep(ll_arg, [zero, ir.Constant(ir_i32, 3)])
                itemsize = self.builder.gep(ll_arg, [zero, ir.Constant(ir_i32, 4)]); flags = self.builder.gep(ll_arg, [zero, ir.Constant(ir_i32, 5)])
                self.arrays[core_arg.id] = {
                    'data': self.builder.load(data), 'ndim': self.builder.load(ndim),
                    'shape': self.builder.load(shape), 'strides': self.builder.load(strides),
                    'itemsize': self.builder.load(itemsize), 'flags': self.builder.load(flags),
                    'element': ty.b, 'storage': ty.storage,
                }
            else:
                value = self.cast(ll_arg, ty, core_arg.type)
                self._store_local(core_arg.id, value, core_arg.type)
        self.visit(node.body)
        self.finish_function()
        return self.function

    def walk_nodes(self, node):
        if isinstance(node, list):
            for item in node:
                yield from self.walk_nodes(item)
            return
        if not isinstance(node, py_ast.AST):
            return
        yield node
        if hasattr(node, 'batch_input'):
            yield from self.walk_nodes(node.batch_input)
            return
        for _, value in py_ast.iter_fields(node):
            if isinstance(value, (py_ast.AST, list)):
                yield from self.walk_nodes(value)

    def visit_LitInt(self, node): return ir.Constant(to_lltype(node.type), node.n)
    def visit_LitFloat(self, node): return ir.Constant(to_lltype(node.type), node.n)
    def visit_LitBool(self, node): return ir.Constant(ir_i64, int(node.n))
    def visit_LitStr(self, node):
        return self._literal_string(node.value)

    def _literal_string(self, value):
        return self.builder.inttoptr(ir.Constant(ir_i64, literal_address(value)), string_type())

    def _boxed_string(self, value):
        return self._literal_object(value)

    def visit_LitNone(self, node):
        return self._literal_object(None)

    def _literal_object(self, value):
        roots = getattr(self.module, 'python_roots', None)
        if roots is None:
            roots = self.module.python_roots = []
        roots.append(value)
        return self.builder.inttoptr(ir.Constant(ir_i64, id(value)), object_pointer)

    def visit_LitObject(self, node):
        return self._literal_object(node.value)

    def visit_LitList(self, node):
        return self._pack_positional(node.elements)

    def _pack_positional(self, elements):
        if 0 < len(elements) <= 32 and not any(isinstance(e, core.Starred) for e in elements):
            return self._object_call('list_literal', object_pointer,
                                     [self._boxed_value(e) for e in elements])
        result = self._object_call('list', object_pointer, [])
        for item in elements:
            if isinstance(item, core.Starred):
                self._object_call('extend', ir_void, [result, self._boxed_value(item.value)])
            else:
                self._object_call('append', ir_void, [result, self._boxed_value(item)])
        return result

    def visit_LitDict(self, node):
        result = None
        entries = iter(node.elements)
        entry = next(entries, None)
        while entry is not None:
            if isinstance(entry, core.Starred):
                if result is None:
                    result = self._object_call('dict', object_pointer, [])
                self._object_call('dict_unpack', ir_void, [result, self._boxed_value(entry.value)])
                entry = next(entries, None)
                continue
            # As with a Python display, evaluate the whole run before hashing its keys.
            pairs = self._object_call('list', object_pointer, [])
            while entry is not None and not isinstance(entry, core.Starred):
                key, value = (self._boxed_value(item) for item in entry.elements)
                pair = self._object_call('pair', object_pointer, [key, value])
                self._object_call('append', ir_void, [pairs, pair])
                entry = next(entries, None)
            group = self._object_call('dict', object_pointer, [pairs])
            if result is None:
                result = group
            else:
                self._object_call('dict_unpack', ir_void, [result, group])
        return result if result is not None else self._object_call('dict', object_pointer, [])

    def visit_LitSet(self, node):
        # Evaluate the initial run of expressions before hashing any of them.
        first_unpack = next((i for i, item in enumerate(node.elements) if isinstance(item, core.Starred)),
                            len(node.elements))
        args = [self._pack_positional(node.elements[:first_unpack])] if first_unpack else []
        result = self._object_call('set', object_pointer, args)
        for item in node.elements[first_unpack:]:
            if isinstance(item, core.Starred):
                self._object_call('set_update', ir_void, [result, self._boxed_value(item.value)])
            else:
                self._object_call('set_add', ir_void, [result, self._boxed_value(item)])
        return result
    def visit_LitTuple(self, node):
        if node.type == tuple_t:
            items = self._pack_positional(node.elements)
            return self._object_call('tuple', object_pointer, [items])
        pointer_type = to_lltype(node.type)
        pointer = self._allocate_structure(pointer_type)
        owner = self._tuple_owner(pointer, node.type)
        self.builder.store(ir.Constant(object_pointer, None), owner)
        for index, element in enumerate(node.elements):
            address = self.builder.gep(pointer, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, index)])
            self.builder.store(self.visit(element), address)
        return pointer

    def _tuple_owner(self, pointer, ty):
        return self.builder.gep(pointer, [self.const(0, ir_i32), self.const(len(ty.elements), ir_i32)])

    def _unbox_tuple(self, value, ty):
        size = len(ty.elements)
        self._object_call('check_tuple_size', ir_void, [value, self.const(size)])
        pointer = self._allocate_structure(to_lltype(ty))
        self.builder.store(value, self._tuple_owner(pointer, ty))
        for index, element in enumerate(ty.elements):
            item = self._object_call('tuple_item', object_pointer, [value, self.const(index)])
            address = self.builder.gep(pointer, [self.const(0, ir_i32), self.const(index, ir_i32)])
            self.builder.store(self.cast(item, object_t, element), address)
        return pointer

    def visit_BlockExpr(self, node):
        self.visit(node.body)
        return self.visit(node.result)

    def visit_Comprehension(self, node):
        if hasattr(node, 'batch_input'):
            return self._object_call('reduce_records', object_pointer,
                                     [self._literal_object(node.batch), self._boxed_value(node.batch_input)])
        loop = node.body[1]
        if isinstance(node.body[0].value, core.LitList):
            result = self._numeric_comprehension(loop)
            if result is not None:
                return result
        self.visit(node.body)
        return self.visit(node.result)

    def _numeric_comprehension(self, loop):
        """Write one scalar per iteration into a buffer and box the list once."""
        statement = loop.body[0]
        if not isinstance(statement, core.Expr) or not isinstance(statement.value, core.MethodCall):
            return None
        expression = statement.value.args[0]
        if expression.type not in (int32_t, int64_t, float32_t, double64_t):
            return None
        b = self.builder
        zero = self.const(0)
        if isinstance(loop, core.Loop):
            if core.integer_constant_value(loop.begin) != 0 or core.integer_constant_value(loop.step) != 1:
                return None
            end = self.cast(self.visit(loop.end), loop.end.type, int64_t)
            length = b.select(b.icmp_signed('>', end, zero), end, zero)
            metadata = None
        elif (isinstance(loop, core.ForEach) and is_array(loop.iterable.type) and not loop.row_iteration
              and isinstance(loop.iterable, core.Var) and loop.iterable.id in self.arrays):
            metadata = self.arrays[loop.iterable.id]
            self.guard(b.icmp_signed('==', metadata['ndim'], self.const(1)), ERROR_ARRAY_DIMENSION_MISMATCH)
            length = b.load(metadata['shape'])
        else:
            return None
        dtype = {int32_t: 'int32', int64_t: 'int64', float32_t: 'float32', double64_t: 'float64'}
        buffer = self._object_call('new_buffer', object_pointer,
                                   [length, self._literal_object(dtype[expression.type])])
        address = self._object_call('buffer_address', ir_i64, [buffer])
        data = b.inttoptr(address, ir.PointerType(to_lltype(expression.type)))
        entry = b.block
        test = self.new_block('list_fill')
        body = self.new_block('list_item')
        done = self.new_block('list_done')
        b.branch(test)
        self.set_block(test)
        index = b.phi(ir_i64)
        index.add_incoming(zero, entry)
        b.cbranch(b.icmp_signed('<', index, length), body, done)
        self.set_block(body)
        item = index
        if metadata is not None:
            offset = b.mul(index, b.load(metadata['strides']))
            item = self._array_load(metadata, self._array_element_address(metadata, offset))
        self._store_local(loop.var.id, item, loop.item_type)
        value = self.visit(expression)
        b.store(value, b.gep(data, [index]))
        index.add_incoming(b.add(index, self.const(1)), b.block)
        b.branch(test)
        self.set_block(done)
        return self._object_call('finish_buffer', object_pointer, [buffer, length])

    def visit_Global(self, node):
        return self._object_call('load_global', object_pointer,
                                 [self._literal_object(self.python_scope), self._boxed_string(node.name)])

    def visit_JoinedStr(self, node):
        if not node.parts:
            return self._literal_string('')
        if len(node.parts) == 1:
            return self.visit(node.parts[0])
        return self._object_call('join_strings', string_type(), [self.visit(part) for part in node.parts])

    def visit_FormattedValue(self, node):
        value = self._boxed_value(node.value)
        conversion = node.conversion
        # CPython 3.13 separated conversion from formatting. Its conversion runs
        # before evaluating a nested format spec; 3.12 does it afterwards.
        if conversion != -1 and sys.version_info >= (3, 13):
            value = self._object_call('format_convert', object_pointer, [value, self.const(conversion)])
            conversion = -1
        spec = self._literal_string('') if node.format_spec is None else self.visit(node.format_spec)
        return self._object_call('format_part', string_type(), [value, spec, self.const(conversion)])

    def _allocate_structure(self, pointer_type):
        null = ir.Constant(pointer_type, None)
        size = self.builder.ptrtoint(
            self.builder.gep(null, [ir.Constant(ir_i64, 1)]), ir_i64)
        allocator_type = ir.PointerType(ir.FunctionType(
            ir.PointerType(ir_i8), [ir_i64, ir.PointerType(ir_i32)]))
        allocator = self.builder.inttoptr(
            ir.Constant(ir_i64, allocation_address()), allocator_type)
        allocated = self.builder.call(allocator, [size, self.error_ptr])
        self.propagate_error()
        return self.builder.bitcast(allocated, pointer_type)

    def _string_character(self, value, raw_index):
        length = self.builder.load(self.builder.gep(
            value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
        negative = self.builder.icmp_signed('<', raw_index, ir.Constant(ir_i64, 0))
        index = self.builder.select(negative, self.builder.add(raw_index, length), raw_index)
        lower_ok = self.builder.icmp_signed('>=', index, ir.Constant(ir_i64, 0))
        upper_ok = self.builder.icmp_signed('<', index, length)
        self.guard(self.builder.and_(lower_ok, upper_ok), ERROR_INDEX_OUT_OF_BOUNDS)
        descriptor = self._allocate_structure(string_type())
        data = self.builder.load(self.builder.gep(
            value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 0)]))
        character = self.builder.gep(data, [index])
        self.builder.store(character, self.builder.gep(
            descriptor, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 0)]))
        self.builder.store(ir.Constant(ir_i64, 1), self.builder.gep(
            descriptor, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
        return descriptor
    def visit_Var(self, node):
        if node.id in self.arrays: return self.locals[node.id]
        value = self.builder.load(self.locals[node.id])
        if getattr(node, 'check_bound', False):
            value = self._object_call('require_bound', object_pointer, [value, self._literal_object(node.id)])
        return self.cast(value, self.local_types[node.id], node.type)

    def _store_local(self, name, value, source):
        self.builder.store(self.cast(value, source, self.local_types[name]), self.locals[name])

    def _index_address(self, value, indices):
        if not isinstance(value, core.Var) or value.id not in self.arrays: raise CodegenError('only parameter arrays can be indexed', value)
        metadata = self.arrays[value.id]
        dimension_matches = self.builder.icmp_signed('==', metadata['ndim'], ir.Constant(ir_i64, len(indices)))
        self.guard(dimension_matches, ERROR_ARRAY_DIMENSION_MISMATCH)
        offset = ir.Constant(ir_i64, 0)
        for dim, index in enumerate(indices):
            shape_ptr = self.builder.gep(metadata['shape'], [ir.Constant(ir_i64, dim)])
            size = self.builder.load(shape_ptr)
            raw_index = self.cast(self.visit(index), index.type, int64_t)
            negative = self.builder.icmp_signed('<', raw_index, ir.Constant(ir_i64, 0))
            normalized = self.builder.select(negative, self.builder.add(raw_index, size), raw_index)
            lower_ok = self.builder.icmp_signed('>=', normalized, ir.Constant(ir_i64, 0))
            upper_ok = self.builder.icmp_signed('<', normalized, size)
            self.guard(self.builder.and_(lower_ok, upper_ok), ERROR_INDEX_OUT_OF_BOUNDS)
            stride_ptr = self.builder.gep(metadata['strides'], [ir.Constant(ir_i64, dim)])
            stride = self.builder.load(stride_ptr)
            offset = self.builder.add(offset, self.builder.mul(normalized, stride))
        return self._array_element_address(metadata, offset), metadata['element']

    def _array_element_address(self, metadata, byte_offset):
        byte_address = self.builder.gep(metadata['data'], [byte_offset])
        storage = metadata['storage']
        element = ir.IntType(8 * int(storage[1:])) if storage else to_lltype(metadata['element'])
        return self.builder.bitcast(byte_address, ir.PointerType(element))

    def _array_load(self, metadata, address):
        value = self.builder.load(address, align=1)
        storage = metadata['storage']
        if not storage or storage == 'u8':
            return value
        if storage[0] == 'b':
            value = self.builder.icmp_unsigned('!=', value, ir.Constant(value.type, 0))
        extend = self.builder.sext if storage[0] == 'i' else self.builder.zext
        return extend(value, ir_i64)

    def _guard_array_writeable(self, value):
        if not isinstance(value, core.Var) or value.id not in self.arrays:
            raise CodegenError('only parameter arrays can be written', value)
        flags = self.arrays[value.id]['flags']
        writeable = self.builder.icmp_unsigned(
            '!=', self.builder.and_(flags, ir.Constant(ir_i64, ARRAY_WRITEABLE)),
            ir.Constant(ir_i64, 0))
        self.guard(writeable, ERROR_ARRAY_READONLY)

    def visit_Index(self, node):
        if is_boxed(node.value.type) or getattr(node, 'boxed', False):
            value, key = self._object_subscript(node)
            return self._object_call('getitem', object_pointer, [value, key])
        if is_tuple(node.value.type):
            value = self.visit(node.value)
            address = self.builder.gep(value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, node.tuple_index)])
            return self.builder.load(address)
        if is_string(node.value.type):
            value = self.visit(node.value); index = node.indices[0]
            if isinstance(index, core.Slice):
                lower = self.cast(self.visit(index.lower), index.lower.type, int64_t) if index.lower else ir.Constant(ir_i64, 0)
                upper = self.cast(self.visit(index.upper), index.upper.type, int64_t) if index.upper else ir.Constant(ir_i64, 0)
                step = self.cast(self.visit(index.step), index.step.type, int64_t) if index.step else ir.Constant(ir_i64, 0)
                result = self._runtime_call(
                    'slice', string_type(),
                    [string_type(), ir_i64, ir_i64, ir_i64, ir_i64, ir_i64, ir_i64, ir.PointerType(ir_i32)],
                    [value, ir.Constant(ir_i64, int(index.lower is not None)), lower,
                     ir.Constant(ir_i64, int(index.upper is not None)), upper,
                     ir.Constant(ir_i64, int(index.step is not None)), step, self.error_ptr])
                self.propagate_error(); return result
            raw_index = self.cast(self.visit(index), index.type, int64_t)
            return self._string_character(value, raw_index)
        if node.value.type == shape_t:
            if not isinstance(node.value, core.Prim) or not isinstance(node.value.args[0], core.Var): raise CodegenError('shape value is not indexable', node)
            metadata = self.arrays[node.value.args[0].id]
            shape = metadata['shape']
            raw_index = self.cast(self.visit(node.indices[0]), node.indices[0].type, int64_t)
            negative = self.builder.icmp_signed('<', raw_index, ir.Constant(ir_i64, 0))
            index = self.builder.select(negative, self.builder.add(raw_index, metadata['ndim']), raw_index)
            lower_ok = self.builder.icmp_signed('>=', index, ir.Constant(ir_i64, 0))
            upper_ok = self.builder.icmp_signed('<', index, metadata['ndim'])
            self.guard(self.builder.and_(lower_ok, upper_ok), ERROR_INDEX_OUT_OF_BOUNDS)
            return self.builder.load(self.builder.gep(shape, [index]))
        address, _ = self._index_address(node.value, node.indices)
        item = self._array_load(self.arrays[node.value.id], address)
        if node.scalar_dtype == 'u8':
            return self._object_call('uint64', object_pointer, [item])
        if node.scalar_dtype:
            return self._object_call('scalar', object_pointer, [self._literal_object(node.scalar_dtype), item])
        return item

    def visit_Assign(self, node):
        value = self.visit(node.value); value = self.cast(value, node.value.type, node.type)
        self._store_local(node.ref, value, node.type)

    def visit_NamedExpr(self, node):
        value = self.cast(self.visit(node.value), node.value.type, node.type)
        self._store_local(node.ref, value, node.type)
        return value

    def visit_UnpackAssign(self, node):
        value = self.visit(node.value)
        if getattr(node, 'boxed', False):
            star = self.const(node.star if node.star is not None else -1)
            items = self._object_call('unpack', object_pointer,
                                    [self._box(value, node.value.type), self.const(len(node.refs)), star])
            for index, name in enumerate(node.refs):
                item = self._object_call('getitem', object_pointer,
                                       [items, self._box(self.const(index), int64_t)])
                target = node.ref_types[index]
                self._store_local(name, self.cast(item, node.source_types[index], target), target)
            return
        for index, name in enumerate(node.refs):
            address = self.builder.gep(value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, index)])
            item = self.cast(self.builder.load(address), node.source_types[index], node.ref_types[index])
            self._store_local(name, item, node.ref_types[index])

    def visit_StoreIndex(self, node):
        if node.boxed:
            rhs = self._boxed_value(node.rhs)
            value, key = self._object_subscript(node)
            self._object_call('setitem', ir_void, [value, key, rhs])
            return
        rhs = self.visit(node.rhs)
        address, element = self._index_address(node.value, node.indices)
        self._guard_array_writeable(node.value)
        value = self.cast(rhs, node.rhs.type, element)
        self.builder.store(value, address, align=1)

    def visit_AugStoreIndex(self, node):
        if node.boxed:
            value, key = self._object_subscript(node)
            left = self._object_call('getitem', object_pointer, [value, key])
            right = self._boxed_value(node.rhs)
            result = self._object_call(f'inplace:{node.fn}', object_pointer, [left, right])
            self._object_call('setitem', ir_void, [value, key, result])
            return
        address, element = self._index_address(node.value, node.indices)
        left = self.cast(self.builder.load(address, align=1), element, node.operand_type)
        right = self.cast(self.visit(node.rhs), node.rhs.type, node.operand_type)
        if node.fn == 'add#': result = self.builder.fadd(left, right) if is_float(node.type) else self.builder.add(left, right)
        elif node.fn == 'sub#': result = self.builder.fsub(left, right) if is_float(node.type) else self.builder.sub(left, right)
        elif node.fn == 'mult#': result = self.builder.fmul(left, right) if is_float(node.type) else self.builder.mul(left, right)
        elif node.fn == 'div#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            result = self.builder.fdiv(self.cast(left, node.operand_type, node.type), self.cast(right, node.operand_type, node.type))
        elif node.fn == 'floordiv#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            result = self._float_floor_div(left, right, node.type) if is_float(node.type) else self._integer_floor_div(left, right)
        elif node.fn == 'mod#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            result = self._float_mod(left, right) if is_float(node.type) else self._integer_mod(left, right)
        elif node.fn == 'pow#':
            result = self._pow_values(node, left, right)
        elif node.fn in core.BITWISE_OPS:
            result = self._bitwise(node.fn, left, right)
        else:
            raise CodegenError(f'unsupported augmented assignment primitive {node.fn}', node)
        self._guard_array_writeable(node.value)
        self.builder.store(self.cast(result, node.type, element), address, align=1)

    def _object_subscript(self, node):
        value = self._boxed_value(node.value)
        if node.tuple_key:
            items = self._pack_positional(node.indices)
            return value, self._object_call('tuple', object_pointer, [items])
        return value, self._boxed_value(node.indices[0])

    def visit_Slice(self, node):
        bounds = [self._boxed_value(bound) if bound is not None
                  else self._object_call('none', object_pointer, [])
                  for bound in (node.lower, node.upper, node.step)]
        return self._object_call('slice', object_pointer, bounds)

    def visit_DeleteIndex(self, node):
        value, key = self._object_subscript(node)
        self._object_call('delitem', ir_void, [value, key])

    def _compare(self, op, left, right, ty):
        if ty == object_t:
            result = self._object_call(op, ir_i64, [left, right])
            return self.builder.icmp_signed('!=', result, self.const(0))
        if is_string(ty):
            if op in core.MEMBERSHIP_OPS:
                contains = self._checked_runtime_call(
                    'contains', ir_i64, [string_type(), string_type()], [left, right])
                present = self.builder.icmp_signed('!=', contains, ir.Constant(ir_i64, 0))
                return self.builder.not_(present) if op == 'notin#' else present
            compared = self._native_string_compare(left, right)
            zero = ir.Constant(ir_i64, 0)
            predicates = {'eq#': '==', 'ne#': '!=', 'lt#': '<', 'le#': '<=', 'gt#': '>', 'ge#': '>='}
            return self.builder.icmp_signed(predicates[op], compared, zero)
        if is_float(ty):
            predicates = {'eq#': '==', 'ne#': '!=', 'lt#': '<', 'le#': '<=', 'gt#': '>', 'ge#': '>='}
            if op == 'ne#': return self.builder.fcmp_unordered(predicates[op], left, right)
            return self.builder.fcmp_ordered(predicates[op], left, right)
        predicates = {'eq#': '==', 'ne#': '!=', 'lt#': '<', 'le#': '<=', 'gt#': '>', 'ge#': '>='}
        return self.builder.icmp_signed(predicates[op], left, right)

    def _native_string_compare(self, left, right):
        zero32 = ir.Constant(ir_i32, 0)
        data_index = ir.Constant(ir_i32, 0)
        length_index = ir.Constant(ir_i32, 1)
        left_data = self.builder.load(self.builder.gep(left, [zero32, data_index]))
        right_data = self.builder.load(self.builder.gep(right, [zero32, data_index]))
        left_length = self.builder.load(self.builder.gep(left, [zero32, length_index]))
        right_length = self.builder.load(self.builder.gep(right, [zero32, length_index]))
        minimum = self.builder.select(
            self.builder.icmp_signed('<', left_length, right_length), left_length, right_length)
        index_ptr = self.builder.alloca(ir_i64, name=f'string_compare_index_{self.counter}')
        result_ptr = self.builder.alloca(ir_i64, name=f'string_compare_result_{self.counter}')
        self.counter += 1
        self.builder.store(ir.Constant(ir_i64, 0), index_ptr)
        self.builder.store(ir.Constant(ir_i64, 0), result_ptr)
        test = self.new_block('string_compare_test')
        body = self.new_block('string_compare_body')
        different = self.new_block('string_compare_different')
        advance = self.new_block('string_compare_advance')
        lengths = self.new_block('string_compare_lengths')
        done = self.new_block('string_compare_done')
        self.builder.branch(test)
        self.set_block(test)
        index = self.builder.load(index_ptr)
        self.builder.cbranch(self.builder.icmp_signed('<', index, minimum), body, lengths)
        self.set_block(body)
        left_codepoint = self.builder.load(self.builder.gep(left_data, [index]))
        right_codepoint = self.builder.load(self.builder.gep(right_data, [index]))
        self.builder.cbranch(
            self.builder.icmp_unsigned('!=', left_codepoint, right_codepoint), different, advance)
        self.set_block(different)
        order = self.builder.select(
            self.builder.icmp_unsigned('<', left_codepoint, right_codepoint),
            ir.Constant(ir_i64, -1), ir.Constant(ir_i64, 1))
        self.builder.store(order, result_ptr)
        self.builder.branch(done)
        self.set_block(advance)
        self.builder.store(self.builder.add(index, ir.Constant(ir_i64, 1)), index_ptr)
        self.builder.branch(test)
        self.set_block(lengths)
        length_order = self.builder.select(
            self.builder.icmp_signed('<', left_length, right_length), ir.Constant(ir_i64, -1),
            self.builder.select(self.builder.icmp_signed('>', left_length, right_length),
                                ir.Constant(ir_i64, 1), ir.Constant(ir_i64, 0)))
        self.builder.store(length_order, result_ptr)
        self.builder.branch(done)
        self.set_block(done)
        return self.builder.load(result_ptr)

    def visit_Compare(self, node):
        return self._logical_value(node)

    def _logical_value(self, node):
        end = self.new_block('logical_end')
        incoming = []

        def accept(value, ty):
            value = self.cast(value, ty, node.type)
            incoming.append((value, self.builder.block))
            self.builder.branch(end)

        self._branch(node, None, None, accept)
        self.set_block(end)
        result = self.builder.phi(to_lltype(node.type))
        for value, block in incoming:
            result.add_incoming(value, block)
        return result

    def _branch(self, node, yes, no, accept=None):
        # A missing destination means the caller wants the operand itself.
        # Route decisive operands directly so __bool__ is never repeated.
        def route(value, ty, positive, negative):
            if positive is not None or negative is not None:
                condition = self.truthy(value, ty)
                if positive is not None and negative is not None:
                    self.builder.cbranch(condition, positive, negative)
                    return
                selected = self.new_block('selected')
                self.builder.cbranch(condition, positive or selected, negative or selected)
                self.set_block(selected)
            assert accept is not None
            accept(value, ty)

        if isinstance(node, core.Prim) and node.fn in ('and#', 'or#'):
            rhs = self.new_block('bool_rhs')
            if node.fn == 'and#':
                self._branch(node.args[0], rhs, no, accept)
            else:
                self._branch(node.args[0], yes, rhs, accept)
            self.set_block(rhs)
            self._branch(node.args[1], yes, no, accept)
        elif isinstance(node, core.Compare):
            left, left_ty = self.visit(node.left), node.left.type
            for i, (op, comparator) in enumerate(zip(node.ops, node.comparators)):
                right = self.visit(comparator)
                common = object_t if getattr(node, 'box_pattern', False) else self._common(left_ty, comparator.type)
                parts = [self.cast(left, left_ty, common), self.cast(right, comparator.type, common)]
                if node.type == object_t and common == object_t:
                    value = self._object_call(op, object_pointer, parts)
                    ty = object_t
                else:
                    value = self.builder.zext(self._compare(op, parts[0], parts[1], common), ir_i64)
                    ty = bool_t
                if i + 1 == len(node.ops):
                    route(value, ty, yes, no)
                else:
                    advance = self.new_block('compare_next')
                    route(value, ty, advance, no)
                    self.set_block(advance)
                    left, left_ty = right, comparator.type
        elif (isinstance(node, core.Prim) and node.fn == 'not#'
              and yes is not None and no is not None):
            self._branch(node.args[0], no, yes)
        else:
            route(self.visit(node), node.type, yes, no)

    def _common(self, left, right):
        if (is_boxed(left) or is_boxed(right) or is_tuple(left) or is_tuple(right)
                or is_array(left) or is_array(right)):
            return object_t
        if (left == int64_t and is_float(right)) or (right == int64_t and is_float(left)):
            return object_t  # converting a large integer to double can change the comparison
        if (left == int32_t and is_float(right)) or (right == int32_t and is_float(left)):
            return double64_t
        if is_string(left) and is_string(right): return str_t
        from .types import promote_numeric
        result = promote_numeric(left, right)
        if result is None: raise CodegenError(f'no common type for {left}, {right}')
        return result

    def _integer_op(self, op, left, right):
        if not self.checked or left.type != ir_i64:
            return getattr(self.builder, op)(left, right)
        result = getattr(self.builder, f's{op}_with_overflow')(left, right)
        self.guard(self.builder.not_(self.builder.extract_value(result, 1)), ERROR_INT_OVERFLOW)
        return self.builder.extract_value(result, 0)

    def visit_Prim(self, node):
        if node.fn == 'shape#':
            if node.type == object_t:
                return self._object_call('getattr', object_pointer,
                                         [self._boxed_value(node.args[0]), self._boxed_string('shape')])
            return None
        if node.fn in ('and#', 'or#'): return self._logical_value(node)
        if node.fn == 'not#':
            truth = self.truthy(self.visit(node.args[0]), node.args[0].type)
            result = self.builder.zext(self.builder.not_(truth), ir_i64)
            return self.cast(result, bool_t, node.type)
        if node.operand_type == object_t:
            if node.fn in ('add#', 'sub#', 'mult#') and node.type == object_t:
                from .fusion import emit_fused
                fused = emit_fused(self, node)
                if fused is not None:
                    return fused
            name = f'inplace:{node.fn}' if node.inplace else node.fn
            return self._object_call(name, object_pointer, [self._boxed_value(arg) for arg in node.args])
        if node.fn == 'neg#':
            value = self.visit(node.args[0])
            return (self.builder.fneg(value) if is_float(node.type)
                    else self._integer_op('sub', ir.Constant(value.type, 0), value))
        if node.fn == 'pos#': return self.visit(node.args[0])
        if node.fn == 'add#' and is_string(node.type):
            return self._checked_runtime_call(
                'concat', string_type(), [string_type(), string_type()],
                [self.visit(node.args[0]), self.visit(node.args[1])])
        if node.fn == 'mult#' and is_string(node.type):
            if is_string(node.args[0].type): value, count_node = self.visit(node.args[0]), node.args[1]
            else: value, count_node = self.visit(node.args[1]), node.args[0]
            count = self.cast(self.visit(count_node), count_node.type, int64_t)
            return self._checked_runtime_call(
                'repeat', string_type(), [string_type(), ir_i64], [value, count])
        left = self.cast(self.visit(node.args[0]), node.args[0].type, node.operand_type)
        right = self.cast(self.visit(node.args[1]), node.args[1].type, node.operand_type)
        if node.fn in ('add#', 'sub#', 'mult#'):
            op = {'add#': 'add', 'sub#': 'sub', 'mult#': 'mul'}[node.fn]
            if is_float(node.type):
                return getattr(self.builder, 'f' + op)(left, right)
            return self._integer_op(op, left, right)
        if node.fn == 'div#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            return self.builder.fdiv(self.cast(left, node.operand_type, node.type), self.cast(right, node.operand_type, node.type))
        if node.fn == 'floordiv#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            if is_float(node.type):
                return self._float_floor_div(left, right, node.type)
            return self._integer_floor_div(left, right)
        if node.fn == 'mod#':
            self.guard_nonzero(right, node.operand_type, ERROR_DIVISION_BY_ZERO)
            return self._float_mod(left, right) if is_float(node.type) else self._integer_mod(left, right)
        if node.fn == 'pow#': return self._pow(node, left, right)
        if node.fn in core.BITWISE_OPS: return self._bitwise(node.fn, left, right)
        raise CodegenError(f'unknown primitive {node.fn}', node)

    def _bitwise(self, op, left, right):
        operation = {'bitor#': self.builder.or_, 'bitand#': self.builder.and_, 'bitxor#': self.builder.xor}
        return operation[op](left, right)

    def _llvm_floor(self, ty):
        name = 'llvm.floor.f32' if ty == float32_t else 'llvm.floor.f64'
        return self.module.globals.get(name) or ir.Function(self.module, ir.FunctionType(to_lltype(ty), [to_lltype(ty)]), name)

    def _integer_floor_div(self, left, right):
        if self.checked and left.type == ir_i64:
            overflow = self.builder.and_(self.builder.icmp_signed('==', left, self.const(-(1 << 63))),
                                         self.builder.icmp_signed('==', right, self.const(-1)))
            self.guard(self.builder.not_(overflow), ERROR_INT_OVERFLOW)
        quotient, remainder = self._truncating_divmod(left, right)
        has_remainder = self.builder.icmp_signed('!=', remainder, ir.Constant(left.type, 0))
        different_sign = self.builder.icmp_signed('<', self.builder.xor(left, right), ir.Constant(left.type, 0))
        correction = self.builder.and_(has_remainder, different_sign)
        return self.builder.sub(quotient, self.builder.zext(correction, left.type))

    def _integer_mod(self, left, right):
        _, remainder = self._truncating_divmod(left, right)
        has_remainder = self.builder.icmp_signed('!=', remainder, ir.Constant(left.type, 0))
        different_sign = self.builder.icmp_signed('<', self.builder.xor(left, right), ir.Constant(left.type, 0))
        correction = self.builder.and_(has_remainder, different_sign)
        return self.builder.add(remainder, self.builder.select(correction, right, ir.Constant(right.type, 0)))

    def _truncating_divmod(self, left, right):
        """Lower signed div/rem without LLVM poison for MIN_INT / -1."""
        width = left.type.width
        minimum = ir.Constant(left.type, -(1 << (width - 1)))
        minus_one = ir.Constant(right.type, -1)
        is_minimum = self.builder.icmp_signed('==', left, minimum)
        is_minus_one = self.builder.icmp_signed('==', right, minus_one)
        overflow = self.builder.and_(is_minimum, is_minus_one)
        normal_block = self.new_block('divmod_normal')
        overflow_block = self.new_block('divmod_overflow')
        end_block = self.new_block('divmod_end')
        self.builder.cbranch(overflow, overflow_block, normal_block)

        self.set_block(normal_block)
        quotient = self.builder.sdiv(left, right)
        remainder = self.builder.srem(left, right)
        self.builder.branch(end_block)

        self.set_block(overflow_block)
        self.builder.branch(end_block)

        self.set_block(end_block)
        quotient_result = self.builder.phi(left.type)
        quotient_result.add_incoming(quotient, normal_block)
        quotient_result.add_incoming(minimum, overflow_block)
        remainder_result = self.builder.phi(left.type)
        remainder_result.add_incoming(remainder, normal_block)
        remainder_result.add_incoming(ir.Constant(left.type, 0), overflow_block)
        return quotient_result, remainder_result

    def _float_remainder(self, left, right):
        remainder = self.builder.frem(left, right)
        zero = ir.Constant(left.type, 0.0)
        different = self.builder.xor(self.builder.fcmp_ordered('<', remainder, zero),
                                     self.builder.fcmp_ordered('<', right, zero))
        return remainder, self.builder.and_(self.builder.fcmp_ordered('!=', remainder, zero), different)

    def _signed_zero(self, value):
        name = 'llvm.copysign.f32' if value.type == ir_f32 else 'llvm.copysign.f64'
        signature = ir.FunctionType(value.type, [value.type, value.type])
        fn = self.module.globals.get(name) or ir.Function(self.module, signature, name)
        return self.builder.call(fn, [ir.Constant(value.type, 0.0), value])

    def _float_mod(self, left, right):
        remainder, correction = self._float_remainder(left, right)
        result = self.builder.select(correction, self.builder.fadd(remainder, right), remainder)
        exact = self.builder.fcmp_ordered('==', remainder, ir.Constant(left.type, 0.0))
        return self.builder.select(exact, self._signed_zero(right), result)

    def _float_floor_div(self, left, right, ty):
        # Recover the near-integral quotient from the remainder, then round
        # away the final division's rounding error (e.g. 1.0 // 0.1).
        b = self.builder
        remainder, correction = self._float_remainder(left, right)
        quotient = b.fdiv(b.fsub(left, remainder), right)
        one = ir.Constant(left.type, 1.0)
        quotient = b.select(correction, b.fsub(quotient, one), quotient)
        floor = b.call(self._llvm_floor(ty), [quotient])
        up = b.fcmp_ordered('>', b.fsub(quotient, floor), ir.Constant(left.type, 0.5))
        rounded = b.select(up, b.fadd(floor, one), floor)
        zero = b.fcmp_ordered('==', quotient, ir.Constant(left.type, 0.0))
        return b.select(zero, self._signed_zero(b.fdiv(left, right)), rounded)

    def _pow(self, node, left, right):
        return self._pow_values(node, left, right)

    def _pow_values(self, node, left, right):
        if is_float(node.type):
            ty = to_lltype(node.type); name = 'llvm.pow.f32' if node.type == float32_t else 'llvm.pow.f64'
            fn = self.module.globals.get(name) or ir.Function(self.module, ir.FunctionType(ty, [ty, ty]), name)
            base = self.cast(left, node.operand_type, node.type)
            power = self.cast(right, node.operand_type, node.type)
            zero = ir.Constant(ty, 0.0)
            invalid = self.builder.and_(self.builder.fcmp_ordered('==', base, zero),
                                        self.builder.fcmp_ordered('<', power, zero))
            self.guard(self.builder.not_(invalid), ERROR_DIVISION_BY_ZERO)
            result = self.builder.call(fn, [base, power])
            def infinite(x):
                return self.builder.or_(self.builder.fcmp_ordered('==', x, ir.Constant(ty, float('inf'))),
                                        self.builder.fcmp_ordered('==', x, ir.Constant(ty, -float('inf'))))
            self.guard(self.builder.or_(self.builder.not_(infinite(result)),
                                        self.builder.or_(infinite(base), infinite(power))), ERROR_MATH_RANGE)
            return result
        exponent_node = node.rhs if isinstance(node, core.AugStoreIndex) else node.args[1]
        exponent = core.integer_constant_value(exponent_node)
        if exponent is None: raise CodegenError('integer power requires a constant exponent', node)
        result = ir.Constant(to_lltype(node.type), 1); base = left
        while exponent:
            if exponent & 1: result = self._integer_op('mul', result, base)
            exponent >>= 1
            if exponent: base = self._integer_op('mul', base, base)
        return result

    def visit_If(self, node):
        test_block, then_block, else_block, end_block = self.new_block('if_test'), self.new_block('if_then'), self.new_block('if_else'), self.new_block('if_end')
        self.builder.branch(test_block); self.set_block(test_block); self._branch(node.test, then_block, else_block)
        self.set_block(then_block); self.visit(node.body);
        if not self.terminated(): self.builder.branch(end_block)
        self.set_block(else_block); self.visit(node.orelse)
        if not self.terminated(): self.builder.branch(end_block)
        self.set_block(end_block)

    def visit_While(self, node):
        test, body, after = self.new_block('while_test'), self.new_block('while_body'), self.new_block('while_after')
        otherwise = self.new_block('while_else') if node.orelse else after
        self.builder.branch(test); self.break_blocks.append(after); self.continue_blocks.append(test)
        self.set_block(test); self._branch(node.test, body, otherwise if node.orelse else after)
        self.set_block(body); self.visit(node.body)
        if not self.terminated(): self.builder.branch(test)
        self.continue_blocks.pop(); self.break_blocks.pop()
        if node.orelse:
            self.set_block(otherwise); self.visit(node.orelse)
            if not self.terminated(): self.builder.branch(after)
        self.set_block(after)

    def visit_IfExp(self, node):
        yes = self.new_block('choose_true')
        no = self.new_block('choose_false')
        end = self.new_block('choose_end')
        self._branch(node.test, yes, no)
        choices = []
        for block, expression in ((yes, node.body), (no, node.orelse)):
            self.set_block(block)
            value = self.cast(self.visit(expression), expression.type, node.type)
            choices.append((value, self.builder.block))
            self.builder.branch(end)
        self.set_block(end)
        result = self.builder.phi(to_lltype(node.type))
        for value, block in choices:
            result.add_incoming(value, block)
        return result

    def visit_Loop(self, node):
        init, test, body, latch, after = (self.new_block('for_init'), self.new_block('for_test'), self.new_block('for_body'), self.new_block('for_latch'), self.new_block('for_after'))
        otherwise = self.new_block('for_else') if node.orelse else after
        self.builder.branch(init); self.set_block(init)
        begin, stop, step = [self.cast(self.visit(bound), bound.type, int64_t)
                             for bound in (node.begin, node.end, node.step)]
        self.guard_nonzero(step, int64_t, ERROR_RANGE_STEP_ZERO)
        initial = self.builder.block
        self.builder.branch(test)
        self.set_block(test)
        current = self.builder.phi(ir_i64)
        current.add_incoming(begin, initial)
        positive = self.builder.icmp_signed('>', step, ir.Constant(ir_i64, 0)); negative = self.builder.icmp_signed('<', step, ir.Constant(ir_i64, 0)); less = self.builder.icmp_signed('<', current, stop); greater = self.builder.icmp_signed('>', current, stop)
        condition = self.builder.select(positive, less, self.builder.select(negative, greater, ir.Constant(ir_i1, 0))); self.builder.cbranch(condition, body, otherwise if node.orelse else after)
        self.break_blocks.append(after); self.continue_blocks.append(latch)
        self.set_block(body)
        self._store_local(node.var.id, self.cast(current, int64_t, node.var.type), node.var.type)
        self.visit(node.body)
        if not self.terminated(): self.builder.branch(latch)
        self.set_block(latch)
        advanced = self.builder.sadd_with_overflow(current, step)
        current.add_incoming(self.builder.extract_value(advanced, 0), latch)
        self.builder.cbranch(self.builder.extract_value(advanced, 1), otherwise, test)
        self.continue_blocks.pop(); self.break_blocks.pop()
        if node.orelse:
            self.set_block(otherwise); self.visit(node.orelse)
            if not self.terminated(): self.builder.branch(after)
        self.set_block(after)

    def visit_ForEach(self, node):
        iterable = self.visit(node.iterable)
        if is_boxed(node.iterable.type) or is_tuple(node.iterable.type) or getattr(node, 'row_iteration', False):
            self._visit_boxed_loop(node, self._box(iterable, node.iterable.type))
            return
        init, test, body, latch, after = (self.new_block('foreach_init'), self.new_block('foreach_test'),
                                          self.new_block('foreach_body'), self.new_block('foreach_latch'),
                                          self.new_block('foreach_after'))
        otherwise = self.new_block('foreach_else') if node.orelse else after
        index_ptr = self.builder.alloca(ir_i64, name=f'foreach_index_{self.counter}')
        character_descriptor = None
        if is_string(node.iterable.type):
            character_descriptor = self._allocate_structure(string_type())
        self.builder.branch(init); self.set_block(init)
        self.builder.store(ir.Constant(ir_i64, 0), index_ptr)
        if is_array(node.iterable.type):
            if not isinstance(node.iterable, core.Var) or node.iterable.id not in self.arrays:
                raise CodegenError('only parameter arrays can be iterated', node.iterable)
            metadata = self.arrays[node.iterable.id]
            self.guard(self.builder.icmp_signed('==', metadata['ndim'], ir.Constant(ir_i64, 1)),
                       ERROR_ARRAY_DIMENSION_MISMATCH)
            length = self.builder.load(metadata['shape'])
        else:
            length = self.builder.load(self.builder.gep(iterable, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
        self.builder.branch(test); self.set_block(test)
        index = self.builder.load(index_ptr)
        self.builder.cbranch(self.builder.icmp_signed('<', index, length), body, otherwise)
        self.break_blocks.append(after); self.continue_blocks.append(latch)
        self.set_block(body)
        if is_array(node.iterable.type):
            stride = self.builder.load(metadata['strides'])
            address = self._array_element_address(metadata, self.builder.mul(index, stride))
            item = self._array_load(metadata, address)
        else:
            data = self.builder.load(self.builder.gep(
                iterable, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 0)]))
            character = self.builder.gep(data, [index])
            self.builder.store(character, self.builder.gep(
                character_descriptor, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 0)]))
            self.builder.store(ir.Constant(ir_i64, 1), self.builder.gep(
                character_descriptor, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
            item = character_descriptor
        self._store_local(node.var.id, self.cast(item, node.item_type, node.var.type), node.var.type)
        self.visit(node.body)
        if not self.terminated(): self.builder.branch(latch)
        self.set_block(latch); self.builder.store(self.builder.add(self.builder.load(index_ptr), ir.Constant(ir_i64, 1)), index_ptr); self.builder.branch(test)
        self.continue_blocks.pop(); self.break_blocks.pop()
        if node.orelse:
            self.set_block(otherwise); self.visit(node.orelse)
            if not self.terminated(): self.builder.branch(after)
        self.set_block(after)

    def _visit_boxed_loop(self, node, iterable):
        iterator = self._object_call('iter', object_pointer, [iterable])
        test, body, after = (self.new_block('list_next'), self.new_block('list_body'),
                             self.new_block('list_after'))
        otherwise = self.new_block('list_else') if node.orelse else after
        self.builder.branch(test)
        self.set_block(test)
        item = self._object_call('iter_next', object_pointer, [iterator])
        finished = self.builder.icmp_unsigned('==', item, ir.Constant(object_pointer, None))
        self.builder.cbranch(finished, otherwise, body)
        self.break_blocks.append(after)
        self.continue_blocks.append(test)
        self.set_block(body)
        self._store_local(node.var.id, self.cast(item, object_t, node.var.type), node.var.type)
        self.visit(node.body)
        if not self.terminated(): self.builder.branch(test)
        self.continue_blocks.pop()
        self.break_blocks.pop()
        if node.orelse:
            self.set_block(otherwise)
            self.visit(node.orelse)
            if not self.terminated(): self.builder.branch(after)
        self.set_block(after)

    def visit_Break(self, node): self.builder.branch(self.break_blocks[-1])
    def visit_Continue(self, node): self.builder.branch(self.continue_blocks[-1])

    def visit_Return(self, node):
        if self.return_type != void_t:
            if node.value is None:
                result = self._object_call('none', object_pointer, [])
            else:
                result = self.cast(self.visit(node.value), node.value.type, self.return_type)
            self.builder.store(result, self.return_slot)
        elif node.value is not None:
            self.visit(node.value)
        self.builder.branch(self.exit_block)

    def visit_CallFunc(self, node):
        if hasattr(node, 'jit_callable'):
            return self._invoke(self._literal_object(node.jit_callable), node.args, (), (), node.type)
        if hasattr(node, 'object_runtime'):
            return self._object_call(node.object_runtime, to_lltype(node.type),
                                   [self._boxed_value(arg) for arg in node.args])
        args = [self.visit(arg) for arg in node.args]
        if node.fn.id in ('min', 'max'):
            best = args[0]
            op = 'lt#' if node.fn.id == 'min' else 'gt#'
            for candidate in args[1:]:
                best = self.builder.select(self._compare(op, candidate, best, node.type), candidate, best)
            return best
        if node.fn.id == 'len':
            value = args[0]
            if is_tuple(node.args[0].type): return ir.Constant(ir_i64, len(node.args[0].type.elements))
            if is_string(node.args[0].type):
                return self.builder.load(self.builder.gep(value, [ir.Constant(ir_i32, 0), ir.Constant(ir_i32, 1)]))
            if not isinstance(node.args[0], core.Var) or node.args[0].id not in self.arrays:
                raise CodegenError('len only supports parameter arrays', node.args[0])
            metadata = self.arrays[node.args[0].id]
            self.guard(self.builder.icmp_signed('>', metadata['ndim'], ir.Constant(ir_i64, 0)), ERROR_ARRAY_DIMENSION_MISMATCH)
            return self.builder.load(metadata['shape'])
        if node.fn.id == 'abs':
            value = args[0]
            if is_float(node.type):
                name = 'llvm.fabs.f32' if node.type == float32_t else 'llvm.fabs.f64'
                fn = self.module.globals.get(name) or ir.Function(self.module, ir.FunctionType(value.type, [value.type]), name)
                return self.builder.call(fn, [value])
            negative = self.builder.icmp_signed('<', value, ir.Constant(value.type, 0))
            return self.builder.select(negative, self._integer_op('sub', ir.Constant(value.type, 0), value), value)
        if node.fn.id == 'ord':
            result = self._runtime_call('ord', ir_i64, [string_type(), ir.PointerType(ir_i32)],
                                        [args[0], self.error_ptr])
            self.propagate_error(); return result
        if node.fn.id == 'chr':
            value = self.cast(args[0], node.args[0].type, int64_t)
            result = self._runtime_call('chr', string_type(), [ir_i64, ir.PointerType(ir_i32)],
                                        [value, self.error_ptr])
            self.propagate_error(); return result
        if node.fn.id in MATH_INTRINSICS:
            value = self.cast(args[0], node.args[0].type, double64_t)
            return self._math_intrinsic(node.fn.id[5:], value)
        if node.fn.id in ('sum', 'any', 'all'):
            return self._array_reduction(node, node.fn.id)
        if node.fn.id in STRING_INTRINSICS:
            name = node.fn.id[4:]
            if node.fn.id in STRING_TRANSFORMS:
                return self._checked_runtime_call(name, string_type(), [string_type()], args)
            if node.fn.id == 'str.replace':
                return self._checked_runtime_call(name, string_type(), [string_type()] * 3, args)
            if node.fn.id in STRING_PREDICATES:
                return self._checked_runtime_call(name, ir_i64, [string_type()], args)
            return self._checked_runtime_call(
                name, ir_i64, [string_type(), string_type()], args)
        if node.fn.id == self.org_func_name:
            result = self.builder.call(self.function, args + [self.error_ptr])
            self.propagate_error()
            return result
        if hasattr(node, 'jit_signature'):
            signature = node.jit_signature
            ll_args = [to_lltype(ty) for ty in signature.args]
            function_type = ir.FunctionType(to_lltype(signature.return_type), ll_args + [ir.PointerType(ir_i32)])
            callee = self.module.globals.get(node.jit_symbol)
            if callee is None: callee = ir.Function(self.module, function_type, node.jit_symbol)
            result = self.builder.call(callee, args + [self.error_ptr])
            self.propagate_error()
            return result
        self.python_operations.add(f'callback:{node.fn.id}')
        registered_identifier = getattr(node, 'registered_id', node.fn.id)
        registered = get_registered(registered_identifier)
        if registered is None: raise CodegenError(f'function {node.fn.id!r} is not registered', node)
        fn, signature = registered; ll_args = [to_lltype(ty) for ty in signature.args]; ll_return = to_lltype(signature.return_type)
        def callback_type(ty) -> Any:
            if ty in (int64_t, bool_t): return ctypes.c_int64
            if ty == int32_t: return ctypes.c_int32
            if ty == float32_t: return ctypes.c_float
            if ty == double64_t: return ctypes.c_double
            if ty == str_t: return StringPointer
            if ty == void_t: return None
            raise CodegenError(f'unsupported callback type {ty}', node)
        c_args = [callback_type(ty) for ty in signature.args]
        c_return = ctypes.c_void_p if signature.return_type == str_t else callback_type(signature.return_type)
        def error_result():
            if signature.return_type in (str_t, void_t): return None
            if signature.return_type in (float32_t, double64_t): return 0.0
            return 0
        def bridge(*bridge_values):
            values, error = bridge_values[:-1], bridge_values[-1]
            try:
                record_callback(registered_identifier)
                python_values = [to_python(value) if ty == str_t else value for value, ty in zip(values, signature.args)]
                result = fn(*python_values)
                validate_arrays()
                if signature.return_type == str_t:
                    if not isinstance(result, str): raise TypeError('@reg callback must return str')
                    return ctypes.cast(make_string(result), ctypes.c_void_p).value
                if signature.return_type == void_t: return None
                if signature.return_type in (float32_t, double64_t): return float(result)
                return int(result)
            except BaseException as exception:
                set_pending_exception(exception)
                error[0] = 11
                return error_result()
        callback = ctypes.CFUNCTYPE(c_return, *c_args, ctypes.POINTER(ctypes.c_int32))(bridge)
        # The module can outlive a registration (or an in-flight context close).
        retained = keep_callback(registered_identifier, callback)
        self._literal_object(retained)
        address = ctypes.cast(retained, ctypes.c_void_p).value
        pointer_ty = ir.PointerType(ir.FunctionType(ll_return, ll_args + [ir.PointerType(ir_i32)]))
        pointer = self.builder.inttoptr(ir.Constant(ir_i64, address), pointer_ty)
        args = [self.cast(value, arg.type, expected)
                for value, arg, expected in zip(args, node.args, signature.args)]
        result = self.builder.call(pointer, args + [self.error_ptr])
        self.propagate_error()
        return result

    def visit_MethodCall(self, node):
        if node.native_string:
            args = [self.visit(node.value), *[self.visit(arg) for arg in node.args]]
            return self._checked_runtime_call(node.name, to_lltype(node.type), [string_type()] * len(args), args)
        if node.value is not None or None in node.keywords or any(isinstance(arg, core.Starred) for arg in node.args):
            return self._invoke(self._load_method(node), node.args, node.keywords, node.keyword_values, node.type)
        values = [self._boxed_value(arg) for arg in node.args]
        values.extend(self._boxed_value(arg) for arg in node.keyword_values)
        return self._object_call(node.name, to_lltype(node.type), values, tuple(node.keywords))

    def _load_method(self, node):
        if node.value is None:
            return self._object_call(f'builtin:{node.name}', object_pointer, [])
        return self._object_call('getattr', object_pointer,
                                 [self._boxed_value(node.value), self._boxed_string(node.name)])

    def visit_Invoke(self, node):
        function = self._boxed_value(node.value)
        if self.runtime_state is not None:
            self._object_call('check_call_context', ir_void, [function, self._literal_object(self.runtime_state)])
        return self._invoke(function, node.args, node.keywords, node.keyword_values, node.type)

    def _invoke(self, function, args, names, values, return_type):
        if None not in names and not any(isinstance(arg, core.Starred) for arg in args):
            evaluated = [self._boxed_value(arg) for arg in (*args, *values)]
            return self._object_call('invoke', to_lltype(return_type), [function, *evaluated], tuple(names))
        if len(args) == 1 and isinstance(args[0], core.Starred):
            positional = self._boxed_value(args[0].value)
        else:
            positional = self._pack_positional(args)
        keywords = self._object_call('dict', object_pointer, [])
        explicit = None

        def merge(mapping):
            self._object_call('merge_keywords', ir_void, [function, keywords, mapping])

        for name, value in zip(names, values):
            if name is None:
                if explicit is not None:
                    merge(explicit)
                    explicit = None
                merge(self._boxed_value(value))
            else:
                if explicit is None:
                    explicit = self._object_call('dict', object_pointer, [])
                self._object_call('setitem', ir_void,
                                  [explicit, self._boxed_string(name), self._boxed_value(value)])
        if explicit is not None:
            merge(explicit)
        return self._object_call('call', to_lltype(return_type), [function, positional, keywords])

    def visit_Attribute(self, node):
        value = self._boxed_value(node.value)
        result = self._object_call('getattr', object_pointer, [value, self._literal_object(node.name)])
        return self.cast(result, object_t, node.type)

    def visit_StoreAttribute(self, node):
        name = self._literal_object(node.name)
        if node.op is None:
            result = self._boxed_value(node.rhs)
            owner = self._boxed_value(node.value)
        else:
            owner = self._boxed_value(node.value)
            current = self._object_call('getattr', object_pointer, [owner, name])
            rhs = self._boxed_value(node.rhs)
            result = self._object_call(f'inplace:{node.op}', object_pointer, [current, rhs])
        self._object_call('setattr', ir_void, [owner, name, result])

    def visit_Assert(self, node):
        success = self.new_block('assert_ok')
        failure = self.new_block('assert_failed')
        self._branch(node.test, success, failure)
        self.set_block(failure)
        args = [] if node.message is None else [self._boxed_value(node.message)]
        self._object_call('assert_failed', ir_void, args)
        self.builder.branch(self.exit_block)
        self.set_block(success)

    def _math_intrinsic(self, name, value):
        infinity = ir.Constant(ir_f64, float('inf'))
        negative_infinity = ir.Constant(ir_f64, float('-inf'))
        is_positive_infinite = self.builder.fcmp_ordered('==', value, infinity)
        is_negative_infinite = self.builder.fcmp_ordered('==', value, negative_infinity)
        is_infinite = self.builder.or_(is_positive_infinite, is_negative_infinite)
        is_nan = self.builder.fcmp_unordered('!=', value, value)
        if name == 'isnan': return self.builder.zext(is_nan, ir_i64)
        if name == 'isinf': return self.builder.zext(is_infinite, ir_i64)
        if name == 'isfinite': return self.builder.zext(self.builder.not_(self.builder.or_(is_nan, is_infinite)), ir_i64)

        if name in ('sin', 'cos'):
            self.guard(self.builder.not_(is_infinite), ERROR_MATH_DOMAIN)
        elif name == 'sqrt':
            nonnegative = self.builder.fcmp_ordered('>=', value, ir.Constant(ir_f64, 0.0))
            self.guard(self.builder.or_(is_nan, nonnegative), ERROR_MATH_DOMAIN)
        elif name in ('log', 'log2', 'log10'):
            positive = self.builder.fcmp_ordered('>', value, ir.Constant(ir_f64, 0.0))
            self.guard(self.builder.or_(is_nan, positive), ERROR_MATH_DOMAIN)

        llvm_name = f'llvm.{name}.f64'
        intrinsic = self.module.globals.get(llvm_name) or ir.Function(
            self.module, ir.FunctionType(ir_f64, [ir_f64]), llvm_name)
        result = self.builder.call(intrinsic, [value])
        if name == 'exp':
            result_is_infinite = self.builder.fcmp_ordered('==', result, infinity)
            finite_input = self.builder.not_(self.builder.or_(is_nan, is_infinite))
            self.guard(self.builder.not_(self.builder.and_(finite_input, result_is_infinite)), ERROR_MATH_RANGE)
        return result

    def _array_reduction(self, node, operation):
        argument = node.args[0]
        if not isinstance(argument, core.Var) or argument.id not in self.arrays:
            raise CodegenError(f'{operation} only supports parameter arrays', argument)
        metadata = self.arrays[argument.id]
        unsigned = operation == 'sum' and metadata['storage'] == 'u8'
        result_type = ir_i64 if unsigned else to_lltype(node.type)
        initial = 1 if operation == 'all' else 0
        initial_value = ir.Constant(result_type, float(initial) if is_float(node.type) else initial)
        result_ptr = self.builder.alloca(result_type, name=f'{operation}_result_{self.counter}')
        index_ptr = self.builder.alloca(ir_i64, name=f'{operation}_index_{self.counter}')
        length_ptr = self.builder.alloca(ir_i64, name=f'{operation}_length_{self.counter}')
        dimension_ptr = self.builder.alloca(ir_i64, name=f'{operation}_dimension_{self.counter}')
        remaining_ptr = self.builder.alloca(ir_i64, name=f'{operation}_remaining_{self.counter}')
        offset_ptr = self.builder.alloca(ir_i64, name=f'{operation}_offset_{self.counter}')
        self.counter += 1
        self.builder.store(initial_value, result_ptr)
        self.builder.store(ir.Constant(ir_i64, 0), index_ptr)
        self.builder.store(ir.Constant(ir_i64, 1), length_ptr)
        dimension_test = self.new_block(f'{operation}_dimension_test')
        dimension_body = self.new_block(f'{operation}_dimension_body')
        dimension_done = self.new_block(f'{operation}_dimension_done')
        self.builder.store(ir.Constant(ir_i64, 0), dimension_ptr)
        self.builder.branch(dimension_test)
        self.set_block(dimension_test)
        dimension = self.builder.load(dimension_ptr)
        self.builder.cbranch(self.builder.icmp_signed('<', dimension, metadata['ndim']),
                             dimension_body, dimension_done)
        self.set_block(dimension_body)
        size = self.builder.load(self.builder.gep(metadata['shape'], [dimension]))
        length = self.builder.load(length_ptr)
        self.builder.store(self.builder.mul(length, size), length_ptr)
        self.builder.store(self.builder.add(dimension, ir.Constant(ir_i64, 1)), dimension_ptr)
        self.builder.branch(dimension_test)
        self.set_block(dimension_done)
        test = self.new_block(f'{operation}_test')
        body = self.new_block(f'{operation}_body')
        offset_test = self.new_block(f'{operation}_offset_test')
        offset_body = self.new_block(f'{operation}_offset_body')
        offset_done = self.new_block(f'{operation}_offset_done')
        after = self.new_block(f'{operation}_after')
        self.builder.branch(test)
        self.set_block(test)
        index = self.builder.load(index_ptr)
        length = self.builder.load(length_ptr)
        self.builder.cbranch(self.builder.icmp_signed('<', index, length), body, after)
        self.set_block(body)
        linear = self.new_block(f'{operation}_linear')
        load = self.new_block(f'{operation}_load')
        general = self.new_block(f'{operation}_strided')
        # A one-dimensional slice needs just a stride multiply. Avoid a
        # division and remainder per item, including for reversed views.
        self.builder.cbranch(self.builder.icmp_signed('==', metadata['ndim'], self.const(1)),
                             linear, general)
        self.set_block(linear)
        linear_offset = self.builder.mul(index, self.builder.load(metadata['strides']))
        self.builder.branch(load)
        self.set_block(general)
        self.builder.store(index, remaining_ptr)
        self.builder.store(ir.Constant(ir_i64, 0), offset_ptr)
        self.builder.store(self.builder.sub(metadata['ndim'], ir.Constant(ir_i64, 1)), dimension_ptr)
        self.builder.branch(offset_test)
        self.set_block(offset_test)
        dimension = self.builder.load(dimension_ptr)
        self.builder.cbranch(self.builder.icmp_signed('>=', dimension, ir.Constant(ir_i64, 0)),
                             offset_body, offset_done)
        self.set_block(offset_body)
        size = self.builder.load(self.builder.gep(metadata['shape'], [dimension]))
        remaining = self.builder.load(remaining_ptr)
        coordinate = self.builder.srem(remaining, size)
        self.builder.store(self.builder.sdiv(remaining, size), remaining_ptr)
        stride = self.builder.load(self.builder.gep(metadata['strides'], [dimension]))
        offset = self.builder.load(offset_ptr)
        self.builder.store(self.builder.add(offset, self.builder.mul(coordinate, stride)), offset_ptr)
        self.builder.store(self.builder.sub(dimension, ir.Constant(ir_i64, 1)), dimension_ptr)
        self.builder.branch(offset_test)
        self.set_block(offset_done)
        strided_offset = self.builder.load(offset_ptr)
        self.builder.branch(load)
        self.set_block(load)
        selected_offset = self.builder.phi(ir_i64)
        selected_offset.add_incoming(linear_offset, linear)
        selected_offset.add_incoming(strided_offset, offset_done)
        address = self._array_element_address(metadata, selected_offset)
        element = self._array_load(metadata, address)
        if operation == 'sum':
            widened = element if unsigned else self.cast(element, metadata['element'], node.type)
            current = self.builder.load(result_ptr)
            updated = self.builder.fadd(current, widened) if is_float(node.type) else self.builder.add(current, widened)
        else:
            truth = self.truthy(element, metadata['element'], normalize=True)
            current = self.builder.load(result_ptr)
            updated = self.builder.or_(current, truth) if operation == 'any' else self.builder.and_(current, truth)
        self.builder.store(updated, result_ptr)
        self.builder.store(self.builder.add(index, ir.Constant(ir_i64, 1)), index_ptr)
        self.builder.branch(test)
        self.set_block(after)
        result = self.builder.load(result_ptr)
        if unsigned:
            return self._object_call('uint64', object_pointer, [result])
        return result

    def _runtime_call(self, name, return_type, arg_types, args):
        self.python_operations.add(f'string:{name}')
        pointer_type = ir.PointerType(ir.FunctionType(return_type, arg_types))
        pointer = self.builder.inttoptr(ir.Constant(ir_i64, callback_address(name)), pointer_type)
        return self.builder.call(pointer, args)

    def _checked_runtime_call(self, name, return_type, arg_types, args):
        result = self._runtime_call(
            name, return_type, arg_types + [ir.PointerType(ir_i32)],
            args + [self.error_ptr])
        self.propagate_error()
        return result

    def _object_call(self, name, return_type, args, keywords=()):
        self.python_operations.add(name)
        arg_types = [arg.type for arg in args]
        address = object_callback_address(name, wrap_type(return_type), [wrap_type(ty) for ty in arg_types], keywords)
        pointer_type = ir.PointerType(ir.FunctionType(
            return_type, arg_types + [ir.PointerType(ir_i32)]))
        pointer = self.builder.inttoptr(ir.Constant(ir_i64, address), pointer_type)
        result = self.builder.call(pointer, args + [self.error_ptr])
        self.propagate_error()
        return result

    def _boxed_value(self, node):
        if isinstance(node, (core.LitStr, core.LitObject)):
            return self._literal_object(node.value)
        if isinstance(node, (core.LitInt, core.LitFloat, core.LitBool)):
            return self._literal_object(node.n)
        return self._box(self.visit(node), node.type)

    def _box(self, value, ty):
        if is_boxed(ty): return value
        if ty == void_t: return self._object_call('none', object_pointer, [])
        if is_array(ty):
            owner = self.builder.gep(value, [self.const(0, ir_i32), self.const(6, ir_i32)])
            return self.builder.load(owner)
        if is_tuple(ty):
            owner = self._tuple_owner(value, ty)
            existing = self.builder.load(owner)
            cached_block = self.builder.block
            create = self.new_block('box_tuple')
            done = self.new_block('tuple_object')
            missing = self.builder.icmp_unsigned('==', existing, ir.Constant(object_pointer, None))
            self.builder.cbranch(missing, create, done)
            self.set_block(create)
            items = self._object_call('list', object_pointer, [])
            for index, element in enumerate(ty.elements):
                address = self.builder.gep(value, [self.const(0, ir_i32), self.const(index, ir_i32)])
                item = self._box(self.builder.load(address), element)
                self._object_call('append', ir_void, [items, item])
            created = self._object_call('tuple', object_pointer, [items])
            self.builder.store(created, owner)
            created_block = self.builder.block
            self.builder.branch(done)
            self.set_block(done)
            result = self.builder.phi(object_pointer)
            result.add_incoming(existing, cached_block)
            result.add_incoming(created, created_block)
            return result
        if ty == bool_t: name = 'box_bool'
        elif is_integer(ty): name = 'box_int'
        elif is_float(ty): name = 'box_float'
        elif is_string(ty): name = 'box_str'
        else: raise CodegenError(f'cannot box {ty}')
        return self._object_call(name, object_pointer, [value])

    def visit_Expr(self, node): return self.visit(node.value)
    def visit_Noop(self, node): return None

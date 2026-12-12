import ast

from . import ast as core
from .errors import InferError
from .intrinsics import (LIST_INTEGER_METHODS, LIST_RETURNING_METHODS, MATH_INTRINSICS, SET_RETURNING_METHODS,
                         OBJECT_BUILTINS, OBJECT_CONSTRUCTORS, STRING_INTRINSICS,
                         STRING_PREDICATES, STRING_TRANSFORMS)
from .types import (BOXED_TYPES, FuncType, InstanceType, TupleType, bool_t, bytearray_t, bytes_t, can_widen,
                    complex_t, contains_array, dict_t,
                    double64_t, float32_t, int32_t, int64_t, is_array, is_integer,
                    is_boxable, is_boxed, is_numeric, is_string, is_truthy_type, is_tuple,
                    frozenset_t, list_t, memoryview_t, none_t, object_t, promote_numeric, range_t,
                    set_t, shape_t, slice_t, str_t, tuple_t, void_t)


_BOXED_BUILTINS = {'list': list_t, 'set': set_t, 'frozenset': frozenset_t,
                   'dict': dict_t, 'dict.fromkeys': dict_t,
                   'len': int64_t, 'ord': int64_t, 'sorted': list_t,
                   'bytes.fromhex': bytes_t, 'bytearray.fromhex': bytearray_t, 'int.from_bytes': object_t,
                   **{name: BOXED_TYPES[kind] for name, kind in OBJECT_CONSTRUCTORS.items()}}


def _tuple_like(ty):
    return is_tuple(ty) or ty == tuple_t


class UnderDetermined(InferError):
    pass


class TypeInferencer:
    """Infer one monomorphic specialization and annotate Core AST nodes in place."""

    def __init__(self, arg_types=None, registry=None, jit_resolver=None, reg_resolver=None):
        self.arg_types, self.registry = arg_types, registry or {}
        self.jit_resolver = jit_resolver
        self.reg_resolver = reg_resolver
        self.env, self.return_type, self.org_func_name = {}, None, None
        self.annotations = {}
        self.accumulators = set()
        self.recursive_calls = []
        self.loop_locals = set()

    def visit(self, node):
        method = getattr(self, f'visit_{type(node).__name__}', None)
        if method is None: raise InferError(f'no type rule for {type(node).__name__}', node)
        return method(node)

    def _coerce(self, actual, expected, node):
        if actual == expected: return expected
        if isinstance(actual, InstanceType) and isinstance(expected, InstanceType):
            if issubclass(actual.cls, expected.cls):
                return expected
        if can_widen(actual, expected): return expected
        if expected == void_t and actual == none_t: return expected
        if expected == object_t and actual == void_t: return expected
        if expected == object_t and (is_boxable(actual) or is_array(actual)): return expected
        if expected == tuple_t and is_tuple(actual): return expected
        if is_tuple(expected) and actual in (tuple_t, object_t): return expected
        if actual == object_t and (is_numeric(expected) or is_boxed(expected) or expected == str_t):
            return expected
        raise InferError(f'cannot use {actual} where {expected} is required', node)

    def _boxed_types(self, types, node):
        for ty in types:
            if not (is_boxable(ty) or is_array(ty)):
                raise InferError(f'cannot use {ty} as a Python object', node)

    def _join(self, left, right):
        if left == right: return left
        return object_t if is_boxable(left) and is_boxable(right) else None

    def _assignment_type(self, name, actual, expected, node):
        if expected is None: return actual
        if name not in self.annotations:
            common = self._join(actual, expected)
            if common is not None: return common
        return self._coerce(actual, expected, node)

    def _numeric(self, node, division=False):
        left, right = self.visit(node.args[0]), self.visit(node.args[1])
        common = promote_numeric(left, right)
        if common is None: raise InferError(f'{node.fn} requires numeric operands, got {left} and {right}', node)
        node.operand_type = common
        node.type = double64_t if division and is_integer(common) else common
        return node.type

    def visit_Fun(self, node):
        if node.python_features:
            raise InferError(f'{node.fname} uses the CPython backend', node)
        self.org_func_name = node.fname
        self.guarded = getattr(node, 'guarded', False)
        self.return_annotation = node.return_annotation
        if self.arg_types is None:
            if any(arg.annotation is None for arg in node.args):
                raise UnderDetermined('function arguments require a call specialization or annotations', node)
            self.arg_types = [arg.annotation for arg in node.args]
        if len(self.arg_types) != len(node.args): raise InferError('wrong number of arguments', node)
        # Python callbacks and mutable objects preclude restarting a kernel
        # when arithmetic overflows. Compute those integer expressions boxed.
        self.object_int = (self.guarded and not any(is_array(t) for t in self.arg_types)
                           and (any(is_boxed(t) for t in self.arg_types)
                                or any(isinstance(n, (ast.Attribute, ast.Subscript))
                                       or isinstance(n, ast.Call) and not (
                                           isinstance(n.func, ast.Name)
                                           and n.func.id in ('range', 'len', node.fname))
                                       for stmt in node.definition.body for n in ast.walk(stmt))))
        for arg, actual in zip(node.args, self.arg_types):
            if isinstance(actual, InstanceType) and isinstance(arg.annotation, InstanceType) and actual.cls is arg.annotation.cls:
                ty = actual
            elif is_array(actual) and arg.annotation == getattr(actual, 'a', None):
                ty = actual
            else:
                ty = self._coerce(actual, arg.annotation, arg) if arg.annotation else actual
            if is_array(ty) and any(isinstance(n, ast.Name) and n.id == arg.id
                                    and isinstance(n.ctx, ast.Store) for n in ast.walk(node.definition)):
                # Rebinding can change dtype, layout or ownership.
                ty = object_t
            arg.type, self.env[arg.id] = ty, ty
            if arg.annotation is not None:
                self.annotations[arg.id] = arg.annotation
        for stmt in node.body: self._visit_statement(stmt)
        if self.return_type is None: self.return_type = void_t
        if (isinstance(self.return_type, TupleType) and isinstance(node.return_annotation, TupleType)
                and self.return_type != node.return_annotation and object_t in self.return_type.elements
                and len(self.return_type.elements) == len(node.return_annotation.elements)):
            # A structural hint cannot determine the contents of dynamic members.
            self.return_type = object_t
        elif node.return_annotation and not (self.object_int and self.return_type == object_t
                                             and node.return_annotation == int64_t):
            self.return_type = self._coerce(self.return_type, node.return_annotation, node)
        if self.return_type != void_t and node.return_annotation != object_t and not self._always_returns(node.body):
            if node.return_annotation is not None:
                raise InferError('non-Void function has a path without return', node)
            self.return_type = object_t
        for call in self.recursive_calls:
            if call.type != self.return_type:
                raise InferError('recursive return type changed, add a return annotation', call)
        return FuncType(args=self.arg_types, return_type=self.return_type)

    def _always_returns(self, statements):
        for statement in statements:
            if isinstance(statement, list):
                if self._always_returns(statement): return True
            elif isinstance(statement, core.Return):
                return True
            elif isinstance(statement, (core.While, core.Loop, core.ForEach)) and (
                    self._always_returns(statement.orelse) and not self._can_break(statement.body)):
                return True
            elif isinstance(statement, core.While):
                if (isinstance(statement.test, core.LitBool) and statement.test.n
                        and self._always_returns(statement.body)
                        and not self._can_break(statement.body)):
                    return True
            elif isinstance(statement, (core.Break, core.Continue)):
                return False
            elif isinstance(statement, core.If):
                if statement.orelse and self._always_returns(statement.body) and self._always_returns(statement.orelse):
                    return True
        return False

    def _can_break(self, statements):
        for statement in statements:
            if isinstance(statement, core.Break):
                return True
            if isinstance(statement, (core.Loop, core.ForEach, core.While)):
                if self._can_break(statement.orelse):
                    return True
            elif isinstance(statement, core.If):
                if self._can_break(statement.body) or self._can_break(statement.orelse):
                    return True
        return False

    def _visit_statement(self, stmt):
        if isinstance(stmt, list):
            for item in stmt: self._visit_statement(item)
        else: self.visit(stmt)

    def visit_LitInt(self, node): node.type = node.literal_type or int64_t; return node.type
    def visit_LitFloat(self, node): node.type = node.literal_type or double64_t; return node.type
    def visit_LitBool(self, node): node.type = bool_t; return node.type
    def visit_LitStr(self, node): node.type = str_t; return node.type
    def visit_LitNone(self, node): node.type = none_t; return node.type

    def visit_LitObject(self, node):
        node.type = BOXED_TYPES.get(type(node.value), object_t)
        return node.type

    def visit_LitList(self, node):
        self._boxed_types([self.visit(item) for item in node.elements], node)
        node.type = list_t
        return node.type

    def visit_LitSet(self, node):
        self._boxed_types([self.visit(item) for item in node.elements], node)
        node.type = set_t
        return node.type

    def visit_LitDict(self, node):
        for entry in node.elements:
            if isinstance(entry, core.Starred):
                self._boxed_types([self.visit(entry)], entry)
            else:
                self._boxed_types([self.visit(item) for item in entry.elements], entry)
        node.type = dict_t
        return node.type

    def visit_Starred(self, node):
        node.type = self.visit(node.value)
        return node.type

    def visit_BlockExpr(self, node):
        before = self.env.copy()
        for statement in node.body:
            self._visit_statement(statement)
        node.type = self.visit(node.result)
        self.env = before
        return node.type

    def visit_Comprehension(self, node):
        if hasattr(node, 'batch'):
            iterable = node.body[1].iterable
            if is_boxable(self.visit(iterable)):
                node.batch_input = iterable
                node.type = object_t
                return node.type
        return self.visit_BlockExpr(node)

    def visit_Global(self, node):
        node.type = object_t
        return object_t

    def visit_JoinedStr(self, node):
        for part in node.parts:
            self.visit(part)
        node.type = str_t
        return str_t

    def visit_FormattedValue(self, node):
        self._boxed_types([self.visit(node.value)], node)
        if node.format_spec is not None:
            self.visit(node.format_spec)
        node.type = str_t
        return str_t

    def visit_LitTuple(self, node):
        elements = [self.visit(element) for element in node.elements]
        if any(isinstance(element, core.Starred) for element in node.elements):
            self._boxed_types(elements, node)
            node.type = tuple_t
        else:
            node.type = TupleType(elements)
        return node.type

    def visit_Var(self, node):
        if node.id not in self.env: raise InferError(f'unknown variable {node.id}', node)
        if node.id in self.loop_locals:
            node.check_bound = True
        node.type = self.env[node.id]; return node.type

    def visit_Assign(self, node):
        value_ty = self.visit(node.value); expected = node.annotation or self.env.get(node.ref)
        if contains_array(value_ty):
            value_ty = object_t
        if value_ty == void_t: raise InferError('cannot assign a Void value', node)
        if node.annotation is not None:
            self.annotations[node.ref] = node.annotation
        if (node.ref in self.accumulators and node.ref not in self.annotations
                and isinstance(node.value, core.Prim) and node.value.inplace
                and expected == int64_t and value_ty == double64_t):
            expected = double64_t
        node.type = self._assignment_type(node.ref, value_ty, expected, node)
        self.env[node.ref] = node.type

    def visit_NamedExpr(self, node):
        self.visit_Assign(node)
        return node.type

    def visit_UnpackAssign(self, node):
        value_ty = self.visit(node.value)
        node.boxed = (is_boxed(value_ty) or node.star is not None and is_boxable(value_ty)
                      or is_tuple(value_ty) and len(node.refs) != len(value_ty.elements))
        if node.boxed:
            source_types = [object_t] * len(node.refs)
            if node.star is not None:
                source_types[node.star] = list_t
        elif not is_tuple(value_ty):
            raise InferError('unpacking requires a tuple or an iterable Python object', node.value)
        else:
            source_types = list(value_ty.elements)
        node.source_types, node.ref_types = source_types, []
        for name, ty in zip(node.refs, source_types):
            target = self._assignment_type(name, ty, self.env.get(name), node)
            self.env[name] = target; node.ref_types.append(target)
        node.type = value_ty

    def visit_StoreIndex(self, node):
        array_ty = self.visit(node.value)
        if self._object_index(node, array_ty):
            self._boxed_subscript(node)
            node.type = self.visit(node.rhs)
            self._boxed_types([node.type], node.rhs)
            return
        if not is_array(array_ty): raise InferError('subscript assignment requires an array', node.value)
        for index in node.indices: self._coerce(self.visit(index), int64_t, index)
        rhs = self.visit(node.rhs)
        if array_ty.b == int32_t and rhs == int64_t:
            # NumPy checks the actual range before narrowing Python integers.
            node.boxed, node.type = True, rhs
            return
        node.type = self._coerce(rhs, array_ty.b, node.rhs)

    def visit_AugStoreIndex(self, node):
        array_ty = self.visit(node.value)
        if self._object_index(node, array_ty):
            self._boxed_subscript(node)
            self._boxed_types([self.visit(node.rhs)], node.rhs)
            node.type = object_t
            return
        if not is_array(array_ty): raise InferError('subscript assignment requires an array', node.value)
        for index in node.indices: self._coerce(self.visit(index), int64_t, index)
        rhs_ty = self.visit(node.rhs)
        if node.fn in core.BITWISE_OPS:
            node.operand_type = self._bitwise_type(array_ty.b, rhs_ty, node)
            node.type = self._coerce(node.operand_type, array_ty.b, node)
            return
        common = promote_numeric(array_ty.b, rhs_ty)
        if common is None: raise InferError(f'{node.fn} requires numeric operands', node)
        exponent = core.integer_constant_value(node.rhs) if node.fn == 'pow#' else None
        if node.fn == 'pow#' and is_integer(array_ty.b) and is_integer(rhs_ty) and exponent is None:
            raise InferError('integer power requires a constant exponent', node)
        result = double64_t if node.fn == 'div#' and is_integer(common) else common
        if node.fn == 'pow#' and exponent is not None and exponent < 0: result = double64_t
        node.operand_type = common
        node.type = self._coerce(result, array_ty.b, node)

    def _boxed_subscript(self, node):
        self._boxed_types([self.visit(index) for index in node.indices], node)

    def _object_index(self, node, ty):
        if is_array(ty) and (ty.ndim is not None and len(node.indices) != ty.ndim
                             or ty.storage and isinstance(node, (core.StoreIndex, core.AugStoreIndex))):
            node.boxed = True
            return True
        node.boxed = is_boxed(ty) or (is_array(ty) and any(
            isinstance(index, (core.Slice, core.LitNone, core.LitObject, core.LitList))
            or not is_integer(self.visit(index)) or index.type == bool_t
            for index in node.indices))
        return node.boxed

    def visit_Slice(self, node):
        for bound in (node.lower, node.upper, node.step):
            if bound is not None:
                self._boxed_types([self.visit(bound)], bound)
        node.type = object_t
        return node.type

    def visit_DeleteIndex(self, node):
        if not is_boxed(self.visit(node.value)):
            raise InferError('subscript deletion requires a Python object', node.value)
        self._boxed_subscript(node)
        return void_t

    def visit_Index(self, node):
        value_ty = self.visit(node.value)
        if self._object_index(node, value_ty):
            self._boxed_subscript(node)
            slicing = not node.tuple_key and isinstance(node.indices[0], core.Slice)
            node.type = value_ty if slicing and value_ty in (
                list_t, tuple_t, bytes_t, bytearray_t, memoryview_t, range_t) else object_t
            return node.type
        if is_tuple(value_ty):
            if not node.tuple_key:
                index = core.integer_constant_value(node.indices[0])
                if index is not None and -len(value_ty.elements) <= index < len(value_ty.elements):
                    node.tuple_index = index % len(value_ty.elements)
                    node.type = value_ty.elements[node.tuple_index]
                    return node.type
            self._boxed_subscript(node)
            node.boxed = True
            node.type = tuple_t if not node.tuple_key and isinstance(node.indices[0], core.Slice) else object_t
            return node.type
        if is_string(value_ty):
            if node.tuple_key or len(node.indices) != 1: raise InferError('string expects one index', node)
            index = node.indices[0]
            if isinstance(index, core.Slice):
                for bound in (index.lower, index.upper):
                    if bound is not None: self._coerce(self.visit(bound), int64_t, bound)
                if index.step is not None:
                    self._coerce(self.visit(index.step), int64_t, index.step)
                setattr(index, 'type', str_t); node.type = str_t; return str_t
            self._coerce(self.visit(index), int64_t, index); node.type = str_t; return str_t
        if value_ty == shape_t:
            if len(node.indices) != 1: raise InferError('shape expects one index', node)
            self._coerce(self.visit(node.indices[0]), int64_t, node.indices[0]); node.type = int64_t; return node.type
        if not is_array(value_ty): raise InferError('subscript requires an array', node.value)
        for index in node.indices: self._coerce(self.visit(index), int64_t, index)
        node.scalar_dtype = None
        if value_ty.ndim is not None and (value_ty.storage == 'u8' or not node.numeric_use):
            # Keep the original scalar at Python boundaries, including aliases,
            # tuple elements, method receivers and arguments to arbitrary calls.
            node.scalar_dtype = value_ty.storage or {
                int32_t: 'i4', int64_t: 'i8', float32_t: 'f4', double64_t: 'f8'}[value_ty.b]
            node.type = object_t
            return node.type
        node.type = value_ty.b; return node.type

    def _bitwise_type(self, left, right, node):
        if not is_integer(left) or not is_integer(right):
            raise InferError(f'{node.fn} requires integer operands', node)
        return bool_t if left == right == bool_t else promote_numeric(left, right)

    def visit_Prim(self, node):
        if node.fn in core.ARITHMETIC_OPS | core.BITWISE_OPS | {'neg#', 'pos#', 'not#'}:
            for arg in node.args:
                if isinstance(arg, core.Index):
                    arg.numeric_use = True
        if node.fn == 'shape#':
            actual = self.visit(node.args[0])
            if is_boxed(actual):
                node.type = object_t
                return node.type
            if not is_array(actual): raise InferError('shape requires an array', node)
            node.type = shape_t; return node.type
        if node.fn in core.ARITHMETIC_OPS | core.BITWISE_OPS | {'lshift#', 'rshift#', 'matmul#'}:
            left = self.visit(node.args[0]); right = self.visit(node.args[1])
            if (is_boxed(left) or is_boxed(right) or is_array(left) or is_array(right)
                    or _tuple_like(left) or _tuple_like(right) or node.fn in ('lshift#', 'rshift#', 'matmul#')):
                self._boxed_types([left, right], node)
                node.operand_type = object_t
                node.type = list_t if (
                    node.fn == 'add#' and left == list_t and (right == list_t or node.inplace)
                    or node.fn == 'mult#' and (
                        left == list_t and is_integer(right) or right == list_t and is_integer(left))
                ) else object_t
                if (node.fn in core.BITWISE_OPS | {'sub#'} and left in (set_t, frozenset_t)
                        and right in (set_t, frozenset_t)):
                    node.type = left
                if node.fn == 'bitor#' and left == dict_t and (right == dict_t or node.inplace):
                    node.type = dict_t
                if ((node.fn == 'add#' and _tuple_like(left) and _tuple_like(right))
                        or (node.fn == 'mult#' and (_tuple_like(left) or _tuple_like(right)))):
                    node.type = tuple_t
                if complex_t in (left, right) and node.fn in ('add#', 'sub#', 'mult#', 'div#', 'pow#'):
                    node.type = complex_t
                return node.type
            if (self.object_int and is_integer(left) and is_integer(right)
                    and node.fn in ('add#', 'sub#', 'mult#', 'pow#', 'floordiv#')):
                node.operand_type = node.type = object_t
                return object_t
            if node.fn in core.BITWISE_OPS:
                node.operand_type = node.type = self._bitwise_type(left, right, node)
                return node.type
            if node.fn == 'add#' and is_string(left) and is_string(right):
                node.operand_type = node.type = str_t; return str_t
            if node.fn == 'mult#' and ((is_string(left) and is_integer(right)) or
                                       (is_integer(left) and is_string(right))):
                node.operand_type = str_t; node.type = str_t; return str_t
            if node.fn == 'div#': return self._numeric(node, True)
            if node.fn == 'pow#':
                if right in (float32_t, double64_t):
                    # A negative base and non-integral exponent may yield complex.
                    node.operand_type = node.type = object_t
                    return node.type
                exponent = core.integer_constant_value(node.args[1])
                if is_integer(left) and is_integer(right) and exponent is None:
                    node.operand_type = node.type = object_t
                    return node.type
                common = promote_numeric(left, right)
                if common is None: raise InferError('pow requires numeric operands', node)
                node.operand_type = common
                node.type = double64_t if exponent is not None and exponent < 0 else common
                return node.type
            common = promote_numeric(left, right)
            if common is None: raise InferError(f'{node.fn} requires numeric operands, got {left} and {right}', node)
            node.operand_type = node.type = common; return common
        if node.fn in ('neg#', 'pos#', 'invert#'):
            ty = self.visit(node.args[0])
            if (is_boxed(ty) or is_array(ty) or node.fn == 'invert#' or ty == bool_t
                    or self.object_int and is_integer(ty)):
                node.operand_type = object_t
                node.type = complex_t if ty == complex_t and node.fn != 'invert#' else object_t
                return node.type
            if not is_numeric(ty): raise InferError('unary minus requires a numeric value', node)
            node.type = ty; return ty
        if node.fn == 'not#':
            ty = self.visit(node.args[0])
            if not is_truthy_type(ty): raise InferError('not requires a scalar value', node)
            node.type = object_t if is_boxed(ty) else bool_t
            return node.type
        if node.fn in ('and#', 'or#'):
            left, right = self.visit(node.args[0]), self.visit(node.args[1])
            if left == right == bool_t:
                node.operand_type = node.type = bool_t
                return bool_t
            if is_boxed(left) or is_boxed(right) or _tuple_like(left) or _tuple_like(right):
                self._boxed_types([left, right], node)
                node.operand_type = node.type = self._join(left, right) or object_t
                return node.type
            if is_string(left) and is_string(right):
                node.operand_type = node.type = str_t; return str_t
            if is_tuple(left) and left == right:
                node.operand_type = node.type = left; return left
            self._boxed_types([left, right], node)
            node.operand_type = node.type = left if left == right else object_t
            return node.type
        raise InferError(f'unknown primitive {node.fn}', node)

    def visit_Compare(self, node):
        left = self.visit(node.left)
        boxed_comparison = False
        for op, comparator in zip(node.ops, node.comparators):
            right = self.visit(comparator)
            if (is_boxed(left) or is_boxed(right) or is_array(left) or is_array(right)
                    or _tuple_like(left) or _tuple_like(right)):
                self._boxed_types([left, right], node)
                boxed_comparison = True
                left = right
                continue
            if op in ('is#', 'isnot#'):
                if bool_t in (left, right):
                    node.box_pattern = boxed_comparison = True
                    left = right
                    continue
                raise InferError('identity comparison requires a boxed value', node)
            if op in core.MEMBERSHIP_OPS:
                if not (is_string(left) and is_string(right)):
                    raise InferError(f'{op} requires string operands', node)
                left = right
                continue
            if not (is_string(left) and is_string(right)) and promote_numeric(left, right) is None:
                if op in ('eq#', 'ne#'):
                    node.box_pattern = boxed_comparison = True
                    left = right
                    continue
                raise InferError(f'{op} requires comparable values of compatible types', node)
            left = right
        node.type = object_t if boxed_comparison else bool_t
        return node.type

    def visit_If(self, node):
        test_ty = self.visit(node.test)
        if not is_truthy_type(test_ty): raise InferError(f'cannot use {test_ty} as a condition', node.test)
        before = self.env.copy()
        for stmt in node.body: self._visit_statement(stmt)
        body_env = self.env.copy(); self.env = before.copy()
        for stmt in node.orelse: self._visit_statement(stmt)
        else_env = self.env.copy()
        if self._always_returns(node.body):
            self.env = else_env
            return
        if self._always_returns(node.orelse):
            self.env = body_env
            return
        merged = before.copy()
        conditional = body_env.keys() ^ else_env.keys()
        self.loop_locals.update(conditional)
        merged.update(dict.fromkeys(conditional, object_t))
        for name in body_env.keys() & else_env.keys():
            left, right = body_env[name], else_env[name]
            common = self._join(left, right)
            if common is None:
                raise InferError(f'incompatible branch types for {name}: {left} and {right}', node)
            if common != object_t or left != right:
                self._retarget_assignments(node.body, name, common)
                self._retarget_assignments(node.orelse, name, common)
            merged[name] = common
        self.env = merged

    def visit_IfExp(self, node):
        test_type = self.visit(node.test)
        if not is_truthy_type(test_type):
            raise InferError(f'cannot use {test_type} as a condition', node.test)
        left, right = self.visit(node.body), self.visit(node.orelse)
        node.type = self._join(left, right)
        if is_array(left) and is_array(right):
            node.type = object_t
        if node.type in (None, void_t, shape_t) or is_array(node.type):
            raise InferError(f'incompatible conditional expression types {left} and {right}', node)
        return node.type

    def _retarget_assignments(self, statements, name, target):
        for statement in statements:
            if isinstance(statement, list):
                self._retarget_assignments(statement, name, target)
            elif isinstance(statement, core.Assign) and statement.ref == name:
                statement.type = target
            elif isinstance(statement, core.UnpackAssign) and name in statement.refs:
                statement.ref_types[statement.refs.index(name)] = target
            elif isinstance(statement, (core.If, core.While, core.Loop, core.ForEach)):
                self._retarget_assignments(statement.body, name, target)
                self._retarget_assignments(statement.orelse, name, target)

    def visit_While(self, node):
        def test():
            test_ty = self.visit(node.test)
            if not is_truthy_type(test_ty):
                raise InferError(f'cannot use {test_ty} as a condition', node.test)
        self._loop_body(node, test=test)

    def visit_Loop(self, node):
        if core.integer_constant_value(node.step) == 0:
            raise InferError('range() arg 3 must not be zero', node.step)
        for value in (node.begin, node.end, node.step): self._coerce(self.visit(value), int64_t, value)
        self._loop_body(node, int64_t)

    def visit_ForEach(self, node):
        iterable = self.visit(node.iterable)
        if is_array(iterable):
            node.row_iteration = iterable.ndim not in (None, 1) or iterable.storage == 'u8'
            item_type = object_t if node.row_iteration else iterable.b
        elif is_string(iterable): item_type = str_t
        elif is_boxed(iterable) or is_tuple(iterable): item_type = object_t
        else: raise InferError('for iteration requires an array, string, or iterable Python object', node.iterable)
        self._loop_body(node, item_type)

    def _loop_body(self, node, item_type=None, test=None):
        # A local can become boxed on a back edge, e.g. total += item in a
        # mixed numeric list. Iterate to a stable set of boxed locals.
        before = self.env.copy()
        entry = before.copy()
        return_type = self.return_type
        while True:
            self.env = entry.copy()
            self.return_type = return_type
            if test is not None:
                test()
            if item_type is not None:
                name = node.var.id
                target = self._coerce(item_type, self.annotations[name], node.var) if name in self.annotations else item_type
                self.env[name] = node.var.type = target
                node.item_type = item_type
            outer = self.accumulators
            self.accumulators = set(entry)
            for stmt in node.body:
                self._visit_statement(stmt)
            self.accumulators = outer
            promotions = {}
            for name, current in entry.items():
                updated = self.env[name]
                joined = self._join(current, updated)
                if current == int64_t and updated == double64_t and name != getattr(getattr(node, 'var', None), 'id', None):
                    joined = double64_t
                if joined != current and joined in (object_t, double64_t):
                    promotions[name] = joined
            if not promotions:
                break
            entry.update(promotions)
        # Locals introduced in the loop can be read after a nonempty loop.
        # Only allocate a boundness check if such a name is actually loaded.
        introduced = self.env.keys() - before.keys()
        self.loop_locals.update(introduced)
        self.env = entry.copy()
        self.env.update(dict.fromkeys(introduced, object_t))
        for stmt in node.orelse:
            self._visit_statement(stmt)
        if self._can_break(node.body):
            self.loop_locals.update(self.env.keys() - before.keys())

    def visit_Return(self, node):
        value_ty = void_t if node.value is None else self.visit(node.value)
        if self.return_annotation and is_numeric(self.return_annotation) and is_numeric(value_ty):
            value_ty = self._coerce(value_ty, self.return_annotation, node)
        if self.return_annotation == object_t or contains_array(value_ty):
            value_ty = self._coerce(value_ty, object_t, node)
        if self.return_type is None:
            self.return_type = value_ty
        elif self.return_type != value_ty:
            if value_ty == void_t and self.return_type == none_t or self.return_type == void_t and value_ty == none_t:
                common = none_t
            elif value_ty == void_t and is_boxable(self.return_type) or self.return_type == void_t and is_boxable(value_ty):
                common = object_t
            else:
                common = self._join(self.return_type, value_ty)
            if common is None:
                raise InferError(f'incompatible return types {self.return_type} and {value_ty}', node)
            self.return_type = common

    def visit_CallFunc(self, node):
        arg_types = [self.visit(arg) for arg in node.args]
        name = node.fn.id
        if (name in ('min', 'max') and len(arg_types) >= 2 and is_numeric(arg_types[0])
                and all(t == arg_types[0] for t in arg_types)):
            node.type = arg_types[0]
            return node.type
        if name in STRING_INTRINSICS and is_boxed(arg_types[0]):
            self._boxed_types(arg_types, node)
            node.object_runtime = f'method:{name[4:]}'
            node.type = object_t
            return node.type
        always_boxed = {'list', 'set', 'frozenset', 'enumerate', 'zip', 'reversed', 'min', 'max',
                        'iter', 'next', 'hash', 'int', 'float', 'str', 'bool'} | OBJECT_CONSTRUCTORS.keys() | OBJECT_BUILTINS.keys()
        native_builtin = {
            'len': lambda: len(arg_types) == 1 and (is_string(arg_types[0])
                                                   or is_array(arg_types[0]) or is_tuple(arg_types[0])),
            'abs': lambda: len(arg_types) == 1 and is_numeric(arg_types[0]),
            'ord': lambda: arg_types == [str_t],
            'chr': lambda: len(arg_types) == 1 and is_integer(arg_types[0]),
            'sum': lambda: len(arg_types) == 1 and is_array(arg_types[0]),
            'any': lambda: len(arg_types) == 1 and is_array(arg_types[0]),
            'all': lambda: len(arg_types) == 1 and is_array(arg_types[0]),
        }.get(name)
        if (name in always_boxed or native_builtin is not None and not native_builtin()
                or self.guarded and name in ('sum', 'all', 'any') and is_array(arg_types[0])):
            self._boxed_types(arg_types, node)
            node.object_runtime = name
            node.type = _BOXED_BUILTINS.get(name, object_t)
            return node.type
        if node.fn.id == 'len':
            node.type = int64_t; return int64_t
        if node.fn.id == 'abs':
            node.type = int64_t if arg_types[0] == bool_t else arg_types[0]
            return node.type
        if node.fn.id == 'ord':
            node.type = int64_t; return int64_t
        if node.fn.id == 'chr':
            node.type = str_t; return str_t
        if node.fn.id in MATH_INTRINSICS:
            if len(arg_types) != 1 or not is_numeric(arg_types[0]):
                raise InferError(f'{node.fn.id} expects one numeric argument', node)
            node.operand_type = double64_t
            node.type = bool_t if node.fn.id in ('math.isnan', 'math.isinf', 'math.isfinite') else double64_t
            return node.type
        if node.fn.id in ('sum', 'any', 'all'):
            element = arg_types[0].b
            if node.fn.id in ('any', 'all'):
                node.type = bool_t
            elif arg_types[0].storage == 'u8':
                node.type = object_t
            elif element in (int32_t, bool_t):
                node.type = int64_t
            elif element == float32_t:
                node.type = double64_t
            else:
                node.type = element
            return node.type
        if node.fn.id in STRING_INTRINSICS and node.fn.id in ('str.startswith', 'str.endswith'):
            if arg_types != [str_t, str_t]: raise InferError(f'{node.fn.id[4:]} expects one string argument', node)
            node.type = bool_t; return bool_t
        if node.fn.id in STRING_INTRINSICS and node.fn.id in ('str.find', 'str.count'):
            if arg_types != [str_t, str_t]: raise InferError(f'{node.fn.id[4:]} expects one string argument', node)
            node.type = int64_t; return int64_t
        if node.fn.id in STRING_TRANSFORMS:
            if arg_types != [str_t]: raise InferError(f'{node.fn.id[4:]} expects no arguments', node)
            node.type = str_t; return str_t
        if node.fn.id == 'str.replace':
            if arg_types != [str_t, str_t, str_t]:
                raise InferError('replace expects two string arguments', node)
            node.type = str_t; return str_t
        if node.fn.id in STRING_PREDICATES:
            if arg_types != [str_t]: raise InferError(f'{node.fn.id[4:]} expects no arguments', node)
            node.type = bool_t; return bool_t
        if node.fn.id == self.org_func_name:
            if arg_types != self.arg_types:
                raise InferError('recursive call changes argument types', node)
            node.type = self.return_annotation or self.return_type or object_t
            self.recursive_calls.append(node)
            return node.type
        if self.jit_resolver is not None:
            signature, symbol = self.jit_resolver(node.fn.id, arg_types)
            if callable(symbol):
                self._boxed_types(arg_types, node)
                node.jit_callable = symbol
                node.type = object_t
                return node.type
            if signature is not None:
                node.jit_signature, node.jit_symbol = signature, symbol
                node.type = signature.return_type; return node.type
        if self.reg_resolver is not None:
            signature, registration_id = self.reg_resolver(node.fn.id)
            if signature is not None:
                if len(signature.args) != len(arg_types): raise InferError('wrong number of callback arguments', node)
                for actual, expected in zip(arg_types, signature.args): self._coerce(actual, expected, node)
                node.registered_id = registration_id
                node.type = signature.return_type; return node.type
        signature = self.registry.get(node.fn.id)
        if signature is None: raise InferError(f'function {node.fn.id!r} is not registered', node)
        if len(signature.args) != len(arg_types): raise InferError('wrong number of callback arguments', node)
        for actual, expected in zip(arg_types, signature.args): self._coerce(actual, expected, node)
        node.type = signature.return_type; return node.type

    def visit_MethodCall(self, node):
        value_type = self.visit(node.value) if node.value is not None else None
        args = [self.visit(arg) for arg in node.args]
        keywords = [self.visit(arg) for arg in node.keyword_values]
        name = f'str.{node.name}'
        node.native_string = False
        if value_type == str_t and not keywords and name in STRING_INTRINSICS:
            arity = 0 if name in STRING_TRANSFORMS | STRING_PREDICATES else 2 if node.name == 'replace' else 1
            if args == [str_t] * arity and not any(isinstance(arg, core.Starred) for arg in node.args):
                node.native_string = True
                if name in STRING_TRANSFORMS or node.name == 'replace': node.type = str_t
                elif name in STRING_PREDICATES or node.name in ('startswith', 'endswith'): node.type = bool_t
                else: node.type = int64_t
                return node.type
        if value_type is not None and not is_boxable(value_type):
            raise InferError(f'{node.name} requires a Python object', node.value)
        self._boxed_types(args + keywords, node)
        if node.value is None:
            node.type = _BOXED_BUILTINS.get(node.name, object_t)
        elif (node.name in LIST_RETURNING_METHODS and value_type == list_t
              or node.name in SET_RETURNING_METHODS and value_type in (set_t, frozenset_t)
              or node.name in ('copy', 'fromkeys') and value_type == dict_t):
            node.type = value_type
        elif node.name in LIST_INTEGER_METHODS and value_type == list_t:
            node.type = int64_t
        else:
            node.type = object_t
        return node.type

    def visit_Invoke(self, node):
        self._boxed_types([self.visit(node.value), *map(self.visit, node.args),
                           *map(self.visit, node.keyword_values)], node)
        node.type = object_t
        return object_t

    def visit_Attribute(self, node):
        value_type = self.visit(node.value)
        if not is_boxable(value_type):
            raise InferError(f'{node.name} requires a Python object', node.value)
        node.type = object_t
        if isinstance(value_type, InstanceType):
            node.type = dict(value_type.fields).get(node.name, object_t)
        return node.type

    def visit_StoreAttribute(self, node):
        self._boxed_types([self.visit(node.value), self.visit(node.rhs)], node)
        return void_t

    def visit_Assert(self, node):
        test = self.visit(node.test)
        if not is_truthy_type(test):
            raise InferError(f'cannot use {test} as an assertion', node)
        if node.message is not None:
            self._boxed_types([self.visit(node.message)], node.message)
        return void_t

    def visit_Expr(self, node): return self.visit(node.value)
    def visit_Noop(self, node): return void_t
    def visit_Break(self, node): return void_t
    def visit_Continue(self, node): return void_t

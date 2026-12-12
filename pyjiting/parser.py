import ast
import builtins
import copy
import inspect
import math
import types
import typing
import numpy as np
from collections.abc import Callable
from textwrap import dedent

from . import ast as core
from . import patterns, regions
from .errors import CompileError
from .intrinsics import (DICT_METHODS, FRAME_BUILTINS, FUNCTION_INTRINSICS, LIST_METHODS,
                         MATH_CONSTANTS, MATH_FUNCTIONS, OBJECT_BUILTINS,
                         OBJECT_CLASS_METHODS, OBJECT_CONSTRUCTORS, OBJECT_METHODS,
                         SET_METHODS)
from .types import (BOXED_TYPES, InstanceType, TupleType, bool_t, dict_t, double64_t, float32_t,
                    frozenset_t, int32_t, int64_t, list_t, none_t, object_t, set_t, str_t,
                    tuple_t, user_class, void_t)


_CONTAINER_HINTS = {
    **{kind.__name__: ty for kind, ty in BOXED_TYPES.items()},
    'List': list_t, 'Set': set_t, 'FrozenSet': frozenset_t, 'Dict': dict_t, 'Tuple': tuple_t,
}
_BOXED_METHODS = LIST_METHODS | SET_METHODS | DICT_METHODS
_TYPE_NAMES = {kind.__name__: kind for kind in (*BOXED_TYPES, int, float, bool, str, object)}
_PYTHON_STATEMENTS = (
    ast.AsyncFor, ast.AsyncFunctionDef, ast.AsyncWith, ast.Await,
    ast.ClassDef, ast.FunctionDef, ast.GeneratorExp, ast.Global, ast.Import,
    ast.ImportFrom, ast.Lambda, ast.Nonlocal, ast.Try,
    ast.TryStar, ast.TypeAlias, ast.With, ast.Yield, ast.YieldFrom,
)


def get_type_hint(annotation):
    """Map supported syntax or evaluated annotations to a Core scalar type."""
    if annotation is None:
        return None
    if isinstance(annotation, str):
        try:
            annotation = ast.parse(annotation, mode='eval').body
        except SyntaxError:
            return None
    if annotation is int:
        return int64_t
    if annotation is float:
        return double64_t
    if annotation is bool:
        return bool_t
    if annotation is str:
        return str_t
    if annotation is object or annotation is typing.Any:
        return object_t
    if isinstance(annotation, typing.TypeVar):
        return object_t
    if user_class(annotation):
        return InstanceType(annotation)
    origin = typing.get_origin(annotation)
    for python_type, container_type in BOXED_TYPES.items():
        if annotation is python_type or origin is python_type and origin is not tuple:
            return container_type
    if origin in (typing.Literal, typing.Annotated, typing.get_origin(typing.Sequence),
                  typing.get_origin(typing.Mapping), typing.get_origin(typing.Iterable)):
        return object_t
    if origin in (types.UnionType, typing.Union):
        return object_t if all(get_type_hint(member) is not None for member in typing.get_args(annotation)) else None
    if annotation is Callable or origin is Callable:
        return object_t
    if origin is tuple:
        args = typing.get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple_t if get_type_hint(args[0]) is not None else None
        elements = [get_type_hint(arg) for arg in args]
        return TupleType(elements) if all(element is not None for element in elements) else None
    name = getattr(annotation, '__name__', None)
    if name is not None:
        return {'int32': int32_t, 'int64': int64_t, 'float32': float32_t,
                'float64': double64_t, 'bool_': bool_t}.get(name)
    if isinstance(annotation, ast.Name):
        return {'int': int64_t, 'int64': int64_t, 'int32': int32_t,
                'float': double64_t, 'float64': double64_t, 'float32': float32_t,
                'bool': bool_t, 'str': str_t, 'None': none_t, **_CONTAINER_HINTS,
                'Callable': object_t, 'Any': object_t, 'object': object_t}.get(annotation.id)
    if isinstance(annotation, ast.Constant) and annotation.value is None:
        return none_t
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return object_t if all(get_type_hint(member) is not None for member in
                               (annotation.left, annotation.right)) else None
    if isinstance(annotation, ast.Attribute):
        if isinstance(annotation.value, ast.Name) and annotation.value.id == 'typing':
            return _CONTAINER_HINTS.get(annotation.attr, object_t if annotation.attr == 'Any' else None)
        return {'int32': int32_t, 'int64': int64_t, 'float32': float32_t,
                'float64': double64_t, 'bool_': bool_t}.get(annotation.attr)
    if isinstance(annotation, ast.Subscript):
        name = getattr(annotation.value, 'id', getattr(annotation.value, 'attr', None))
        members = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
        if name in ('Literal', 'Annotated', 'Sequence', 'Mapping', 'Iterable'):
            return object_t
        if name in ('Optional', 'Union'):
            return object_t if all(get_type_hint(member) is not None for member in members) else None
        container = get_type_hint(annotation.value)
        if container == tuple_t:
            if len(members) == 2 and isinstance(members[1], ast.Constant) and members[1].value is Ellipsis:
                return tuple_t if get_type_hint(members[0]) is not None else None
            hints = [get_type_hint(member) for member in members]
            return TupleType(hints) if all(hint is not None for hint in hints) else None
        if container in (list_t, set_t, frozenset_t, dict_t):
            return container
    if isinstance(annotation, ast.Subscript) and (
        isinstance(annotation.value, ast.Name) and annotation.value.id == 'Callable'
        or isinstance(annotation.value, ast.Attribute) and annotation.value.attr == 'Callable'
    ):
        return object_t
    return None


def is_dynamic_array_annotation(annotation):
    """Return whether an annotation deliberately defers ndarray dtype to a call."""
    if isinstance(annotation, str):
        try:
            annotation = ast.parse(annotation, mode='eval').body
        except SyntaxError:
            return False
    if typing.get_origin(annotation) in (np.ndarray, np.typing.NDArray):
        return True
    if isinstance(annotation, ast.Subscript):
        return getattr(annotation.value, 'attr', getattr(annotation.value, 'id', None)) in ('NDArray', 'ndarray')
    if isinstance(annotation, ast.Attribute):
        return annotation.attr in ('ndarray', 'NDArray')
    return getattr(annotation, '__name__', None) == 'ndarray'


class ASTVisitor(ast.NodeVisitor):
    def __init__(self, mode='native', *, allow_fallback=False, guarded=False):
        self.guarded = guarded
        self.python_mode = mode == 'python'
        self.allow_fallback = allow_fallback or self.python_mode

    def __call__(self, source, *, namespace=None):
        self._evaluated_annotations = {}
        self._constants = {}
        self._bindings = {}
        self._local_names = set()
        self._comp_locals = {}
        self._temporary_count = 0
        self._loop_depth = 0
        self._closure_cells = {}
        self._namespace = namespace if namespace is not None else {}
        self._source_namespace = isinstance(source, str) and namespace is not None
        if isinstance(source, (types.FunctionType, types.LambdaType, types.ModuleType)):
            if isinstance(source, (types.FunctionType, types.LambdaType)):
                try:
                    self._evaluated_annotations = inspect.get_annotations(source, eval_str=not self.guarded)
                except (NameError, TypeError, ValueError):
                    # The source AST remains useful when a forward reference cannot
                    # be resolved in the function's defining module.
                    self._evaluated_annotations = {}
                self._closure_cells = dict(zip(source.__code__.co_freevars, source.__closure__ or ()))
                self._namespace = source.__globals__
                self._bindings = {name: self._namespace[name] for name in source.__code__.co_names
                                  if name in self._namespace}
                for name, cell in self._closure_cells.items():
                    try:
                        self._bindings[name] = cell.cell_contents
                    except ValueError:
                        # A method's __class__ cell is empty until the class is created.
                        pass
                self._constants = self._bindings.copy()
            try:
                source = dedent(inspect.getsource(source))
            except (OSError, TypeError) as error:
                name = getattr(source, '__qualname__', repr(source))
                raise CompileError(
                    f'cannot retrieve source for {name!r}; use jit.from_source(...) '
                    'for dynamic functions') from error
        elif isinstance(source, str):
            source = dedent(source)
        else:
            raise CompileError(f'expected function or source string, got {type(source).__name__}')
        return self.visit(ast.parse(source))

    def visit_Module(self, node):
        functions = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(functions) != 1:
            raise CompileError('source must contain exactly one function', node)
        definition = functions[0]
        self._imports = {
            alias.asname or alias.name.split('.')[0]
            for item in node.body if isinstance(item, (ast.Import, ast.ImportFrom))
            for alias in item.names
        }
        try:
            working = definition
            if not self.python_mode and isinstance(definition.body[0], ast.FunctionDef):
                working = regions.inline_local(copy.deepcopy(definition))
            function = self._visit_function(working)
        except CompileError as error:
            if not self.allow_fallback:
                raise
            function = core.Fun(definition.name, [], [], source=definition)
            function.python_features = ('frontend fallback',)
            setattr(function, 'frontend_error', error)
        function.mode = 'python' if self.python_mode else 'native'
        function.definition = definition
        function.source_imports = [item for item in node.body if isinstance(item, (ast.Import, ast.ImportFrom))]
        function.closure_cells = self._closure_cells
        return function

    def _visit_function(self, node):
        positional = [*node.args.posonlyargs, *node.args.args]
        parameters = [*positional, *filter(None, (node.args.vararg,)),
                      *node.args.kwonlyargs, *filter(None, (node.args.kwarg,))]
        cleanup = None
        if not self.python_mode and isinstance(node, ast.FunctionDef):
            cleanup = regions.terminal_cleanup(node, self._namespace, self._closure_cells, parameters)
        prefix = node.body[:-1] if cleanup else node.body
        self._local_names = {arg.arg for arg in parameters}
        # Comprehension targets belong to their own scope.
        def local_assignments(item):
            if isinstance(item, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return
            if isinstance(item, (ast.MatchAs, ast.MatchStar)) and item.name:
                self._local_names.add(item.name)
            if isinstance(item, ast.MatchMapping) and item.rest:
                self._local_names.add(item.rest)
            if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
                self._local_names.add(item.id)
            for child in ast.iter_child_nodes(item):
                local_assignments(child)

        for statement in node.body:
            local_assignments(statement)
        self._function_name = node.name
        self._direct_positional_count = len(positional) if len(parameters) == len(positional) else None
        python_features = set()
        if isinstance(node, ast.AsyncFunctionDef):
            python_features.add('AsyncFunctionDef')
        if node.type_params:
            python_features.add('type parameters')
        self._reductions = {}
        self._inline_lambdas = set()
        for statement in prefix:
            for item in ast.walk(statement):
                if (not self.python_mode and isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
                        and item.func.id in ('sum', 'any', 'all') and self._is_builtin(item.func.id)
                        and item.func.id not in self._local_names and len(item.args) == 1 and not item.keywords
                        and isinstance(item.args[0], ast.GeneratorExp) and len(item.args[0].generators) == 1
                        and not item.args[0].generators[0].is_async):
                    generator = item.args[0]
                    if item.func.id != 'sum' or self._can_lower_sum(generator):
                        self._reductions[generator] = item.func.id
                if isinstance(item, ast.Call) and isinstance(item.func, ast.Lambda):
                    signature = item.func.args
                    if (not item.keywords and not signature.defaults and not signature.kwonlyargs
                            and not signature.vararg and not signature.kwarg
                            and len(signature.posonlyargs) + len(signature.args) == len(item.args)
                            and not any(isinstance(a, ast.Starred) for a in item.args)
                            and not any(isinstance(a, ast.NamedExpr) for a in ast.walk(item.func))):
                        self._inline_lambdas.add(item.func)
                if isinstance(item, ast.Lambda) and item in self._inline_lambdas:
                    continue
                if isinstance(item, ast.Import) and all('.' not in alias.name for alias in item.names):
                    self._local_names.update(alias.asname or alias.name for alias in item.names)
                    continue
                if isinstance(item, ast.GeneratorExp) and item in self._reductions:
                    continue
                if isinstance(item, ast.Raise) and (item.exc is None or item.cause is not None):
                    python_features.add('Raise')
                if isinstance(item, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.BoolOp,
                                     ast.IfExp, ast.Compare)) and any(isinstance(n, ast.NamedExpr) for n in ast.walk(item)):
                    # A skipped assignment can introduce a genuinely unbound name.
                    if not isinstance(item, ast.Compare) or len(item.ops) > 1:
                        python_features.add('conditional expression binding')
                if isinstance(item, _PYTHON_STATEMENTS):
                    python_features.add(type(item).__name__)
                elif (isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
                      and item.id in FRAME_BUILTINS and self._is_builtin(item.id)):
                    python_features.add(item.id)
                elif isinstance(item, (ast.Attribute, ast.Name)) and isinstance(item.ctx, ast.Del):
                    python_features.add('del name or attribute')
                elif isinstance(item, ast.Match) and not all(
                        patterns.supported(case.pattern) for case in item.cases):
                    python_features.add('Match')
                elif isinstance(item, ast.AnnAssign) and item.value is None:
                    python_features.add('annotation without a value')
        if python_features:
            function = core.Fun(node.name, [core.Var(arg.arg, source=arg) for arg in parameters], [], source=node)
            function.python_features = tuple(sorted(python_features))
            return function
        args = []
        for arg in parameters:
            if self.python_mode:
                args.append(core.Var(arg.arg, object_t, arg))
                continue
            if arg is node.args.vararg or arg is node.args.kwarg:
                args.append(core.Var(arg.arg, tuple_t if arg is node.args.vararg else dict_t, arg))
                continue
            annotation = self._evaluated_annotations.get(arg.arg, arg.annotation)
            if arg.annotation is not None and annotation is None:
                annotation = type(None)
            hint = self._annotation(annotation)
            if arg.annotation is not None and hint is None and not is_dynamic_array_annotation(annotation):
                raise CompileError(f'unsupported annotation for {arg.arg}', arg.annotation)
            args.append(core.Var(arg.arg, hint, arg))
        return_annotation = self._evaluated_annotations.get('return', node.returns)
        if node.returns is not None and return_annotation is None:
            return_annotation = type(None)
        hint = self._annotation(return_annotation)
        if is_dynamic_array_annotation(return_annotation):
            hint = object_t
        if node.returns is not None and hint is None:
            raise CompileError('unsupported return annotation', node.returns)
        body = [self.visit(stmt) for stmt in prefix]
        if cleanup:
            helper, inputs = cleanup
            tail = node.body[-1]
            call = core.Invoke(core.LitObject(helper, tail),
                               [core.Var(name, source=tail) for name in inputs], [], [], tail)
            body.append(core.Return(call, tail))
        function = core.Fun(node.name, args, body, void_t if hint == none_t else hint, node)
        function.direct_positional_count = self._direct_positional_count
        return function

    def _annotation(self, annotation):
        if self.python_mode:
            return object_t
        if isinstance(annotation, ast.Name) and isinstance(self._namespace.get(annotation.id), typing.TypeVar):
            return object_t
        name = annotation.id if isinstance(annotation, ast.Name) else annotation
        if isinstance(name, str) and user_class(self._namespace.get(name)):
            return InstanceType(self._namespace[name])
        return get_type_hint(annotation)

    def _literal_pattern(self, pattern):
        if isinstance(pattern, ast.MatchAs):
            return pattern.name is None and pattern.pattern is None
        if isinstance(pattern, ast.MatchOr):
            return all(self._literal_pattern(p) for p in pattern.patterns)
        return isinstance(pattern, (ast.MatchValue, ast.MatchSingleton))

    def _pattern_condition(self, subject, pattern):
        if isinstance(pattern, ast.MatchAs):
            return core.LitBool(True, pattern)
        if isinstance(pattern, ast.MatchOr):
            conditions = [self._pattern_condition(subject, p) for p in pattern.patterns]
            result = conditions[0]
            for condition in conditions[1:]:
                result = core.Prim('or#', [result, condition], pattern)
            return result
        value = core.Var(subject, source=pattern)
        if isinstance(pattern, ast.MatchSingleton):
            return core.Compare(value, ['is#'], [core.LitObject(pattern.value, pattern)], pattern)
        condition = core.Compare(value, ['eq#'], [self.visit(pattern.value)], pattern)
        condition.literal_pattern = True
        return condition

    def _structural_match(self, node):
        # One subject evaluation and one probe per attempted case. Keep guard
        # bindings visible to the case body even when a guard rejects a match.
        subject, done = self._temporary('subject'), self._temporary('matched')
        statements: list[core.Node] = [core.Assign(subject, self.visit(node.subject), object_t, node),
                      core.Assign(done, core.LitBool(False, node), source=node)]
        for case in node.cases:
            probe, names = patterns.compile_pattern(case.pattern)
            key = self._temporary('captures')
            call = core.Invoke(core.LitObject(probe, node), [core.Var(subject)], [], [], node)
            attempt = core.Assign(key, call, source=node)
            success = core.Compare(core.Var(key), ['isnot#'], [core.LitNone(node)], node)
            bindings = [core.Assign(name, core.Index(core.Var(key), [core.LitInt(j)], node), source=node)
                        for j, name in enumerate(names)]
            body = [core.Assign(done, core.LitBool(True), source=node), *(self.visit(s) for s in case.body)]
            if case.guard is not None:
                body = [core.If(self.visit(case.guard), body, [], node)]
            matched = core.If(success, bindings + body, [], node)
            pending = core.Prim('not#', [core.Var(done)], node)
            statements.append(core.If(pending, [attempt, matched], [], node))
        return statements

    def visit_Match(self, node):
        if any(not self._literal_pattern(case.pattern) for case in node.cases):
            return self._structural_match(node)
        subject = self._temporary('subject')
        assign = core.Assign(subject, self.visit(node.subject), source=node)
        otherwise = []
        for case in reversed(node.cases):
            body = [self.visit(stmt) for stmt in case.body]
            if isinstance(case.pattern, ast.MatchAs) and case.guard is None:
                otherwise = body
                continue
            test = self._pattern_condition(subject, case.pattern)
            if case.guard is not None:
                test = core.Prim('and#', [test, self.visit(case.guard)], case.pattern)
            otherwise = [core.If(test, body, otherwise, case.pattern)]
        return [assign, *otherwise]

    def visit_NamedExpr(self, node):
        return core.NamedExpr(node.target.id, self.visit(node.value), source=node)

    def visit_Raise(self, node):
        assert node.exc is not None
        from .object_runtime import raise_exception
        return core.Expr(core.Invoke(core.LitObject(raise_exception, node),
                                     [self.visit(node.exc)], [], [], node), node)

    def visit_Assert(self, node):
        if not __debug__:
            return core.Noop(node)
        return core.Assert(self.visit(node.test), self.visit(node.msg) if node.msg else None, node)

    def _literal(self, value, node):
        try:
            import numpy as np
            value_type = type(value)
            if value_type is np.bool_: return core.LitBool(value, node)
            if value_type is np.int32: return core.LitInt(value, node, int32_t)
            if value_type is np.int64: return core.LitInt(value, node, int64_t)
            if value_type is np.float32: return core.LitFloat(value, node, float32_t)
            if value_type is np.float64: return core.LitFloat(value, node, double64_t)
        except ImportError:
            pass
        if isinstance(value, bool): return core.LitBool(value, node)
        if isinstance(value, int):
            if not -(1 << 63) <= value < (1 << 63):
                raise CompileError('integer constant is outside the supported Int64 range', node)
            return core.LitInt(value, node)
        if isinstance(value, float): return core.LitFloat(value, node)
        if isinstance(value, str): return core.LitStr(value, node)
        if value is None: return core.LitNone(node)
        if isinstance(value, (complex, bytes, range, slice)) or value is Ellipsis:
            return core.LitObject(value, node)
        if isinstance(value, tuple): return core.LitTuple([self._literal(item, node) for item in value], node)
        raise CompileError(f'global {getattr(node, "id", "value")!r} is not an immutable supported constant', node)

    def visit_Name(self, node):
        if node.id in self._comp_locals:
            return core.Var(self._comp_locals[node.id], source=node)
        if isinstance(node.ctx, ast.Load) and node.id not in self._local_names and node.id in self._constants:
            if self.guarded or self.python_mode or isinstance(self._constants[node.id], (list, dict, set, bytearray, np.ndarray)):
                return core.Global(node.id, node)
            if any(self._constants[node.id] is kind for kind in _TYPE_NAMES.values()):
                return core.LitObject(self._constants[node.id], node)
            if callable(self._constants[node.id]) or self._constants[node.id] is np:
                return core.Global(node.id, node)
            return self._literal(self._constants[node.id], node)
        if isinstance(node.ctx, ast.Load) and node.id in _TYPE_NAMES and self._is_builtin(node.id):
            return core.LitObject(_TYPE_NAMES[node.id], node)
        if (isinstance(node.ctx, ast.Load) and node.id not in self._local_names
                and (self._source_namespace or node.id in self._namespace
                     or node.id in self._imports or hasattr(builtins, node.id))):
            return core.Global(node.id, node)
        return core.Var(node.id, source=node)

    def visit_Constant(self, node):
        if self.python_mode:
            return core.LitObject(node.value, node)
        if node.value is None: return core.LitNone(node)
        return self._literal(node.value, node)

    def visit_JoinedStr(self, node):
        # Format specs and separators use the string ABI even in object mode.
        return core.JoinedStr([core.LitStr(part.value, part) if isinstance(part, ast.Constant)
                               else self.visit(part) for part in node.values], node)

    def visit_FormattedValue(self, node):
        return core.FormattedValue(self.visit(node.value),
                                   self.visit(node.format_spec) if node.format_spec is not None else None,
                                   node.conversion, node)

    def visit_Tuple(self, node): return core.LitTuple(self._items(node.elts), node)

    def _items(self, elements):
        return [core.Starred(self.visit(element.value), element) if isinstance(element, ast.Starred)
                else self.visit(element) for element in elements]

    def visit_List(self, node): return core.LitList(self._items(node.elts), node)
    def visit_Set(self, node): return core.LitSet(self._items(node.elts), node)

    def visit_Dict(self, node):
        entries = [core.Starred(self.visit(value), value) if key is None
                   else core.LitTuple([self.visit(key), self.visit(value)], key)
                   for key, value in zip(node.keys, node.values)]
        return core.LitDict(entries, node)

    def visit_Return(self, node):
        if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
            return core.Return(None, node)
        return core.Return(self.visit(node.value), node)

    def _assign_target(self, target, value, annotation, node):
        if isinstance(target, ast.Attribute):
            return core.StoreAttribute(self.visit(target.value), target.attr, value, node)
        if isinstance(target, ast.Name): return core.Assign(target.id, value, annotation, node)
        if isinstance(target, (ast.Tuple, ast.List)):
            if annotation is not None: raise CompileError('unpacking annotations are not supported', target)
            star = None
            elements = []
            for index, element in enumerate(target.elts):
                if isinstance(element, ast.Starred):
                    if star is not None:
                        raise CompileError('multiple starred unpacking targets', target)
                    star = index
                    element = element.value
                elements.append(element)
            if all(isinstance(element, ast.Name) for element in elements):
                return core.UnpackAssign([element.id for element in elements], value, node, star=star)
            refs = [self._temporary('unpack') for _ in elements]
            unpack = core.UnpackAssign(refs, value, node, star=star)
            return [unpack, *[self._assign_target(element, core.Var(ref, source=element), None, node)
                              for ref, element in zip(refs, elements)]]
        if isinstance(target, ast.Subscript):
            base, indices = self._subscript_parts(target)
            return core.StoreIndex(base, indices, value, target)
        raise CompileError('unsupported assignment target', target)

    def visit_Assign(self, node):
        value = self.visit(node.value)
        if len(node.targets) == 1: return self._assign_target(node.targets[0], value, None, node)
        temp = self._temporary('assign')
        return [core.Assign(temp, value, source=node)] + [self._assign_target(target, core.Var(temp, source=node), None, node) for target in node.targets]

    def visit_AnnAssign(self, node):
        if node.value is None: raise CompileError('annotation without a value is not supported', node)
        hint = self._annotation(node.annotation)
        if hint is None: raise CompileError('unsupported variable annotation', node.annotation)
        return self._assign_target(node.target, self.visit(node.value), hint, node)

    def visit_AugAssign(self, node):
        opname = core.PRIM_OPS.get(type(node.op))
        if opname is None: raise CompileError('unsupported augmented assignment operator', node)
        if isinstance(node.target, ast.Name):
            ref = core.Var(node.target.id, source=node.target)
            value = core.Prim(opname, [ref, self.visit(node.value)], node)
            value.inplace = True
            return core.Assign(node.target.id, value, source=node)
        if isinstance(node.target, ast.Subscript):
            value, indices = self._subscript_parts(node.target)
            return core.AugStoreIndex(value, indices, opname, self.visit(node.value), node.target)
        if isinstance(node.target, ast.Attribute):
            return core.StoreAttribute(self.visit(node.target.value), node.target.attr,
                                       self.visit(node.value), node, opname)
        raise CompileError('unsupported augmented assignment target', node.target)

    def visit_Delete(self, node):
        targets = []
        for target in node.targets:
            if not isinstance(target, ast.Subscript):
                raise CompileError('del requires a subscript', target)
            value, indices = self._subscript_parts(target)
            targets.append(core.DeleteIndex(value, indices, target))
        return targets

    def visit_BinOp(self, node):
        opname = core.PRIM_OPS.get(type(node.op))
        if opname is None: raise CompileError('unsupported binary operator', node)
        return core.Prim(opname, [self.visit(node.left), self.visit(node.right)], node)

    def visit_UnaryOp(self, node):
        if (not self.python_mode and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int and node.operand.value == 1 << 63):
            return core.LitInt(-(1 << 63), node)
        if isinstance(node.op, ast.USub): return core.Prim('neg#', [self.visit(node.operand)], node)
        if isinstance(node.op, ast.UAdd): return core.Prim('pos#', [self.visit(node.operand)], node)
        if isinstance(node.op, ast.Invert): return core.Prim('invert#', [self.visit(node.operand)], node)
        if isinstance(node.op, ast.Not): return core.Prim('not#', [self.visit(node.operand)], node)
        raise CompileError('unsupported unary operator', node)

    def visit_BoolOp(self, node):
        opname = 'and#' if isinstance(node.op, ast.And) else 'or#'
        value = self.visit(node.values[0])
        for next_value in node.values[1:]: value = core.Prim(opname, [value, self.visit(next_value)], node)
        return value

    def visit_Compare(self, node):
        ops = [core.PRIM_OPS.get(type(op)) for op in node.ops]
        if any(op is None for op in ops): raise CompileError('unsupported comparison operator', node)
        return core.Compare(self.visit(node.left), ops, [self.visit(value) for value in node.comparators], node)

    def visit_If(self, node): return core.If(self.visit(node.test), [self.visit(x) for x in node.body], [self.visit(x) for x in node.orelse], node)

    def visit_IfExp(self, node):
        return core.IfExp(self.visit(node.test), self.visit(node.body), self.visit(node.orelse), node)

    def _visit_loop_body(self, statements):
        self._loop_depth += 1
        try:
            return [self.visit(statement) for statement in statements]
        finally:
            self._loop_depth -= 1

    def visit_While(self, node): return core.While(self.visit(node.test), self._visit_loop_body(node.body), [self.visit(x) for x in node.orelse], node)

    def visit_For(self, node):
        if isinstance(node.target, ast.Name):
            variable = core.Var(node.target.id, source=node.target)
            body = lambda: self._visit_loop_body(node.body)
        else:
            variable = core.Var(self._temporary('item'), source=node.target)

            def body():
                unpack = self._assign_target(node.target, variable, None, node)
                return [unpack, *self._visit_loop_body(node.body)]

        return self._for_loop(variable, node.iter, body, node.orelse, node)

    def _for_loop(self, variable, iterable, body, orelse, node):
        if self.python_mode or not (isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name)
                and iterable.func.id in ('range', 'xrange')
                and iterable.func.id not in self._local_names
                and iterable.func.id not in self._comp_locals
                and (iterable.func.id == 'xrange' or self._is_builtin('range'))
                and not iterable.keywords
                and not any(isinstance(arg, ast.Starred) for arg in iterable.args)):
            values = self.visit(iterable)
            return core.ForEach(variable, values, body(), [self.visit(x) for x in orelse], node)
        args = [self.visit(arg) for arg in iterable.args]
        if not 1 <= len(args) <= 3:
            raise CompileError('range() expects one to three arguments', iterable)
        begin, end, step = core.LitInt(0, node), args[0], core.LitInt(1, node)
        if len(args) >= 2: begin, end = args[0], args[1]
        if len(args) == 3: step = args[2]
        return core.Loop(variable, begin, end, body(), step, [self.visit(x) for x in orelse], node)

    def _temporary(self, role):
        self._temporary_count += 1
        return f'${role}.{self._temporary_count}'

    def _can_lower_sum(self, node):
        # A loop of additions doesn't implement Python's compensated float
        # summation or the exception boundary of a generator.
        clause = node.generators[0]
        if not isinstance(clause.target, ast.Name):
            return False
        parts = [part for expr in [node.elt, *clause.ifs] for part in ast.walk(expr)]
        if any(isinstance(p, (ast.Call, ast.comprehension)) or
               isinstance(p, ast.Name) and p.id != clause.target.id for p in parts):
            return False
        if isinstance(clause.iter, ast.Name):
            return True  # batched with the real builtin
        return (isinstance(clause.iter, ast.Call) and isinstance(clause.iter.func, ast.Name)
                and clause.iter.func.id == 'range' and self._is_builtin('range')
                and all(isinstance(p, (ast.Name, ast.Load, ast.BinOp, ast.Add, ast.Sub,
                                       ast.Mult, ast.Mod, ast.FloorDiv, ast.UnaryOp, ast.USub))
                        or isinstance(p, ast.Constant) and type(p.value) is int
                        for p in ast.walk(node.elt)))

    def _generator_reduction(self, node, operation):
        initial = core.LitInt(0, node) if operation == 'sum' else core.LitBool(operation == 'all', node)
        result = self._comprehension(node, initial, operation, [node.elt])
        # For boxed records, repeated field lookups through ctypes dominate the
        # loop. Batch a closed projection in one call. Leave external names,
        # functions, and native array/range loops to the normal lowering.
        clause = node.generators[0]
        expressions = [node.elt, *clause.ifs]
        if isinstance(clause.target, ast.Name) and isinstance(clause.iter, ast.Name):
            parts = [part for expr in expressions for part in ast.walk(expr)]
            if ((operation == 'sum' or any(isinstance(part, (ast.Attribute, ast.Subscript)) for part in parts))
                    and not any(isinstance(part, (ast.Call, ast.comprehension)) for part in parts)
                    and all(part.id == clause.target.id for part in parts if isinstance(part, ast.Name))):
                generator = copy.deepcopy(node)
                generator.generators[0].iter = ast.Name(id='_input', ctx=ast.Load())
                expression = ast.parse('lambda _input: None', mode='eval')
                assert isinstance(expression.body, ast.Lambda)
                expression.body.body = ast.Call(func=ast.Name(id=operation, ctx=ast.Load()),
                                                args=[generator], keywords=[])
                compiled = compile(ast.fix_missing_locations(expression), '<jit reduction>', 'eval')
                setattr(result, 'batch', eval(compiled, {'__builtins__': {operation: getattr(builtins, operation)}}))
        return result

    def visit_ListComp(self, node):
        return self._comprehension(node, core.LitList([], node), 'append', [node.elt])

    def visit_SetComp(self, node):
        return self._comprehension(node, core.LitSet([], node), 'add', [node.elt])

    def visit_DictComp(self, node):
        return self._comprehension(node, core.LitDict([], node), '__setitem__', [node.key, node.value])

    def _comprehension(self, node, initial, method, elements):
        outer = self._comp_locals.copy()
        result_name = self._temporary('comprehension')
        result = core.Var(result_name, source=node)

        def clause(index):
            if index == len(node.generators):
                if method in ('sum', 'any', 'all'):
                    expression = self.visit(elements[0])
                    if method == 'sum':
                        add = core.Prim('add#', [core.Var(result_name), expression], node)
                        return core.Assign(result_name, add, source=node)
                    stop = expression if method == 'any' else core.Prim('not#', [expression], node)
                    update = core.Assign(result_name, core.LitBool(method == 'any'), source=node)
                    return core.If(stop, [update, core.Break(node)], [], node)
                call = core.MethodCall(result, method, [self.visit(item) for item in elements], [], [], node)
                return core.Expr(call, node)
            generator = node.generators[index]
            if generator.is_async:
                raise CompileError('async comprehensions are not supported', node)
            item_name = self._temporary('item')

            def body():
                if isinstance(generator.target, ast.Name):
                    self._comp_locals[generator.target.id] = item_name
                    unpack = []
                else:
                    target = self._comp_target(generator.target)
                    unpack = [self._assign_target(target, core.Var(item_name, source=node), None, node)]
                conditions = [self.visit(test) for test in generator.ifs]
                inner = clause(index + 1)
                for condition in reversed(conditions):
                    inner = core.If(condition, [inner], [], condition)
                return unpack + [inner]

            return self._for_loop(core.Var(item_name, source=node), generator.iter, body, [], node)

        try:
            assign = core.Assign(result_name, initial, source=node)
            return core.Comprehension([assign, clause(0)], result, node)
        finally:
            self._comp_locals = outer

    def _comp_target(self, node):
        if isinstance(node, ast.Name):
            name = self._temporary('item')
            self._comp_locals[node.id] = name
            return ast.copy_location(ast.Name(id=name, ctx=ast.Store()), node)
        if isinstance(node, (ast.Tuple, ast.List)):
            return ast.copy_location(type(node)(elts=[self._comp_target(x) for x in node.elts], ctx=ast.Store()), node)
        if isinstance(node, ast.Starred):
            return ast.copy_location(ast.Starred(value=self._comp_target(node.value), ctx=ast.Store()), node)
        raise CompileError('unsupported comprehension target', node)

    def visit_Break(self, node):
        if self._loop_depth == 0: raise CompileError('break outside loop', node)
        return core.Break(node)

    def visit_Continue(self, node):
        if self._loop_depth == 0: raise CompileError('continue outside loop', node)
        return core.Continue(node)
    def visit_Pass(self, node): return core.Noop(node)
    def visit_Expr(self, node): return core.Expr(self.visit(node.value), node)

    def _is_builtin(self, name):
        if name in self._local_names or name in self._comp_locals:
            return False
        builtin = getattr(builtins, name)
        return self._bindings.get(name, self._namespace.get(name, builtin)) is builtin

    def visit_Import(self, node):
        return [core.Assign(alias.asname or alias.name,
                            core.Invoke(core.Global('__import__'), [core.LitStr(alias.name)], [], [], node),
                            source=node) for alias in node.names]

    def _inline_lambda(self, node):
        signature = node.func.args
        names = [*signature.posonlyargs, *signature.args]
        values = [self.visit(arg) for arg in node.args]
        outer = self._comp_locals.copy()
        statements = []
        try:
            for param, value in zip(names, values):
                name = self._temporary('lambda')
                self._comp_locals[param.arg] = name
                statements.append(core.Assign(name, value, source=node))
            return core.BlockExpr(statements, self.visit(node.func.body), node)
        finally:
            self._comp_locals = outer

    def visit_Call(self, node):
        if node.func in self._inline_lambdas:
            return self._inline_lambda(node)
        if node.args and node.args[0] in self._reductions:
            return self._generator_reduction(node.args[0], self._reductions[node.args[0]])
        names, values = self._keywords(node)
        expanded = any(isinstance(arg, ast.Starred) for arg in node.args)
        class_method = None
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            owner = node.func.value.id
            qualified = f'{owner}.{node.func.attr}'
            if (qualified in OBJECT_CLASS_METHODS and owner not in self._local_names
                    and self._is_builtin(owner)):
                class_method = qualified
        args = self._items(node.args)
        if self.python_mode:
            return core.Invoke(self.visit(node.func), args, names, values, node)
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                module_name = node.func.value.id
                module_value = self._constants.get(module_name, math if module_name == 'math' else None)
            else:
                module_value = None
            if module_value is math and module_name not in self._local_names and not names and not expanded:
                if node.func.attr not in MATH_FUNCTIONS or node.func.attr == 'log' and len(args) == 2:
                    return core.Invoke(core.Attribute(core.Global(module_name, node), node.func.attr, node.func),
                                       args, names, values, node)
                return core.CallFunc(core.Var(f'math.{node.func.attr}', source=node.func), args, node)
            if class_method:
                return core.MethodCall(None, class_method, args, names, values, node)
            if (node.func.attr == 'fromkeys' and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'dict' and 'dict' not in self._local_names
                    and self._is_builtin('dict')):
                return core.MethodCall(None, 'dict.fromkeys', args, names, values, node)
            receiver = (core.Global(module_name, node.func.value)
                        if module_value is math and module_name not in self._local_names
                        else self.visit(node.func.value))
            if node.func.attr in _BOXED_METHODS | OBJECT_METHODS:
                return core.MethodCall(receiver, node.func.attr, args, names, values, node)
            return core.Invoke(core.Attribute(receiver, node.func.attr, node.func), args, names, values, node)
        if not isinstance(node.func, ast.Name):
            return core.Invoke(self.visit(node.func), args, names, values, node)
        name = node.func.id
        if name in self._local_names or name in self._comp_locals:
            return core.Invoke(self.visit(node.func), args, names, values, node)
        binding = self._bindings.get(name, self._namespace.get(name))
        if (name != self._function_name and callable(binding) and not hasattr(binding, '__pyjiting_tree__')):
            from .registry import registration_id
            if registration_id(binding) is None:
                return core.Invoke(core.Global(name, node.func), args, names, values, node)
        if (name in self._imports or user_class(binding) or isinstance(binding, np.ufunc)
                or getattr(binding, '__module__', None) == 'numpy'):
            return core.Invoke(core.Global(name, node.func), args, names, values, node)
        if name in FUNCTION_INTRINSICS:
            if not self._is_builtin(name):
                return core.Invoke(core.Global(name, node.func), args, names, values, node)
            if name in ('sorted', 'dict') or names or expanded:
                return core.MethodCall(None, name, args, names, values, node)
        elif (names or expanded or hasattr(builtins, name)
              or name == self._function_name and len(args) != self._direct_positional_count):
            return core.Invoke(core.Global(name, node.func), args, names, values, node)
        return core.CallFunc(core.Var(name, source=node.func), args, node)

    def _keywords(self, node):
        return [option.arg for option in node.keywords], [
            core.Global(option.value.id, option.value)
            if option.arg == 'key' and isinstance(option.value, ast.Name)
            and option.value.id not in self._local_names and option.value.id not in self._comp_locals
            else self.visit(option.value)
            for option in node.keywords
        ]

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name):
            module_name = node.value.id
            module_value = self._constants.get(module_name, math if module_name == 'math' else None)
            if module_value is math and module_name not in self._local_names and node.attr in MATH_CONSTANTS:
                return core.LitFloat(getattr(math, node.attr), node, double64_t)
        return core.Attribute(self.visit(node.value), node.attr, node)

    def _subscript_parts(self, node):
        elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        return self.visit(node.value), self._items(elements)

    def visit_Slice(self, node):
        return core.Slice(self.visit(node.lower) if node.lower else None,
                          self.visit(node.upper) if node.upper else None,
                          self.visit(node.step) if node.step else None, node)

    def visit_Subscript(self, node):
        value, indices = self._subscript_parts(node)
        if (isinstance(value, core.Attribute) and value.name == 'shape'
                and len(indices) == 1 and not isinstance(indices[0], core.Slice)):
            value = core.Prim('shape#', [value.value], node.value)
        return core.Index(value, indices, node)

    def generic_visit(self, node): raise CompileError(f'unsupported syntax: {type(node).__name__}', node)

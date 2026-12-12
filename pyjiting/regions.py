"""Conservative lowering for local functions and terminal cleanup scopes."""

import ast
import copy

from .intrinsics import FRAME_BUILTINS


def inline_local(definition):
    """Inline a non-escaping first definition with one expression as its body."""
    if not definition.body or not isinstance(definition.body[0], ast.FunctionDef):
        return definition
    helper = definition.body[0]
    signature = helper.args
    if (helper.decorator_list or helper.type_params or helper.returns or len(helper.body) != 1
            or not isinstance(helper.body[0], ast.Return) or helper.body[0].value is None
            or signature.defaults or signature.kwonlyargs or signature.vararg or signature.kwarg
            or any(arg.annotation for arg in [*signature.args, *signature.posonlyargs])):
        return definition
    # Reject shadowing, recursion, references as values and frame inspection.
    nodes = list(ast.walk(definition))
    if any(isinstance(n, (ast.Lambda, ast.NamedExpr, ast.comprehension, ast.ClassDef,
                          ast.Match, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                          ast.Yield, ast.YieldFrom, ast.Try, ast.With, ast.AsyncFunctionDef))
           or isinstance(n, ast.FunctionDef) and n not in (definition, helper)
           or isinstance(n, ast.Name) and n.id in FRAME_BUILTINS
           or isinstance(n, ast.arg) and n.arg == helper.name for n in nodes):
        return definition
    calls = [n for stmt in definition.body[1:] for n in ast.walk(stmt)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == helper.name]
    if not calls or {n.func for n in calls} != {n for n in nodes if isinstance(n, ast.Name) and n.id == helper.name}:
        return definition
    if any(call.keywords or len(call.args) != len(signature.posonlyargs) + len(signature.args)
           or any(isinstance(a, ast.Starred) for a in call.args) for call in calls):
        return definition
    for call in calls:
        call.func = ast.copy_location(ast.Lambda(args=signature, body=copy.deepcopy(helper.body[0].value)), call.func)
    definition.body.pop(0)
    return definition


def terminal_cleanup(definition, namespace, freevars, parameters):
    """Keep a native prefix and let CPython own the complete final cleanup scope."""
    if len(definition.body) < 2 or not isinstance(definition.body[-1], (ast.Try, ast.With)):
        return None
    if any(isinstance(n, (ast.Import, ast.ImportFrom, ast.Match, ast.Try, ast.With,
                          ast.Global, ast.Nonlocal, ast.FunctionDef, ast.ClassDef))
           for stmt in definition.body[:-1] for n in ast.walk(stmt)):
        return None
    tail = definition.body[-1]
    nodes = list(ast.walk(tail))
    if any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.Nonlocal, ast.Global,
                          ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.Delete,
                          ast.Import, ast.ImportFrom, ast.comprehension, ast.Match, ast.TryStar))
           or isinstance(n, ast.Name) and n.id in FRAME_BUILTINS for n in nodes):
        return None
    assigned = {arg.arg for arg in parameters}
    for stmt in definition.body[:-1]:
        if isinstance(stmt, ast.Assign):
            assigned.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    reads = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    before = {n.id for stmt in definition.body[:-1] for n in ast.walk(stmt)
              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    if reads & (set(freevars) | (before - assigned)):
        return None
    names = sorted(reads & assigned)
    helper = ast.parse('def _cleanup(): pass').body[0]
    assert isinstance(helper, ast.FunctionDef)
    helper.args.args = [ast.arg(arg=name) for name in names]
    helper.body = [tail]
    code = compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), '<jit cleanup>', 'exec')
    local = {}
    exec(code, namespace, local)
    return local['_cleanup'], names

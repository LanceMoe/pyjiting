"""Compile isolated pattern tests. LLVM controls case order, guards and bodies."""

import ast


def supported(pattern):
    # Class and dotted value patterns can depend on local bindings in the
    # surrounding frame. They need that frame when resolving their names.
    return not any(isinstance(part, (ast.MatchClass, ast.Attribute)) for part in ast.walk(pattern))


def compile_pattern(pattern):
    names = sorted({name for part in ast.walk(pattern)
                    for name in (getattr(part, 'name', None), getattr(part, 'rest', None)) if name})
    module = ast.parse('def probe(subject):\n    match subject:\n        case _: return ()')
    match = module.body[0].body[0]  # pyright: ignore[reportAttributeAccessIssue]
    case = match.cases[0]
    case.pattern = pattern
    case.body[0].value = ast.Tuple(elts=[ast.Name(id=name, ctx=ast.Load()) for name in names], ctx=ast.Load())
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), '<jit pattern>', 'exec'), namespace)
    return namespace['probe'], names

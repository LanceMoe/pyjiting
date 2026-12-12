"""Guarded numeric list inputs and batch construction of list results."""

import ast

import numpy as np

from .types import GenericType, double64_t, int64_t, is_numeric, list_t


def numeric_list_candidates(tree):
    """Accept read-only uses only. Unknown calls could mutate a list via aliases."""
    if tree.python_features:
        return ()
    definition = tree.definition
    # Copies of elements must keep their Python identity. Only pack a loop
    # variable when its loaded value is consumed by a numeric operation.
    targets = {node.target.id for node in ast.walk(definition)
               if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name)}
    for parent in ast.walk(definition):
        if isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.AugAssign)):
            continue
        for child in ast.iter_child_nodes(parent):
            if (isinstance(child, ast.Name) and child.id in targets and isinstance(child.ctx, ast.Load)
                    or isinstance(child, ast.Subscript) and isinstance(child.ctx, ast.Load)):
                return ()
    allowed = set()
    seen = set()
    unsafe = set()
    for statement in definition.body:
        for node in ast.walk(statement):
            if isinstance(node, (ast.Attribute, ast.NamedExpr, ast.Delete, ast.Lambda, ast.Is, ast.IsNot)):
                return ()
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ('range', 'len', 'abs'):
                    return ()
                if node.func.id == 'len' and len(node.args) == 1:
                    allowed.add(node.args[0])
            if isinstance(node, (ast.For, ast.comprehension)):
                allowed.add(node.iter)
                if isinstance(node.iter, ast.Name):
                    seen.add(node.iter.id)
            if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                    and not isinstance(node.slice, (ast.Slice, ast.Tuple))):
                allowed.add(node.value)
                if isinstance(node.value, ast.Name) and any(
                        isinstance(part, (ast.For, ast.comprehension, ast.While))
                        for part in ast.walk(statement)):
                    seen.add(node.value.id)
            if isinstance(node, ast.Name) and node not in allowed:
                unsafe.add(node.id)
    return tuple(i for i, arg in enumerate(tree.args)
                 if arg.id in seen - unsafe and arg.annotation in (None, list_t))


def pack_numeric_lists(indices, args, types):
    if not indices or list_t not in types or not all(is_numeric(t) or t == list_t for t in types):
        return args, types
    packed = list(args)
    specialized = types.copy()
    for i in indices:
        items = args[i]
        if type(items) is not list or not items:
            continue
        # Snapshot before checking so conversion cannot see different elements.
        items = items.copy()
        kind = type(items[0])
        if kind is not int and kind is not float:
            continue
        if not all(type(value) is kind for value in items):
            continue
        try:
            packed[i] = np.asarray(items, dtype=np.int64 if kind is int else np.float64)
        except OverflowError:
            continue
        specialized[i] = GenericType(list_t, int64_t if kind is int else double64_t)
    if any(t == list_t for t in specialized):
        return args, types
    return tuple(packed), specialized


def new_buffer(length, dtype):
    return np.empty(length, dtype=dtype)


def buffer_address(array):
    return array.ctypes.data


def finish_buffer(array, count):
    return array[:count].tolist()

"""Fuse pure, one-dimensional int64 array expressions into one output pass."""

from typing import Any

import numpy as np
from llvmlite import ir

from . import ast as core
from .types import int64_t, is_array


def allocate(*arrays):
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    return np.empty(shape, dtype=np.int64)


def emit_fused(gen, root):
    from .codegen import ir_i32, ir_i64, object_pointer
    arrays = {}
    ops = 0

    def eligible(node):
        nonlocal ops
        if isinstance(node, core.Prim):
            if node.inplace or node.fn not in ('add#', 'sub#', 'mult#'):
                return False
            ops += 1
            return all(eligible(arg) for arg in node.args)
        if isinstance(node, core.Var) and is_array(node.type):
            ty: Any = getattr(node, "type")
            if ty.ndim != 1 or ty.storage or ty.b != int64_t:
                return False
            arrays[node.id] = node
            return True
        return isinstance(node, (core.LitInt, core.Var)) and node.type == int64_t

    if not eligible(root) or not arrays or ops < 2:
        return None
    b = gen.builder
    output = gen._object_call('broadcast_output', object_pointer,
                              [gen._boxed_value(arg) for arg in arrays.values()])
    length = gen._object_call('len', ir_i64, [output])
    data = b.inttoptr(gen._object_call('buffer_address', ir_i64, [output]), ir_i64.as_pointer())
    strides = {}
    contiguous = ir.Constant(ir.IntType(1), 1)
    zero, one = gen.const(0), gen.const(1)
    for name in arrays:
        desc = gen.arrays[name]
        singleton = b.icmp_signed('==', b.load(desc['shape']), one)
        strides[name] = b.select(singleton, zero, b.load(desc['strides']))
        contiguous = b.and_(contiguous, b.icmp_signed('==', strides[name], gen.const(8)))

    def loop(start, limit, width):
        ty = ir.VectorType(ir_i64, width) if width > 1 else ir_i64
        entry = b.block
        test, body, done = [gen.new_block('fused_' + part) for part in ('test', 'body', 'done')]
        b.branch(test)
        gen.set_block(test)
        i = b.phi(ir_i64)
        i.add_incoming(start, entry)
        b.cbranch(b.icmp_signed('<', i, limit), body, done)
        gen.set_block(body)

        def evaluate(node):
            if isinstance(node, core.Prim):
                operation = {'add#': b.add, 'sub#': b.sub, 'mult#': b.mul}[node.fn]
                return operation(*(evaluate(arg) for arg in node.args))
            if is_array(node.type):
                pointer = b.gep(gen.arrays[node.id]['data'], [b.mul(i, strides[node.id])])
                return b.load(b.bitcast(pointer, ty.as_pointer()), align=1)
            value = gen.visit(node)
            if width == 1:
                return value
            splat = ir.Constant(ty, None)
            for lane in range(width):
                splat = b.insert_element(splat, value, ir.Constant(ir_i32, lane))
            return splat

        b.store(evaluate(root), b.bitcast(b.gep(data, [i]), ty.as_pointer()), align=1)
        i.add_incoming(b.add(i, gen.const(width)), b.block)
        b.branch(test)
        gen.set_block(done)

    vector_end = b.select(contiguous, b.and_(length, gen.const(-4)), zero)
    loop(zero, vector_end, 4)
    loop(vector_end, length, 1)
    return output

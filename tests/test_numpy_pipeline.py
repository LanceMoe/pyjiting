import gc

import numpy as np
import pytest

from pyjiting import JITContext, jit, jit_from_source, runtime_stats


def test_array_owners_and_views_survive_calls_and_close():
    with JITContext() as ctx:
        @ctx.jit
        def identity(x: np.ndarray) -> np.ndarray:
            return x

        @ctx.jit
        def views(x):
            return identity(x), (x, x[::-1, 1:]), x.shape, x.T

        a = np.arange(24).reshape(4, 6)
        owner, (same, view), shape, transposed = views(a)
        assert owner is same is a
        assert shape == a.shape
        assert runtime_stats(views)['backend'] == 'llvm'
    gc.collect()
    view[0, 0] = 100
    assert a[-1, 1] == transposed[1, -1] == 100


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.float32, np.float64])
def test_vector_operations_and_dynamic_axes(dtype):
    def pipeline(a, b, axis):
        result = np.sin(a + b) * np.cos(b)
        return (result, np.sum(result, axis=axis, keepdims=True), result.mean(axis=axis),
                a.max(axis=axis), (a > b).any(axis=axis), np.where(a > b, a, b))

    compiled = jit(pipeline)
    a = np.arange(24, dtype=dtype).reshape(2, 3, 4)[:, ::-1, :]
    b = np.arange(4, dtype=dtype)
    for axis in (0, -1, (1, 2)):
        for actual, expected in zip(compiled(a, b, axis), pipeline(a, b, axis)):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


def test_out_slicing_and_inplace_return_identity():
    @jit
    def transform(a, out):
        np.multiply(a, 3, out=out)
        out[:, 1:] += 2
        out[:, 0] = -1
        return out

    @jit
    def shift(a, b):
        a += b
        return a

    a = np.arange(12.).reshape(3, 4)
    out = np.empty_like(a)[:, ::-1]
    assert transform(a, out) is out
    np.testing.assert_array_equal(out[:, 1:], a[:, 1:] * 3 + 2)
    assert shift(out, np.arange(4.)) is out
    np.testing.assert_array_equal(out[:, 0], [-1.] * 3)
    out.setflags(write=False)
    with pytest.raises(ValueError):
        transform(a, out)
    with pytest.raises(ValueError, match='broadcast'):
        shift(a, np.arange(5.))


def test_source_imports_matrix_product_and_boolean_indexing():
    fn = jit_from_source('''
        import numpy as np
        from numpy import sqrt
        def transform(x, y):
            z = x @ y
            return sqrt(z), x[x > 0], np.zeros_like(y), x[..., None]
    ''')
    a = np.arange(6.).reshape(2, 3)
    b = np.arange(3.)
    actual = fn(a, b)
    for value, reference in zip(actual, fn.__wrapped__(a, b)):
        np.testing.assert_array_equal(value, reference)
    assert np.shares_memory(a, actual[-1])


def test_empty_and_noncontiguous_axis_reductions():
    f = jit_from_source('def reduce_rows(x): return x.sum(axis=0), x.any(axis=1), x.all(axis=1)')
    for a in (np.empty((0, 3)), np.empty((3, 0)), np.arange(20.).reshape(4, 5).T):
        for value, expected in zip(f(a), f.__wrapped__(a)):
            np.testing.assert_array_equal(value, expected)


def test_fused_broadcast_integer_arrays_and_tail():
    from pyjiting import get_llvm_ir, explain

    fn = jit_from_source('def f(a,b): return a * 3 + b - a')
    for size in (0, 1, 3, 4, 9, 2049):
        data = np.arange(size, dtype=np.int64)
        for a, b in [(data, data), (data[::-1], data), (data, np.array([5], dtype=np.int64))]:
            actual = fn(a, b)
            np.testing.assert_array_equal(actual, fn.__wrapped__(a, b))
            assert not np.shares_memory(actual, a)
    assert 'mul <4 x i64>' in get_llvm_ir(fn, data, data)
    assert 'broadcast_output' in explain(fn)['python_operations']
    with pytest.raises(ValueError, match='broadcast'):
        fn(data, data[:3])
    a = np.ones((4, 2), dtype=np.float32)
    np.testing.assert_array_equal(fn(a, a), fn.__wrapped__(a, a))

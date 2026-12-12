import numpy as np
import numpy.typing as npt
import pytest

from pyjiting import get_llvm_ir, jit, jit_from_source, runtime_stats


@pytest.mark.parametrize('dtype', ['bool', 'i1', 'i2', 'u1', 'u2', 'u4'])
def test_narrow_strided_loads_and_reductions(dtype):
    values = np.array([0, 1, -2 if dtype.startswith('i') else 2, 3], dtype=dtype)[::-1]
    if dtype.startswith('u'):
        values[1] = np.iinfo(dtype).max
    total = jit_from_source('def total(a): return sum(a)')
    assert total(values) == int(values.sum())
    assert 'load i' + str(values.itemsize * 8) + ',' in get_llvm_ir(total, values)
    assert total(values.reshape(2, 2).T) == int(values.sum())
    first = jit_from_source('def first(a): return a[0]')
    assert first(values) == values[0] and type(first(values)) is values.dtype.type
    loop = jit_from_source('def count(a):\n    n=0\n    for x in a:\n        n+=x\n    return n')
    assert loop(values) == int(values.sum())


@pytest.mark.parametrize('dtype', ['uint64', 'float16', 'complex64', 'complex128', 'datetime64[D]',
                                   'timedelta64[h]', 'object', '>i4'])
def test_numpy_managed_types(dtype):
    values = np.array([1, 0], dtype=dtype)
    pick = jit_from_source('def pick(a, mask): return a[mask]')
    mask = np.array([False, True])
    actual = pick(values, mask)
    np.testing.assert_array_equal(actual, values[mask])
    assert actual.dtype == values.dtype
    assert runtime_stats(pick)['backend'] == 'llvm'


def test_rank_sensitive_indexing_and_reduction():
    @jit
    def first(a: npt.NDArray[np.float64]):
        return a[0]

    a = np.arange(12.0).reshape(3, 4)[:, ::-1]
    assert isinstance(first(a[0]), np.float64)
    row = first(a)
    assert np.shares_memory(a, row)
    row[1] = -1
    assert a[0, 1] == -1
    np.testing.assert_array_equal(jit_from_source('def f(a): return [r[0] for r in a]')(a), a[:, 0])
    assert jit_from_source('def f(a): return sum(a)')(a) == np.sum(a)
    np.testing.assert_array_equal(jit_from_source('def f(a): return sum(a)', mode='python')(a), sum(a))
    with pytest.raises(ValueError, match='ambiguous'):
        jit_from_source('def f(a): return any(a)', mode='python')(a)


def test_numpy_narrow_writes_validate_range():
    put = jit_from_source('def put(a,v): a[0]=v')
    for dtype in ('u1', 'i2', 'i4'):
        a = np.zeros(1, dtype=dtype)
        put(a, 4)
        with pytest.raises(OverflowError):
            put(a, 2**40)
        assert a[0] == 4


@pytest.mark.parametrize('dtype', ['?', 'i1', 'i2', 'i4', 'i8', 'u1', 'u2', 'u4', 'u8', 'f4', 'f8'])
def test_numpy_scalar_escape_paths(dtype):
    values = np.array([1, 0], dtype=dtype)
    fetch = jit_from_source('''
        def fetch(a):
            x = a[0]
            return x, a[1], x.dtype, a[0].item()
    ''')
    first, second, kind, item = fetch(values)
    assert type(first) is type(second) is values.dtype.type
    assert kind == values.dtype and first == values[0] and second == values[1]
    assert type(item) is type(values[0].item()) and item == values[0].item()


def test_unsigned_high_bit_and_native_sum():
    total = jit_from_source('def total(a): return sum(a)')
    values = np.array([2**63 + 7, 3], dtype='u8')[::-1]
    assert total(values) == values.sum() and type(total(values)) is np.uint64
    assert 'add i64' in get_llvm_ir(total, values)
    assert jit_from_source('def f(a): return a[-1] > 0')(values)

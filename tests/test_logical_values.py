import numpy as np
import pytest

from pyjiting import jit_from_source


class Once:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        if self.calls > 1:
            raise AssertionError('duplicate truth test')
        return self.value


@pytest.mark.parametrize('mode', ['native', 'python'])
def test_logical_operands_keep_identity_and_truth_test_count(mode):
    for op, value in [('and', False), ('or', True)]:
        fn = jit_from_source(f'def f(x): return x {op} 1 {op} 2', mode=mode)
        x = Once(value)
        assert fn(x) is x and x.calls == 1
    branch = jit_from_source('def f(x):\n    if x and 1: return 3\n    return 4', mode=mode)
    assert branch(Once(False)) == 4
    ternary = jit_from_source('def f(x): return 3 if x or False else 4', mode=mode)
    assert ternary(Once(True)) == 3


@pytest.mark.parametrize('mode', ['native', 'python'])
def test_comparison_chain_returns_selected_comparison(mode):
    compare = jit_from_source('def f(x, a): return 0 < x < a', mode=mode)
    for arr in [np.array([2]), np.array([0, 2])]:
        result = compare(1, arr)
        assert type(result) is np.ndarray
        np.testing.assert_array_equal(result, 1 < arr)
    result = Once(False)

    class Comparable:
        def __gt__(self, other):
            return result

    assert compare(Comparable(), 1) is result
    assert result.calls == 1


def test_generator_sum_precision_and_exception_boundary():
    total = jit_from_source('def f(xs): return sum(x for x in xs)')
    values = [1e16, 1., -1e16]
    assert total(values) == sum(values) == 1.
    f = jit_from_source('def f(xs): return sum(next(x) for x in xs)')
    with pytest.raises(RuntimeError, match='generator raised StopIteration'):
        f([iter(())])

"""Regression contract for adding the decorator without extra options."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pyjiting import explain, jit, runtime_stats
from pyjiting.errors import InferError


@jit
def polynomial(x):
    return 3 * x ** 2 - x + 1


@given(st.integers(-(2**95), 2**95))
@settings(max_examples=100, deadline=None)
def test_native_checked_arithmetic(x):
    assert polynomial(x) == 3 * x ** 2 - x + 1


def test_overflow_and_unsupported_types_share_the_decorator():
    @jit
    def increment(x):
        return x+1

    assert increment(41) == 42
    assert explain(increment)['mode'] == 'native'
    assert explain(increment)['backend'] == 'llvm'
    assert increment(2**63-1) == 2**63
    assert increment(2**90) == 2**90+1
    assert increment(3) == 4
    assert runtime_stats(increment)['fallback_calls'] == 2

    @jit
    def total(xs):
        n = 0
        for x in xs:
            n += x
        return n

    assert total([2**63-1, 1]) == 2**63
    assert total([1, 2]) == 3


def test_dynamic_source_and_default_sentinels():
    namespace = {}
    exec('def f(item): return item', namespace)
    token = object()
    assert jit(namespace['f'])(token) is token

    @jit
    def get(value=token):
        return value

    assert get() is token and get(token) is token and get(None) is None


def test_current_closure_and_numpy_builtin_semantics():
    factor = 2

    @jit
    def multiply(x):
        return x * factor

    assert multiply(3) == 6
    factor = 5
    assert multiply(3) == 15

    @jit
    def total(a):
        return sum(a)

    a = np.arange(4).reshape(2, 2)
    np.testing.assert_array_equal(total(a), sum(a))
    assert type(total(a[0])) is type(sum(a[0]))


def test_python_side_effects_are_never_replayed():
    events = []

    @jit
    def record(x):
        events.append(x)
        return x+1

    assert record(2**63-1) == 2**63
    assert events == [2**63-1]

    @jit
    def invoke(callback):
        return callback()

    def fail():
        events.append('once')
        raise InferError('user error')

    with pytest.raises(InferError, match='user error'):
        invoke(fail)
    assert events == [2**63-1, 'once']
    assert runtime_stats(invoke)['fallback_calls'] == 0


def test_existing_wrapper_is_preserved():
    from functools import wraps

    def double(x):
        return x * 2

    @wraps(double)
    def decorated(x):
        return double(x) + 1

    assert jit(decorated)(4) == 9


def test_numeric_recursion_keeps_native_calls():
    @jit
    def fib(x):
        if x < 3:
            return 1
        return fib(x-1) + fib(x-2)

    assert fib(12) == 144
    assert explain(fib)['backend'] == 'llvm'
    assert not explain(fib)['python_operations']

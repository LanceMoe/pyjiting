import math
import threading

import numpy as np
import pytest

import pyjiting.main as runtime
from pyjiting import JITContext, jit, jit_from_source, runtime_stats
from pyjiting.errors import InferError, RuntimeClosedError


def test_float_divmod_and_power_exceptions():
    divmod_jit = jit_from_source('def parts(x,y): return x//y, x%y')
    for x, y in [(1., .1), (-1e-200, 2e-200), (4., -2.), (-0., 2.), (3., -math.inf)]:
        result = divmod_jit(x, y)
        assert result == divmod(x, y)
        assert [math.copysign(1, n) for n in result] == [math.copysign(1, n) for n in divmod(x, y)]
    with pytest.raises(ZeroDivisionError):
        jit_from_source('def inverse(x): return x ** -2')(0)
    with pytest.raises(OverflowError):
        jit_from_source('def cube(x): return x ** 3')(1e300)
    assert jit_from_source('def root(x): return x ** 0.5')(-1.) == (-1.) ** 0.5


def test_mixed_comparisons_boolean_types_and_typed_tuple():
    f = jit_from_source('def compare(x,y): return x==y, y<x, x>y>0')
    assert f(2**53 + 1, float(2**53)) == (False, True, True)
    g = jit_from_source('def flags(x,y): return x and y, x or y, abs(x)')
    a, b, c = g(True, False)
    assert a is False and b is True and type(c) is int
    stats = jit_from_source('def stats(x,n) -> tuple[float,int]: return x / max(n,1), n')
    assert stats(9., 3) == (3., 3)


def test_no_undefined_values_from_loop_edges():
    f = jit_from_source('''
        def f(flag):
            while True:
                if flag: break
                return 7
    ''')
    g = jit_from_source('''
        def g(n):
            for i in range(n):
                x = 5
            else:
                return x
            return -1
    ''')
    with pytest.raises(InferError, match='path without return'):
        f(True)
    with pytest.raises(InferError, match='unknown variable'):
        g(0)


def test_array_callback_invalidation_and_evaluation_order():
    a = np.zeros(4, dtype=np.int64)
    write = jit_from_source('def write(a, change):\n    change(a)\n    a[0] = 99')
    with pytest.raises(ValueError, match='read-only'):
        write(a, lambda x: x.setflags(write=False))
    assert a[0] == 0
    a.setflags(write=True)
    with pytest.raises(ValueError, match='layout changed'):
        write(a, lambda x: x.resize((2, 2), refcheck=False))
    with pytest.raises(ZeroDivisionError):
        jit_from_source('def fail(a): a[99] = 1 // 0')(a)


def test_registered_callbacks_cannot_escape_their_context():
    with JITContext() as a, JITContext() as b:
        @a.reg
        def plus(n: int) -> int:
            return n + 1

        run = b.from_source('def run(x): return plus(x)', namespace={'plus': plus})
        with pytest.raises(InferError, match='different runtime contexts'):
            run(2)


def test_concurrent_cycle_reports_errors_instead_of_waiting(monkeypatch):
    space = {}
    first = jit_from_source('def first(n): return second(n)', namespace=space)
    second = jit_from_source('def second(n): return first(n)', namespace=space)
    barrier = threading.Barrier(2, timeout=5)
    infer = runtime.typeinfer

    def synchronized(*args, **kwargs):
        barrier.wait()
        return infer(*args, **kwargs)

    monkeypatch.setattr(runtime, 'typeinfer', synchronized)
    errors = []

    def worker(fn):
        try:
            fn(1)
        except InferError as error:
            errors.append(str(error))

    threads = [threading.Thread(target=worker, args=(fn,), daemon=True) for fn in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(6)
    assert len(errors) == 2 and all('mutual recursion' in e for e in errors)


def test_late_globals_fallback_metrics_and_context_lifetime():
    space = {}
    add = jit_from_source('def add(n): return n + offset', namespace=space)
    space['offset'] = 3
    assert add(2) == 5
    space['offset'] = 4
    assert add(2) == 6

    f = jit('def identity(x): return x', fallback=True, fallback_warning='ignore')
    a = np.array([1], dtype=np.uint8)
    assert f(a) is a
    assert runtime_stats(f)['backend'] == 'cpython'
    assert f(2) == 2
    assert runtime_stats(f)['backend'] == 'mixed'
    assert runtime_stats(f)['calls'] == 2

    with JITContext() as ctx:
        exec('def generated(x): return x', space)
        dynamic = ctx.jit(space['generated'], fallback=True, fallback_warning='ignore')
        assert dynamic(3) == 3
        assert runtime_stats(dynamic)['fallback_calls'] == 1
    with pytest.raises(RuntimeClosedError):
        dynamic(4)

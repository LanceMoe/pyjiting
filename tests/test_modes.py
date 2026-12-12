import math
from typing import Annotated, Iterable, Literal, Mapping, Sequence, TypeVar

import pytest

from pyjiting import JITContext, jit, jit_from_source, runtime_stats
from pyjiting.errors import FallbackWarning

T = TypeVar('T')


def test_mode_selects_arithmetic_without_disabling_compilation():
    source = 'def add(x: int): return x+1'
    limit = 2**63 - 1
    for fn in [jit(source), jit_from_source(source, mode='native')]:
        assert fn(limit) == -(2**63)
        assert runtime_stats(fn)['mode'] == 'native'
    with JITContext() as ctx:
        for fn in [jit(source, mode='python'), ctx.from_source(source, mode='python')]:
            assert fn(limit) == 2**63 and fn(2**100) == 2**100 + 1
            assert runtime_stats(fn)['mode'] == 'python'
            assert runtime_stats(fn)['backend'] == 'llvm'
    with pytest.raises(ValueError, match='mode'):
        jit(mode='unknown')


def test_python_mode_reads_live_closures_and_keeps_formatting():
    scale = 2

    @jit(mode='python')
    def calc(x):
        return x * scale, f'{x=:.1f}'

    scale = 4
    assert calc(3) == (12, 'x=3.0')


def test_annotations_and_ordinary_calls():
    config = {'offset': 3}

    def extra(x):
        return math.floor(x)

    @jit
    def calc(values: Sequence[int], options: Mapping[str, int], count: Annotated[int, 'count'],
             kind: Literal[1], rest: Iterable[int], item: T) -> tuple[float, int, int, int, T]:
        value = extra(values[0]) + math.log(8, 2) + options['extra'] + config['offset']
        return value, count, kind, sum(rest), item

    assert calc([2], {'extra': 1}, 4, 1, [5], 'a') == (9, 4, 1, 5, 'a')


def test_dynamic_flow_and_self_reference():
    factorial = jit_from_source('def fact(n): return 1 if n == 0 else n * fact(n-1)')
    assert factorial(6) == 720
    f = jit_from_source('''
        def f(x):
            a = 1
            a = 2.5
            return (a if x else 'no', x is True, x == 'True')
    ''')
    assert f(True) == (2.5, True, False)
    assert f(0) == ('no', False, False)
    assert jit_from_source('def f(): return -9223372036854775808')() == -2**63


def test_source_frontend_fallback_and_warning():
    fn = jit_from_source('def f(x: Unknown): return x', fallback=True)
    with pytest.warns(FallbackWarning):
        assert fn(7) == 7
    assert runtime_stats(fn)['fallback_calls'] == 1

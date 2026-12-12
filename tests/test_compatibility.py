from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pytest

from pyjiting import jit, jit_from_source, runtime_stats


@pytest.mark.parametrize('expr', ['a if test else b', 'a or b', 'test and a or b'])
def test_choice_keeps_exact_value(expr):
    choose = jit_from_source(f'def choose(a, b, test): return {expr}')
    for value in (True, 2**53 + 1):
        result = choose(value, 0.0, True)
        assert type(result) is type(value) and result == value


def test_identity_across_native_boundary():
    class Choice(IntEnum):
        FIRST = 1

    identity = jit_from_source('def identity(x): return x')
    assert identity(Choice.FIRST) is Choice.FIRST
    assert identity(np.bool_(True)) is np.True_
    assert identity((np.bool_(False), 1)) == (False, 1)
    items = [1000000]
    copy = jit_from_source('def copy(xs): return [x for x in xs]')
    assert copy(items)[0] is items[0]


def test_field_annotation_is_not_a_conversion():
    @dataclass(slots=True)
    class Flag:
        value: bool

    get = jit_from_source('def get(x): return x.value')
    flag = Flag(True)
    assert get(flag) is True
    setattr(flag, 'value', 2)
    assert get(flag) == 2

    events = []

    class Dynamic:
        __annotations__ = {"value": int}

        @property
        def value(self):
            events.append('read')
            return 2.5

    assert get(Dynamic()) == 2.5 and events == ['read']


def test_tuple_array_runs_once_without_fallback():
    @jit(fallback=True, fallback_warning='ignore')
    def read(pair, log):
        log.append(1)
        return pair[0]

    a = np.arange(2)
    log = []
    assert read((a,), log) is a and log == [1]
    assert runtime_stats(read)['fallback_calls'] == 0

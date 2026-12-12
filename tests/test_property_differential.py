import numpy as np
from hypothesis import given, settings, strategies as st

from pyjiting import jit


@jit
def property_numeric(left, right):
    return (left * 3 + right) // 7, (left - right) % 11


@jit
def property_array_sum(values):
    return sum(values)


@given(st.integers(-(1 << 30), (1 << 30) - 1),
       st.integers(-(1 << 30), (1 << 30) - 1))
@settings(max_examples=100, deadline=None)
def test_generated_numeric_semantics_match_python(left, right):
    assert property_numeric(left, right) == (
        (left * 3 + right) // 7, (left - right) % 11)


@given(st.lists(st.integers(-1000, 1000), max_size=50), st.booleans())
@settings(max_examples=60, deadline=None)
def test_generated_strided_arrays_match_numpy(items, reverse):
    values = np.asarray(items, dtype=np.int64)
    if reverse:
        values = values[::-1]
    assert property_array_sum(values) == np.sum(values)


@jit(mode='python')
def order_total(items, fee, waived):
    total = 0
    for price, quantity in items:
        total += price * quantity
    return total if waived else total + fee


@given(st.lists(st.tuples(st.integers(-2**100, 2**100), st.integers(0, 500)), max_size=15),
       st.integers(0, 2**75), st.booleans())
@settings(max_examples=100, deadline=None)
def test_order_totals_keep_python_precision(items, fee, waived):
    expected = getattr(order_total, '__wrapped__')(items, fee, waived)
    actual = order_total(items, fee, waived)
    assert actual == expected and type(actual) is type(expected)


@jit(mode='python')
def choose_default(value, default):
    return value or default


@given(st.one_of(st.none(), st.booleans(), st.integers(), st.text(), st.lists(st.integers(), max_size=4)),
       st.one_of(st.booleans(), st.integers(), st.text()))
@settings(max_examples=100, deadline=None)
def test_short_circuit_preserves_identity(value, default):
    assert choose_default(value, default) is (value or default)

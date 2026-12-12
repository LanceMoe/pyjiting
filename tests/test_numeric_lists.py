import pytest

from pyjiting import get_llvm_ir, inspect_specializations, jit_from_source


def test_guarded_numeric_iteration_and_changing_element_types():
    compiled = jit_from_source('''
        def total(values: list):
            result = 0
            for value in values:
                result += value
            return result
    ''')
    values: list = list(range(200))
    assert compiled(values) == sum(values)
    assert 'foreach_body' in get_llvm_ir(compiled, values)
    for sample in ([1.5, -2.], [1, 2.5], [2**80], [], [True, False]):
        values[:] = sample
        assert compiled(values) == sum(values)
    types = {entry['argument_types'] for entry in inspect_specializations(compiled)}
    assert types == {('List Int64',), ('List Double',), ('List',)}


def test_numeric_list_output_and_exceptions():
    squares = jit_from_source('def squares(n): return [i*i for i in range(n)]')
    assert 'list_fill' in get_llvm_ir(squares, 3)
    for n in (-2, 0, 1000):
        assert squares(n) == [i*i for i in range(n)]
    reciprocals = jit_from_source('def reciprocals(xs): return [1/x for x in xs]')
    assert reciprocals([1., -2.]) == [1., -.5]
    with pytest.raises(ZeroDivisionError):
        reciprocals([2, 0, 3])
    assert reciprocals([2, 4]) == [.5, .25]


def test_mutable_inputs_and_subclasses_keep_live_python_behavior():
    fn = jit_from_source('''
        def update(xs):
            alias = xs
            for i in range(len(xs)):
                alias[i] += 2
            return xs
    ''')
    values = [1, 2]
    assert fn(values) is values and values == [3, 4]

    class Reverse(list):
        def __iter__(self):
            return reversed(self)

    copy = jit_from_source('def copy(xs): return [x for x in xs]')
    assert copy(Reverse(values)) == [4, 3]
    assert inspect_specializations(copy)[0]['argument_types'] == ('List',)

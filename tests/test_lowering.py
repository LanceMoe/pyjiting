import pytest

from pyjiting import get_llvm_ir, jit_from_source, runtime_stats


def test_genexpr_reductions_short_circuit_and_keep_scope():
    events = []
    def mark(x):
        events.append(x)
        return x

    for name, values, expected in [('any', [0, 1, 2], True), ('all', [2, 0, 1], False)]:
        fn = jit_from_source(f'def f(xs, mark): return {name}(mark(x) for x in xs)')
        assert fn(values, mark) is expected
        assert events == values[:2]
        events.clear()
        assert fn([], mark) is (name == 'all')
        assert runtime_stats(fn)['backend'] == 'llvm'
    sum_squares = jit_from_source('''
        def f(n):
            x = 42
            return sum(x*x for x in range(n) if x % 2), x
    ''')
    assert sum_squares(6) == (35, 42)
    assert 'for_body' in get_llvm_ir(sum_squares, 6)


def test_named_expression_evaluates_once_and_explicit_raise_propagates():
    fn = jit_from_source('''
        def run(next_value):
            if (x := next_value()) < 0:
                raise ValueError(x)
            return x * 2
    ''')
    items = iter([3, -1, 7])
    assert fn(items.__next__) == 6
    with pytest.raises(ValueError, match='-1'):
        fn(items.__next__)
    assert next(items) == 7
    assert runtime_stats(fn)['backend'] == 'llvm'


def test_pattern_order_guards_and_capture_bindings():
    select = jit_from_source('''
        def select(subject, guard):
            match subject():
                case [head, *tail] if guard(head): return tail
                case [x, y]: return x + y
                case {'key': key, **rest}: return key, rest
                case _: return None
    ''')
    events = []
    values = iter([[1, 2], [4, 5, 6], {'key': 9, 'extra': 7}, 'ab'])
    def guard(x):
        events.append(x)
        return x > 1
    assert select(values.__next__, guard) == 3
    assert select(values.__next__, guard) == [5, 6]
    assert select(values.__next__, guard) == (9, {'extra': 7})
    assert select(values.__next__, guard) is None
    assert events == [1, 4]
    assert runtime_stats(select)['backend'] == 'llvm'


def test_local_import_and_immediate_lambda_evaluate_argument_once():
    f = jit_from_source('''
        def f(take):
            import math as m
            return (lambda x: m.floor(x) + x)(take())
    ''')
    values = iter([2.5, 7.0])
    assert f(values.__next__) == 4.5 and next(values) == 7.0
    assert runtime_stats(f)['backend'] == 'llvm'


def test_boxed_record_batch_preserves_filters_short_circuit_and_errors():
    from pyjiting import explain

    first = jit_from_source("def f(rows): return any(r['flag'] for r in rows)")
    rows = iter([{'flag': True}, {}])
    assert first(rows) is True
    assert next(rows) == {}
    assert 'reduce_records' in explain(first)['python_operations']
    total = jit_from_source("def f(rows): return sum(r['v'] for r in rows if r['use'])")
    assert total([{'use': False}, {'use': True, 'v': 2**80}]) == 2**80
    with pytest.raises(KeyError, match='v'):
        total([{'use': True}])


def test_local_expression_captures_current_value_inside_loop():
    f = jit_from_source('''
        def f(n):
            def project(x):
                return x * scale
            total = 0
            for scale in range(n):
                total += project(scale + 1)
            return total
    ''')
    assert f(10) == sum(x * (x+1) for x in range(10))
    assert 'mul i64' in get_llvm_ir(f, 10)


def test_terminal_cleanup_preserves_suppression_and_executes_once():
    from contextlib import contextmanager

    @contextmanager
    def manager():
        events.append('enter')
        try:
            yield
        except ZeroDivisionError:
            events.append('suppress')
        finally:
            events.append('exit')

    f = jit_from_source('''
        def f(manager, n, d):
            total = 0
            for i in range(n): total += i
            with manager():
                return total / d
    ''')
    events = []
    assert f(manager, 4, 2) == 3 and events == ['enter', 'exit']
    events.clear()
    assert f(manager, 4, 0) is None and events == ['enter', 'suppress', 'exit']
    assert 'for_body' in get_llvm_ir(f, manager, 4, 2)
    g = jit_from_source('''
        def g(n, d, events):
            value = n * n
            try:
                return value // d
            except ZeroDivisionError:
                return -1
            finally:
                events.append(value)
    ''')
    events.clear()
    assert g(3, 0, events) == -1 and events == [9]
    assert runtime_stats(g)['backend'] == 'llvm'

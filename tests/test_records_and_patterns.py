from dataclasses import dataclass

import pytest

from pyjiting import get_llvm_ir, inspect_specializations, jit, jit_from_source, runtime_stats
from pyjiting.errors import InferError, InfiniteType
from pyjiting.types import FuncType, InstanceType, TupleType, VarType, int64_t
from pyjiting.utils import apply, unify


@dataclass(slots=True)
class Point:
    x: int
    y: int

    def shift(self, amount):
        self.x += amount
        return self


class ColoredPoint(Point):
    pass


def test_typed_constructor_and_scalar_field_inference_preserve_identity():
    @jit
    def create(x, y) -> Point:
        return Point(x, y)

    @jit(fallback=False)
    def distance_squared(p: Point):
        return p.x * p.x + p.y * p.y

    @jit
    def move(p, amount):
        p.y += amount
        p.x = 1
        return p.shift(amount)

    point = create(3, 4)
    assert distance_squared(point) == 25
    assert inspect_specializations(distance_squared)[0]['return_type'] == 'Int64'
    assert 'mul i64' in get_llvm_ir(distance_squared, point)
    assert move(point, 5) is point
    assert distance_squared(point) == 117
    assert distance_squared(ColoredPoint(3, 4)) == 25
    with pytest.raises(TypeError, match='expected Point'):
        distance_squared(object())  # pyright: ignore[reportArgumentType]


def test_user_types_have_distinct_signatures_even_if_named_the_same():
    first = type('Record', (), {'value': 7, '__annotations__': {'value': int}})
    second = type('Record', (), {'value': 'word', '__annotations__': {'value': str}})
    field = jit_from_source('def field(record): return record.value')
    assert field(first()) == 7
    assert field(second()) == 'word'
    assert len({entry['native_symbol'] for entry in inspect_specializations(field)}) == 2


def test_property_assignment_order_and_exception_propagation():
    events = []

    class Record:
        @property
        def value(self):
            events.append('get')
            return 3

        @value.setter
        def value(self, n):
            events.append(('set', n))
            if n == 7:
                raise ValueError('seven')

    def owner():
        events.append('owner')
        return Record()

    def rhs():
        events.append('rhs')
        return 4

    update = jit_from_source('def update(target, rhs): target().value += rhs()')
    with pytest.raises(ValueError, match='seven'):
        update(owner, rhs)
    assert events == ['owner', 'get', 'rhs', ('set', 7)]
    events.clear()
    jit_from_source('def put(target, rhs): target().value = rhs()')(owner, rhs)
    assert events == ['rhs', 'owner', ('set', 4)]


def test_native_assertion_is_lazy_and_propagates_across_jit_calls():
    @jit
    def validate(x, message):
        assert x >= 0, message()
        return x + 1

    @jit
    def caller(x, message):
        return validate(x, message) * 2

    events = []

    def message():
        events.append('failed')
        return 'negative input'

    assert caller(2, message) == 6 and not events
    with pytest.raises(AssertionError, match='negative input'):
        caller(-1, message)
    assert events == ['failed']
    assert 'assert_failed' in get_llvm_ir(validate, 2, message)


def test_match_evaluates_subject_once_and_respects_singletons_and_guards():
    @jit
    def classify(value, guard):
        match value:
            case True:
                return 'boolean'
            case 1 | 2 if guard():
                return 'small'
            case 'go':
                return 'run'
            case None:
                return 'missing'
            case _:
                return 'other'

    events = []
    for value, name in [(1, 'small'), (True, 'boolean'), (2, 'small'), ('go', 'run'),
                        ('stop', 'other'), (None, 'missing')]:
        assert classify(value, lambda: events.append('guard') or True) == name
    assert events == ['guard', 'guard']
    assert runtime_stats(classify)['backend'] == 'llvm'
    once = jit_from_source('''
        def choose(next_item):
            match next_item():
                case 3: return 1
                case 4: return 2
                case _: return 0
    ''')
    items = iter([4, 3])
    assert once(lambda: next(items)) == 2 and next(items) == 3
    unpack = jit_from_source('''
        def first(x):
            match x:
                case [y, *_]: return y
    ''')
    assert unpack([7, 1]) == 7 and runtime_stats(unpack)['backend'] == 'llvm'


def test_inference_uses_only_reachable_branch_environments():
    f = jit_from_source('''
        def f(flag):
            if flag:
                return 0
            else:
                amount = 3
            return amount + 2
    ''')
    assert f(True) == 0 and f(False) == 5
    invalid = jit_from_source('def invalid(x):\n    if x: y = 2\n    return y')
    assert invalid(True) == 2
    with pytest.raises(UnboundLocalError, match='y'):
        invalid(False)


def test_constraint_substitution_preserves_classes_and_rejects_cycles():
    record = InstanceType(Point)
    variable = VarType('x')
    generic = FuncType(args=[record, variable], return_type=TupleType([variable, record]))
    concrete = FuncType(args=[record, int64_t], return_type=TupleType([int64_t, record]))
    assert apply(unify(generic, concrete), generic) == concrete
    assert unify(variable, variable) == {}
    with pytest.raises(InfiniteType):
        unify(variable, generic)


def test_match_capture_outlives_the_case():
    fn = jit_from_source('''
        def f(x):
            match x:
                case [a, b]: pass
                case _: return 0
            return a + b
    ''')
    assert fn([7, 8]) == 15
    assert fn([]) == 0
    assert runtime_stats(fn)['backend'] == 'llvm'

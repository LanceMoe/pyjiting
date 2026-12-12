"""Repeatable cold/warm benchmark with optional JSON output."""

import argparse
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import llvmlite
import numpy as np

from pyjiting import clear_cache, explain, jit, runtime_stats


@jit
def modular_sum(limit):
    total = 0
    for value in range(limit):
        total += value % 97
    return total


def modular_sum_python(limit):
    total = 0
    for value in range(limit):
        total += value % 97
    return total


@jit(fallback=False)
def strided_sum(values):
    return sum(values)


@jit
def list_loop(values):
    total = 0
    for value in values:
        total += value
    return total


@jit
def squares(n):
    return [i*i for i in range(n)]


@jit
def native_string_index(value, index):
    return value[index]


@jit
def runtime_string_upper(value):
    return value.upper()


@jit
def order_total(prices, units, returned):
    cents = 0
    for i in range(len(prices)):
        if not returned[i]:
            cents += prices[i] * units[i]
    return cents


@jit
def invoice_rows(rows):
    return sum(row['cents'] for row in rows if row['paid'])


def business_cases(repeat):
    # Include both a numeric batch and Python records with object lookups.
    n = 10_000
    prices = np.arange(100, n + 100, dtype=np.int64)
    units = (prices % 9 + 1).astype(np.uint8)
    returned = prices % 7 == 0
    rows = [{'cents': int(price), 'paid': bool(price % 3)} for price in prices[:500]]
    cases = {}
    for fn, args in ((order_total, (prices, units, returned)), (invoice_rows, (rows,))):
        reference = getattr(fn, '__wrapped__')
        expected = int(reference(*args))
        clear_cache(fn)
        for phase, op, count in [('cold', fn, 1), ('warm', fn, repeat), ('cpython', reference, repeat)]:
            cases[f'{fn.__name__}_{phase}'] = measure(lambda: op(*args), count, expected)
    return cases


def measure(function, repeat, expected=None):
    samples = []
    for _ in range(repeat):
        started = perf_counter_ns()
        result = function()
        elapsed = perf_counter_ns() - started
        if expected is None:
            expected = result
        elif result != expected:
            raise AssertionError(f'benchmark result changed: {result!r} != {expected!r}')
        samples.append(elapsed)
    return {
        'result': float(expected) if isinstance(expected, np.floating) else expected,
        'median_ns': int(statistics.median(samples)),
        'min_ns': min(samples),
        'stdev_ns': int(statistics.stdev(samples)) if len(samples) > 1 else 0,
        'samples_ns': samples,
    }


def run(repeat):
    limit = 100_000
    clear_cache(modular_sum)
    expected_scalar = modular_sum_python(limit)
    cold = measure(lambda: modular_sum(limit), 1, expected_scalar)
    warm = measure(lambda: modular_sum(limit), repeat, expected_scalar)
    python = measure(lambda: modular_sum_python(limit), repeat, expected_scalar)

    values = np.arange(200_000, dtype=np.float64)[::-3]
    clear_cache(strided_sum)
    expected_array = np.sum(values)
    array_cold = measure(lambda: strided_sum(values), 1, expected_array)
    array_warm = measure(lambda: strided_sum(values), repeat, expected_array)
    numpy = measure(lambda: np.sum(values), repeat, expected_array)

    text = 'Pyjiting-你好-🙂' * 200
    clear_cache(native_string_index)
    native_string_cold = measure(lambda: native_string_index(text, -1), 1, '🙂')
    native_string_warm = measure(lambda: native_string_index(text, -1), repeat, '🙂')
    clear_cache(runtime_string_upper)
    callbacks_before = runtime_stats()['string_callbacks'].get('upper', 0)
    runtime_string_cold = measure(lambda: runtime_string_upper(text), 1, text.upper())
    runtime_string_warm = measure(lambda: runtime_string_upper(text), repeat, text.upper())
    callback_delta = runtime_stats()['string_callbacks'].get('upper', 0) - callbacks_before

    items = list(range(10_000))
    list_cases = {}
    for fn, argument in ((list_loop, items), (squares, len(items))):
        original = getattr(fn, '__wrapped__')
        reference = original(argument)
        assert fn(argument) == reference
        for name, operation in [('warm', fn), ('cpython', original)]:
            sample = measure(lambda: operation(argument), repeat, reference)
            if isinstance(reference, list):
                sample['result'] = {'length': len(reference), 'last': reference[-1]}
            list_cases[f'{fn.__name__}_{name}'] = sample

    cold_overhead = max(0, cold['median_ns'] - warm['median_ns'])
    warm_saving = python['median_ns'] - warm['median_ns']
    break_even = math.ceil(cold_overhead / warm_saving) if warm_saving > 0 else None

    orders = business_cases(repeat)
    return {
        'python_operations': {f.__name__: explain(f)['python_operations'] for f in (order_total, invoice_rows)},
        'environment': {
            'python': sys.version.split()[0],
            'platform': platform.platform(),
            'processor': platform.processor(),
            'llvmlite': llvmlite.__version__,
            'numpy': np.__version__,
        },
        'repeat': repeat,
        'break_even_calls': {'scalar_vs_cpython': break_even},
        'runtime_callbacks': {'string_upper': callback_delta},
        'cases': {
            **orders, **list_cases,
            'scalar_cold': cold,
            'scalar_warm': warm,
            'scalar_cpython': python,
            'strided_array_cold': array_cold,
            'strided_array_warm': array_warm,
            'strided_array_numpy': numpy,
            'native_string_index_cold': native_string_cold,
            'native_string_index_warm': native_string_warm,
            'runtime_string_upper_cold': runtime_string_cold,
            'runtime_string_upper_warm': runtime_string_warm,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error('--repeat must be at least 2')
    report = run(args.repeat)
    for name, result in report['cases'].items():
        displayed = ascii(result['result'])
        if len(displayed) > 96:
            displayed = displayed[:93] + '...'
        print(f"{name}: median={result['median_ns'] / 1e6:.3f} ms "
              f"min={result['min_ns'] / 1e6:.3f} ms result={displayed}")
    print(f"scalar break-even calls: {report['break_even_calls']['scalar_vs_cpython']}")
    print(f"string upper runtime callbacks: {report['runtime_callbacks']['string_upper']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Bounded parallel dispatch for independent calls to a decorated kernel."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import Callable, Iterable, TypeVar

T = TypeVar('T')
R = TypeVar('R')


def parallel_map(function: Callable[[T], R], values: Iterable[T], *, workers: int | None = None) -> list[R]:
    """Apply a JIT function to independent inputs, preserving result order.

    Consume at most twice the worker count ahead. On failure queued calls are
    cancelled and running calls finish before the exception is propagated.
    """
    if not hasattr(function, '__pyjiting_tree__'):
        raise TypeError('parallel_map expects a @jit function')
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if workers == 1:
        return list(map(function, values))
    results = []
    inputs = iter(values)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='pyjiting') as pool:
        pending = deque()
        try:
            for item in islice(inputs, 2 * workers):
                pending.append(pool.submit(function, item))
            while pending:
                results.append(pending.popleft().result())
                try:
                    item = next(inputs)
                except StopIteration:
                    continue
                pending.append(pool.submit(function, item))
        finally:
            for future in pending:
                future.cancel()
    return results

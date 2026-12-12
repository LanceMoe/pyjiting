**Languages:** [English](README.md) · [简体中文](README.zh.md) · [日本語](README.ja.md)

# Pyjiting

`@jit` tries native compilation first. When a Python function or its arguments cannot be compiled, the decorator calls the original function automatically. Ordinary scalar globals and closure cells stay live. Builtin `sum`, `any` and `all` keep their Python behavior on NumPy arrays. Check `explain(fn)` for the backend, reasons, generated Python operations and timings.

Use `@jit(mode="python")` for Python object arithmetic, especially when exact integer precision is required throughout. The default checks signed 64-bit scalar arithmetic and can discard an overflowing pure numeric computation. Calls with callbacks or writes are never retried after execution. Native NumPy arithmetic still has fixed widths and may promote scalar types. Some compiled operations can raise `OverflowError` when a safe retry is impossible.

**Migration from 0.x**. `@jit(fallback=False)` requests the previous strict native behavior, including frozen constants, wrapping integers and whole-array reductions. `fallback=True` retains those native choices with explicit fallback warnings. Source strings and `jit_from_source` keep the strict default.

`precompile(fn, (1,), (1.0,))` prepares signatures without running the function. `parallel_map(fn, inputs, workers=4)` runs independent calls in input order for results. Side effects can interleave. `JITContext(cache_dir=path, cache_max_bytes=100_000_000)` limits disk usage on writes and releases code memory when closed. `explain(fn)['average_execution_ns']` measures successful compiled calls including argument conversion, excluding compilation and dispatch lookup. `vectorized` reports vector types in optimized IR, not measured hardware speedup.

Read-only loops over homogeneous plain `int` or `float` lists can use packed
Int64 (wrapping) or Double buffers. Each call checks and copies its inputs.
Simple numeric comprehensions materialize their result in a single batch.
Mixed, aliased and mutable lists retain Python object semantics.

Pyjiting is an experimental Python JIT compiler, which is the product of my undergraduate thesis. The goal is to implement a light-weight miniature general-purpose Python JIT compiler, using LLVM (via [llvmlite](https://llvmlite.readthedocs.io/)) as the backend.

```python
from pyjiting import jit

@jit
def fib(x):
    if x < 3:
        return 1
    return fib(x-1) + fib(x-2)

print(fib(40))  # ~40x faster than CPython
```

## How it works

Pyjiting compiles a function to native code when it is first called. A function decorated with `@jit` goes through the following pipeline:

```
 Python source
      │  ast.parse + ASTVisitor (pyjiting/parser.py)
      ▼
 Core AST (pyjiting/ast.py)
      │  Runtime argument types (pyjiting/main.py)
      ▼
 Monomorphic type inference (pyjiting/infer.py)
      │
      ▼
 Specialized AST ──► LLVM IR codegen (pyjiting/codegen.py)
                          │
                          ▼
              LLVM opt (O3 + loop vectorization, new pass manager)
                          │
                          ▼
              MCJIT compilation ──► ctypes callback (pyjiting/ll_types.py)
```

1. **Parsing** — the function source is parsed into a small Core AST (`pyjiting/parser.py`).
2. **Type inference** Infer each specialization from the concrete argument types and annotations.
3. **Specialization** Cache one compiled version per function and argument signature.
4. **Codegen** — LLVM IR is generated for that signature and compiled to native code with the LLVM optimizer and MCJIT engine.
5. **Caching** — each specialized signature is compiled only once and cached by its mangled name; subsequent calls with the same types dispatch directly to the native code.

## Supported subset

| Area | Supported behavior | Regression coverage |
|---|---|---|
| Specialization | Separate native specialization per scalar/array/string signature; decoration-instance isolation, deterministic native names, bounded per-function caches, concurrent compilation isolation and native JIT-to-JIT calls | `tests/test_specialization.py`, `tests/test_runtime_state.py`, `tests/test_extensions.py` |
| Scalars | Bool, Int32, Int64, Float32 and Float64; deterministic widening and fixed-width integer wraparound | `tests/test_infer.py`, `tests/test_arith.py` |
| Arithmetic | `+ - * / // % **`, unary `-`, Python floor/mod signs, constant integer powers, NaN-aware scalar truthiness | `tests/test_arith.py` |
| Control flow | `if`, `while`, `for range`, array row and string iteration, `break`, `continue`, negative/dynamic steps, nested loops and loop `else` | `tests/test_control_flow.py`, `tests/test_extensions.py` |
| Strings | Unicode values, comparison/membership, full slicing, concat/repeat, transforms, predicates, search, and `ord`/`chr` | `tests/test_string.py`, `tests/test_string_phase2.py` |
| Tuples | Fixed and variable lengths, dynamic indexing, slicing, concatenation, repetition, iteration, comparison and unpacking | `tests/test_tuple_phase4.py`, `tests/test_builtin_types.py` |
| Other built-in types | `complex`, `bytes`, `bytearray`, `memoryview`, `range`, `slice`, `None` and optional annotations | `tests/test_builtin_types.py` |
| Lists | Mixed and nested elements, literals, comprehensions, `list()`, indexing and slice mutation, iteration, standard methods and argument/return identity | `tests/test_list.py` |
| Sets | `set` and `frozenset`, displays and comprehensions, iteration, algebra, comparisons, and standard methods | `tests/test_set.py` |
| Dictionaries | Displays with `**`, comprehensions, `dict()`, key access and updates, live views, merge operators, and standard methods | `tests/test_dict.py` |
| Arrays | Eleven native ndarray dtypes; checked indexing, strided multidimensional access, row iteration, and multidimensional scalar `sum`/`any`/`all` reductions | `tests/test_array.py`, `tests/test_extensions.py`, `tests/test_numeric_phase3.py` |
| Python syntax | f-strings, keyword and variadic calls, and a CPython backend for generators, exception handling, context managers, class patterns, async functions and closures | `tests/test_python_syntax.py` |
| Built-in functions | `round`, `pow`, `min`/`max`, `sorted`, `map`, `filter`, `zip` and more through the Python runtime, plus native numerical and string intrinsics | `tests/test_python_builtins.py`, `tests/test_numeric_phase3.py` |
| Constants | Immutable scalar/string globals and closure values captured when `@jit(fallback=False)` is applied | `tests/test_numeric_phase3.py` |
| Annotations and callbacks | Scalar/string annotations, deferred `np.ndarray` dtype specialization, and persistent annotated `@reg` callbacks | `tests/test_parser.py`, `tests/test_reg_callback.py`, `tests/test_extensions.py` |
| Validation | Parser source locations, inference rules and LLVM verification for generated modules | `tests/test_parser.py`, `tests/test_codegen.py` |

### Python types and collections

Lists can contain mixed types and nested lists, including `None`. They support negative indices, slices, item and slice assignment/deletion, starred and nested unpacking, iteration, membership, comparison, concatenation, repetition, and all standard list methods, including `sort(key=..., reverse=...)`. Arguments and return values preserve the identity of Python lists. Mutations are visible through aliases, and slicing and `copy()` make shallow copies. `list[T]` annotations identify a list and do not enforce `T` at runtime. LLVM compiles the surrounding function and calls the Python runtime for list operations.

Sets support displays with `*iterable`, comprehensions, `set(iterable)`, and the standard methods. Union, intersection, difference, symmetric difference, membership and subset/superset comparisons follow Python semantics, including when mixed with `frozenset`. Passing or returning a set preserves its identity, so aliases see changes made by mutating methods or augmented assignment. `set[T]` and `frozenset[T]` identify the outer type at runtime. LLVM compiles the surrounding function and calls Python for collection operations.

Dictionaries support displays with `**mapping`, comprehensions, and `dict()` from mappings, pairs, or keyword arguments. They preserve insertion order, key semantics, and object identity. Key access, assignment, deletion, membership, equality, `|`, `|=`, and all standard methods (including `dict.fromkeys()`) use the Python runtime. `keys()`, `values()`, and `items()` return live, reversible views. `dict[K, V]` checks the container type without checking each key or value.

The JIT accepts and returns `complex`, `bytes`, `bytearray`, `memoryview`, `range`, `slice` and `None`. Python handles complex arithmetic, binary sequence methods, buffer views, and range and slice operations. Mutable buffers and views retain their identity, so writes through a writable view reach the original buffer. String methods such as `split()`, `encode()` and `format()` also use the Python runtime when there is no native implementation.

Annotations such as `int | None`, `Optional[int]`, and `object` use Python objects at runtime. Union annotations do not enforce the individual member types. Boolean results retain their `bool` type, including inside a fixed tuple. Strict native `int` arguments use signed 64-bit integers, and native integer arithmetic wraps on overflow. A value explicitly passed as `object` uses Python arithmetic. Native loads support bool, int8/16/32/64, uint8/16/32/64 and float32/64. NumPy handles other dtypes, partial indices, row views and narrow writes. Python mode keeps builtin reduction semantics. Returning an array preserves the Python owner, including inside tuples.

### Numeric and array semantics

In strict native mode, pyjiting uses fixed-width Int32/Int64 values, not arbitrary-precision Python integers. Mixed scalar operations use deterministic promotion: int32 widens to int64 as needed, float32 widens to float64 when combined with int64 or float64, and `/` produces a floating result. NumPy checks the range when a Python integer is written to an int32 array.

In strict native mode, integer arithmetic follows two's-complement fixed-width behavior. In particular, the minimum signed integer divided by -1 remains the minimum signed integer, rather than attempting arbitrary-precision promotion.

Array descriptors carry `data`, `ndim`, `shape`, byte `strides`, `itemsize`, NumPy flags, and a reference to the Python array. That reference preserves NumPy behavior in `list(array)` and preserves the array object in `[array]`. Element reads and writes support checked negative indices and multidimensional, transposed, sliced, negative-stride, byte-strided, and unaligned NumPy views. Loads and stores use alignment-safe accesses; an actual write to a read-only view raises `ValueError("assignment destination is read-only")`. Out-of-range element or shape indices raise `IndexError`. Partial indices return NumPy views. Array creation, slices, broadcasting, matrix multiplication and ufuncs call NumPy on the original objects. Views share storage. See `examples/example_numpy_pipeline.py`.
In strict native mode, strided arrays of any rank support native whole-array `sum`, `any`, and `all`; int32/float32 sums widen to int64/float64 and empty identities match Python. Use `np.sum(x, axis=...)` or `x.sum(axis=...)` for NumPy reductions, including `keepdims` and negative axes.

Immutable numeric and string globals/nonlocals are frozen into Core literals when `@jit(fallback=False)` is applied. Native `math` support includes `sin`, `cos`, `sqrt`, `exp`, `log`, `log2`, `log10`, floating classification, and the standard constants. Domain and range failures use the JIT error ABI.

Strings use a length-delimited UTF-32 ABI, so Unicode code-point indexing and embedded NUL characters are preserved. Temporary and returned strings live in a per-dispatch arena. Slices support omitted, positive, negative and dynamic non-zero steps. Membership, Unicode case transforms, whitespace trimming, replacement, character predicates, `ord` and `chr` follow Python semantics within the typed subset.

Fixed tuples still specialize by element type and use shape-specific structures with a reference to the original Python tuple where available. Bare `tuple` and `tuple[T, ...]` annotations use runtime tuple objects. Tuples support dynamic indexing, slicing, iteration, starred unpacking, comparison and sequence operations.

Each specialization is keyed by its decorated compilation-unit identity and argument types, and uses a private LLVM symbol. Functions with the same short name, source location, or signature therefore cannot share a cached native implementation by accident. `runtime_stats()` exposes cache/callback/literal counters; `clear_cache(function=None)` removes dispatcher cache entries but does not claim to release MCJIT code memory.

`@jit` and `jit_from_source` bind positional-only and keyword-only parameters, supported defaults, `*args` and `**kwargs`. Mutable defaults keep their identity across calls. Compiled callers can pass named and expanded arguments. Source definitions evaluate defaults once and use the supplied `namespace` dictionary for global names, including bindings added after the function is created.

F-strings run inside LLVM functions and use Python's formatting protocol for conversions and nested format specifications. Common builtins such as `round`, `pow`, `bin`, `oct`, `hex`, `ascii`, `callable`, `getattr`, `hasattr`, `map`, `filter` and `print` use the Python object runtime. `min` and `max` accept `key` and `default`, `sorted` accepts `key` and `reverse`, and `zip` accepts `strict`.

Ordinary classes and dataclasses can be passed to and returned from JIT functions. For guarded slots the compiler uses scalar field annotations (`int`, `float`, `bool`, `str`) for arithmetic. Python handles attribute lookup, mutation, methods and descriptors. `assert` and literal `match` cases, including guards, alternatives and `_`, use LLVM control flow. Class patterns use CPython. See `examples/example_records.py`.

Native mode compiles ordinary assignment expressions, immediate lambdas, simple imports and single-clause `sum`, `any` and `all` generator expressions. It can batch projections over Python records. LLVM dispatches sequence and mapping cases with Python pattern probes. Escaping generators, class patterns, exception handlers, `with`, async functions, nested definitions and frame-sensitive operations such as `locals()` use CPython.

### Compilation diagnostics and persistent caching

`explain(fn)` reports the selected mode, backend, reasons, Python operations and specialization metadata without running the function. A pending function has no compiled signature yet. `python_operations` lists generated calls, including code on untaken branches.

The in-memory cache is on by default. For cross-process reuse, set `PYJITING_CACHE_DIR` before importing Pyjiting or pass a private directory to `JITContext(cache_dir=...)`. The directory holds executable machine code. Only use a path you control. The key includes the generated IR, version, LLVM target and CPU features. Cache hits still parse and check the IR but skip optimization and object emission. Modules containing process addresses or external JIT links stay in memory. `clear_cache()` evicts memory entries. To reclaim disk space, remove the `.pjobj` files when idle.

```python
from pathlib import Path
from pyjiting import JITContext, explain

with JITContext(cache_dir=Path.home() / '.cache' / 'pyjiting') as ctx:
    total = ctx.from_source('def total(n): return sum(i*i for i in range(n))')
    print(total(1000))
    print(explain(total)['signatures'][0]['disk_cache'])
```

For LLVM functions, use `compiled.specialize(*args, **kwargs)` to compile without executing, `runtime_stats(compiled)` and `inspect_specializations(compiled)` for metrics, and `get_llvm_ir(compiled, *args, **kwargs)` for diagnostics. Statistics include compile waits, per-signature compile counts, failure details, string runtime calls, and registered callback calls. `JITContext` provides an isolated engine, module and specialization budgets, explicit close semantics, and cleanup of callbacks registered through that context.

With `fallback=True`, unsupported frontend, inference, or code-generation paths execute the original Python function. The emitted `FallbackWarning` exposes `function`, `reason`, and `error_type`; `fallback_warning` accepts `"once"` (default), `"always"`, or `"ignore"`. Specialization limits, context resource limits, closed runtimes, and internal LLVM failures never fall back. String indexing and comparisons are native UTF-32 operations; complex Unicode transforms such as `upper()` and `lower()` still call the Python string runtime, and their crossings remain visible through `runtime_stats()['string_callbacks']`.

To reuse output storage, pass a caller-owned output array. See `examples/example_array_output.py`. Shape and dtype must be compatible and the output must be writeable. Independent outputs, exact in-place updates, and non-overlapping views sharing a base are supported. Partially overlapping input/output views are deliberately outside the contract because sequential writes can alter later reads.
## Requirements
- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)
- llvmlite >= 0.49.0
- numpy >= 2.5.2

Project dependencies are declared in `pyproject.toml` and locked in `uv.lock`. Use
`uv` to create the environment and run all project commands; `requirements.txt` is
not part of the development workflow.

## Development with uv

```bash
uv sync --extra dev
uv run coverage run -m pytest -q
uv run coverage report
uv run pyright
```

`uv sync` creates or updates the local `.venv` from the locked dependency set. The
project is installed into that environment, so examples can be run directly with
`uv run`.

Build distributable artifacts with:

```bash
uv build
```

The source distribution and wheel are written to `dist/`.

## Usage

### JIT compile a function

```python
from pyjiting import jit

@jit
def is_prime(x):
    if x < 2:
        return 0
    i = 2
    while i * i <= x:
        if x % i == 0:
            return 0
        i = i + 1
    return 1

is_prime(169941229)   # returns 1 (compiled for int)
```

### Dynamic typing

The same function can be specialized for different argument types. Each new type combination triggers one extra compilation, then it is cached:

```python
@jit
def test(a, b):
    return a + b

print(test(114, 514))    # 628   (int64 specialization)
print(test(11.4, 51.4))  # 62.8  (double specialization)
```

### `@jit` and `@reg`

`@jit` marks a function as a compilation target. Its source is parsed when the decorator runs, then it is specialized and compiled to native code on the first call for each argument-type signature. Use it for the numerical and control-flow-heavy part of a workload.

`@reg` marks an ordinary Python function as a callback that JIT-compiled code may invoke. It is not compiled by pyjiting: the native function crosses the ctypes callback boundary to execute the original Python implementation. Use it for reporting, logging, or existing Python-only operations. Registered functions need supported scalar/string parameter and return annotations: `int`, `float`, `bool`, `str`, `np.int32`, `np.int64`, `np.float32`, or `np.float64`. Registrations are bound by callable identity, so same-named callbacks remain isolated. A callback exception is captured by the dispatch frame and re-raised at the outer Python call site; native user logic does not continue with a placeholder return value.

| Decorator | Role | Runs as | Typical use |
|---|---|---|---|
| `@jit` | Compiles a function | LLVM-generated native code | Numeric kernels, loops, recursion |
| `@reg` | Registers a callable for JIT code | Original Python function through ctypes | Logging, reporting, Python-only integration |

### Call Python code from JITed functions

Plain Python functions can be called from native code when registered with `@reg` and fully annotated with supported scalar types:
```python
from pyjiting import jit, reg

@reg
def report(x: int) -> int:
    print(f'{x} is prime!')
    return 0

@jit
def find_primes(n):
    for i in range(2, n):
        is_prime = True
        for j in range(2, i):
            if i % j == 0:
                is_prime = False
                break
        if is_prime == True:
            report(i)
    return 0
```

### Run the examples

```bash
uv run examples/example_fib.py
uv run examples/example_find_primes.py
uv run examples/example_is_prime.py
uv run examples/example_loop.py
uv run examples/example_while.py
uv run examples/example_generic.py
uv run examples/example_bool_ops.py
uv run examples/example_float_math.py
uv run examples/example_array_2d.py
uv run examples/example_annotations.py
uv run examples/example_mixed_types.py
uv run examples/example_lists.py
uv run examples/example_sets.py
uv run examples/example_dicts.py
uv run examples/example_builtin_types.py
uv run examples/example_python_syntax.py
uv run examples/example_numpy_pipeline.py
uv run examples/example_records.py
```

## Performance

Run `uv run benchmarks/benchmark.py --repeat 20` for repeated cold, warm, CPython and NumPy comparisons. Add `--json result.json` to save raw samples and environment metadata. The harness validates results and reports median, minimum and standard deviation. Cold calls include specialization and LLVM compilation; warm calls use an existing native specialization.

You can find the source code of these test samples in the `examples/` directory.

```
My test environment:
CPU: 13th Gen Intel(R) Core(TM) i5-13600K@5.4Ghz
Memory: 64GB
OS: Windows 11 64bit (10.0.26200)
Python 3.12.11 64bit
LLVMLite 0.49.0
NumPy 2.5.2
```

| Benchmark | JIT | CPython | Speedup |
|---|---:|---:|---:|
| `fib(40)` | 126.2 ms | 5056.4 ms | ~40x |
| `find_primes(100000)` | 909.4 ms | 11984.9 ms | ~13.2x |
| `is_prime(169941229)` | 340.5 ms | 4462.4 ms | ~13.1x |
| `loop(100000000)` | ~0 ms | 1871.1 ms | ∞ (see note below) |
| `test_while(100000000)` | ~0 ms | 1669.1 ms | ∞ (see note below) |

Raw output:

```
fib_jit(40) = 102334155 (cost time: 126.23047828674316 ms)
fib_nojit(40) = 102334155 (cost time: 5056.420564651489 ms)
rate: 40.057049876380916

find_primes_jit(100000) = 0 (cost time: 909.3630313873291 ms)
find_primes_nojit(100000) = 0 (cost time: 11984.926223754883 ms)
rate: 13.179473774594307

is_prime_jit(169941229) = True (cost time: 340.4872417449951 ms)
is_prime_nojit(169941229) = True (cost time: 4462.382793426514 ms)
rate: 13.105873719546224

loop_jit(100000000) = 200000000 (cost time: 0.0 ms)
loop_nojit(100000000) = 200000000 (cost time: 1871.0994720458984 ms)
rate: Infinite

test_while_jit(100000000) = 100000000 (cost time: 0.0 ms)
test_while_nojit(100000000) = 100000000 (cost time: 1669.1172122955322 ms)
rate: Infinite
```

> Note: the trivial `loop`/`while` benchmarks only count a counter, so LLVM optimizes them away entirely at `-O3` — hence the "Infinite" speedup. The other benchmarks do real work.

## Project layout

```
pyjiting/
├── __init__.py   # exports jit, reg
├── main.py       # @jit / @reg decorators, specialization & call caching
├── parser.py     # Python AST -> Core AST
├── ast.py        # Core AST node definitions
├── infer.py      # Monomorphic type inference
├── codegen.py    # Core AST -> LLVM IR
├── ll_types.py   # ctypes wrappers, name mangling, argument conversion
├── types.py      # type system (BaseType, VarType, FuncType, ArrayType, ...)
└── utils.py      # unification / substitution utilities
```

## Limitations

This is a research/educational project, not a production JIT. Among others:

- LLVM compilation targets a statically typed subset of Python. Functions on the CPython backend have no LLVM specializations or IR.
- `for` supports `range`, lists, sets, dictionaries, tuples, strings, binary sequences, and multidimensional arrays. A constant zero range step is rejected during compilation.
- Runtime division by zero raises `ZeroDivisionError`; a dynamic zero range step raises `ValueError` through the JIT error-status ABI.
- Functions with a specific return type must return on every control-flow path. Optional, union, and object returns can fall through to `None`.
- Constant integer powers use native arithmetic. Dynamic integer exponents use Python power semantics.
- Registered (`@reg`) functions need supported scalar or string annotations. Callback exceptions are re-raised at the outer Python call site; they do not cross the ctypes ABI.
- LLVM functions still have restrictions on global object values, type annotations, and native multidimensional array iteration.
# Special thanks

Inspired by [numpile](https://dev.stephendiehl.com/numpile/) tutorial and continue to work on this basis.

I am deeply grateful to professor Mr Takeshi Ogasawara gave me many inspirations and appropriate advice.

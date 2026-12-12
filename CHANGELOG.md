# Changelog

All notable changes to Pyjiting are documented in this file.

## 1.0.0

- Use guarded, speed-first native execution for ordinary @jit functions. Automatically run the original function on unsupported inputs and compilation failures, preserve existing wrappers, read live globals and honor Python array builtins.
- Check Int64 operations in scalar kernels. Only pure numeric trials without callbacks or writable inputs can restart on overflow. Keep strict native semantics with fallback=False or the source API.
- Retain explicit fallback warnings with fallback=True and Python arithmetic with mode="python". Context violations and resource limits are never fallback reasons.

## 0.18.0

- Dispose of the owning MCJIT engine and retained modules on context close. Add cache_max_bytes for best-effort eviction of old Pyjiting disk entries.

## 0.17.0

- Provide ordered, bounded parallel_map for independent JIT calls. Prevent a context from closing during active execution or callbacks.

## 0.16.0

- Add precompile(fn, *argument_tuples), a scalar dispatch cache and explain() metrics for compilation, successful execution and vector IR.

## 0.15.0

- Inline simple non-escaping local functions with lexical captures. Keep compiled prefixes before eligible final try/with scopes and run the complete cleanup region in CPython.

## 0.14.0

- Fuse chains of one-dimensional int64 array additions, subtractions and multiplications into one output allocation. Use four-lane LLVM vectors on contiguous inputs and scalar loops for tails, broadcasts and strided views.

## 0.13.0

- Extend guarded, read-only numeric iteration to tuples, sets, frozensets and dictionary keys. Keep indexing by dictionary key on Python objects.
- Use a snapshot and exact element type guards, skipping structural tuple expansion for numeric loops.

## 0.12.0

- Preserve NumPy scalar dtypes across locals, attributes, calls and containers. Support uint64 loads and native modular array sums.
- Track partially initialized locals across conditional and match blocks and raise UnboundLocalError only on an unbound read.

## 0.11.1

- Respect short circuit evaluation, rich comparison results and truth test side effects in both modes.
- Preserve compensated float summation and generator exception boundaries for dynamic sums.

## 0.11.0

- Optionally reuse verified, address-independent MCJIT objects across processes
  using JITContext(cache_dir=...) or PYJITING_CACHE_DIR. Keep memory caching by default.
- Add explain() for backend selection, fallback reasons, Python calls and cache results.
- Avoid repeated boxing of immutable literals, add differential coverage and benchmark
  order processing and numeric workloads with cold and warm timings.

## 0.10.0

- Lower assignment expressions, immediate lambdas, simple imports, explicit raises and single-clause generator
  reductions in native mode. `any` and `all` stop at the first decisive item.
- Compile sequence, mapping and capture case dispatch and guards to LLVM.
  Isolated CPython probes implement Python pattern protocols. Escaping generators,
  class patterns, exception handlers and frame-dependent constructs retain CPython.

## 0.9.0

- Specialize arrays by rank and add signed/unsigned narrow loads and boolean
  masks. Route partial indices, row iteration, narrowing writes and other dtypes
  through NumPy. Support NDArray hints and nested array arguments.
- Preserve NumPy scalar types on direct returns and indexed reads. Native
  reductions retain the all-elements contract, Python mode uses the builtins.

## 0.8.0

- Default to speed-first `mode="native"`. `mode="python"` compiles control flow
  with Python objects, live globals and arbitrary precision arithmetic. Unsupported
  specializations can execute the original function before any user code runs.
- Support common typing annotations, changing local types, implicit None,
  dynamic powers, loop locals, recursion, ordinary helpers and extended math calls.
- Expose mode and fallback options across decorator, source and context APIs.

## 0.7.1

- Preserve the selected operand in mixed numeric returns, branches and short circuits.
- Guard scalar slot specialization and preserve dynamic fields, scalar subclasses
  and references copied from numeric lists. Marshal NumPy booleans explicitly.
- Allow unsupported tuple inputs and defaults to use opt-in fallback before execution.

## 0.7.0

- Specialize user classes by identity, infer annotated scalar fields and support
  constructors, methods, properties, field assignment and augmented assignment.
- Compile `assert` and literal `match` cases with guards, alternatives and
  wildcards to LLVM control flow. Structural matches continue to use CPython.
- Exclude returning branches from subsequent local variable joins. Correct
  recursive type checks and function type substitution in the constraint utilities.
- Invalidate editable installation metadata when the package version changes.

## 0.6.0

- Return NumPy owners safely from LLVM functions, including views and nested
  tuples. Preserve identity and storage sharing across JIT calls.
- Dispatch broadcasting, vector comparisons, matrix multiplication, slices,
  ufuncs and axis reductions to NumPy, with keyword and `out` support.
- Use direct stride multiplication for one-dimensional native reductions.

## 0.5.0

- Specialize read-only homogeneous Python int and float list loops on packed
  buffers. Keep mixed, mutable, aliased and oversized integer inputs boxed.
- Batch numeric comprehension output and small list displays to eliminate
  per-element append calls and temporary bound methods.
- Avoid signature binding on direct positional calls. Add list benchmarks.

## 0.4.0

- Check ndarray metadata after Python calls, preserve assignment evaluation order,
  and keep registered callbacks alive for the lifetime of compiled modules.
- Detect cross-thread compilation cycles and reject links to another context's callbacks.
- Correct floating divmod, power exceptions, mixed numeric comparisons, boolean results,
  and definite assignment in loops. Specialize homogeneous numeric `min` and `max`.
- Count Python fallback calls, respect closed contexts, and resolve late source globals.

## 0.3.0 - 2026-08-16

### Usability

- Added Python signature binding for keyword calls and immutable default arguments.
- Added explicit specialization warmup, per-function statistics, specialization
  inspection and LLVM IR diagnostics.
- Preserved decorated callable types through `ParamSpec` overloads.
- Added structured fallback warnings with configurable once/always/ignore policies,
  while keeping resource and internal runtime failures non-fallbackable.

### Runtime

- Added isolated `JITContext` engines with close semantics and specialization/module
  budgets.
- Added deterministic compilation-failure caching and observable string runtime
  callback counters.
- Added compile-wait, registered-callback and lightweight failure-detail statistics.
- Made context resource budgets atomic across in-flight compilations and released
  context-owned registered callbacks on close.
- Lowered Unicode string comparisons to native UTF-32 lexicographic loops.
- Added multidimensional whole-array `sum`, `any` and `all` over arbitrary NumPy
  strides.

### Quality

- Added repeatable cold/warm benchmarks with JSON output and NumPy comparisons.
- Added scalar break-even reporting and separate native/runtime string benchmark cases.
- Added Hypothesis differential tests, branch coverage configuration and CI artifacts.
- Added a tag-driven PyPI Trusted Publishing workflow and single-source package version.
- Documented and tested caller-owned ndarray output, in-place, and aliasing behavior.

## 0.2.0 - 2026-08-15

### Safety

- Changed the ndarray ABI to preserve byte strides, alignment-safe loads/stores,
  item size and NumPy flags.
- Added native writeability guards so read-only arrays cannot be mutated.
- Rejected ndarray return values instead of exposing internal ctypes pointers.
- Added checked propagation for Python callback, string runtime and allocation
  failures.

### Correctness

- Isolated every `@jit` decoration as its own compilation unit, fixing closure
  and hot-reload cache collisions.
- Bound `@reg` callbacks by registration identity instead of short name.
- Added numeric branch type joins, `None`/Void returns and constant-true loop
  return analysis.
- Rejected mutual recursion before unsafe MCJIT symbol finalization.

### Runtime

- Added per-function specialization limits, `runtime_stats()` and
  `clear_cache()`.
- Split per-specialization compilation coordination from the MCJIT engine lock.
- Lowered string indexing and iteration directly over the UTF-32 descriptor.
- Added `jit.from_source()` / `jit_from_source()` and optional Python fallback.

### Quality

- Added cross-platform GitHub Actions for Python 3.12 and 3.13.
- Added safety, cache, callback, frontend, runtime and differential regressions.
- Expanded package metadata and synchronized legacy requirements.

## 0.1.0

- Initial research release with scalar, string, tuple and ndarray specialization.

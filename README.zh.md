**Languages:** [English](README.md) · [简体中文](README.zh.md) · [日本語](README.ja.md)

# Pyjiting

普通 Python 函数直接加 `@jit` 即可。默认使用速度优先的 `mode="native"`，无法取得源码、编译失败或参数不支持时自动执行原函数。全局标量和闭包变量读取当前值，数组上的内置 `sum`、`any` 和 `all` 保留 Python 语义。通过 `explain(fn)` 查看实际后端、原因、Python 操作和耗时。

需要全程保持 Python 对象运算或任意精度整数时，用 `@jit(mode="python")`。默认装饰器检查有符号 64 位标量运算，纯数值计算发生溢出时可用 Python 重新求值。已执行回调或写入的函数不会重跑。无法安全重算时可能抛出 `OverflowError`。NumPy 原生运算仍有定宽和标量类型提升的限制。

**从 0.x 迁移**。`@jit(fallback=False)` 保留严格原生行为，包括冻结常量、整数回绕和数组全量归约。`fallback=True` 保留这些原生语义并允许带警告的回退。源码字符串和 `jit_from_source` 默认仍使用严格模式。

`precompile(fn, (1,), (1.0,))` 批量预编译参数签名。`parallel_map(fn, inputs, workers=4)` 并行处理独立输入，按输入顺序返回结果，副作用可能交错。`JITContext(cache_dir=path, cache_max_bytes=100_000_000)` 在写入时控制磁盘用量，关闭后释放代码内存。`explain(fn)['average_execution_ns']` 统计已编译调用成功执行的平均耗时，包含参数转换，不含编译和分发查询。`vectorized` 表示优化后的 IR 包含向量类型，实际加速需通过基准测试确认。

Pyjiting 是一个实验性的 Python JIT 编译器，也是我的本科毕业论文成果。本项目旨在基于 LLVM 后端（通过 [llvmlite](https://llvmlite.readthedocs.io/)），实现一个轻量、小巧的通用 Python JIT 编译器。

```python
from pyjiting import jit

@jit
def fib(x):
    if x < 3:
        return 1
    return fib(x-1) + fib(x-2)

print(fib(40))  # 比 CPython 快约 40 倍

```

## 工作原理

Pyjiting 在函数首次被调用时将其 JIT 编译为原生机器码。被 `@jit` 装饰的函数会经过以下流水线：

```
 Python 源码
      │  ast.parse + ASTVisitor (pyjiting/parser.py)
      ▼
 Core AST (pyjiting/ast.py)
      │  运行时参数类型 (pyjiting/main.py)
      ▼
 单态类型推断 (pyjiting/infer.py)
      │
      ▼
 特化后的 AST ──► LLVM IR 代码生成 (pyjiting/codegen.py)
                          │
                          ▼
              LLVM 优化（O3 + 循环向量化，新版 Pass Manager）
                          │
                          ▼
              MCJIT 编译 ──► ctypes 回调 (pyjiting/ll_types.py)

```

1. **解析（Parsing）** —— 函数源码被解析并精简为自定义的 Core AST（`pyjiting/parser.py`）。
2. **类型推导（Type Inference）** 根据实参类型和注解推断每个特化版本。
3. **特化（Specialization）** 按函数及参数签名缓存编译结果。
4. **代码生成（Codegen）** —— 针对该签名生成 LLVM IR，并通过 LLVM 优化器与 MCJIT 引擎编译为机器码。
5. **缓存（Caching）** —— 每种特化签名仅编译一次，并基于修饰名（Mangled Name）进行缓存；后续相同类型的调用会直接派发至已编译的原生代码执行。

## 支持的语言子集

| 领域 | 支持的行为 | 回归测试覆盖 |
| --- | --- | --- |
| 特化 | 针对标量/数组/字符串签名生成独立原生代码、确定性命名、并发编译隔离与原生 JIT 函数互调 | `tests/test_specialization.py`、`tests/test_extensions.py` |
| 标量 | `bool`、`int32`、`int64`、`float32`、`float64`；确定性的类型提升与定宽整数回绕（Wrap-around） | `tests/test_infer.py`、`tests/test_arith.py` |
| 算术 | `+ - * / // % **`、一元 `-`、符合 Python 规范的 floor/mod 符号语义、常量整数幂、适配 NaN 的标量真值判定 | `tests/test_arith.py` |
| 控制流 | `if`、`while`、`for in range(...)`、多维数组/字符串迭代、`break`、`continue`、循环 `else` | `tests/test_control_flow.py`、`tests/test_extensions.py` |
| 字符串 | Unicode 值、比较/成员判断、完整切片、拼接/重复、大小写/去空白/替换、字符谓词、搜索及 `ord`/`chr` | `tests/test_string.py`、`tests/test_string_phase2.py` |
| 元组 | 固定与可变长度、动态索引、切片、拼接、重复、迭代、比较和解包 | `tests/test_tuple_phase4.py`、`tests/test_builtin_types.py` |
| 其他内建类型 | `complex`、`bytes`、`bytearray`、`memoryview`、`range`、`slice`、`None` 及可选类型注解 | `tests/test_builtin_types.py` |
| 列表 | 混合及嵌套元素、字面量、推导式、`list()`、索引与切片读写删除、迭代、标准方法及参数与返回值的对象身份 | `tests/test_list.py` |
| 集合 | `set` 和 `frozenset`、字面量与推导式、迭代、集合运算、比较及标准方法 | `tests/test_set.py` |
| 字典 | 支持 `**` 展开的字面量、推导式、`dict()`、键访问和更新、实时视图、合并运算和标准方法 | `tests/test_dict.py` |
| 数组 | 十一种原生 dtype；安全索引、多维 Strided 读写、按行迭代及多维全量 `sum`/`any`/`all` 标量归约 | `tests/test_array.py`、`tests/test_extensions.py`、`tests/test_numeric_phase3.py` |
| Python 语法 | f-string、关键字和可变参数调用，以及通过 CPython 执行的生成器、异常处理、上下文管理、类模式、异步函数和闭包 | `tests/test_python_syntax.py` |
| 内建函数 | 通过 Python 运行时支持 `round`、`pow`、`min`/`max`、`sorted`、`map`、`filter`、`zip` 等，并保留原生数值和字符串内建操作 | `tests/test_python_builtins.py`、`tests/test_numeric_phase3.py` |
| 常量 | 在应用 `@jit(fallback=False)` 时捕获不可变的标量/字符串全局及闭包值 | `tests/test_numeric_phase3.py` |
| 注解与回调 | 标量/字符串注解、`np.ndarray` dtype 惰性特化、带注解的 `@reg` 回调 | `tests/test_parser.py`、`tests/test_reg_callback.py`、`tests/test_extensions.py` |
| 验证机制 | 解析器源码位置映射、推导规则校验、LLVM 生成模块合法性验证 | `tests/test_parser.py`、`tests/test_codegen.py` |

### Python 类型与容器

只读循环中的普通同类型 `int` 或 `float` 列表可打包为连续缓冲区，分别按 Int64 和 Double 运算。严格模式的整数运算按定宽回绕。每次调用都检查并复制输入，适合计算量较大的循环。简单的数值列表推导式可一次性生成 Python 列表。空列表、混合元素、别名和可变操作保留对象路径。

列表支持混合类型、嵌套列表和 `None` 元素，也支持负下标、切片、元素和切片的赋值与删除、星号及嵌套解包、迭代、成员判断、比较、拼接、重复及所有标准列表方法，包括 `sort(key=..., reverse=...)`。列表作为实参或返回值时保留对象身份。同一个列表的别名能看到原地修改，切片和 `copy()` 都是浅拷贝。`list[T]` 注解只声明是列表，运行时不检查每个元素的类型。函数的控制流由 LLVM 编译，列表操作由 Python 运行时执行。

集合和字典支持构造、推导式、迭代、运算及标准方法。字典保留插入顺序和实时视图，原地更新对调用方可见。

JIT 可接收和返回 `complex`、`bytes`、`bytearray`、`memoryview`、`range`、`slice` 和 `None`。复数运算、二进制序列方法、缓冲区视图和范围与切片操作沿用 Python 语义。可变缓冲区及视图保留对象身份，通过可写视图修改会反映到原缓冲区。`split()`、`encode()`、`format()` 等没有原生实现的字符串方法由 Python 执行。

`int | None`、`Optional[int]` 和 `object` 等注解在运行时使用 Python 对象，联合类型注解不逐一验证成员类型。布尔返回值（包括固定元组里的布尔值）保留 `bool` 类型。严格原生模式的 `int` 使用有符号 64 位整数，运算溢出会回绕。显式标注 `object` 的参数使用 Python 算术。原生读取支持 bool、int8/16/32/64、uint8/16/32/64 和 float32/64。其他 dtype、部分索引、行视图和窄整数写入由 NumPy 处理。Python 模式保留内建归约函数语义。返回数组或包含数组的元组时保留 Python 数组对象。

### 数值与数组语义

在严格原生模式下，Pyjiting 采用定宽的 Int32/Int64，而非 Python 原生的任意精度大整数。标量混合运算遵循确定性的类型提升规则：`int32` 按需提升为 `int64`；`float32` 与 `int64` 或 `float64` 混合时提升为 `float64`；`/` 除法始终返回浮点数。赋值操作仅允许安全的类型拓宽，将 Python `int` 写入 int32 数组时由 NumPy 检查范围。

在严格原生模式下，整数运算严格遵循二进制补码的定宽语义。特别地，最小有符号负数除以 `-1` 时不会自动提升精度，而是直接发生溢出并保留为最小有符号负数。

数组描述符保存 `data`、`ndim`、`shape`、以字节表示的 `strides`、`itemsize`、NumPy flags 和原数组的引用。`list(array)` 保留 NumPy 的迭代行为，`[array]` 保留数组的对象身份。元素和 shape 索引支持负数并进行边界检查，支持转置、切片、负 stride、字节 stride 以及未对齐 view；读写使用对齐安全的访问。向只读数组实际写入会抛出 `ValueError("assignment destination is read-only")`；越界抛出 `IndexError`，部分索引返回 NumPy 视图。数组创建、切片、广播、矩阵乘法和 ufunc 由 NumPy 批量执行，视图保留共享存储。示例见 `examples/example_numpy_pipeline.py`。
在严格原生模式下，任意维度 Strided 数组支持原生全量 `sum`、`any` 和 `all`；int32/float32 求和提升为 int64/float64，空数组身份值与 Python 一致。通过 `np.sum(x, axis=...)` 或 `x.sum(axis=...)` 等调用 NumPy 按轴归约，支持负轴和 `keepdims`。

不可变的数值/字符串全局与闭包值会在应用 `@jit(fallback=False)` 时冻结为 Core 字面量。原生 `math` 支持 `sin`、`cos`、`sqrt`、`exp`、`log`、`log2`、`log10`、浮点分类及常量；domain/range 异常沿 JIT 错误 ABI 传播。

字符串采用带长度的 UTF-32 ABI，可正确处理 Unicode 码点和内嵌 NUL。临时值与返回值由单次调用 arena 管理。切片支持省略、正数、负数和动态非零步长；成员判断、Unicode 大小写转换、去空白、替换、字符谓词及 `ord`/`chr` 在静态子集内遵循 Python 语义。

固定元组继续按元素类型特化，通过形状专属结构传递，并可保留对原始 Python 元组的引用。`tuple` 和 `tuple[T, ...]` 注解使用 Python 元组。元组支持动态索引、切片、迭代、星号解包、比较和序列运算。

每个特化版本均使用由 Python 函数本体（Identity）及其类型签名派生出的独立 LLVM 符号。因此，即使存在同名的不同函数，也不会发生错误的本地缓存共享。

`@jit` 和 `jit_from_source` 都支持仅限位置形参、仅限关键字形参、受支持类型的默认值、`*args` 和 `**kwargs`。可变默认值会跨调用保留对象身份。编译后的函数也可以传入关键字实参和展开实参。源码入口只求值一次默认参数，并通过传入的 `namespace` 字典查找全局名称，包括函数创建后加入的绑定。

f-string 可以在 LLVM 函数里使用，转换和嵌套格式说明遵循 Python 的格式化协议。`round`、`pow`、`bin`、`oct`、`hex`、`ascii`、`callable`、`getattr`、`hasattr`、`map`、`filter`、`print` 等走 Python 对象运行时。`min` 和 `max` 支持 `key` 与 `default`，`sorted` 支持 `key` 与 `reverse`，`zip` 支持 `strict`。

普通类和 dataclass 实例可作为参数和返回值。对于已检查的 slots 字段，编译器依据 `int`、`float`、`bool`、`str` 注解推断后续运算。属性访问、修改、方法和描述符仍由 Python 处理。`assert` 和字面量 `match` 分支使用 LLVM 控制流，支持守卫、`|` 和 `_`。类模式由 CPython 执行。示例见 `examples/example_records.py`。

原生模式支持常见的海象运算符、立即调用的 lambda、简单导入和单层 `sum`、`any`、`all` 生成器归约。部分字典和对象字段归约会合并成一次 Python 调用。序列和映射模式的分支由 LLVM 执行，解包交给 Python。返回生成器、类模式、异常处理、`with`、异步、嵌套定义和 `locals()` 这类依赖调用帧的操作仍由 CPython 执行。

### 编译诊断与持久缓存

`explain(fn)` 无需执行函数即可查看模式、后端、原因、Python 操作和特化信息。`pending` 表示尚未特化。`python_operations` 列出编译时生成的调用，也包括本次可能未执行的分支。

默认启用内存缓存。若需要跨进程复用，可在导入前设置 `PYJITING_CACHE_DIR`，或使用 `JITContext(cache_dir=...)` 指定自己控制的私有目录。目录内存放可执行机器码。缓存键包括生成的 IR、版本、LLVM 目标和 CPU 特性。命中后仍会解析和校验 IR，跳过优化及目标代码生成。含进程地址或跨 JIT 模块链接的代码仅在内存中复用。`clear_cache()` 清理内存缓存，空闲时可以删除 `.pjobj` 文件来释放磁盘空间。

```python
from pathlib import Path
from pyjiting import JITContext, explain

with JITContext(cache_dir=Path.home() / '.cache' / 'pyjiting') as ctx:
    total = ctx.from_source('def total(n): return sum(i*i for i in range(n))')
    print(total(1000))
    print(explain(total)['signatures'][0]['disk_cache'])
```

LLVM 函数可用 `compiled.specialize(*args, **kwargs)` 只编译而不执行，通过 `runtime_stats(compiled)` 和 `inspect_specializations(compiled)` 查看指标，并用 `get_llvm_ir(compiled, *args, **kwargs)` 查看 IR。统计包含编译等待、每个签名的编译次数、失败详情、字符串运行时调用和注册回调调用。`JITContext` 提供独立引擎、模块和特化预算、显式关闭语义，以及对其注册回调的清理。

启用 `fallback=True` 时，前端、类型推断或 codegen 不支持的路径会执行原 Python 函数。`FallbackWarning` 提供 `function`、`reason` 和 `error_type` 字段；`fallback_warning` 可设为默认的 `"once"`、`"always"` 或 `"ignore"`。函数特化上限、context 资源上限、已关闭 runtime 和 LLVM 内部错误绝不会回退。字符串索引和比较使用原生 UTF-32 路径；`upper()`、`lower()` 等复杂 Unicode 转换仍进入 Python 字符串 runtime，并可通过 `runtime_stats()['string_callbacks']` 观察。

需要复用输出缓冲区时可由调用者传入 output，参见 `examples/example_array_output.py`。shape/dtype 必须兼容且 output 必须可写；独立输出、精确 in-place 和共享 base 的不重叠 view 受支持。部分重叠输入/输出 view 不在契约内，因为顺序写入可能改变后续读取。

## 环境要求

* Python >= 3.12
* [uv](https://docs.astral.sh/uv/)
* llvmlite >= 0.49.0
* numpy >= 2.5.2

项目依赖已在 `pyproject.toml` 中声明并通过 `uv.lock` 锁定。推荐使用 `uv` 管理虚拟环境并执行项目指令（开发工作流无需使用 `requirements.txt`）。

## 基于 uv 的开发流程

```bash
uv sync --extra dev
uv run coverage run -m pytest -q
uv run coverage report
uv run pyright

```

`uv sync` 会根据锁定的依赖自动创建或更新本地 `.venv`。项目将以可编辑模式（Editable Mode）安装至该环境中，可以直接使用 `uv run` 运行示例脚本。

构建发布产物：

```bash
uv build

```

源码包（sdist）与 wheel 文件将输出至 `dist/` 目录。

## 使用指南

### 基础 JIT 编译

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

is_prime(169941229)   # 返回 1（针对 int 特化编译）

```

### 动态类型支持（多态调用）

同一个函数会根据不同的实参类型组合自动生成各自的特化版本。仅在遇到未出现过的类型组合时触发一次编译，之后直接读取缓存运行：

```python
@jit
def test(a, b):
    return a + b

print(test(114, 514))    # 628   (int64 特化)
print(test(11.4, 51.4))  # 62.8  (double/float64 特化)

```

### `@jit` 与 `@reg` 装饰器

* **`@jit`**：将函数标记为 JIT 编译目标。源码在函数定义时完成 AST 解析，并在首次调用时根据参数类型签名完成特化并编译为原生代码。适用于计算密集、循环或递归繁重的高频逻辑。
* **`@reg`**：将普通 Python 函数注册为可供 JIT 代码调用的回调函数（Callback）。该函数本身不会被 Pyjiting 编译，而是在原生执行期间跨越 ctypes 边界回调原 Python 函数。适用于日志记录、结果打印或与现有纯 Python 库集成。注册函数必须提供完整的标量或字符串类型注解（`int`、`float`、`bool`、`str`、`np.int32`、`np.int64`、`np.float32`、`np.float64`）；同名回调会按具体 callable 隔离。回调异常会由 dispatch frame 捕获并在最外层 Python 调用点重新抛出，原生用户逻辑不会使用占位返回值继续执行。

| 装饰器 | 作用 | 运行方式 | 适用场景 |
| --- | --- | --- | --- |
| `@jit` | 编译为原生机器码 | LLVM 生成的本地二进制代码 | 数值计算内核、核心循环、递归 |
| `@reg` | 注册供 JIT 调用的 Callable | 跨 ctypes 边界执行原 Python 实现 | 日志打印、终端展示、纯 Python 库调用 |

### 在 JIT 函数中调用 Python 回调

只要使用 `@reg` 注册并为参数及返回值提供完整的标量类型注解，即可从 JIT 编译的原生代码中无缝调用 Python 函数：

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

### 运行示例代码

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

## 性能测试

运行 `uv run benchmarks/benchmark.py --repeat 20` 可执行多轮冷启动、热调用、CPython 与 NumPy 对照测试；添加 `--json result.json` 可保存原始样本和环境元数据。脚本会校验每次结果并报告中位数、最小值和标准差。冷调用包含特化与 LLVM 编译，热调用使用已有原生特化。

测试代码位于 `examples/` 目录下。

```
测试环境：
CPU: 13th Gen Intel(R) Core(TM) i5-13600K @ 5.4GHz
内存: 64GB
操作系统: Windows 11 64-bit (10.0.26200)
Python 3.12.11 64-bit
LLVMLite 0.49.0
NumPy 2.5.2

```

| 基准测试 | JIT 耗时 | CPython 耗时 | 加速比 |
| --- | --- | --- | --- |
| `fib(40)` | 126.2 ms | 5056.4 ms | ~40.1x |
| `find_primes(100000)` | 909.4 ms | 11984.9 ms | ~13.2x |
| `is_prime(169941229)` | 340.5 ms | 4462.4 ms | ~13.1x |
| `loop(100000000)` | ~0 ms | 1871.1 ms | ∞（※见下方注记） |
| `test_while(100000000)` | ~0 ms | 1669.1 ms | ∞（※见下方注记） |

基准测试原始输出：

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

> **※注记**：简单的 `loop` / `while` 基准仅对计数器进行单纯累加，LLVM 在 `-O3` 优化下会通过常量折叠等将循环体完全消除（因此呈现为 "Infinite" 极限加速）。其余基准测试均执行了实质性的有效计算。

## 项目结构

```
pyjiting/
├── __init__.py   # 导出 jit、reg 接口
├── main.py       # @jit / @reg 装饰器、特化派发与调用缓存
├── parser.py     # Python AST -> Core AST 转换
├── ast.py        # Core AST 节点定义
├── infer.py      # 单态类型推断
├── codegen.py    # Core AST -> LLVM IR 代码生成
├── ll_types.py   # ctypes 封装、符号修饰（Name Mangling）、参数封送
├── types.py      # 类型系统（BaseType、VarType、FuncType、ArrayType 等）
└── utils.py      # 合一（Unification）及类型替换等实用工具

```

## 局限性与已知约束

本项目主要用于学术研究与教学探索，并非面向生产环境的成熟 JIT 编译器。目前存在的限制如下：

* LLVM 编译覆盖静态类型化的 Python 子集。通过 CPython 执行的函数没有 LLVM 特化或 IR。
* `for` 支持 `range`、列表、集合、字典、元组、字符串、二进制序列和多维数组。编译期可确定的零步长会报错。
* 运行时除以零将抛出 `ZeroDivisionError`；动态步长为 `0` 的 `range` 将通过 JIT 错误 ABI 抛出 `ValueError`。
* 具有具体返回类型的函数必须在所有控制流分支上返回值。可选、联合及对象返回类型允许隐式返回 `None`。
* 常量整数幂使用原生运算，动态整数指数使用 Python 幂运算。
* 使用 `@reg` 注册的回调函数必须提供完整的标量或字符串类型注解。回调异常会在最外层 Python 调用点重新抛出，而不会跨越 ctypes ABI。
* LLVM 函数仍对全局对象值、类型注解、多维数组原生迭代有限制。

# 特别致谢

本项目受 [numpile](https://dev.stephendiehl.com/numpile/) 教程启发，并在此基础上继续完成。

衷心感谢小笠原武史教授（Prof. Takeshi Ogasawara）给予我的诸多启发与悉心指导。

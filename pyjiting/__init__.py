__version__ = "0.10.0"

from .main import (JITContext, clear_cache, get_llvm_ir, inspect_specializations, jit,
                   jit_from_source, reg, runtime_stats)

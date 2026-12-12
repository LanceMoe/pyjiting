__version__ = "0.17.0"

from .main import (JITContext, clear_cache, explain, get_llvm_ir, inspect_specializations, jit,
                   jit_from_source, precompile, reg, runtime_stats)
from .parallel import parallel_map

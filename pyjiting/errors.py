class CompileError(Exception):
    """Raised when source is outside pyjiting's supported Python subset."""

    def __init__(self, message, node=None):
        if node is not None and hasattr(node, "lineno"):
            message = f"line {node.lineno}:{getattr(node, 'col_offset', 0)}: {message}"
        super().__init__(message)


class InferError(CompileError):
    """Raised when a program cannot be assigned a valid static type."""


class ContextMismatchError(InferError):
    """A native call cannot cross context lifetimes."""


class InfiniteType(InferError):
    """Raised when unification would construct an infinite type."""


class CodegenError(CompileError):
    """Raised when a typed program cannot be lowered to LLVM IR."""


class SpecializationLimitError(CompileError):
    """Raised when one decorated function exceeds its configured specialization limit."""


class RuntimeClosedError(RuntimeError):
    """Raised when a closed JIT runtime is used."""


class RuntimeResourceError(RuntimeError):
    """Raised when a JIT runtime resource budget is exhausted."""


class FallbackWarning(RuntimeWarning):
    """Reports a deliberate fallback to the original Python function."""

    def __init__(self, function, reason, error):
        self.function = function
        self.reason = reason
        self.error_type = type(error).__name__
        super().__init__(f'pyjiting fallback for {function} ({reason}): {error}')

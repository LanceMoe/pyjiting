"""Opt-in persistent MCJIT objects for modules independent of process addresses."""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import llvmlite
import llvmlite.binding as llvm

from . import __version__


class DiskCache:
    """An engine uses these callbacks under its engine lock, once per module."""

    def __init__(self, directory, engine):
        self.root = Path(directory).expanduser().absolute()
        self.platform = repr((__version__, sys.implementation.cache_tag, llvmlite.__version__,
                              llvm.llvm_version_info, llvm.get_default_triple(), llvm.get_host_cpu_name(),
                              llvm.get_host_cpu_features().flatten(), 'O3-loop-vectorize')).encode()
        engine.set_object_cache(self._notify, self._load)

    @staticmethod
    def _notify(module, data):
        if getattr(module, 'cache_path', None) is not None:
            module.compiled_object = data

    @staticmethod
    def _load(module):
        data = getattr(module, 'cached_object', None)
        if data is not None:
            module.cache_hit = True
        return data

    def lookup(self, source, module):
        # A pointer to a callback, a literal or Python state is process-local.
        # Direct links to another JIT module also have engine-local lifetimes.
        if ('inttoptr' in source or getattr(module, 'python_roots', ())
                or any(fn.is_declaration and not fn.name.startswith('llvm.') for fn in module.functions)):
            return None, None, None
        path = self.root / (hashlib.sha256(self.platform + source.encode()).hexdigest() + '.pjobj')
        try:
            record = path.read_bytes()
            payload = record[32:]
            if hashlib.sha256(path.stem.encode() + payload).digest() != record[:32]:
                return path, None, None
            length = int.from_bytes(payload[:8], 'big')
            if 0 < length < len(payload) - 8:
                return path, payload[8:8+length].decode(), payload[8+length:]
        except (OSError, UnicodeError):
            pass
        return path, None, None

    @staticmethod
    def store(path, optimized, data):
        # Concurrent processes may produce the same entry. Publish a complete
        # record atomically, and keep a read-only cache usable for compilation.
        text = optimized.encode()
        payload = len(text).to_bytes(8, 'big') + text + data
        digest = hashlib.sha256(path.stem.encode() + payload).digest()
        temporary = None
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                temporary = file.name
                file.write(digest + payload)
            os.replace(temporary, path)
            return True
        except OSError:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            return False

import os
import subprocess
import sys

import pytest

from pyjiting import JITContext, explain, jit_from_source
from pyjiting.errors import InferError


def test_cross_process_cache_handles_invalidations_and_corruption(tmp_path):
    program = '''
import sys
from pyjiting import jit_from_source, explain, get_llvm_ir
if len(sys.argv) > 2:
    jit_from_source('def unrelated(x): return x*x')
f = jit_from_source('def query(x): return x * 2 + ' + sys.argv[1])
assert f(5) == 10 + int(sys.argv[1])
assert 'define' in get_llvm_ir(f, 5, optimized=True)
print(explain(f)['signatures'][0]['disk_cache'])
'''

    def run(*args):
        return subprocess.check_output([sys.executable, '-c', program, *args], text=True,
                                       env=dict(os.environ, PYJITING_CACHE_DIR=str(tmp_path))).strip()

    assert run('7') == 'miss'
    assert run('7', 'reordered') == 'hit'
    entry, = tmp_path.glob('*.pjobj')
    assert run('8') == 'miss'
    entry.write_bytes(b'truncated')
    assert run('7') == 'miss'
    assert run('7') == 'hit'


def test_skip_process_local_handles_and_explain_callbacks(tmp_path):
    with JITContext(cache_dir=tmp_path) as ctx:
        lookup = ctx.from_source("def f(row): return row['price']")
        assert explain(lookup)['backend'] == 'pending'
        assert lookup({'price': 9}) == 9
        info = explain(lookup)
        assert 'getitem' in info['python_operations']
        assert 'box_str' not in info['python_operations']
        assert info['signatures'][0]['disk_cache'] == 'process-local'
        assert not list(tmp_path.glob('*.pjobj'))


def test_explain_reports_cpython_selection_and_failure_reasons():
    handler = jit_from_source('def f(x):\n    try: return x\n    finally: pass')
    assert 'Try' in explain(handler)['reasons']
    fn = jit_from_source('def f(x): return missing_helper(x)')
    with pytest.raises(InferError):
        fn(5)
    assert 'missing_helper' in explain(fn)['reasons'][0]
    dynamic = jit_from_source('def f(x: Unknown): return x', fallback=True, fallback_warning='ignore')
    assert dynamic(3) == 3
    assert 'unsupported annotation' in str(explain(dynamic)['reasons'])


def test_cache_budget_evicts_owned_files_only_and_close_releases_engine(tmp_path):
    unrelated = tmp_path / 'my.pjobj'
    unrelated.write_text('not a cache entry')
    with JITContext(cache_dir=tmp_path) as ctx:
        assert ctx.from_source('def f(x): return x + 1')(3) == 4
        size = next(p for p in tmp_path.glob('*.pjobj') if p != unrelated).stat().st_size
    assert ctx.stats()['retained_modules'] == 0
    assert ctx._state.engine.closed
    ctx.close()
    with JITContext(cache_dir=tmp_path, cache_max_bytes=size + size // 2) as ctx:
        for i in range(2, 6):
            assert ctx.from_source(f'def f(x): return x + {i}')(3) == 3+i
        assert ctx.stats()['retained_modules'] == 4
    assert len(list(tmp_path.glob('*.pjobj'))) == 2
    assert unrelated.read_text() == 'not a cache entry'

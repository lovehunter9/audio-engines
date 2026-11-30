"""Apply the pinned vLLM 0.14 weight-pool context fix to Youdao's ASR only."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
import urllib.request

URL = 'https://raw.githubusercontent.com/vllm-project/vllm/v0.14.0/vllm/v1/worker/gpu_worker.py'
ORIGINAL_SHA = 'eb33b5f2bd389ac32785772ba596e5aecfaaaec281e3edfd804b993b4b1d7495'
TARGET = 'opt/venvs/youdao-asr/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py'


def patch_source(raw):
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
        raise RuntimeError('Pinned vLLM worker source differs')
    source = raw.decode()
    old = ') and set_current_vllm_config(self.vllm_config):'
    assert source.count(old) == 1
    patched = source.replace(old, '), set_current_vllm_config(self.vllm_config):')
    tree = ast.parse(source)
    changed = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.With) or len(node.items) != 1:
            continue
        expression = node.items[0].context_expr
        if not isinstance(expression, ast.BoolOp) or not isinstance(expression.op, ast.And):
            continue
        if len(expression.values) == 2 and ast.unparse(expression.values[0]).startswith('self._maybe_get_memory_pool_context('):
            node.items = [ast.withitem(context_expr=value, optional_vars=None) for value in expression.values]
            changed += 1
    assert changed == 1
    assert ast.dump(tree, include_attributes=False) == ast.dump(ast.parse(patched), include_attributes=False)
    verify_contexts(patched)
    return patched.encode()


def verify_contexts(source):
    tree = ast.parse(source)
    worker = next(v for v in tree.body if isinstance(v, ast.ClassDef) and v.name == 'Worker')
    function = next(v for v in worker.body if isinstance(v, ast.FunctionDef) and v.name == 'load_model')
    calls = []

    @contextmanager
    def context(name):
        calls.append(name + ':enter')
        try:
            yield
        finally:
            calls.append(name + ':exit')

    def load_model(**kwargs):
        assert kwargs == {'eep_scale_up': False}
        calls.append('load')

    scope = {'os': SimpleNamespace(environ={}), 'set_current_vllm_config': lambda value: context('config')}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<vllm-weight-pool-check>', 'exec'), scope)
    fake = SimpleNamespace(vllm_config=object(), model_runner=SimpleNamespace(load_model=load_model),
                           _maybe_get_memory_pool_context=lambda **kw: context(kw['tag']))
    scope['load_model'](fake)
    assert calls == ['weights:enter', 'config:enter', 'load', 'config:exit', 'weights:exit']
    calls.clear()

    def fail(**kwargs):
        raise RuntimeError('load failed')

    fake.model_runner.load_model = fail
    try:
        scope['load_model'](fake)
    except RuntimeError as error:
        assert str(error) == 'load failed'
    else:
        raise AssertionError('Model-load failure was hidden')
    assert calls == ['weights:enter', 'config:enter', 'config:exit', 'weights:exit']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer', type=Path)
    parser.add_argument('--platform', choices=['linux/amd64', 'linux/arm64'], required=True)
    args = parser.parse_args()
    with urllib.request.urlopen(URL, timeout=30) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise RuntimeError('Official source exceeded its text bound')
    patched = patch_source(raw)
    identity = {'source': URL, 'version': '0.14.0', 'platform': args.platform,
                'original_SHA256': ORIGINAL_SHA, 'patched_SHA256': hashlib.sha256(patched).hexdigest(),
                'target': '/' + TARGET, 'change': 'Enter both weight-pool and configuration contexts',
                'MING_or_other_environment_modified': False}
    if args.layer:
        with tarfile.open(args.layer, 'a') as archive:
            for name, data in [(TARGET, patched), ('app/wrapper/s2st/asr-sleep-patch.json', (json.dumps(identity, indent=2) + '\n').encode())]:
                item = tarfile.TarInfo(name)
                item.size, item.mode, item.uid, item.gid, item.mtime = len(data), 0o644, 0, 0, 0
                archive.addfile(item, io.BytesIO(data))
    print(json.dumps(identity))


if __name__ == '__main__':
    main()

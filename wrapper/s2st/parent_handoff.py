"""Use the image's verified GPU handoff policy in the CUDA API process too."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def activate(family, root=None):
    if family not in ('tencent', 'youdao'):
        raise ValueError('Unknown S2ST family')
    root = Path(root) if root else Path(__file__).parent / 'locked_payload' / family
    name, function = (('gpu_handoff.py', 'child_environment') if family == 'tencent'
                      else ('youdao_gpu_client.py', 'frontend_environment'))
    relative = family + '/' + name
    path = root / relative
    manifest = json.loads((root / 'manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files_sha256'][relative]:
        raise RuntimeError('S2ST parent GPU handoff source identity differs')
    spec = importlib.util.spec_from_file_location('_s2st_parent_gpu_policy', path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    environment = getattr(policy, function)(os.environ)
    if environment != dict(os.environ):
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], environment)

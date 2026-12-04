"Use matching official CUDA13 wheels and one native CUDA library tree."

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

from guard_unused_cuda import ASR, SITE, trim as guard_optional
from trim_optional_asr import probe

WHEELS = {"x86_64": [
    "https://download-r2.pytorch.org/whl/cu130/torch-2.9.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=e70e1b18881e6b3c1ce402d0a989da39f956a3a057526e03c354df23d704ce9b",
    "https://download-r2.pytorch.org/whl/cu130/torchaudio-2.9.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=a6c58d5e846da5a90d50bd425e2c24368747cd04297d95c6dd51d3f7f85fea26",
    "https://download-r2.pytorch.org/whl/cu130/torchvision-0.24.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=6939dd403cc28ab0a46f53e6c86e2e852cf65771c1b0ddd09c44c541a1cdbad9",
    "https://github.com/vllm-project/vllm/releases/download/v0.14.0/vllm-0.14.0%2Bcu130-cp38-abi3-manylinux_2_35_x86_64.whl#sha256=3ba4b04b34e7f924c93f9b4681064b9bb41c8ee353ce071c64cfb4083700cfd7",
], "aarch64": [
    "https://download-r2.pytorch.org/whl/cu130/torch-2.9.1%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=6e7f84cb10c7e7d9f862c318f056d64840544ab4f0bcbf8cf7ed6047fe04051f",
    "https://download-r2.pytorch.org/whl/cu130/torchaudio-2.9.1-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=b3c75f87e325946276c952864dbce2c8fabc88a00d86730c3d5bc0999ebf7789",
    "https://download-r2.pytorch.org/whl/cu130/torchvision-0.24.1-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=89743dcee13e943f58b37c7647aff14b5bb24c11c84826376d457acf97586fec",
    "https://github.com/vllm-project/vllm/releases/download/v0.14.0/vllm-0.14.0%2Bcu130-cp38-abi3-manylinux_2_35_aarch64.whl#sha256=6803b33eb3211f1425ebbcf3cdbfa64350143e739ffef5a4a125b48a82ff98ac",
]}
FRONTEND = Path('/opt/venvs/frontend/lib/python3.12/site-packages')
SLEEP_ASSERTION = '        assert freed_bytes >= 0, "Memory usage increased after sleeping."'
SLEEP_REPLACEMENT = '        if freed_bytes < 0:\n            logger.warning(\n                "Allocator sleep completed; device free-memory delta is %s bytes. "\n                "Shared-device accounting cannot validate this process\'s offload.",\n                freed_bytes,\n            )\n            return'
WORKER_OBSERVER = '\nfrom s2tt_worker_memory import install as _s2tt_observe_allocations\n_s2tt_observe_allocations(Worker)\n'


def pip(*args, timeout=420):
    subprocess.check_call([str(ASR/'bin/python'), '-m', 'pip', *args], timeout=timeout)


def transform():
    wheels = WHEELS[platform.machine()]
    worker=SITE/'vllm/v1/worker/gpu_worker.py'
    frozen_worker=worker.read_text()
    assert frozen_worker.count(SLEEP_REPLACEMENT)==1
    assert frozen_worker.endswith(WORKER_OBSERVER)
    plain_worker=frozen_worker.removesuffix(WORKER_OBSERVER).replace(SLEEP_REPLACEMENT,SLEEP_ASSERTION)
    observer_hash=hashlib.sha256((SITE/'s2tt_worker_memory.py').read_bytes()).hexdigest()
    before, error = probe()
    assert not error, error
    names = [d.metadata.get('Name', '').lower().replace('_', '-')
             for d in importlib.metadata.distributions(path=[str(SITE)])]
    remove = sorted(n for n in names if n in {'torch','torchaudio','torchvision','vllm'}
                    or (n.startswith('nvidia-') and n != 'nvidia-ml-py'))
    pip('uninstall', '-y', *remove, timeout=120)
    pip('install', '--no-deps', '--no-cache-dir', '--only-binary=:all:',
        '--timeout','30','--retries','2', *wheels)
    assert worker.read_text().rstrip()==plain_worker.rstrip(), 'Official CUDA variant changed worker Python code'
    worker.write_text(frozen_worker)
    assert hashlib.sha256((SITE/'s2tt_worker_memory.py').read_bytes()).hexdigest()==observer_hash
    code = """
import hashlib
import importlib.metadata as m,json
from packaging.requirements import Requirement
requirements=[]
for text in m.requires('torch'):
 r=Requirement(text)
 if r.name.startswith('nvidia-') and (r.marker is None or r.marker.evaluate()):
  assert len(list(r.specifier))==1 and next(iter(r.specifier)).operator=='=='
  requirements.append(str(r).split(';')[0].strip())
assert m.version('triton')=='3.5.1'
print(json.dumps(requirements))
"""
    requirements=json.loads(subprocess.check_output([str(ASR/'bin/python'),'-c',code], text=True))
    pip('install', '--no-deps','--no-cache-dir','--only-binary=:all:',
        '--timeout','30','--retries','2',*requirements)
    after, error = probe()
    assert not error, error
    assert after['torch']=='2.9.1+cu130', after
    assert before['model_class']==after['model_class']
    assert before['feature_sha256']==after['feature_sha256'], 'CPU audio feature changed'
    guards = guard_optional(expected_cuda='13.0')
    frontend_names = [d.metadata.get('Name','').lower().replace('_','-')
                      for d in importlib.metadata.distributions(path=[str(FRONTEND)])]
    frontend_remove = sorted(n for n in frontend_names if n.startswith('nvidia-') and n != 'nvidia-ml-py')
    subprocess.check_call(['/opt/venvs/frontend/bin/python','-m','pip','uninstall','-y',*frontend_remove],timeout=120)
    directory=FRONTEND/'nvidia'
    if directory.exists():
        shutil.rmtree(directory)
    directory.symlink_to(os.path.relpath(SITE/'nvidia', FRONTEND), target_is_directory=True)
    for dist in importlib.metadata.distributions(path=[str(SITE)]):
        name=dist.metadata.get('Name','').lower().replace('_','-')
        if name in {'nvidia-cublas','nvidia-cuda-runtime','nvidia-nccl-cu13'}:
            metadata=Path(dist._path)
            shutil.copytree(metadata,FRONTEND/metadata.name,dirs_exist_ok=True)
    after, error=probe()
    assert not error, error
    return {'official_wheels':wheels,'pinned_CUDA_requirements':requirements,
            'before_ASR':before,'after_ASR':after,'optional_guards':guards,
            'frontend_CUDA_tree':'symlink_to_ASR_CUDA13','native_engine_recompiled':False,
            'ASR_base_versions_changed':False,'worker_sleep_and_observation_patches':'byte_identical',
            'worker_sha256':hashlib.sha256(worker.read_bytes()).hexdigest(),'CUDA_variant_changed':'12.8_to_13.0'}

"""Attach allocator observation only to the pinned ASR GPU worker."""
import ast
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
path = root/'vllm/v1/worker/gpu_worker.py'
source = path.read_text()
classes = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)
           and any(isinstance(x, ast.FunctionDef) and x.name == 'sleep' for x in node.body)]
assert len(classes) == 1 and classes[0].name == 'Worker', 'Pinned ASR worker changed'
assert 's2tt_worker_memory' not in source, 'Worker telemetry already installed'
shutil.copyfile(Path(__file__).with_name('worker_memory.py'), root/'s2tt_worker_memory.py')
path.write_text(source+'\nfrom s2tt_worker_memory import install as _s2tt_observe_allocations\n_s2tt_observe_allocations(Worker)\n')
print('Installed owned ASR worker allocator telemetry; no model or GPU initialization')

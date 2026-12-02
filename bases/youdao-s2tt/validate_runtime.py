"""Fail image construction if replacing the wrapper breaks pinned runtime sources."""
import hashlib
import json
from pathlib import Path
import sys
root=Path('/opt/audio-locked')
for name in ['runtime_cuda_libraries.py','official_runtime_source_identity.py','r2t2_ws_capacity.py','r2t2_chunk_model.py','asr_capacity_observer.py','r6_gpu_queue.py','r6_stage_proxy.py','source_bridge.py','early_mt_wake.py','model_ram_cache.py','live_resource_observer.py']:
 assert (root/'youdao'/name).is_file(),name
lock=json.loads((root/'official-runtime-source-files-20261125.json').read_text())
count=0
for repo,value in lock['repositories'].items():
 for name,digest in value['files'].items():
  path=root/'official'/repo/name
  assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest,str(path)
  count+=1
sys.path.insert(0,str(root/'youdao'))
import runtime_cuda_libraries,early_mt_wake,model_ram_cache
print('PASS pinned runtime:',count,'official source files, text helpers import without GPU')

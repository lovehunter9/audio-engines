"Prune optional distributions while retaining the fixed ASR import/feature closure."

import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess

from guard_unused_cuda import ASR, SITE, protect

BASELINE = Path("/baseline-venvs/youdao-asr")
GROUPS = [
    ["flashinfer-python", "nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base",
     "nvidia-cutlass-dsl-libs-core", "nvidia-cutlass-dsl-libs-cu12",
     "nvidia-cutlass-dsl-libs-cu13", "nvidia-cudnn-frontend"],
    ["cupy-cuda12x"], ["ray"], ["av"], ["opencv-python-headless"],
    ["gradio", "gradio-client"],
]


def probe():
    code = """
import hashlib,json,numpy as np,torch
from transformers import WhisperFeatureExtractor
from qwen_asr.inference.qwen3_asr import Qwen3ASRModel
wave=np.sin(np.arange(16000,dtype=np.float32)*0.037)
features=WhisperFeatureExtractor()(wave,sampling_rate=16000,return_tensors='np').input_features
print('ASR_PROBE='+json.dumps({'torch':torch.__version__,
 'model_class':Qwen3ASRModel.__module__+'.'+Qwen3ASRModel.__qualname__,
 'feature_sha256':hashlib.sha256(features.tobytes()).hexdigest()}))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    compat = [str(p) for p in Path("/usr/local").glob("cuda*/compat") if p.is_dir()]
    env["LD_LIBRARY_PATH"] = ":".join([*compat, env.get("LD_LIBRARY_PATH", "")])
    process = subprocess.run([str(ASR / "bin/python"), "-c", code], text=True,
                             capture_output=True, timeout=90, env=env)
    if process.returncode:
        return None, (process.stdout + process.stderr)[-2000:]
    lines = [line for line in process.stdout.splitlines() if line.startswith("ASR_PROBE=")]
    if len(lines) != 1:
        raise RuntimeError("Missing ASR probe result")
    return json.loads(lines[0].split("=", 1)[1]), None


def trim():
    baseline_site = BASELINE / "lib/python3.12/site-packages"
    if not baseline_site.is_dir():
        raise RuntimeError("Read-only original ASR environment is required")
    files = {}
    for dist in importlib.metadata.distributions(path=[str(baseline_site)]):
        name = dist.metadata.get("Name", "").lower().replace("_", "-")
        files[name] = [str(p) for p in dist.files or []]
    before = protect()
    before_probe, error = probe()
    if error:
        raise RuntimeError("Original fixed ASR import probe failed: " + error)
    removed = []
    restored = []
    for group in GROUPS:
        group = [name for name in group if name in files]
        if not group:
            continue
        subprocess.check_call([str(ASR / "bin/python"), "-m", "pip", "uninstall", "-y", *group], timeout=120)
        result, error = probe()
        if not error and result == before_probe:
            removed.extend(group)
            continue
        for name in group:
            for relative in files[name]:
                source = (baseline_site / relative).resolve()
                destination = (SITE / relative).resolve()
                if not source.is_relative_to(BASELINE) or not destination.is_relative_to(ASR):
                    raise RuntimeError(f"Distribution path outside environment: {relative}")
                if source.is_file():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
        result, restore_error = probe()
        if restore_error or result != before_probe:
            raise RuntimeError("Original frozen group failed to restore: " + str(group))
        restored.append({"group": group, "reason": error or "ASR probe changed"})
    assert before == protect(), "Core compute library changed"
    final, error = probe()
    assert not error and final == before_probe
    return {"removed": removed, "retained_after_probe": restored, "ASR_probe": final,
            "core_compute_libraries_changed": False, "package_versions_changed": False}

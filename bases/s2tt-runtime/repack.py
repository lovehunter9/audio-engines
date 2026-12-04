"Repack a frozen runtime without compiling inference code."

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

FRONTEND = Path("/opt/venvs/frontend/lib/python3.12/site-packages")
KEEP_CUDA = {"nvidia-cublas", "nvidia-cuda-runtime", "nvidia-nccl-cu13", "nvidia-ml-py"}
CPU_WHEELS = {
    "x86_64": [
        "https://download-r2.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=4ca4a9394b0c771238a4f73590fdbbc4debad85ed0fa63d026ae1b085da7d6e2",
        "https://download-r2.pytorch.org/whl/cpu/torchaudio-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=2354248848d06a9ae1e7a12165f800f0dda7df60ecac9fca892322b722b922c0",
        "https://files.pythonhosted.org/packages/a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=99e1074c4b2197accd5073052a465361be17b89c093b8ffb6e6bd8f986c52df8",
    ],
    "aarch64": [
        "https://download-r2.pytorch.org/whl/cpu/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=6f307c2c32d764ffc6ff6893b801fad6d4752f3e67966cb8abf1843427c02604",
        "https://download-r2.pytorch.org/whl/cpu/torchaudio-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=b9dd2c6ac144001dc6dac38b564c1de73ac26ef0c195d5037c4a94990b0e2b5a",
        "https://files.pythonhosted.org/packages/4a/8f/1e43fb994513c7c7a9c6965272ef89d963c1bd4080993a6267bf913701d1/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054",
    ],
}


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(family):
    paths = [Path("/opt") / (family + "-native"), Path("/opt/audio-gpu-client")]
    result = {}
    for directory in paths:
        if not directory.is_dir():
            raise RuntimeError(f"Missing precompiled artifact: {directory}")
        for path in sorted(directory.iterdir()):
            if path.is_file():
                result[str(path)] = digest(path)
    allocator = Path("/opt/ggml-allocations.so")
    result[str(allocator)] = digest(allocator)
    return result


def footprint(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def feature_probe(output):
    code = """
import numpy as np, torch
from transformers import WhisperFeatureExtractor
wave=np.sin(np.arange(16000,dtype=np.float32)*0.037)
features=WhisperFeatureExtractor()(wave,sampling_rate=16000,return_tensors='np').input_features
np.save(OUTPUT,features)
""".replace("OUTPUT", repr(str(output)))
    subprocess.check_call([sys.executable, "-c", code], timeout=60)


def protocol_probe(output):
    code = """
import hashlib,io,json,os,sys,wave
sys.path[:0]=['/app','/opt/youdao-source/T3PO','/app/wrapper/youdao_s2tt/runtime']
os.environ.update(LATENCY_MODE='native',TRANSLATION_BACKEND='auto')
from wrapper.youdao_s2tt.api import build_app
from inference.translation import join_translation_segments
from runtime_cuda_libraries import library_directories
app=build_app()
data={'schema':app.openapi(),'en':join_translation_segments(['Hello',' world','.'],'zh2en'),
      'zh':join_translation_segments(['你好','，','世界','。'],'en2zh'),
      'cuda_directories':library_directories()}
with open(OUTPUT,'w') as handle:
 json.dump(data,handle,sort_keys=True,ensure_ascii=False)
""".replace("OUTPUT", repr(str(output)))
    subprocess.check_call([sys.executable, "-c", code], timeout=60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["tencent", "youdao"], required=True)
    family = parser.parse_args().family
    before = identity(family)
    old_size = footprint(FRONTEND)
    lean = family == "youdao"
    probe = protocol_probe if lean else feature_probe
    suffix = ".json" if lean else ".npy"
    before_path = Path("/tmp/s2tt-probe-before" + suffix)
    after_path = Path("/tmp/s2tt-probe-after" + suffix)
    probe(before_path)
    installed = {d.metadata.get("Name", "").lower().replace("_", "-")
                 for d in importlib.metadata.distributions()}
    candidates = {"torch", "torchaudio", "triton", "onnxruntime-gpu",
                  "cuda-bindings", "cuda-pathfinder", "cuda-toolkit"}
    if lean:
        candidates.update({"onnxruntime", "fireredvad", "transformers", "numpy", "scipy",
                           "imageio-ffmpeg", "kaldi-native-fbank", "kaldiio", "einops",
                           "huggingface-hub", "hf-xet", "tokenizers", "safetensors",
                           "sympy", "mpmath", "networkx", "soundfile"})
    remove = sorted(n for n in installed if n in candidates
                    or (n.startswith("nvidia-") and n not in KEEP_CUDA))
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", *remove], timeout=120)
    optional_trim = cuda13 = None
    symbol_rows = []
    if lean:
        from trim_optional_asr import trim
        from unify_cuda13 import transform
        from strip_symbols import trim as strip
        optional_trim = trim()
        cuda13 = transform()
        symbol_rows = strip(Path("/opt/venvs/youdao-asr"))
    else:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
            "--only-binary=:all:", "--retries", "2", "--timeout", "30",
            *CPU_WHEELS[platform.machine()],
        ], timeout=300)
    probe(after_path)
    if lean:
        old_protocol, new_protocol = json.loads(before_path.read_text()), json.loads(after_path.read_text())
        old_protocol.pop("cuda_directories")
        new_protocol.pop("cuda_directories")
        assert old_protocol == new_protocol, "Frontend protocol changed"
        check = run(sys.executable, "-c", """
import fastapi,httpx,uvicorn,websockets,psutil,json,importlib.util
assert all(importlib.util.find_spec(x) is None for x in ['torch','numpy','transformers','onnxruntime'])
print(json.dumps({'fastapi':fastapi.__version__,'uvicorn':uvicorn.__version__,'frontend_ML_runtime':False}))
""")
    else:
        import numpy as np
        np.testing.assert_array_equal(np.load(before_path), np.load(after_path))
        check = run(sys.executable, "-c", """
import torch,torchaudio,onnxruntime,json
from fireredvad import FireRedStreamVad,FireRedStreamVadConfig
assert torch.__version__=='2.13.0+cpu' and torch.version.cuda is None
assert torchaudio.__version__=='2.11.0+cpu'
assert 'CUDAExecutionProvider' not in onnxruntime.get_available_providers()
print(json.dumps({'torch':torch.__version__,'torchaudio':torchaudio.__version__,'onnxruntime':onnxruntime.__version__}))
""")
    native = Path("/opt") / (family + "-native")
    dirs = [native, *FRONTEND.glob("nvidia/*/lib"), *FRONTEND.glob("nvidia/*/lib64")]
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(str(p) for p in dirs))
    closure = run("ldd", str(native / "libggml-cuda.so"), env=env)
    missing = [line.strip() for line in closure.splitlines() if "not found" in line and "libcuda.so.1" not in line]
    if missing:
        raise RuntimeError(f"Missing native runtime dependencies: {missing}")
    assert before == identity(family), "Precompiled artifacts changed"
    for cache in Path("/opt/venvs").rglob("__pycache__"):
        shutil.rmtree(cache)
    result = {
        "family": family, "architecture": platform.machine(),
        "frontend_bytes_before": old_size, "frontend_bytes_after": footprint(FRONTEND),
        "removed_frontend_distributions": remove, "runtime": json.loads(check),
        "frontend_probe": "protocol_byte_equal" if lean else "feature_byte_equal",
        "precompiled_identities": before, "native_dependencies": closure,
        "inference_engine_recompilation": False,
        "optional_ASR_distributions": optional_trim, "unified_CUDA13": cuda13,
        "stripped_symbols": symbol_rows, "allocated_ELF_sections_changed": False,
    }
    Path("/opt/s2tt-runtime.json").write_text(json.dumps(result, indent=2) + "\n")
    before_path.unlink()
    after_path.unlink()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

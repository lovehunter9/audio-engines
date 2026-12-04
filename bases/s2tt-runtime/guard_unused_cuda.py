"Guard optional CUDA operations outside the fixed dense single-GPU ASR path."

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

ASR = Path("/opt/venvs/youdao-asr")
SITE = ASR / "lib/python3.12/site-packages"
PREFIXES = (
    "libcufft.so.", "libcurand.so.", "libcusolver.so.", "libcusolverMg.so.",
    "libcusparse.so.", "libcusparseLt.so.", "libnccl.so.",
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exports(path):
    rows = {}
    text = subprocess.check_output(["readelf", "--dyn-syms", "--wide", str(path)], text=True)
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[3] not in ("FUNC", "IFUNC") or parts[4] not in ("GLOBAL", "WEAK") or parts[6] == "UND":
            continue
        raw = parts[7]
        name = raw.split("@", 1)[0]
        if not name.startswith(("cufft", "curand", "cusolver", "cusparse", "nccl", "pnccl")):
            continue
        if not name.isidentifier():
            raise ValueError(f"Unsupported exported symbol: {raw}")
        version = raw.split("@")[-1] if "@" in raw else None
        if name in rows and rows[name] != version:
            raise ValueError(f"Multiple ABI symbol versions: {name}")
        rows[name] = version
    assert rows, path
    return rows


def query_versions(paths):
    specs = {}
    for path in paths:
        name = path.name
        queries = {}
        for prefix, function in [
            ("libnccl.", "ncclGetVersion"), ("libcufft.", "cufftGetVersion"),
            ("libcurand.", "curandGetVersion"),
        ]:
            if name.startswith(prefix):
                queries[function] = "out"
        for prefix, function in [
            ("libcusolver.so.", "cusolverGetProperty"),
            ("libcusparse.so.", "cusparseGetProperty"),
            ("libcusparseLt.so.", "cusparseLtGetProperty"),
        ]:
            if name.startswith(prefix):
                queries[function] = "property"
        if queries:
            specs[str(path)] = queries
    code = """
import ctypes,json,sys,torch
out={}
for path,specs in json.loads(sys.argv[1]).items():
 lib=ctypes.CDLL(path)
 result={}
 for name,kind in specs.items():
  fn=getattr(lib,name);fn.restype=ctypes.c_int
  fn.argtypes=[ctypes.POINTER(ctypes.c_int)] if kind=='out' else [ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
  values=[]
  for index in ([0] if kind=='out' else range(3)):
   value=ctypes.c_int(-1)
   status=fn(ctypes.byref(value)) if kind=='out' else fn(index,ctypes.byref(value))
   assert status==0,(path,name,index,status)
   values.append(value.value)
  result[name]={'kind':kind,'values':values}
 out[path]=result
print(json.dumps(out))
"""
    output = subprocess.check_output([str(ASR / "bin/python"), "-c", code, json.dumps(specs)], text=True, timeout=90)
    return json.loads(output)


def smoke(expected_cuda="12.8"):
    code = """
import hashlib,json,numpy as np,torch
from transformers import WhisperFeatureExtractor
assert torch.__version__.split('+')[0]=='2.9.1' and torch.version.cuda==EXPECTED_CUDA
wave=np.sin(np.arange(16000,dtype=np.float32)*0.037)
features=WhisperFeatureExtractor()(wave,sampling_rate=16000,return_tensors='np').input_features
print(json.dumps({'torch':torch.__version__,'cpu_audio_feature_sha256':hashlib.sha256(features.tobytes()).hexdigest()}))
""".replace("EXPECTED_CUDA", repr(expected_cuda))
    return json.loads(subprocess.check_output([str(ASR / "bin/python"), "-c", code], text=True, timeout=90))


def protect():
    paths = []
    for folder in ["torch", "vllm", "nvidia/cublas", "nvidia/cudnn",
                   "nvidia/cuda_runtime", "nvidia/cuda_nvrtc"]:
        paths.extend(p for p in (SITE / folder).rglob("*.so*") if p.is_file() and not p.is_symlink())
    paths.extend(p for p in (SITE / "nvidia/cu13").rglob("*.so*")
                 if p.is_file() and not p.is_symlink()
                 and p.name.startswith(("libcublas", "libcudnn", "libcudart", "libnvrtc")))
    return {str(path): sha(path) for path in sorted(set(paths))}


def trim(expected_cuda="12.8"):
    paths = sorted(p for p in (SITE / "nvidia").rglob("*.so*")
                   if p.is_file() and not p.is_symlink()
                   and p.name.startswith(PREFIXES) and p.stat().st_size > 1024 * 1024)
    assert len(paths) >= 7, paths
    before = protect()
    before_smoke = smoke(expected_cuda)
    versions = query_versions(paths)
    results = []
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cuda-guards-") as directory:
        directory = Path(directory)
        for index, path in enumerate(paths):
            symbols = exports(path)
            queries = versions.get(str(path), {})
            code = [
                "#include <stddef.h>", "#include <string.h>", "#include <unistd.h>",
                "static _Noreturn void blocked(const char *api) {",
                'const char prefix[]="Unsupported optional CUDA API in fixed ASR path: ";',
                "write(2,prefix,sizeof(prefix)-1);write(2,api,strlen(api));write(2,\"\\n\",1);_exit(78);}",
            ]
            for name in sorted(symbols):
                if name in queries:
                    info = queries[name]
                    if info["kind"] == "out":
                        code.append(f"int {name}(int *value) {{ if(value)*value={info['values'][0]};return 0; }}")
                    else:
                        values = ",".join(str(x) for x in info["values"])
                        code.append(f"int {name}(int property,int *value) {{static const int v[3]={{{values}}};if(property<0||property>2||!value)return 3;*value=v[property];return 0;}}")
                elif name == "ncclGetErrorString":
                    code.append('const char *ncclGetErrorString(int result) {return result ? "optional collective unavailable" : "no error";}')
                elif name == "ncclGetLastError":
                    code.append('const char *ncclGetLastError(void *comm) {return "optional collective unavailable";}')
                else:
                    code.append(f"__attribute__((noreturn)) void {name}(void) {{ blocked(\"{name}\"); }}")
            source = directory / f"guard-{index}.c"
            source.write_text("\n".join(code) + "\n")
            output = directory / f"guard-{index}.so"
            dynamic = subprocess.check_output(["readelf", "-d", str(path)], text=True)
            match = re.search('\\(SONAME\\).*?\\[(.*?)\\]', dynamic)
            assert match, path
            command = ["cc", "-std=c11", "-O0", "-shared", "-fPIC",
                       "-Wl,-soname," + match.group(1), str(source), "-o", str(output)]
            groups = {}
            for name, version in symbols.items():
                if version:
                    assert re.fullmatch(r"[A-Za-z0-9_.]+", version), version
                    groups.setdefault(version, []).append(name)
            if groups:
                script = directory / f"guard-{index}.map"
                script.write_text("\n".join(version + " { global: " + " ".join(name + ";" for name in names) + " };" for version, names in groups.items()) + "\n")
                command.append("-Wl,--version-script=" + str(script))
            subprocess.check_call(command, timeout=60)
            original_bytes = path.stat().st_size
            original_sha = sha(path)
            output.chmod(path.stat().st_mode & 0o777)
            output.replace(path)
            results.append({"path": str(path), "before_bytes": original_bytes,
                            "after_bytes": path.stat().st_size, "before_sha256": original_sha,
                            "after_sha256": sha(path), "metadata_queries": queries,
                            "unsupported_computation": "abort_with_API_name"})
    after_smoke = smoke(expected_cuda)
    assert before_smoke == after_smoke, "CPU audio feature or ASR Torch identity changed"
    assert before == protect(), "Core Torch/vLLM/dense CUDA libraries changed"
    return {"libraries": results, "guard_build_seconds": time.monotonic() - start,
            "ASR_smoke": after_smoke, "core_compute_library_hashes": before,
            "core_compute_libraries_changed": False,
            "model_or_CUDA_kernel_recompilation": False}

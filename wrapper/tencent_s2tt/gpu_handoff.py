"Select the official handoff client for Tencent CUDA processes."

import hashlib
import json
from pathlib import Path
import re


CLIENT = Path("/opt/audio-gpu-client/libvgpu.so")


def child_environment(
    environment, client=CLIENT, preload_file=Path("/etc/ld.so.preload")
):
    "Preserve the platform allocation and every unrelated preload library."
    result = dict(environment)
    preload = re.split(r"[\s:]+", result.get("LD_PRELOAD", "").strip())
    platform = [p for p in preload if Path(p).name == "libvgpu.so"]
    if preload_file.is_file():
        platform += [
            p for p in preload_file.read_text().split() if Path(p).name == "libvgpu.so"
        ]
    if not platform:
        return result
    data = client.read_bytes()
    identity = json.loads(client.with_name("client.json").read_text())
    if hashlib.sha256(data).hexdigest() != identity["library_SHA256"]:
        raise RuntimeError("Packaged Tencent GPU client identity differs")
    auditor = client.with_name("client-audit.so")
    if hashlib.sha256(auditor.read_bytes()).hexdigest() != identity["audit_SHA256"]:
        raise RuntimeError("Packaged Tencent child-loader adapter identity differs")
    result["LD_PRELOAD"] = ":".join([p for p in preload if p and p not in platform])
    if not preload_file.is_file():
        result["LD_PRELOAD"] = ":".join([str(client), result["LD_PRELOAD"]]).rstrip(":")
    others = [
        p for p in result.get("LD_AUDIT", "").split(":") if p and p != str(auditor)
    ]
    result["LD_AUDIT"] = ":".join([str(auditor), *others])
    result.update(
        OLARES_TS_IDLE_MS="50",
        OLARES_TS_IDLE_RELEASE_MS="50",
        OLARES_TS_SYNC_ON_RELEASE="1",
        OLARES_TS_PREFETCH="0",
    )
    return result

"Attach a GGML-only observer while preserving the existing GPU loader policy."

from pathlib import Path


def observed_environment(environment):
    result = dict(environment)
    probe = Path("/opt/ggml-allocations.so")
    if probe.is_file():
        current = result.get("LD_PRELOAD", "").strip(":")
        result["LD_PRELOAD"] = (current + ":" if current else "") + str(probe)
    return result

"Read GPU statistics without creating a CUDA context."

import os
import json
from pathlib import Path
import time


class Resources:
    def __init__(self):
        self.native_pid = None
        self.native_log = None
        self.cached = {}
        self.cached_at = 0
        self.device_peak = 0
        self.sample_number = 0
        self.cache_reader = None
        self.worker_pids = ()

    def cache_usage(self):
        try:
            return self.cache_reader() if self.cache_reader else {}
        except Exception:
            return {}

    @staticmethod
    def owned_snapshot(path, pid, producer):
        try:
            value = json.loads(path.read_text())
            if value.get("pid") == pid and value.get("producer") == producer:
                keys = (
                    ("gpu_buffer_bytes",)
                    if producer == "ggml_backend_allocator"
                    else ("cumem_mapped_bytes", "torch_reserved_bytes")
                )
                if all(type(value.get(key)) is int and value[key] >= 0 for key in keys):
                    return value
        except (OSError, ValueError):
            pass
        return None

    def sample(self):
        now = time.monotonic()
        if now - self.cached_at < 2:
            return dict(self.cached, **self.cache_usage())
        self.sample_number += 1
        value = {
            "sampled_monotonic": now,
            "sampled_unix_ms": round(time.time() * 1000),
            "sample_number": self.sample_number,
            "device_scope": "driver_visible_device",
            "device_scope_note": "Container driver accounting may be virtualized; not exclusive physical residency",
            "model_buffer_scope": "Owned GGML CUDA buffers; excludes CUDA context and non-GGML workspace; not physical residency",
        }
        if self.native_log:
            native = self.owned_snapshot(
                Path(str(self.native_log) + ".buffers.json"),
                self.native_pid,
                "ggml_backend_allocator",
            )
            if native and native.get("complete"):
                value.update(
                    model_buffer_bytes=native["gpu_buffer_bytes"],
                    native_allocator=native,
                )
            workers = [
                self.owned_snapshot(
                    Path(self.native_log).parent / f"asr.log.worker-{pid}.json",
                    pid,
                    "vllm_worker_allocator",
                )
                for pid in self.worker_pids
            ]
            workers = [item for item in workers if item]
            if workers:
                value["ASR_worker_allocators"] = workers
                value["ASR_cumem_mapped_bytes"] = sum(
                    item["cumem_mapped_bytes"] for item in workers
                )
                value["ASR_torch_reserved_bytes"] = sum(
                    item["torch_reserved_bytes"] for item in workers
                )
                value["ASR_memory_scope"] = (
                    "CuMem and Torch overlap; do not sum. Owned worker allocation, not physical residency."
                )
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                value.update(
                    device_memory_used_bytes=int(memory.used),
                    device_memory_total_bytes=int(memory.total),
                )
                self.device_peak = max(self.device_peak, int(memory.used))
                value["device_peak_used_bytes"] = self.device_peak
                try:
                    value["device_utilization_ratio"] = (
                        pynvml.nvmlDeviceGetUtilizationRates(handle).gpu / 100
                    )
                except pynvml.NVMLError:
                    pass
                try:
                    processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    own = [
                        p.usedGpuMemory
                        for p in processes
                        if p.pid in (os.getpid(), self.native_pid)
                        and isinstance(p.usedGpuMemory, int)
                        and 0 <= p.usedGpuMemory <= memory.total
                    ]
                    if own:
                        value["driver_attributed_process_bytes"] = sum(own)
                except pynvml.NVMLError:
                    pass
            finally:
                pynvml.nvmlShutdown()
        except Exception as error:
            value["device_unavailable"] = type(error).__name__
        self.cached, self.cached_at = value, now
        return dict(value, **self.cache_usage())

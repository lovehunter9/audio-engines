"""Read GPU statistics without creating a CUDA context."""
import os
from pathlib import Path
import re
import time


class Resources:
    def __init__(self):
        self.native_pid = None
        self.native_log = None
        self.cached = {}
        self.cached_at = 0
        self.device_peak = 0
        self.sample_number = 0

    def sample(self):
        now = time.monotonic()
        if now-self.cached_at < 2:
            return self.cached
        self.sample_number += 1
        value = {'sampled_monotonic': now, 'sampled_unix_ms': round(time.time()*1000),
                 'sample_number': self.sample_number, 'device_scope': 'driver_visible_device', 'device_scope_note': 'Container driver accounting may be virtualized; not exclusive physical residency',
                 'model_buffer_scope': 'native_cuda_buffers_excludes_driver_context'}
        if self.native_log and Path(self.native_log).is_file():
            buffers = {}
            for line in Path(self.native_log).read_text(errors='replace').splitlines():
                match = re.search(r'(CUDA\d+)\s+(.+?)\s+buffer size\s*=\s*([\d.]+)\s*MiB', line)
                if match:
                    buffers[match[1]+' '+match[2].strip()] = round(float(match[3])*1024**2)
            if buffers:
                value.update(model_buffer_bytes=sum(buffers.values()), model_buffers=buffers)
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                value.update(device_memory_used_bytes=int(memory.used), device_memory_total_bytes=int(memory.total))
                self.device_peak = max(self.device_peak, int(memory.used))
                value['device_peak_used_bytes'] = self.device_peak
                try:
                    value['device_utilization_ratio'] = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu/100
                except pynvml.NVMLError:
                    pass
                try:
                    processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    own = [p.usedGpuMemory for p in processes if p.pid in (os.getpid(), self.native_pid)
                           and isinstance(p.usedGpuMemory, int) and 0 <= p.usedGpuMemory <= memory.total]
                    if own:
                        value['driver_attributed_process_bytes'] = sum(own)
                except pynvml.NVMLError:
                    pass
            finally:
                pynvml.nvmlShutdown()
        except Exception as error:
            value['device_unavailable'] = type(error).__name__
        self.cached, self.cached_at = value, now
        return value

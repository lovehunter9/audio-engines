"Observe the existing ASR worker's allocators without extra CUDA work."

from functools import wraps
import json
import os
from pathlib import Path
import time


def snapshot(worker):
    import torch
    from vllm.device_allocator.cumem import CuMemAllocator

    allocator = CuMemAllocator.instance
    if allocator is None:
        return None
    by_tag = {}
    for data in list(allocator.pointer_to_data.values()):
        by_tag[data.tag] = by_tag.get(data.tag, 0) + int(data.handle[1])
    unmapped = getattr(worker, "_s2tt_unmapped_tags", set())
    mapped = {tag: size for tag, size in by_tag.items() if tag not in unmapped}
    return {
        "producer": "vllm_worker_allocator",
        "pid": os.getpid(),
        "captured_unix_ms": round(time.time() * 1000),
        "cumem_virtual_by_tag": by_tag,
        "cumem_mapped_by_tag": mapped,
        "cumem_mapped_bytes": sum(mapped.values()),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        "sleeping": bool(unmapped),
        "scope": "Owned worker allocator accounting; CuMem and Torch overlap, do not sum; not physical residency",
    }


def publish(worker, force=False):
    now = time.monotonic()
    if not force and now - getattr(worker, "_s2tt_last_memory_at", 0) < 1:
        return
    try:
        value = snapshot(worker)
        if value is None:
            return
        log = Path(os.readlink("/proc/self/fd/2"))
        if not log.is_file():
            return
        path = log.with_name(log.name + f".worker-{os.getpid()}.json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value))
        temporary.replace(path)
        worker._s2tt_last_memory_at = now
    except Exception:
        pass


def install(cls):
    for name in ("sleep", "wake_up", "execute_model"):
        original = getattr(cls, name)

        def wrap(original, name):
            @wraps(original)
            def observed(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                try:
                    if name == "sleep":
                        from vllm.device_allocator.cumem import CuMemAllocator

                        self._s2tt_unmapped_tags = {
                            x.tag
                            for x in CuMemAllocator.instance.pointer_to_data.values()
                        }
                    elif name == "wake_up":
                        tags = kwargs.get("tags", args[0] if args else None)
                        if tags is None:
                            self._s2tt_unmapped_tags = set()
                        else:
                            self._s2tt_unmapped_tags = getattr(
                                self, "_s2tt_unmapped_tags", set()
                            ) - set(tags)
                    publish(self, force=name != "execute_model")
                except Exception:
                    pass
                return result

            return observed

        setattr(cls, name, wrap(original, name))

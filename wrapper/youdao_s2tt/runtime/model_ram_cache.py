"Keep an exact GGUF copy in CPU RAM across native idle reloads."

import fcntl
import hashlib
import os
from pathlib import Path
import time

RESERVE = 8 * 1024**3
CHUNK = 8 * 1024**2


def check_budget(size, available, limit, nonreclaimable):
    if available < size + RESERVE:
        raise RuntimeError("Insufficient host RAM for the model cache and reserve")
    if limit is not None and nonreclaimable + size + RESERVE > limit:
        raise RuntimeError(
            "Insufficient application RAM for the model cache and reserve"
        )


def memory_budget(size):
    memory = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    group = Path("/sys/fs/cgroup")
    stat = dict(
        (k, int(v))
        for k, v in (
            line.split() for line in (group / "memory.stat").read_text().splitlines()
        )
    )
    limit = (group / "memory.max").read_text().strip()
    available = int(memory["MemAvailable"].split()[0]) * 1024
    nonreclaimable = sum(stat.get(k, 0) for k in ("anon", "shmem", "kernel"))
    check_budget(
        size, available, None if limit == "max" else int(limit), nonreclaimable
    )
    return dict(
        host_available=available,
        application_limit=limit,
        nonreclaimable=nonreclaimable,
        reserve=RESERVE,
    )


class ModelRAMCache:
    def __init__(self, source):
        source = Path(source)
        self.fd = None
        started = time.monotonic()
        with source.open("rb") as reader:
            original = os.fstat(reader.fileno())
            budget = memory_budget(original.st_size)
            fd = os.memfd_create(
                "s2st-t3po.gguf", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
            )
            try:
                digest = hashlib.sha256()
                with os.fdopen(os.dup(fd), "wb") as writer:
                    while data := reader.read(CHUNK):
                        writer.write(data)
                        digest.update(data)
                after = os.fstat(reader.fileno())
                if (after.st_size, after.st_mtime_ns, after.st_ino) != (
                    original.st_size,
                    original.st_mtime_ns,
                    original.st_ino,
                ):
                    raise RuntimeError("Model changed while creating the RAM cache")
                if os.fstat(fd).st_size != original.st_size:
                    raise RuntimeError("Model RAM cache length mismatch")
                seals = (
                    fcntl.F_SEAL_WRITE
                    | fcntl.F_SEAL_GROW
                    | fcntl.F_SEAL_SHRINK
                    | fcntl.F_SEAL_SEAL
                )
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
                self.path = "/proc/" + str(os.getpid()) + "/fd/" + str(fd)
                copied = hashlib.sha256()
                with open(self.path, "rb") as cached:
                    while data := cached.read(CHUNK):
                        copied.update(data)
                if copied.digest() != digest.digest():
                    raise RuntimeError("Model RAM cache hash mismatch")
                self.receipt = dict(
                    original=str(source),
                    path=self.path,
                    bytes=original.st_size,
                    sha256=digest.hexdigest(),
                    seals=seals,
                    budget=budget,
                    prepare_seconds=time.monotonic() - started,
                )
                self.fd = fd
            except BaseException:
                os.close(fd)
                raise

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

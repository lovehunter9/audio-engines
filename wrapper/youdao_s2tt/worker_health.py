"Observe the owned ASR EngineCore without CUDA calls or inference RPCs."

from pathlib import Path


class WorkerHealth:
    def __init__(self, identities, proc=Path("/proc")):
        self.identities = identities
        self.proc = proc

    @staticmethod
    def identity(path):
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):
            raise ProcessLookupError("ASR EngineCore has exited")
        return fields[19]

    @classmethod
    def capture(cls, parent, proc=Path("/proc")):
        found = {}
        pending = [str(parent)]
        seen = set()
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            path = proc / pid
            try:
                children = (path / "task" / pid / "children").read_text().split()
                pending.extend(children)
                if (
                    pid != str(parent)
                    and b"EngineCore" in (path / "cmdline").read_bytes()
                ):
                    found[pid] = cls.identity(path)
            except (OSError, IndexError):
                continue
        if not found:
            raise RuntimeError("Owned ASR EngineCore was not found after startup")
        return cls(found, proc)

    def alive(self):
        try:
            return all(
                self.identity(self.proc / pid) == start
                for pid, start in self.identities.items()
            )
        except (OSError, IndexError):
            return False

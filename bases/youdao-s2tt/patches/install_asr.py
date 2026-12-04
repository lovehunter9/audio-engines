"Install the architecture-specific ASR CUDA wheels."

import json
from pathlib import Path
import platform
import subprocess
import sys

rows = json.loads(Path(sys.argv[1]).read_text())["wheels"]
rows = [r for r in rows if r["arch"] == platform.machine()]
assert {r["package"] for r in rows} == {"torch", "torchaudio", "torchvision"} and len(
    rows
) == 3
assert all("#sha256=" in r["url"] for r in rows)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--no-deps",
        *[r["url"] for r in rows],
    ],
    check=True,
)

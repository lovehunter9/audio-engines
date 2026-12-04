"Record the identities of the packaged GPU client and loader adapter."

import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
(root / "client.json").write_text(
    json.dumps(
        {
            "library_SHA256": hashlib.sha256(
                (root / "libvgpu.so").read_bytes()
            ).hexdigest(),
            "audit_SHA256": hashlib.sha256(
                (root / "client-audit.so").read_bytes()
            ).hexdigest(),
        }
    )
    + "\n"
)

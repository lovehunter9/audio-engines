"""Attach private preparation to the exact pinned C33 ASR service."""
import hashlib
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
expected = '06b9863f6442ede88d49c45e8386cfbaf33c60e4327bb7fcff42e046ec52b1e4'
if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise RuntimeError('ASR service differs from the reviewed C33 preparation baseline')
marker = 'if __name__ == "__main__":'
if marker not in source:
    marker = "if __name__ == '__main__':"
if source.count(marker) != 1:
    raise RuntimeError('ASR main entry is ambiguous')
source = source.replace(marker, 'from session_prepare import install as install_session_prepare\ninstall_session_prepare(globals())\n\n'+marker)
compile(source, str(path), 'exec')
path.write_text(source)

"""Audit the original stable ASR increments without adding a sentence barrier."""
import asyncio
import hashlib
import json
from pathlib import Path


class ContinuityQueue(asyncio.Queue):
    def __init__(self, audit_path=None):
        super().__init__()
        self.audit_path = audit_path
        self.received = hashlib.sha256()
        self.released = hashlib.sha256()
        self.input_chars = self.output_chars = 0

    def put_nowait(self, item):
        if isinstance(item, str):
            self.received.update(item.encode())
            self.input_chars += len(item)
        super().put_nowait(item)
        if isinstance(item, str):
            self.released.update(item.encode())
            self.output_chars += len(item)
        elif item is None and self.audit_path:
            exact = self.input_chars == self.output_chars and self.received.digest() == self.released.digest()
            if not exact:
                raise RuntimeError('ASR source continuity lost input')
            self.audit_path.write_text(json.dumps({
                'state': 'raw_ASR_to_MT_continuity_exact', 'input_chars': self.input_chars,
                'output_chars': self.output_chars, 'received_sha256': self.received.hexdigest(),
                'released_sha256': self.released.hexdigest(), 'pending_chars': 0,
                'admission': 'original official stable increments; no extra sentence aggregation',
            }, indent=2) + '\n')


def install(server, audit_path=None):
    cls = server.SpeechSession
    original_init = cls.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.direction == 'en2zh':
            self._translation_queue = ContinuityQueue(audit_path)

    cls.__init__ = initialize


if __name__ == 'source_bridge':
    from inference import server
    install(server, Path.cwd() / 'source-continuity.json')
    app = server.app

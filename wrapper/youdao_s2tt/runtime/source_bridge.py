"Preserve split numeric/hyphen tokens; leave ordinary ASR increments intact."

import asyncio
import hashlib
import json
import re
from pathlib import Path


class ContinuityQueue(asyncio.Queue):
    def __init__(self, audit_path=None):
        super().__init__()
        self.audit_path = audit_path
        self.received = hashlib.sha256()
        self.released = hashlib.sha256()
        self.input_chars = self.output_chars = 0
        self.pending = ""

    def release(self, text):
        if text:
            super().put_nowait(text)
            self.released.update(text.encode())
            self.output_chars += len(text)

    def finish_token(self):
        self.release(self.pending)
        self.pending = ""

    def put_nowait(self, item):
        if isinstance(item, str):
            self.received.update(item.encode())
            self.input_chars += len(item)
            self.pending += item
            if self.pending and (
                self.pending[-1].isspace()
                or (
                    self.pending[-1] in ".!?,;:)"
                    and not re.search(r"\d[.,]$", self.pending)
                )
            ):
                self.finish_token()
            elif self.pending:
                tail = re.search(r"\S+$", self.pending)
                if re.search(r"[\d-]", tail.group()):
                    self.release(self.pending[: tail.start()])
                    self.pending = self.pending[tail.start() :]
                else:
                    self.finish_token()
            return
        if item is None:
            self.finish_token()
        super().put_nowait(item)
        if item is None and self.audit_path:
            exact = (
                self.input_chars == self.output_chars
                and self.received.digest() == self.released.digest()
            )
            if not exact:
                raise RuntimeError("ASR source continuity lost input")
            self.audit_path.write_text(
                json.dumps(
                    {
                        "state": "numeric_tail_ASR_to_MT_continuity_exact",
                        "input_chars": self.input_chars,
                        "output_chars": self.output_chars,
                        "received_sha256": self.received.hexdigest(),
                        "released_sha256": self.released.hexdigest(),
                        "pending_chars": 0,
                        "admission": "numeric/hyphen tail only; ordinary increments intact; reset/EOS releases pending tail",
                    },
                    indent=2,
                )
                + "\n"
            )


def install(server, audit_path=None):
    cls = server.SpeechSession
    original_init = cls.__init__
    original_update = cls._on_asr_update

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.direction == "en2zh":
            self._translation_queue = ContinuityQueue(audit_path)

    cls.__init__ = initialize

    async def update(self, value):
        if self.direction != "en2zh":
            return await original_update(self, value)
        if value.text:
            await self.send({"type": "asr", "text": value.text, "reset": value.reset})
            self._translation_queue.put_nowait(value.text)
            self._arm_idle_timer()
        if value.reset:
            self._cancel_idle_timer()
            self._translation_queue.finish_token()
            self._translation_queue.put_nowait(server._FLUSH)

    cls._on_asr_update = update


if __name__ == "source_bridge":
    from inference import server

    install(server, Path.cwd() / "source-continuity.json")
    app = server.app

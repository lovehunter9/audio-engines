"Loopback-only preparation of the existing ASR worker without user audio."

import time
import numpy as np


def install(scope):
    from sanic.response import json

    @scope["app"].post("/internal/s2tt-prepare")
    async def prepare(request):
        if scope["active_connections"]:
            return json({"error": "ASR session is active"}, status=409)
        started = time.monotonic()
        action = (request.json or {}).get("action")
        if action == "release":
            scope["set_asr_sleeping"](True)
            return json({"state": "released"})
        if action != "prepare":
            return json({"error": "Invalid preparation action"}, status=400)
        scope["set_asr_sleeping"](False)
        model = scope["asr_model"]
        language = (
            "English" if (request.json or {}).get("direction") == "en2zh" else "Chinese"
        )
        state = model.init_streaming_state(
            language=language,
            unfixed_chunk_num=0,
            unfixed_token_num=scope["UNFIX_TOKEN_NUM"],
            chunk_size_sec=scope["CHUNK_ASR_SECONDS"],
        )
        seconds = scope["CHUNK_ASR_SECONDS"]
        t = np.arange(scope["CHUNK_ASR_SIZE"], dtype=np.float32) / 16000
        envelope = np.minimum(1.0, t * 20) * np.minimum(1.0, (seconds - t) * 20)
        sample = (
            0.08
            * envelope
            * (np.sin(2 * np.pi * 173 * t) + 0.4 * np.sin(2 * np.pi * 311 * t))
        ).astype(np.float32)
        model.streaming_transcribe(sample, state, max_new_tokens=1)
        del state
        return json(
            {
                "state": "warm",
                "seconds": time.monotonic() - started,
                "isolated_context_discarded": True,
                "source_samples_forwarded": 0,
            }
        )

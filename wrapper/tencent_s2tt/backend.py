"One Tencent native translator; no speech synthesis runtime."

import asyncio
from contextlib import asynccontextmanager
import dataclasses
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from .resources import Resources

ROOT = Path("/opt/tencent-runtime")
PACKAGE = Path(__file__).resolve().parent


def alias(path, target):
    path, target = Path(path), Path(target).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() and path.resolve() == target:
        return
    if path.exists() or path.is_symlink():
        raise RuntimeError("Unexpected translation layout at " + str(path))
    path.symlink_to(target, target_is_directory=target.is_dir())


class Backend:
    def __init__(self, options):
        self.options = options
        self.lock = asyncio.Lock()
        self.resources = Resources()
        self.ready = False
        self.fault = None
        self.pool = None

    async def start(self):
        self.baseline_resources = await asyncio.to_thread(self.resources.sample)
        sys.path.insert(0, str(PACKAGE / "vendor"))
        sys.path.insert(0, str(PACKAGE))
        from simulinfer import translation
        from simulinfer.config import load
        from initial_policy import install_initial_policy, session_settings
        from runtime_cuda_libraries import library_directories
        from tencent_revised_rpc import NativeAPI, NativePool

        cache = Path(self.options.cache)
        (cache / "text-runs").mkdir(parents=True, exist_ok=True)
        alias(ROOT / "runs", cache / "text-runs")
        alias(ROOT / "models/Hy-SimulMT-30B-A3B", self.options.metadata)
        alias(ROOT / "models/Hy-SimulMT-30B-A3B-Q4_K_M.gguf", self.options.model)
        vad = Path(PACKAGE / "vendor/simulinfer/models")
        vad.mkdir(exist_ok=True)
        alias(vad / "firered_stream_vad", Path(self.options.vad) / "Stream-VAD")
        alias(vad / "firered_vad", Path(self.options.vad) / "VAD")
        (ROOT / "results").mkdir(parents=True, exist_ok=True)
        (ROOT / "results/runtime-env.json").write_text(
            json.dumps(
                {
                    "LD_LIBRARY_PATH": ":".join(
                        ["/opt/tencent-native", *library_directories()]
                    ),
                    "OMP_NUM_THREADS": "4",
                }
            )
        )
        self.directory = cache / "text-runs" / ("text-" + str(time.time_ns()))
        self.directory.mkdir()
        settings = dataclasses.replace(
            load(str(PACKAGE / "config.toml")), max_sessions=1
        )
        from simulinfer.model_discovery import read_local_manifest

        if read_local_manifest(self.options.metadata) not in (None, "target_only"):
            raise ValueError("Translation metadata must use target-only output")
        endpoint = settings.model_endpoints[0]
        settings = dataclasses.replace(
            settings,
            model_endpoints=(),
            models={
                "target_only": dataclasses.replace(endpoint, model="official-Q4_K_M")
            },
        )
        self.pool = NativePool(
            ROOT,
            self.directory / "native",
            Path("/opt/tencent-native/llama-mtmd-native-rpc"),
            settings.no_chinese_target,
            n_cpu_moe=self.options.n_cpu_moe,
        )
        await self.pool.start()
        self.resources.native_pid = self.pool.process.pid
        self.resources.native_log = self.directory / "native/backend.log"
        self.resources.cache_reader = self.pool.cache_usage
        pool, directory = self.pool, self.directory

        class API(NativeAPI):
            def __init__(self, model, selected, mode, direction, http=None):
                folder = directory / ("session-" + str(time.time_ns()))
                folder.mkdir()
                super().__init__(pool, selected, folder, direction)
                self.initialized = False

            async def generate(self, *args, **kwargs):
                if not self.initialized:
                    await pool.reset()
                    self.initialized = True
                return await super().generate(*args, **kwargs)

            async def close(self):
                if self.initialized:
                    await super().close()

        translation.ChatAPI = API
        shim = SimpleNamespace(
            session_settings=session_settings, VLLMSession=translation.VLLMSession
        )
        install_initial_policy(shim, settings)
        self.settings, self.factory = settings, shim
        for direction in ("zh2en", "en2zh"):
            await self.prepare(direction)
        self.ready = True
        (self.directory / "profile.json").write_text(
            json.dumps(
                {
                    "main_task": "speech_to_text_translation",
                    "TTS_loaded": False,
                    "settings": dataclasses.asdict(settings),
                    "initial_policy": "directional_first_segment",
                    "source_samples_rewritten": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    def is_ready(self):
        return self.ready and not self.fault and self.pool.process.returncode is None

    async def prepare(self, direction):
        from .warmup import waveform
        import shutil

        if self.lock.locked():
            raise RuntimeError("Translator is busy")
        async with self.lock:
            started = time.monotonic()
            selected = dataclasses.replace(
                self.factory.session_settings(
                    self.settings, True, None, "target_only", transport="ws"
                ),
                max_tokens=1,
                reset_on_max_tokens=True,
            )
            engine = self.factory.VLLMSession(
                selected.models["target_only"],
                selected,
                "target_only",
                "zh-en" if direction == "zh2en" else "en-zh",
            )
            try:
                await engine.prepare()
                await engine.api.generate(
                    [engine.user_turn(waveform(1.6))], max_tokens=1, target_only=True
                )
            finally:
                await engine.close()
                await self.pool.reset()
                shutil.rmtree(engine.api.directory.parent)
            receipt = {
                "state": "warm",
                "seconds": time.monotonic() - started,
                "pid": self.pool.process.pid,
                "isolated_context_cleared": True,
                "synthetic_source_forwarded": False,
            }
            with (self.directory / "warmup.jsonl").open("a") as stream:
                stream.write(json.dumps(receipt) + "\n")
            return receipt

    async def release_preparation(self, receipt):
        pass

    async def translate(
        self, chunks, direction, emit, context=None, transport="ws", prepared=False
    ):
        import numpy as np

        owned = False
        try:
            if not prepared:
                await self.prepare(direction)
            selected = self.factory.session_settings(
                self.settings, True, None, "target_only", transport=transport
            )
            engine = self.factory.VLLMSession(
                selected.models["target_only"],
                selected,
                "target_only",
                "zh-en" if direction == "zh2en" else "en-zh",
            )
            started = time.monotonic()
            source_samples, text, active_seconds, first_text = 0, "", 0.0, None
            terminal = None

            async def consume(event):
                nonlocal text, terminal, first_text
                kind = event.get("event")
                if kind == "error":
                    raise RuntimeError(str(event))
                if kind == "done":
                    terminal = event
                elif kind in ("chunk", "flush") and event.get("text"):
                    text += event["text"]
                    first_text = (
                        first_text
                        if first_text is not None
                        else time.monotonic() - started
                    )
                    await emit(
                        {
                            "type": "translation_delta",
                            "text": event["text"],
                            "source_end_ms": event.get("end_ms"),
                        }
                    )
                if kind in ("chunk", "flush"):
                    await emit(
                        {
                            "type": "progress",
                            "source_end_ms": event.get("end_ms"),
                            "action": event.get("action"),
                            "is_silence": event.get("is_silence"),
                            "recovery": event.get("recovery"),
                            "has_text": bool(event.get("text")),
                        }
                    )

            try:
                await engine.prepare()
                async for pcm in chunks:
                    if not owned:
                        if self.lock.locked():
                            raise RuntimeError("Translator is busy")
                        await self.lock.acquire()
                        owned = True
                    if not pcm or len(pcm) % 2:
                        raise ValueError("Expected nonempty mono PCM16")
                    if context:
                        context.checkpoint()
                    source_samples += len(pcm) // 2
                    begin = time.monotonic()
                    async for event in engine.push(
                        np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
                    ):
                        await consume(event)
                    active_seconds += time.monotonic() - begin
                if not source_samples:
                    raise ValueError("No source audio was received")
                begin = time.monotonic()
                async for event in engine.finish():
                    await consume(event)
                active_seconds += time.monotonic() - begin
                if (
                    not terminal
                    or terminal.get("full_text") != text
                    or engine.cursor != source_samples
                    or terminal.get("duration_ms") != source_samples // 16
                ):
                    raise RuntimeError(
                        "Official final text/source acknowledgement differs"
                    )
                duration = source_samples / 16000
                if context:
                    context.meter(input_seconds=duration)
                return {
                    "execution_completed": True,
                    "translation": text,
                    "source_samples": source_samples,
                    "source_seconds": duration,
                    "processing_seconds": active_seconds,
                    "processing_rtf": active_seconds / duration,
                    "request_seconds": time.monotonic() - started,
                    "first_text_seconds": first_text,
                    "output_type": "text",
                    "gpu": await asyncio.to_thread(self.resources.sample),
                }
            finally:
                closing = asyncio.create_task(engine.close())
                try:
                    await asyncio.shield(closing)
                except asyncio.CancelledError:
                    await closing
                    raise
        finally:
            if owned:
                self.lock.release()

    async def close(self):
        self.ready = False
        if self.pool:
            await self.pool.close()


@asynccontextmanager
async def lifetime(options):
    backend = Backend(options)
    try:
        await backend.start()
        yield backend
    finally:
        await backend.close()

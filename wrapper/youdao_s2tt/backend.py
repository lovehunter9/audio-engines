"Drive the R2T2/T3PO services with the text-only public contract."

import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

from wrapper.tencent_s2tt.backend import alias
from wrapper.tencent_s2tt.resources import Resources
from .worker_health import WorkerHealth
from .recovery import monitor_asr

PACKAGE = Path(__file__).resolve().parent
ROOT = Path("/opt/youdao-runtime")


def asr_kv_cache_bytes(args):
    value = args.text("--asr-kv-cache-mib")
    if value is None:
        if args.given("--asr-kv-cache-mib"):
            raise ValueError("--asr-kv-cache-mib requires an integer MiB value")
        return None
    mib = int(value)
    if mib < 1024:
        raise ValueError(
            "--asr-kv-cache-mib must be at least 1024 for the fixed 8K context"
        )
    return mib * 1024**2


class Backend:
    def __init__(self, options):
        self.options = options
        self.lock = asyncio.Lock()
        self.resources = Resources()
        self.ready = False
        self.stack = AsyncExitStack()
        self.services = None
        self.worker_health = None
        self.health_error = None
        self.recovery_attempts = 0
        self.monitor = None
        self.preparations = {}

    async def start(self):
        from wrapper.contract import EngineArgs

        args = EngineArgs()
        kv_cache_bytes = asr_kv_cache_bytes(args)
        cache = Path(self.options.cache)
        for name in ("runs", "cache"):
            (cache / name).mkdir(parents=True, exist_ok=True)
            alias(ROOT / name, cache / name)
        bundle = ROOT / "runtime"
        shutil.copytree(PACKAGE / "runtime", bundle, dirs_exist_ok=True)
        sys.path[:0] = [str(bundle), str(ROOT / "sources/Confucius4-T3PO")]
        alias(ROOT / "sources/Confucius4-T3PO", "/opt/youdao-source/T3PO")
        mapping = {
            "envs/tencent-model": "/opt/venvs/frontend",
            "envs/youdao-asr": "/opt/venvs/youdao-asr",
            "models/r2t2-bf16": args.text(
                "--recognition-model", str(cache / "assets/Youdao_R2T2")
            ),
            "models/t3po-bf16": args.text(
                "--translation-metadata", str(cache / "assets/Youdao_T3PO_meta")
            ),
            "models/FireRedVAD/Stream-VAD": args.text(
                "--vad-model", str(cache / "assets/Youdao_VAD/Stream-VAD")
            ),
            "models/quantized/Confucius4-T3PO-Q5_K_M.gguf": args.text(
                "--translation-model",
                str(cache / "assets/Youdao_GGUF/Confucius4-T3PO-Q5_K_M.gguf"),
            ),
        }
        for name, target in mapping.items():
            alias(ROOT / name, target)
        from upstream_services import upstream_services

        self.directory = cache / "runs" / ("youdao-text-" + str(time.time_ns()))
        self.directory.mkdir()
        state = {}

        def save():
            (self.directory / "state.json").write_text(json.dumps(state))

        options = SimpleNamespace(
            asr_allocation="bounded",
            t3po_context=8192,
            kv="f16",
            asr_kv_cache_bytes=kv_cache_bytes,
        )
        self.services = await self.stack.enter_async_context(
            upstream_services(options, self.directory, state, save, dict(os.environ))
        )
        self.resources.native_pid = self.services["processes"]["mt"].pid
        self.resources.native_log = self.directory / "mt.log"
        self.worker_health = WorkerHealth.capture(self.services["processes"]["asr"].pid)
        self.resources.worker_pids = tuple(
            int(pid) for pid in self.worker_health.identities
        )
        lease = await self.prepare("zh2en")
        await self.release_preparation(lease)
        self.ready = True
        self.monitor = asyncio.create_task(monitor_asr(self))

    def is_ready(self):
        return bool(
            self.ready
            and self.services
            and self.worker_health
            and self.worker_health.alive()
            and all(p.poll() is None for p in self.services["processes"].values())
        )

    async def prepare(self, direction):
        import httpx
        from gpu_queue import async_stage

        if self.lock.locked():
            raise RuntimeError("Translator is busy")
        async with self.lock:
            started = time.monotonic()
            try:
                async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
                    async with async_stage(
                        "t3po", self.directory / "gpu-stage-fifo", shared=True
                    ):
                        response = await client.post(
                            "http://127.0.0.1:25320/completion",
                            json={
                                "prompt": "Translate to English: 你好。"
                                if direction == "zh2en"
                                else "翻译成中文：Hello.",
                                "n_predict": 1,
                                "cache_prompt": False,
                                "id_slot": 0,
                                "stream": False,
                            },
                        )
                        response.raise_for_status()
                    response = await client.post(
                        "http://127.0.0.1:25321/internal/s2tt-prepare",
                        json={"action": "prepare", "direction": direction},
                    )
                    response.raise_for_status()
                    if response.json().get("state") != "warm":
                        raise RuntimeError("ASR preparation was not acknowledged")
                lease = str(time.time_ns())
                self.preparations[lease] = asyncio.create_task(self._keep_prepared())
                receipt = {
                    "state": "warm",
                    "lease": lease,
                    "seconds": time.monotonic() - started,
                    "isolated_context_discarded": True,
                    "synthetic_source_forwarded": False,
                }
                with (self.directory / "warmup.jsonl").open("a") as stream:
                    stream.write(json.dumps(receipt) + "\n")
                return receipt
            except BaseException:
                await self._release_idle_asr()
                raise

    async def _keep_prepared(self):
        import httpx

        try:
            async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
                while True:
                    await asyncio.sleep(3)
                    response = await client.get("http://127.0.0.1:25320/slots")
                    response.raise_for_status()
        except Exception:
            pass

    async def _release_idle_asr(self):
        import httpx

        async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
            response = await client.post(
                "http://127.0.0.1:25321/internal/s2tt-prepare",
                json={"action": "release"},
            )
            if response.status_code != 409:
                response.raise_for_status()

    async def release_preparation(self, receipt):
        task = self.preparations.pop(receipt["lease"], None)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if not self.preparations and not self.lock.locked():
            async with self.lock:
                await self._release_idle_asr()

    async def translate(
        self, chunks, direction, emit, context=None, transport="ws", prepared=False
    ):
        import websockets
        from inference.translation import join_translation_segments

        started = time.monotonic()
        owned = False
        source_samples = 0
        parts = []
        text = ""
        first_text = None
        active = 0.0
        tasks = []
        lease = None
        from early_mt_wake import prepare_native_translation

        wake = asyncio.create_task(
            prepare_native_translation(
                self.directory / "gpu-stage-fifo",
                self.directory / ("prepare-" + str(time.time_ns()) + ".json"),
            )
        )
        try:
            if not prepared:
                lease = await self.prepare(direction)
            iterator = chunks.__aiter__()
            try:
                first = await anext(iterator)
            except StopAsyncIteration:
                raise ValueError("No source audio was received")
            if self.lock.locked():
                raise RuntimeError("Translator is busy")
            await self.lock.acquire()
            owned = True
            async with websockets.connect(
                "ws://127.0.0.1:25322/ws/simul-demo",
                max_size=16 * 1024**2,
                open_timeout=30,
            ) as socket:
                init = json.loads(Path(__file__).with_name("profile.json").read_text())[
                    "private_init"
                ]
                await socket.send(json.dumps(dict(init, direction=direction)))
                while True:
                    value = json.loads(await asyncio.wait_for(socket.recv(), 180))
                    if value.get("type") == "error":
                        raise RuntimeError(str(value))
                    if value.get("type") == "init_ok":
                        break

                async def frames():
                    yield first
                    async for pcm in iterator:
                        yield pcm

                async def send():
                    nonlocal source_samples
                    pending = bytearray()
                    async for pcm in frames():
                        if not pcm or len(pcm) % 2:
                            raise ValueError("Expected nonempty PCM16")
                        if context:
                            context.checkpoint()
                        source_samples += len(pcm) // 2
                        pending.extend(pcm)
                        while len(pending) >= 2560:
                            await socket.send(bytes(pending[:2560]))
                            del pending[:2560]
                    if pending:
                        await socket.send(bytes(pending))
                    await socket.send('{"type":"end"}')

                async def receive():
                    nonlocal text, first_text, active
                    while True:
                        value = json.loads(await asyncio.wait_for(socket.recv(), 900))
                        kind = value.get("type")
                        if kind == "error":
                            raise RuntimeError(str(value))
                        if kind == "translation":
                            parts.append(value["text"])
                            joined = join_translation_segments(parts, direction)
                            if not joined.startswith(text):
                                raise RuntimeError("Committed translation revised")
                            delta, text = joined[len(text) :], joined
                            if delta:
                                first_text = (
                                    first_text
                                    if first_text is not None
                                    else time.monotonic() - started
                                )
                                await emit({"type": "translation_delta", "text": delta})
                        if kind == "asr":
                            await emit(
                                {
                                    "type": "progress",
                                    "stage": "asr",
                                    "source_text": value.get("text", ""),
                                }
                            )
                        if kind == "ended":
                            return

                tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
                await asyncio.gather(*tasks)
            duration = source_samples / 16000
            if context:
                context.meter(input_seconds=duration)
            return {
                "execution_completed": True,
                "translation": text,
                "source_samples": source_samples,
                "source_seconds": duration,
                "request_seconds": time.monotonic() - started,
                "first_text_seconds": first_text,
                "processing_rtf": None,
                "output_type": "text",
                "gpu": await asyncio.to_thread(self.resources.sample),
            }
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if owned:
                self.lock.release()
            await asyncio.shield(wake)
            if lease:
                await self.release_preparation(lease)

    async def close(self):
        self.ready = False
        for task in self.preparations.values():
            task.cancel()
        await asyncio.gather(*self.preparations.values(), return_exceptions=True)
        self.preparations.clear()
        if self.monitor:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        await self.stack.aclose()

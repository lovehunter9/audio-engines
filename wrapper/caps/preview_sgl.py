# MOSS-Transcribe-preview-2B (English) on SGLang in a child process: offline stt and the stt_stream
# WebSocket that Lares voice uses.
#
# The child owns the GPU; this process never opens a device context, because one opened here would
# take its own slice of the GPU quota. SGLang runs the model through the out-of-tree package in
# wrapper/sglang_ext (Qwen3-Omni audio tower, gated-MLP adapter, Qwen3-1.7B decoder).
#
# A stream re-reads the whole take on every step and on every flush. The model has no streaming
# encoder, so each read is one complete transcription of the take so far; NGRAM speculative
# decoding then drafts the repeat of the previous read, which is what keeps a flush near 100 ms.
import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from .. import tasks
from .. import watchdog
from ..audioio import pcm16_to_float32, unlink
from ..contract import EngineArgs, register
from ..gpu import mount_metrics
from ..limits import Bounds
from ..runtime import Runtime

log = logging.getLogger("audio-preview-sgl")

RUN_DIR = os.environ.get("RUN_DIR") or "/run/llm-init"
# /tmp is the app's data volume in the chart, so the converted model directory survives a restart.
ENGINE_HOME = os.environ.get("SGL_HOME") or "/tmp/sgl-home"
EXT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sglang_ext")

SAMPLE_RATE = 16000
# The encoder reads 1 s windows; a step shorter than that only re-reads the same audio.
MIN_STEP_SEC = 0.5
DEFAULT_STEP_SEC = 1.0
# One generation per 30 s piece: 30 s is 391 audio tokens plus at most ~250 of transcript.
PIECE_SEC = 30.0
CUT_WINDOW_SEC = 5.0
# Encoder shapes are compiled per count of 1 s windows; warm every count a piece can have.
WARM_WINDOWS = int(PIECE_SEC)
# A take longer than this is folded into the text so far and read on from empty.
ROLL_SEC = 28.0
TOKENS_PER_SECOND = 8
TOKENS_FLOOR = 24
MAX_NEW_TOKENS = 512
END_TOKEN_ID = 151645

_runtime = Runtime(proc=None, device="xpu")
MODEL_NAME = _runtime.model_name
MODEL_REPO = _runtime.model_repo
_state = _runtime.state

_args = EngineArgs()
BOUNDS = Bounds(_args, seconds=600)
ENGINE_PORT = _args.count("--engine-port", _runtime.port + 1)
MEM_FRACTION = _args.text("--mem-fraction-static", "0.9")
# Two 30 s pieces at once: 2 x (391 + 4 + 10 + 250) tokens, rounded up to whole pages.
MAX_TOTAL_TOKENS = _args.count("--max-total-tokens", 2048)
MAX_RUNNING = _args.count("--max-running-requests", 2)
NGRAM = _args.switch("--ngram", True)
_passthrough = _args.passthrough()
_args.warn_unreadable(log)

_stopping = threading.Event()


def _snapshot(repo):
    from ..contract import cache_dir

    snapshots = os.path.join(cache_dir(repo), "snapshots")
    try:
        found = [os.path.join(snapshots, r) for r in os.listdir(snapshots)]
    except OSError:
        return None
    found = [p for p in found if os.path.isdir(p)]
    return max(found, key=os.path.getmtime) if found else None


def source_dir():
    """The downloaded checkpoint: llm-init's run directory first, the HF cache layout second."""
    with contextlib.suppress(OSError):
        with open(os.path.join(RUN_DIR, "model_path")) as f:
            path = f.read().strip()
            if path:
                return path
    repo = (MODEL_REPO or "").split()[0] if MODEL_REPO else ""
    return _snapshot(repo) if repo else None


_LINKED = ("added_tokens.json", "merges.txt", "special_tokens_map.json", "tokenizer.json",
           "tokenizer_config.json", "vocab.json", "generation_config.json",
           "model.safetensors.index.json")


def prepare_model_dir(src, dest):
    """A directory SGLang loads without remote code: the decoder's config with the audio parts
    added, and links to the checkpoint's tokenizer and weights."""
    with open(os.path.join(src, "config.json")) as f:
        moss = json.load(f)
    config = dict(moss["language_config"])
    config["architectures"] = ["MossForCausalLM"]
    config["audio_config"] = moss["audio_config"]
    config["adapter_hidden_size"] = moss["adapter_hidden_size"]
    os.makedirs(dest, exist_ok=True)
    names = [n for n in os.listdir(src) if n.endswith(".safetensors")] + list(_LINKED)
    for name in names:
        target = os.path.join(src, name)
        link = os.path.join(dest, name)
        if not os.path.exists(target):
            continue
        with contextlib.suppress(FileNotFoundError):
            os.unlink(link)
        os.symlink(os.path.realpath(target), link)
    tmp = os.path.join(dest, "config.json.tmp")
    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, os.path.join(dest, "config.json"))
    return dest


def engine_argv(model_dir):
    argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", model_dir,
            "--served-model-name", MODEL_NAME or "moss-transcribe-preview",
            "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
            "--dtype", "bfloat16", "--device", "xpu", "--attention-backend", "intel_xpu",
            "--page-size", "64", "--mem-fraction-static", MEM_FRACTION,
            "--max-total-tokens", str(MAX_TOTAL_TOKENS),
            "--max-running-requests", str(MAX_RUNNING), "--disable-radix-cache",
            "--cuda-graph-backend-decode", "full",
            "--cuda-graph-bs-decode", *[str(b) for b in range(1, MAX_RUNNING + 1)]]
    if NGRAM:
        argv += ["--speculative-algorithm", "NGRAM", "--speculative-num-draft-tokens", "8",
                 "--speculative-ngram-min-bfs-breadth", "1",
                 "--speculative-ngram-max-bfs-breadth", "1"]
    return argv + _passthrough


def engine_env():
    env = dict(os.environ, HOME=ENGINE_HOME, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (EXT_DIR, env.get("PYTHONPATH")) if p)
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "moss_preview_sgl.models"
    env["SGLANG_EXTERNAL_MM_MODEL_ARCH"] = "MossForCausalLM"
    env["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] = "moss_preview_sgl.processors"
    # The mel and its bf16 cast are small CPU ops in the tokenizer process; with a thread per core
    # their pools contend and a 5 s clip took 40-90 ms there instead of 8.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    os.makedirs(ENGINE_HOME, exist_ok=True)
    return env


class _Child:
    """The SGLang server, in its own process group so its scheduler and detokenizer stop with it."""

    def __init__(self):
        self.proc = None

    def start(self, argv, env):
        log.info("starting engine: %s", " ".join(argv))
        self.proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._reap, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            sys.stderr.write(line)

    def _reap(self):
        rc = self.proc.wait()
        _state["ready"] = False
        if _stopping.is_set():
            return
        _state["error"] = "engine process exited with code %d" % rc
        log.error("%s; exiting so the container is restarted", _state["error"])
        _stopping.set()
        self.stop()
        time.sleep(2.0)
        os._exit(watchdog.EXIT_CODE)

    def stop(self, grace_s=20.0):
        if self.proc is None:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
        except OSError:
            return
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except OSError:
                return
            time.sleep(0.25)
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None


_child = _Child()


def _engine_url(path):
    return "http://127.0.0.1:%d%s" % (ENGINE_PORT, path)


def wav_bytes(wave):
    """float32 mono 16 kHz -> a float WAV, so the engine reads the samples unchanged."""
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.asarray(wave, dtype="float32"), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def max_new_tokens(seconds):
    return min(MAX_NEW_TOKENS, TOKENS_FLOOR + int(seconds * TOKENS_PER_SECOND))


def request_body(wave, new_tokens=None):
    seconds = len(wave) / float(SAMPLE_RATE)
    return {
        "text": "",
        "audio_data": "data:audio/wav;base64," + base64.b64encode(wav_bytes(wave)).decode(),
        "sampling_params": {"max_new_tokens": new_tokens or max_new_tokens(seconds),
                            "temperature": 0, "stop_token_ids": [END_TOKEN_ID]},
    }


def _text_of(response):
    if response.status_code != 200:
        raise RuntimeError("engine answered %d: %s" % (response.status_code, response.text[:300]))
    return (response.json().get("text") or "").strip()


def pieces(wave):
    """[(lo, hi)] of at most PIECE_SEC each, cut at the quietest 100 ms of the last CUT_WINDOW_SEC
    before each limit so a cut lands between words."""
    import numpy as np

    limit = int(PIECE_SEC * SAMPLE_RATE)
    frame = SAMPLE_RATE // 10
    out, lo = [], 0
    while len(wave) - lo > limit:
        start = lo + limit - int(CUT_WINDOW_SEC * SAMPLE_RATE)
        window = wave[start:lo + limit]
        n = len(window) // frame
        energy = np.square(window[:n * frame].reshape(n, frame)).mean(axis=1)
        cut = start + int(np.argmin(energy)) * frame + frame // 2
        out.append((lo, cut))
        lo = cut
    out.append((lo, len(wave)))
    return out


def transcribe_sync(client, wave):
    """The text of one clip; clips longer than a piece are read a piece at a time."""
    parts = []
    for lo, hi in pieces(wave):
        piece = wave[lo:hi]
        if len(piece) < SAMPLE_RATE // 10:
            continue
        r = client.post(_engine_url("/generate"), json=request_body(piece), timeout=120.0)
        text = _text_of(r)
        if text:
            parts.append(text)
    return " ".join(parts)


async def transcribe_async(client, wave):
    if len(wave) < SAMPLE_RATE // 10:
        return ""
    r = await client.post(_engine_url("/generate"), json=request_body(wave), timeout=60.0)
    return _text_of(r)


def _warm(client):
    """Compile every encoder shape a piece can have, before the first caller waits on one."""
    import numpy as np

    rng = np.random.default_rng(0)
    started = time.monotonic()
    for windows in range(1, WARM_WINDOWS + 1):
        wave = (0.05 * rng.standard_normal(windows * SAMPLE_RATE)).astype("float32")
        r = client.post(_engine_url("/generate"), json=request_body(wave, new_tokens=2),
                        timeout=300.0)
        _text_of(r)
    # The warmup outputs must not seed the NGRAM drafts of real speech.
    with contextlib.suppress(Exception):
        client.post(_engine_url("/flush_cache"), timeout=30.0)
    log.info("warmed %d encoder shapes in %.1fs", WARM_WINDOWS, time.monotonic() - started)


def _healthy(client):
    try:
        return client.get(_engine_url("/health"), timeout=5).status_code == 200
    except Exception:
        return False


def _load():
    import httpx

    try:
        src = source_dir()
        if not src:
            raise RuntimeError("no local snapshot of %s" % MODEL_REPO)
        model_dir = prepare_model_dir(src, os.path.join(ENGINE_HOME, "model"))
        _child.start(engine_argv(model_dir), engine_env())
        with httpx.Client() as client:
            while not _healthy(client):
                if not _child.alive():
                    return
                time.sleep(2)
            _warm(client)
        _state.update(ready=True)
        log.info("engine ready on :%d", ENGINE_PORT)
    except Exception as e:
        _state["error"] = str(e)
        log.exception("engine load failed: %s", e)


def decode_upload(path):
    """The upload as float32 mono 16 kHz, resampled the way the reference pipeline does (soxr)."""
    import librosa

    wave, _sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return wave.astype("float32")


class _Resampler:
    """Streams PCM to 16 kHz with soxr HQ, the resampler uploads get through librosa.load, so a
    stream reads the same samples an upload would. Linear interpolation aliases enough to change
    casing, punctuation and some words."""

    def __init__(self, rate):
        import numpy as np

        self.np = np
        self.rate = rate
        self._open()

    def _open(self):
        import soxr

        self.stream = None if self.rate == SAMPLE_RATE else soxr.ResampleStream(
            self.rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")

    def push(self, samples):
        return samples if self.stream is None else self.stream.resample_chunk(samples)

    def drain(self):
        """The filter's tail, so a flush reads everything received; the next chunk starts a new stream."""
        if self.stream is None:
            return self.np.zeros((0,), dtype="float32")
        tail = self.stream.resample_chunk(self.np.zeros((0,), dtype="float32"), last=True)
        self._open()
        return tail


class _Take:
    """One stream's audio and its latest reading. Steps run in the background and are skipped while
    one is in flight; a flush waits for that one and then reads everything received."""

    def __init__(self, client, step_sec):
        import numpy as np

        self.np = np
        self.client = client
        self.step = max(1, int(step_sec * SAMPLE_RATE))
        self.audio = np.zeros((0,), dtype="float32")
        self.prefix = ""
        self.text = ""
        self.read_upto = 0
        self.total = 0
        self.task = None
        self.lock = asyncio.Lock()

    def full_text(self):
        if not self.prefix:
            return self.text
        return (self.prefix + " " + self.text).strip()

    def add(self, samples):
        self.audio = samples if not self.audio.size else self.np.concatenate([self.audio, samples])
        self.total += int(samples.shape[0])

    async def _read(self):
        async with self.lock:
            upto = int(self.audio.shape[0])
            if upto == self.read_upto:
                return False
            self.text = await transcribe_async(self.client, self.audio[:upto])
            self.read_upto = upto
            if upto >= ROLL_SEC * SAMPLE_RATE:
                self.prefix = self.full_text()
                self.text = ""
                self.audio = self.audio[upto:]
                self.read_upto = 0
            return True

    def due(self):
        return (self.task is None or self.task.done()) and \
            self.audio.shape[0] - self.read_upto >= self.step

    def start_step(self, on_done):
        async def run():
            if await self._read():
                await on_done()
        self.task = asyncio.create_task(run())

    async def settle(self):
        """Wait for a step in flight, then read whatever arrived after it."""
        if self.task is not None:
            with contextlib.suppress(Exception):
                await self.task
            self.task = None
        await self._read()


@contextlib.asynccontextmanager
async def _lifespan(_app):
    yield
    _stopping.set()
    _child.stop()


def _stt_body(text, seconds, response_format):
    rf = (response_format or "json").lower()
    if rf in ("text", "srt", "vtt"):
        return PlainTextResponse(text)
    if rf in ("verbose_json", "verbose"):
        return {"task": "transcribe", "language": "English", "duration": round(seconds or 0.0, 3),
                "text": text}
    return {"text": text, "language": "English"}


def build_app(supports):
    import httpx

    app = FastAPI(title="audio-preview-sgl (MOSS-Transcribe-preview on SGLang)", lifespan=_lifespan)
    mount_metrics(app, nvml_fallback=True, torch_probe=False)
    register(app, model_name=MODEL_NAME, module="preview_sgl", served=supports, repo=MODEL_REPO,
             model_format="safetensors", quantization="bf16",
             is_ready=lambda: _state["ready"], error=lambda: _state["error"],
             task_api="stt" in supports)

    if "stt" in supports:
        @app.post("/v1/audio/transcriptions")
        async def transcriptions(file: UploadFile = File(...), model: str = Form(default=None),
                                 language: str = Form(default=None),
                                 prompt: str = Form(default=None),
                                 response_format: str = Form(default="json"),
                                 segments: str = Form(default=None),
                                 async_: str = Form(default=None, alias="async")):
            if not _state["ready"]:
                raise HTTPException(status_code=503, detail=_state["error"] or "engine not ready")
            if segments:
                raise HTTPException(status_code=400, detail="this model takes whole clips; "
                                                            "send no segments")
            path, seconds = await BOUNDS.spill(file)

            def _work(ctx):
                ctx.meter(input_seconds=seconds)
                started = time.monotonic()
                wave = decode_upload(path)
                with httpx.Client() as client:
                    text = transcribe_sync(client, wave)
                log.info("stt model=%s audio_seconds=%.2f duration_ms=%.0f", MODEL_NAME,
                         len(wave) / SAMPLE_RATE, (time.monotonic() - started) * 1000)
                return _stt_body(text, len(wave) / SAMPLE_RATE, response_format)

            return await tasks.dispatch(async_, "stt", MODEL_NAME, _work,
                                        cleanup=lambda: unlink(path), fail="transcription failed")

    if "stt_stream" in supports:
        @app.websocket("/v1/audio/stream")
        async def stream(ws: WebSocket):
            await ws.accept()
            if not _state["ready"]:
                await ws.send_text(json.dumps({"type": "error",
                                               "detail": _state["error"] or "engine not ready"}))
                await ws.close()
                return
            resampler = _Resampler(SAMPLE_RATE)
            client = httpx.AsyncClient()
            take = _Take(client, DEFAULT_STEP_SEC)
            send_lock = asyncio.Lock()

            async def emit(kind):
                async with send_lock:
                    await ws.send_text(json.dumps({"type": kind, "text": take.full_text(),
                                                   "language": "English"}))

            async def partial():
                await emit("partial")

            await ws.send_text(json.dumps({"type": "ready"}))
            try:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    text = msg.get("text")
                    if text is not None:
                        try:
                            obj = json.loads(text)
                        except Exception:
                            obj = {}
                        kind = obj.get("type")
                        if kind == "start":
                            resampler = _Resampler(int(obj.get("sample_rate") or SAMPLE_RATE))
                            if obj.get("chunk_ms"):
                                step = max(MIN_STEP_SEC, int(obj["chunk_ms"]) / 1000.0)
                                take.step = int(step * SAMPLE_RATE)
                            continue
                        if kind == "flush":
                            started = time.monotonic()
                            take.add(resampler.drain())
                            await take.settle()
                            await emit("flushed")
                            log.info("stream flush audio_seconds=%.2f duration_ms=%.0f",
                                     take.total / SAMPLE_RATE, (time.monotonic() - started) * 1000)
                            continue
                        if kind in ("stop", "done", "finish"):
                            break
                        continue
                    data = msg.get("bytes")
                    if not data:
                        continue
                    take.add(resampler.push(pcm16_to_float32(data)))
                    if take.due():
                        take.start_step(partial)
                take.add(resampler.drain())
                await take.settle()
                await emit("final")
                await ws.send_text(json.dumps({"type": "closed",
                                               "audio_seconds": round(take.total / SAMPLE_RATE, 3)}))
                await ws.close()
            except WebSocketDisconnect:
                pass
            except Exception as e:
                log.exception("stream error: %s", e)
                with contextlib.suppress(Exception):
                    await ws.send_text(json.dumps({"type": "error", "detail": str(e)}))
                    await ws.close()
            finally:
                if take.task is not None and not take.task.done():
                    take.task.cancel()
                await client.aclose()

    return app


def run(supports):
    _runtime.serve(supports, _load, build_app, "sglang engine", timeout_s=1800.0)

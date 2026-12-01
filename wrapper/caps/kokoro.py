"""Kokoro-82M text to speech in this process, on PyTorch XPU (Intel Arc) or CPU.

The v1.1-zh weights: English (a*, b*) and Mandarin (z*) voice packs. Each sentence goes to the
pipeline of its own language, so a Chinese reply to an English voice is still spoken. One forward
pass per sentence, not a frame loop, so the card is busy for a few percent of playback time
and an LLM sharing it keeps its decode speed.
"""
import asyncio
import base64
import io
import logging
import os
import re
import struct
import threading
import time

import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .. import hfgate
from .. import tasks
from ..audioio import seconds
from ..contract import register, EngineArgs
from ..gpu import mount_metrics
from ..runtime import Runtime

# Read when oneDNN first initialises; the default 1024 is fewer than the warmed bucket set.
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16384")

log = logging.getLogger("audio-kokoro")

_runtime = Runtime(model=None, pipelines={}, packs={}, voices=[], device="", no_grad=None)
MODEL_NAME = _runtime.model_name
MODEL_REPO = (_runtime.model_repo.split() or [""])[0]
HF_TOKEN = os.environ.get("HF_TOKEN") or None

_args = EngineArgs()
DEFAULT_VOICE = str(_args.text("--voice", "af_maple") or "af_maple")
# Speaks the Chinese sentences of a request whose voice is English.
ZH_VOICE = str(_args.text("--zh-voice", "zf_001") or "zf_001")
DEVICE = str(_args.text("--device", "") or "").strip().lower()
BUCKET_RATIO = _args.number("--bucket-ratio", 1.25)
# Kokoro's context is 510 phonemes; the warm-up compiles up to this many at this speed.
WARM_PHONEMES = _args.count("--warm-phonemes", 500)
WARM_MIN_SPEED = _args.number("--warm-min-speed", 0.7)

SR = 24000
WEIGHTS = "kokoro-v1_1-zh.pth"
# Language code a KPipeline takes, keyed by the voice id's first letter.
LANGS = {"a": "a", "b": "b", "z": "z"}
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
SPEED_RANGE = (0.25, 4.0)

_FORMATS = {
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "mp3": ("MP3", None, "audio/mpeg"),
    "opus": ("OGG", "OPUS", "audio/ogg"),
    "pcm": (None, None, "audio/L16"),
}

_state = _runtime.state
_gen_lock = threading.Lock()

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|(?<=[。！？；])\s*|\n+")
# A shorter piece is merged into the next: each call has a fixed cost, and a lone "Okay." would
# be spoken with the clipped prosody of a whole utterance.
_STREAM_MIN_CHARS = 24


def _model_path():
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_REPO, local_files_only=True,
                             cache_dir=os.environ.get("HF_HUB_CACHE"), token=HF_TOKEN)


def voices_in(root):
    """The voice ids under voices/ that one of the pipelines can speak, sorted."""
    names = []
    for name in os.listdir(os.path.join(root, "voices")):
        stem, ext = os.path.splitext(name)
        if ext == ".pt" and stem[:1] in LANGS and stem[1:2] in ("f", "m") and stem[2:3] == "_":
            names.append(stem)
    return sorted(names)


def pick_device(torch):
    if DEVICE:
        return DEVICE
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def zh_speed(len_ps):
    """v1.1-zh rushes past about 100 phonemes, having seen little longer Chinese: the upstream curve."""
    if len_ps <= 83:
        return 1.1
    if len_ps < 183:
        return 1.1 * (1 - (len_ps - 83) / 500)
    return 0.88


def route(text, voice):
    """The pipeline and voice that speak this sentence."""
    if _CJK.search(text):
        return "z", voice if voice[0] == "z" else ZH_VOICE
    return LANGS[voice[0]], voice


def _sync(torch, device):
    if device == "xpu":
        torch.xpu.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _phonemes(pipeline, text):
    # misaki's English G2P returns (graphemes, tokens); the Mandarin one returns (phonemes, None).
    first, tokens = pipeline.g2p(text)
    if tokens is None:
        return first
    return "".join(t.phonemes + (" " if t.whitespace else "")
                   for t in tokens if t.phonemes).strip()


def _warm(torch, model, pipelines, packs, device):
    """Compile every conv bucket the shortest input and the longest English and Chinese ones meet."""
    from .. import conv_buckets

    samples = (("a", DEFAULT_VOICE, "Tomorrow will be cloudy, with a chance of light rain in the "
                                    "evening and temperatures around eight degrees."),
               ("z", ZH_VOICE, "明天多云，傍晚可能有小雨，气温八度左右，北风三级。"))
    longest = []
    for lang, voice, text in samples:
        pipeline = pipelines[lang]
        ps = _phonemes(pipeline, text)
        ps = ((ps + " ") * (WARM_PHONEMES // max(1, len(ps)) + 1))[:WARM_PHONEMES].strip()
        longest.append((ps, pipeline.load_voice(packs[voice])))

    def forward(ps, pack, speed):
        with torch.inference_mode():
            model(ps, pack[len(ps) - 1].to(device), speed)

    def calibrate():
        forward("ə", longest[0][1], 2.0)
        for ps, pack in longest:
            forward(ps, pack, WARM_MIN_SPEED)

    t0 = time.time()
    n = conv_buckets.warm(model, calibrate)
    _sync(torch, device)
    log.info("warmed %d conv primitives up to %d phonemes in %.1fs", n, WARM_PHONEMES,
             time.time() - t0)


def _load():
    import torch
    from kokoro import KModel, KPipeline

    root = _model_path()
    voices = voices_in(root)
    for flag, voice, lang in (("--voice", DEFAULT_VOICE, "ab"), ("--zh-voice", ZH_VOICE, "z")):
        if voice not in voices or voice[0] not in lang:
            raise RuntimeError("%s %r is not one of this snapshot's %s voices (%s)"
                               % (flag, voice, "Chinese" if lang == "z" else "English",
                                  ", ".join(v for v in voices if v[0] in lang)))
    device = pick_device(torch)
    if device == "xpu":
        from .. import conv_buckets

        conv_buckets.install(BUCKET_RATIO)
    t0 = time.time()
    model = KModel(repo_id=MODEL_REPO, config=os.path.join(root, "config.json"),
                   model=os.path.join(root, WEIGHTS)).to(device).eval()
    english = KPipeline(lang_code="a", repo_id=MODEL_REPO, model=False)

    def en_callable(text):
        return next(english(text)).phonemes

    pipelines = {code: KPipeline(lang_code=code, repo_id=MODEL_REPO, model=model,
                                 **({"en_callable": en_callable} if code == "z" else {}))
                 for code in sorted({LANGS[v[0]] for v in voices})}
    packs = {v: os.path.join(root, "voices", v + ".pt") for v in voices}
    log.info("Kokoro on %s in %.1fs, %d voices", device, time.time() - t0, len(voices))
    if device == "xpu":
        _warm(torch, model, pipelines, packs, device)
    return model, pipelines, packs, voices, device, torch.inference_mode


def _boot():
    try:
        model, pipelines, packs, voices, device, no_grad = _load()
        _state.update(model=model, pipelines=pipelines, packs=packs, voices=voices, device=device,
                      no_grad=no_grad)
        for text in ("Okay.", "I turned off the living room light.", "好的，客厅的灯已经关了。"):
            _synthesize_blocking(text, DEFAULT_VOICE, 1.0)
        _state["ready"] = True
        log.info("ready: %s on %s, default voice %s", MODEL_NAME, device, DEFAULT_VOICE)
    except Exception as e:
        _state["error"] = hfgate.explain(MODEL_REPO, e)
        log.exception("load failed: %s", _state["error"])


def _synthesize_blocking(text, voice, speed):
    """One sentence, in the pipeline of its own language."""
    lang, voice = route(text, voice)
    pipeline = _state["pipelines"][lang]
    pace = (lambda n: speed * zh_speed(n)) if lang == "z" else speed
    parts = []
    with _gen_lock:
        t0 = time.time()
        with _state["no_grad"]():
            for result in pipeline(text, voice=_state["packs"][voice], speed=pace,
                                   split_pattern=None):
                if result.audio is not None:
                    parts.append(result.audio.float().cpu().numpy())
        took = time.time() - t0
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    secs = len(audio) / float(SR)
    log.info("synthesized %.2fs of audio in %.2fs (RTF %.3f) for %d chars as %s/%s",
             secs, took, took / secs if secs else 0.0, len(text), lang, voice)
    return audio


UNSPEAKABLE = ("nothing in this input could be read aloud: Kokoro speaks English and Mandarin "
               "text, and misaki yields no phonemes for the rest")


def _speak(text, voice, speed):
    parts = [_synthesize_blocking(part, voice, speed) for part in chunks(text)]
    audio = np.concatenate(parts)
    if not len(audio):
        raise HTTPException(status_code=422, detail=UNSPEAKABLE)
    return audio


def _encode(audio, fmt):
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if fmt == "pcm":
        return (pcm * 32767.0).astype("<i2").tobytes()
    import soundfile as sf

    subtype = _FORMATS[fmt][1]
    buf = io.BytesIO()
    kwargs = {"format": _FORMATS[fmt][0]}
    if subtype:
        kwargs["subtype"] = subtype
    sf.write(buf, pcm, SR, **kwargs)
    return buf.getvalue()


def _wav_stream_header():
    return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16)
            + b"data" + struct.pack("<I", 0xFFFFFFFF))


def _same_language(a, b):
    return bool(_CJK.search(a)) == bool(_CJK.search(b))


def _join(a, b):
    return a + b if _CJK.search(a) else "%s %s" % (a, b)


def chunks(text):
    """Text split at sentence ends, a short piece merged into its neighbour of the same language."""
    parts, buf = [], ""
    for piece in _SENTENCE_END.split(text.strip()):
        piece = (piece or "").strip()
        if not piece:
            continue
        if buf and not _same_language(buf, piece):
            parts.append(buf)
            buf = ""
        buf = _join(buf, piece) if buf else piece
        if len(buf) >= _STREAM_MIN_CHARS:
            parts.append(buf)
            buf = ""
    if buf:
        if parts and len(buf) < _STREAM_MIN_CHARS and _same_language(parts[-1], buf):
            parts[-1] = _join(parts[-1], buf)
        else:
            parts.append(buf)
    return parts or [text.strip()]


def build_app(supports):
    app = FastAPI(title="audio-kokoro (Kokoro-82M on PyTorch)")
    mount_metrics(app)

    register(app, model_name=MODEL_NAME, module="kokoro", served=supports, repo=MODEL_REPO,
             is_ready=lambda: _state["ready"], error=lambda: _state["error"], task_api=True,
             model_format="pytorch", sample_rate=SR)

    _args.warn_unclaimed(log)

    def _require_ready():
        if not _state["ready"]:
            raise HTTPException(status_code=503, detail=_state["error"] or "engine not ready")

    def _headers(fmt):
        return {"X-Audio-Model": MODEL_NAME, "X-Audio-Mode": "tts", "X-Audio-Format": fmt,
                "X-Audio-Sample-Rate": str(SR)}

    def _check(payload):
        """Validate the OpenAI body and settle text, format, voice and speed."""
        text = str(payload.get("input") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="input (the text to speak) is required")
        fmt = str(payload.setdefault("response_format", "wav")).strip().lower()
        payload["response_format"] = fmt
        if fmt not in _FORMATS:
            raise HTTPException(status_code=400, detail="response_format must be one of %s"
                                                       % ", ".join(sorted(_FORMATS)))
        voice = str(payload.get("voice") or DEFAULT_VOICE).strip()
        if voice not in _state["voices"]:
            raise HTTPException(status_code=400,
                                detail="unknown voice %r; see GET /v1/audio/voices" % voice)
        if payload.get("ref_audio") or payload.get("instructions"):
            raise HTTPException(status_code=400,
                                detail="%s speaks its preset voices only; reference audio and "
                                       "voice instructions cannot be honoured. Pick a voice from "
                                       "GET /v1/audio/voices." % MODEL_NAME)
        try:
            speed = float(payload.get("speed") or 1.0)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="speed must be a number")
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise HTTPException(status_code=400, detail="speed must be within %.2f..%.1f"
                                                       % SPEED_RANGE)
        return text, fmt, voice, speed

    async def _stream_response(text, fmt, voice, speed):
        if fmt not in ("pcm", "wav"):
            raise HTTPException(status_code=400,
                                detail="stream supports response_format pcm or wav; %s only exists "
                                       "as a whole file" % fmt)
        parts = chunks(text)
        # Status and headers go out with the first audio, so a reply with nothing to say must be
        # refused before then.
        first = np.zeros(0, dtype=np.float32)
        while parts and not len(first):
            first = await asyncio.to_thread(_synthesize_blocking, parts.pop(0), voice, speed)
        if not len(first):
            raise HTTPException(status_code=422, detail=UNSPEAKABLE)

        async def body():
            if fmt == "wav":
                yield _wav_stream_header()
            yield _encode(first, "pcm")
            for part in parts:
                audio = await asyncio.to_thread(_synthesize_blocking, part, voice, speed)
                yield _encode(audio, "pcm")

        return StreamingResponse(body(), media_type=_FORMATS[fmt][2], headers=_headers(fmt))

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        _require_ready()
        try:
            payload = dict(await request.json())
        except Exception:
            raise HTTPException(status_code=400,
                                detail="body must be JSON in the OpenAI /v1/audio/speech shape")
        text, fmt, voice, speed = _check(payload)
        if payload.get("stream"):
            return await _stream_response(text, fmt, voice, speed)

        def _work(ctx):
            ctx.progress(ratio=0.0, stage="synthesis")
            audio = _speak(text, voice, speed)
            ctx.meter(output_seconds=seconds(audio, SR))
            out = _encode(audio, fmt)
            ctx.progress(ratio=1.0, stage="done")
            return tasks.Binary(out, _FORMATS[fmt][2], suffix="." + fmt, headers=_headers(fmt))

        return await tasks.dispatch(request.query_params.get("async"), "tts", MODEL_NAME, _work,
                                    fail="speech synthesis failed")

    @app.post("/v1/audio/speech/batch")
    async def speech_batch(request: Request):
        _require_ready()
        try:
            payload = dict(await request.json())
        except Exception:
            raise HTTPException(status_code=400,
                                detail="body must be JSON for /v1/audio/speech/batch")
        items = payload.get("items")
        if not isinstance(items, list) or not items or len(items) > 32:
            raise HTTPException(status_code=400, detail="items must be a non-empty array (1–32)")
        shared = {k: v for k, v in payload.items() if k != "items"}
        rows = []
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                raise HTTPException(status_code=400, detail="items[%d] must be an object" % i)
            row = dict(shared)
            row.update(item)
            row.pop("stream", None)
            rows.append(_check(row))

        def _work(ctx):
            n = len(rows)
            ctx.progress(ratio=0.0, stage="batch", done=0, total=n)
            out = []
            for i, (text, fmt, voice, speed) in enumerate(rows):
                audio = _speak(text, voice, speed)
                ctx.meter(output_seconds=seconds(audio, SR))
                out.append({"index": i, "format": fmt, "sample_rate": SR,
                            "audio": base64.b64encode(_encode(audio, fmt)).decode("ascii")})
                ctx.progress(ratio=(i + 1) / n, stage="batch", done=i + 1, total=n)
            return {"model": MODEL_NAME, "items": out}

        return await tasks.dispatch(request.query_params.get("async"), "tts", MODEL_NAME, _work,
                                    fail="speech batch failed")

    @app.get("/v1/audio/voices")
    def voices_list():
        _require_ready()
        return JSONResponse({"model": MODEL_NAME,
                             "voices": [{"id": v} for v in _state["voices"]]})

    return app


def run(supports):
    # The XPU warm-up compiles ~950 conv primitives (about 20 s on an Arc Pro B70).
    _runtime.serve(supports, _boot, build_app, "kokoro", timeout_s=1800.0)

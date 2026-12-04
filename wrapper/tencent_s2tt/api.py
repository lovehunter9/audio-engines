"Existing S2S routes carrying translation text, without synthesized audio."

import asyncio
from contextlib import asynccontextmanager
import io
import json
import logging
import os
from types import SimpleNamespace
import wave

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from anyio import CancelScope

from wrapper import tasks
from wrapper.contract import EngineArgs, register
from wrapper.gpu import mount_metrics


def build_app(served=None, *, factory=None, family="tencent"):
    if served is not None and set(served) != {"audio_s2s"}:
        raise ValueError("Only speech translation is supported")
    args = EngineArgs()
    options = SimpleNamespace(
        cache=args.text("--cache-dir", "/data/s2st"),
        model=args.text(
            "--translation-model",
            "/data/s2st/assets/Tencent_GGUF/Hy-SimulMT-30B-A3B-Q4_K_M.gguf",
        ),
        metadata=args.text("--translation-metadata", "/data/s2st/assets/Tencent_meta"),
        vad=args.text("--vad-model", "/data/s2st/assets/Tencent_VAD"),
        n_cpu_moe=int(args.text("--n-cpu-moe", "0")),
    )
    is_youdao = family == "youdao"
    model = os.environ.get(
        "MODEL_NAME",
        "youdao/Confucius4-Q5_K_M" if is_youdao else "tencent/Hy-SimulMT-Q4_K_M",
    )
    state = {"backend": None, "fault": None, "loop": None}
    if factory is None:
        from .backend import Backend

        factory = Backend

    @asynccontextmanager
    async def lifespan(app):
        state["loop"] = asyncio.get_running_loop()
        backend = factory(options)
        state["backend"] = backend

        async def load():
            try:
                await backend.start()
            except Exception as error:
                state["fault"] = str(error)
                logging.getLogger(__name__).exception(
                    "Tencent translator startup failed"
                )

        loading = asyncio.create_task(load())
        try:
            yield
        finally:
            loading.cancel()
            await asyncio.gather(loading, return_exceptions=True)
            await backend.close()

    app = FastAPI(
        title=("Confucius4" if is_youdao else "Hy-SimulMT")
        + " realtime speech translation to text",
        lifespan=lifespan,
    )

    def ready():
        return bool(
            state["backend"] and not state["fault"] and state["backend"].is_ready()
        )

    def health_error():
        return state["fault"] or getattr(state["backend"], "health_error", None)

    def available():
        if not ready():
            raise HTTPException(503, health_error() or "Translator is loading")

    def direction(value):
        if value not in ("zh2en", "en2zh"):
            raise ValueError("direction must be zh2en or en2zh")
        return value

    register(
        app,
        model_name=model,
        module=family + "_s2tt",
        served=["audio_s2s"],
        is_ready=ready,
        error=health_error,
        task_api=True,
        repo="youdao/Confucius4-T3PO-GGUF"
        if is_youdao
        else "tencent/Hy-SimulMT-30B-A3B-GGUF",
        model_format="gguf",
        quantization="Q5_K_M" if is_youdao else "Q4_K_M",
    )
    mount_metrics(app, nvml_fallback=True, torch_probe=False)

    @app.middleware("http")
    async def capacity(request, call_next):
        response = await call_next(request)
        if request.url.path == "/v1/models":
            response.headers["x-s2st-source-gated-prepare"] = "1"
            response.headers["x-s2st-session-warmup"] = "1"
            response.headers["x-s2st-session-active"] = str(
                int(bool(state["backend"] and state["backend"].lock.locked()))
            )
            response.headers["x-s2st-recovering"] = str(
                int(bool(getattr(state["backend"], "health_error", None)))
            )
        return response

    async def finished(
        chunks, selected, emit, context=None, transport="http", prepared=False
    ):
        backend = state["backend"]
        result = await backend.translate(
            chunks, selected, emit, context, transport, prepared=prepared
        )
        done = {
            "type": "done",
            "translation": result["translation"],
            "source_samples": result["source_samples"],
            "output_type": "text",
            "result": result,
        }
        await emit(done)
        return done

    @app.post("/v1/audio/translations")
    async def translate_file(
        file: UploadFile = File(...),
        direction_: str = Form("zh2en", alias="direction"),
        stream: bool = Form(False),
        async_: str = Query("0", alias="async"),
    ):
        available()
        selected = direction(direction_)
        data = await file.read(96 * 1024**2 + 1)
        await file.close()
        if len(data) > 96 * 1024**2:
            raise HTTPException(413, "Source file is too large")
        try:
            with wave.open(io.BytesIO(data), "rb") as reader:
                if (
                    reader.getnchannels(),
                    reader.getsampwidth(),
                    reader.getframerate(),
                ) != (1, 2, 16000):
                    raise ValueError("Expected mono PCM16 WAV at 16000Hz")
                count = reader.getnframes()
                pcm = reader.readframes(count)
                if not count or len(pcm) != count * 2:
                    raise ValueError("Empty or truncated source")
        except (ValueError, wave.Error, EOFError) as error:
            raise HTTPException(400, str(error)) from error

        async def chunks():
            for at in range(0, len(pcm), 3200):
                yield pcm[at : at + 3200]

        if stream and not tasks.truthy(async_):
            queue = asyncio.Queue(maxsize=32)

            async def emit(event):
                await queue.put(event)

            async def work():
                try:
                    await finished(chunks(), selected, emit)
                except Exception as error:
                    await emit({"type": "error", "message": str(error)})
                finally:
                    await queue.put(None)

            async def response():
                running = asyncio.create_task(work())
                try:
                    while True:
                        event = await queue.get()
                        if event is None:
                            break
                        yield json.dumps(event, ensure_ascii=False) + "\n"
                finally:
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)

            return StreamingResponse(response(), media_type="application/x-ndjson")

        def work(context):
            async def discard(event):
                pass

            future = asyncio.run_coroutine_threadsafe(
                finished(chunks(), selected, discard, context), state["loop"]
            )
            try:
                return future.result()
            finally:
                if not future.done():
                    future.cancel()

        return await tasks.dispatch(
            async_, "audio_s2s", model, work, fail="Translation failed"
        )

    @app.websocket("/v1/audio/translations/stream")
    async def live(socket: WebSocket):
        await socket.accept()
        queue = asyncio.Queue(maxsize=64)
        worker = monitor = receiving = preparing = None
        preparation = None
        pending = []
        closed = False

        async def emit(event):
            if not closed:
                await socket.send_json(event)

        async def chunks():
            while True:
                block = await queue.get()
                if block is None:
                    return
                yield block

        async def resources():
            while True:
                await emit(
                    {
                        "type": "metrics",
                        "gpu": await asyncio.to_thread(
                            state["backend"].resources.sample
                        ),
                    }
                )
                await asyncio.sleep(2)

        try:
            available()
            init = await asyncio.wait_for(socket.receive_json(), 30)
            selected = direction(init.get("direction", "zh2en"))
            if (
                init.get("sample_rate", 16000) != 16000
                or init.get("format", "pcm_s16le") != "pcm_s16le"
            ):
                raise ValueError("Live input requires mono PCM16 at 16000Hz")
            preparing = asyncio.create_task(state["backend"].prepare(selected))
            while not preparing.done():
                receiving = asyncio.create_task(socket.receive())
                done, _ = await asyncio.wait(
                    (receiving, preparing), return_when=asyncio.FIRST_COMPLETED
                )
                if receiving in done:
                    packet = receiving.result()
                    if packet["type"] == "websocket.disconnect":
                        return
                    if len(pending) >= 64:
                        raise ValueError(
                            "Input arrived before preparation and exceeded the queue limit"
                        )
                    pending.append(packet)
                else:
                    receiving.cancel()
                    await asyncio.gather(receiving, return_exceptions=True)
                receiving = None
            preparation = await preparing
            await emit(
                {
                    "type": "ready",
                    "sample_rate": 16000,
                    "format": "pcm_s16le",
                    "output_type": "text",
                    "warmup_complete": True,
                    "preparation_seconds": preparation["seconds"],
                }
            )
            monitor = asyncio.create_task(resources())
            while True:
                if pending:
                    packet = pending.pop(0)
                else:
                    receiving = asyncio.create_task(socket.receive())
                    if worker:
                        done, _ = await asyncio.wait(
                            (receiving, worker), return_when=asyncio.FIRST_COMPLETED
                        )
                        if worker in done:
                            await worker
                            break
                    packet = await receiving
                if packet["type"] == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    pcm = packet["bytes"]
                    if not pcm or len(pcm) % 2:
                        raise ValueError("Expected nonempty mono PCM16 bytes")
                    if worker is None:
                        worker = asyncio.create_task(
                            finished(
                                chunks(), selected, emit, transport="ws", prepared=True
                            )
                        )
                    await queue.put(pcm)
                else:
                    value = json.loads(packet.get("text") or "{}")
                    if value.get("type") == "direction" and worker is None:
                        selected = direction(value.get("direction"))
                    elif value == {"type": "end"}:
                        if worker is None:
                            worker = asyncio.create_task(
                                finished(
                                    chunks(),
                                    selected,
                                    emit,
                                    transport="ws",
                                    prepared=True,
                                )
                            )
                        await queue.put(None)
                        await worker
                        break
                    else:
                        raise ValueError(
                            "Expected PCM bytes, initial direction or one end record"
                        )
        except WebSocketDisconnect:
            pass
        except asyncio.CancelledError:
            pass
        except Exception as error:
            try:
                busy = "busy" in str(error).lower()
                await emit(
                    {
                        "type": "error",
                        "code": "translator_busy" if busy else "translation_error",
                        "message": "模型正在被另一个翻译会话使用，请结束该会话后重试。"
                        if busy
                        else str(error),
                    }
                )
            except (RuntimeError, WebSocketDisconnect):
                pass
        finally:
            closed = True
            with CancelScope(shield=True):
                for task in (worker, monitor, receiving, preparing):
                    if task:
                        task.cancel()
                await asyncio.gather(
                    *(task for task in (worker, monitor, receiving, preparing) if task),
                    return_exceptions=True,
                )
                if (
                    preparation is None
                    and preparing
                    and not preparing.cancelled()
                    and preparing.exception() is None
                ):
                    preparation = preparing.result()
                if preparation is not None:
                    await state["backend"].release_preparation(preparation)
                try:
                    await socket.close()
                except (RuntimeError, WebSocketDisconnect, asyncio.CancelledError):
                    pass

    return app

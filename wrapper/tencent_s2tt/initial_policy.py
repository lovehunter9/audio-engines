import dataclasses
import re
from dataclasses import replace
from simulinfer.config import response_chunk_ms


def session_settings(
    settings, use_vad, response_mode=None, model_type=None, *, transport=None
):
    if response_mode is not None:
        chunk_ms = response_chunk_ms(response_mode)
        if model_type and settings.models[model_type].backend == "service":
            raise ValueError("上游service控制分块，不能通过本服务设置response_mode")
        settings = replace(settings, chunk_ms=chunk_ms)
    if use_vad:
        model = settings.models.get(model_type) if model_type else None
        local_model = model is None or model.backend in {"vllm"}
        if (
            transport == "ws"
            and local_model
            and settings.vad_mode in {"silero", "firered"}
        ):
            options = {"audio_mode": settings.ws_audio_mode, "default_vad": True}
            if settings.ws_audio_mode == "noise_resistant":
                options.update(
                    st_crop_speech=True,
                    post_speech_silence_mode="passthrough",
                    vad_preroll_enabled=False,
                )

            if model is not None:
                options.update(
                    models={model_type: model},
                    model_endpoints=(),
                    default_model_type=model_type,
                )
            settings = replace(settings, **options)
        return settings
    return replace(
        settings,
        default_vad=False,
        audio_mode="standard",
        vad_mode="off",
        st_vad_mode="off",
        st_crop_speech=False,
        st_short_speech_guard=False,
        post_speech_silence_mode="passthrough",
    )


def install_initial_policy(app, settings):
    if (settings.st_wait_chunks, settings.chunk_ms, settings.first_chunk_ms) != (
        4,
        1600,
        1600,
    ):
        raise ValueError("Initial-only policy requires the four-chunk 1600ms settings")
    original_settings, original_session = app.session_settings, app.VLLMSession
    initial_wait_chunks = 1

    def request_settings(
        settings, use_vad, response_mode=None, model_type=None, *, transport=None
    ):
        selected = original_settings(
            settings, use_vad, response_mode, model_type, transport=transport
        )
        return (
            dataclasses.replace(selected, st_wait_chunks=initial_wait_chunks)
            if transport == "ws"
            else selected
        )

    class InitialSession(original_session):
        def __init__(self, model, selected, mode, direction, http=None):
            self.initial_pending = (
                selected.st_wait_chunks == initial_wait_chunks and direction == "en-zh"
            )
            self.initial_text = ""
            self.align_pending = False
            if self.initial_pending:
                selected = dataclasses.replace(selected, chunk_ms=800)
            if (
                selected.st_wait_chunks == initial_wait_chunks
                and not self.initial_pending
            ):
                selected = dataclasses.replace(selected, st_wait_chunks=4)
            super().__init__(model, selected, mode, direction, http)

        async def step(self, samples, valid, *, final=False):
            event = await super().step(samples, valid, final=final)
            if self.align_pending:
                self.settings = dataclasses.replace(self.settings, chunk_ms=1600)
                self.api.settings = self.settings
                self.align_pending = False
            elif self.initial_pending:
                if event.get("action") == "EMIT":
                    self.initial_text += event.get("text", "")
                units = len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]", self.initial_text))
                if units >= 4 or self.cursor >= 128000 or final:
                    remaining = (-self.cursor) % 25600
                    chunk_ms = remaining // 16 if remaining and not final else 1600
                    self.settings = dataclasses.replace(
                        self.settings,
                        st_wait_chunks=4,
                        first_chunk_ms=1600,
                        chunk_ms=chunk_ms,
                    )
                    self.api.settings = self.settings
                    self.initial_pending = False
                    self.align_pending = chunk_ms != 1600
            return event

    app.session_settings, app.VLLMSession = request_settings, InitialSession

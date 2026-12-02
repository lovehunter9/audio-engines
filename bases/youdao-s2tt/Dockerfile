ARG SOURCE_IMAGE
FROM ${SOURCE_IMAGE}
ARG VERSION=dev
ARG COMMIT=unknown
USER root
RUN cp -aL /opt/audio-locked /opt/youdao-text-runtime && cp -aL /app/wrapper/s2st/gpu-client /opt/youdao-s2tt-gpu-client && rm -rf /app/wrapper /opt/audio-locked && mv /opt/youdao-text-runtime /opt/audio-locked && rm -rf /opt/audio-locked/ming-native /opt/audio-locked/common/frozen_s2st /opt/venvs/ming-overlay && rm -f /opt/audio-locked/common/frozen_ming_sink.py /opt/audio-locked/common/ming_independent_fragment_worker.py /opt/audio-locked/common/warm_frozen_ming.py /opt/audio-locked/youdao/ming_services.py && rm -f /opt/venvs/frontend/lib/python3.12/site-packages/locked-s2st.pth
COPY wrapper /app/wrapper
COPY bases/youdao-s2tt/upstream_services.py /opt/audio-locked/youdao/upstream_services.py
COPY bases/youdao-s2tt/validate_runtime.py /opt/validate-youdao-text.py
COPY bases/youdao-s2tt/session_prepare.py /opt/audio-locked/youdao/session_prepare.py
COPY bases/youdao-s2tt/patch_session_prepare.py /opt/patch-session-prepare.py
RUN /opt/venvs/frontend/bin/python /opt/patch-session-prepare.py /opt/audio-locked/youdao/r2t2_ws_capacity.py
COPY bases/youdao-s2tt/speech_timing.py /opt/audio-locked/youdao/speech_timing.py
COPY bases/youdao-s2tt/patch_speech_timing.py /opt/patch-speech-timing.py
RUN /opt/venvs/frontend/bin/python /opt/patch-speech-timing.py /opt/audio-locked/youdao
COPY bases/youdao-s2tt/patch_vllm_sleep.py /opt/patch-vllm-sleep.py
RUN /opt/venvs/frontend/bin/python /opt/patch-vllm-sleep.py /opt/venvs/youdao-asr/lib/python3.12/site-packages
COPY bases/tencent-s2tt/ggml_allocations.c bases/tencent-s2tt/verify_allocator_probe.py /opt/allocator-probe/
RUN /opt/venvs/frontend/bin/python /opt/allocator-probe/verify_allocator_probe.py --output /opt/ggml-allocations.so && rm -rf /opt/allocator-probe
COPY bases/youdao-s2tt/worker_memory.py bases/youdao-s2tt/patch_worker_memory.py /opt/worker-probe/
RUN /opt/venvs/frontend/bin/python /opt/worker-probe/patch_worker_memory.py /opt/venvs/youdao-asr/lib/python3.12/site-packages && rm -rf /opt/worker-probe
RUN /opt/venvs/frontend/bin/python /opt/validate-youdao-text.py
RUN mkdir -p /app/wrapper/s2st && ln -s /opt/youdao-s2tt-gpu-client /app/wrapper/s2st/gpu-client
ENV AUDIO_BASE=youdao-s2tt PYTHONPATH=/app PYTHONUNBUFFERED=1 ENGINE_PORT=8000
LABEL org.opencontainers.image.title=audio-youdao-s2tt org.opencontainers.image.version=${VERSION} org.opencontainers.image.revision=${COMMIT}
WORKDIR /app
CMD ["audio-python", "-m", "wrapper.app"]

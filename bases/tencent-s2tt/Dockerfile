ARG SOURCE_IMAGE
FROM ${SOURCE_IMAGE}
ARG VERSION=dev
ARG COMMIT=unknown
ARG BUILD_DATE=unknown
USER root
RUN cp -a /app/wrapper/s2st/gpu-client /opt/tencent-s2tt-gpu-client && rm -rf /app/wrapper /opt/audio-locked && rm -f /opt/venvs/frontend/lib/python3.12/site-packages/locked-s2st.pth
COPY wrapper /app/wrapper
COPY bases/tencent-s2tt/ggml_allocations.c bases/tencent-s2tt/verify_allocator_probe.py /opt/allocator-probe/
RUN /opt/venvs/frontend/bin/python /opt/allocator-probe/verify_allocator_probe.py --output /opt/ggml-allocations.so && rm -rf /opt/allocator-probe
RUN mkdir -p /app/wrapper/tencent_s2tt/vendor/simulinfer/models /app/wrapper/s2st /opt/venvs/frontend/lib/python3.12/site-packages/simulst_mm/model && ln -s /opt/tencent-s2tt-gpu-client /app/wrapper/s2st/gpu-client && ln -sfn /app/wrapper/tencent_s2tt/vendor/simulst_mm/model/processing.py /opt/venvs/frontend/lib/python3.12/site-packages/simulst_mm/model/processing.py && chown 1000:1000 /app/wrapper/tencent_s2tt/vendor/simulinfer/models
ENV AUDIO_BASE=tencent-s2tt PYTHONPATH=/app PYTHONUNBUFFERED=1 ENGINE_PORT=8000
LABEL org.opencontainers.image.title=audio-tencent-s2tt org.opencontainers.image.version=${VERSION} org.opencontainers.image.revision=${COMMIT} org.opencontainers.image.created=${BUILD_DATE}
WORKDIR /app
CMD ["audio-python", "-m", "wrapper.app"]

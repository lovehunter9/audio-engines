ARG SOURCE_IMAGE
FROM ${SOURCE_IMAGE}
ARG VERSION=dev
ARG COMMIT=unknown
USER root
RUN cp -a /app/wrapper/s2st/gpu-client /opt/youdao-s2tt-gpu-client && rm -rf /app/wrapper /opt/audio-locked/ming-native /opt/audio-locked/common/frozen_s2st /opt/venvs/ming-overlay && find /opt/audio-locked -iname '*ming*' -type f -delete && rm -f /opt/venvs/frontend/lib/python3.12/site-packages/locked-s2st.pth
COPY wrapper /app/wrapper
COPY bases/youdao-s2tt/upstream_services.py /opt/audio-locked/youdao/upstream_services.py
RUN mkdir -p /app/wrapper/s2st && ln -s /opt/youdao-s2tt-gpu-client /app/wrapper/s2st/gpu-client
ENV AUDIO_BASE=youdao-s2tt PYTHONPATH=/app PYTHONUNBUFFERED=1 ENGINE_PORT=8000
LABEL org.opencontainers.image.title=audio-youdao-s2tt org.opencontainers.image.version=${VERSION} org.opencontainers.image.revision=${COMMIT}
WORKDIR /app
CMD ["audio-python", "-m", "wrapper.app"]

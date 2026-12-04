ARG SOURCE_IMAGE
FROM $SOURCE_IMAGE AS original
FROM original AS prepared
ARG FAMILY
COPY wrapper /app/wrapper
COPY bases/s2tt-runtime /tmp/s2tt-runtime
RUN --mount=type=bind,from=original,source=/opt/venvs,target=/baseline-venvs,ro /opt/venvs/frontend/bin/python /tmp/s2tt-runtime/repack.py --family "$FAMILY" \
    && printf '#!/bin/sh\nexec /opt/venvs/frontend/bin/python "$@"\n' > /usr/local/bin/audio-python \
    && chmod 755 /usr/local/bin/audio-python && rm -rf /tmp/s2tt-runtime

FROM docker.io/nvidia/cuda:13.0.3-base-ubuntu24.04
ARG FAMILY
ARG VERSION
ARG COMMIT
ARG BUILD_DATE
COPY --from=prepared / /
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_NO_CACHE_DIR=1 \
    AUDIO_BASE=$FAMILY-s2tt PYTHONPATH=/app ENGINE_PORT=8000
LABEL org.opencontainers.image.title="audio-$FAMILY-s2tt" \
    org.opencontainers.image.version=$VERSION org.opencontainers.image.revision=$COMMIT \
    org.opencontainers.image.created=$BUILD_DATE
WORKDIR /app
CMD ["audio-python", "-m", "wrapper.app"]

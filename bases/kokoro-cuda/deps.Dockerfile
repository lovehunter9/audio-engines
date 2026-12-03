FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN set -eux; \
    echo "torch==$(python3 -c 'import torch; print(torch.__version__)')" > /tmp/torch.txt; \
    python3 -m pip install --no-cache-dir --root-user-action=ignore -c /tmp/torch.txt \
        "kokoro==0.9.4" "misaki[en,zh]==0.9.4" "transformers>=5.6,<6" \
        "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
        "fastapi>=0.115" "uvicorn>=0.30" httpx python-multipart soundfile nvidia-ml-py; \
    rm -f /tmp/torch.txt; \
    ln -sf "$(command -v python3)" /usr/local/bin/audio-python; \
    python3 -c "import torch,spacy,kokoro; from misaki import en,espeak,zh; assert torch.version.cuda; spacy.load('en_core_web_sm'); g=en.G2P(trf=False,british=False,fallback=espeak.EspeakFallback(british=False)); assert g('Hello')[0]; assert zh.ZHG2P(version='1.1',en_callable=lambda t:g(t)[0])('正在查找OpenAI的最新新闻。')[0]; print('torch',torch.__version__,'kokoro',kokoro.__version__)"
LABEL org.opencontainers.image.title="audio-kokoro-cuda-deps"

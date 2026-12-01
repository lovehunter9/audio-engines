# audio-kokoro-xpu deps: Kokoro-82M v1.1-zh on the diarasr-xpu runtime (PyTorch 2.15 XPU, NEO,
# Level Zero), for discrete Intel Arc. The same torch runs on CPU when no card is mounted.
#
# misaki fetches the spaCy English pipeline on first use; it is installed here so the engine
# never reaches the network after llm-init has fetched the weights. espeak-ng comes with
# espeakng-loader, a misaki[en] dependency, for words outside misaki's lexicon. misaki[zh]
# (jieba, pypinyin, cn2an) is the Mandarin G2P; English words inside Chinese go to the English one.
FROM docker.io/beclab/audio-diarasr-xpu:deps-1f1bcce12d33-amd64

ENV ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384

RUN set -eux; \
    echo "torch==$(python3 -c 'import torch; print(torch.__version__)')" > /tmp/torch.txt; \
    python3 -m pip install --no-cache-dir --root-user-action=ignore -c /tmp/torch.txt \
        "kokoro==0.9.4" "misaki[en,zh]==0.9.4" \
        "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"; \
    rm -f /tmp/torch.txt; \
    ! python3 -m pip list 2>/dev/null | grep -i '^nvidia-'; \
    python3 -c "\
import torch, spacy, kokoro, espeakng_loader; \
from misaki import en, espeak, zh; \
assert torch.version.cuda is None and getattr(torch.version, 'xpu', None), torch.__version__; \
spacy.load('en_core_web_sm'); \
g = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False)); \
assert g('Lares')[0], 'misaki produced no phonemes'; \
z = zh.ZHG2P(version='1.1', en_callable=lambda t: g(t)[0]); \
assert z('正在查找OpenAI的最新新闻。')[0], 'misaki zh produced no phonemes'; \
print('torch', torch.__version__, 'kokoro', kokoro.__version__)"

LABEL org.opencontainers.image.title="audio-kokoro-xpu-deps"

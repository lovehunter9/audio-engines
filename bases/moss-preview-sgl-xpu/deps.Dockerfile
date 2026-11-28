# audio-moss-preview-sgl-xpu deps: the diarasr-sgl-xpu runtime (SGLang v0.5.23 on PyTorch XPU) plus
# what SGLang's NGRAM speculative decoding imports at startup and the XPU wheel set leaves out.
#
# The model itself is not installed here: it is the out-of-tree package in wrapper/sglang_ext,
# which the wrapper hands to the SGLang child through SGLANG_EXTERNAL_MODEL_PACKAGE.
FROM docker.io/beclab/audio-diarasr-sgl-xpu:deps-41ae67099f80-amd64

RUN set -eux; \
    uv pip install --no-deps apache-tvm-ffi==0.1.16; \
    python3 -c "import tvm_ffi, librosa, soundfile, sglang; print('sglang', sglang.__version__)"

LABEL org.opencontainers.image.title="audio-moss-preview-sgl-xpu-deps"

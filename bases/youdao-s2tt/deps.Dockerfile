ARG CUDA_VERSION=13.0.3
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS native
ARG SOURCE_REF=ad6c66839af3c5646fba8c6c2e2087a1e4e38948
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates cmake ninja-build python3 g++ && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src && git remote add origin https://github.com/ggml-org/llama.cpp.git && git fetch -q --depth 1 origin ${SOURCE_REF} && git checkout -q FETCH_HEAD && rm -rf .git
COPY bases/youdao-s2tt/patches /patches
RUN cd /src && git apply --unidiff-zero /patches/min_tokens.patch
RUN ln -s libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CUDA_COMPRESSION_MODE=size '-DCMAKE_CUDA_ARCHITECTURES=86;89;90;120' '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs' -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build /build --target llama-ui-assets --parallel 1 \
    && cmake --build /build --target llama-server --parallel 4 \
    && mkdir /native && cp /build/bin/llama-server /native/llama-server \
    && cp -a /build/bin/lib*.so* /native/ && cp /src/LICENSE /native/LICENSE \
    && strip --strip-unneeded /native/llama-server /native/*.so*

FROM docker.io/beclab/vgpu_builder@sha256:ed2d0911d56dd663ee524e03a797f0cc18a3b4a59cc0d0aa9db16f6fe83f96ae AS gpu-client

ARG CUDA_VERSION
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-dev python3-pip python3-venv gcc g++ ffmpeg libsndfile1 ca-certificates libnuma1 git && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venvs/frontend
COPY bases/youdao-s2tt/requirements.txt /tmp/requirements.txt
RUN /opt/venvs/frontend/bin/python -m pip install --no-cache-dir 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/venvs/frontend/bin/python -m pip install --no-cache-dir --no-deps 'torchaudio==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/venvs/frontend/bin/python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.txt
COPY --from=native /native /opt/youdao-native
COPY --from=gpu-client /vgpu/libvgpu.so /opt/audio-gpu-client/libvgpu.so
COPY bases/youdao-s2tt/patches /tmp/patches
COPY bases/youdao-s2tt/ggml_allocations.c /tmp/ggml_allocations.c
RUN cc -std=c11 -O2 -fPIC -shared -pthread /tmp/ggml_allocations.c -ldl -o /opt/ggml-allocations.so \
    && cc -shared -fPIC -O2 /tmp/patches/gpu_audit.c -o /opt/audio-gpu-client/client-audit.so \
    && /opt/venvs/frontend/bin/python /tmp/patches/install_client.py /opt/audio-gpu-client \
    && mkdir -p /opt/youdao-runtime && chown 1000:1000 /opt/youdao-runtime
ARG T3PO_REF=0ac9d0c806f8f139ebaa83d394ffbd5057ff3ae3
RUN git init -q /opt/youdao-source/T3PO && cd /opt/youdao-source/T3PO && git remote add origin https://github.com/netease-youdao/Confucius4-T3PO.git && git fetch -q --depth 1 origin ${T3PO_REF} && GIT_LFS_SKIP_SMUDGE=1 git checkout -q FETCH_HEAD && rm -rf .git \
    && python3 -m venv /opt/venvs/youdao-asr
COPY bases/youdao-s2tt/cuda-wheels.json /tmp/cuda-wheels.json
COPY bases/youdao-s2tt/requirements-asr.txt /tmp/requirements-asr.txt
RUN /opt/venvs/youdao-asr/bin/python /tmp/patches/install_asr.py /tmp/cuda-wheels.json \
    && /opt/venvs/youdao-asr/bin/python -m pip install --no-cache-dir --no-deps -r /tmp/requirements-asr.txt \
    && /opt/venvs/frontend/bin/python /tmp/patches/patch_vllm_sleep.py /opt/venvs/youdao-asr/lib/python3.12/site-packages \
    && /opt/venvs/frontend/bin/python /tmp/patches/patch_worker_memory.py /opt/venvs/youdao-asr/lib/python3.12/site-packages
RUN rm -rf /tmp/patches /tmp/requirements* /tmp/cuda-wheels.json /tmp/ggml_allocations.c && find /opt/venvs -type d -name __pycache__ -prune -exec rm -rf {} +

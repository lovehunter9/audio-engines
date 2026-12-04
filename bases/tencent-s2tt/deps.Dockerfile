ARG CUDA_VERSION=13.0.3
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS native
ARG SOURCE_REF=d38e66aac7bb18101f417338b795e4546a5a1a59
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates cmake ninja-build python3 g++ && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src && git remote add origin https://github.com/lihy715/llama.cpp.Hyv3Speech.git && git fetch -q --depth 1 origin ${SOURCE_REF} && git checkout -q FETCH_HEAD && rm -rf .git
COPY bases/tencent-s2tt/patches /patches
RUN cp /patches/native_entry.cpp /src/tools/mtmd/mtmd-cli.cpp && cp /patches/native_rpc.inc /src/tools/mtmd/native_rpc.inc && cp /patches/native_audio.cpp /src/tools/mtmd/mtmd-audio.cpp \
    && printf '\ntarget_include_directories(llama-mtmd-cli PRIVATE /src/vendor/nlohmann)\n' >> /src/tools/mtmd/CMakeLists.txt
RUN ln -s libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CUDA_COMPRESSION_MODE=size '-DCMAKE_CUDA_ARCHITECTURES=86;89;90;120' '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs' -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_HTML=OFF \
    && cmake --build /build --target llama-mtmd-cli --parallel 4 \
    && mkdir /native && cp /build/bin/llama-mtmd-cli /native/llama-mtmd-native-rpc \
    && cp -a /build/bin/lib*.so* /native/ && cp /src/LICENSE /native/LICENSE \
    && strip --strip-unneeded /native/llama-mtmd-native-rpc /native/*.so*

FROM docker.io/beclab/vgpu_builder@sha256:ed2d0911d56dd663ee524e03a797f0cc18a3b4a59cc0d0aa9db16f6fe83f96ae AS gpu-client

ARG CUDA_VERSION
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-dev python3-pip python3-venv gcc g++ ffmpeg libsndfile1 ca-certificates libnuma1 git && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venvs/frontend
COPY bases/tencent-s2tt/requirements.txt /tmp/requirements.txt
RUN /opt/venvs/frontend/bin/python -m pip install --no-cache-dir 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/venvs/frontend/bin/python -m pip install --no-cache-dir --no-deps 'torchaudio==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/venvs/frontend/bin/python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.txt
COPY --from=native /native /opt/tencent-native
COPY --from=gpu-client /vgpu/libvgpu.so /opt/audio-gpu-client/libvgpu.so
COPY bases/tencent-s2tt/patches /tmp/patches
COPY bases/tencent-s2tt/ggml_allocations.c /tmp/ggml_allocations.c
RUN cc -std=c11 -O2 -fPIC -shared -pthread /tmp/ggml_allocations.c -ldl -o /opt/ggml-allocations.so \
    && cc -shared -fPIC -O2 /tmp/patches/gpu_audit.c -o /opt/audio-gpu-client/client-audit.so \
    && /opt/venvs/frontend/bin/python /tmp/patches/install_client.py /opt/audio-gpu-client \
    && mkdir -p /opt/tencent-runtime && chown 1000:1000 /opt/tencent-runtime
RUN mkdir -p /app/wrapper/tencent_s2tt/vendor/simulinfer/models && chown 1000:1000 /app/wrapper/tencent_s2tt/vendor/simulinfer/models
RUN rm -rf /tmp/patches /tmp/requirements* /tmp/cuda-wheels.json /tmp/ggml_allocations.c && find /opt/venvs -type d -name __pycache__ -prune -exec rm -rf {} +

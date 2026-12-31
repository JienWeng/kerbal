# syntax=docker/dockerfile:1

# =============================================================================
# Stage 1: Build portable CPU llama-server with Kerbal architecture support
# =============================================================================
FROM debian:bookworm-slim AS builder

ARG LLAMA_CPP_COMMIT=43f93ee
ARG KERBAL_PATCH_URL=""

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Include kerbal-arch.patch from the build context when present (alongside kerbal-chat.jinja).
COPY kerbal-chat.jinja kerbal-arch.patch* /tmp/kerbal-ctx/

RUN git clone https://github.com/ggml-org/llama.cpp.git /src/llama.cpp \
    && cd /src/llama.cpp \
    && git checkout "${LLAMA_CPP_COMMIT}" \
    && if [ -f /tmp/kerbal-ctx/kerbal-arch.patch ]; then \
         git apply /tmp/kerbal-ctx/kerbal-arch.patch; \
       elif [ -n "${KERBAL_PATCH_URL}" ]; then \
         curl -fsSL "${KERBAL_PATCH_URL}" -o /tmp/kerbal-ctx/kerbal-arch.patch \
         && git apply /tmp/kerbal-ctx/kerbal-arch.patch; \
       else \
         echo "ERROR: kerbal-arch.patch not found in build context and KERBAL_PATCH_URL is unset." >&2; \
         echo "Copy kerbal-arch.patch into deploy/hf-space/ or pass --build-arg KERBAL_PATCH_URL=<url>." >&2; \
         exit 1; \
       fi \
    && cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX=ON \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=ON \
    && cmake --build build --target llama-server -j "$(nproc)" \
    && cp build/bin/llama-server /usr/local/bin/llama-server

# =============================================================================
# Stage 2: Slim non-root runtime image for Hugging Face Spaces (UID 1000)
# =============================================================================
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libcurl4 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

COPY --from=builder /usr/local/bin/llama-server /usr/local/bin/llama-server
COPY entrypoint.sh /app/entrypoint.sh
COPY kerbal-chat.jinja /app/kerbal-chat.jinja

RUN chmod +x /app/entrypoint.sh \
    && chown -R user:user /app

USER 1000
WORKDIR /app

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PORT=7860

EXPOSE 7860

ENTRYPOINT ["/app/entrypoint.sh"]

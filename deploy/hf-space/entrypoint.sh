#!/usr/bin/env bash
set -euo pipefail

KERBAL_GGUF_REPO="${KERBAL_GGUF_REPO:-JienWeng/kerbal-mini-500m-gguf}"
KERBAL_GGUF_FILE="${KERBAL_GGUF_FILE:-kerbal-mini-500m-tq2_0.gguf}"
KERBAL_GGUF_REVISION="${KERBAL_GGUF_REVISION:-main}"
KERBAL_MODEL_DIR="${KERBAL_MODEL_DIR:-/tmp/models}"
KERBAL_CTX_SIZE="${KERBAL_CTX_SIZE:-8192}"
KERBAL_THREADS="${KERBAL_THREADS:-$(nproc)}"
KERBAL_CHAT_TEMPLATE="${KERBAL_CHAT_TEMPLATE:-/app/kerbal-chat.jinja}"
PORT="${PORT:-7860}"

mkdir -p "${KERBAL_MODEL_DIR}"
MODEL_PATH="${KERBAL_MODEL_DIR}/${KERBAL_GGUF_FILE}"

if [ ! -s "${MODEL_PATH}" ]; then
    MODEL_URL="https://huggingface.co/${KERBAL_GGUF_REPO}/resolve/${KERBAL_GGUF_REVISION}/${KERBAL_GGUF_FILE}"
    echo "Downloading Kerbal GGUF from ${MODEL_URL} to ${MODEL_PATH}..."
    CURL_ARGS=(-fSL --retry 3 --retry-delay 2 -o "${MODEL_PATH}.tmp")
    if [ -n "${HF_TOKEN:-}" ]; then
        CURL_ARGS+=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    curl "${CURL_ARGS[@]}" "${MODEL_URL}"
    mv "${MODEL_PATH}.tmp" "${MODEL_PATH}"
fi

SERVER_ARGS=(
    --model "${MODEL_PATH}"
    --host 0.0.0.0
    --port "${PORT}"
    --ctx-size "${KERBAL_CTX_SIZE}"
    --threads "${KERBAL_THREADS}"
    --jinja
)

if [ -f "${KERBAL_CHAT_TEMPLATE}" ]; then
    SERVER_ARGS+=(--chat-template-file "${KERBAL_CHAT_TEMPLATE}")
fi

echo "Starting llama-server on 0.0.0.0:${PORT} (ctx=${KERBAL_CTX_SIZE}, threads=${KERBAL_THREADS})..."
exec llama-server "${SERVER_ARGS[@]}"

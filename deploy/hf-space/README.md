---
title: Kerbal 1.58-bit Ternary LLM
emoji: 🚀
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
hardware: cpu-basic
short_description: Zero-install CPU demo for Kerbal 1.58-bit GGUF models
pinned: false
license: apache-2.0
---

# Kerbal 1.58-bit — Hugging Face Space Demo

Zero-install CPU Docker template for serving **Kerbal** (`1.58-bit` hybrid Gated DeltaNet + GQA) GGUF models on Hugging Face Spaces using `llama.cpp`'s `llama-server`.

Out of the box, the Space exposes:
- **Built-in Web Chat UI** at `/`
- **OpenAI-compatible Chat Completions API** at `/v1/chat/completions`
- **Health endpoint** at `/health`

## 3-Step Deploy Guide

1. **Create a Docker Space on Hugging Face**
   - Visit [huggingface.co/new-space](https://huggingface.co/new-space), choose **Docker** (Blank template), and select `cpu-basic` hardware (2 vCPU, 16 GB RAM).
2. **Push this template to your Space**
   - Copy the contents of `deploy/hf-space/` (`README.md`, `Dockerfile`, `entrypoint.sh`, `kerbal-chat.jinja`) along with `kerbal-arch.patch` into your Space repository and push to `main`.
   - Alternatively, pass `--build-arg KERBAL_PATCH_URL=<raw-url-to-kerbal-arch.patch>` when building locally.
3. **Configure model environment variables (optional)**
   - In your Space **Settings → Variables and secrets**, set `KERBAL_GGUF_REPO` and `KERBAL_GGUF_FILE` to point to your GGUF artifact (defaults are pre-configured for `mini-500M` `TQ2_0`).
   - If your GGUF repository is private, add `HF_TOKEN` as a Space **Secret**.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `KERBAL_GGUF_REPO` | `JienWeng/kerbal-mini-500m-gguf` | Hugging Face repo ID containing the `.gguf` file |
| `KERBAL_GGUF_FILE` | `kerbal-mini-500m-tq2_0.gguf` | Filename of the GGUF artifact inside the repo |
| `KERBAL_GGUF_REVISION` | `main` | Git revision (branch, tag, or commit) to download from |
| `KERBAL_CTX_SIZE` | `8192` | Context window size passed to `llama-server --ctx-size` |
| `KERBAL_THREADS` | `$(nproc)` | CPU thread count passed to `llama-server --threads` |
| `KERBAL_CHAT_TEMPLATE` | `/app/kerbal-chat.jinja` | Path to Jinja chat template passed to `--chat-template-file` |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face access token for private repos |
| `PORT` | `7860` | Listening HTTP port (matches `app_port: 7860`) |

## Local Docker Test

```bash
docker build -t kerbal-hf-space deploy/hf-space
docker run --rm -p 7860:7860 \
  -e KERBAL_GGUF_REPO="JienWeng/kerbal-mini-500m-gguf" \
  -e KERBAL_GGUF_FILE="kerbal-mini-500m-tq2_0.gguf" \
  kerbal-hf-space
```

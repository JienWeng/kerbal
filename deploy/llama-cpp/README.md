# Kerbal `llama.cpp` Architecture Patch (`LLM_ARCH_KERBAL`)

This directory contains the self-contained patch that adds native `LLM_ARCH_KERBAL` (1.58-bit hybrid Gated DeltaNet + GQA + Double-Sparse ReLU² FFN) support to `ggml-org/llama.cpp`, along with the standard Kerbal chat template (`kerbal-chat.jinja`).

- **Upstream pinned commit:** `43f93ee` (`43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`, see [`UPSTREAM_COMMIT`](./UPSTREAM_COMMIT))
- **Patch file:** [`kerbal-arch.patch`](./kerbal-arch.patch)
- **Chat template:** [`kerbal-chat.jinja`](./kerbal-chat.jinja)

## 1. Clone & Apply Patch

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 43f93ee
git apply /path/to/kerbal/deploy/llama-cpp/kerbal-arch.patch
```

## 2. Build Instructions

### Linux (CPU)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-cli llama-server llama-bench -j"$(nproc)"
```

### Linux (CUDA)

Requires the NVIDIA CUDA Toolkit (`nvcc`):

```bash
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-cli llama-server llama-bench -j"$(nproc)"
```

### macOS Apple Silicon (Metal)

```bash
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-cli llama-server llama-bench -j"$(sysctl -n hw.ncpu)"
```

### Windows (CPU, MSVC / CMake)

```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-cli llama-server llama-bench --parallel
```

## 3. Running a Kerbal GGUF Model

### One-command launcher (`kerbal run`)

```bash
# Interactive chat from a Hugging Face repo spec
kerbal run JienWeng/kerbal-mini-500m-GGUF:tq2_0

# Local GGUF file with OpenAI-compatible HTTP server
kerbal run ./kerbal-mini-500m-tq2_0.gguf --serve --host 127.0.0.1 --port 8080

# Non-interactive single-turn prompt
kerbal run ./kerbal-mini-500m-tq2_0.gguf --prompt "Write a Python binary search."
```

### Direct `llama-cli` / `llama-server` invocation

```bash
./build/bin/llama-cli \
  -m /path/to/kerbal-mini-500m-tq2_0.gguf \
  -c 8192 \
  -ngl 99 \
  --jinja \
  --chat-template-file /path/to/kerbal/deploy/llama-cpp/kerbal-chat.jinja

./build/bin/llama-server \
  -m /path/to/kerbal-mini-500m-tq2_0.gguf \
  -c 8192 \
  -ngl 99 \
  --host 127.0.0.1 \
  --port 8080 \
  --jinja \
  --chat-template-file /path/to/kerbal/deploy/llama-cpp/kerbal-chat.jinja
```

## 4. Pre-built Release Binaries

Tagged releases (`llama-v*`) automatically build and publish cross-platform archives (`macos-arm64-metal`, `linux-x86_64-cpu`, `linux-x86_64-cuda`, `windows-x86_64-cpu`) with `SHA256SUMS` via [`.github/workflows/release-llama.yml`](../../.github/workflows/release-llama.yml).

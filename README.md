# Kerbal

A from-scratch 1.58-bit ternary LLM built for tiny weights, flat long-context memory, and fast local inference.

- **1.58-bit Hybrid Architecture:** 3:1 Gated DeltaNet + QK-Norm RoPE GQA + Double-Sparse `ReLU²` BitLinear FFN built natively on [`tritcore`](https://github.com/JienWeng/tritcore) (`v0.2.0`).
- **Tiny `.bitbin` Footprint:** `33–45 MB` for `nano-150M` with `int4`/`int8` tied embeddings — 8–10x smaller than BF16.
- **Flat `O(1)` Long-Context VRAM:** `32K` context in `597 MiB` on a 4 GB RTX 3050.

## Quickstart

### 1. Install

```bash
git clone https://github.com/JienWeng/kerbal.git && cd kerbal
pip install -e ".[dev]"
```

### 2. Chat or Serve a `.bitbin`

```bash
# Interactive streaming chat REPL
kerbal chat --model out/nano-150m.bitbin

# Local OpenAI (/v1/chat/completions) & Ollama (/api/chat) API server
kerbal serve --model out/nano-150m.bitbin --port 11435
```

### 3. Train & Export

```bash
# Prepare synthetic smoke shards (drop --synthetic for real HF datasets)
kerbal prepare-data --output-dir data/shards --max-tokens 100000 --synthetic

# Run MuonAdamW + WSD QAT pre-training
kerbal train --config configs/nano_150m.yaml --data-dir data/shards --output-dir out/nano-150m --max-steps 500

# Export SHA-256-verified .bitbin with int4 tied embeddings
kerbal export --checkpoint out/nano-150m/checkpoints/latest.pt --output out/nano-150m.bitbin --emb-dtype int4 --verify
```

## Model Tiers

| Tier | Config | Total Params | Non-Embedding | Layers (DeltaNet / GQA) | `d_model` |
| --- | --- | ---: | ---: | --- | ---: |
| `nano-150M` | [`configs/nano_150m.yaml`](configs/nano_150m.yaml) | 113.3M | 88.1M | 12 (9 / 3) | 768 |
| `mini-500M` | [`configs/mini_500m.yaml`](configs/mini_500m.yaml) | 450.8M | 408.9M | 20 (15 / 5) | 1280 |
| `base-1.5B` | [`configs/base_1_5b.yaml`](configs/base_1_5b.yaml) | 1339.4M | 1272.3M | 24 (18 / 6) | 2048 |

*Counts are unique parameters with tied input/output embeddings deduplicated (`vocab_size = 32768`).*

### Verified Real-Silicon Highlights

- **Checkpoint size:** `33.5–45.4 MB` `.bitbin` for `nano-150M` (`int4` / `int8` tied embeddings, 8–10x smaller than BF16)
- **Long-context VRAM:** Flat `597 MiB` at `32K` context on a 4 GB RTX 3050
- **Training throughput:** `76k tok/s` QAT pre-training on a 96 GB Blackwell G4

## Docs & License

- Architecture, data mix, SFT, full CLI reference, Colab GPU verification, and testing: [`docs/guide.md`](docs/guide.md)
- Licensed under the [Apache License 2.0](LICENSE).

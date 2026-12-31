# Kerbal Architecture, Training & CLI Guide

## Architecture

Kerbal is a from-scratch 1.58-bit ternary Hybrid LLM built natively on [`tritcore`](https://github.com/JienWeng/tritcore) (`v0.2.0`):

- **3:1 Hybrid Sequence Mixer:** 3 `GatedDeltaNet` layers (O(1) recurrent state, chunked WY parallel forward) per 1 QK-Norm RoPE `GQAAttention` layer (25% KV cache).
- **Ternary FFN & Normalization:** `SubLN` + `RMSNorm` + gated Double-Sparse `ReLU²` `KerbalBitLinear` FFN.
- **Packed `.bitbin` Checkpoints:** SHA-256-verified binary format using `T5_160` storage with automatic runtime transcoding to `BP2_200`, plus optional `bf16` / `int8` / `int4` tied embedding quantization (`--emb-dtype`).
- **Inference Engine:** Chunked-prefill, static-shape `HybridCache`, and single-graph CUDA-Graph decode engine.

### Model Presets

| Preset | Config | Total Params | Non-Embedding Params | Layers (DeltaNet / GQA) | `d_model` | `ffn_hidden` |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `nano-150M` | [`configs/nano_150m.yaml`](../configs/nano_150m.yaml) | 113,269,080 (113.27M) | 88,103,256 (88.10M) | 12 (9 / 3) | 768 | 2048 |
| `mini-500M` | [`configs/mini_500m.yaml`](../configs/mini_500m.yaml) | 450,821,080 (450.82M) | 408,878,040 (408.88M) | 20 (15 / 5) | 1280 | 3456 |
| `base-1.5B` | [`configs/base_1_5b.yaml`](../configs/base_1_5b.yaml) | 1,339,449,408 (1339.45M) | 1,272,340,544 (1272.34M) | 24 (18 / 6) | 2048 | 5632 |

*Counts are unique parameters with tied input/output embeddings deduplicated and `vocab_size = 32768`.*

## Installation Notes

`pyproject.toml` pins `tritcore` to the published `v0.2.0` GitHub Release wheel (`tritcore-0.2.0-py3-none-any.whl`). For local development against a sibling `tritcore` checkout, install `tritcore` editable first and install `kerbal` with `--no-deps`:

```bash
pip install -e ../tritcore
pip install -e ".[dev]" --no-deps
```

## Data & Training

- **Pre-training Mix:** Code-heavy (`StarCoder2` / `opc-fineweb-code-corpus` 50%, `FineWeb-Edu` 35%, `FineMath` 15%), stored as SHA-256-verified `uint16` `.bin` shards with `manifest.json`.
- **Optimizer & Schedule:** `MuonAdamW` hybrid optimizer (quintic Newton-Schulz on 2D BitLinear weights, decoupled AdamW on embeddings/norms/gates), WSD (Warmup-Stable-Decay) schedule with QAT warmup, optional WSD annealing data-mix switching (`--anneal-manifest`), optional online teacher logit KL distillation (`--teacher-checkpoint` / `--teacher-model`), and `BudgetGuard`.
- **SFT:** Assistant-masked chat/code supervised fine-tuning with `<|eos|>` alignment.

## Full CLI Reference

```bash
# 1. Build SHA-256-verified uint16 shards (use --synthetic for offline smoke runs)
kerbal prepare-data --output-dir data/shards --mix starcoder2=0.50,fineweb_edu=0.35,finemath=0.15 --max-tokens 100000 --synthetic

# 2. Run MuonAdamW + WSD QAT pre-training
kerbal train --config configs/nano_150m.yaml --data-dir data/shards --output-dir out/nano-150m --max-steps 5000 --max-minutes 60

# 3. Optional assistant-masked chat/code SFT
kerbal sft --config configs/nano_150m.yaml --dataset smoltalk --checkpoint out/nano-150m/checkpoints/latest.pt --output-dir out/nano-150m-sft

# 4. Export verified .bitbin checkpoint (T5_160 storage, bf16/int8/int4 embeddings)
kerbal export --checkpoint out/nano-150m/checkpoints/latest.pt --output out/nano-150m.bitbin --format T5_160 --emb-dtype int4 --verify

# 5. Interactive chat, local OpenAI/Ollama API server, benchmark, eval, and sweeps
kerbal chat --model out/nano-150m.bitbin
kerbal serve --model out/nano-150m.bitbin --port 11435
kerbal bench --bitbin out/nano-150m.bitbin --context-lengths 2048,32768
kerbal eval --model out/nano-150m.bitbin --val-dir data/shards --tasks ppl,niah
kerbal autoresearch --config configs/nano_150m.yaml --data-dir data/shards --output-dir out/sweep
```

## Wave 2 GPU Verification (Google Colab `G4` / `L4`)

Install the Colab extras (including `ninja` so `tritcore`'s CUDA C++/PTX JIT builds out of the box), then run the self-contained Wave 2 verification, 1-minute `nano-150m` QAT smoke train, `.bitbin` export, and `bench_e2e` (`tok/s`, VRAM, NVML `mJ/token` vs BF16) script in a single Colab cell:

```bash
pip install -e ".[colab]"
python scripts/colab_wave2_verify.py \
  --config nano-150m \
  --out-dir out/wave2_verify \
  --smoke-minutes 1.0 \
  --context-lengths 2048,32768
```

`--config` accepts either a preset shorthand (`nano-150m`, `mini-500m`, `base-1.5b`) or an explicit YAML path (`configs/nano_150m.yaml`). Pass `--unassign-on-exit` on Colab to automatically release the runtime in the `finally` block after writing `out/wave2_verify/wave2_report.json`.

## Testing & Linting

```bash
ruff check src tests scripts
pytest -v tests/
```

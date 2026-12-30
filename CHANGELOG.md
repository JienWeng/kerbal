# Changelog

All notable changes to Kerbal are documented in this file.

## [0.1.0] - 2026-12-30

### Added
- **Hybrid 1.58-bit Architecture (`kerbal.model`):**
  - 3:1 Hybrid `GatedDeltaNet` (chunked WY parallel forward + exact O(1) recurrent `step`) and QK-Norm RoPE `GQAAttention`.
  - `SubLN` and `RMSNorm`, `HybridCache` (static-shape O(1) DeltaNet states + 25% GQA KV cache up to 32k context).
  - `KerbalBitLinear` and Double-Sparse `ReLU2BitFFN` backed natively by `tritcore` (`T5_160` / `BP2_200`) with bit-exact pure-PyTorch fallback.
  - `KerbalForCausalLM` with QAT warmup toggle, parameter deduplication, and packed export/load APIs.
- **Configs & Tokenizer (`kerbal.config`, `kerbal.tokenizer`):**
  - YAML presets for `nano-150m`, `mini-500m`, and `base-1.5b` using the code-heavy 50/35/15 mix (`StarCoder2` / `FineWeb-Edu` / `FineMath`).
  - `KerbalTokenizer` 32k byte-level BPE wrapper with pure-Python byte-level fallback.
- **Data, Training, Inference & Eval (`kerbal.data`, `kerbal.train`, `kerbal.infer`, `kerbal.eval`):**
  - SHA-256-verified `uint16` `.bin` shard builder and resumable zero-copy `ShardDataLoader`.
  - `MuonAdamW` hybrid optimizer, `WSDScheduler`, `BudgetGuard`, QAT pre-trainer, and assistant-masked SFT trainer.
  - SHA-256-verified `.bitbin` exporter/loader with `T5_160 -> BP2_200` transcoding, chunked-prefill + CUDA-Graph `KerbalEngine`, and unified `kerbal` CLI.
  - Evaluation harness (PPL, multiple-choice, NIAH), `bench_e2e` (`tok/s`, VRAM, NVML `mJ/token`), and budgeted `AutoResearchRunner`.
- **Wave 2 Tooling & OSS Hygiene:**
  - `tests/test_e2e_integration.py` full pipeline integration test.
  - `scripts/colab_wave2_verify.py` single-cell Google Colab (`G4`/`L4`) verification, smoke-train, and benchmark runner.
  - GitHub Actions CPU CI, issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, and pinned `tritcore` `v0.2.0` release wheel.

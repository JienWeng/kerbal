# Contributing to Kerbal

Thank you for contributing to Kerbal!

## Development Setup

```bash
git clone https://github.com/JienWeng/kerbal.git
cd kerbal
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Checks Before Opening a Pull Request

Run linting and the full test suite locally on CPU:

```bash
ruff check src tests scripts
pytest -v tests/
```

## Guidelines

- Keep PRs focused and small with tests covering behavior changes.
- Preserve numerical parity invariants:
  - `GatedDeltaNet.forward_chunked` vs `forward_recurrent` (`<= 1e-5` FP32 / `<= 1e-3` BF16).
  - `HybridCache` O(1) DeltaNet memory and 4x smaller GQA KV cache up to 32k tokens.
  - `.bitbin` global and per-tensor SHA-256 verification and `T5_160 -> BP2_200` transcoding.
- Do not commit large checkpoints, `.bin` shards, `.bitbin` weights, or secrets.
- By submitting a contribution, you agree that it is licensed under the Apache License 2.0.

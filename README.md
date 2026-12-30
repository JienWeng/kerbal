# Kerbal

Ultra-optimized from-scratch 1.58-bit Hybrid Gated DeltaNet + GQA + Double-Sparse ReLU² LLM built natively on [`tritcore`](https://github.com/JienWeng/tritcore).

- **Architecture:** 3:1 Hybrid Gated DeltaNet (O(1) recurrent state) + QK-Norm RoPE GQA + SubLN + Double-Sparse ReLU² BitLinear FFN
- **Scale Progression:** `nano-150M` → `mini-500M` → `base-1.5B`
- **Data Mix:** Code-heavy (`StarCoder2` 50% / `FineWeb-Edu` 35% / `FineMath` 15%) + chat/code-instruction SFT
- **Inference:** Verified SHA-256 `.bitbin` checkpoints (`T5_160` / `BP2_200`) + single-graph CUDA-Graph decode engine

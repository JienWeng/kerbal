"""Hybrid inference state cache for Kerbal (O(1) DeltaNet state + GQA KV cache)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from kerbal.config import ModelConfig


@dataclass
class HybridCache:
    """Static-shape cache holding DeltaNet recurrent states and GQA KV caches.

    - DeltaNet layers (~75%): fixed-size state ``S`` of shape
      ``[B, n_heads, head_dim, head_dim]`` (strictly O(1) in sequence length).
    - GQA layers (~25%): KV buffers ``K, V`` of shape
      ``[B, n_kv_heads, max_seq_len, head_dim]``.
    """

    config: ModelConfig
    batch_size: int
    max_seq_len: int
    layer_types: list[str]
    deltanet_states: dict[int, Tensor]
    gqa_k_caches: dict[int, Tensor]
    gqa_v_caches: dict[int, Tensor]
    seq_pos: int
    pos_tensor: Tensor
    positions_arange: Tensor
    static_mask_mode: bool = False

    @classmethod
    def allocate(
        cls,
        config: ModelConfig | dict[str, object],
        batch_size: int = 1,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> HybridCache:
        """Allocate zero-initialized static buffers for all layers."""
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)  # type: ignore[arg-type]
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        eff_max_seq = config.max_seq_len if max_seq_len is None else int(max_seq_len)
        if eff_max_seq <= 0:
            raise ValueError(f"max_seq_len must be positive, got {eff_max_seq}")

        dev = torch.device(device)
        ltypes = config.layer_types()
        dn_states: dict[int, Tensor] = {}
        k_caches: dict[int, Tensor] = {}
        v_caches: dict[int, Tensor] = {}

        for idx, ltype in enumerate(ltypes):
            if ltype == "deltanet":
                dn_states[idx] = torch.zeros(
                    (batch_size, config.n_heads, config.head_dim, config.head_dim),
                    dtype=dtype,
                    device=dev,
                )
            elif ltype == "gqa":
                kv_shape = (batch_size, config.n_kv_heads, eff_max_seq, config.head_dim)
                k_caches[idx] = torch.zeros(kv_shape, dtype=dtype, device=dev)
                v_caches[idx] = torch.zeros(kv_shape, dtype=dtype, device=dev)
            else:
                raise ValueError(f"Unknown layer type at layer {idx}: {ltype!r}")

        return cls(
            config=config,
            batch_size=batch_size,
            max_seq_len=eff_max_seq,
            layer_types=ltypes,
            deltanet_states=dn_states,
            gqa_k_caches=k_caches,
            gqa_v_caches=v_caches,
            seq_pos=0,
            pos_tensor=torch.zeros(1, dtype=torch.long, device=dev),
            positions_arange=torch.arange(eff_max_seq, dtype=torch.long, device=dev),
        )

    def reset(self) -> None:
        """Zero all state and KV cache buffers in-place and rewind ``seq_pos`` to 0."""
        for state in self.deltanet_states.values():
            state.zero_()
        for k_buf in self.gqa_k_caches.values():
            k_buf.zero_()
        for v_buf in self.gqa_v_caches.values():
            v_buf.zero_()
        self.seq_pos = 0
        self.pos_tensor.zero_()

    def advance(self, n: int = 1) -> None:
        """Advance sequence cursor by ``n`` tokens after all layers finish."""
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if self.seq_pos + n > self.max_seq_len:
            raise ValueError(
                f"HybridCache overflow: seq_pos ({self.seq_pos}) + {n} > "
                f"max_seq_len ({self.max_seq_len})"
            )
        self.seq_pos += n
        self.pos_tensor.add_(n)

    def deltanet_memory_bytes(self) -> int:
        """Return total byte footprint of DeltaNet recurrent states."""
        return sum(s.numel() * s.element_size() for s in self.deltanet_states.values())

    def gqa_memory_bytes(self) -> int:
        """Return total byte footprint of GQA key/value cache buffers."""
        k_bytes = sum(k.numel() * k.element_size() for k in self.gqa_k_caches.values())
        v_bytes = sum(v.numel() * v.element_size() for v in self.gqa_v_caches.values())
        return k_bytes + v_bytes

    def memory_bytes(self) -> int:
        """Return combined byte footprint of DeltaNet states and GQA KV caches."""
        return self.deltanet_memory_bytes() + self.gqa_memory_bytes()

    def get_deltanet_state(self, layer_idx: int) -> Tensor:
        """Return the recurrent state buffer for a DeltaNet layer."""
        return self.deltanet_states[layer_idx]

    def update_deltanet_state(self, layer_idx: int, new_state: Tensor) -> None:
        """Overwrite a DeltaNet layer's state buffer in-place (no reallocation)."""
        buf = self.deltanet_states[layer_idx]
        buf.copy_(new_state.detach().to(dtype=buf.dtype, device=buf.device))

    def get_kv_cache(self, layer_idx: int) -> tuple[Tensor, Tensor]:
        """Return ``(k_cache, v_cache)`` static buffers for a GQA layer."""
        return self.gqa_k_caches[layer_idx], self.gqa_v_caches[layer_idx]

    def update_kv_step(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Insert a single token's ``(k, v)`` at ``pos_tensor`` in-place (CUDA-Graph safe)."""
        k_buf = self.gqa_k_caches[layer_idx]
        v_buf = self.gqa_v_caches[layer_idx]
        k_buf.index_copy_(2, self.pos_tensor, k.detach().to(dtype=k_buf.dtype, device=k_buf.device))
        v_buf.index_copy_(2, self.pos_tensor, v.detach().to(dtype=v_buf.dtype, device=v_buf.device))
        return k_buf, v_buf

    def update_kv_slice(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        start_pos: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Write a contiguous chunk ``[B, H_kv, T, Dh]`` into the GQA KV cache in-place."""
        start = self.seq_pos if start_pos is None else int(start_pos)
        t_len = int(k.shape[2])
        end = start + t_len
        if start < 0 or end > self.max_seq_len:
            raise ValueError(
                f"KV cache write [{start}:{end}] out of bounds for max_seq_len={self.max_seq_len}"
            )
        k_buf = self.gqa_k_caches[layer_idx]
        v_buf = self.gqa_v_caches[layer_idx]
        k_buf[:, :, start:end, :].copy_(k.detach().to(dtype=k_buf.dtype, device=k_buf.device))
        v_buf[:, :, start:end, :].copy_(v.detach().to(dtype=v_buf.dtype, device=v_buf.device))
        return k_buf, v_buf

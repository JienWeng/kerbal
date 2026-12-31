"""Grouped-Query Attention with QK-Norm, RoPE, and static-shape KV cache updates."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.model.norms import RMSNorm, SubLN
from kerbal.model.sparse_ffn import KerbalBitLinear
from kerbal.model.state import HybridCache


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply half-split Rotary Positional Embedding in FP32."""
    x_f = x.float()
    half = x_f.shape[-1] // 2
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    if cos.ndim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(0)
        sin_b = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos_b = cos.unsqueeze(1)
        sin_b = sin.unsqueeze(1)
    y1 = x1 * cos_b - x2 * sin_b
    y2 = x1 * sin_b + x2 * cos_b
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


@torch.library.custom_op("kerbal::doc_positions", mutates_args=())
def _doc_positions_op(doc_ids: Tensor) -> Tensor:
    b, t = doc_ids.shape
    t_idx = torch.arange(t, dtype=torch.long, device=doc_ids.device).unsqueeze(0).expand(b, t)
    is_start = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=True)
    doc_start = torch.where(is_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=-1).values
    return t_idx - doc_start


@_doc_positions_op.register_fake
def _doc_positions_fake(doc_ids: Tensor) -> Tensor:
    return torch.empty_like(doc_ids, dtype=torch.long)


def _doc_positions(doc_ids: Tensor) -> Tensor:
    """Compute per-document 0-indexed token positions of shape ``[B, T]``."""
    if torch.compiler.is_compiling() and doc_ids.is_cuda:
        return _doc_positions_op(doc_ids)
    b, t = doc_ids.shape
    t_idx = torch.arange(t, dtype=torch.long, device=doc_ids.device).unsqueeze(0).expand(b, t)
    is_start = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=True)
    doc_start = torch.where(is_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=-1).values
    return t_idx - doc_start


class GQAAttention(nn.Module):
    """QK-Norm RoPE Grouped-Query Attention with CUDA-Graph-safe static KV cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_heads // config.n_kv_heads
        self.rope_theta = config.rope_theta

        self.q_proj = KerbalBitLinear(
            config.d_model,
            config.n_heads * config.head_dim,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.k_proj = KerbalBitLinear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.v_proj = KerbalBitLinear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.sub_ln = SubLN(config.d_model, eps=config.rms_norm_eps)
        self.o_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )

        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        if positions.ndim == 1:
            freqs = torch.outer(positions.float(), self.inv_freq.float())
        else:
            freqs = positions.float().unsqueeze(-1) * self.inv_freq.float()
        return torch.cos(freqs), torch.sin(freqs)

    def forward(
        self,
        x: Tensor,
        cache: HybridCache | None = None,
        layer_idx: int | None = None,
        doc_ids: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = x.shape
        if doc_ids is not None and tuple(doc_ids.shape) != (b, t):
            raise ValueError(
                f"Expected doc_ids of shape {(b, t)}, got {tuple(doc_ids.shape)}"
            )

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if cache is None:
            if doc_ids is None:
                positions = torch.arange(t, dtype=torch.long, device=x.device)
            else:
                positions = _doc_positions(doc_ids)
        elif t == 1:
            positions = cache.pos_tensor
        else:
            positions = cache.pos_tensor + torch.arange(t, dtype=torch.long, device=x.device)

        cos, sin = self._rope_cos_sin(positions)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if cache is None:
            k_full = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_full = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
            q_sdpa = q.to(k_full.dtype)
            v_full = v_full.to(k_full.dtype)
            if doc_ids is None:
                attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=True)
            else:
                causal_mask = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
                same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
                attn_mask = (same_doc & causal_mask.unsqueeze(0)).unsqueeze(1)
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_full, v_full, attn_mask=attn_mask
                )
        else:
            if layer_idx is None:
                raise ValueError("layer_idx is required when cache is provided")
            if t == 1:
                k_buf, v_buf = cache.update_kv_step(layer_idx, k, v)
                use_static_mask = (
                    x.is_cuda and torch.cuda.is_current_stream_capturing()
                ) or bool(getattr(cache, "static_mask_mode", False))
                if use_static_mask:
                    k_full = k_buf.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_buf
                    v_full = v_buf.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_buf
                    mask = (cache.positions_arange <= cache.pos_tensor).view(1, 1, 1, -1)
                    q_sdpa = q.to(k_full.dtype)
                    v_full = v_full.to(k_full.dtype)
                    attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, attn_mask=mask)
                else:
                    end_pos = cache.seq_pos + 1
                    k_slice = k_buf[:, :, :end_pos, :]
                    v_slice = v_buf[:, :, :end_pos, :]
                    k_full = k_slice.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_slice
                    v_full = v_slice.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_slice
                    q_sdpa = q.to(k_full.dtype)
                    v_full = v_full.to(k_full.dtype)
                    attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=False)
            else:
                start_pos = cache.seq_pos
                end_pos = start_pos + t
                k_buf, v_buf = cache.update_kv_slice(layer_idx, k, v, start_pos=start_pos)
                k_slice = k_buf[:, :, :end_pos, :]
                v_slice = v_buf[:, :, :end_pos, :]
                k_full = k_slice.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_slice
                v_full = v_slice.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_slice
                q_sdpa = q.to(k_full.dtype)
                v_full = v_full.to(k_full.dtype)
                if start_pos == 0:
                    attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=True)
                else:
                    q_pos = torch.arange(start_pos, end_pos, device=x.device).unsqueeze(-1)
                    k_pos = torch.arange(0, end_pos, device=x.device).unsqueeze(0)
                    causal_mask = (k_pos <= q_pos).view(1, 1, t, end_pos)
                    attn_out = F.scaled_dot_product_attention(
                        q_sdpa, k_full, v_full, attn_mask=causal_mask
                    )

        attn_flat = attn_out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.o_proj(self.sub_ln(attn_flat))

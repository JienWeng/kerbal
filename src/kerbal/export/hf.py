"""Self-contained Hugging Face ``trust_remote_code=True`` exporter for Kerbal.

Exports a Kerbal checkpoint or :class:`~kerbal.model.modeling_kerbal.KerbalForCausalLM`
into a standalone Hugging Face directory containing:

- ``configuration_kerbal.py`` (:class:`KerbalHFConfig`)
- ``modeling_kerbal.py`` (:class:`KerbalHFForCausalLM`, zero dependency on ``kerbal`` or ``tritcore``)
- ``config.json`` (with ``auto_map`` and full Kerbal hyperparameters)
- ``generation_config.json``
- ``model.safetensors`` (exact dequantized ternary-ready weights in BF16 / FP32 / FP16)
- Tokenizer files (supports both Kerbal 32k BPE ``tokenizer.json`` and HF tokenizers
  such as ``Qwen/Qwen3-4B-Base`` with ``vocab_size=151936``, ``eos_token_id=151643``)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.infer.exporter import quantize_ternary_absmean

ExportDtype = Literal["bf16", "fp32", "fp16"]

_DTYPE_MAP: dict[str, tuple[torch.dtype, str]] = {
    "bf16": (torch.bfloat16, "bfloat16"),
    "bfloat16": (torch.bfloat16, "bfloat16"),
    "fp32": (torch.float32, "float32"),
    "float32": (torch.float32, "float32"),
    "fp16": (torch.float16, "float16"),
    "float16": (torch.float16, "float16"),
}

_BITLINEAR_SUFFIXES: tuple[str, ...] = (
    ".mixer.q_proj.weight",
    ".mixer.k_proj.weight",
    ".mixer.v_proj.weight",
    ".mixer.g_proj.weight",
    ".mixer.o_proj.weight",
    ".ffn.gate_proj.weight",
    ".ffn.up_proj.weight",
    ".ffn.down_proj.weight",
)

_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


@dataclass
class HFExportSummary:
    """Structured summary returned by :func:`export_hf`."""

    output_dir: str
    dtype: str
    total_bytes: int
    safetensors_bytes: int
    tensor_count: int
    bitlinear_tensor_count: int
    vocab_size: int
    eos_token_id: int | None
    bitlinear_group_size: int | None
    tie_word_embeddings: bool
    tokenizer_files: list[str] = field(default_factory=list)


CONFIGURATION_KERBAL_PY = '''"""Standalone Hugging Face configuration for Kerbal hybrid models."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class KerbalHFConfig(PretrainedConfig):
    """Configuration class for :class:`KerbalHFForCausalLM`.

    Self-contained for ``AutoConfig.from_pretrained(..., trust_remote_code=True)``
    with zero runtime dependency on the ``kerbal`` or ``tritcore`` packages.
    """

    model_type = "kerbal"

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        n_kv_heads: int = 4,
        head_dim: int = 64,
        deltanet_ratio: int = 3,
        deltanet_chunk_size: int = 64,
        ffn_hidden: int = 2048,
        max_seq_len: int = 32768,
        rope_theta: float = 500000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        use_bitlinear: bool = True,
        bitlinear_group_size: int | None = 128,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.deltanet_ratio = int(deltanet_ratio)
        self.deltanet_chunk_size = int(deltanet_chunk_size)
        self.ffn_hidden = int(ffn_hidden)
        self.max_seq_len = int(max_seq_len)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_bitlinear = bool(use_bitlinear)
        self.bitlinear_group_size = (
            None if bitlinear_group_size is None else int(bitlinear_group_size)
        )
        self.use_cache = bool(use_cache)

        # Standard Hugging Face aliases for downstream tooling compatibility.
        self.hidden_size = self.d_model
        self.num_hidden_layers = self.n_layers
        self.num_attention_heads = self.n_heads
        self.num_key_value_heads = self.n_kv_heads
        self.intermediate_size = self.ffn_hidden
        self.max_position_embeddings = self.max_seq_len

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def get_layer_types(self) -> list[str]:
        """Return per-layer mixer type: 'gqa' every (deltanet_ratio + 1)th layer, else 'deltanet'."""
        period = self.deltanet_ratio + 1
        return ["gqa" if (i + 1) % period == 0 else "deltanet" for i in range(self.n_layers)]
'''


MODELING_KERBAL_PY = '''"""Standalone Hugging Face modeling implementation for Kerbal hybrid models.

Completely self-contained for ``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)``
with zero runtime dependency on ``kerbal`` or ``tritcore``.

Implements Kerbal's exact 3:1 GatedDeltaNet + GQAAttention + ReLU^2 FFN + RMSNorm +
BitLinear SubLN (AbsMax INT8 activation quantization over pre-dequantized ternary weights)
+ tied token embeddings + hybrid KV/recurrent cache for ``generate()``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from torch import Tensor, nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_kerbal import KerbalHFConfig

try:
    from transformers.cache_utils import Cache as _HFCacheBase
except ImportError:
    _HFCacheBase = object  # type: ignore[assignment,misc]

_TF_MAJOR = int(transformers.__version__.split(".", 1)[0])
_OUTPUT_CACHE_KEY = (
    "cache"
    if "cache" in getattr(CausalLMOutputWithPast, "__dataclass_fields__", {})
    else "past_key_values"
)


def _compute_doc_boundaries(input_ids: Tensor, eos_token_id: int) -> tuple[Tensor, Tensor]:
    """Compute per-token document IDs and reset mask from ``eos_token_id``."""
    is_eos = input_ids == eos_token_id
    doc_reset_mask = F.pad(is_eos[:, :-1], (1, 0), value=False)
    doc_ids = doc_reset_mask.to(torch.long).cumsum(dim=-1)
    return doc_ids, doc_reset_mask


def _doc_positions(doc_ids: Tensor) -> Tensor:
    """Compute per-document 0-indexed token positions of shape ``[B, T]``."""
    b, t = doc_ids.shape
    t_idx = torch.arange(t, dtype=torch.long, device=doc_ids.device).unsqueeze(0).expand(b, t)
    is_start = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=True)
    doc_start = torch.where(is_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=-1).values
    return t_idx - doc_start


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


def _deltanet_chunk_scan(
    w_all: Tensor,
    u0_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    h_init: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch vectorized inter-chunk scan matching Kerbal's GatedDeltaNet."""
    w_list = w_all.unbind(dim=2)
    u0_list = u0_all.unbind(dim=2)
    q_list = q_scaled.unbind(dim=2)
    m_list = m_all.unbind(dim=2)
    g_list = exp_gamma_end.unsqueeze(-1).unbind(dim=2)
    kt_list = k_decay_all.transpose(-1, -2).unbind(dim=2)

    h_cur = h_init
    out_chunks: list[Tensor] = []
    for w_c, u0_c, q_c, m_c, g_c, kt_c in zip(w_list, u0_list, q_list, m_list, g_list, kt_list):
        u_c = u0_c - torch.matmul(w_c, h_cur)
        o_c = torch.matmul(q_c, h_cur) + torch.matmul(m_c, u_c)
        out_chunks.append(o_c)
        h_cur = g_c * h_cur + torch.matmul(kt_c, u_c)

    return torch.stack(out_chunks, dim=2), h_cur


class KerbalHybridCache(_HFCacheBase):  # type: ignore[misc]
    """Hybrid inference cache holding O(1) DeltaNet recurrent states and GQA KV caches."""

    is_compileable = False
    is_sliding = False

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.deltanet_states: dict[int, Tensor] = {}
        self.key_cache: dict[int, Tensor] = {}
        self.value_cache: dict[int, Tensor] = {}
        self._seen_tokens: int = 0
        self.layers: list[Any] = []

    def __len__(self) -> int:
        return self.num_layers

    @property
    def is_initialized(self) -> bool:
        return self._seen_tokens > 0

    @property
    def has_previous_state(self) -> bool:
        return self._seen_tokens > 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return self._seen_tokens

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_max_length(self) -> int | None:
        return None

    def advance(self, n: int) -> None:
        self._seen_tokens += int(n)

    def get_deltanet_state(self, layer_idx: int) -> Tensor | None:
        return self.deltanet_states.get(layer_idx)

    def set_deltanet_state(self, layer_idx: int, state: Tensor) -> None:
        self.deltanet_states[layer_idx] = state.detach()

    def update_kv(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        k_det = k.detach()
        v_det = v.detach()
        if layer_idx in self.key_cache:
            k_all = torch.cat([self.key_cache[layer_idx], k_det], dim=2)
            v_all = torch.cat([self.value_cache[layer_idx], v_det], dim=2)
        else:
            k_all = k_det
            v_all = v_det
        self.key_cache[layer_idx] = k_all
        self.value_cache[layer_idx] = v_all
        return k_all, v_all

    def reorder_cache(self, beam_idx: Tensor) -> None:
        for idx, state in list(self.deltanet_states.items()):
            self.deltanet_states[idx] = state.index_select(0, beam_idx.to(state.device))
        for idx, k in list(self.key_cache.items()):
            self.key_cache[idx] = k.index_select(0, beam_idx.to(k.device))
        for idx, v in list(self.value_cache.items()):
            self.value_cache[idx] = v.index_select(0, beam_idx.to(v.device))

    def batch_repeat_interleave(self, repeats: int) -> None:
        for idx, state in list(self.deltanet_states.items()):
            self.deltanet_states[idx] = state.repeat_interleave(repeats, dim=0)
        for idx, k in list(self.key_cache.items()):
            self.key_cache[idx] = k.repeat_interleave(repeats, dim=0)
        for idx, v in list(self.value_cache.items()):
            self.value_cache[idx] = v.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: Tensor) -> None:
        self.reorder_cache(indices)

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self._seen_tokens + max_length)
        for idx, k in list(self.key_cache.items()):
            self.key_cache[idx] = k[:, :, :max_length, :]
        for idx, v in list(self.value_cache.items()):
            self.value_cache[idx] = v[:, :, :max_length, :]
        self._seen_tokens = min(self._seen_tokens, max_length)

    def reset(self) -> None:
        self.deltanet_states.clear()
        self.key_cache.clear()
        self.value_cache.clear()
        self._seen_tokens = 0


class KerbalRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_f * inv_rms * self.weight.float()
        return y.to(x.dtype)


class KerbalSubLN(KerbalRMSNorm):
    """Pre-quantization RMSNorm (BitNet b1.58 SubLN)."""


class KerbalBitLinear(nn.Module):
    """Linear layer matching KerbalBitLinear AbsMax INT8 activation quantization.

    Expects ``self.weight`` to store the exact dequantized ternary-ready weights
    exported by ``kerbal export-hf`` (or dense weights when ``use_bitlinear=False``).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        subln: bool = False,
        eps: float = 1e-6,
        use_bitlinear: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.subln = subln
        self.eps = eps
        self.use_bitlinear = use_bitlinear

        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(out_features, dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)
        if subln:
            self.subln_weight: nn.Parameter | None = nn.Parameter(
                torch.ones(in_features, dtype=torch.float32)
            )
        else:
            self.register_parameter("subln_weight", None)

    def forward(self, x: Tensor) -> Tensor:
        if not self.use_bitlinear:
            if self.subln:
                x_f = x.float()
                inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                y = x_f * inv_rms
                if self.subln_weight is not None:
                    y = y * self.subln_weight.float()
                x = y.to(x.dtype)
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.weight.to(x.dtype), bias)

        x_f = x.float()
        if self.subln:
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            x_norm = x_f * inv_rms
            if self.subln_weight is not None:
                x_norm = x_norm * self.subln_weight.float()
        else:
            x_norm = x_f

        absmax = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale_x = absmax / 127.0
        x_deq = (x_norm / scale_x).round().clamp(-127.0, 127.0) * scale_x

        bias_f = None if self.bias is None else self.bias.float()
        return F.linear(x_deq, self.weight.float(), bias_f).to(x.dtype)


class KerbalGatedDeltaNet(nn.Module):
    """Gated DeltaNet linear-time recurrent mixer with exact chunked WY prefill."""

    def __init__(self, config: KerbalHFConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.chunk_size = config.deltanet_chunk_size

        self.q_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.k_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.v_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.g_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.alpha_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
        self.beta_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
        self.sub_ln = KerbalSubLN(config.d_model, eps=config.rms_norm_eps)
        self.o_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        g = self.g_proj(x)

        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        v = v.float()

        x_f = x.float()
        alpha_logits = F.linear(
            x_f,
            self.alpha_proj.weight.float(),
            None if self.alpha_proj.bias is None else self.alpha_proj.bias.float(),
        )
        beta_logits = F.linear(
            x_f,
            self.beta_proj.weight.float(),
            None if self.beta_proj.bias is None else self.beta_proj.bias.float(),
        )
        log_alpha = F.logsigmoid(alpha_logits).transpose(1, 2)
        beta = torch.sigmoid(beta_logits).transpose(1, 2)
        return q, k, v, g, log_alpha, beta

    def _apply_output(self, o: Tensor, g: Tensor, out_dtype: torch.dtype) -> Tensor:
        b, _, t, _ = o.shape
        o_flat = o.transpose(1, 2).contiguous().view(b, t, self.d_model).to(out_dtype)
        gated = o_flat * F.silu(g.to(out_dtype))
        return self.o_proj(self.sub_ln(gated))

    def _forward_chunked(
        self,
        x: Tensor,
        state: Tensor | None = None,
        doc_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, t, _ = x.shape
        c = min(self.chunk_size, t)
        q, k, v, g, log_alpha, beta = self._project(x)
        state_dtype = x.dtype if state is None else state.dtype

        if state is None:
            h_cur = torch.zeros(
                (b, self.n_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            h_cur = state.float().transpose(-1, -2)

        pad = (c - (t % c)) % c
        doc_ids_padded = doc_ids
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad), value=0.0)
            k = F.pad(k, (0, 0, 0, pad), value=0.0)
            v = F.pad(v, (0, 0, 0, pad), value=0.0)
            log_alpha = F.pad(log_alpha, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)
            if doc_ids_padded is not None:
                doc_ids_padded = torch.cat(
                    [doc_ids_padded, doc_ids_padded[:, -1:].expand(b, pad)], dim=1
                )

        n_chunks = (t + pad) // c
        q_c = q.view(b, self.n_heads, n_chunks, c, self.head_dim)
        k_c = k.view(b, self.n_heads, n_chunks, c, self.head_dim)
        v_c = v.view(b, self.n_heads, n_chunks, c, self.head_dim)
        la_c = log_alpha.view(b, self.n_heads, n_chunks, c)
        beta_c = beta.view(b, self.n_heads, n_chunks, c)

        strict_tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=x.device), diagonal=-1)
        tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=x.device), diagonal=0)

        if doc_ids_padded is None:
            gamma = la_c.cumsum(dim=-1)
            gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
            decay_strict = torch.exp(gamma_diff.masked_fill(~strict_tril, 0.0)) * strict_tril
            decay_tril = torch.exp(gamma_diff.masked_fill(~tril, 0.0)) * tril

            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            l_mat = beta_c.unsqueeze(-1) * decay_strict * kk
            eye = torch.eye(c, dtype=torch.float32, device=x.device)
            a_mat = eye + l_mat

            exp_gamma = torch.exp(gamma)
            rhs_w = (beta_c * exp_gamma).unsqueeze(-1) * k_c
            rhs_u = beta_c.unsqueeze(-1) * v_c
            rhs = torch.cat([rhs_w, rhs_u], dim=-1)

            sol = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
            w_all = sol[..., : self.head_dim]
            u0_all = sol[..., self.head_dim :]

            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            m_all = decay_tril * qk
            q_scaled = exp_gamma.unsqueeze(-1) * q_c
            exp_gamma_end = torch.exp(gamma[..., -1:])
            k_decay_all = k_c * torch.exp(gamma[..., -1:] - gamma).unsqueeze(-1)
        else:
            doc_c = doc_ids_padded.view(b, n_chunks, c)
            doc_prev = torch.cat([doc_c[:, :1, :1], doc_c[:, :-1, -1:]], dim=1)
            same_as_prev = (doc_c == doc_prev).unsqueeze(1)
            same_as_end = (doc_c == doc_c[:, :, -1:]).unsqueeze(1)
            same_doc = (doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)).unsqueeze(1)

            strict_tril_doc = strict_tril & same_doc
            tril_doc = tril & same_doc

            gamma = torch.matmul(tril_doc.to(la_c.dtype), la_c.unsqueeze(-1)).squeeze(-1)
            gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
            decay_strict = (
                torch.exp(gamma_diff.masked_fill(~strict_tril_doc, 0.0)) * strict_tril_doc
            )
            decay_tril = torch.exp(gamma_diff.masked_fill(~tril_doc, 0.0)) * tril_doc

            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            l_mat = beta_c.unsqueeze(-1) * decay_strict * kk
            eye = torch.eye(c, dtype=torch.float32, device=x.device)
            a_mat = eye + l_mat

            exp_gamma = torch.exp(gamma) * same_as_prev
            rhs_w = (beta_c * exp_gamma).unsqueeze(-1) * k_c
            rhs_u = beta_c.unsqueeze(-1) * v_c
            rhs = torch.cat([rhs_w, rhs_u], dim=-1)

            sol = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
            w_all = sol[..., : self.head_dim]
            u0_all = sol[..., self.head_dim :]

            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            m_all = decay_tril * qk
            q_scaled = exp_gamma.unsqueeze(-1) * q_c
            exp_gamma_end = exp_gamma[..., -1:]
            gamma_to_end = (gamma[..., -1:] - gamma).masked_fill(~same_as_end, 0.0)
            k_decay_all = k_c * (torch.exp(gamma_to_end) * same_as_end).unsqueeze(-1)

        o_chunks, h_cur = _deltanet_chunk_scan(
            w_all, u0_all, q_scaled, m_all, exp_gamma_end, k_decay_all, h_cur
        )
        o_all = o_chunks.reshape(b, self.n_heads, n_chunks * c, self.head_dim)[:, :, :t, :]
        out = self._apply_output(o_all, g, x.dtype)
        final_state = h_cur.transpose(-1, -2).to(state_dtype).contiguous()
        return out, final_state

    def _step(self, x: Tensor, cache: KerbalHybridCache, layer_idx: int) -> Tensor:
        b = x.shape[0]
        q, k, v, g, log_alpha, beta = self._project(x)
        q_t = q[:, :, 0, :]
        k_t = k[:, :, 0, :]
        v_t = v[:, :, 0, :]
        a_t = torch.exp(log_alpha[:, :, 0]).unsqueeze(-1).unsqueeze(-1)
        b_t = beta[:, :, 0].unsqueeze(-1)

        s_prev = cache.get_deltanet_state(layer_idx)
        if s_prev is None:
            s_cur = torch.zeros(
                (b, self.n_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            s_cur = s_prev.float()

        s_decayed = a_t * s_cur
        pred = torch.matmul(s_decayed, k_t.unsqueeze(-1)).squeeze(-1)
        delta = b_t * (v_t - pred)
        s_new = s_decayed + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        o_t = torch.matmul(s_new, q_t.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
        cache.set_deltanet_state(layer_idx, s_new.to(x.dtype))
        return self._apply_output(o_t, g, x.dtype)

    def forward(
        self,
        x: Tensor,
        cache: KerbalHybridCache | None = None,
        layer_idx: int | None = None,
        doc_ids: Tensor | None = None,
    ) -> Tensor:
        if cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when cache is provided")
            if x.shape[1] == 1:
                return self._step(x, cache, layer_idx)
            out, final_state = self._forward_chunked(
                x, state=cache.get_deltanet_state(layer_idx), doc_ids=doc_ids
            )
            cache.set_deltanet_state(layer_idx, final_state)
            return out
        out, _ = self._forward_chunked(x, state=None, doc_ids=doc_ids)
        return out


class KerbalGQAAttention(nn.Module):
    """QK-Norm RoPE Grouped-Query Attention with SubLN output projection."""

    def __init__(self, config: KerbalHFConfig) -> None:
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
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.k_proj = KerbalBitLinear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.v_proj = KerbalBitLinear(
            config.d_model,
            config.n_kv_heads * config.head_dim,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.q_norm = KerbalRMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = KerbalRMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.sub_ln = KerbalSubLN(config.d_model, eps=config.rms_norm_eps)
        self.o_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )

    def _rope_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=positions.device)
                / self.head_dim
            )
        )
        if positions.ndim == 1:
            freqs = torch.outer(positions.float(), inv_freq)
        else:
            freqs = positions.float().unsqueeze(-1) * inv_freq
        return torch.cos(freqs), torch.sin(freqs)

    def forward(
        self,
        x: Tensor,
        cache: KerbalHybridCache | None = None,
        layer_idx: int | None = None,
        doc_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = x.shape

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
        else:
            start_pos = cache.get_seq_length(layer_idx or 0)
            positions = torch.arange(start_pos, start_pos + t, dtype=torch.long, device=x.device)

        cos, sin = self._rope_cos_sin(positions)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if cache is None:
            k_full = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_full = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
            q_sdpa = q.to(k_full.dtype)
            v_full = v_full.to(k_full.dtype)
            if doc_ids is None and (attention_mask is None or bool(attention_mask.all())):
                attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=True)
            else:
                causal_mask = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
                if doc_ids is not None:
                    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
                    mask = same_doc & causal_mask.unsqueeze(0)
                else:
                    mask = causal_mask.unsqueeze(0).expand(b, t, t)
                if attention_mask is not None and attention_mask.ndim == 2:
                    key_keep = attention_mask[:, :t].bool().unsqueeze(1)
                    mask = mask & key_keep
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_full, v_full, attn_mask=mask.unsqueeze(1)
                )
        else:
            if layer_idx is None:
                raise ValueError("layer_idx is required when cache is provided")
            start_pos = cache.get_seq_length(layer_idx)
            k_all, v_all = cache.update_kv(layer_idx, k, v)
            end_pos = k_all.shape[2]
            k_full = k_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_all
            v_full = v_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_all
            q_sdpa = q.to(k_full.dtype)
            v_full = v_full.to(k_full.dtype)

            has_pad = (
                attention_mask is not None
                and attention_mask.ndim == 2
                and not bool(attention_mask[:, :end_pos].all())
            )
            if t == 1 and not has_pad:
                attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=False)
            elif start_pos == 0 and not has_pad:
                attn_out = F.scaled_dot_product_attention(q_sdpa, k_full, v_full, is_causal=True)
            else:
                q_pos = torch.arange(start_pos, end_pos, device=x.device).unsqueeze(-1)
                k_pos = torch.arange(0, end_pos, device=x.device).unsqueeze(0)
                mask = (k_pos <= q_pos).unsqueeze(0).expand(b, t, end_pos)
                if has_pad and attention_mask is not None:
                    key_keep = attention_mask[:, :end_pos].bool().unsqueeze(1)
                    mask = mask & key_keep
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_full, v_full, attn_mask=mask.unsqueeze(1)
                )

        attn_flat = attn_out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.o_proj(self.sub_ln(attn_flat))


class KerbalReLU2BitFFN(nn.Module):
    """Double-Sparse gated ``ReLU^2`` BitLinear FFN with SubLN stabilization."""

    def __init__(self, config: KerbalHFConfig) -> None:
        super().__init__()
        self.gate_proj = KerbalBitLinear(
            config.d_model,
            config.ffn_hidden,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.up_proj = KerbalBitLinear(
            config.d_model,
            config.ffn_hidden,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.sub_ln = KerbalSubLN(config.ffn_hidden, eps=config.rms_norm_eps)
        self.down_proj = KerbalBitLinear(
            config.ffn_hidden,
            config.d_model,
            bias=False,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )

    def forward(self, x: Tensor) -> Tensor:
        r = F.relu(self.gate_proj(x))
        hidden = (r * r) * self.up_proj(x)
        return self.down_proj(self.sub_ln(hidden))


class KerbalBlock(nn.Module):
    """Single pre-norm residual block for Kerbal's hybrid architecture."""

    def __init__(self, config: KerbalHFConfig, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type

        self.attn_norm = KerbalRMSNorm(config.d_model, eps=config.rms_norm_eps)
        if layer_type == "deltanet":
            self.mixer: nn.Module = KerbalGatedDeltaNet(config)
        elif layer_type == "gqa":
            self.mixer = KerbalGQAAttention(config)
        else:
            raise ValueError(f"Unsupported layer_type {layer_type!r} at layer {layer_idx}")

        self.ffn_norm = KerbalRMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = KerbalReLU2BitFFN(config)

    def forward(
        self,
        x: Tensor,
        cache: KerbalHybridCache | None = None,
        doc_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        if self.layer_type == "gqa":
            x = x + self.mixer(
                self.attn_norm(x),
                cache=cache,
                layer_idx=self.layer_idx,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
            )
        else:
            x = x + self.mixer(
                self.attn_norm(x),
                cache=cache,
                layer_idx=self.layer_idx,
                doc_ids=doc_ids,
            )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class KerbalHFForCausalLM(PreTrainedModel, GenerationMixin):
    """Self-contained Hugging Face Causal LM wrapper for Kerbal hybrid models."""

    config_class = KerbalHFConfig
    base_model_prefix = ""
    supports_gradient_checkpointing = True
    _tied_weights_keys = (
        {"lm_head.weight": "embed_tokens.weight"} if _TF_MAJOR >= 5 else ["lm_head.weight"]
    )

    def __init__(self, config: KerbalHFConfig) -> None:
        super().__init__(config)
        self.config = config
        self.layer_types = config.get_layer_types()

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [KerbalBlock(config, i, ltype) for i, ltype in enumerate(self.layer_types)]
        )
        self.norm = KerbalRMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(1, self.config.n_layers))
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, KerbalBitLinear):
            nn.init.normal_(module.weight, mean=0.0, std=resid_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.subln_weight is not None:
                nn.init.ones_(module.subln_weight)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, KerbalRMSNorm):
            nn.init.ones_(module.weight)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: KerbalHybridCache | None = None,
        cache: KerbalHybridCache | None = None,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        reset_on_eos: bool = True,
        doc_ids: Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Any, ...]:
        del position_ids, kwargs
        if return_dict is None:
            return_dict = bool(getattr(self.config, "return_dict", True))
        active_cache = cache if cache is not None else past_key_values

        if use_cache is None:
            use_cache = active_cache is not None
        if use_cache and active_cache is None:
            active_cache = KerbalHybridCache(self.config.n_layers)

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify only one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        _, t, _ = x.shape

        doc_reset_mask: Tensor | None = None
        if doc_ids is not None:
            doc_reset_mask = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=False)
        elif active_cache is None and reset_on_eos and input_ids is not None:
            if self.config.eos_token_id is not None:
                doc_ids, doc_reset_mask = _compute_doc_boundaries(
                    input_ids, int(self.config.eos_token_id)
                )

        all_hidden_states: list[Tensor] | None = [] if output_hidden_states else None
        for block in self.layers:
            if all_hidden_states is not None:
                all_hidden_states.append(x)
            x = block(
                x,
                cache=active_cache,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
            )

        if active_cache is not None:
            active_cache.advance(t)

        x = self.norm(x)
        if all_hidden_states is not None:
            all_hidden_states.append(x)

        x_head = x if x.dtype == self.lm_head.weight.dtype else x.to(self.lm_head.weight.dtype)
        logits = self.lm_head(x_head)

        loss: Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if doc_reset_mask is not None:
                shift_labels = shift_labels.masked_fill(doc_reset_mask[:, 1:], -100)
            loss = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        out_cache = active_cache if use_cache else None
        if not return_dict:
            output = (logits, out_cache)
            if all_hidden_states is not None:
                output = (*output, tuple(all_hidden_states))
            return (loss, *output) if loss is not None else output

        cache_kwarg = {_OUTPUT_CACHE_KEY: out_cache}
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=tuple(all_hidden_states) if all_hidden_states is not None else None,
            **cache_kwarg,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: Tensor,
        past_key_values: KerbalHybridCache | None = None,
        cache: KerbalHybridCache | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        active_cache = cache if cache is not None else past_key_values
        if use_cache and active_cache is None:
            active_cache = KerbalHybridCache(self.config.n_layers)

        if active_cache is not None and active_cache.get_seq_length() > 0:
            if input_ids.shape[1] > 1:
                input_ids = input_ids[:, -1:]
            inputs_embeds = None

        model_inputs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "use_cache": use_cache,
            _OUTPUT_CACHE_KEY: active_cache if use_cache else None,
        }
        if inputs_embeds is not None:
            model_inputs["inputs_embeds"] = inputs_embeds
        else:
            model_inputs["input_ids"] = input_ids
        return model_inputs
'''


def _expand_group_scales(scales: Tensor, k: int, group_size: int | None) -> Tensor:
    scales_f = scales.float()
    if group_size is None:
        return scales_f.expand(scales_f.shape[0], k)
    return scales_f.repeat_interleave(int(group_size), dim=-1)[:, :k]


def _is_bitlinear_weight(name: str) -> bool:
    return name.endswith(_BITLINEAR_SUFFIXES)


def _load_source_state(
    source: nn.Module | Mapping[str, Tensor] | str | Path,
    model_config: ModelConfig | Mapping[str, Any] | None = None,
) -> tuple[dict[str, Tensor], ModelConfig]:
    if isinstance(source, nn.Module):
        cfg_obj = getattr(source, "config", None)
        if model_config is not None:
            cfg = (
                model_config
                if isinstance(model_config, ModelConfig)
                else ModelConfig.from_dict(dict(model_config))
            )
        elif isinstance(cfg_obj, ModelConfig):
            cfg = cfg_obj
        elif isinstance(cfg_obj, Mapping):
            cfg = ModelConfig.from_dict(dict(cfg_obj))
        else:
            raise ValueError("ModelConfig must be provided when exporting a module without .config")
        state = {k: v.detach().cpu() for k, v in source.state_dict().items()}
        return state, cfg

    if isinstance(source, (str, Path)):
        payload = torch.load(Path(source), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise TypeError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
        raw_state = payload.get("model", payload)
        if not isinstance(raw_state, Mapping):
            raise TypeError("Checkpoint 'model' entry must be a state_dict mapping")
        raw_cfg = model_config if model_config is not None else payload.get("model_config")
        if raw_cfg is None:
            raise ValueError(
                "Checkpoint does not contain 'model_config'; pass model_config explicitly"
            )
        cfg = (
            raw_cfg
            if isinstance(raw_cfg, ModelConfig)
            else ModelConfig.from_dict(dict(raw_cfg))
        )
        cleaned: dict[str, Tensor] = {}
        for k, v in raw_state.items():
            if not isinstance(v, Tensor):
                continue
            cleaned[k.removeprefix("_orig_mod.")] = v.detach().cpu()
        return cleaned, cfg

    if isinstance(source, Mapping):
        if model_config is None:
            raise ValueError("model_config is required when exporting from a raw state_dict")
        cfg = (
            model_config
            if isinstance(model_config, ModelConfig)
            else ModelConfig.from_dict(dict(model_config))
        )
        return {k: v.detach().cpu() for k, v in source.items() if isinstance(v, Tensor)}, cfg

    raise TypeError(f"Unsupported source type for HF export: {type(source).__name__}")


def _write_kerbal_tokenizer_config(
    out_dir: Path,
    *,
    max_seq_len: int,
    tokenizer_json_path: Path,
) -> dict[str, int | None]:
    """Synthesize ``tokenizer_config.json`` for a Kerbal 32k BPE ``tokenizer.json``."""
    bos_id: int | None = None
    eos_id: int | None = None
    pad_id: int | None = None
    added_tokens_decoder: dict[str, dict[str, Any]] = {}

    try:
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    except Exception:
        raw = {}

    if isinstance(raw, dict):
        for entry in raw.get("added_tokens", []):
            if not isinstance(entry, dict):
                continue
            tid = entry.get("id")
            content = entry.get("content")
            if tid is None or not isinstance(content, str):
                continue
            tid_int = int(tid)
            added_tokens_decoder[str(tid_int)] = {
                "content": content,
                "lstrip": bool(entry.get("lstrip", False)),
                "normalized": bool(entry.get("normalized", False)),
                "rstrip": bool(entry.get("rstrip", False)),
                "single_word": bool(entry.get("single_word", False)),
                "special": bool(entry.get("special", True)),
            }
            if content == "<|bos|>":
                bos_id = tid_int
            elif content == "<|eos|>":
                eos_id = tid_int
            elif content == "<|pad|>":
                pad_id = tid_int

        vocab = raw.get("model", {}).get("vocab", {}) if isinstance(raw.get("model"), dict) else {}
        if isinstance(vocab, dict):
            if bos_id is None and "<|bos|>" in vocab:
                bos_id = int(vocab["<|bos|>"])
            if eos_id is None and "<|eos|>" in vocab:
                eos_id = int(vocab["<|eos|>"])
            if pad_id is None and "<|pad|>" in vocab:
                pad_id = int(vocab["<|pad|>"])

    tok_cfg: dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|bos|>",
        "eos_token": "<|eos|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "clean_up_tokenization_spaces": False,
        "model_max_length": int(max_seq_len),
    }
    if added_tokens_decoder:
        tok_cfg["added_tokens_decoder"] = added_tokens_decoder

    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8"
    )
    return {"bos_token_id": bos_id, "eos_token_id": eos_id, "pad_token_id": pad_id}


def _export_tokenizer(
    tokenizer: Any,
    out_dir: Path,
    *,
    max_seq_len: int,
) -> tuple[list[str], dict[str, int | None]]:
    """Copy or save tokenizer artifacts into ``out_dir`` and return special token IDs."""
    special_ids: dict[str, int | None] = {
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
    }
    written: list[str] = []
    if tokenizer is None:
        return written, special_ids

    # Case 1: Live HF PreTrainedTokenizerBase object.
    if hasattr(tokenizer, "save_pretrained") and callable(tokenizer.save_pretrained):
        tokenizer.save_pretrained(str(out_dir))
        for fname in _TOKENIZER_FILES:
            if (out_dir / fname).is_file():
                written.append(fname)
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            val = getattr(tokenizer, key, None)
            if val is not None:
                special_ids[key] = int(val)
        return written, special_ids

    # Case 2: Live KerbalTokenizer object.
    if hasattr(tokenizer, "save") and callable(tokenizer.save) and hasattr(tokenizer, "eos_id"):
        tok_path = Path(tokenizer.save(out_dir / "tokenizer.json"))
        written.append(tok_path.name)
        inferred = _write_kerbal_tokenizer_config(
            out_dir, max_seq_len=max_seq_len, tokenizer_json_path=tok_path
        )
        written.append("tokenizer_config.json")
        special_ids["bos_token_id"] = (
            int(tokenizer.bos_id) if getattr(tokenizer, "bos_id", None) is not None else inferred["bos_token_id"]
        )
        special_ids["eos_token_id"] = (
            int(tokenizer.eos_id) if getattr(tokenizer, "eos_id", None) is not None else inferred["eos_token_id"]
        )
        special_ids["pad_token_id"] = (
            int(tokenizer.pad_id) if getattr(tokenizer, "pad_id", None) is not None else inferred["pad_token_id"]
        )
        return written, special_ids

    if not isinstance(tokenizer, (str, Path)):
        raise TypeError(f"Unsupported tokenizer argument type: {type(tokenizer).__name__}")

    tok_path = Path(tokenizer)
    if tok_path.is_file():
        dst = out_dir / "tokenizer.json"
        shutil.copy2(tok_path, dst)
        written.append("tokenizer.json")
        # Copy sibling HF tokenizer files if present (e.g. tokenizer_config.json).
        has_cfg = False
        for fname in _TOKENIZER_FILES:
            if fname == "tokenizer.json":
                continue
            sibling = tok_path.parent / fname
            if sibling.is_file():
                shutil.copy2(sibling, out_dir / fname)
                written.append(fname)
                if fname == "tokenizer_config.json":
                    has_cfg = True
        if not has_cfg:
            inferred = _write_kerbal_tokenizer_config(
                out_dir, max_seq_len=max_seq_len, tokenizer_json_path=dst
            )
            written.append("tokenizer_config.json")
            special_ids.update(inferred)
        else:
            special_ids.update(_read_special_ids_from_dir(out_dir))
        return written, special_ids

    if tok_path.is_dir():
        for fname in _TOKENIZER_FILES:
            src_f = tok_path / fname
            if src_f.is_file():
                shutil.copy2(src_f, out_dir / fname)
                written.append(fname)
        if "tokenizer.json" in written and "tokenizer_config.json" not in written:
            inferred = _write_kerbal_tokenizer_config(
                out_dir, max_seq_len=max_seq_len, tokenizer_json_path=out_dir / "tokenizer.json"
            )
            written.append("tokenizer_config.json")
            special_ids.update(inferred)
        else:
            special_ids.update(_read_special_ids_from_dir(out_dir))
        if not written:
            raise FileNotFoundError(
                f"No tokenizer files found in directory {tok_path} "
                f"(expected one of {', '.join(_TOKENIZER_FILES)})"
            )
        return written, special_ids

    # Case 3: Hugging Face Hub repo ID (e.g. "Qwen/Qwen3-4B-Base").
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Exporting tokenizer from HF repo ID {str(tokenizer)!r} requires 'transformers'."
        ) from exc
    hf_tok = AutoTokenizer.from_pretrained(str(tokenizer))
    return _export_tokenizer(hf_tok, out_dir, max_seq_len=max_seq_len)


def _read_special_ids_from_dir(tok_dir: Path) -> dict[str, int | None]:
    out: dict[str, int | None] = {
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
    }
    cfg_path = tok_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        return out
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return out
    if not isinstance(cfg, dict):
        return out

    # Map token string -> id via added_tokens_decoder if available.
    token_to_id: dict[str, int] = {}
    decoder = cfg.get("added_tokens_decoder", {})
    if isinstance(decoder, dict):
        for tid_str, meta in decoder.items():
            if isinstance(meta, dict) and isinstance(meta.get("content"), str):
                token_to_id[meta["content"]] = int(tid_str)

    for id_key, tok_key in (
        ("bos_token_id", "bos_token"),
        ("eos_token_id", "eos_token"),
        ("pad_token_id", "pad_token"),
    ):
        if cfg.get(id_key) is not None:
            out[id_key] = int(cfg[id_key])
            continue
        tok_val = cfg.get(tok_key)
        if isinstance(tok_val, dict):
            tok_val = tok_val.get("content")
        if isinstance(tok_val, str) and tok_val in token_to_id:
            out[id_key] = token_to_id[tok_val]
    return out


def export_hf(
    source: nn.Module | Mapping[str, Tensor] | str | Path,
    output_dir: str | Path,
    *,
    dtype: ExportDtype = "bf16",
    tokenizer: Any = None,
    model_config: ModelConfig | Mapping[str, Any] | None = None,
    model_name: str | None = None,
) -> HFExportSummary:
    """Export a Kerbal checkpoint or module to a self-contained Hugging Face directory.

    Args:
        source: Path to a Kerbal ``.pt`` checkpoint, a ``KerbalForCausalLM`` module,
            or a raw ``state_dict`` mapping.
        output_dir: Destination directory for the HF model artifacts.
        dtype: Weight storage dtype in ``model.safetensors`` (``"bf16"``, ``"fp32"``, or ``"fp16"``).
        tokenizer: Optional tokenizer path (``tokenizer.json`` or directory), HF repo ID
            (e.g. ``"Qwen/Qwen3-4B-Base"``), or live tokenizer object.
        model_config: Optional ``ModelConfig`` override (required for raw ``state_dict`` inputs).
        model_name: Optional model name override for ``config.json``.

    Returns:
        :class:`HFExportSummary` with byte counts, tensor counts, and exported tokenizer files.
    """
    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Exporting Hugging Face safetensors requires the 'safetensors' package. "
            "Install it with `pip install safetensors`."
        ) from exc

    dtype_key = str(dtype).strip().lower()
    if dtype_key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype!r} (expected one of bf16, fp32, fp16)")
    torch_dtype, hf_dtype_str = _DTYPE_MAP[dtype_key]

    state_dict, cfg = _load_source_state(source, model_config=model_config)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export tokenizer files (if provided) and resolve special token IDs.
    tokenizer_files, tok_special_ids = _export_tokenizer(
        tokenizer, out_dir, max_seq_len=cfg.max_seq_len
    )

    eos_token_id = (
        cfg.eos_token_id if cfg.eos_token_id is not None else tok_special_ids["eos_token_id"]
    )
    bos_token_id = tok_special_ids["bos_token_id"]
    pad_token_id = tok_special_ids["pad_token_id"]

    # 2. Prepare exact dequantized ternary-ready safetensors state_dict.
    export_tensors: dict[str, Tensor] = {}
    bitlinear_count = 0

    for name, tensor in state_dict.items():
        if cfg.tie_word_embeddings and name == "lm_head.weight":
            # Safetensors rejects shared memory; KerbalHFForCausalLM ties lm_head -> embed_tokens.
            continue
        if name.endswith(".inv_freq"):
            # Non-persistent RoPE buffer recomputed deterministically from rope_theta & head_dim.
            continue

        if cfg.use_bitlinear and _is_bitlinear_weight(name):
            w_q, gamma = quantize_ternary_absmean(
                tensor.detach().cpu(), group_size=cfg.bitlinear_group_size
            )
            w_deq = w_q.float() * _expand_group_scales(
                gamma, int(tensor.shape[1]), cfg.bitlinear_group_size
            )
            export_tensors[name] = w_deq.to(dtype=torch_dtype).contiguous()
            bitlinear_count += 1
        else:
            export_tensors[name] = tensor.detach().cpu().to(dtype=torch_dtype).contiguous()

    safetensors_path = out_dir / "model.safetensors"
    save_file(export_tensors, str(safetensors_path), metadata={"format": "pt"})

    # 3. Write standalone configuration_kerbal.py & modeling_kerbal.py.
    (out_dir / "configuration_kerbal.py").write_text(CONFIGURATION_KERBAL_PY, encoding="utf-8")
    (out_dir / "modeling_kerbal.py").write_text(MODELING_KERBAL_PY, encoding="utf-8")

    # 4. Write config.json with auto_map and all Kerbal hyperparameters.
    config_payload: dict[str, Any] = {
        "architectures": ["KerbalHFForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_kerbal.KerbalHFConfig",
            "AutoModelForCausalLM": "modeling_kerbal.KerbalHFForCausalLM",
        },
        "model_type": "kerbal",
        "name": model_name or cfg.name,
        "vocab_size": cfg.vocab_size,
        "d_model": cfg.d_model,
        "hidden_size": cfg.d_model,
        "n_layers": cfg.n_layers,
        "num_hidden_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "num_attention_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "deltanet_ratio": cfg.deltanet_ratio,
        "deltanet_chunk_size": cfg.deltanet_chunk_size,
        "ffn_hidden": cfg.ffn_hidden,
        "intermediate_size": cfg.ffn_hidden,
        "max_seq_len": cfg.max_seq_len,
        "max_position_embeddings": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "use_bitlinear": cfg.use_bitlinear,
        "bitlinear_group_size": cfg.bitlinear_group_size,
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        "use_cache": True,
        "dtype": hf_dtype_str,
        "torch_dtype": hf_dtype_str,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Write generation_config.json.
    gen_payload: dict[str, Any] = {
        "do_sample": False,
        "use_cache": True,
    }
    if bos_token_id is not None:
        gen_payload["bos_token_id"] = bos_token_id
    if eos_token_id is not None:
        gen_payload["eos_token_id"] = eos_token_id
    if pad_token_id is not None:
        gen_payload["pad_token_id"] = pad_token_id
    (out_dir / "generation_config.json").write_text(
        json.dumps(gen_payload, indent=2) + "\n", encoding="utf-8"
    )

    safetensors_bytes = safetensors_path.stat().st_size
    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())

    return HFExportSummary(
        output_dir=str(out_dir),
        dtype=hf_dtype_str,
        total_bytes=total_bytes,
        safetensors_bytes=safetensors_bytes,
        tensor_count=len(export_tensors),
        bitlinear_tensor_count=bitlinear_count,
        vocab_size=cfg.vocab_size,
        eos_token_id=eos_token_id,
        bitlinear_group_size=cfg.bitlinear_group_size,
        tie_word_embeddings=cfg.tie_word_embeddings,
        tokenizer_files=tokenizer_files,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kerbal export-hf",
        description="Export a Kerbal .pt checkpoint to a self-contained Hugging Face directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to input Kerbal .pt checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output Hugging Face directory.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Path to tokenizer.json, local tokenizer directory, or HF repo ID (e.g. Qwen/Qwen3-4B-Base).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=("bf16", "fp32", "fp16"),
        default="bf16",
        help="Weight dtype in model.safetensors (default: bf16).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional model name override in config.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit export summary as JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = export_hf(
        args.checkpoint,
        args.output,
        dtype=args.dtype,
        tokenizer=args.tokenizer,
        model_name=args.name,
    )

    if args.json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        size_mb = summary.total_bytes / (1024 * 1024)
        print(
            f"Exported Hugging Face model: {summary.output_dir} "
            f"({summary.total_bytes:,} bytes / {size_mb:.2f} MiB, "
            f"{summary.tensor_count} tensors, dtype={summary.dtype})"
        )
        print(
            f"  vocab_size={summary.vocab_size} eos_token_id={summary.eos_token_id} "
            f"bitlinear_group_size={summary.bitlinear_group_size} "
            f"bitlinear_tensors={summary.bitlinear_tensor_count} "
            f"tied_embeddings={summary.tie_word_embeddings}"
        )
        if summary.tokenizer_files:
            print(f"  tokenizer_files={', '.join(summary.tokenizer_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

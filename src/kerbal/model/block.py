"""Transformer block combining either GatedDeltaNet or GQAAttention with ReLU2BitFFN."""

from __future__ import annotations

from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.model.gated_deltanet import GatedDeltaNet
from kerbal.model.gqa_attention import GQAAttention
from kerbal.model.norms import RMSNorm
from kerbal.model.sparse_ffn import ReLU2BitFFN
from kerbal.model.state import HybridCache


class KerbalBlock(nn.Module):
    """Single pre-norm residual block for Kerbal's hybrid architecture."""

    def __init__(self, config: ModelConfig, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type

        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        if layer_type == "deltanet":
            self.mixer: nn.Module = GatedDeltaNet(config)
        elif layer_type == "gqa":
            self.mixer = GQAAttention(config)
        else:
            raise ValueError(f"Unsupported layer_type {layer_type!r} at layer {layer_idx}")

        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = ReLU2BitFFN(
            config.d_model,
            config.ffn_hidden,
            group_size=config.bitlinear_group_size,
            rms_norm_eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )

    def forward(
        self,
        x: Tensor,
        cache: HybridCache | None = None,
        doc_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(hidden_states, aux_l1_loss, activation_sparsity)``."""
        x = x + self.mixer(
            self.attn_norm(x),
            cache=cache,
            layer_idx=self.layer_idx,
            doc_ids=doc_ids,
        )
        ffn_out, aux_l1, sparsity = self.ffn(self.ffn_norm(x))
        x = x + ffn_out
        return x, aux_l1, sparsity

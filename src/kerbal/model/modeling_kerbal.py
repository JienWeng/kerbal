"""Top-level Kerbal causal language model with QAT and packed .bitbin export/load."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from kerbal.config import ModelConfig
from kerbal.model.block import KerbalBlock
from kerbal.model.norms import RMSNorm
from kerbal.model.sparse_ffn import KerbalBitLinear
from kerbal.model.state import HybridCache


@torch.library.custom_op("kerbal::doc_boundaries", mutates_args=())
def _doc_boundaries_op(input_ids: Tensor, eos_token_id: int) -> tuple[Tensor, Tensor]:
    is_eos = input_ids == eos_token_id
    doc_reset_mask = F.pad(is_eos[:, :-1], (1, 0), value=False)
    doc_ids = doc_reset_mask.to(torch.long).cumsum(dim=-1)
    return doc_ids, doc_reset_mask


@_doc_boundaries_op.register_fake
def _doc_boundaries_fake(input_ids: Tensor, eos_token_id: int) -> tuple[Tensor, Tensor]:
    del eos_token_id
    return (
        torch.empty_like(input_ids, dtype=torch.long),
        torch.empty_like(input_ids, dtype=torch.bool),
    )


def compute_doc_boundaries(
    input_ids: Tensor,
    eos_token_id: int,
) -> tuple[Tensor, Tensor]:
    """Compute per-token document IDs and reset mask from ``eos_token_id``.

    The ``<|eos|>`` token itself belongs to the ending document; the token
    immediately following ``<|eos|>`` starts a new document and has
    ``doc_reset_mask == True``.
    """
    if torch.compiler.is_compiling() and input_ids.is_cuda:
        return _doc_boundaries_op(input_ids, int(eos_token_id))
    is_eos = input_ids == eos_token_id
    doc_reset_mask = F.pad(is_eos[:, :-1], (1, 0), value=False)
    doc_ids = doc_reset_mask.to(torch.long).cumsum(dim=-1)
    return doc_ids, doc_reset_mask


class KerbalForCausalLM(nn.Module):
    """Scratch 1.58-bit Hybrid Gated DeltaNet + GQA + Double-Sparse ReLU^2 Causal LM."""

    def __init__(self, config: ModelConfig | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        self.config = config
        self.layer_types = config.layer_types()

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [KerbalBlock(config, i, ltype) for i, ltype in enumerate(self.layer_types)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.gradient_checkpointing: bool = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply GPT-style normal init with residual depth scaling."""
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.config.n_layers)

        if not self.embed_tokens.weight.is_meta:
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
            if not self.config.tie_word_embeddings:
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

            for name, module in self.named_modules():
                if isinstance(module, KerbalBitLinear):
                    if name.endswith(("o_proj", "down_proj")):
                        nn.init.normal_(module.weight, mean=0.0, std=resid_std)
                    else:
                        nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                    if module.subln_weight is not None:
                        nn.init.ones_(module.subln_weight)
                elif isinstance(module, nn.Linear) and module is not self.lm_head:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        if name.endswith("alpha_proj"):
                            nn.init.constant_(module.bias, 2.0)
                        elif name.endswith("beta_proj"):
                            nn.init.constant_(module.bias, 0.0)
                        else:
                            nn.init.zeros_(module.bias)
                elif isinstance(module, RMSNorm):
                    nn.init.ones_(module.weight)

    def iter_bitlinear_modules(self) -> Iterator[tuple[str, nn.Module]]:
        """Yield ``(qualified_name, module)`` for every ``KerbalBitLinear`` layer."""
        for name, module in self.named_modules():
            if isinstance(module, KerbalBitLinear):
                yield name, module

    def set_qat_enabled(self, enabled: bool) -> None:
        """Enable or disable ternary STE quantization across all BitLinear layers."""
        for _, module in self.iter_bitlinear_modules():
            if isinstance(module, KerbalBitLinear):
                module.set_qat_enabled(enabled)

    def set_qat_factor(self, factor: float) -> None:
        """Enable QAT when ``factor > 0`` (integrates with WSD ``qat_warmup_steps``)."""
        self.set_qat_enabled(float(factor) > 0.0)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable or disable per-block activation checkpointing during training."""
        self.gradient_checkpointing = bool(enabled)

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique parameters (deduplicating tied embeddings)."""
        seen: set[int] = set()
        total = 0
        embed_id = id(self.embed_tokens.weight)
        for p in self.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if non_embedding and pid == embed_id:
                continue
            total += p.numel()
        return total

    def get_output_embeddings(self) -> nn.Linear:
        """Return the output LM-head projection module."""
        return self.lm_head

    def forward_hidden(
        self,
        input_ids: Tensor,
        cache: HybridCache | None = None,
        eos_token_id: int | None = None,
        reset_on_eos: bool = True,
        doc_ids: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run backbone forward pass up to final RMSNorm without materializing full logits."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape [B, T], got {tuple(input_ids.shape)}")
        _, t = input_ids.shape

        doc_reset_mask: Tensor | None = None
        if doc_ids is not None:
            if tuple(doc_ids.shape) != tuple(input_ids.shape):
                raise ValueError(
                    f"Expected doc_ids of shape {tuple(input_ids.shape)}, got {tuple(doc_ids.shape)}"
                )
            doc_reset_mask = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=False)
        elif cache is None and reset_on_eos:
            effective_eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
            if effective_eos_id is not None:
                doc_ids, doc_reset_mask = compute_doc_boundaries(input_ids, effective_eos_id)

        x = self.embed_tokens(input_ids)

        aux_l1_sum: Tensor | None = None
        sparsity_sum: Tensor | None = None
        use_ckpt = self.gradient_checkpointing and self.training and cache is None
        for block in self.layers:
            if use_ckpt:
                x, aux_l1, sparsity = grad_checkpoint(block, x, None, doc_ids, use_reentrant=False)
            else:
                x, aux_l1, sparsity = block(x, cache=cache, doc_ids=doc_ids)
            aux_l1_sum = aux_l1 if aux_l1_sum is None else aux_l1_sum + aux_l1
            sparsity_sum = sparsity if sparsity_sum is None else sparsity_sum + sparsity

        if cache is not None:
            cache.advance(t)

        x = self.norm(x)

        n_layers = float(len(self.layers))
        mean_aux_l1 = aux_l1_sum / n_layers if aux_l1_sum is not None else x.new_zeros(())
        mean_sparsity = sparsity_sum / n_layers if sparsity_sum is not None else x.new_zeros(())
        return {
            "hidden_states": x,
            "cache": cache,
            "aux_l1_loss": mean_aux_l1,
            "sparsity": mean_sparsity,
            "doc_reset_mask": doc_reset_mask,
        }

    def forward(
        self,
        input_ids: Tensor,
        cache: HybridCache | None = None,
        labels: Tensor | None = None,
        return_aux: bool = False,
        return_hidden_states: bool = False,
        eos_token_id: int | None = None,
        reset_on_eos: bool = True,
        doc_ids: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run forward pass and return logits (or hidden states), optional loss, aux stats, and cache."""
        hidden_out = self.forward_hidden(
            input_ids,
            cache=cache,
            eos_token_id=eos_token_id,
            reset_on_eos=reset_on_eos,
            doc_ids=doc_ids,
        )
        x: Tensor = hidden_out["hidden_states"]
        mean_aux_l1: Tensor = hidden_out["aux_l1_loss"]
        mean_sparsity: Tensor = hidden_out["sparsity"]
        doc_reset_mask: Tensor | None = hidden_out["doc_reset_mask"]

        if return_hidden_states and labels is None:
            out: dict[str, Any] = {
                "hidden_states": x,
                "cache": cache,
            }
            if return_aux:
                out["aux_l1_loss"] = mean_aux_l1
                out["sparsity"] = mean_sparsity
            return out

        x_head = x if x.dtype == self.lm_head.weight.dtype else x.to(self.lm_head.weight.dtype)
        logits = self.lm_head(x_head)

        out = {
            "logits": logits,
            "cache": cache,
        }
        if return_hidden_states:
            out["hidden_states"] = x

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if doc_reset_mask is not None:
                shift_labels = shift_labels.masked_fill(doc_reset_mask[:, 1:], -100)
            ce_loss = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            out["loss"] = ce_loss + self.config.relu2_l1_weight * mean_aux_l1
            out["aux_l1_loss"] = mean_aux_l1
            out["sparsity"] = mean_sparsity
        elif return_aux:
            out["aux_l1_loss"] = mean_aux_l1
            out["sparsity"] = mean_sparsity

        return out

    def export_packed_state(self, fmt: str = "T5_160") -> dict[str, Any]:
        """Export model weights into a packed ternary state dictionary."""
        if fmt not in ("T5_160", "BP2_200"):
            raise ValueError(f"Unsupported pack format: {fmt!r}")

        bitlinear_entries: dict[str, dict[str, Any]] = {}
        bitlinear_param_names: set[str] = set()
        for name, module in self.iter_bitlinear_modules():
            if isinstance(module, KerbalBitLinear):
                bitlinear_entries[name] = module.export_packed(fmt=fmt)
                for p_name, _ in module.named_parameters(recurse=False):
                    bitlinear_param_names.add(f"{name}.{p_name}")

        non_bitlinear: dict[str, Tensor] = {}
        for name, param in self.named_parameters():
            if name in bitlinear_param_names:
                continue
            if self.config.tie_word_embeddings and name == "lm_head.weight":
                continue
            non_bitlinear[name] = param.detach().cpu().clone()

        return {
            "format": fmt,
            "config": self.config.to_dict(),
            "bitlinear": bitlinear_entries,
            "non_bitlinear": non_bitlinear,
        }

    @classmethod
    def from_packed_state(
        cls,
        state: dict[str, Any],
        runtime_format: str = "BP2_200",
    ) -> KerbalForCausalLM:
        """Reconstruct a packed-inference ``KerbalForCausalLM`` from exported state."""
        if runtime_format not in ("T5_160", "BP2_200"):
            raise ValueError(f"Unsupported runtime format: {runtime_format!r}")

        config = ModelConfig.from_dict(state["config"])
        model = cls(config)

        non_bitlinear: dict[str, Tensor] = state["non_bitlinear"]
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, tensor in non_bitlinear.items():
                if name in params:
                    params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))

        bitlinear_entries: dict[str, dict[str, Any]] = state["bitlinear"]
        for name, module in model.iter_bitlinear_modules():
            if isinstance(module, KerbalBitLinear) and name in bitlinear_entries:
                is_down_proj = name.endswith(".ffn.down_proj")
                module.load_packed_state(
                    bitlinear_entries[name],
                    runtime_format=runtime_format,
                    double_sparse=(is_down_proj and runtime_format == "BP2_200"),
                )

        model.eval()
        return model

"""Kerbal inference engine with chunked prefill and CUDA-Graph decode."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.infer.exporter import TernaryFormat, load_model_from_bitbin


@dataclass
class GenerationConfig:
    """Sampling and decode runtime settings for :class:`KerbalEngine`."""

    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.0
    eos_token_id: int | None = None
    prefill_chunk_size: int = 512
    use_cuda_graph: bool = True
    seed: int | None = None


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    generated_ids: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample next token IDs ``[B, 1]`` from final-step logits ``[B, V]``."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}")

    scores = logits.float()
    if repetition_penalty != 1.0 and generated_ids is not None and generated_ids.numel() > 0:
        for row in range(scores.size(0)):
            seen = torch.unique(generated_ids[row])
            row_scores = scores[row, seen]
            scores[row, seen] = torch.where(
                row_scores < 0,
                row_scores * repetition_penalty,
                row_scores / repetition_penalty,
            )

    if temperature <= 0.0:
        return scores.argmax(dim=-1, keepdim=True)

    scores = scores / float(temperature)
    if top_k > 0 and top_k < scores.size(-1):
        kth_vals = torch.topk(scores, top_k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth_vals, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        probs = F.softmax(sorted_scores, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(dim=-1, index=sorted_indices, src=sorted_scores)

    probs = F.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def _get_cache_position(cache: Any) -> int | None:
    if cache is None:
        return None
    for attr in ("seq_pos", "pos", "seq_len", "seen_tokens", "offset", "_pos"):
        val = getattr(cache, attr, None)
        if isinstance(val, int):
            return val
    return None


class KerbalEngine:
    """Chunked-prefill and single-graph CUDA-Graph decode engine for Kerbal."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any | None = None,
        *,
        model_config: Any | None = None,
        cache_cls: Any | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        max_seq_len: int | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.dtype = dtype or (
            torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        model_attr_cfg = getattr(model, "config", None)
        if model_config is None or (
            isinstance(model_config, dict)
            and model_attr_cfg is not None
            and not isinstance(model_attr_cfg, dict)
        ):
            self.model_config = model_attr_cfg
        else:
            self.model_config = model_config
        self.cache_cls = cache_cls
        self.max_seq_len = max_seq_len
        self.use_cuda_graph = bool(use_cuda_graph)

        self.used_cuda_graph = False
        self._cuda_graph_fallback_reason: str | None = None
        self._graph: Any | None = None
        self._graph_static_input: Tensor | None = None
        self._graph_static_logits: Tensor | None = None
        self._graph_batch_size: int = 0
        self._graph_cache: Any | None = None

    @classmethod
    def from_bitbin(
        cls,
        path: str | Path,
        *,
        model_cls: Any | None = None,
        tokenizer: Any | None = None,
        runtime_format: TernaryFormat = "BP2_200",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        use_cuda_graph: bool = True,
        verify: bool = True,
    ) -> KerbalEngine:
        """Load a verified ``.bitbin`` checkpoint directly into a ready ``KerbalEngine``."""
        target_device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model, bundle = load_model_from_bitbin(
            path,
            model_cls=model_cls,
            runtime_format=runtime_format,
            device=target_device,
            verify=verify,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            model_config=bundle.get("model_config"),
            device=target_device,
            dtype=dtype,
            use_cuda_graph=use_cuda_graph,
        )

    def _allocate_cache(self, batch_size: int, max_seq_len: int) -> Any | None:
        if self.cache_cls is not None and hasattr(self.cache_cls, "allocate"):
            return self.cache_cls.allocate(
                self.model_config, batch_size, max_seq_len, self.device, self.dtype
            )
        alloc_fn = getattr(self.model, "allocate_cache", None)
        if callable(alloc_fn):
            return alloc_fn(batch_size=batch_size, max_seq_len=max_seq_len, device=self.device, dtype=self.dtype)
        try:
            from kerbal.model.state import HybridCache  # type: ignore[import-not-found]

            return HybridCache.allocate(
                self.model_config, batch_size, max_seq_len, self.device, self.dtype
            )
        except Exception:
            return None

    def _forward_step(self, input_ids: Tensor, cache: Any | None) -> tuple[Tensor, Any | None]:
        pos_before = _get_cache_position(cache)
        try:
            out = self.model(input_ids, cache=cache)
        except TypeError:
            out = self.model(input_ids)

        if isinstance(out, dict):
            logits = out["logits"]
            out_cache = out.get("cache", cache)
        else:
            logits = out
            out_cache = cache

        if out_cache is not None and hasattr(out_cache, "advance"):
            pos_after = _get_cache_position(out_cache)
            if pos_before is not None and pos_after == pos_before:
                out_cache.advance(int(input_ids.size(1)))

        return logits, out_cache

    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        cache: Any | None = None,
        chunk_size: int = 512,
    ) -> tuple[Tensor, Any | None]:
        """Run chunked prefill over ``input_ids [B, L]`` and return last-token logits ``[B, V]``."""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError(f"Expected non-empty 2D input_ids [B, L], got shape {tuple(input_ids.shape)}")
        chunk = max(1, int(chunk_size))
        seq_len = int(input_ids.size(1))
        last_logits: Tensor | None = None
        for start in range(0, seq_len, chunk):
            end = min(seq_len, start + chunk)
            step_logits, cache = self._forward_step(input_ids[:, start:end], cache)
            last_logits = step_logits[:, -1, :]
        assert last_logits is not None
        return last_logits, cache

    def _maybe_capture_cuda_graph(self, batch_size: int, cache: Any | None) -> bool:
        if not (
            self.use_cuda_graph
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and 1 <= batch_size <= 8
            and cache is not None
        ):
            self.used_cuda_graph = False
            return False

        if (
            self._graph is not None
            and self._graph_batch_size == batch_size
            and self._graph_cache is cache
        ):
            self.used_cuda_graph = True
            return True

        has_static_flag = hasattr(cache, "static_mask_mode")
        prev_static_flag = bool(getattr(cache, "static_mask_mode", False))
        try:
            if has_static_flag:
                cache.static_mask_mode = True
            static_in = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    if hasattr(cache, "reset"):
                        cache.reset()
                    _out_logits, _ = self._forward_step(static_in, cache)
                if hasattr(cache, "reset"):
                    cache.reset()
            torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_logits, _ = self._forward_step(static_in, cache)

            self._graph = graph
            self._graph_static_input = static_in
            self._graph_static_logits = captured_logits
            self._graph_batch_size = batch_size
            self._graph_cache = cache
            self.used_cuda_graph = True
            self._cuda_graph_fallback_reason = None
            return True
        except RuntimeError as exc:
            self._graph = None
            self._graph_static_input = None
            self._graph_static_logits = None
            self._graph_batch_size = 0
            self._graph_cache = None
            self.used_cuda_graph = False
            self._cuda_graph_fallback_reason = str(exc)
            return False
        finally:
            if has_static_flag:
                cache.static_mask_mode = prev_static_flag

    @torch.no_grad()
    def _decode_step(self, next_token: Tensor, cache: Any | None) -> tuple[Tensor, Any | None]:
        batch_size = int(next_token.size(0))
        if (
            self._graph is not None
            and self._graph_static_input is not None
            and self._graph_static_logits is not None
            and self._graph_batch_size == batch_size
            and self._graph_cache is cache
        ):
            self._graph_static_input.copy_(next_token)
            self._graph.replay()
            if cache is not None and isinstance(getattr(cache, "seq_pos", None), int):
                cache.seq_pos += 1
            return self._graph_static_logits[:, -1, :].clone(), cache
        logits, cache = self._forward_step(next_token, cache)
        return logits[:, -1, :], cache

    @torch.no_grad()
    def generate_tokens(
        self,
        input_ids: Tensor,
        gen_config: GenerationConfig | None = None,
    ) -> Iterator[Tensor]:
        """Stream generated token tensors of shape ``[B, 1]``."""
        cfg = gen_config or GenerationConfig(use_cuda_graph=self.use_cuda_graph)
        if cfg.max_new_tokens <= 0:
            return

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt = input_ids.to(device=self.device, dtype=torch.long)
        batch_size, prompt_len = int(prompt.size(0)), int(prompt.size(1))
        total_len = prompt_len + cfg.max_new_tokens
        if self.max_seq_len is not None:
            total_len = max(total_len, self.max_seq_len)

        cache = self._allocate_cache(batch_size, total_len)
        if cache is not None and hasattr(cache, "reset"):
            cache.reset()

        # Capture single-graph CUDA-Graph decode runner on CUDA before live prefill
        # so warmup/capture steps never corrupt the active request cache.
        if cfg.use_cuda_graph and self.device.type == "cuda" and torch.cuda.is_available():
            self._maybe_capture_cuda_graph(batch_size, cache)
            if cache is not None and hasattr(cache, "reset"):
                cache.reset()
        else:
            self.used_cuda_graph = False

        last_logits, cache = self.prefill(prompt, cache=cache, chunk_size=cfg.prefill_chunk_size)

        generator: torch.Generator | None = None
        if cfg.seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(cfg.seed))

        eos_id = cfg.eos_token_id
        if eos_id is None and self.tokenizer is not None:
            tok_eos = getattr(self.tokenizer, "eos_id", None)
            eos_id = None if tok_eos is None else int(tok_eos)

        generated = prompt
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for step_idx in range(cfg.max_new_tokens):
            next_tok = sample_next_token(
                last_logits,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
                repetition_penalty=cfg.repetition_penalty,
                generated_ids=generated if cfg.repetition_penalty != 1.0 else None,
                generator=generator,
            )
            if eos_id is not None:
                next_tok = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_tok, eos_id),
                    next_tok,
                )
            yield next_tok

            generated = torch.cat([generated, next_tok], dim=-1)
            if eos_id is not None:
                finished = finished | (next_tok.squeeze(-1) == eos_id)
                if bool(finished.all().item()):
                    break

            if step_idx + 1 < cfg.max_new_tokens:
                if cache is not None:
                    last_logits, cache = self._decode_step(next_tok, cache)
                else:
                    # Stateless fallback: feed full sequence so far.
                    logits_all, _ = self._forward_step(generated, None)
                    last_logits = logits_all[:, -1, :]

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        gen_config: GenerationConfig | None = None,
    ) -> Tensor:
        """Generate tokens and return full ``[B, prompt_len + new_len]`` tensor."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt = input_ids.to(device=self.device, dtype=torch.long)
        chunks = [prompt, *self.generate_tokens(prompt, gen_config=gen_config)]
        return torch.cat(chunks, dim=-1)

    def stream_text(
        self,
        prompt: str,
        gen_config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """Encode ``prompt`` with ``self.tokenizer`` and stream decoded reply pieces."""
        if self.tokenizer is None:
            raise ValueError("stream_text requires a tokenizer attached to KerbalEngine.")
        ids = self.tokenizer.encode(prompt)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        for tok in self.generate_tokens(inp, gen_config=gen_config):
            yield self.tokenizer.decode([int(tok[0, 0].item())])

    def generate_text(
        self,
        prompt: str,
        gen_config: GenerationConfig | None = None,
    ) -> str:
        """Generate and return the decoded continuation string for ``prompt``."""
        return "".join(self.stream_text(prompt, gen_config=gen_config))

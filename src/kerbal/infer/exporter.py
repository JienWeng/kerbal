"""SHA-256-verified ``.bitbin`` checkpoint exporter and loader for Kerbal.

Delegates ternary packing/unpacking to ``tritcore.format.bitpack`` (or
``tritcore.io``) when installed, with a bit-compatible standalone fallback so
CPU unit tests verify full byte-level roundtrip and SHA-256 tamper detection.

Container layout (little-endian):
- Fixed 28-byte header (``struct.Struct("<4sIIQQ")``):
    magic (4s): ``b"KBIT"``
    version (u32): ``1``
    flags (u32): reserved (``0``)
    header_json_len (u64)
    payload_len (u64)
- UTF-8 JSON header containing ``model_config``, ``tokenizer_meta``,
  ``storage_format``, ``state_schema``, ``extra_metadata``, and per-tensor
  metadata (dtype, shape, byte offset/length, and per-tensor SHA-256).
- Contiguous binary payload bytes.
- Trailing 32-byte global SHA-256 digest over ``fixed_header + header_json + payload``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BITBIN_MAGIC = b"KBIT"
BITBIN_VERSION = 1
_FIXED_HEADER_STRUCT = struct.Struct("<4sIIQQ")
_SHA256_LEN = 32

TernaryFormat = Literal["T5_160", "BP2_200"]
EmbDtype = Literal["bf16", "int8", "int4", "bfloat16", "float16", "float32"]

_EMB_DTYPE_ALIASES: dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
    "int8": "int8",
    "int4": "int4",
}

_EMB_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_EMBEDDING_TENSOR_NAMES = frozenset({
    "embed_tokens.weight",
    "tok_emb.weight",
    "tok_embeddings.weight",
    "wte.weight",
    "embed",
})


class BitBinIntegrityError(ValueError):
    """Raised when a ``.bitbin`` checkpoint fails header or SHA-256 verification."""


_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _build_t5_lut() -> Tensor:
    codes = torch.arange(243, dtype=torch.int32)
    cols: list[Tensor] = []
    cur = codes
    for _ in range(5):
        q = (cur * 171) >> 9
        r = cur - 3 * q
        cols.append((r - 1).to(torch.int8))
        cur = q
    return torch.stack(cols, dim=-1).contiguous()


_T5_LUT: Tensor = _build_t5_lut()


@dataclass
class StandalonePackedTernaryTensor:
    """Bit-compatible fallback matching ``tritcore.format.bitpack.PackedTernaryTensor``."""

    fmt: TernaryFormat
    orig_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    group_size: int | None
    scales: Tensor
    tile_m: int = 0
    tile_k: int = 0
    pos_plane: Tensor | None = None
    neg_plane: Tensor | None = None
    data: Tensor | None = None

    def __post_init__(self) -> None:
        if self.fmt not in ("BP2_200", "T5_160"):
            raise ValueError(f"Unsupported ternary format: {self.fmt!r}")
        if self.fmt == "BP2_200":
            if self.pos_plane is None or self.neg_plane is None:
                raise ValueError("BP2_200 requires both pos_plane and neg_plane.")
        elif self.data is None:
            raise ValueError("T5_160 requires data tensor.")

    @property
    def swizzled(self) -> bool:
        return self.fmt == "BP2_200" and self.tile_m > 0 and self.tile_k > 0

    def to(self, device: torch.device | str) -> StandalonePackedTernaryTensor:
        target = torch.device(device)
        return StandalonePackedTernaryTensor(
            fmt=self.fmt,
            orig_shape=self.orig_shape,
            padded_shape=self.padded_shape,
            group_size=self.group_size,
            scales=self.scales.to(device=target),
            tile_m=self.tile_m,
            tile_k=self.tile_k,
            pos_plane=None if self.pos_plane is None else self.pos_plane.to(device=target),
            neg_plane=None if self.neg_plane is None else self.neg_plane.to(device=target),
            data=None if self.data is None else self.data.to(device=target),
        )

    def nbytes(self) -> int:
        total = self.scales.numel() * self.scales.element_size()
        if self.pos_plane is not None:
            total += self.pos_plane.numel() * self.pos_plane.element_size()
        if self.neg_plane is not None:
            total += self.neg_plane.numel() * self.neg_plane.element_size()
        if self.data is not None:
            total += self.data.numel() * self.data.element_size()
        return total

    def bits_per_weight(self) -> float:
        m, k = self.orig_shape
        if m * k == 0:
            return 0.0
        return (self.nbytes() * 8.0) / float(m * k)


def _try_import_tritcore_format() -> Any | None:
    try:
        from tritcore.format import bitpack  # type: ignore[import-not-found]

        return bitpack
    except ImportError:
        return None


def _is_packed_ternary(obj: Any) -> bool:
    if isinstance(obj, StandalonePackedTernaryTensor):
        return True
    needed = ("fmt", "orig_shape", "padded_shape", "group_size", "scales", "pos_plane", "neg_plane", "data")
    return all(hasattr(obj, attr) for attr in needed) and getattr(obj, "fmt", None) in ("BP2_200", "T5_160")


def _make_packed_container(
    *,
    fmt: TernaryFormat,
    orig_shape: tuple[int, int],
    padded_shape: tuple[int, int],
    group_size: int | None,
    scales: Tensor,
    tile_m: int = 0,
    tile_k: int = 0,
    pos_plane: Tensor | None = None,
    neg_plane: Tensor | None = None,
    data: Tensor | None = None,
) -> Any:
    bitpack = _try_import_tritcore_format()
    if bitpack is not None and hasattr(bitpack, "PackedTernaryTensor"):
        return bitpack.PackedTernaryTensor(
            fmt=fmt,
            orig_shape=orig_shape,
            padded_shape=padded_shape,
            group_size=group_size,
            scales=scales,
            tile_m=tile_m,
            tile_k=tile_k,
            pos_plane=pos_plane,
            neg_plane=neg_plane,
            data=data,
        )
    return StandalonePackedTernaryTensor(
        fmt=fmt,
        orig_shape=orig_shape,
        padded_shape=padded_shape,
        group_size=group_size,
        scales=scales,
        tile_m=tile_m,
        tile_k=tile_k,
        pos_plane=pos_plane,
        neg_plane=neg_plane,
        data=data,
    )


def quantize_ternary_absmean(
    w: Tensor,
    group_size: int | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D weight matrix to ternary ``{-1, 0, +1}`` via absmean scaling."""
    bitpack = _try_import_tritcore_format()
    if bitpack is not None and hasattr(bitpack, "quantize_weights_absmean"):
        return bitpack.quantize_weights_absmean(w, group_size=group_size, eps=eps)

    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")
    m, k = int(w.shape[0]), int(w.shape[1])
    wf = w.detach().float()

    if group_size is None:
        gamma = wf.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
        wq = (wf / gamma).round().clamp(-1.0, 1.0).to(torch.int8)
        return wq.contiguous(), gamma.contiguous()

    if group_size <= 0:
        raise ValueError(f"group_size must be positive or None, got {group_size}")
    num_groups = math.ceil(k / group_size)
    if k % group_size == 0:
        wg = wf.view(m, num_groups, group_size)
        gamma = wg.abs().mean(dim=-1).clamp(min=eps)
        wq = (wg / gamma.unsqueeze(-1)).round().clamp(-1.0, 1.0).to(torch.int8).view(m, k)
        return wq.contiguous(), gamma.contiguous()

    full_groups = k // group_size
    g_parts: list[Tensor] = []
    q_parts: list[Tensor] = []
    if full_groups > 0:
        w_full = wf[:, : full_groups * group_size].view(m, full_groups, group_size)
        g_full = w_full.abs().mean(dim=-1).clamp(min=eps)
        q_full = (
            (w_full / g_full.unsqueeze(-1)).round().clamp(-1.0, 1.0).to(torch.int8).view(m, full_groups * group_size)
        )
        g_parts.append(g_full)
        q_parts.append(q_full)
    w_tail = wf[:, full_groups * group_size :]
    g_tail = w_tail.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    q_tail = (w_tail / g_tail).round().clamp(-1.0, 1.0).to(torch.int8)
    g_parts.append(g_tail)
    q_parts.append(q_tail)
    return torch.cat(q_parts, dim=-1).contiguous(), torch.cat(g_parts, dim=-1).contiguous()


def _normalize_scales(
    scales: Tensor | None,
    m: int,
    k: int,
    group_size: int | None,
    device: torch.device,
) -> Tensor:
    expected = 1 if group_size is None else math.ceil(k / group_size)
    if scales is None:
        return torch.ones((m, expected), dtype=torch.float32, device=device)
    if scales.ndim == 1 and expected == 1 and scales.shape[0] == m:
        return scales.unsqueeze(-1).to(dtype=torch.float32, device=device).contiguous()
    if tuple(scales.shape) != (m, expected):
        raise ValueError(f"Expected scales shape {(m, expected)}, got {tuple(scales.shape)}")
    return scales.to(dtype=torch.float32, device=device).contiguous()


def pack_ternary_weights(
    w_or_wq: Tensor,
    fmt: TernaryFormat = "T5_160",
    *,
    scales: Tensor | None = None,
    group_size: int | None = None,
    is_ternary: bool = False,
    tile_m: int = 128,
    tile_k: int = 64,
    swizzle: bool = False,
    pad_k_multiple: int = 80,
) -> Any:
    """Pack float or ternary weights into ``T5_160`` (1.60 bpw) or ``BP2_200`` (2.00 bpw)."""
    if fmt not in ("T5_160", "BP2_200"):
        raise ValueError(f"Unsupported format: {fmt!r}")

    if is_ternary:
        w_q = w_or_wq.detach().to(torch.int8)
        m, k = int(w_q.shape[0]), int(w_q.shape[1])
        scales_norm = _normalize_scales(scales, m, k, group_size, w_q.device)
    else:
        w_q, auto_scales = quantize_ternary_absmean(w_or_wq, group_size=group_size)
        m, k = int(w_q.shape[0]), int(w_q.shape[1])
        scales_norm = _normalize_scales(
            auto_scales if scales is None else scales, m, k, group_size, w_q.device
        )

    bitpack = _try_import_tritcore_format()
    if bitpack is not None:
        if fmt == "T5_160" and hasattr(bitpack, "pack_t5"):
            return bitpack.pack_t5(w_q, scales=scales_norm, group_size=group_size, pad_k_multiple=pad_k_multiple)
        if fmt == "BP2_200" and hasattr(bitpack, "pack_bp2"):
            return bitpack.pack_bp2(
                w_q, scales=scales_norm, group_size=group_size, tile_m=tile_m, tile_k=tile_k, swizzle=swizzle
            )

    if fmt == "T5_160":
        k_pad = math.ceil(k / pad_k_multiple) * pad_k_multiple
        w_pad = F.pad(w_q, (0, k_pad - k), value=0)
        t = (w_pad.to(torch.int16) + 1).view(m, k_pad // 5, 5)
        packed_bytes = (
            t[..., 0] + 3 * t[..., 1] + 9 * t[..., 2] + 27 * t[..., 3] + 81 * t[..., 4]
        ).to(torch.uint8).contiguous()
        return StandalonePackedTernaryTensor(
            fmt="T5_160",
            orig_shape=(m, k),
            padded_shape=(m, k_pad),
            group_size=group_size,
            scales=scales_norm,
            data=packed_bytes,
        )

    if swizzle:
        m_pad = math.ceil(m / tile_m) * tile_m
        k_pad = math.ceil(k / tile_k) * tile_k
        stored_tm, stored_tk = tile_m, tile_k
    else:
        m_pad = m
        k_pad = math.ceil(k / 32) * 32
        stored_tm, stored_tk = 0, 0

    w_pad = F.pad(w_q, (0, k_pad - k, 0, m_pad - m), value=0)
    k_words = k_pad // 32
    shifts = torch.arange(32, dtype=torch.int64, device=w_q.device)
    groups = w_pad.view(m_pad, k_words, 32)
    pos_words = ((groups == 1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)
    neg_words = ((groups == -1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)

    if swizzle:
        pos_words = (
            pos_words.view(m_pad // stored_tm, stored_tm, k_pad // stored_tk, stored_tk // 32)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        neg_words = (
            neg_words.view(m_pad // stored_tm, stored_tm, k_pad // stored_tk, stored_tk // 32)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    else:
        pos_words = pos_words.contiguous()
        neg_words = neg_words.contiguous()

    return StandalonePackedTernaryTensor(
        fmt="BP2_200",
        orig_shape=(m, k),
        padded_shape=(m_pad, k_pad),
        group_size=group_size,
        scales=scales_norm,
        tile_m=stored_tm,
        tile_k=stored_tk,
        pos_plane=pos_words,
        neg_plane=neg_words,
    )


def unpack_ternary_weights(packed: Any) -> Tensor:
    """Unpack a ``T5_160`` or ``BP2_200`` packed container back to exact ``int8`` ``{-1, 0, +1}``."""
    bitpack = _try_import_tritcore_format()
    if bitpack is not None and not isinstance(packed, StandalonePackedTernaryTensor):
        if packed.fmt == "T5_160" and hasattr(bitpack, "unpack_t5"):
            return bitpack.unpack_t5(packed, method="lut")
        if packed.fmt == "BP2_200" and hasattr(bitpack, "unpack_bp2"):
            return bitpack.unpack_bp2(packed)

    m, k = packed.orig_shape
    m_pad, k_pad = packed.padded_shape
    if packed.fmt == "T5_160":
        lut = _T5_LUT.to(device=packed.data.device)
        decoded = lut[packed.data.long()]
        return decoded.reshape(m, k_pad)[:, :k].contiguous()

    k_words = k_pad // 32
    pos_words = packed.pos_plane
    neg_words = packed.neg_plane
    if packed.tile_m > 0 and packed.tile_k > 0:
        pos_words = pos_words.permute(0, 2, 1, 3).reshape(m_pad, k_words)
        neg_words = neg_words.permute(0, 2, 1, 3).reshape(m_pad, k_words)

    shifts = torch.arange(32, dtype=torch.int64, device=pos_words.device)
    pos_u = pos_words.to(torch.int64) & 0xFFFFFFFF
    neg_u = neg_words.to(torch.int64) & 0xFFFFFFFF
    pos_bits = ((pos_u.unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    neg_bits = ((neg_u.unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    return (pos_bits - neg_bits).reshape(m_pad, k_pad)[:m, :k].contiguous()


def transcode_packed(packed: Any, target_fmt: TernaryFormat) -> Any:
    """Convert a packed ternary tensor between ``T5_160`` and ``BP2_200``."""
    if packed.fmt == target_fmt:
        return packed
    w_q = unpack_ternary_weights(packed)
    return pack_ternary_weights(
        w_q,
        fmt=target_fmt,
        scales=packed.scales,
        group_size=packed.group_size,
        is_ternary=True,
        swizzle=(target_fmt == "BP2_200"),
    )


def dequantize_ternary(packed: Any, dtype: torch.dtype = torch.float32) -> Tensor:
    """Dequantize packed ternary weights + scales into a dense floating tensor."""
    w_q = unpack_ternary_weights(packed).to(torch.float32)
    scales = packed.scales.to(device=w_q.device, dtype=torch.float32)
    _m, k = packed.orig_shape
    if packed.group_size is None:
        return (w_q * scales).to(dtype=dtype)
    gs = int(packed.group_size)
    expanded = scales.repeat_interleave(gs, dim=-1)[:, :k]
    return (w_q * expanded).to(dtype=dtype)


def _normalize_emb_dtype(emb_dtype: str | None, dense_dtype: str) -> str:
    raw = dense_dtype if emb_dtype is None else emb_dtype
    key = str(raw).strip().lower()
    if key not in _EMB_DTYPE_ALIASES:
        raise ValueError(
            f"Unsupported emb_dtype: {raw!r} (expected one of bf16, int8, int4, float16, float32)."
        )
    return _EMB_DTYPE_ALIASES[key]


def _is_embedding_tensor_path(path_name: str, tensor: Tensor) -> bool:
    if tensor.ndim != 2:
        return False
    if path_name in _EMBEDDING_TENSOR_NAMES:
        return True
    return any(
        path_name.endswith("." + suffix)
        for suffix in ("embed_tokens.weight", "tok_emb.weight", "tok_embeddings.weight", "wte.weight")
    )


def quantize_embedding_int8(w: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Quantize a 2D embedding matrix to per-row symmetric INT8 ``[-127, 127]`` + FP16 scales."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D embedding tensor, got shape {tuple(w.shape)}")
    wf = w.detach().float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True)
    scales_fp16 = (max_abs / 127.0).clamp(min=eps).to(torch.float16)
    effective_scale = scales_fp16.float().clamp(min=eps)
    q = torch.where(
        max_abs > 0,
        (wf / effective_scale).round().clamp(-127.0, 127.0),
        torch.zeros_like(wf),
    ).to(torch.int8)
    return q.contiguous(), scales_fp16.contiguous()


def dequantize_embedding_int8(
    q_int8: Tensor,
    scales: Tensor,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Dequantize per-row symmetric INT8 embedding weights into a floating tensor."""
    return (q_int8.float() * scales.float()).to(dtype=dtype)


def quantize_embedding_int4(
    w: Tensor,
    group_size: int = 64,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D embedding matrix to group-wise symmetric INT4 ``[-7, 7]`` packed 2/uint8."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D embedding tensor, got shape {tuple(w.shape)}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    v, d = int(w.shape[0]), int(w.shape[1])
    wf = w.detach().float()
    num_groups = math.ceil(d / group_size)
    d_pad = num_groups * group_size
    w_pad = F.pad(wf, (0, d_pad - d), value=0.0) if d_pad > d else wf
    w_grouped = w_pad.view(v, num_groups, group_size)
    max_abs = w_grouped.abs().amax(dim=-1)
    scales_fp16 = (max_abs / 7.0).clamp(min=eps).to(torch.float16)
    effective_scale = scales_fp16.float().clamp(min=eps)
    q_grouped = torch.where(
        max_abs.unsqueeze(-1) > 0,
        (w_grouped / effective_scale.unsqueeze(-1)).round().clamp(-7.0, 7.0),
        torch.zeros_like(w_grouped),
    ).to(torch.int8)
    q = q_grouped.view(v, d_pad)[:, :d]

    if d % 2 != 0:
        q = F.pad(q, (0, 1), value=0)
    u = (q + 8).to(torch.uint8)
    low = u[:, 0::2] & 0x0F
    high = (u[:, 1::2] & 0x0F) << 4
    packed = (low | high).contiguous()
    return packed, scales_fp16.contiguous()


def dequantize_embedding_int4(
    packed_u8: Tensor,
    scales: Tensor,
    orig_shape: tuple[int, int],
    group_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Unpack and dequantize group-wise symmetric INT4 embedding weights."""
    v, d = int(orig_shape[0]), int(orig_shape[1])
    low = (packed_u8 & 0x0F).to(torch.int8) - 8
    high = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack([low, high], dim=-1).reshape(v, -1)[:, :d]
    expanded_scales = scales.float().repeat_interleave(int(group_size), dim=-1)[:, :d]
    return (q.float() * expanded_scales).to(dtype=dtype)


@dataclass
class BitBinHeader:
    """Parsed metadata header returned by :func:`verify_bitbin` and :func:`export_bitbin`."""

    format_version: int
    storage_format: str
    model_config: dict[str, Any]
    tokenizer_meta: dict[str, Any]
    extra_metadata: dict[str, Any]
    state_schema: Any
    tensors: list[dict[str, Any]]
    sha256: str
    total_bytes: int
    emb_dtype: str | None = None
    emb_group_size: int | None = None


def _tensor_to_bytes(t: Tensor) -> bytes:
    cpu = t.detach().cpu().contiguous()
    if cpu.dtype == torch.bfloat16:
        return bytes(cpu.view(torch.uint16).untyped_storage())[: cpu.numel() * 2]
    return bytes(cpu.clone().untyped_storage())[: cpu.numel() * cpu.element_size()]


def _bytes_to_tensor(buf: bytes, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
    numel = math.prod(shape) if shape else 1
    if numel == 0:
        return torch.empty(shape, dtype=dtype)
    if dtype == torch.bfloat16:
        raw_u16 = torch.frombuffer(bytearray(buf), dtype=torch.uint16).clone().reshape(shape)
        return raw_u16.view(torch.bfloat16)
    return torch.frombuffer(bytearray(buf), dtype=dtype).clone().reshape(shape)


def _extract_state_from_module(model: nn.Module, fmt: TernaryFormat) -> tuple[dict[str, Any], dict[str, Any]]:
    export_fn = getattr(model, "export_packed_state", None)
    if callable(export_fn):
        state = export_fn(fmt=fmt)
        cfg = getattr(model, "config", None)
        cfg_dict = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else (dict(cfg) if isinstance(cfg, dict) else {})
        return state, cfg_dict

    packed_keys: set[str] = set()
    tensors_out: dict[str, Any] = {}
    iter_fn = getattr(model, "iter_bitlinear_modules", None)
    bit_mods = list(iter_fn()) if callable(iter_fn) else []
    if not bit_mods:
        bit_mods = [
            (n, m)
            for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and "lm_head" not in n.lower()
        ]

    for name, mod in bit_mods:
        w = getattr(mod, "weight", None)
        if isinstance(w, Tensor) and w.ndim == 2:
            key = f"{name}.weight" if name else "weight"
            gs = getattr(mod, "group_size", None)
            tensors_out[key] = pack_ternary_weights(w, fmt=fmt, group_size=gs)
            packed_keys.add(key)

    for key, tensor in model.state_dict().items():
        if key not in packed_keys:
            tensors_out[key] = tensor.detach().cpu()

    cfg = getattr(model, "config", None)
    cfg_dict = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else (dict(cfg) if isinstance(cfg, dict) else {})
    return tensors_out, cfg_dict


def export_bitbin(
    source: nn.Module | dict[str, Any] | str | Path,
    output_path: str | Path,
    *,
    fmt: TernaryFormat = "T5_160",
    model_config: dict[str, Any] | None = None,
    tokenizer_meta: dict[str, Any] | None = None,
    dense_dtype: str = "float16",
    emb_dtype: str | None = None,
    emb_group_size: int = 64,
    extra_metadata: dict[str, Any] | None = None,
) -> BitBinHeader:
    """Export a model, checkpoint path, or state dict to a SHA-256-verified ``.bitbin`` file."""
    if fmt not in ("T5_160", "BP2_200"):
        raise ValueError(f"Unsupported .bitbin format: {fmt!r}")
    if dense_dtype not in _NAME_TO_DTYPE:
        raise ValueError(f"Unsupported dense_dtype: {dense_dtype!r}")
    target_dense_dtype = _NAME_TO_DTYPE[dense_dtype]
    resolved_emb_dtype = _normalize_emb_dtype(emb_dtype, dense_dtype)
    if resolved_emb_dtype == "int4" and emb_group_size <= 0:
        raise ValueError(f"emb_group_size must be positive for int4 embeddings, got {emb_group_size}")
    header_emb_group_size: int | None = int(emb_group_size) if resolved_emb_dtype == "int4" else None

    inferred_cfg: dict[str, Any] = {}
    if isinstance(source, nn.Module):
        state_obj, inferred_cfg = _extract_state_from_module(source, fmt=fmt)
    elif isinstance(source, (str, Path)):
        payload = torch.load(Path(source), map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model" in payload:
            state_obj = payload["model"]
            if isinstance(payload.get("model_config"), dict):
                inferred_cfg = dict(payload["model_config"])
            if (
                isinstance(state_obj, dict)
                and "bitlinear" not in state_obj
                and inferred_cfg
                and not any(_is_packed_ternary(v) for v in state_obj.values())
            ):
                from kerbal.config import ModelConfig
                from kerbal.model.modeling_kerbal import KerbalForCausalLM

                rebuilt = KerbalForCausalLM(ModelConfig.from_dict(inferred_cfg))
                rebuilt.load_state_dict(state_obj)
                state_obj, inferred_cfg = _extract_state_from_module(rebuilt, fmt=fmt)
        elif isinstance(payload, dict):
            state_obj = payload
        else:
            raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
    elif isinstance(source, dict):
        state_obj = source
    else:
        raise TypeError(f"Unsupported export source type: {type(source).__name__}")

    merged_cfg = dict(inferred_cfg)
    if model_config:
        merged_cfg.update(model_config)

    tensor_entries: list[dict[str, Any]] = []
    payload_parts: list[bytes] = []
    payload_offset = 0

    def _append_bytes(name: str, raw: bytes, dtype_name: str, shape: list[int], extra: dict[str, Any] | None = None) -> int:
        nonlocal payload_offset
        idx = len(tensor_entries)
        digest = hashlib.sha256(raw).hexdigest()
        entry: dict[str, Any] = {
            "id": idx,
            "name": name,
            "kind": "tensor",
            "dtype": dtype_name,
            "shape": shape,
            "offset": payload_offset,
            "length": len(raw),
            "sha256": digest,
        }
        if extra:
            entry.update(extra)
        tensor_entries.append(entry)
        payload_parts.append(raw)
        payload_offset += len(raw)
        return idx

    def _encode_node(node: Any, path_name: str) -> Any:
        if _is_packed_ternary(node):
            packed = transcode_packed(node, fmt) if node.fmt != fmt else node
            scales_fp16 = packed.scales.detach().cpu().to(torch.float16).contiguous()
            scales_id = _append_bytes(
                f"{path_name}.__scales__",
                _tensor_to_bytes(scales_fp16),
                "float16",
                list(scales_fp16.shape),
            )
            if packed.fmt == "T5_160":
                data_u8 = packed.data.detach().cpu().to(torch.uint8).contiguous()
                data_id = _append_bytes(
                    f"{path_name}.__data__",
                    _tensor_to_bytes(data_u8),
                    "uint8",
                    list(data_u8.shape),
                )
                return {
                    "__packed_ternary__": True,
                    "fmt": "T5_160",
                    "orig_shape": list(packed.orig_shape),
                    "padded_shape": list(packed.padded_shape),
                    "group_size": packed.group_size,
                    "tile_m": int(getattr(packed, "tile_m", 0)),
                    "tile_k": int(getattr(packed, "tile_k", 0)),
                    "scales_ref": scales_id,
                    "data_ref": data_id,
                }
            pos_i32 = packed.pos_plane.detach().cpu().to(torch.int32).contiguous()
            neg_i32 = packed.neg_plane.detach().cpu().to(torch.int32).contiguous()
            pos_id = _append_bytes(
                f"{path_name}.__pos__",
                _tensor_to_bytes(pos_i32),
                "int32",
                list(pos_i32.shape),
            )
            neg_id = _append_bytes(
                f"{path_name}.__neg__",
                _tensor_to_bytes(neg_i32),
                "int32",
                list(neg_i32.shape),
            )
            return {
                "__packed_ternary__": True,
                "fmt": "BP2_200",
                "orig_shape": list(packed.orig_shape),
                "padded_shape": list(packed.padded_shape),
                "group_size": packed.group_size,
                "tile_m": int(getattr(packed, "tile_m", 0)),
                "tile_k": int(getattr(packed, "tile_k", 0)),
                "scales_ref": scales_id,
                "pos_ref": pos_id,
                "neg_ref": neg_id,
            }

        if isinstance(node, Tensor):
            t_cpu = node.detach().cpu().contiguous()
            if t_cpu.is_floating_point() and _is_embedding_tensor_path(path_name, t_cpu):
                if resolved_emb_dtype == "int8":
                    q_int8, scales_fp16 = quantize_embedding_int8(t_cpu)
                    data_id = _append_bytes(
                        f"{path_name}.__emb_q__",
                        _tensor_to_bytes(q_int8),
                        "int8",
                        list(q_int8.shape),
                    )
                    scales_id = _append_bytes(
                        f"{path_name}.__emb_scales__",
                        _tensor_to_bytes(scales_fp16),
                        "float16",
                        list(scales_fp16.shape),
                    )
                    return {
                        "__quantized_embedding__": True,
                        "emb_dtype": "int8",
                        "orig_shape": list(t_cpu.shape),
                        "group_size": None,
                        "data_ref": data_id,
                        "scales_ref": scales_id,
                    }
                if resolved_emb_dtype == "int4":
                    packed_u8, scales_fp16 = quantize_embedding_int4(t_cpu, group_size=emb_group_size)
                    data_id = _append_bytes(
                        f"{path_name}.__emb_q__",
                        _tensor_to_bytes(packed_u8),
                        "uint8",
                        list(packed_u8.shape),
                    )
                    scales_id = _append_bytes(
                        f"{path_name}.__emb_scales__",
                        _tensor_to_bytes(scales_fp16),
                        "float16",
                        list(scales_fp16.shape),
                    )
                    return {
                        "__quantized_embedding__": True,
                        "emb_dtype": "int4",
                        "orig_shape": list(t_cpu.shape),
                        "group_size": int(emb_group_size),
                        "data_ref": data_id,
                        "scales_ref": scales_id,
                    }
                t_cpu = t_cpu.to(_EMB_DTYPE_TO_TORCH[resolved_emb_dtype])
            elif t_cpu.is_floating_point() and target_dense_dtype.is_floating_point:
                t_cpu = t_cpu.to(target_dense_dtype)
            dname = _DTYPE_TO_NAME.get(t_cpu.dtype)
            if dname is None:
                raise ValueError(f"Unsupported tensor dtype for .bitbin export: {t_cpu.dtype}")
            ref_id = _append_bytes(path_name, _tensor_to_bytes(t_cpu), dname, list(t_cpu.shape))
            return {"__tensor_ref__": ref_id}

        if isinstance(node, dict):
            return {str(k): _encode_node(v, f"{path_name}.{k}" if path_name else str(k)) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [_encode_node(v, f"{path_name}[{i}]") for i, v in enumerate(node)]
        if node is None or isinstance(node, (bool, int, float, str)):
            return node
        raise TypeError(f"Unsupported object at {path_name!r} for .bitbin export: {type(node).__name__}")

    state_schema = _encode_node(state_obj, "")
    payload_bytes = b"".join(payload_parts)

    header_dict: dict[str, Any] = {
        "format_version": BITBIN_VERSION,
        "storage_format": fmt,
        "emb_dtype": resolved_emb_dtype,
        "emb_group_size": header_emb_group_size,
        "model_config": merged_cfg,
        "tokenizer_meta": dict(tokenizer_meta or {}),
        "extra_metadata": dict(extra_metadata or {}),
        "state_schema": state_schema,
        "tensors": tensor_entries,
    }
    header_json = json.dumps(header_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")
    fixed_header = _FIXED_HEADER_STRUCT.pack(
        BITBIN_MAGIC,
        BITBIN_VERSION,
        0,
        len(header_json),
        len(payload_bytes),
    )
    body = fixed_header + header_json + payload_bytes
    digest = hashlib.sha256(body).digest()
    full_bytes = body + digest

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(full_bytes)
        fh.flush()
    os.replace(tmp_path, out_path)

    return BitBinHeader(
        format_version=BITBIN_VERSION,
        storage_format=fmt,
        model_config=merged_cfg,
        tokenizer_meta=dict(tokenizer_meta or {}),
        extra_metadata=dict(extra_metadata or {}),
        state_schema=state_schema,
        tensors=tensor_entries,
        sha256=digest.hex(),
        total_bytes=len(full_bytes),
        emb_dtype=resolved_emb_dtype,
        emb_group_size=header_emb_group_size,
    )


def _read_and_verify_raw(path: str | Path) -> tuple[BitBinHeader, memoryview]:
    raw = Path(path).read_bytes()
    min_size = _FIXED_HEADER_STRUCT.size + _SHA256_LEN
    if len(raw) < min_size:
        raise BitBinIntegrityError(
            f"Corrupt .bitbin file: size {len(raw)} bytes < minimum {min_size} bytes."
        )

    body = raw[:-_SHA256_LEN]
    expected_digest = raw[-_SHA256_LEN:]
    actual_digest = hashlib.sha256(body).digest()
    if actual_digest != expected_digest:
        raise BitBinIntegrityError(
            f"SHA-256 verification failed for {path} "
            f"(expected {expected_digest.hex()}, got {actual_digest.hex()})."
        )

    magic, version, _flags, header_len, payload_len = _FIXED_HEADER_STRUCT.unpack_from(body, 0)
    if magic != BITBIN_MAGIC:
        raise BitBinIntegrityError(f"Invalid .bitbin magic: {magic!r} (expected {BITBIN_MAGIC!r}).")
    if version != BITBIN_VERSION:
        raise BitBinIntegrityError(
            f"Unsupported .bitbin version: {version} (expected {BITBIN_VERSION})."
        )

    expected_body_len = _FIXED_HEADER_STRUCT.size + header_len + payload_len
    if len(body) != expected_body_len:
        raise BitBinIntegrityError(
            f"Corrupt .bitbin section lengths: body={len(body)}, expected={expected_body_len}."
        )

    header_start = _FIXED_HEADER_STRUCT.size
    header_end = header_start + header_len
    try:
        header_dict = json.loads(body[header_start:header_end].decode("utf-8"))
    except Exception as exc:
        raise BitBinIntegrityError(f"Failed to parse .bitbin JSON header: {exc}") from exc

    payload_view = memoryview(body)[header_end : header_end + payload_len]
    tensors = header_dict.get("tensors", [])
    for entry in tensors:
        off = int(entry["offset"])
        length = int(entry["length"])
        if off < 0 or length < 0 or off + length > payload_len:
            raise BitBinIntegrityError(
                f"Tensor {entry.get('name')!r} offset/length out of bounds."
            )
        actual_t_sha = hashlib.sha256(payload_view[off : off + length]).hexdigest()
        if actual_t_sha != str(entry["sha256"]):
            raise BitBinIntegrityError(
                f"Per-tensor SHA-256 mismatch for {entry.get('name')!r}."
            )

    header = BitBinHeader(
        format_version=int(header_dict["format_version"]),
        storage_format=str(header_dict["storage_format"]),
        model_config=dict(header_dict.get("model_config", {})),
        tokenizer_meta=dict(header_dict.get("tokenizer_meta", {})),
        extra_metadata=dict(header_dict.get("extra_metadata", {})),
        state_schema=header_dict.get("state_schema", {}),
        tensors=list(tensors),
        sha256=actual_digest.hex(),
        total_bytes=len(raw),
        emb_dtype=None if header_dict.get("emb_dtype") is None else str(header_dict["emb_dtype"]),
        emb_group_size=(
            None if header_dict.get("emb_group_size") is None else int(header_dict["emb_group_size"])
        ),
    )
    return header, payload_view


def verify_bitbin(path: str | Path) -> BitBinHeader:
    """Verify magic, version, section lengths, global SHA-256, and per-tensor SHA-256."""
    header, _payload = _read_and_verify_raw(path)
    return header


def load_bitbin(
    path: str | Path,
    *,
    runtime_format: TernaryFormat | None = None,
    device: str | torch.device = "cpu",
    verify: bool = True,
) -> dict[str, Any]:
    """Load a ``.bitbin`` checkpoint bundle and optionally transcode packed weights."""
    target_device = torch.device(device)
    if verify:
        header, payload_view = _read_and_verify_raw(path)
    else:
        raw = Path(path).read_bytes()
        body = raw[:-_SHA256_LEN]
        _magic, _version, _flags, header_len, payload_len = _FIXED_HEADER_STRUCT.unpack_from(body, 0)
        h_start = _FIXED_HEADER_STRUCT.size
        header_dict = json.loads(body[h_start : h_start + header_len].decode("utf-8"))
        payload_view = memoryview(body)[h_start + header_len : h_start + header_len + payload_len]
        header = BitBinHeader(
            format_version=int(header_dict["format_version"]),
            storage_format=str(header_dict["storage_format"]),
            model_config=dict(header_dict.get("model_config", {})),
            tokenizer_meta=dict(header_dict.get("tokenizer_meta", {})),
            extra_metadata=dict(header_dict.get("extra_metadata", {})),
            state_schema=header_dict.get("state_schema", {}),
            tensors=list(header_dict.get("tensors", [])),
            sha256="",
            total_bytes=len(raw),
            emb_dtype=None if header_dict.get("emb_dtype") is None else str(header_dict["emb_dtype"]),
            emb_group_size=(
                None if header_dict.get("emb_group_size") is None else int(header_dict["emb_group_size"])
            ),
        )

    def _load_tensor(ref_id: int) -> Tensor:
        entry = header.tensors[ref_id]
        off = int(entry["offset"])
        length = int(entry["length"])
        dtype = _NAME_TO_DTYPE[str(entry["dtype"])]
        shape = tuple(int(s) for s in entry["shape"])
        t = _bytes_to_tensor(bytes(payload_view[off : off + length]), dtype, shape)
        return t.to(device=target_device)

    def _decode_node(node: Any) -> Any:
        if isinstance(node, dict):
            if node.get("__packed_ternary__"):
                fmt = str(node["fmt"])
                scales = _load_tensor(int(node["scales_ref"])).to(torch.float32)
                orig_shape = (int(node["orig_shape"][0]), int(node["orig_shape"][1]))
                padded_shape = (int(node["padded_shape"][0]), int(node["padded_shape"][1]))
                group_size = None if node["group_size"] is None else int(node["group_size"])
                if fmt == "T5_160":
                    data = _load_tensor(int(node["data_ref"]))
                    packed = _make_packed_container(
                        fmt="T5_160",
                        orig_shape=orig_shape,
                        padded_shape=padded_shape,
                        group_size=group_size,
                        scales=scales,
                        tile_m=int(node.get("tile_m", 0)),
                        tile_k=int(node.get("tile_k", 0)),
                        data=data,
                    )
                else:
                    pos = _load_tensor(int(node["pos_ref"]))
                    neg = _load_tensor(int(node["neg_ref"]))
                    packed = _make_packed_container(
                        fmt="BP2_200",
                        orig_shape=orig_shape,
                        padded_shape=padded_shape,
                        group_size=group_size,
                        scales=scales,
                        tile_m=int(node.get("tile_m", 0)),
                        tile_k=int(node.get("tile_k", 0)),
                        pos_plane=pos,
                        neg_plane=neg,
                    )
                if runtime_format is not None and packed.fmt != runtime_format:
                    packed = transcode_packed(packed, runtime_format).to(target_device)
                return packed
            if node.get("__quantized_embedding__"):
                emb_fmt = str(node["emb_dtype"])
                orig_shape = (int(node["orig_shape"][0]), int(node["orig_shape"][1]))
                q_data = _load_tensor(int(node["data_ref"]))
                scales = _load_tensor(int(node["scales_ref"]))
                if emb_fmt == "int8":
                    return dequantize_embedding_int8(q_data, scales, dtype=torch.float32)
                if emb_fmt == "int4":
                    group_size = int(node["group_size"])
                    return dequantize_embedding_int4(
                        q_data, scales, orig_shape=orig_shape, group_size=group_size, dtype=torch.float32
                    )
                raise BitBinIntegrityError(f"Unsupported quantized embedding dtype: {emb_fmt!r}")
            if "__tensor_ref__" in node:
                return _load_tensor(int(node["__tensor_ref__"]))
            return {k: _decode_node(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_decode_node(v) for v in node]
        return node

    decoded_state = _decode_node(header.state_schema)
    return {
        "header": header,
        "model_config": header.model_config,
        "tokenizer_meta": header.tokenizer_meta,
        "extra_metadata": header.extra_metadata,
        "state_schema": header.state_schema,
        "state": decoded_state,
    }


def load_model_from_bitbin(
    path: str | Path,
    model_cls: Any | None = None,
    *,
    runtime_format: TernaryFormat = "BP2_200",
    device: str | torch.device = "cpu",
    verify: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a verified ``.bitbin`` file into ``model_cls`` via ``from_packed_state`` or fallback."""
    bundle = load_bitbin(path, runtime_format=runtime_format, device=device, verify=verify)
    if model_cls is None:
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]

        model_cls = KerbalForCausalLM

    from_packed = getattr(model_cls, "from_packed_state", None)
    if callable(from_packed):
        model = from_packed(bundle["state"], runtime_format=runtime_format)
        return model.to(device), bundle

    raise TypeError(f"Model class {model_cls!r} does not implement from_packed_state().")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-export",
        description="Export a Kerbal checkpoint to a SHA-256-verified .bitbin file.",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Input .pt checkpoint path.")
    parser.add_argument("--output", type=str, required=True, help="Output .bitbin file path.")
    parser.add_argument("--format", type=str, default="T5_160", choices=("T5_160", "BP2_200"))
    parser.add_argument("--dense-dtype", type=str, default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument(
        "--emb-dtype",
        type=str,
        default="bf16",
        choices=("bf16", "int8", "int4"),
        help="Storage dtype for tied token embeddings (default: bf16).",
    )
    parser.add_argument("--verify", action="store_true", help="Verify exported .bitbin after write.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    header = export_bitbin(
        args.checkpoint,
        args.output,
        fmt=args.format,  # type: ignore[arg-type]
        dense_dtype=args.dense_dtype,
        emb_dtype=args.emb_dtype,
    )
    if args.verify:
        header = verify_bitbin(args.output)
    print(
        json.dumps(
            {
                "output": args.output,
                "storage_format": header.storage_format,
                "emb_dtype": header.emb_dtype,
                "emb_group_size": header.emb_group_size,
                "total_bytes": header.total_bytes,
                "num_tensors": len(header.tensors),
                "sha256": header.sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

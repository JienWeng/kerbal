"""Self-contained GGUF v3 exporter for Kerbal with native llama.cpp TQ1_0 / TQ2_0 packing.

Writes standard GGUF v3 binary files with strict 32-byte alignment and bit-exact
``llama.cpp`` quantization layouts:

- ``GGML_TYPE_F32`` (0): 1D norms, biases, and small DeltaNet alpha/beta projections.
- ``GGML_TYPE_F16`` (1): optional dense weights / embeddings, and fallback when
  a 2D tensor's inner dimension ``K`` is not divisible by ``QK_K = 256``.
- ``GGML_TYPE_Q8_0`` (8): 32-weight symmetric 8-bit blocks (34B) for embeddings.
- ``GGML_TYPE_Q4_K`` (12): 256-weight 4-bit K-quant super-blocks (144B) for embeddings.
- ``GGML_TYPE_TQ1_0`` (34): 256-weight base-3 ternary blocks (48B qs + 4B qh + 2B fp16 d = 54B, 1.6875 bpw).
- ``GGML_TYPE_TQ2_0`` (35): 256-weight 2-bit ternary blocks (64B qs + 2B fp16 d = 66B, 2.0625 bpw).

BitLinear group-size handling:
- When ``bitlinear_group_size`` is ``256`` or ``None`` (per-row), each 256-weight
  ``TQ1_0``/``TQ2_0`` block carries the exact BitLinear AbsMean scale (lossless up
  to FP32->FP16 scale cast).
- When ``bitlinear_group_size`` is not 256 (e.g. ``128``), the exporter computes
  the L2-optimal 256-weight block scale against Kerbal's dequantized BitLinear
  weight matrix and reports per-tensor and aggregate reconstruction error and
  cosine similarity in :class:`GGUFExportSummary`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import torch
from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.infer.exporter import quantize_ternary_absmean

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_QUANTIZATION_VERSION = 2

QK8_0 = 32
QK_K = 256

WeightType = Literal["tq1_0", "tq2_0", "f16"]
EmbType = Literal["f16", "q8_0", "q4_k"]


class GGMLType(IntEnum):
    """Exact ``enum ggml_type`` IDs from upstream ``llama.cpp/ggml/include/ggml.h``."""

    F32 = 0
    F16 = 1
    Q8_0 = 8
    Q4_K = 12
    TQ1_0 = 34
    TQ2_0 = 35


class LlamaFileType(IntEnum):
    """Exact ``enum llama_ftype`` IDs from upstream ``llama.cpp/include/llama.h``."""

    ALL_F32 = 0
    MOSTLY_F16 = 1
    MOSTLY_Q8_0 = 7
    MOSTLY_Q4_K_M = 15
    MOSTLY_TQ1_0 = 36
    MOSTLY_TQ2_0 = 37


class GGUFValueType(IntEnum):
    """Exact ``enum gguf_type`` metadata value type IDs for GGUF v3."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class TokenType(IntEnum):
    """GGUF ``tokenizer.ggml.token_type`` enum values."""

    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


_GGML_TYPE_BLOCK_INFO: dict[GGMLType, tuple[int, int]] = {
    GGMLType.F32: (1, 4),
    GGMLType.F16: (1, 2),
    GGMLType.Q8_0: (QK8_0, 34),
    GGMLType.Q4_K: (QK_K, 144),
    GGMLType.TQ1_0: (QK_K, 54),
    GGMLType.TQ2_0: (QK_K, 66),
}

_SCALAR_STRUCTS: dict[GGUFValueType, struct.Struct] = {
    GGUFValueType.UINT8: struct.Struct("<B"),
    GGUFValueType.INT8: struct.Struct("<b"),
    GGUFValueType.UINT16: struct.Struct("<H"),
    GGUFValueType.INT16: struct.Struct("<h"),
    GGUFValueType.UINT32: struct.Struct("<I"),
    GGUFValueType.INT32: struct.Struct("<i"),
    GGUFValueType.FLOAT32: struct.Struct("<f"),
    GGUFValueType.BOOL: struct.Struct("<?"),
    GGUFValueType.UINT64: struct.Struct("<Q"),
    GGUFValueType.INT64: struct.Struct("<q"),
    GGUFValueType.FLOAT64: struct.Struct("<d"),
}


def ggml_nbytes(ggml_type: GGMLType, ne: Sequence[int]) -> int:
    """Return exact byte size of a GGML tensor with dimensions ``ne``."""
    block_size, type_size = _GGML_TYPE_BLOCK_INFO[ggml_type]
    if not ne:
        return type_size
    if ne[0] % block_size != 0:
        raise ValueError(
            f"Inner dimension ne[0]={ne[0]} must be divisible by block_size={block_size} "
            f"for {ggml_type.name}"
        )
    nrows = math.prod(ne[1:]) if len(ne) > 1 else 1
    return nrows * (ne[0] // block_size) * type_size


# =============================================================================
# Bit-exact llama.cpp quantization & dequantization routines
# =============================================================================


def pack_tq1_0(w_q: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack ternary ``{-1, 0, +1}`` weights + per-256-block scales into ``block_tq1_0``.

    Matches ``quantize_row_tq1_0_ref`` / ``dequantize_row_tq1_0`` in
    ``llama.cpp/ggml/src/ggml-quants.c`` byte-for-byte:
    - ``qs[0..31]``: weights 0..159 (5 layers of 32, base-3 ceiling-divided to uint8)
    - ``qs[32..47]``: weights 160..239 (5 layers of 16)
    - ``qh[0..3]``: weights 240..255 (4 layers of 4, shifted by *3 before ceiling div)
    - ``d``: little-endian IEEE 754 float16 scale (2 bytes)
    Total = 54 bytes per 256 weights (1.6875 bpw).
    """
    wq_arr = np.ascontiguousarray(w_q, dtype=np.int8)
    if wq_arr.size == 0 or wq_arr.shape[-1] % QK_K != 0:
        raise ValueError(
            f"TQ1_0 requires inner dimension divisible by {QK_K}, got shape {wq_arr.shape}"
        )
    n_blocks = wq_arr.size // QK_K
    blocks = wq_arr.reshape(n_blocks, QK_K)
    if np.any((blocks < -1) | (blocks > 1)):
        raise ValueError("TQ1_0 ternary weights must be in {-1, 0, +1}")

    scales_arr = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
    if scales_arr.size != n_blocks:
        raise ValueError(f"Expected {n_blocks} block scales, got {scales_arr.size}")

    t = (blocks.astype(np.uint16) + 1)  # {-1, 0, 1} -> {0, 1, 2}

    # qs[0..31]: 5 layers of 32 (weights 0..159)
    t0 = t[:, :160].reshape(n_blocks, 5, 32)
    q0 = ((((t0[:, 0] * 3 + t0[:, 1]) * 3 + t0[:, 2]) * 3 + t0[:, 3]) * 3 + t0[:, 4])
    qs_0 = ((q0 * 256 + 242) // 243).astype(np.uint8)

    # qs[32..47]: 5 layers of 16 (weights 160..239)
    t1 = t[:, 160:240].reshape(n_blocks, 5, 16)
    q1 = ((((t1[:, 0] * 3 + t1[:, 1]) * 3 + t1[:, 2]) * 3 + t1[:, 3]) * 3 + t1[:, 4])
    qs_1 = ((q1 * 256 + 242) // 243).astype(np.uint8)

    # qh[0..3]: 4 layers of 4 (weights 240..255), shifted by *3 to MSB trit
    t2 = t[:, 240:256].reshape(n_blocks, 4, 4)
    q2 = (((t2[:, 0] * 3 + t2[:, 1]) * 3 + t2[:, 2]) * 3 + t2[:, 3]) * 3
    qh = ((q2 * 256 + 242) // 243).astype(np.uint8)

    d_bytes = np.ascontiguousarray(scales_arr.astype("<f2")).view(np.uint8).reshape(n_blocks, 2)
    out = np.concatenate([qs_0, qs_1, qh, d_bytes], axis=1)
    return np.ascontiguousarray(out).tobytes()


def unpack_tq1_0(raw: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ``block_tq1_0`` bytes to FP32 matching ``dequantize_row_tq1_0`` exactly."""
    numel = math.prod(shape)
    if numel % QK_K != 0:
        raise ValueError(f"TQ1_0 numel must be divisible by {QK_K}, got {numel}")
    n_blocks = numel // QK_K
    expected = n_blocks * 54
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for TQ1_0 shape {shape}, got {len(raw)}")

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 54)
    qs_0 = buf[:, 0:32].astype(np.uint16)
    qs_1 = buf[:, 32:48].astype(np.uint16)
    qh = buf[:, 48:52].astype(np.uint16)
    d = np.ascontiguousarray(buf[:, 52:54]).view("<f2").reshape(n_blocks, 1).astype(np.float32)

    pow3 = (1, 3, 9, 27, 81)
    y = np.empty((n_blocks, QK_K), dtype=np.float32)

    for n in range(5):
        q = (qs_0 * pow3[n]) & 0xFF
        xi = ((q * 3) >> 8).astype(np.int16) - 1
        y[:, n * 32 : (n + 1) * 32] = xi.astype(np.float32) * d

    for n in range(5):
        q = (qs_1 * pow3[n]) & 0xFF
        xi = ((q * 3) >> 8).astype(np.int16) - 1
        y[:, 160 + n * 16 : 160 + (n + 1) * 16] = xi.astype(np.float32) * d

    for n in range(4):
        q = (qh * pow3[n]) & 0xFF
        xi = ((q * 3) >> 8).astype(np.int16) - 1
        y[:, 240 + n * 4 : 240 + (n + 1) * 4] = xi.astype(np.float32) * d

    return y.reshape(shape)


def pack_tq2_0(w_q: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack ternary ``{-1, 0, +1}`` weights + per-256-block scales into ``block_tq2_0``.

    Matches ``quantize_row_tq2_0_ref`` / ``dequantize_row_tq2_0`` in
    ``llama.cpp/ggml/src/ggml-quants.c`` byte-for-byte:
    - ``qs[0..63]``: 2 chunks of 32 bytes; each byte packs 4 trits at stride 32
    - ``d``: little-endian IEEE 754 float16 scale (2 bytes)
    Total = 66 bytes per 256 weights (2.0625 bpw).
    """
    wq_arr = np.ascontiguousarray(w_q, dtype=np.int8)
    if wq_arr.size == 0 or wq_arr.shape[-1] % QK_K != 0:
        raise ValueError(
            f"TQ2_0 requires inner dimension divisible by {QK_K}, got shape {wq_arr.shape}"
        )
    n_blocks = wq_arr.size // QK_K
    blocks = wq_arr.reshape(n_blocks, QK_K)
    if np.any((blocks < -1) | (blocks > 1)):
        raise ValueError("TQ2_0 ternary weights must be in {-1, 0, +1}")

    scales_arr = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
    if scales_arr.size != n_blocks:
        raise ValueError(f"Expected {n_blocks} block scales, got {scales_arr.size}")

    t = (blocks + 1).astype(np.uint8).reshape(n_blocks, 2, 4, 32)
    qs = (
        (t[:, :, 0, :] & 3)
        | ((t[:, :, 1, :] & 3) << 2)
        | ((t[:, :, 2, :] & 3) << 4)
        | ((t[:, :, 3, :] & 3) << 6)
    ).reshape(n_blocks, 64)
    d_bytes = np.ascontiguousarray(scales_arr.astype("<f2")).view(np.uint8).reshape(n_blocks, 2)
    out = np.concatenate([qs, d_bytes], axis=1)
    return np.ascontiguousarray(out).tobytes()


def unpack_tq2_0(raw: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ``block_tq2_0`` bytes to FP32 matching ``dequantize_row_tq2_0`` exactly."""
    numel = math.prod(shape)
    if numel % QK_K != 0:
        raise ValueError(f"TQ2_0 numel must be divisible by {QK_K}, got {numel}")
    n_blocks = numel // QK_K
    expected = n_blocks * 66
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for TQ2_0 shape {shape}, got {len(raw)}")

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 66)
    qs = buf[:, 0:64].reshape(n_blocks, 2, 32)
    d = np.ascontiguousarray(buf[:, 64:66]).view("<f2").reshape(n_blocks, 1).astype(np.float32)

    y = np.empty((n_blocks, 2, 4, 32), dtype=np.float32)
    for shift_idx in range(4):
        q = ((qs >> (shift_idx * 2)) & 3).astype(np.int8) - 1
        y[:, :, shift_idx, :] = q.astype(np.float32) * d[:, :, None]

    return y.reshape(shape)


def quantize_q8_0(w: np.ndarray) -> bytes:
    """Quantize FP32 array to ``block_q8_0`` (2B fp16 d + 32B int8 qs = 34B per 32 weights)."""
    arr = np.ascontiguousarray(w, dtype=np.float32)
    if arr.size == 0 or arr.shape[-1] % QK8_0 != 0:
        raise ValueError(
            f"Q8_0 requires inner dimension divisible by {QK8_0}, got shape {arr.shape}"
        )
    n_blocks = arr.size // QK8_0
    blocks = arr.reshape(n_blocks, QK8_0)
    amax = np.max(np.abs(blocks), axis=-1)
    d = amax / 127.0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)

    d_bytes = np.ascontiguousarray(d.astype("<f2")).view(np.uint8).reshape(n_blocks, 2)
    qs_bytes = qs.view(np.uint8).reshape(n_blocks, QK8_0)
    out = np.concatenate([d_bytes, qs_bytes], axis=1)
    return np.ascontiguousarray(out).tobytes()


def dequantize_q8_0(raw: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ``block_q8_0`` bytes to FP32 matching ``dequantize_row_q8_0``."""
    numel = math.prod(shape)
    if numel % QK8_0 != 0:
        raise ValueError(f"Q8_0 numel must be divisible by {QK8_0}, got {numel}")
    n_blocks = numel // QK8_0
    expected = n_blocks * 34
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for Q8_0 shape {shape}, got {len(raw)}")

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = np.ascontiguousarray(buf[:, 0:2]).view("<f2").reshape(n_blocks, 1).astype(np.float32)
    qs = buf[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(shape)


def quantize_q4_k(w: np.ndarray) -> bytes:
    """Quantize FP32 array to ``block_q4_K`` (2B d + 2B dmin + 12B scales + 128B qs = 144B).

    Produces exact ``block_q4_K`` layout decodable by ``dequantize_row_q4_K`` in
    ``llama.cpp/ggml/src/ggml-quants.c``.
    """
    arr = np.ascontiguousarray(w, dtype=np.float32)
    if arr.size == 0 or arr.shape[-1] % QK_K != 0:
        raise ValueError(
            f"Q4_K requires inner dimension divisible by {QK_K}, got shape {arr.shape}"
        )
    n_blocks = arr.size // QK_K
    blocks = arr.reshape(n_blocks, 8, 32)

    xmin = np.minimum(0.0, np.min(blocks, axis=-1))
    xmax = np.max(blocks, axis=-1)
    scales = (xmax - xmin) / 15.0
    mins = -xmin  # always >= 0

    max_scale = np.max(scales, axis=-1)
    max_min = np.max(mins, axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        inv_scale = np.where(max_scale > 0.0, 63.0 / max_scale, 0.0)
        inv_min = np.where(max_min > 0.0, 63.0 / max_min, 0.0)

    ls = np.clip(np.rint(scales * inv_scale[:, None]), 0, 63).astype(np.uint8)
    lm = np.clip(np.rint(mins * inv_min[:, None]), 0, 63).astype(np.uint8)

    d_fp16 = (max_scale / 63.0).astype("<f2")
    dmin_fp16 = (max_min / 63.0).astype("<f2")

    scales_packed = np.zeros((n_blocks, 12), dtype=np.uint8)
    scales_packed[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    scales_packed[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    scales_packed[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)

    d_eff = d_fp16.astype(np.float32)[:, None] * ls.astype(np.float32)
    m_eff = dmin_fp16.astype(np.float32)[:, None] * lm.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        q_float = np.where(
            d_eff[:, :, None] > 0.0,
            (blocks + m_eff[:, :, None]) / d_eff[:, :, None],
            0.0,
        )
    quants = np.clip(np.rint(q_float), 0, 15).astype(np.uint8)

    qs = np.empty((n_blocks, 128), dtype=np.uint8)
    for pair in range(4):
        qs[:, pair * 32 : (pair + 1) * 32] = quants[:, 2 * pair, :] | (
            quants[:, 2 * pair + 1, :] << 4
        )

    d_bytes = np.ascontiguousarray(d_fp16).view(np.uint8).reshape(n_blocks, 2)
    dmin_bytes = np.ascontiguousarray(dmin_fp16).view(np.uint8).reshape(n_blocks, 2)
    out = np.concatenate([d_bytes, dmin_bytes, scales_packed, qs], axis=1)
    return np.ascontiguousarray(out).tobytes()


def dequantize_q4_k(raw: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ``block_q4_K`` bytes to FP32 matching ``dequantize_row_q4_K``."""
    numel = math.prod(shape)
    if numel % QK_K != 0:
        raise ValueError(f"Q4_K numel must be divisible by {QK_K}, got {numel}")
    n_blocks = numel // QK_K
    expected = n_blocks * 144
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for Q4_K shape {shape}, got {len(raw)}")

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = np.ascontiguousarray(buf[:, 0:2]).view("<f2").reshape(n_blocks).astype(np.float32)
    dmin = np.ascontiguousarray(buf[:, 2:4]).view("<f2").reshape(n_blocks).astype(np.float32)
    sc_bytes = buf[:, 4:16]
    qs = buf[:, 16:144]

    sc = np.empty((n_blocks, 8), dtype=np.uint8)
    m = np.empty((n_blocks, 8), dtype=np.uint8)
    sc[:, 0:4] = sc_bytes[:, 0:4] & 63
    m[:, 0:4] = sc_bytes[:, 4:8] & 63
    sc[:, 4:8] = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)

    y = np.empty((n_blocks, QK_K), dtype=np.float32)
    for pair in range(4):
        q_slice = qs[:, pair * 32 : (pair + 1) * 32]
        d1 = (d * sc[:, 2 * pair])[:, None]
        m1 = (dmin * m[:, 2 * pair])[:, None]
        d2 = (d * sc[:, 2 * pair + 1])[:, None]
        m2 = (dmin * m[:, 2 * pair + 1])[:, None]
        y[:, pair * 64 : pair * 64 + 32] = d1 * (q_slice & 0x0F).astype(np.float32) - m1
        y[:, pair * 64 + 32 : (pair + 1) * 64] = d2 * (q_slice >> 4).astype(np.float32) - m2

    return y.reshape(shape)


# =============================================================================
# GGUF v3 binary writer & header reader
# =============================================================================


def _encode_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _encode_gguf_value(vtype: GGUFValueType, value: Any) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _encode_gguf_string(str(value))
    if vtype == GGUFValueType.ARRAY:
        elem_type, items = value
        parts = [struct.pack("<IQ", int(elem_type), len(items))]
        if elem_type == GGUFValueType.STRING:
            parts.extend(_encode_gguf_string(str(item)) for item in items)
        else:
            st = _SCALAR_STRUCTS[elem_type]
            parts.extend(st.pack(item) for item in items)
        return b"".join(parts)
    return _SCALAR_STRUCTS[vtype].pack(value)


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


@dataclass
class _TensorRecord:
    name: str
    ne: tuple[int, ...]
    ggml_type: GGMLType
    raw_bytes: bytes


class GGUFWriter:
    """Pure-Python GGUF v3 binary file writer with strict 32-byte alignment."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of 2, got {alignment}")
        self.alignment = alignment
        self._kv: list[tuple[str, GGUFValueType, Any]] = []
        self._kv_keys: set[str] = set()
        self._tensors: list[_TensorRecord] = []
        self._tensor_names: set[str] = set()

    def _add_kv(self, key: str, vtype: GGUFValueType, value: Any) -> None:
        if key in self._kv_keys:
            raise ValueError(f"Duplicate GGUF metadata key: {key!r}")
        self._kv_keys.add(key)
        self._kv.append((key, vtype, value))

    def add_uint32(self, key: str, value: int) -> None:
        self._add_kv(key, GGUFValueType.UINT32, int(value))

    def add_int32(self, key: str, value: int) -> None:
        self._add_kv(key, GGUFValueType.INT32, int(value))

    def add_float32(self, key: str, value: float) -> None:
        self._add_kv(key, GGUFValueType.FLOAT32, float(value))

    def add_bool(self, key: str, value: bool) -> None:
        self._add_kv(key, GGUFValueType.BOOL, bool(value))

    def add_string(self, key: str, value: str) -> None:
        self._add_kv(key, GGUFValueType.STRING, str(value))

    def add_array(self, key: str, elem_type: GGUFValueType, values: Sequence[Any]) -> None:
        self._add_kv(key, GGUFValueType.ARRAY, (elem_type, list(values)))

    def add_tensor(
        self,
        name: str,
        raw_bytes: bytes,
        ne: Sequence[int],
        ggml_type: GGMLType,
    ) -> None:
        if len(name.encode("utf-8")) > 64:
            raise ValueError(f"GGUF tensor name exceeds 64 bytes: {name!r}")
        if name in self._tensor_names:
            raise ValueError(f"Duplicate GGUF tensor name: {name!r}")
        ne_tuple = tuple(int(d) for d in ne)
        expected = ggml_nbytes(ggml_type, ne_tuple)
        if len(raw_bytes) != expected:
            raise ValueError(
                f"Tensor {name!r} byte length mismatch: expected {expected} for "
                f"{ggml_type.name} ne={ne_tuple}, got {len(raw_bytes)}"
            )
        self._tensor_names.add(name)
        self._tensors.append(_TensorRecord(name=name, ne=ne_tuple, ggml_type=ggml_type, raw_bytes=raw_bytes))

    def write(self, path: str | Path) -> int:
        """Write complete GGUF v3 binary file and return total bytes written."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Build header + KV + tensor info in memory, then stream tensor payloads.
        header_parts: list[bytes] = [
            GGUF_MAGIC,
            struct.pack("<IQQ", GGUF_VERSION, len(self._tensors), len(self._kv)),
        ]
        for key, vtype, value in self._kv:
            header_parts.append(_encode_gguf_string(key))
            header_parts.append(struct.pack("<I", int(vtype)))
            header_parts.append(_encode_gguf_value(vtype, value))

        rel_offset = 0
        offsets: list[int] = []
        for rec in self._tensors:
            offsets.append(rel_offset)
            header_parts.append(_encode_gguf_string(rec.name))
            header_parts.append(struct.pack("<I", len(rec.ne)))
            header_parts.append(struct.pack(f"<{len(rec.ne)}Q", *rec.ne))
            header_parts.append(struct.pack("<IQ", int(rec.ggml_type), rel_offset))
            rel_offset = _align_offset(rel_offset + len(rec.raw_bytes), self.alignment)

        header_blob = b"".join(header_parts)
        data_start = _align_offset(len(header_blob), self.alignment)
        header_pad = data_start - len(header_blob)

        with out_path.open("wb") as f:
            f.write(header_blob)
            if header_pad:
                f.write(b"\x00" * header_pad)
            for idx, rec in enumerate(self._tensors):
                expected_pos = data_start + offsets[idx]
                cur_pos = f.tell()
                if cur_pos != expected_pos:
                    raise RuntimeError(
                        f"Internal alignment error for {rec.name}: pos={cur_pos} != {expected_pos}"
                    )
                f.write(rec.raw_bytes)
                pad_len = _align_offset(len(rec.raw_bytes), self.alignment) - len(rec.raw_bytes)
                if pad_len and idx < len(self._tensors) - 1:
                    f.write(b"\x00" * pad_len)
            total_bytes = f.tell()
        return total_bytes


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF in GGUF file (wanted {n} bytes, got {len(data)})")
    return data


def _read_gguf_string(f: BinaryIO) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, slen).decode("utf-8")


def _read_gguf_value(f: BinaryIO, vtype: GGUFValueType) -> Any:
    if vtype == GGUFValueType.STRING:
        return _read_gguf_string(f)
    if vtype == GGUFValueType.ARRAY:
        elem_type_raw, count = struct.unpack("<IQ", _read_exact(f, 12))
        elem_type = GGUFValueType(elem_type_raw)
        if elem_type == GGUFValueType.STRING:
            return [_read_gguf_string(f) for _ in range(count)]
        st = _SCALAR_STRUCTS[elem_type]
        raw = _read_exact(f, st.size * count)
        return [val[0] for val in st.iter_unpack(raw)]
    st = _SCALAR_STRUCTS[vtype]
    return st.unpack(_read_exact(f, st.size))[0]


def read_gguf_header(path: str | Path) -> dict[str, Any]:
    """Parse a GGUF v3 header, metadata KV table, and tensor info descriptors."""
    p = Path(path)
    with p.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version: {version}")

        kv: dict[str, Any] = {}
        kv_types: dict[str, GGUFValueType] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype_raw,) = struct.unpack("<I", _read_exact(f, 4))
            vtype = GGUFValueType(vtype_raw)
            kv[key] = _read_gguf_value(f, vtype)
            kv_types[key] = vtype

        alignment = int(kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(tensor_count):
            name = _read_gguf_string(f)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims)))
            ggml_type_raw, offset = struct.unpack("<IQ", _read_exact(f, 12))
            gtype = GGMLType(ggml_type_raw)
            tensors[name] = {
                "dims": dims,
                "ggml_type": gtype,
                "offset": offset,
                "nbytes": ggml_nbytes(gtype, dims),
            }

        data_offset = _align_offset(f.tell(), alignment)

    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "alignment": alignment,
        "data_offset": data_offset,
        "kv": kv,
        "kv_types": kv_types,
        "tensors": tensors,
    }


# =============================================================================
# Tokenizer metadata extraction (Kerbal 32k BPE & Qwen3-4B-Base / HF BPE)
# =============================================================================


def _resolve_tokenizer_files(tokenizer_spec: str | Path) -> tuple[Path, Path | None]:
    """Resolve a tokenizer.json path (and optional tokenizer_config.json)."""
    p = Path(tokenizer_spec)
    if p.is_file():
        cfg = p.parent / "tokenizer_config.json"
        return p, cfg if cfg.is_file() else None
    if p.is_dir():
        tok_json = p / "tokenizer.json"
        if not tok_json.is_file():
            raise FileNotFoundError(f"No tokenizer.json found in directory {p}")
        cfg = p / "tokenizer_config.json"
        return tok_json, cfg if cfg.is_file() else None

    # Treat as Hugging Face repo ID (works offline if cached).
    from huggingface_hub import hf_hub_download

    tok_path = Path(hf_hub_download(str(tokenizer_spec), "tokenizer.json"))
    cfg_path: Path | None = None
    try:
        cfg_path = Path(hf_hub_download(str(tokenizer_spec), "tokenizer_config.json"))
    except Exception:
        cfg_path = None
    return tok_path, cfg_path


def _detect_pre_tokenizer(tok_data: Mapping[str, Any], tok_cfg: Mapping[str, Any] | None) -> str:
    """Detect canonical ``llama.cpp`` ``tokenizer.ggml.pre`` identifier."""
    if tok_cfg:
        tok_cls = str(tok_cfg.get("tokenizer_class", "")).lower()
        if "qwen" in tok_cls:
            return "qwen2"

    pre = tok_data.get("pre_tokenizer")
    if isinstance(pre, Mapping):
        pre_json = json.dumps(pre)
        if "\\p{L}+" in pre_json and "\\p{N}" in pre_json:
            return "qwen2"
        if pre.get("type") == "ByteLevel":
            return "gpt-2"
    return "gpt-2"


def _extract_token_str(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping) and isinstance(val.get("content"), str):
        return str(val["content"])
    return None


def extract_tokenizer_gguf_metadata(
    tokenizer_spec: str | Path,
    vocab_size: int,
) -> dict[str, Any]:
    """Extract GGUF ``tokenizer.ggml.*`` fields from a BPE ``tokenizer.json``.

    Supports both Kerbal's 32k ByteLevel BPE tokenizer (merges as 2-element lists)
    and Hugging Face Qwen3-4B-Base / Qwen2 BPE tokenizers (merges as space-separated
    strings, vocab padded to ``vocab_size`` with UNUSED tokens).
    """
    tok_json_path, tok_cfg_path = _resolve_tokenizer_files(tokenizer_spec)
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    tok_cfg: dict[str, Any] | None = (
        json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path is not None else None
    )

    model_section = tok_data.get("model") or {}
    raw_vocab: dict[str, int] = dict(model_section.get("vocab") or {})
    added_tokens: list[dict[str, Any]] = list(tok_data.get("added_tokens") or [])

    id_to_token: dict[int, str] = {int(tid): str(tok) for tok, tid in raw_vocab.items()}
    special_ids: set[int] = set()
    user_defined_ids: set[int] = set()
    token_to_id: dict[str, int] = {str(tok): int(tid) for tok, tid in raw_vocab.items()}

    for entry in added_tokens:
        tid = int(entry["id"])
        content = str(entry["content"])
        id_to_token[tid] = content
        token_to_id[content] = tid
        if entry.get("special", False):
            special_ids.add(tid)
        else:
            user_defined_ids.add(tid)

    max_tok_id = max(id_to_token.keys(), default=-1)
    effective_vocab = max(int(vocab_size), max_tok_id + 1)

    tokens: list[str] = []
    token_types: list[int] = []
    for tid in range(effective_vocab):
        if tid in id_to_token:
            tokens.append(id_to_token[tid])
            if tid in special_ids:
                token_types.append(int(TokenType.CONTROL))
            elif tid in user_defined_ids:
                token_types.append(int(TokenType.USER_DEFINED))
            else:
                token_types.append(int(TokenType.NORMAL))
        else:
            tokens.append(f"[PAD{tid}]")
            token_types.append(int(TokenType.UNUSED))

    raw_merges = model_section.get("merges") or []
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        elif isinstance(m, str):
            merges.append(m)
        else:
            raise ValueError(f"Unsupported BPE merge entry: {m!r}")

    pre = _detect_pre_tokenizer(tok_data, tok_cfg)

    bos_id: int | None = None
    eos_id: int | None = None
    pad_id: int | None = None

    if tok_cfg:
        bos_tok = _extract_token_str(tok_cfg.get("bos_token"))
        eos_tok = _extract_token_str(tok_cfg.get("eos_token"))
        pad_tok = _extract_token_str(tok_cfg.get("pad_token"))
        if bos_tok is not None and bos_tok in token_to_id:
            bos_id = token_to_id[bos_tok]
        if eos_tok is not None and eos_tok in token_to_id:
            eos_id = token_to_id[eos_tok]
        if pad_tok is not None and pad_tok in token_to_id:
            pad_id = token_to_id[pad_tok]

    # Fallback lookup for Kerbal 32k / Qwen special tokens when tokenizer_config.json is absent.
    if bos_id is None:
        for cand in ("<|bos|>", "<s>"):
            if cand in token_to_id:
                bos_id = token_to_id[cand]
                break
    if eos_id is None:
        for cand in ("<|eos|>", "<|endoftext|>", "<|im_end|>", "</s>"):
            if cand in token_to_id:
                eos_id = token_to_id[cand]
                break
    if pad_id is None:
        for cand in ("<|pad|>", "<|endoftext|>", "<pad>"):
            if cand in token_to_id:
                pad_id = token_to_id[cand]
                break

    meta: dict[str, Any] = {
        "model": "gpt2",
        "pre": pre,
        "tokens": tokens,
        "token_type": token_types,
        "merges": merges,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "padding_token_id": pad_id,
        "add_bos_token": False,
    }
    if tok_cfg and isinstance(tok_cfg.get("chat_template"), str):
        meta["chat_template"] = tok_cfg["chat_template"]
    return meta


# =============================================================================
# BitLinear quantization + group_size audit & Kerbal tensor mapping
# =============================================================================


@dataclass
class TensorQuantAudit:
    """Per-tensor quantization audit record for BitLinear GGUF export."""

    name: str
    shape: tuple[int, ...]
    ggml_type: str
    bitlinear_group_size: int | None
    max_abs_err: float
    rmse: float
    cosine_sim: float
    fallback_reason: str | None = None


@dataclass
class GGUFExportSummary:
    """Structured summary returned by :func:`export_gguf`."""

    output_path: str
    total_bytes: int
    tensor_count: int
    weight_type: str
    emb_type: str
    bitlinear_group_size: int | None
    bitlinear_tensor_count: int
    bitlinear_fallback_count: int
    bitlinear_max_abs_err: float
    bitlinear_mean_rmse: float
    bitlinear_min_cosine: float
    bitlinear_mean_cosine: float
    tokenizer_vocab_size: int | None = None
    audits: list[TensorQuantAudit] = field(default_factory=list)


def _expand_kerbal_scales(scales: Tensor, k: int, group_size: int | None) -> Tensor:
    scales_f = scales.float()
    if group_size is None:
        return scales_f.expand(scales_f.shape[0], k)
    return scales_f.repeat_interleave(int(group_size), dim=-1)[:, :k]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def quantize_bitlinear_for_gguf(
    weight: Tensor,
    *,
    name: str,
    weight_type: WeightType,
    group_size: int | None,
    use_bitlinear: bool = True,
) -> tuple[bytes, GGMLType, TensorQuantAudit]:
    """Quantize a Kerbal BitLinear weight matrix to ``TQ1_0``, ``TQ2_0``, or ``F16``.

    Computes Kerbal's exact AbsMean ternary effective weight ``W_eff`` using
    ``group_size``, packs into 256-weight llama.cpp blocks (using exact scales
    when ``group_size in (None, 256)`` and L2-optimal best-fit block scales when
    ``group_size`` is not 256), and returns reconstruction error & cosine audit.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight for {name}, got shape {tuple(weight.shape)}")
    m, k = int(weight.shape[0]), int(weight.shape[1])

    if not use_bitlinear:
        arr_f32 = weight.detach().cpu().float().numpy()
        arr_f16 = np.ascontiguousarray(arr_f32.astype("<f2"))
        rec = arr_f16.astype(np.float32)
        diff = arr_f32 - rec
        audit = TensorQuantAudit(
            name=name,
            shape=(m, k),
            ggml_type="F16",
            bitlinear_group_size=group_size,
            max_abs_err=float(np.max(np.abs(diff))),
            rmse=float(np.sqrt(np.mean(diff * diff))),
            cosine_sim=_cosine_similarity(arr_f32, rec),
            fallback_reason="use_bitlinear=False",
        )
        return arr_f16.tobytes(), GGMLType.F16, audit

    w_q_t, gamma_t = quantize_ternary_absmean(weight.detach().cpu(), group_size=group_size)
    w_eff_t = w_q_t.float() * _expand_kerbal_scales(gamma_t, k, group_size)
    w_eff = w_eff_t.numpy()

    if weight_type == "f16" or k % QK_K != 0:
        reason = None if weight_type == "f16" else f"K={k} not divisible by {QK_K}"
        arr_f16 = np.ascontiguousarray(w_eff.astype("<f2"))
        rec = arr_f16.astype(np.float32)
        diff = w_eff - rec
        audit = TensorQuantAudit(
            name=name,
            shape=(m, k),
            ggml_type="F16",
            bitlinear_group_size=group_size,
            max_abs_err=float(np.max(np.abs(diff))),
            rmse=float(np.sqrt(np.mean(diff * diff))),
            cosine_sim=_cosine_similarity(w_eff, rec),
            fallback_reason=reason,
        )
        return arr_f16.tobytes(), GGMLType.F16, audit

    n_blocks_per_row = k // QK_K
    w_q_np = w_q_t.numpy().astype(np.int8)

    if group_size is None:
        # Per-row scale: lossless across all 256-weight blocks in the row.
        block_scales = np.broadcast_to(
            gamma_t.numpy().astype(np.float32).reshape(m, 1),
            (m, n_blocks_per_row),
        ).copy()
        packed_wq = w_q_np
    elif int(group_size) == QK_K:
        # Exact 1-to-1 match with QK_K=256.
        block_scales = gamma_t.numpy().astype(np.float32).reshape(m, n_blocks_per_row)
        packed_wq = w_q_np
    else:
        # Non-256 group_size (e.g. 128): compute L2-optimal 256-weight block scale
        # d* = sum(W_eff * q) / sum(q^2) minimizing ||W_eff - d * q||_2^2.
        w_eff_blk = w_eff.reshape(m * n_blocks_per_row, QK_K)
        q_blk = w_q_np.reshape(m * n_blocks_per_row, QK_K).astype(np.float32)
        denom = np.sum(q_blk * q_blk, axis=-1)
        numer = np.sum(w_eff_blk * q_blk, axis=-1)
        d_opt = np.where(denom > 0.0, numer / np.maximum(denom, 1.0), 0.0)
        # Single coordinate refinement step (keeps trits identical whenever sub-scales are close,
        # and strictly reduces L2 error if a sub-block has much smaller scale).
        with np.errstate(divide="ignore", invalid="ignore"):
            q_ref = np.where(
                d_opt[:, None] > 0.0,
                np.clip(np.rint(w_eff_blk / d_opt[:, None]), -1.0, 1.0),
                0.0,
            )
        denom2 = np.sum(q_ref * q_ref, axis=-1)
        numer2 = np.sum(w_eff_blk * q_ref, axis=-1)
        d_opt2 = np.where(denom2 > 0.0, numer2 / np.maximum(denom2, 1.0), 0.0)
        block_scales = d_opt2.astype(np.float32).reshape(m, n_blocks_per_row)
        packed_wq = q_ref.astype(np.int8).reshape(m, k)

    if weight_type == "tq1_0":
        raw = pack_tq1_0(packed_wq, block_scales)
        gtype = GGMLType.TQ1_0
        rec = unpack_tq1_0(raw, (m, k))
    elif weight_type == "tq2_0":
        raw = pack_tq2_0(packed_wq, block_scales)
        gtype = GGMLType.TQ2_0
        rec = unpack_tq2_0(raw, (m, k))
    else:
        raise ValueError(f"Unsupported weight_type: {weight_type!r}")

    diff = w_eff - rec
    audit = TensorQuantAudit(
        name=name,
        shape=(m, k),
        ggml_type=gtype.name,
        bitlinear_group_size=group_size,
        max_abs_err=float(np.max(np.abs(diff))),
        rmse=float(np.sqrt(np.mean(diff * diff))),
        cosine_sim=_cosine_similarity(w_eff, rec),
    )
    return raw, gtype, audit


def _quantize_embedding(weight: Tensor, emb_type: EmbType) -> tuple[bytes, GGMLType]:
    arr = np.ascontiguousarray(weight.detach().cpu().float().numpy())
    k = arr.shape[-1]
    if emb_type == "f16":
        return np.ascontiguousarray(arr.astype("<f2")).tobytes(), GGMLType.F16
    if emb_type == "q8_0":
        if k % QK8_0 != 0:
            return np.ascontiguousarray(arr.astype("<f2")).tobytes(), GGMLType.F16
        return quantize_q8_0(arr), GGMLType.Q8_0
    if emb_type == "q4_k":
        if k % QK_K != 0:
            return np.ascontiguousarray(arr.astype("<f2")).tobytes(), GGMLType.F16
        return quantize_q4_k(arr), GGMLType.Q4_K
    raise ValueError(f"Unsupported emb_type: {emb_type!r}")


def _map_kerbal_tensor(
    pt_name: str,
    layer_types: Sequence[str],
    tie_word_embeddings: bool,
) -> tuple[str | None, str]:
    """Map a Kerbal PyTorch state_dict key to ``(gguf_name, role)``.

    Roles: ``"emb"``, ``"norm"``, ``"bitlinear"``, ``"dense_f32"``.
    Returns ``(None, "skip")`` for tied ``lm_head.weight``.
    """
    if pt_name == "embed_tokens.weight":
        return "token_embd.weight", "emb"
    if pt_name == "norm.weight":
        return "output_norm.weight", "norm"
    if pt_name == "lm_head.weight":
        if tie_word_embeddings:
            return None, "skip"
        return "output.weight", "emb"

    if not pt_name.startswith("layers."):
        raise ValueError(f"Unrecognized Kerbal top-level tensor: {pt_name!r}")

    parts = pt_name.split(".")
    layer_idx = int(parts[1])
    suffix = ".".join(parts[2:])
    ltype = layer_types[layer_idx]

    # Common per-layer tensors
    common_map: dict[str, tuple[str, str]] = {
        "attn_norm.weight": (f"blk.{layer_idx}.attn_norm.weight", "norm"),
        "ffn_norm.weight": (f"blk.{layer_idx}.ffn_norm.weight", "norm"),
        "ffn.gate_proj.weight": (f"blk.{layer_idx}.ffn_gate.weight", "bitlinear"),
        "ffn.up_proj.weight": (f"blk.{layer_idx}.ffn_up.weight", "bitlinear"),
        "ffn.sub_ln.weight": (f"blk.{layer_idx}.ffn_sub_norm.weight", "norm"),
        "ffn.down_proj.weight": (f"blk.{layer_idx}.ffn_down.weight", "bitlinear"),
    }
    if suffix in common_map:
        return common_map[suffix]

    if ltype == "gqa":
        gqa_map: dict[str, tuple[str, str]] = {
            "mixer.q_proj.weight": (f"blk.{layer_idx}.attn_q.weight", "bitlinear"),
            "mixer.k_proj.weight": (f"blk.{layer_idx}.attn_k.weight", "bitlinear"),
            "mixer.v_proj.weight": (f"blk.{layer_idx}.attn_v.weight", "bitlinear"),
            "mixer.q_norm.weight": (f"blk.{layer_idx}.attn_q_norm.weight", "norm"),
            "mixer.k_norm.weight": (f"blk.{layer_idx}.attn_k_norm.weight", "norm"),
            "mixer.sub_ln.weight": (f"blk.{layer_idx}.attn_sub_norm.weight", "norm"),
            "mixer.o_proj.weight": (f"blk.{layer_idx}.attn_output.weight", "bitlinear"),
        }
        if suffix in gqa_map:
            return gqa_map[suffix]
    elif ltype == "deltanet":
        dn_map: dict[str, tuple[str, str]] = {
            "mixer.q_proj.weight": (f"blk.{layer_idx}.attn_q.weight", "bitlinear"),
            "mixer.k_proj.weight": (f"blk.{layer_idx}.attn_k.weight", "bitlinear"),
            "mixer.v_proj.weight": (f"blk.{layer_idx}.attn_v.weight", "bitlinear"),
            "mixer.g_proj.weight": (f"blk.{layer_idx}.attn_gate.weight", "bitlinear"),
            "mixer.alpha_proj.weight": (f"blk.{layer_idx}.ssm_alpha.weight", "dense_f32"),
            "mixer.alpha_proj.bias": (f"blk.{layer_idx}.ssm_alpha.bias", "dense_f32"),
            "mixer.beta_proj.weight": (f"blk.{layer_idx}.ssm_beta.weight", "dense_f32"),
            "mixer.beta_proj.bias": (f"blk.{layer_idx}.ssm_beta.bias", "dense_f32"),
            "mixer.sub_ln.weight": (f"blk.{layer_idx}.ssm_norm.weight", "norm"),
            "mixer.o_proj.weight": (f"blk.{layer_idx}.ssm_out.weight", "bitlinear"),
        }
        if suffix in dn_map:
            return dn_map[suffix]

    raise ValueError(f"Unrecognized Kerbal tensor {pt_name!r} for layer_type={ltype!r}")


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
            raise ValueError("Checkpoint does not contain 'model_config'; pass model_config explicitly")
        cfg = (
            raw_cfg
            if isinstance(raw_cfg, ModelConfig)
            else ModelConfig.from_dict(dict(raw_cfg))
        )
        # Strip optional torch.compile `_orig_mod.` prefix if present.
        cleaned: dict[str, Tensor] = {}
        for k, v in raw_state.items():
            if not isinstance(v, Tensor):
                continue
            key = k.removeprefix("_orig_mod.")
            cleaned[key] = v.detach().cpu()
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

    raise TypeError(f"Unsupported source type for GGUF export: {type(source).__name__}")


def export_gguf(
    source: nn.Module | Mapping[str, Tensor] | str | Path,
    output_path: str | Path,
    *,
    weight_type: WeightType = "tq1_0",
    emb_type: EmbType = "q8_0",
    tokenizer: str | Path | None = None,
    model_config: ModelConfig | Mapping[str, Any] | None = None,
    model_name: str | None = None,
) -> GGUFExportSummary:
    """Export a Kerbal checkpoint or module to a standard GGUF v3 file."""
    wtype_norm = str(weight_type).strip().lower()
    etype_norm = str(emb_type).strip().lower()
    if wtype_norm not in ("tq1_0", "tq2_0", "f16"):
        raise ValueError(f"Unsupported weight_type: {weight_type!r} (expected tq1_0, tq2_0, f16)")
    if etype_norm not in ("f16", "q8_0", "q4_k"):
        raise ValueError(f"Unsupported emb_type: {emb_type!r} (expected f16, q8_0, q4_k)")

    state_dict, cfg = _load_source_state(source, model_config=model_config)
    layer_types = cfg.layer_types()

    file_type_map: dict[str, LlamaFileType] = {
        "tq1_0": LlamaFileType.MOSTLY_TQ1_0,
        "tq2_0": LlamaFileType.MOSTLY_TQ2_0,
        "f16": LlamaFileType.MOSTLY_F16,
    }

    writer = GGUFWriter(alignment=GGUF_DEFAULT_ALIGNMENT)

    # 1. General metadata
    writer.add_string("general.architecture", "kerbal")
    writer.add_string("general.name", model_name or cfg.name)
    writer.add_uint32("general.file_type", int(file_type_map[wtype_norm]))
    writer.add_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT)
    writer.add_uint32("general.quantization_version", GGUF_QUANTIZATION_VERSION)

    # 2. Kerbal architecture metadata
    writer.add_uint32("kerbal.block_count", cfg.n_layers)
    writer.add_uint32("kerbal.embedding_length", cfg.d_model)
    writer.add_uint32("kerbal.context_length", cfg.max_seq_len)
    writer.add_uint32("kerbal.feed_forward_length", cfg.ffn_hidden)
    writer.add_uint32("kerbal.attention.head_count", cfg.n_heads)
    writer.add_uint32("kerbal.attention.head_count_kv", cfg.n_kv_heads)
    writer.add_uint32("kerbal.attention.key_length", cfg.head_dim)
    writer.add_uint32("kerbal.attention.value_length", cfg.head_dim)
    writer.add_float32("kerbal.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    writer.add_uint32("kerbal.rope.dimension_count", cfg.head_dim)
    writer.add_float32("kerbal.rope.freq_base", cfg.rope_theta)
    writer.add_uint32("kerbal.deltanet_ratio", cfg.deltanet_ratio)
    writer.add_uint32("kerbal.deltanet_chunk_size", cfg.deltanet_chunk_size)
    writer.add_uint32("kerbal.full_attention_interval", cfg.deltanet_ratio + 1)
    writer.add_uint32(
        "kerbal.bitlinear_group_size",
        0 if cfg.bitlinear_group_size is None else int(cfg.bitlinear_group_size),
    )
    writer.add_uint32("kerbal.vocab_size", cfg.vocab_size)

    # 3. Tokenizer metadata (optional if tokenizer is None, full when provided)
    tok_meta: dict[str, Any] | None = None
    if tokenizer is not None:
        tok_meta = extract_tokenizer_gguf_metadata(tokenizer, vocab_size=cfg.vocab_size)

    resolved_eos = (
        cfg.eos_token_id
        if cfg.eos_token_id is not None
        else (tok_meta.get("eos_token_id") if tok_meta is not None else None)
    )
    if resolved_eos is not None:
        writer.add_uint32("kerbal.eos_token_id", int(resolved_eos))

    if tok_meta is not None:
        writer.add_string("tokenizer.ggml.model", tok_meta["model"])
        writer.add_string("tokenizer.ggml.pre", tok_meta["pre"])
        writer.add_array("tokenizer.ggml.tokens", GGUFValueType.STRING, tok_meta["tokens"])
        writer.add_array("tokenizer.ggml.token_type", GGUFValueType.INT32, tok_meta["token_type"])
        writer.add_array("tokenizer.ggml.merges", GGUFValueType.STRING, tok_meta["merges"])
        if tok_meta.get("bos_token_id") is not None:
            writer.add_uint32("tokenizer.ggml.bos_token_id", int(tok_meta["bos_token_id"]))
        if resolved_eos is not None:
            writer.add_uint32("tokenizer.ggml.eos_token_id", int(resolved_eos))
        if tok_meta.get("padding_token_id") is not None:
            writer.add_uint32("tokenizer.ggml.padding_token_id", int(tok_meta["padding_token_id"]))
        writer.add_bool("tokenizer.ggml.add_bos_token", bool(tok_meta.get("add_bos_token", False)))
        if tok_meta.get("chat_template"):
            writer.add_string("tokenizer.chat_template", str(tok_meta["chat_template"]))

    # 4. Convert & add tensors in deterministic order
    audits: list[TensorQuantAudit] = []
    for pt_name, tensor in state_dict.items():
        gguf_name, role = _map_kerbal_tensor(pt_name, layer_types, cfg.tie_word_embeddings)
        if gguf_name is None:
            continue

        # GGML dimensions are reversed relative to PyTorch row-major shape.
        ne = tuple(int(d) for d in reversed(tensor.shape))

        if role == "emb":
            raw, gtype = _quantize_embedding(tensor, etype_norm)  # type: ignore[arg-type]
        elif role in ("norm", "dense_f32"):
            arr_f32 = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype="<f4")
            raw, gtype = arr_f32.tobytes(), GGMLType.F32
        elif role == "bitlinear":
            raw, gtype, audit = quantize_bitlinear_for_gguf(
                tensor,
                name=gguf_name,
                weight_type=wtype_norm,  # type: ignore[arg-type]
                group_size=cfg.bitlinear_group_size,
                use_bitlinear=cfg.use_bitlinear,
            )
            audits.append(audit)
        else:
            raise ValueError(f"Unexpected tensor role: {role!r}")

        writer.add_tensor(gguf_name, raw, ne=ne, ggml_type=gtype)

    total_bytes = writer.write(output_path)

    fallback_count = sum(1 for a in audits if a.fallback_reason is not None)
    max_abs_err = max((a.max_abs_err for a in audits), default=0.0)
    mean_rmse = float(np.mean([a.rmse for a in audits])) if audits else 0.0
    min_cosine = min((a.cosine_sim for a in audits), default=1.0)
    mean_cosine = float(np.mean([a.cosine_sim for a in audits])) if audits else 1.0

    return GGUFExportSummary(
        output_path=str(Path(output_path).resolve()),
        total_bytes=total_bytes,
        tensor_count=len(writer._tensors),
        weight_type=wtype_norm,
        emb_type=etype_norm,
        bitlinear_group_size=cfg.bitlinear_group_size,
        bitlinear_tensor_count=len(audits),
        bitlinear_fallback_count=fallback_count,
        bitlinear_max_abs_err=max_abs_err,
        bitlinear_mean_rmse=mean_rmse,
        bitlinear_min_cosine=min_cosine,
        bitlinear_mean_cosine=mean_cosine,
        tokenizer_vocab_size=len(tok_meta["tokens"]) if tok_meta is not None else None,
        audits=audits,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kerbal export-gguf",
        description="Export a Kerbal .pt checkpoint to standard GGUF v3 (TQ1_0 / TQ2_0 / F16).",
    )
    parser.add_argument(
        "--checkpoint",
        "--input",
        dest="checkpoint",
        type=str,
        required=True,
        help="Path to input Kerbal .pt checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output .gguf file.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Path to tokenizer.json, local tokenizer directory, or HF repo ID.",
    )
    parser.add_argument(
        "--weight-type",
        type=str,
        choices=("tq1_0", "tq2_0", "f16"),
        default="tq1_0",
        help="Quantization format for BitLinear weights (default: tq1_0).",
    )
    parser.add_argument(
        "--emb-type",
        type=str,
        choices=("f16", "q8_0", "q4_k"),
        default="q8_0",
        help="Quantization format for token embeddings (default: q8_0).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional override for GGUF general.name metadata.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit export summary as JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = export_gguf(
        args.checkpoint,
        args.output,
        weight_type=args.weight_type,
        emb_type=args.emb_type,
        tokenizer=args.tokenizer,
        model_name=args.name,
    )

    if args.json:
        payload = asdict(summary)
        print(json.dumps(payload, indent=2))
    else:
        size_mb = summary.total_bytes / (1024 * 1024)
        print(
            f"Exported GGUF v3: {summary.output_path} "
            f"({summary.total_bytes:,} bytes / {size_mb:.2f} MiB, {summary.tensor_count} tensors)"
        )
        print(
            f"  weight_type={summary.weight_type} emb_type={summary.emb_type} "
            f"bitlinear_group_size={summary.bitlinear_group_size} "
            f"bitlinear_tensors={summary.bitlinear_tensor_count} "
            f"(fallbacks={summary.bitlinear_fallback_count})"
        )
        print(
            f"  BitLinear audit: max_abs_err={summary.bitlinear_max_abs_err:.6e} "
            f"mean_rmse={summary.bitlinear_mean_rmse:.6e} "
            f"min_cosine={summary.bitlinear_min_cosine:.6f} "
            f"mean_cosine={summary.bitlinear_mean_cosine:.6f}"
        )
        if summary.tokenizer_vocab_size is not None:
            print(f"  tokenizer vocab_size={summary.tokenizer_vocab_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

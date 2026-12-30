"""Kerbal inference, SHA-256 .bitbin exporter, CUDA-Graph engine, and CLI."""

from kerbal.infer.cli import build_parser, main
from kerbal.infer.engine import GenerationConfig, KerbalEngine, sample_next_token
from kerbal.infer.exporter import (
    BITBIN_MAGIC,
    BITBIN_VERSION,
    BitBinHeader,
    BitBinIntegrityError,
    StandalonePackedTernaryTensor,
    dequantize_ternary,
    export_bitbin,
    load_bitbin,
    load_model_from_bitbin,
    pack_ternary_weights,
    quantize_ternary_absmean,
    transcode_packed,
    unpack_ternary_weights,
    verify_bitbin,
)

__all__ = [
    "BITBIN_MAGIC",
    "BITBIN_VERSION",
    "BitBinHeader",
    "BitBinIntegrityError",
    "GenerationConfig",
    "KerbalEngine",
    "StandalonePackedTernaryTensor",
    "build_parser",
    "dequantize_ternary",
    "export_bitbin",
    "load_bitbin",
    "load_model_from_bitbin",
    "main",
    "pack_ternary_weights",
    "quantize_ternary_absmean",
    "sample_next_token",
    "transcode_packed",
    "unpack_ternary_weights",
    "verify_bitbin",
]

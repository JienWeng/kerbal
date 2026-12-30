"""BitLinear wrapper and Double-Sparse ReLU^2 FFN built natively on tritcore."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.model.norms import SubLN

try:
    import tritcore as _tritcore

    HAS_TRITCORE = True
except ImportError:
    _tritcore = None
    HAS_TRITCORE = False

_tc_bitlinear_ste_ref = getattr(_tritcore, "bitlinear_ste_ref", None) if HAS_TRITCORE else None
_tc_fused_bitlinear_qat = getattr(_tritcore, "fused_bitlinear_qat", None) if HAS_TRITCORE else None
_tc_has_triton = getattr(_tritcore, "has_triton", None) if HAS_TRITCORE else None
_tc_quantize_weights_absmean = (
    getattr(_tritcore, "quantize_weights_absmean", None) if HAS_TRITCORE else None
)
_tc_pack_t5 = getattr(_tritcore, "pack_t5", None) if HAS_TRITCORE else None
_tc_unpack_t5 = getattr(_tritcore, "unpack_t5", None) if HAS_TRITCORE else None
_tc_pack_bp2 = getattr(_tritcore, "pack_bp2", None) if HAS_TRITCORE else None
_tc_unpack_bp2 = getattr(_tritcore, "unpack_bp2", None) if HAS_TRITCORE else None
_tc_relu_squared = getattr(_tritcore, "relu_squared", None) if HAS_TRITCORE else None
_tc_packed_tensor_cls = getattr(_tritcore, "PackedTernaryTensor", None) if HAS_TRITCORE else None
# Support both tritcore v0.1.0 and v0.2.0 naming seamlessly.
_tc_packed_linear_cls = (
    getattr(_tritcore, "PackedBitLinear", None)
    or getattr(_tritcore, "PackedTernaryLinear", None)
    if HAS_TRITCORE
    else None
)
_tc_double_sparse_cls = (
    getattr(_tritcore, "DoubleSparseFFN", None)
    or getattr(_tritcore, "DoubleSparseBitLinear", None)
    if HAS_TRITCORE
    else None
)
_tc_ds_bp2_cuda_ptx = getattr(_tritcore, "ds_bp2_cuda_ptx", None) if HAS_TRITCORE else None


def relu_squared(x: Tensor) -> Tensor:
    """Apply ``ReLU^2(x) = relu(x)^2`` activation to induce block sparsity."""
    if _tc_relu_squared is not None:
        return _tc_relu_squared(x)
    r = F.relu(x)
    return r * r


def _rmsnorm_fallback(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _quant_act_int8_absmax_fallback(x: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    x_f = x.detach().float()
    absmax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale_x = absmax / 127.0
    x_q = (x_f / scale_x).round().clamp(-127.0, 127.0).to(torch.int8)
    return x_q.contiguous(), scale_x.contiguous()


def _quantize_weights_absmean_fallback(
    w: Tensor,
    group_size: int | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    m, k = w.shape
    w_f = w.detach().float()
    if group_size is None:
        gamma = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
        w_q = (w_f / gamma).round().clamp(-1.0, 1.0).to(torch.int8)
        return w_q.contiguous(), gamma.contiguous()

    if group_size <= 0:
        raise ValueError(f"group_size must be positive or None, got {group_size}")

    if k % group_size == 0:
        num_groups = k // group_size
        w_g = w_f.view(m, num_groups, group_size)
        gamma = w_g.abs().mean(dim=-1).clamp(min=eps)
        w_q = (w_g / gamma.unsqueeze(-1)).round().clamp(-1.0, 1.0).to(torch.int8).view(m, k)
        return w_q.contiguous(), gamma.contiguous()

    full_groups = k // group_size
    gamma_parts: list[Tensor] = []
    q_parts: list[Tensor] = []
    if full_groups > 0:
        w_full = w_f[:, : full_groups * group_size].view(m, full_groups, group_size)
        g_full = w_full.abs().mean(dim=-1).clamp(min=eps)
        q_full = (
            (w_full / g_full.unsqueeze(-1))
            .round()
            .clamp(-1.0, 1.0)
            .to(torch.int8)
            .view(m, full_groups * group_size)
        )
        gamma_parts.append(g_full)
        q_parts.append(q_full)

    w_tail = w_f[:, full_groups * group_size :]
    g_tail = w_tail.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    q_tail = (w_tail / g_tail).round().clamp(-1.0, 1.0).to(torch.int8)
    gamma_parts.append(g_tail)
    q_parts.append(q_tail)
    return torch.cat(q_parts, dim=-1).contiguous(), torch.cat(gamma_parts, dim=-1).contiguous()


def _expand_group_scales(scales: Tensor, k: int, group_size: int | None) -> Tensor:
    scales_f = scales.float()
    if group_size is None:
        return scales_f.expand(scales_f.shape[0], k)
    if scales_f.shape[1] == 1 and k <= group_size:
        return scales_f.expand(scales_f.shape[0], k)
    return scales_f.repeat_interleave(group_size, dim=-1)[:, :k]


def _bitlinear_ste_fallback(
    x: Tensor,
    weight: Tensor,
    subln_weight: Tensor | None = None,
    bias: Tensor | None = None,
    subln: bool = False,
    group_size: int | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Bit-exact pure-PyTorch AbsMean 1.58-bit ternary STE + AbsMax INT8 fallback."""
    x_f = x.float()
    if subln:
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_norm = x_f * inv_rms
        if subln_weight is not None:
            x_norm = x_norm * subln_weight.float()
    else:
        x_norm = x_f

    absmax = x_norm.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale_x = absmax / 127.0
    x_deq = (x_norm.detach() / scale_x).round().clamp(-127.0, 127.0) * scale_x
    x_ste = x_norm + (x_deq - x_norm).detach()

    w_f = weight.float()
    w_q, gamma = _quantize_weights_absmean_fallback(w_f, group_size=group_size, eps=1e-5)
    w_deq = w_q.float() * _expand_group_scales(gamma, w_f.shape[1], group_size)
    w_ste = w_f + (w_deq - w_f).detach()

    bias_f = None if bias is None else bias.float()
    return F.linear(x_ste, w_ste, bias_f).to(x.dtype)


def _pack_t5_fallback(
    w_q: Tensor,
    scales: Tensor,
    group_size: int | None = None,
    pad_k_multiple: int = 80,
) -> dict[str, Any]:
    m, k = w_q.shape
    k_pad = math.ceil(k / pad_k_multiple) * pad_k_multiple
    w_pad = F.pad(w_q.to(torch.int8), (0, k_pad - k), value=0)
    t = (w_pad.to(torch.int16) + 1).view(m, k_pad // 5, 5)
    data = (
        t[..., 0] + 3 * t[..., 1] + 9 * t[..., 2] + 27 * t[..., 3] + 81 * t[..., 4]
    ).to(torch.uint8).contiguous()
    return {
        "fmt": "T5_160",
        "orig_shape": (m, k),
        "padded_shape": (m, k_pad),
        "group_size": group_size,
        "scales": scales.detach().float().contiguous(),
        "tile_m": 0,
        "tile_k": 0,
        "data": data,
        "pos_plane": None,
        "neg_plane": None,
    }


def _unpack_t5_fallback(entry: dict[str, Any]) -> Tensor:
    m, k = entry["orig_shape"]
    _, k_pad = entry["padded_shape"]
    cur = entry["data"].to(torch.int32)
    cols: list[Tensor] = []
    for _ in range(5):
        q = (cur * 171) >> 9
        r = cur - 3 * q
        cols.append((r - 1).to(torch.int8))
        cur = q
    return torch.stack(cols, dim=-1).reshape(m, k_pad)[:, :k].contiguous()


def _pack_bp2_fallback(
    w_q: Tensor,
    scales: Tensor,
    group_size: int | None = None,
    tile_m: int = 128,
    tile_k: int = 64,
    swizzle: bool = True,
) -> dict[str, Any]:
    m, k = w_q.shape
    if swizzle:
        m_pad = math.ceil(m / tile_m) * tile_m
        k_pad = math.ceil(k / tile_k) * tile_k
        stored_tm, stored_tk = tile_m, tile_k
    else:
        m_pad = m
        k_pad = math.ceil(k / 32) * 32
        stored_tm, stored_tk = 0, 0
    w_pad = F.pad(w_q.to(torch.int8), (0, k_pad - k, 0, m_pad - m), value=0)
    k_words = k_pad // 32
    shifts = torch.arange(32, dtype=torch.int64, device=w_q.device)
    w_groups = w_pad.view(m_pad, k_words, 32)
    pos = ((w_groups == 1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)
    neg = ((w_groups == -1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)
    if swizzle:
        pos = (
            pos.view(m_pad // stored_tm, stored_tm, k_pad // stored_tk, stored_tk // 32)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        neg = (
            neg.view(m_pad // stored_tm, stored_tm, k_pad // stored_tk, stored_tk // 32)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    return {
        "fmt": "BP2_200",
        "orig_shape": (m, k),
        "padded_shape": (m_pad, k_pad),
        "group_size": group_size,
        "scales": scales.detach().float().contiguous(),
        "tile_m": stored_tm,
        "tile_k": stored_tk,
        "data": None,
        "pos_plane": pos,
        "neg_plane": neg,
    }


def _unpack_bp2_fallback(entry: dict[str, Any]) -> Tensor:
    m, k = entry["orig_shape"]
    m_pad, k_pad = entry["padded_shape"]
    k_words = k_pad // 32
    pos = entry["pos_plane"]
    neg = entry["neg_plane"]
    if entry["tile_m"] > 0 and entry["tile_k"] > 0:
        pos = pos.permute(0, 2, 1, 3).reshape(m_pad, k_words)
        neg = neg.permute(0, 2, 1, 3).reshape(m_pad, k_words)
    shifts = torch.arange(32, dtype=torch.int64, device=pos.device)
    pos_bits = (((pos.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    neg_bits = (((neg.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    return (pos_bits - neg_bits).reshape(m_pad, k_pad)[:m, :k].contiguous()


def _exact_matmul_fallback(
    x_int8: Tensor,
    scale_x: Tensor,
    w_q: Tensor,
    scales_w: Tensor,
    group_size: int | None,
    bias: Tensor | None,
    out_dtype: torch.dtype,
    block_k: int | None = None,
) -> Tensor:
    lead_shape = x_int8.shape[:-1]
    k = x_int8.shape[-1]
    m = w_q.shape[0]
    x_2d = x_int8.reshape(-1, k)
    b = x_2d.shape[0]
    if block_k is not None:
        num_blocks = math.ceil(k / block_k)
        pad_k = num_blocks * block_k
        x_pad = F.pad(x_2d, (0, pad_k - k), value=0).view(b, num_blocks, block_k)
        active = x_pad.ne(0).any(dim=-1, keepdim=True)
        x_2d = torch.where(active, x_pad, torch.zeros_like(x_pad)).reshape(b, pad_k)[:, :k]

    sx_2d = scale_x.reshape(b, 1).float()
    sw_f = scales_w.float()
    w_i32 = w_q.to(device=x_2d.device, dtype=torch.int32)
    x_i32 = x_2d.to(torch.int32)

    if group_size is None or sw_f.shape[1] == 1:
        acc = torch.mm(x_i32, w_i32.t()) if x_i32.device.type == "cpu" else (
            torch.mm(x_i32.double(), w_i32.double().t()).round().to(torch.int32)
        )
        out = acc.float() * sx_2d * sw_f.to(x_2d.device).view(1, m)
    else:
        num_groups = math.ceil(k / group_size)
        out = torch.zeros((b, m), dtype=torch.float32, device=x_2d.device)
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, k)
            if x_i32.device.type == "cpu":
                acc_g = torch.mm(x_i32[:, start:end], w_i32[:, start:end].t())
            else:
                acc_g = (
                    torch.mm(
                        x_i32[:, start:end].double(),
                        w_i32[:, start:end].double().t(),
                    )
                    .round()
                    .to(torch.int32)
                )
            out = out + acc_g.float() * sw_f[:, g].to(x_2d.device).view(1, m)
        out = out * sx_2d

    if bias is not None:
        out = out + bias.to(x_2d.device).float().view(1, m)
    return out.to(out_dtype).reshape(*lead_shape, m).contiguous()


class _FallbackPackedLinear(nn.Module):
    """Pure-PyTorch packed ternary inference module matching ``tritcore`` numerics."""

    def __init__(
        self,
        packed: dict[str, Any],
        *,
        subln: bool = False,
        subln_weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-6,
        double_sparse: bool = False,
        block_k: int = 64,
    ) -> None:
        super().__init__()
        self.fmt: str = packed["fmt"]
        self.orig_shape: tuple[int, int] = tuple(packed["orig_shape"])
        self.padded_shape: tuple[int, int] = tuple(packed["padded_shape"])
        self.out_features, self.in_features = self.orig_shape
        self.group_size: int | None = packed["group_size"]
        self.tile_m: int = int(packed.get("tile_m", 0))
        self.tile_k: int = int(packed.get("tile_k", 0))
        self.subln = subln
        self.eps = eps
        self.double_sparse = double_sparse
        self.block_k = block_k

        self.register_buffer("scales", packed["scales"].detach().float().clone())
        self.register_buffer(
            "data", None if packed.get("data") is None else packed["data"].detach().clone()
        )
        self.register_buffer(
            "pos_plane",
            None if packed.get("pos_plane") is None else packed["pos_plane"].detach().clone(),
        )
        self.register_buffer(
            "neg_plane",
            None if packed.get("neg_plane") is None else packed["neg_plane"].detach().clone(),
        )
        self.register_buffer(
            "subln_weight",
            None if subln_weight is None else subln_weight.detach().float().clone(),
        )
        self.register_buffer(
            "bias",
            None if bias is None else bias.detach().float().clone(),
        )

    def _unpack(self) -> Tensor:
        entry = {
            "fmt": self.fmt,
            "orig_shape": self.orig_shape,
            "padded_shape": self.padded_shape,
            "tile_m": self.tile_m,
            "tile_k": self.tile_k,
            "data": self.data,
            "pos_plane": self.pos_plane,
            "neg_plane": self.neg_plane,
        }
        if self.fmt == "T5_160":
            return _unpack_t5_fallback(entry)
        return _unpack_bp2_fallback(entry)

    def forward(self, x: Tensor) -> Tensor:
        out_dtype = x.dtype if x.is_floating_point() else torch.float32
        x_in = _rmsnorm_fallback(x, self.subln_weight, eps=self.eps) if self.subln else x
        x_int8, scale_x = _quant_act_int8_absmax_fallback(x_in, eps=1e-5)
        w_q = self._unpack()
        return _exact_matmul_fallback(
            x_int8,
            scale_x,
            w_q,
            self.scales,
            group_size=self.group_size,
            bias=self.bias,
            out_dtype=out_dtype,
            block_k=self.block_k if self.double_sparse else None,
        )


def _to_packed_dict(packed_obj: Any) -> dict[str, Any]:
    if isinstance(packed_obj, dict):
        return packed_obj
    return {
        "fmt": packed_obj.fmt,
        "orig_shape": tuple(packed_obj.orig_shape),
        "padded_shape": tuple(packed_obj.padded_shape),
        "group_size": packed_obj.group_size,
        "scales": packed_obj.scales.detach().cpu().float().clone(),
        "tile_m": int(packed_obj.tile_m),
        "tile_k": int(packed_obj.tile_k),
        "data": None if packed_obj.data is None else packed_obj.data.detach().cpu().clone(),
        "pos_plane": (
            None if packed_obj.pos_plane is None else packed_obj.pos_plane.detach().cpu().clone()
        ),
        "neg_plane": (
            None if packed_obj.neg_plane is None else packed_obj.neg_plane.detach().cpu().clone()
        ),
    }


def _dict_to_tritcore_packed(packed: dict[str, Any]) -> Any:
    return _tc_packed_tensor_cls(
        fmt=packed["fmt"],
        orig_shape=tuple(packed["orig_shape"]),
        padded_shape=tuple(packed["padded_shape"]),
        group_size=packed["group_size"],
        scales=packed["scales"],
        tile_m=int(packed.get("tile_m", 0)),
        tile_k=int(packed.get("tile_k", 0)),
        data=packed.get("data"),
        pos_plane=packed.get("pos_plane"),
        neg_plane=packed.get("neg_plane"),
    )


def _transcode_packed(packed: dict[str, Any], target_fmt: str) -> dict[str, Any]:
    src_fmt = packed["fmt"]
    if src_fmt == target_fmt:
        return packed
    if HAS_TRITCORE and _tc_packed_tensor_cls is not None:
        tc_obj = _dict_to_tritcore_packed(packed)
        if src_fmt == "T5_160" and _tc_unpack_t5 is not None:
            w_q = _tc_unpack_t5(tc_obj, method="lut")
        elif src_fmt == "BP2_200" and _tc_unpack_bp2 is not None:
            w_q = _tc_unpack_bp2(tc_obj)
        else:
            w_q = _unpack_t5_fallback(packed) if src_fmt == "T5_160" else _unpack_bp2_fallback(packed)
        if target_fmt == "BP2_200" and _tc_pack_bp2 is not None:
            return _to_packed_dict(
                _tc_pack_bp2(
                    w_q,
                    scales=packed["scales"],
                    group_size=packed["group_size"],
                    tile_m=128,
                    tile_k=64,
                    swizzle=True,
                )
            )
        if target_fmt == "T5_160" and _tc_pack_t5 is not None:
            return _to_packed_dict(
                _tc_pack_t5(
                    w_q,
                    scales=packed["scales"],
                    group_size=packed["group_size"],
                    pad_k_multiple=80,
                )
            )

    w_q = _unpack_t5_fallback(packed) if src_fmt == "T5_160" else _unpack_bp2_fallback(packed)
    if target_fmt == "BP2_200":
        return _pack_bp2_fallback(
            w_q,
            scales=packed["scales"],
            group_size=packed["group_size"],
            tile_m=128,
            tile_k=64,
            swizzle=True,
        )
    if target_fmt == "T5_160":
        return _pack_t5_fallback(
            w_q,
            scales=packed["scales"],
            group_size=packed["group_size"],
            pad_k_multiple=80,
        )
    raise ValueError(f"Unsupported runtime packed format: {target_fmt!r}")


def _forward_double_sparse_graph_safe(mod: Any, x: Tensor) -> Tensor:
    """CUDA-Graph-safe forward for tritcore's DoubleSparseBitLinear (skips .item() sync)."""
    from tritcore.kernels.cuda_ptx import build_activation_block_mask_ptx, ds_bp2_gemv_ptx
    from tritcore.kernels.ref_ops import quant_act_int8_absmax, rmsnorm_ref
    from tritcore.kernels.triton_double_sparse import (
        build_activation_block_mask,
        triton_double_sparse,
    )

    out_dtype = x.dtype if x.is_floating_point() else torch.float32
    act = relu_squared(x) if mod.apply_relu2 else x
    if mod.subln:
        act = rmsnorm_ref(act, mod.subln_weight, eps=mod.eps)

    x_int8, scale_x = quant_act_int8_absmax(act, eps=1e-5)
    batch_size = x_int8.reshape(-1, mod.in_features).shape[0]
    chosen = mod._resolve_backend(x_int8, batch_size)
    mod.last_backend = chosen

    if chosen == "cuda_ptx":
        block_mask = build_activation_block_mask_ptx(x_int8)
        return ds_bp2_gemv_ptx(
            x_int8,
            scale_x,
            mod.packed_weight,
            block_mask,
            bias=mod.bias,
            out_dtype=out_dtype,
        )

    block_mask = build_activation_block_mask(x_int8, block_k=mod.block_k)
    if chosen == "ref":
        from tritcore.format.bitpack import unpack_bp2
        from tritcore.kernels.ref_ops import double_sparse_ternary_ref

        w_q = unpack_bp2(mod.packed_weight).to(x_int8.device)
        lead_shape = x_int8.shape[:-1]
        b = x_int8.reshape(-1, mod.in_features).shape[0]
        y_unit = double_sparse_ternary_ref(
            x_int8.reshape(b, mod.in_features),
            w_q,
            mod.scales.to(x_int8.device),
            block_k=mod.block_k,
            group_size=mod.group_size,
            bias=None,
            out_dtype=torch.float32,
        )
        y = y_unit * scale_x.reshape(b, 1).float()
        if mod.bias is not None:
            y = y + mod.bias.to(x_int8.device).float().view(1, -1)
        return y.to(out_dtype).reshape(*lead_shape, mod.out_features)

    return triton_double_sparse(
        x_int8,
        scale_x,
        mod.packed_weight,
        block_mask,
        block_k=mod.block_k,
        bias=mod.bias,
        out_dtype=out_dtype,
    )


class KerbalBitLinear(nn.Module):
    """1.58-bit ternary linear layer backed by ``tritcore`` with pure-PyTorch fallback."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int | None = 128,
        subln: bool = False,
        eps: float = 1e-6,
        use_bitlinear: bool = True,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__()
        if group_size is not None and group_size <= 0:
            raise ValueError(f"group_size must be positive or None, got {group_size}")

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.subln = subln
        self.eps = eps
        self.use_bitlinear = use_bitlinear
        self.qat_enabled = qat_enabled
        self._packed_module: nn.Module | None = None

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float32)
        )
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

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        if self.subln_weight is not None:
            nn.init.ones_(self.subln_weight)

    def set_qat_enabled(self, enabled: bool) -> None:
        """Toggle ternary STE quantization during training (e.g., for QAT warmup)."""
        self.qat_enabled = bool(enabled)

    def get_ternary_weights(self) -> tuple[Tensor, Tensor]:
        """Quantize current FP32 master weights to ternary ``int8`` and ``float32`` scales."""
        if _tc_quantize_weights_absmean is not None:
            return _tc_quantize_weights_absmean(self.weight, group_size=self.group_size)
        return _quantize_weights_absmean_fallback(self.weight, group_size=self.group_size)

    def forward(self, x: Tensor) -> Tensor:
        if self._packed_module is not None:
            if (
                _tc_double_sparse_cls is not None
                and isinstance(self._packed_module, _tc_double_sparse_cls)
                and x.is_cuda
                and torch.cuda.is_current_stream_capturing()
            ):
                return _forward_double_sparse_graph_safe(self._packed_module, x)
            return self._packed_module(x)

        if not self.use_bitlinear or not self.qat_enabled:
            y = _rmsnorm_fallback(x, self.subln_weight, eps=self.eps) if self.subln else x
            return F.linear(y, self.weight.to(y.dtype), None if self.bias is None else self.bias.to(y.dtype))

        if self.weight.dtype != torch.float32:
            raise RuntimeError(
                f"KerbalBitLinear master weights must remain float32 during QAT "
                f"(got {self.weight.dtype})"
            )

        if HAS_TRITCORE and _tc_bitlinear_ste_ref is not None and not torch.compiler.is_compiling():
            use_triton = (
                _tc_fused_bitlinear_qat is not None
                and _tc_has_triton is not None
                and x.is_cuda
                and bool(_tc_has_triton())
            )
            if use_triton:
                return _tc_fused_bitlinear_qat(
                    x,
                    self.weight,
                    subln_weight=self.subln_weight,
                    bias=self.bias,
                    subln=self.subln,
                    group_size=self.group_size,
                    eps=self.eps,
                )
            return _tc_bitlinear_ste_ref(
                x,
                self.weight,
                subln_weight=self.subln_weight,
                bias=self.bias,
                subln=self.subln,
                group_size=self.group_size,
                eps=self.eps,
            )

        return _bitlinear_ste_fallback(
            x,
            self.weight,
            subln_weight=self.subln_weight,
            bias=self.bias,
            subln=self.subln,
            group_size=self.group_size,
            eps=self.eps,
        )

    def export_packed(self, fmt: str = "T5_160") -> dict[str, Any]:
        """Export this layer in packed ternary format (or dense fallback if non-BitLinear)."""
        if fmt not in ("T5_160", "BP2_200"):
            raise ValueError(f"Unsupported pack format: {fmt!r}")
        if not self.use_bitlinear:
            return {
                "dense": True,
                "weight": self.weight.detach().cpu().clone(),
                "bias": None if self.bias is None else self.bias.detach().cpu().clone(),
                "subln": self.subln,
                "subln_weight": (
                    None if self.subln_weight is None else self.subln_weight.detach().cpu().clone()
                ),
                "eps": self.eps,
            }

        w_q, scales = self.get_ternary_weights()
        packed_obj: Any
        if fmt == "T5_160":
            if _tc_pack_t5 is not None:
                packed_obj = _tc_pack_t5(
                    w_q, scales=scales, group_size=self.group_size, pad_k_multiple=80
                )
            else:
                packed_dict = _pack_t5_fallback(
                    w_q, scales=scales, group_size=self.group_size, pad_k_multiple=80
                )
                packed_obj = self._wrap_fallback_packed(packed_dict)
        else:
            if _tc_pack_bp2 is not None:
                packed_obj = _tc_pack_bp2(
                    w_q,
                    scales=scales,
                    group_size=self.group_size,
                    tile_m=128,
                    tile_k=64,
                    swizzle=True,
                )
            else:
                packed_dict = _pack_bp2_fallback(
                    w_q,
                    scales=scales,
                    group_size=self.group_size,
                    tile_m=128,
                    tile_k=64,
                    swizzle=True,
                )
                packed_obj = self._wrap_fallback_packed(packed_dict)

        return {
            "dense": False,
            "packed": packed_obj,
            "subln": self.subln,
            "subln_weight": (
                None if self.subln_weight is None else self.subln_weight.detach().cpu().clone()
            ),
            "bias": None if self.bias is None else self.bias.detach().cpu().clone(),
            "eps": self.eps,
        }

    @staticmethod
    def _wrap_fallback_packed(packed_dict: dict[str, Any]) -> Any:
        try:
            from kerbal.infer.exporter import StandalonePackedTernaryTensor

            return StandalonePackedTernaryTensor(
                fmt=packed_dict["fmt"],
                orig_shape=tuple(packed_dict["orig_shape"]),
                padded_shape=tuple(packed_dict["padded_shape"]),
                group_size=packed_dict["group_size"],
                scales=packed_dict["scales"],
                tile_m=int(packed_dict.get("tile_m", 0)),
                tile_k=int(packed_dict.get("tile_k", 0)),
                data=packed_dict.get("data"),
                pos_plane=packed_dict.get("pos_plane"),
                neg_plane=packed_dict.get("neg_plane"),
            )
        except ImportError:
            return packed_dict

    def load_packed_state(
        self,
        entry: dict[str, Any],
        runtime_format: str = "BP2_200",
        double_sparse: bool = False,
        block_k: int = 64,
    ) -> None:
        """Install a packed inference module (transcoding formats when requested)."""
        if entry.get("dense", False):
            with torch.no_grad():
                self.weight.copy_(entry["weight"].to(self.weight.device, self.weight.dtype))
                if self.bias is not None and entry.get("bias") is not None:
                    self.bias.copy_(entry["bias"].to(self.bias.device, self.bias.dtype))
                if self.subln_weight is not None and entry.get("subln_weight") is not None:
                    self.subln_weight.copy_(
                        entry["subln_weight"].to(self.subln_weight.device, self.subln_weight.dtype)
                    )
            self._packed_module = None
            self.use_bitlinear = False
            return

        packed_dict = _transcode_packed(_to_packed_dict(entry["packed"]), runtime_format)
        subln = bool(entry.get("subln", self.subln))
        subln_weight = entry.get("subln_weight")
        bias = entry.get("bias")
        eps = float(entry.get("eps", self.eps))

        device = self.weight.device
        if subln_weight is not None:
            subln_weight = subln_weight.to(device)
        if bias is not None:
            bias = bias.to(device)

        if HAS_TRITCORE and _tc_packed_tensor_cls is not None:
            tc_packed = _dict_to_tritcore_packed(packed_dict).to(device)
            if double_sparse and runtime_format == "BP2_200" and _tc_double_sparse_cls is not None:
                self._packed_module = _tc_double_sparse_cls(
                    tc_packed,
                    apply_relu2=False,
                    block_k=block_k,
                    backend="auto",
                    subln=subln,
                    subln_weight=subln_weight,
                    bias=bias,
                    eps=eps,
                )
                return
            if _tc_packed_linear_cls is not None:
                self._packed_module = _tc_packed_linear_cls(
                    tc_packed,
                    backend="auto",
                    subln=subln,
                    subln_weight=subln_weight,
                    bias=bias,
                    eps=eps,
                )
                return

        self._packed_module = _FallbackPackedLinear(
            {
                **packed_dict,
                "scales": packed_dict["scales"].to(device),
                "data": None if packed_dict.get("data") is None else packed_dict["data"].to(device),
                "pos_plane": (
                    None
                    if packed_dict.get("pos_plane") is None
                    else packed_dict["pos_plane"].to(device)
                ),
                "neg_plane": (
                    None
                    if packed_dict.get("neg_plane") is None
                    else packed_dict["neg_plane"].to(device)
                ),
            },
            subln=subln,
            subln_weight=subln_weight,
            bias=bias,
            eps=eps,
            double_sparse=(double_sparse and runtime_format == "BP2_200"),
            block_k=block_k,
        )

    def extra_repr(self) -> str:
        packed_fmt = None if self._packed_module is None else getattr(self._packed_module, "fmt", "BP2_200")
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, subln={self.subln}, "
            f"use_bitlinear={self.use_bitlinear}, packed={packed_fmt!r}"
        )


class ReLU2BitFFN(nn.Module):
    """Double-Sparse gated ``ReLU^2`` BitLinear FFN with SubLN stabilization."""

    def __init__(
        self,
        d_model: int,
        ffn_hidden: int,
        *,
        group_size: int | None = 128,
        rms_norm_eps: float = 1e-6,
        use_bitlinear: bool = True,
        block_k: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.ffn_hidden = ffn_hidden
        self.block_k = block_k

        self.gate_proj = KerbalBitLinear(
            d_model,
            ffn_hidden,
            bias=False,
            group_size=group_size,
            subln=False,
            eps=rms_norm_eps,
            use_bitlinear=use_bitlinear,
        )
        self.up_proj = KerbalBitLinear(
            d_model,
            ffn_hidden,
            bias=False,
            group_size=group_size,
            subln=False,
            eps=rms_norm_eps,
            use_bitlinear=use_bitlinear,
        )
        self.sub_ln = SubLN(ffn_hidden, eps=rms_norm_eps)
        self.down_proj = KerbalBitLinear(
            ffn_hidden,
            d_model,
            bias=False,
            group_size=group_size,
            subln=False,
            eps=rms_norm_eps,
            use_bitlinear=use_bitlinear,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(output, aux_l1_loss, activation_sparsity)``."""
        gate = relu_squared(self.gate_proj(x))
        hidden = gate * self.up_proj(x)
        aux_l1_loss = hidden.abs().mean()
        activation_sparsity = (hidden == 0).float().mean().detach()
        normed = self.sub_ln(hidden)
        out = self.down_proj(normed)
        return out, aux_l1_loss, activation_sparsity

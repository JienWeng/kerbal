"""Gated DeltaNet linear-time recurrent mixer with exact chunked WY parity."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kerbal.config import ModelConfig
from kerbal.model.norms import SubLN
from kerbal.model.sparse_ffn import KerbalBitLinear
from kerbal.model.state import HybridCache

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _deltanet_chunk_scan_fwd_kernel(
        w_ptr,
        u0_ptr,
        q_scaled_ptr,
        m_ptr,
        g_end_ptr,
        k_decay_ptr,
        h_init_ptr,
        o_ptr,
        u_ptr,
        h_states_ptr,
        h_final_ptr,
        N_CHUNKS,
        C,
        D,
        stride_w_bh,
        stride_w_n,
        stride_w_c,
        stride_w_d,
        stride_u0_bh,
        stride_u0_n,
        stride_u0_c,
        stride_u0_d,
        stride_q_bh,
        stride_q_n,
        stride_q_c,
        stride_q_d,
        stride_m_bh,
        stride_m_n,
        stride_m_c1,
        stride_m_c2,
        stride_g_bh,
        stride_g_n,
        stride_k_bh,
        stride_k_n,
        stride_k_c,
        stride_k_d,
        stride_hi_bh,
        stride_hi_d1,
        stride_hi_d2,
        stride_o_bh,
        stride_o_n,
        stride_o_c,
        stride_o_d,
        stride_u_bh,
        stride_u_n,
        stride_u_c,
        stride_u_d,
        stride_hs_bh,
        stride_hs_n,
        stride_hs_d1,
        stride_hs_d2,
        stride_hf_bh,
        stride_hf_d1,
        stride_hf_d2,
        USE_IEEE_FP32: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, BLOCK_D)
        mask_c = offs_c < C
        mask_d = offs_d < D
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]
        mask_dd = mask_d[:, None] & mask_d[None, :]

        # Load initial state h_cur: [BLOCK_D, BLOCK_D]
        hi_ptrs = (
            h_init_ptr
            + bh * stride_hi_bh
            + offs_d[:, None] * stride_hi_d1
            + offs_d[None, :] * stride_hi_d2
        )
        h_cur = tl.load(hi_ptrs, mask=mask_dd, other=0.0).to(tl.float32)

        for idx in range(N_CHUNKS):
            # Save h_cur before updating (needed for backward)
            hs_ptrs = (
                h_states_ptr
                + bh * stride_hs_bh
                + idx * stride_hs_n
                + offs_d[:, None] * stride_hs_d1
                + offs_d[None, :] * stride_hs_d2
            )
            tl.store(hs_ptrs, h_cur, mask=mask_dd)

            # Load w_c, u0_c -> compute u_c
            w_ptrs = (
                w_ptr
                + bh * stride_w_bh
                + idx * stride_w_n
                + offs_c[:, None] * stride_w_c
                + offs_d[None, :] * stride_w_d
            )
            u0_ptrs = (
                u0_ptr
                + bh * stride_u0_bh
                + idx * stride_u0_n
                + offs_c[:, None] * stride_u0_c
                + offs_d[None, :] * stride_u0_d
            )
            w_c = tl.load(w_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            u0_c = tl.load(u0_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            if USE_IEEE_FP32:
                u_c = u0_c - tl.dot(w_c, h_cur, input_precision="ieee")
            else:
                u_c = u0_c - tl.dot(w_c, h_cur)
            u_c = tl.where(mask_cd, u_c, 0.0)

            u_ptrs = (
                u_ptr
                + bh * stride_u_bh
                + idx * stride_u_n
                + offs_c[:, None] * stride_u_c
                + offs_d[None, :] * stride_u_d
            )
            tl.store(u_ptrs, u_c, mask=mask_cd)

            # Load q_c, m_c -> compute o_c
            q_ptrs = (
                q_scaled_ptr
                + bh * stride_q_bh
                + idx * stride_q_n
                + offs_c[:, None] * stride_q_c
                + offs_d[None, :] * stride_q_d
            )
            m_ptrs = (
                m_ptr
                + bh * stride_m_bh
                + idx * stride_m_n
                + offs_c[:, None] * stride_m_c1
                + offs_c[None, :] * stride_m_c2
            )
            q_c = tl.load(q_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            m_c = tl.load(m_ptrs, mask=mask_cc, other=0.0).to(tl.float32)
            if USE_IEEE_FP32:
                o_c = tl.dot(q_c, h_cur, input_precision="ieee") + tl.dot(
                    m_c, u_c, input_precision="ieee"
                )
            else:
                o_c = tl.dot(q_c, h_cur) + tl.dot(m_c, u_c)

            o_ptrs = (
                o_ptr
                + bh * stride_o_bh
                + idx * stride_o_n
                + offs_c[:, None] * stride_o_c
                + offs_d[None, :] * stride_o_d
            )
            tl.store(o_ptrs, o_c, mask=mask_cd)

            # Load k_c, g_end -> update h_cur
            k_ptrs = (
                k_decay_ptr
                + bh * stride_k_bh
                + idx * stride_k_n
                + offs_c[:, None] * stride_k_c
                + offs_d[None, :] * stride_k_d
            )
            k_c = tl.load(k_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            g_end = tl.load(g_end_ptr + bh * stride_g_bh + idx * stride_g_n).to(tl.float32)
            if USE_IEEE_FP32:
                h_cur = g_end * h_cur + tl.dot(tl.trans(k_c), u_c, input_precision="ieee")
            else:
                h_cur = g_end * h_cur + tl.dot(tl.trans(k_c), u_c)
            h_cur = tl.where(mask_dd, h_cur, 0.0)

        hf_ptrs = (
            h_final_ptr
            + bh * stride_hf_bh
            + offs_d[:, None] * stride_hf_d1
            + offs_d[None, :] * stride_hf_d2
        )
        tl.store(hf_ptrs, h_cur, mask=mask_dd)

    @triton.jit
    def _deltanet_chunk_scan_bwd_kernel(
        w_ptr,
        q_scaled_ptr,
        m_ptr,
        g_end_ptr,
        k_decay_ptr,
        grad_o_ptr,
        grad_hf_ptr,
        du_ptr,
        dh_all_ptr,
        dh_init_ptr,
        N_CHUNKS,
        C,
        D,
        stride_w_bh,
        stride_w_n,
        stride_w_c,
        stride_w_d,
        stride_q_bh,
        stride_q_n,
        stride_q_c,
        stride_q_d,
        stride_m_bh,
        stride_m_n,
        stride_m_c1,
        stride_m_c2,
        stride_g_bh,
        stride_g_n,
        stride_k_bh,
        stride_k_n,
        stride_k_c,
        stride_k_d,
        stride_go_bh,
        stride_go_n,
        stride_go_c,
        stride_go_d,
        stride_ghf_bh,
        stride_ghf_d1,
        stride_ghf_d2,
        stride_du_bh,
        stride_du_n,
        stride_du_c,
        stride_du_d,
        stride_dha_bh,
        stride_dha_n,
        stride_dha_d1,
        stride_dha_d2,
        stride_dhi_bh,
        stride_dhi_d1,
        stride_dhi_d2,
        USE_IEEE_FP32: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        offs_d = tl.arange(0, BLOCK_D)
        mask_c = offs_c < C
        mask_d = offs_d < D
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]
        mask_dd = mask_d[:, None] & mask_d[None, :]

        ghf_ptrs = (
            grad_hf_ptr
            + bh * stride_ghf_bh
            + offs_d[:, None] * stride_ghf_d1
            + offs_d[None, :] * stride_ghf_d2
        )
        dh = tl.load(ghf_ptrs, mask=mask_dd, other=0.0).to(tl.float32)

        for rev in range(N_CHUNKS):
            idx = N_CHUNKS - 1 - rev

            # Store incoming dh for chunk idx (used outside kernel for dk_d and dg_end)
            dha_ptrs = (
                dh_all_ptr
                + bh * stride_dha_bh
                + idx * stride_dha_n
                + offs_d[:, None] * stride_dha_d1
                + offs_d[None, :] * stride_dha_d2
            )
            tl.store(dha_ptrs, dh, mask=mask_dd)

            go_ptrs = (
                grad_o_ptr
                + bh * stride_go_bh
                + idx * stride_go_n
                + offs_c[:, None] * stride_go_c
                + offs_d[None, :] * stride_go_d
            )
            m_ptrs = (
                m_ptr
                + bh * stride_m_bh
                + idx * stride_m_n
                + offs_c[:, None] * stride_m_c1
                + offs_c[None, :] * stride_m_c2
            )
            k_ptrs = (
                k_decay_ptr
                + bh * stride_k_bh
                + idx * stride_k_n
                + offs_c[:, None] * stride_k_c
                + offs_d[None, :] * stride_k_d
            )
            do_c = tl.load(go_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            m_c = tl.load(m_ptrs, mask=mask_cc, other=0.0).to(tl.float32)
            k_c = tl.load(k_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            if USE_IEEE_FP32:
                du_c = tl.dot(tl.trans(m_c), do_c, input_precision="ieee") + tl.dot(
                    k_c, dh, input_precision="ieee"
                )
            else:
                du_c = tl.dot(tl.trans(m_c), do_c) + tl.dot(k_c, dh)
            du_c = tl.where(mask_cd, du_c, 0.0)

            du_ptrs = (
                du_ptr
                + bh * stride_du_bh
                + idx * stride_du_n
                + offs_c[:, None] * stride_du_c
                + offs_d[None, :] * stride_du_d
            )
            tl.store(du_ptrs, du_c, mask=mask_cd)

            q_ptrs = (
                q_scaled_ptr
                + bh * stride_q_bh
                + idx * stride_q_n
                + offs_c[:, None] * stride_q_c
                + offs_d[None, :] * stride_q_d
            )
            w_ptrs = (
                w_ptr
                + bh * stride_w_bh
                + idx * stride_w_n
                + offs_c[:, None] * stride_w_c
                + offs_d[None, :] * stride_w_d
            )
            q_c = tl.load(q_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            w_c = tl.load(w_ptrs, mask=mask_cd, other=0.0).to(tl.float32)
            g_end = tl.load(g_end_ptr + bh * stride_g_bh + idx * stride_g_n).to(tl.float32)
            if USE_IEEE_FP32:
                dh = (
                    g_end * dh
                    + tl.dot(tl.trans(q_c), do_c, input_precision="ieee")
                    - tl.dot(tl.trans(w_c), du_c, input_precision="ieee")
                )
            else:
                dh = g_end * dh + tl.dot(tl.trans(q_c), do_c) - tl.dot(tl.trans(w_c), du_c)
            dh = tl.where(mask_dd, dh, 0.0)

        dhi_ptrs = (
            dh_init_ptr
            + bh * stride_dhi_bh
            + offs_d[:, None] * stride_dhi_d1
            + offs_d[None, :] * stride_dhi_d2
        )
        tl.store(dhi_ptrs, dh, mask=mask_dd)


def _deltanet_chunk_scan_triton_fwd(
    w_all: Tensor,
    u0_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    h_init: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, h, n_chunks, c, d = w_all.shape
    bh = b * h
    w_4 = w_all.contiguous().view(bh, n_chunks, c, d)
    u0_4 = u0_all.contiguous().view(bh, n_chunks, c, d)
    q_4 = q_scaled.contiguous().view(bh, n_chunks, c, d)
    m_4 = m_all.contiguous().view(bh, n_chunks, c, c)
    g_2 = exp_gamma_end.contiguous().view(bh, n_chunks)
    k_4 = k_decay_all.contiguous().view(bh, n_chunks, c, d)
    hi_3 = h_init.contiguous().view(bh, d, d)

    o_4 = torch.empty((bh, n_chunks, c, d), dtype=torch.float32, device=w_all.device)
    u_4 = torch.empty((bh, n_chunks, c, d), dtype=torch.float32, device=w_all.device)
    hs_4 = torch.empty((bh, n_chunks, d, d), dtype=torch.float32, device=w_all.device)
    hf_3 = torch.empty((bh, d, d), dtype=torch.float32, device=w_all.device)

    block_c = triton.next_power_of_2(max(c, 16))
    block_d = triton.next_power_of_2(max(d, 16))
    num_warps = 4 if max(block_c, block_d) <= 64 else 8

    _deltanet_chunk_scan_fwd_kernel[(bh,)](
        w_4,
        u0_4,
        q_4,
        m_4,
        g_2,
        k_4,
        hi_3,
        o_4,
        u_4,
        hs_4,
        hf_3,
        n_chunks,
        c,
        d,
        w_4.stride(0),
        w_4.stride(1),
        w_4.stride(2),
        w_4.stride(3),
        u0_4.stride(0),
        u0_4.stride(1),
        u0_4.stride(2),
        u0_4.stride(3),
        q_4.stride(0),
        q_4.stride(1),
        q_4.stride(2),
        q_4.stride(3),
        m_4.stride(0),
        m_4.stride(1),
        m_4.stride(2),
        m_4.stride(3),
        g_2.stride(0),
        g_2.stride(1),
        k_4.stride(0),
        k_4.stride(1),
        k_4.stride(2),
        k_4.stride(3),
        hi_3.stride(0),
        hi_3.stride(1),
        hi_3.stride(2),
        o_4.stride(0),
        o_4.stride(1),
        o_4.stride(2),
        o_4.stride(3),
        u_4.stride(0),
        u_4.stride(1),
        u_4.stride(2),
        u_4.stride(3),
        hs_4.stride(0),
        hs_4.stride(1),
        hs_4.stride(2),
        hs_4.stride(3),
        hf_3.stride(0),
        hf_3.stride(1),
        hf_3.stride(2),
        USE_IEEE_FP32=use_ieee_fp32,
        BLOCK_C=block_c,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=1,
    )
    return (
        o_4.view(b, h, n_chunks, c, d),
        hf_3.view(b, h, d, d),
        u_4.view(b, h, n_chunks, c, d),
        hs_4.view(b, h, n_chunks, d, d),
    )


def _deltanet_chunk_scan_triton_bwd(
    w_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    u_all: Tensor,
    h_states: Tensor,
    grad_o: Tensor,
    grad_h_final: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, h, n_chunks, c, d = w_all.shape
    bh = b * h
    w_4 = w_all.contiguous().view(bh, n_chunks, c, d)
    q_4 = q_scaled.contiguous().view(bh, n_chunks, c, d)
    m_4 = m_all.contiguous().view(bh, n_chunks, c, c)
    g_2 = exp_gamma_end.contiguous().view(bh, n_chunks)
    k_4 = k_decay_all.contiguous().view(bh, n_chunks, c, d)
    go_4 = grad_o.contiguous().view(bh, n_chunks, c, d)
    ghf_3 = grad_h_final.contiguous().view(bh, d, d)

    du_4 = torch.empty((bh, n_chunks, c, d), dtype=torch.float32, device=w_all.device)
    dha_4 = torch.empty((bh, n_chunks, d, d), dtype=torch.float32, device=w_all.device)
    dhi_3 = torch.empty((bh, d, d), dtype=torch.float32, device=w_all.device)

    block_c = triton.next_power_of_2(max(c, 16))
    block_d = triton.next_power_of_2(max(d, 16))
    num_warps = 4 if max(block_c, block_d) <= 64 else 8

    _deltanet_chunk_scan_bwd_kernel[(bh,)](
        w_4,
        q_4,
        m_4,
        g_2,
        k_4,
        go_4,
        ghf_3,
        du_4,
        dha_4,
        dhi_3,
        n_chunks,
        c,
        d,
        w_4.stride(0),
        w_4.stride(1),
        w_4.stride(2),
        w_4.stride(3),
        q_4.stride(0),
        q_4.stride(1),
        q_4.stride(2),
        q_4.stride(3),
        m_4.stride(0),
        m_4.stride(1),
        m_4.stride(2),
        m_4.stride(3),
        g_2.stride(0),
        g_2.stride(1),
        k_4.stride(0),
        k_4.stride(1),
        k_4.stride(2),
        k_4.stride(3),
        go_4.stride(0),
        go_4.stride(1),
        go_4.stride(2),
        go_4.stride(3),
        ghf_3.stride(0),
        ghf_3.stride(1),
        ghf_3.stride(2),
        du_4.stride(0),
        du_4.stride(1),
        du_4.stride(2),
        du_4.stride(3),
        dha_4.stride(0),
        dha_4.stride(1),
        dha_4.stride(2),
        dha_4.stride(3),
        dhi_3.stride(0),
        dhi_3.stride(1),
        dhi_3.stride(2),
        USE_IEEE_FP32=use_ieee_fp32,
        BLOCK_C=block_c,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=1,
    )

    du_all = du_4.view(b, h, n_chunks, c, d)
    dh_all = dha_4.view(b, h, n_chunks, d, d)
    dh_init = dhi_3.view(b, h, d, d)

    h_states_t = h_states.transpose(-1, -2)
    dw = (-torch.matmul(du_all, h_states_t)).contiguous()
    du0 = du_all.contiguous()
    dq_scaled = torch.matmul(grad_o, h_states_t).contiguous()
    dm = torch.matmul(grad_o, u_all.transpose(-1, -2)).contiguous()
    dg_end = (dh_all * h_states).sum(dim=(-1, -2)).unsqueeze(-1).contiguous()
    dk_decay = torch.matmul(u_all, dh_all.transpose(-1, -2)).contiguous()
    return dw, du0, dq_scaled, dm, dg_end, dk_decay, dh_init.contiguous()


@torch.library.custom_op("kerbal::deltanet_chunk_scan", mutates_args=())
def _deltanet_chunk_scan_op(
    w_all: Tensor,
    u0_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    h_init: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _deltanet_chunk_scan_triton_fwd(
        w_all,
        u0_all,
        q_scaled,
        m_all,
        exp_gamma_end,
        k_decay_all,
        h_init,
        use_ieee_fp32,
    )


@_deltanet_chunk_scan_op.register_fake
def _deltanet_chunk_scan_fake(
    w_all: Tensor,
    u0_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    h_init: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del u0_all, q_scaled, m_all, exp_gamma_end, k_decay_all, use_ieee_fp32
    b, h, n_chunks, c, d = w_all.shape
    return (
        w_all.new_empty((b, h, n_chunks, c, d)),
        h_init.new_empty((b, h, d, d)),
        w_all.new_empty((b, h, n_chunks, c, d)),
        h_init.new_empty((b, h, n_chunks, d, d)),
    )


def _deltanet_chunk_scan_setup_ctx(ctx: object, inputs: tuple, output: tuple) -> None:
    w_all, _u0_all, q_scaled, m_all, exp_gamma_end, k_decay_all, _h_init, use_ieee_fp32 = inputs
    _o_all, _h_final, u_all, h_states = output
    ctx.save_for_backward(w_all, q_scaled, m_all, exp_gamma_end, k_decay_all, u_all, h_states)  # type: ignore[attr-defined]
    ctx.use_ieee_fp32 = use_ieee_fp32  # type: ignore[attr-defined]


@torch.library.custom_op("kerbal::deltanet_chunk_scan_bwd", mutates_args=())
def _deltanet_chunk_scan_bwd_op(
    w_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    u_all: Tensor,
    h_states: Tensor,
    grad_o: Tensor,
    grad_h_final: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _deltanet_chunk_scan_triton_bwd(
        w_all,
        q_scaled,
        m_all,
        exp_gamma_end,
        k_decay_all,
        u_all,
        h_states,
        grad_o,
        grad_h_final,
        use_ieee_fp32,
    )


@_deltanet_chunk_scan_bwd_op.register_fake
def _deltanet_chunk_scan_bwd_fake(
    w_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    u_all: Tensor,
    h_states: Tensor,
    grad_o: Tensor,
    grad_h_final: Tensor,
    use_ieee_fp32: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    del u_all, h_states, grad_o, use_ieee_fp32
    return (
        w_all.new_empty(w_all.shape),
        w_all.new_empty(w_all.shape),
        q_scaled.new_empty(q_scaled.shape),
        m_all.new_empty(m_all.shape),
        exp_gamma_end.new_empty(exp_gamma_end.shape),
        k_decay_all.new_empty(k_decay_all.shape),
        grad_h_final.new_empty(grad_h_final.shape),
    )


def _deltanet_chunk_scan_autograd_bwd(
    ctx: object,
    grad_o: Tensor,
    grad_h_final: Tensor,
    _grad_u: Tensor,
    _grad_hs: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, None]:
    w_all, q_scaled, m_all, exp_gamma_end, k_decay_all, u_all, h_states = ctx.saved_tensors  # type: ignore[attr-defined]
    use_ieee_fp32: bool = ctx.use_ieee_fp32  # type: ignore[attr-defined]
    dw, du0, dq_scaled, dm, dg_end, dk_decay, dh_init = _deltanet_chunk_scan_bwd_op(
        w_all,
        q_scaled,
        m_all,
        exp_gamma_end,
        k_decay_all,
        u_all,
        h_states,
        grad_o,
        grad_h_final,
        use_ieee_fp32,
    )
    return dw, du0, dq_scaled, dm, dg_end, dk_decay, dh_init, None


_deltanet_chunk_scan_op.register_autograd(
    _deltanet_chunk_scan_autograd_bwd,
    setup_context=_deltanet_chunk_scan_setup_ctx,
)


def _deltanet_chunk_scan_pytorch(
    w_all: Tensor,
    u0_all: Tensor,
    q_scaled: Tensor,
    m_all: Tensor,
    exp_gamma_end: Tensor,
    k_decay_all: Tensor,
    h_init: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch vectorized inter-chunk scan (CPU / XLA TPU / fallback)."""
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


class GatedDeltaNet(nn.Module):
    """Gated Delta Rule sequence mixer with O(1) recurrent state.

    State update per head (``S_t`` of shape ``[B, H, head_dim, head_dim]``):
        ``S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} @ k_t) @ k_t^T``
        ``o_t = S_t @ q_t``

    Provides both:
    - ``forward_chunked``: exact batched WY intra/inter-chunk parallel forward
      (uses a fused Triton inter-chunk scan on CUDA and a static-shape pure-PyTorch
      path on CPU/XLA TPU).
    - ``forward_recurrent`` / ``step``: exact O(1) per-token recurrent update
      matching ``forward_chunked`` within FP32 numerical precision (< 1e-5).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.chunk_size = config.deltanet_chunk_size
        self.use_triton_hook = _HAS_TRITON

        self.q_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.k_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.v_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.g_proj = KerbalBitLinear(
            config.d_model,
            config.d_model,
            bias=False,
            group_size=config.bitlinear_group_size,
            subln=False,
            eps=config.rms_norm_eps,
            use_bitlinear=config.use_bitlinear,
        )
        self.alpha_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
        self.beta_proj = nn.Linear(config.d_model, config.n_heads, bias=True)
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

        # Gentle initial retention (alpha ~ 0.88) and midpoint update rate (beta = 0.5).
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)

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

    def forward_chunked(
        self,
        x: Tensor,
        state: Tensor | None = None,
        chunk_size: int | None = None,
        doc_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact chunked WY parallel forward pass.

        Args:
            x: Input tensor ``[B, T, D]``.
            state: Optional initial state ``S_0`` of shape ``[B, H, head_dim, head_dim]``.
            chunk_size: Override chunk length (defaults to ``self.chunk_size``).
            doc_ids: Optional per-token document IDs ``[B, T]``. Whenever
                ``doc_ids[:, t] != doc_ids[:, t - 1]``, recurrent state is reset
                to zero so tokens in a new document never see state or intra-chunk
                contributions from any earlier document.

        Returns:
            Tuple ``(output, final_state)``.
        """
        b, t, _ = x.shape
        if doc_ids is not None and tuple(doc_ids.shape) != (b, t):
            raise ValueError(
                f"Expected doc_ids of shape {(b, t)}, got {tuple(doc_ids.shape)}"
            )
        c = min(self.chunk_size if chunk_size is None else int(chunk_size), t)
        q, k, v, g, log_alpha, beta = self._project(x)
        state_dtype = x.dtype if state is None else state.dtype

        if state is None:
            h_cur = torch.zeros(
                (b, self.n_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            # S has shape [B, H, Dv, Dk]; H = S^T has shape [B, H, Dk, Dv].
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
            # Masked before exp() so upper-triangular positive differences never overflow.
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

            # Per-document intra-chunk cumsum: zero contribution from earlier documents.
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

        use_triton_scan = (
            self.use_triton_hook
            and _HAS_TRITON
            and x.is_cuda
            and c <= 64
            and self.head_dim <= 64
        )
        if use_triton_scan:
            use_ieee_fp32 = x.dtype == torch.float32
            o_chunks, h_cur, _, _ = _deltanet_chunk_scan_op(
                w_all,
                u0_all,
                q_scaled,
                m_all,
                exp_gamma_end,
                k_decay_all,
                h_cur,
                use_ieee_fp32,
            )
        else:
            o_chunks, h_cur = _deltanet_chunk_scan_pytorch(
                w_all,
                u0_all,
                q_scaled,
                m_all,
                exp_gamma_end,
                k_decay_all,
                h_cur,
            )

        o_all = o_chunks.reshape(b, self.n_heads, n_chunks * c, self.head_dim)[:, :, :t, :]
        out = self._apply_output(o_all, g, x.dtype)
        final_state = h_cur.transpose(-1, -2).to(state_dtype).contiguous()
        return out, final_state

    def forward_recurrent(
        self,
        x: Tensor,
        state: Tensor | None = None,
        doc_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact step-by-step recurrent forward (used for parity checks and debugging)."""
        b, t, _ = x.shape
        if doc_ids is not None and tuple(doc_ids.shape) != (b, t):
            raise ValueError(
                f"Expected doc_ids of shape {(b, t)}, got {tuple(doc_ids.shape)}"
            )
        q, k, v, g, log_alpha, beta = self._project(x)
        alpha = torch.exp(log_alpha)
        state_dtype = x.dtype if state is None else state.dtype

        if state is None:
            s_cur = torch.zeros(
                (b, self.n_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            s_cur = state.float()

        outputs: list[Tensor] = []
        for idx in range(t):
            if doc_ids is not None and idx > 0:
                same_doc = (doc_ids[:, idx] == doc_ids[:, idx - 1]).view(b, 1, 1, 1)
                s_cur = torch.where(same_doc, s_cur, torch.zeros_like(s_cur))

            q_t = q[:, :, idx, :]
            k_t = k[:, :, idx, :]
            v_t = v[:, :, idx, :]
            a_t = alpha[:, :, idx].unsqueeze(-1).unsqueeze(-1)
            b_t = beta[:, :, idx].unsqueeze(-1)

            s_decayed = a_t * s_cur
            pred = torch.matmul(s_decayed, k_t.unsqueeze(-1)).squeeze(-1)
            delta = b_t * (v_t - pred)
            s_cur = s_decayed + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
            o_t = torch.matmul(s_cur, q_t.unsqueeze(-1)).squeeze(-1)
            outputs.append(o_t)

        o_all = torch.stack(outputs, dim=2)
        out = self._apply_output(o_all, g, x.dtype)
        return out, s_cur.to(state_dtype).contiguous()

    def step(self, x_t: Tensor, cache: HybridCache, layer_idx: int) -> Tensor:
        """Exact O(1) single-token decode step updating ``cache`` in-place (CUDA-Graph safe)."""
        squeezed = x_t.ndim == 2
        if squeezed:
            x_in = x_t.unsqueeze(1)
        else:
            x_in = x_t
        if x_in.shape[1] != 1:
            raise ValueError(f"GatedDeltaNet.step expects sequence length 1, got {x_in.shape[1]}")

        q, k, v, g, log_alpha, beta = self._project(x_in)
        q_t = q[:, :, 0, :]
        k_t = k[:, :, 0, :]
        v_t = v[:, :, 0, :]
        a_t = torch.exp(log_alpha[:, :, 0]).unsqueeze(-1).unsqueeze(-1)
        b_t = beta[:, :, 0].unsqueeze(-1)

        s_buf = cache.get_deltanet_state(layer_idx)
        s_decayed = a_t * s_buf.float()
        pred = torch.matmul(s_decayed, k_t.unsqueeze(-1)).squeeze(-1)
        delta = b_t * (v_t - pred)
        s_new = s_decayed + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        o_t = torch.matmul(s_new, q_t.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
        s_buf.copy_(s_new.detach().to(dtype=s_buf.dtype, device=s_buf.device))

        out = self._apply_output(o_t, g, x_in.dtype)
        return out.squeeze(1) if squeezed else out

    def forward(
        self,
        x: Tensor,
        cache: HybridCache | None = None,
        layer_idx: int | None = None,
        doc_ids: Tensor | None = None,
    ) -> Tensor:
        if cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when cache is provided")
            if x.shape[1] == 1:
                return self.step(x, cache, layer_idx)
            out, final_state = self.forward_chunked(
                x, state=cache.get_deltanet_state(layer_idx), doc_ids=doc_ids
            )
            cache.update_deltanet_state(layer_idx, final_state)
            return out
        out, _ = self.forward_chunked(x, state=None, doc_ids=doc_ids)
        return out

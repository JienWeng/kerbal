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
    import triton  # noqa: F401

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


class GatedDeltaNet(nn.Module):
    """Gated Delta Rule sequence mixer with O(1) recurrent state.

    State update per head (``S_t`` of shape ``[B, H, head_dim, head_dim]``):
        ``S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} @ k_t) @ k_t^T``
        ``o_t = S_t @ q_t``

    Provides both:
    - ``forward_chunked``: exact batched WY intra/inter-chunk parallel forward.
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
    ) -> tuple[Tensor, Tensor]:
        """Exact chunked WY parallel forward pass.

        Args:
            x: Input tensor ``[B, T, D]``.
            state: Optional initial state ``S_0`` of shape ``[B, H, head_dim, head_dim]``.
            chunk_size: Override chunk length (defaults to ``self.chunk_size``).

        Returns:
            Tuple ``(output, final_state)``.
        """
        b, t, _ = x.shape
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
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad), value=0.0)
            k = F.pad(k, (0, 0, 0, pad), value=0.0)
            v = F.pad(v, (0, 0, 0, pad), value=0.0)
            log_alpha = F.pad(log_alpha, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)

        n_chunks = (t + pad) // c
        q_c = q.view(b, self.n_heads, n_chunks, c, self.head_dim)
        k_c = k.view(b, self.n_heads, n_chunks, c, self.head_dim)
        v_c = v.view(b, self.n_heads, n_chunks, c, self.head_dim)
        la_c = log_alpha.view(b, self.n_heads, n_chunks, c)
        beta_c = beta.view(b, self.n_heads, n_chunks, c)

        gamma = la_c.cumsum(dim=-1)
        strict_tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=x.device), diagonal=-1)
        tril = torch.tril(torch.ones((c, c), dtype=torch.bool, device=x.device), diagonal=0)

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
        exp_gamma_end = torch.exp(gamma[..., -1:])
        k_decay_all = k_c * torch.exp(gamma[..., -1:] - gamma).unsqueeze(-1)

        out_chunks: list[Tensor] = []
        for idx in range(n_chunks):
            u_c = u0_all[:, :, idx] - torch.matmul(w_all[:, :, idx], h_cur)
            q_scaled = exp_gamma[:, :, idx].unsqueeze(-1) * q_c[:, :, idx]
            o_c = torch.matmul(q_scaled, h_cur) + torch.matmul(m_all[:, :, idx], u_c)
            out_chunks.append(o_c)
            h_cur = exp_gamma_end[:, :, idx].unsqueeze(-1) * h_cur + torch.matmul(
                k_decay_all[:, :, idx].transpose(-1, -2), u_c
            )

        o_all = torch.cat(out_chunks, dim=2)[:, :, :t, :]
        out = self._apply_output(o_all, g, x.dtype)
        final_state = h_cur.transpose(-1, -2).to(state_dtype).contiguous()
        return out, final_state

    def forward_recurrent(
        self,
        x: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact step-by-step recurrent forward (used for parity checks and debugging)."""
        b, t, _ = x.shape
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
    ) -> Tensor:
        if cache is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when cache is provided")
            if x.shape[1] == 1:
                return self.step(x, cache, layer_idx)
            out, final_state = self.forward_chunked(x, state=cache.get_deltanet_state(layer_idx))
            cache.update_deltanet_state(layer_idx, final_state)
            return out
        out, _ = self.forward_chunked(x, state=None)
        return out

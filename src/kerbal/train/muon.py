"""Muon + AdamW hybrid optimizer for Kerbal 1.58-bit QAT training.

Applies Muon (Nesterov momentum + 5-step quintic Newton-Schulz orthogonalization)
to 2D hidden ``BitLinear`` weight matrices and decoupled AdamW to embeddings,
``lm_head``, 1D norms/biases, and DeltaNet scalar/conv parameters.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim import _functional as opt_F

RMSScaleMode = Literal["aspect_ratio", "moonlight", "none"]

_ADAMW_ONLY_SUBSTRINGS = (
    "embed",
    "wte",
    "wpe",
    "lm_head",
    "norm",
    "subln",
    "conv",
    "dt_bias",
    "a_log",
    "bias",
)


def newton_schulz_5(
    G: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16: bool | None = None,
) -> Tensor:
    """Compute an approximately orthonormal matrix via 5-step quintic Newton-Schulz.

    Uses the Keller Jordan Muon quintic coefficients ``(3.4445, -4.7750, 2.0315)``.
    Safely handles rectangular matrices (transposing when ``rows > cols``) and
    returns zeros when given an all-zero matrix without host-device syncs.
    """
    if G.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(G.shape)}")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")

    run_bf16 = G.device.type in ("cuda", "xla") if use_bf16 is None else bool(use_bf16)
    compute_dtype = torch.bfloat16 if run_bf16 else torch.float32

    X = G.detach().to(dtype=compute_dtype)
    if X.numel() == 0:
        return torch.zeros_like(X)

    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T.contiguous()

    # Dividing by (norm + eps) preserves exact zeros for all-zero inputs without .item() sync.
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.contiguous()


def _newton_schulz_5_batched(
    G: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16: bool | None = None,
) -> Tensor:
    """Batched 5-step quintic Newton-Schulz for ``[N, R, C]`` matrices of identical shape."""
    run_bf16 = G.device.type in ("cuda", "xla") if use_bf16 is None else bool(use_bf16)
    compute_dtype = torch.bfloat16 if run_bf16 else torch.float32

    X = G.detach().to(dtype=compute_dtype)
    if X.numel() == 0:
        return torch.zeros_like(X)

    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-1, -2).contiguous()

    norms = X.flatten(1).norm(dim=-1).view(-1, 1, 1)
    X = X / (norms + eps)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(-1, -2)
    return X.contiguous()


def _is_excluded_name(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in _ADAMW_ONLY_SUBSTRINGS)


def _muon_scale_factor(shape: tuple[int, int], mode: RMSScaleMode) -> float:
    rows, cols = shape
    if mode == "aspect_ratio":
        return math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
    if mode == "moonlight":
        return 0.2 * math.sqrt(float(max(rows, cols)))
    if mode == "none":
        return 1.0
    raise ValueError(f"Unknown rms_scale mode: {mode!r}")


def partition_parameters(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-4,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_ns_bf16: bool | None = None,
    muon_weight_decay: float = 0.01,
    adamw_betas: tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
    adamw_weight_decay: float = 0.01,
    rms_scale: RMSScaleMode = "aspect_ratio",
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Partition model parameters into Muon (2D hidden BitLinear) and AdamW groups.

    Deduplicates tied weights by both Python object identity and ``data_ptr()``.
    """
    # Collect embedding parameter storage pointers (covers tied lm_head).
    embed_ptrs: set[int] = set()
    embed_ids: set[int] = set()
    for _mod_name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                embed_ids.add(id(p))
                embed_ptrs.add(p.data_ptr())

    # Build canonical name map while deduplicating tied weights.
    canonical_params: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    seen_ptrs: set[int] = set()
    param_to_name: dict[int, str] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        ptr = p.data_ptr()
        if pid in seen_ids or ptr in seen_ptrs:
            continue
        seen_ids.add(pid)
        seen_ptrs.add(ptr)
        canonical_params.append((name, p))
        param_to_name[pid] = name

    def _is_adamw_only(name: str, p: nn.Parameter) -> bool:
        if p.ndim != 2:
            return True
        if id(p) in embed_ids or p.data_ptr() in embed_ptrs:
            return True
        return _is_excluded_name(name)

    # Prefer explicit iter_bitlinear_modules() contract when available.
    bitlinear_ids: set[int] = set()
    has_bitlinear_contract = False
    iter_fn = getattr(model, "iter_bitlinear_modules", None)
    if callable(iter_fn):
        modules = list(iter_fn())
        if modules:
            has_bitlinear_contract = True
            for _mod_name, mod in modules:
                w = getattr(mod, "weight", None)
                if isinstance(w, nn.Parameter) and w.requires_grad and w.ndim == 2:
                    bitlinear_ids.add(id(w))

    muon_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_nodecay_params: list[nn.Parameter] = []

    muon_names: list[str] = []
    adamw_decay_names: list[str] = []
    adamw_nodecay_names: list[str] = []

    for name, p in canonical_params:
        excluded = _is_adamw_only(name, p)
        use_muon = (not excluded) and (
            (id(p) in bitlinear_ids) if has_bitlinear_contract else (p.ndim == 2)
        )
        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        elif p.ndim >= 2 and id(p) not in embed_ids and p.data_ptr() not in embed_ptrs and not _is_excluded_name(name) or p.ndim == 2 and "lm_head" in name.lower() and p.data_ptr() not in embed_ptrs:
            adamw_decay_params.append(p)
            adamw_decay_names.append(name)
        else:
            adamw_nodecay_params.append(p)
            adamw_nodecay_names.append(name)

    param_groups: list[dict[str, Any]] = []
    if muon_params:
        param_groups.append(
            {
                "params": muon_params,
                "optimizer_type": "muon",
                "group_name": "muon_2d",
                "lr": float(muon_lr),
                "initial_lr": float(muon_lr),
                "momentum": float(muon_momentum),
                "nesterov": bool(muon_nesterov),
                "ns_steps": int(muon_ns_steps),
                "ns_bf16": muon_ns_bf16,
                "weight_decay": float(muon_weight_decay),
                "rms_scale": rms_scale,
            }
        )
    if adamw_decay_params:
        param_groups.append(
            {
                "params": adamw_decay_params,
                "optimizer_type": "adamw",
                "group_name": "adamw_decay",
                "lr": float(adamw_lr),
                "initial_lr": float(adamw_lr),
                "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                "eps": float(adamw_eps),
                "weight_decay": float(adamw_weight_decay),
            }
        )
    if adamw_nodecay_params:
        param_groups.append(
            {
                "params": adamw_nodecay_params,
                "optimizer_type": "adamw",
                "group_name": "adamw_nodecay",
                "lr": float(adamw_lr),
                "initial_lr": float(adamw_lr),
                "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                "eps": float(adamw_eps),
                "weight_decay": 0.0,
            }
        )

    partition_names = {
        "muon": muon_names,
        "adamw_decay": adamw_decay_names,
        "adamw_nodecay": adamw_nodecay_names,
    }
    return param_groups, partition_names


class MuonAdamW(Optimizer):
    """Hybrid Muon + decoupled AdamW optimizer with exact checkpoint resume."""

    def __init__(
        self,
        params: nn.Module | Iterable[dict[str, Any]] | Iterable[nn.Parameter],
        *,
        muon_lr: float = 0.02,
        adamw_lr: float = 3e-4,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_ns_bf16: bool | None = None,
        muon_weight_decay: float = 0.01,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.01,
        rms_scale: RMSScaleMode = "aspect_ratio",
        fused_adamw: bool | None = None,
    ) -> None:
        self.partition_names: dict[str, list[str]] = {}
        self.fused_adamw = fused_adamw
        if isinstance(params, nn.Module):
            groups, names = partition_parameters(
                params,
                muon_lr=muon_lr,
                adamw_lr=adamw_lr,
                muon_momentum=muon_momentum,
                muon_nesterov=muon_nesterov,
                muon_ns_steps=muon_ns_steps,
                muon_ns_bf16=muon_ns_bf16,
                muon_weight_decay=muon_weight_decay,
                adamw_betas=adamw_betas,
                adamw_eps=adamw_eps,
                adamw_weight_decay=adamw_weight_decay,
                rms_scale=rms_scale,
            )
            self.partition_names = names
            param_groups: list[dict[str, Any]] = groups
        else:
            raw = list(params)
            if not raw:
                raise ValueError("MuonAdamW received an empty parameter list.")
            if isinstance(raw[0], Mapping):
                param_groups = [dict(g) for g in raw]  # type: ignore[arg-type]
            else:
                muon_ps = [p for p in raw if isinstance(p, nn.Parameter) and p.requires_grad and p.ndim == 2]
                adamw_ps = [p for p in raw if isinstance(p, nn.Parameter) and p.requires_grad and p.ndim != 2]
                param_groups = []
                if muon_ps:
                    param_groups.append(
                        {
                            "params": muon_ps,
                            "optimizer_type": "muon",
                            "group_name": "muon_2d",
                            "lr": float(muon_lr),
                            "initial_lr": float(muon_lr),
                            "momentum": float(muon_momentum),
                            "nesterov": bool(muon_nesterov),
                            "ns_steps": int(muon_ns_steps),
                            "ns_bf16": muon_ns_bf16,
                            "weight_decay": float(muon_weight_decay),
                            "rms_scale": rms_scale,
                        }
                    )
                if adamw_ps:
                    param_groups.append(
                        {
                            "params": adamw_ps,
                            "optimizer_type": "adamw",
                            "group_name": "adamw_nodecay",
                            "lr": float(adamw_lr),
                            "initial_lr": float(adamw_lr),
                            "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                            "eps": float(adamw_eps),
                            "weight_decay": 0.0,
                        }
                    )

        defaults: dict[str, Any] = {
            "optimizer_type": "adamw",
            "lr": float(adamw_lr),
            "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
            "eps": float(adamw_eps),
            "weight_decay": float(adamw_weight_decay),
            "momentum": float(muon_momentum),
            "nesterov": bool(muon_nesterov),
            "ns_steps": int(muon_ns_steps),
            "ns_bf16": muon_ns_bf16,
            "rms_scale": rms_scale,
        }
        super().__init__(param_groups, defaults)

        for group in self.param_groups:
            group.setdefault("initial_lr", float(group["lr"]))
            if group["optimizer_type"] not in ("muon", "adamw"):
                raise ValueError(f"Unsupported optimizer_type: {group['optimizer_type']!r}")

    @classmethod
    def from_model(cls, model: nn.Module, **kwargs: Any) -> MuonAdamW:
        """Construct ``MuonAdamW`` by automatically partitioning ``model`` parameters."""
        return cls(model, **kwargs)

    def set_lr_scale(self, scale: float) -> None:
        """Scale every parameter group's LR relative to its ``initial_lr``."""
        s = float(scale)
        for group in self.param_groups:
            group["lr"] = float(group["initial_lr"]) * s

    def _step_muon_group(self, group: dict[str, Any], lr: float, wd: float) -> None:
        momentum = float(group.get("momentum", 0.95))
        nesterov = bool(group.get("nesterov", True))
        ns_steps = int(group.get("ns_steps", 5))
        ns_bf16 = group.get("ns_bf16", None)
        rms_scale: RMSScaleMode = group.get("rms_scale", "aspect_ratio")

        # Bucket active 2D parameters by (shape, device, dtype) to batch Newton-Schulz matmuls.
        buckets: dict[tuple[tuple[int, int], torch.device, torch.dtype], list[tuple[nn.Parameter, Tensor]]] = defaultdict(list)
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients.")
            if p.ndim != 2:
                raise RuntimeError(
                    f"Muon group contains non-2D parameter with shape {tuple(p.shape)}."
                )

            state = self.state[p]
            if not state:
                state["step"] = 0
                state["momentum_buffer"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.contiguous_format
                )

            buf: Tensor = state["momentum_buffer"]
            grad_f32 = grad.detach().float()
            buf.mul_(momentum).add_(grad_f32)
            g = grad_f32.add(buf, alpha=momentum) if nesterov else buf
            state["step"] = int(state["step"]) + 1
            buckets[((int(p.size(0)), int(p.size(1))), p.device, p.dtype)].append((p, g))

        max_batch = 8
        for (shape, _dev, p_dtype), items in buckets.items():
            scale = _muon_scale_factor(shape, rms_scale)
            for start in range(0, len(items), max_batch):
                chunk = items[start : start + max_batch]
                params_b = [it[0] for it in chunk]
                grads_b = [it[1] for it in chunk]
                if len(chunk) == 1:
                    updates = [newton_schulz_5(grads_b[0], steps=ns_steps, use_bf16=ns_bf16)]
                else:
                    g_stack = torch.stack(grads_b, dim=0)
                    u_stack = _newton_schulz_5_batched(g_stack, steps=ns_steps, use_bf16=ns_bf16)
                    updates = list(u_stack.unbind(dim=0))

                if _dev.type == "cuda" and len(params_b) > 1:
                    if wd != 0.0:
                        torch._foreach_mul_(params_b, 1.0 - lr * wd)
                    u_cast = [u.to(dtype=p_dtype) for u in updates]
                    torch._foreach_add_(params_b, u_cast, alpha=-lr * scale)
                else:
                    for p, u in zip(params_b, updates):
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(u.to(device=p.device, dtype=p.dtype), alpha=-lr * scale)

    def _step_adamw_group(self, group: dict[str, Any], lr: float, wd: float) -> None:
        beta1, beta2 = group.get("betas", (0.9, 0.95))
        eps = float(group.get("eps", 1e-8))

        active_params: list[nn.Parameter] = []
        active_grads: list[Tensor] = []
        exp_avgs: list[Tensor] = []
        exp_avg_sqs: list[Tensor] = []
        state_steps: list[Tensor] = []

        can_fuse = True if self.fused_adamw is None else bool(self.fused_adamw)

        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients.")

            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.contiguous_format
                )
                state["exp_avg_sq"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.contiguous_format
                )

            if can_fuse and (
                p.device.type != "cuda"
                or p.dtype != torch.float32
                or grad.dtype != torch.float32
                or state["exp_avg"].dtype != torch.float32
            ):
                can_fuse = False

            active_params.append(p)
            active_grads.append(grad.detach())
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])

        if not active_params:
            return

        if can_fuse:
            for p in active_params:
                state = self.state[p]
                step_val = state["step"]
                if isinstance(step_val, Tensor):
                    if step_val.device != p.device or step_val.dtype != torch.float32:
                        step_val = step_val.to(device=p.device, dtype=torch.float32)
                        state["step"] = step_val
                else:
                    step_val = torch.tensor(float(step_val), dtype=torch.float32, device=p.device)
                    state["step"] = step_val
                state_steps.append(step_val)

            opt_F.adamw(
                active_params,
                active_grads,
                exp_avgs,
                exp_avg_sqs,
                [],
                state_steps,
                amsgrad=False,
                beta1=float(beta1),
                beta2=float(beta2),
                lr=lr,
                weight_decay=wd,
                eps=eps,
                maximize=False,
                fused=True,
                capturable=False,
                differentiable=False,
                grad_scale=None,
                found_inf=None,
            )
            return

        for p, grad, exp_avg, exp_avg_sq in zip(active_params, active_grads, exp_avgs, exp_avg_sqs):
            state = self.state[p]
            raw_step = state["step"]
            step_num = int(raw_step.item()) + 1 if isinstance(raw_step, Tensor) else int(raw_step) + 1
            state["step"] = step_num

            grad_f32 = grad.float()
            exp_avg.mul_(beta1).add_(grad_f32, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad_f32, grad_f32, value=1.0 - beta2)

            if wd != 0.0:
                p.mul_(1.0 - lr * wd)

            bias_correction1 = 1.0 - (beta1**step_num)
            bias_correction2 = 1.0 - (beta2**step_num)
            step_size = lr / bias_correction1
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

            if p.dtype == torch.float32:
                p.addcdiv_(exp_avg, denom, value=-step_size)
            else:
                update = exp_avg.div(denom)
                p.add_(update.to(device=p.device, dtype=p.dtype), alpha=-step_size)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            opt_type = group["optimizer_type"]
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))

            if opt_type == "muon":
                self._step_muon_group(group, lr, wd)
            else:
                self._step_adamw_group(group, lr, wd)

        return loss

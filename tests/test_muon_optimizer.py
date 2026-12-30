"""Standalone CPU unit tests for Muon+AdamW optimizer and WSD scheduler."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kerbal.train.muon import MuonAdamW, newton_schulz_5, partition_parameters
from kerbal.train.scheduler import WSDScheduleConfig, WSDScheduler


class DummyBitLinear(nn.Module):
    """Minimal BitLinear reference matching the shared Kerbal interface contract."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.subln_weight = nn.Parameter(torch.ones(in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return F.linear(x * rms * self.subln_weight, self.weight, self.bias)


class DummyKerbalModel(nn.Module):
    """Minimal model exposing ``iter_bitlinear_modules`` with DeltaNet-like params."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, tie_embeddings: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = DummyBitLinear(d_model, d_model, bias=True)
        self.v_proj = DummyBitLinear(d_model, d_model, bias=False)
        self.ffn_up = DummyBitLinear(d_model, d_model * 2, bias=False)
        self.ffn_down = DummyBitLinear(d_model * 2, d_model, bias=False)
        self.deltanet_conv1d = nn.Parameter(torch.randn(d_model, 1, 4) * 0.02)
        self.A_log = nn.Parameter(torch.zeros(4))
        self.dt_bias = nn.Parameter(torch.zeros(4))
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def iter_bitlinear_modules(self) -> Iterator[tuple[str, nn.Module]]:
        for name, mod in self.named_modules():
            if isinstance(mod, DummyBitLinear):
                yield name, mod

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.embed_tokens(input_ids)
        h = self.norm1(x)
        x = x + self.q_proj(h) + self.v_proj(h)
        h2 = F.relu(self.ffn_up(x)).pow(2)
        x = x + self.ffn_down(h2)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return {"logits": logits}


@pytest.mark.parametrize("shape", [(32, 32), (64, 32), (32, 64)])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_newton_schulz_5_near_orthonormal(shape: tuple[int, int], use_bf16: bool) -> None:
    torch.manual_seed(123)
    raw = torch.randn(shape, dtype=torch.float32)
    u = newton_schulz_5(raw, steps=5, use_bf16=use_bf16).float()
    assert torch.isfinite(u).all()
    assert u.shape == shape

    gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
    eye = torch.eye(gram.size(0))
    rel_err = float((gram - eye).norm().item() / eye.norm().item())
    sv = torch.linalg.svdvals(u)
    assert float(sv.min().item()) > 0.60
    assert float(sv.max().item()) < 1.30
    assert float(sv.max().item() / sv.min().item()) < 2.0
    assert rel_err < 0.45


def test_newton_schulz_5_ill_conditioned_and_zero() -> None:
    torch.manual_seed(7)
    u_mat, _ = torch.linalg.qr(torch.randn(32, 32))
    v_mat, _ = torch.linalg.qr(torch.randn(32, 32))
    s = torch.logspace(0, -2, 32)  # condition number 100
    ill = u_mat @ torch.diag(s) @ v_mat.T
    out = newton_schulz_5(ill, steps=5, use_bf16=False)
    sv = torch.linalg.svdvals(out)
    assert float(sv.max().item() / sv.min().item()) < float(s.max().item() / s.min().item())

    zeros = torch.zeros(16, 24)
    z_out = newton_schulz_5(zeros, steps=5, use_bf16=False)
    assert torch.isfinite(z_out).all()
    assert float(z_out.abs().max().item()) == 0.0


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_muon_adamw_parameter_partitioning(tie_embeddings: bool) -> None:
    model = DummyKerbalModel(tie_embeddings=tie_embeddings)
    groups, names = partition_parameters(model)

    muon_set = set(names["muon"])
    adamw_decay_set = set(names["adamw_decay"])
    adamw_nodecay_set = set(names["adamw_nodecay"])

    # Disjointness
    assert not (muon_set & adamw_decay_set)
    assert not (muon_set & adamw_nodecay_set)
    assert not (adamw_decay_set & adamw_nodecay_set)

    # Exactly the 4 hidden BitLinear weight matrices belong to Muon.
    assert muon_set == {"q_proj.weight", "v_proj.weight", "ffn_up.weight", "ffn_down.weight"}

    # Embeddings, norms, biases, subln, DeltaNet scalars/conv must stay in AdamW.
    assert "embed_tokens.weight" in adamw_nodecay_set
    assert "norm1.weight" in adamw_nodecay_set
    assert "q_proj.bias" in adamw_nodecay_set
    assert "q_proj.subln_weight" in adamw_nodecay_set
    assert "deltanet_conv1d" in adamw_nodecay_set
    assert "A_log" in adamw_nodecay_set
    assert "dt_bias" in adamw_nodecay_set

    if tie_embeddings:
        # Tied lm_head must NOT appear separately in any group.
        assert "lm_head.weight" not in (muon_set | adamw_decay_set | adamw_nodecay_set)
    else:
        assert "lm_head.weight" in adamw_decay_set

    # Verify optimizer param groups cover every unique trainable parameter exactly once.
    all_grouped_ids = [id(p) for g in groups for p in g["params"]]
    assert len(all_grouped_ids) == len(set(all_grouped_ids))
    unique_ptrs = {p.data_ptr() for p in model.parameters() if p.requires_grad}
    assert len(all_grouped_ids) == len(unique_ptrs)


def test_muon_adamw_reduces_loss_on_toy_task() -> None:
    torch.manual_seed(0)
    model = DummyKerbalModel(vocab_size=32, d_model=32, tie_embeddings=True)
    opt = MuonAdamW.from_model(model, muon_lr=0.02, adamw_lr=3e-3, muon_ns_bf16=False)

    seq = torch.randint(0, 32, (4, 17))
    x = seq[:, :-1]
    y = seq[:, 1:]

    losses: list[float] = []
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < 0.5 * losses[0]


def test_muon_adamw_bit_for_bit_checkpoint_resume() -> None:
    torch.manual_seed(42)
    base_model = DummyKerbalModel(vocab_size=32, d_model=32, tie_embeddings=True)
    ref_model = copy.deepcopy(base_model)
    res_model = copy.deepcopy(base_model)

    ref_opt = MuonAdamW.from_model(ref_model, muon_lr=0.015, adamw_lr=1e-3, muon_ns_bf16=False)
    res_opt = MuonAdamW.from_model(res_model, muon_lr=0.015, adamw_lr=1e-3, muon_ns_bf16=False)

    batches = [torch.randint(0, 32, (2, 13)) for _ in range(10)]

    for step in range(10):
        inp, tgt = batches[step][:, :-1], batches[step][:, 1:]
        ref_opt.zero_grad(set_to_none=True)
        logits = ref_model(inp)["logits"]
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).backward()
        ref_opt.step()

    for step in range(5):
        inp, tgt = batches[step][:, :-1], batches[step][:, 1:]
        res_opt.zero_grad(set_to_none=True)
        logits = res_model(inp)["logits"]
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).backward()
        res_opt.step()

    saved_model = copy.deepcopy(res_model.state_dict())
    saved_opt = copy.deepcopy(res_opt.state_dict())

    fresh_model = DummyKerbalModel(vocab_size=32, d_model=32, tie_embeddings=True)
    fresh_model.load_state_dict(saved_model)
    fresh_opt = MuonAdamW.from_model(fresh_model, muon_lr=0.015, adamw_lr=1e-3, muon_ns_bf16=False)
    fresh_opt.load_state_dict(saved_opt)

    for step in range(5, 10):
        inp, tgt = batches[step][:, :-1], batches[step][:, 1:]
        fresh_opt.zero_grad(set_to_none=True)
        logits = fresh_model(inp)["logits"]
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).backward()
        fresh_opt.step()

    for (name, p_ref), (_, p_fresh) in zip(ref_model.named_parameters(), fresh_model.named_parameters()):
        assert torch.equal(p_ref, p_fresh), f"Mismatch after resume on parameter {name}"


def test_wsd_scheduler_phases_and_ramps() -> None:
    cfg = WSDScheduleConfig(
        total_steps=100,
        warmup_steps=10,
        decay_steps=20,
        min_lr_ratio=0.1,
        decay_type="cosine",
        qat_warmup_steps=15,
        l1_target_weight=2e-4,
        l1_warmup_start_step=20,
        l1_ramp_steps=10,
    )
    sched = WSDScheduler(cfg)

    # Warmup strictly increases to 1.0
    w_mults = [sched.get_lr_mult(s) for s in range(10)]
    assert all(sched.get_phase(s) == "warmup" for s in range(10))
    assert w_mults == sorted(w_mults)
    assert math.isclose(w_mults[-1], 1.0)

    # Stable plateau stays at exact 1.0
    assert all(sched.get_phase(s) == "stable" for s in range(10, 80))
    assert all(sched.get_lr_mult(s) == 1.0 for s in range(10, 80))

    # Decay monotonically decreases to min_lr_ratio
    d_mults = [sched.get_lr_mult(s) for s in range(80, 100)]
    assert all(sched.get_phase(s) == "decay" for s in range(80, 100))
    assert d_mults == sorted(d_mults, reverse=True)
    assert math.isclose(d_mults[-1], 0.1, abs_tol=1e-9)

    # Linear decay check
    lin_sched = WSDScheduler(
        WSDScheduleConfig(total_steps=20, warmup_steps=0, decay_steps=10, min_lr_ratio=0.0, decay_type="linear")
    )
    assert math.isclose(lin_sched.get_lr_mult(10), 0.9)
    assert math.isclose(lin_sched.get_lr_mult(19), 0.0)

    # Branchable cooldown from stable checkpoint
    cd = WSDScheduler.for_cooldown(start_step=50, cooldown_steps=10, decay_type="cosine", min_lr_ratio=0.0)
    assert cd.get_phase(50) == "decay"
    assert cd.get_lr_mult(50) > cd.get_lr_mult(55) > cd.get_lr_mult(59)
    assert math.isclose(cd.get_lr_mult(59), 0.0, abs_tol=1e-9)

    # QAT warmup & ReLU^2 L1 ramp
    assert sched.get_qat_factor(0) < sched.get_qat_factor(7) < sched.get_qat_factor(14) == 1.0
    assert sched.get_l1_weight(19) == 0.0
    assert 0.0 < sched.get_l1_weight(24) < 2e-4
    assert math.isclose(sched.get_l1_weight(29), 2e-4)
    assert math.isclose(sched.get_l1_weight(90), 2e-4)

"""Unit tests for PR #13: Packed Constant-Length SFT + Val Split + SimPO Trainer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from kerbal.data.prepare_shards import FallbackTokenizer
from kerbal.tokenizer.bpe32k import KerbalTokenizer
from kerbal.train.sft import (
    IGNORE_INDEX,
    PackedSFTDataset,
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    _encode_chat_tokens_and_mask,
    _resolve_eos_id,
    iter_sft_records,
)
from kerbal.train.sft import build_arg_parser as build_sft_parser
from kerbal.train.simpo import (
    PreferenceDataset,
    SimPOConfig,
    SimPOTrainer,
    collate_preference_batch,
    compute_simpo_loss,
    load_preference_records,
    normalize_preference_record,
    sequence_mean_logp,
)
from kerbal.train.simpo import build_arg_parser as build_simpo_parser


class _CustomEosTokenizer:
    """Deterministic toy tokenizer with configurable dynamic eos_id (e.g. 151643 for Qwen)."""

    def __init__(self, *, eos_id: int, bos_id: int | None = None, pad_id: int = 0) -> None:
        self.eos_id = int(eos_id)
        self.bos_id = bos_id
        self.pad_id = int(pad_id)
        self._special = {
            "<|eos|>": self.eos_id,
            "<|system|>": 10,
            "<|user|>": 11,
            "<|assistant|>": 12,
        }

    def token_to_id(self, token: str) -> int | None:
        return self._special.get(token)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(20 + (ord(text[i]) % 200))
                i += 1
        return ids


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> dict[str, Tensor]:
        h = torch.relu(self.proj(self.emb(input_ids)))
        return {"logits": self.head(h)}


# ---------------------------------------------------------------------------
# (a) PackedSFTDataset: constant-length packing, dynamic eos_id, boundary masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eos_id", [1, 151643])
def test_packed_sft_constant_length_and_boundary_masking_dynamic_eos(eos_id: int) -> None:
    if eos_id == 1:
        tok: Any = KerbalTokenizer.train_from_iterator(
            ["Hello world! Python code def add(a, b): return a + b"],
            vocab_size=300,
            min_frequency=1,
            use_fallback=True,
        )
        assert _resolve_eos_id(tok) == 1
    else:
        tok = _CustomEosTokenizer(eos_id=151643, bos_id=151642, pad_id=0)
        assert _resolve_eos_id(tok) == 151643

    conversations = [
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4"},
        ],
        [
            {"role": "user", "content": "Say ok."},
            {"role": "assistant", "content": "ok"},
        ],
        [
            {"role": "user", "content": "Bye"},
            {"role": "assistant", "content": "Goodbye!"},
        ],
    ]

    max_seq_len = 32
    ds = PackedSFTDataset(
        conversations,
        tok,
        max_seq_len=max_seq_len,
        drop_remainder=True,
    )
    assert ds.eos_id == eos_id
    blocks = list(ds)
    assert len(blocks) >= 2

    # Build the exact reference packed stream to verify every single position.
    ref_tokens: list[int] = []
    ref_mask: list[bool] = []
    boundary_indices: list[int] = []
    for conv in conversations:
        t, m = _encode_chat_tokens_and_mask(conv, tok, append_end_token=True)
        ref_tokens.extend(t)
        ref_mask.extend(m)
        boundary_indices.append(len(ref_tokens))
        ref_tokens.append(eos_id)
        ref_mask.append(False)

    # Every block must be exact constant length max_seq_len with zero pad tokens.
    for idx, (inp, lbl) in enumerate(blocks):
        assert len(inp) == max_seq_len
        assert len(lbl) == max_seq_len
        start = idx * max_seq_len
        expected_inp = ref_tokens[start : start + max_seq_len]
        expected_lbl = [
            tok_id if is_asst else IGNORE_INDEX
            for tok_id, is_asst in zip(
                ref_tokens[start + 1 : start + max_seq_len + 1],
                ref_mask[start + 1 : start + max_seq_len + 1],
            )
        ]
        assert inp == expected_inp
        assert lbl == expected_lbl

    # Verify dynamic separator eos_id is present in packed stream and strictly masked (-100)
    # both when predicted AND when predicting the first token of the next conversation.
    flat_inp = [t for inp, _ in blocks for t in inp]
    flat_lbl = [y for _, lbl in blocks for y in lbl]
    assert eos_id in flat_inp
    for b_pos in boundary_indices:
        # Position b_pos - 1 predicts ref_tokens[b_pos] == eos_id (must be masked).
        if 0 <= b_pos - 1 < len(flat_lbl):
            assert flat_lbl[b_pos - 1] == IGNORE_INDEX
        # Position b_pos (the separator eos_id) predicts the start of next conv (must be masked).
        if b_pos < len(flat_lbl):
            assert flat_inp[b_pos] == eos_id
            assert flat_lbl[b_pos] == IGNORE_INDEX


def test_packed_sft_streaming_lazy_jsonl_and_multi_epoch(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "sft.jsonl"
    rows = [
        {"prompt": f"Question {i}?", "response": f"Answer {i} is clear."}
        for i in range(12)
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Verify iter_sft_records is a true lazy iterator (does not materialize upfront).
    it = iter_sft_records(jsonl_path)
    first = next(it)
    assert first[0]["role"] == "user"
    assert first[1]["role"] == "assistant"

    tok = FallbackTokenizer(vocab_size=512)
    ds = PackedSFTDataset(
        lambda: iter_sft_records(jsonl_path),
        tok,
        max_seq_len=32,
        shuffle_buffer_size=4,
        seed=7,
    )
    epoch1 = list(ds)
    epoch2 = list(ds)
    assert len(epoch1) >= 2
    assert len(epoch2) >= 2
    assert all(len(x) == 32 and len(y) == 32 for x, y in epoch1)
    assert all(len(x) == 32 and len(y) == 32 for x, y in epoch2)


def test_sft_trainer_packed_and_val_split_evaluation(tmp_path: Path) -> None:
    tok = FallbackTokenizer(vocab_size=512)
    train_convs = [
        [
            {"role": "user", "content": f"Compute {i} + {i}"},
            {"role": "assistant", "content": f"Result is {2 * i}."},
        ]
        for i in range(8)
    ]
    val_convs = [
        [
            {"role": "user", "content": "Compute 9 + 9"},
            {"role": "assistant", "content": "Result is 18."},
        ],
        [
            {"role": "user", "content": "Compute 10 + 10"},
            {"role": "assistant", "content": "Result is 20."},
        ],
    ]

    train_ds = PackedSFTDataset(train_convs, tok, max_seq_len=32, drop_remainder=True)
    val_ds = SFTDataset(val_convs, tok, max_seq_len=32)

    out_dir = tmp_path / "sft_val_run"
    trainer = SFTTrainer(
        _TinyLM(tok.vocab_size, d_model=32),
        train_ds,
        SFTConfig(
            output_dir=str(out_dir),
            total_steps=6,
            warmup_steps=1,
            decay_steps=2,
            muon_lr=0.05,
            adamw_lr=5e-3,
            batch_size=2,
            max_seq_len=32,
            pack_sequences=True,
            eval_interval=3,
            device="cpu",
            mixed_precision="fp32",
            seed=42,
        ),
        val_dataset=val_ds,
        pad_id=tok.pad_id,
    )
    summary = trainer.train()
    assert summary["steps_completed"] == 6
    assert "val_loss" in summary and math.isfinite(summary["val_loss"])
    assert "val_ppl" in summary and math.isclose(
        summary["val_ppl"], math.exp(min(summary["val_loss"], 50.0)), rel_tol=1e-6
    )
    assert len(trainer.val_history) == 2
    assert (out_dir / "checkpoints" / "best.pt").is_file()
    assert (out_dir / "sft_metrics.jsonl").is_file()

    # Verify CLI parser exposes new packed SFT + val split flags.
    parser = build_sft_parser()
    args = parser.parse_args(
        [
            "--config",
            "configs/nano_150m.yaml",
            "--no-pack-sequences",
            "--val-split",
            "0.1",
            "--val-samples",
            "64",
            "--eval-interval",
            "50",
        ]
    )
    assert args.pack_sequences is False
    assert args.val_split == "0.1"
    assert args.val_samples == 64
    assert args.eval_interval == 50


# ---------------------------------------------------------------------------
# (b) SimPO: exact loss math, prompt masking, toy overfit, checkpointing
# ---------------------------------------------------------------------------


def test_simpo_loss_math_and_prompt_masking() -> None:
    torch.manual_seed(0)
    bsz, seq_len, vocab = 2, 6, 16
    chosen_logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    rejected_logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)

    # First 3 tokens are prompt (-100), last 3 are assistant tokens (different lengths across batch).
    chosen_labels = torch.tensor(
        [
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 2, 5, 7],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 1, 3, IGNORE_INDEX],
        ],
        dtype=torch.long,
    )
    rejected_labels = torch.tensor(
        [
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 4, 6, IGNORE_INDEX],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 9, 10],
        ],
        dtype=torch.long,
    )

    beta = 2.5
    gamma = 0.8
    sft_weight = 0.15
    metrics = compute_simpo_loss(
        chosen_logits,
        chosen_labels,
        rejected_logits,
        rejected_labels,
        beta=beta,
        gamma=gamma,
        sft_weight=sft_weight,
    )

    # Manually compute exact length-normalized mean logp per sequence.
    c_lp = torch.log_softmax(chosen_logits.float(), dim=-1)
    r_lp = torch.log_softmax(rejected_logits.float(), dim=-1)
    c_mean_0 = (c_lp[0, 3, 2] + c_lp[0, 4, 5] + c_lp[0, 5, 7]) / 3.0
    c_mean_1 = (c_lp[1, 3, 1] + c_lp[1, 4, 3]) / 2.0
    r_mean_0 = (r_lp[0, 3, 4] + r_lp[0, 4, 6]) / 2.0
    r_mean_1 = (r_lp[1, 3, 8] + r_lp[1, 4, 9] + r_lp[1, 5, 10]) / 3.0

    c_means = torch.stack([c_mean_0, c_mean_1])
    r_means = torch.stack([r_mean_0, r_mean_1])
    expected_simpo = (-torch.nn.functional.logsigmoid(beta * (c_means - r_means) - gamma)).mean()
    expected_sft = (-c_means).mean()
    expected_total = expected_simpo + sft_weight * expected_sft

    assert torch.allclose(
        sequence_mean_logp(chosen_logits, chosen_labels), c_means, atol=1e-6
    )
    assert torch.allclose(metrics["simpo_loss"], expected_simpo.detach(), atol=1e-6)
    assert torch.allclose(metrics["loss"], expected_total, atol=1e-6)

    # Backward: prompt positions (-100) must receive strictly zero gradient.
    metrics["loss"].backward()
    assert chosen_logits.grad is not None
    assert rejected_logits.grad is not None
    assert torch.all(chosen_logits.grad[:, :3, :] == 0.0)
    assert torch.all(rejected_logits.grad[:, :3, :] == 0.0)
    assert torch.all(chosen_logits.grad[1, 5, :] == 0.0)

    # Higher chosen log-prob relative to rejected log-prob strictly lowers SimPO loss.
    low_margin_c = torch.zeros(1, 4, vocab)
    low_margin_r = torch.zeros(1, 4, vocab)
    lbl = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 4]], dtype=torch.long)
    loss_equal = compute_simpo_loss(low_margin_c, lbl, low_margin_r, lbl, beta=2.0, gamma=1.0)[
        "loss"
    ]

    high_margin_c = torch.zeros(1, 4, vocab)
    high_margin_c[0, 2, 3] = 4.0
    high_margin_c[0, 3, 4] = 4.0
    loss_preferred = compute_simpo_loss(high_margin_c, lbl, low_margin_r, lbl, beta=2.0, gamma=1.0)[
        "loss"
    ]
    assert float(loss_preferred.item()) < float(loss_equal.item())


def test_preference_record_normalization_and_jsonl_loading(tmp_path: Path) -> None:
    # 1. prompt/chosen/rejected strings
    c1, r1 = normalize_preference_record(
        {"prompt": "Say hi", "chosen": "Hello!", "rejected": "No."}
    )
    assert c1 == [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "Hello!"}]
    assert r1 == [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "No."}]

    # 2. Orca-DPO-Pairs schema (system + question + chosen + rejected)
    c2, r2 = normalize_preference_record(
        {"system": "Be helpful.", "question": "1+1?", "chosen": "2", "rejected": "5"}
    )
    assert c2[0] == {"role": "system", "content": "Be helpful."}
    assert c2[1] == {"role": "user", "content": "1+1?"}
    assert c2[2] == {"role": "assistant", "content": "2"}
    assert r2[2] == {"role": "assistant", "content": "5"}

    # 3. UltraFeedback / HelpSteer2 message lists
    c3, r3 = normalize_preference_record(
        {
            "chosen": [
                {"role": "user", "content": "Explain gravity."},
                {"role": "assistant", "content": "Mass curves spacetime."},
            ],
            "rejected": [
                {"role": "user", "content": "Explain gravity."},
                {"role": "assistant", "content": "Things fall down."},
            ],
        }
    )
    assert c3[-1]["content"] == "Mass curves spacetime."
    assert r3[-1]["content"] == "Things fall down."

    # Round-trip local JSONL
    p = tmp_path / "prefs.jsonl"
    p.write_text(
        json.dumps({"prompt": "Hi", "chosen": "Hello!", "rejected": "Go away."}) + "\n",
        encoding="utf-8",
    )
    loaded = load_preference_records(p)
    assert len(loaded) == 1
    assert loaded[0][0][-1]["content"] == "Hello!"


def test_simpo_trainer_toy_overfit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    tok = FallbackTokenizer(vocab_size=512)
    pairs = [
        normalize_preference_record(
            {
                "prompt": "What is the capital of France?",
                "chosen": "The capital of France is Paris.",
                "rejected": "Banana bicycle 999.",
            }
        ),
        normalize_preference_record(
            {
                "prompt": "What is 2 + 2?",
                "chosen": "2 + 2 equals 4.",
                "rejected": "Purple elephant noise.",
            }
        ),
    ]
    ds = PreferenceDataset(pairs, tok, max_seq_len=64)
    c_in, c_lbl, r_in, r_lbl = collate_preference_batch([ds[0], ds[1]], pad_id=tok.pad_id)
    assert c_in.shape == c_lbl.shape
    assert r_in.shape == r_lbl.shape

    out_dir = tmp_path / "simpo_run"
    model = _TinyLM(tok.vocab_size, d_model=32)
    trainer = SimPOTrainer(
        model,
        ds,
        SimPOConfig(
            output_dir=str(out_dir),
            beta=2.0,
            gamma=1.0,
            sft_weight=0.05,
            total_steps=25,
            warmup_steps=3,
            decay_steps=5,
            muon_lr=0.08,
            adamw_lr=1e-2,
            batch_size=2,
            max_seq_len=64,
            device="cpu",
            mixed_precision="fp32",
            seed=123,
        ),
        pad_id=tok.pad_id,
    )
    summary = trainer.train()
    assert summary["steps_completed"] == 25
    assert trainer.loss_history[-1] < trainer.loss_history[0]
    assert trainer.margin_history[-1] > trainer.margin_history[0]
    assert summary["final_margin"] > 0.5
    assert summary["final_reward_accuracy"] == 1.0

    # Save & load CPU state_dict checkpoint cleanly into a fresh trainer.
    ckpt_path = trainer.save_checkpoint("simpo_test")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["step"] == 25
    assert all(t.device.type == "cpu" for t in payload["model"].values())

    fresh_model = _TinyLM(tok.vocab_size, d_model=32)
    fresh_trainer = SimPOTrainer(
        fresh_model,
        ds,
        SimPOConfig(output_dir=str(tmp_path / "simpo_resume"), device="cpu", mixed_precision="fp32"),
        pad_id=tok.pad_id,
    )
    fresh_trainer.load_checkpoint(ckpt_path)
    assert fresh_trainer.step == 25
    for k, v in model.state_dict().items():
        assert torch.equal(fresh_model.state_dict()[k], v)

    # Verify CLI parser defaults.
    parser = build_simpo_parser()
    args = parser.parse_args(
        ["--config", "configs/nano_150m.yaml", "--beta", "2.5", "--gamma", "1.2", "--sft-weight", "0.1"]
    )
    assert args.beta == 2.5
    assert args.gamma == 1.2
    assert args.sft_weight == 0.1

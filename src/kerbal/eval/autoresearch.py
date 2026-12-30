"""Automated short-budget ablation runner (autoresearch) for nano-150M."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from torch import nn

from kerbal.data.dataloader import ShardDataLoader
from kerbal.train.budget_guard import BudgetConfig, BudgetGuard
from kerbal.train.trainer import KerbalTrainer, PretrainConfig

SweepMode = Literal["coordinate", "grid", "random"]

DEFAULT_NANO_SWEEP_GRID: dict[str, list[Any]] = {
    "muon_lr": [0.01, 0.02, 0.04],
    "muon_momentum": [0.90, 0.95],
    "deltanet_gqa_ratio": ["3:1", "7:1", "1:1"],
    "l1_weight": [0.0, 1e-4, 5e-4],
}


@dataclass(frozen=True)
class SweepTrialConfig:
    """Hyperparameter configuration for a single autoresearch ablation trial."""

    trial_id: str
    muon_lr: float
    adamw_lr: float
    muon_momentum: float
    deltanet_gqa_ratio: str
    l1_weight: float
    seed: int = 42


@dataclass
class TrialResult:
    """Recorded metrics and status for a completed or failed sweep trial."""

    trial_id: str
    config: SweepTrialConfig
    val_loss: float
    val_ppl: float
    train_loss: float | None
    steps_completed: int
    elapsed_seconds: float
    estimated_cu: float
    tokens_per_sec: float
    mean_sparsity: float | None
    stop_reason: str
    status: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "config": asdict(self.config),
            "val_loss": self.val_loss,
            "val_ppl": self.val_ppl,
            "train_loss": self.train_loss,
            "steps_completed": self.steps_completed,
            "elapsed_seconds": self.elapsed_seconds,
            "estimated_cu": self.estimated_cu,
            "tokens_per_sec": self.tokens_per_sec,
            "mean_sparsity": self.mean_sparsity,
            "stop_reason": self.stop_reason,
            "status": self.status,
            "error": self.error,
        }


def generate_sweep_trials(
    mode: SweepMode = "coordinate",
    *,
    max_trials: int | None = None,
    seed: int = 42,
    adamw_lr: float = 3e-4,
    grid: Mapping[str, Sequence[Any]] | None = None,
) -> list[SweepTrialConfig]:
    """Generate ablation trial configurations for LR, momentum, DeltaNet:GQA ratio, and L1."""
    space = {k: list(v) for k, v in (DEFAULT_NANO_SWEEP_GRID if grid is None else grid).items()}
    lrs = [float(x) for x in space.get("muon_lr", [0.02])]
    moms = [float(x) for x in space.get("muon_momentum", [0.95])]
    ratios = [str(x) for x in space.get("deltanet_gqa_ratio", ["3:1"])]
    l1s = [float(x) for x in space.get("l1_weight", [1e-4])]

    raw_configs: list[tuple[float, float, str, float]] = []
    if mode == "grid":
        raw_configs = list(itertools.product(lrs, moms, ratios, l1s))
    elif mode == "coordinate":
        base_lr = 0.02 if 0.02 in lrs else lrs[0]
        base_mom = 0.95 if 0.95 in moms else moms[0]
        base_ratio = "3:1" if "3:1" in ratios else ratios[0]
        base_l1 = 1e-4 if 1e-4 in l1s else l1s[0]
        seen: set[tuple[float, float, str, float]] = set()

        def _add(cfg: tuple[float, float, str, float]) -> None:
            if cfg not in seen:
                seen.add(cfg)
                raw_configs.append(cfg)

        _add((base_lr, base_mom, base_ratio, base_l1))
        for val in lrs:
            _add((val, base_mom, base_ratio, base_l1))
        for val in moms:
            _add((base_lr, val, base_ratio, base_l1))
        for val in ratios:
            _add((base_lr, base_mom, val, base_l1))
        for val in l1s:
            _add((base_lr, base_mom, base_ratio, val))
    elif mode == "random":
        all_combos = list(itertools.product(lrs, moms, ratios, l1s))
        rng = random.Random(seed)
        rng.shuffle(all_combos)
        raw_configs = all_combos
    else:
        raise ValueError(f"Unsupported sweep mode: {mode!r}")

    if max_trials is not None:
        raw_configs = raw_configs[: max(0, int(max_trials))]

    return [
        SweepTrialConfig(
            trial_id=f"trial_{i:03d}",
            muon_lr=lr,
            adamw_lr=adamw_lr,
            muon_momentum=mom,
            deltanet_gqa_ratio=ratio,
            l1_weight=l1,
            seed=seed + i,
        )
        for i, (lr, mom, ratio, l1) in enumerate(raw_configs)
    ]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _rank_key(res: TrialResult) -> tuple[int, float]:
    ok = 0 if (res.status == "ok" and not math.isnan(res.val_loss)) else 1
    loss = res.val_loss if not math.isnan(res.val_loss) else float("inf")
    return (ok, loss)


def format_leaderboard_markdown(results: Sequence[TrialResult]) -> str:
    ranked = sorted(results, key=_rank_key)
    lines = [
        "# Kerbal autoresearch Leaderboard",
        "",
        "| Rank | Trial | Status | Val Loss | Val PPL | Muon LR | Momentum | DeltaNet:GQA | L1 Weight | Steps | tok/s | Est. CU | Stop Reason |",
        "|---:|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(ranked, start=1):
        vl = f"{r.val_loss:.4f}" if not math.isnan(r.val_loss) else "n/a"
        vp = f"{r.val_ppl:.2f}" if not math.isnan(r.val_ppl) else "n/a"
        lines.append(
            f"| {rank} | {r.trial_id} | {r.status} | {vl} | {vp} | "
            f"{r.config.muon_lr:.4g} | {r.config.muon_momentum:.2f} | "
            f"{r.config.deltanet_gqa_ratio} | {r.config.l1_weight:.1e} | "
            f"{r.steps_completed} | {r.tokens_per_sec:.1f} | {r.estimated_cu:.4f} | {r.stop_reason} |"
        )
    return "\n".join(lines) + "\n"


class AutoResearchRunner:
    """Runs short-budget hyperparameter ablations and maintains ranked leaderboards."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        model_factory: Callable[[SweepTrialConfig], nn.Module],
        train_loader_factory: Callable[[SweepTrialConfig], Any],
        val_loader_factory: Callable[[SweepTrialConfig], Any] | None = None,
        base_train_config: PretrainConfig | None = None,
        trial_budget: BudgetConfig | None = None,
        global_budget: BudgetConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_factory = model_factory
        self.train_loader_factory = train_loader_factory
        self.val_loader_factory = val_loader_factory
        self.base_train_config = base_train_config or PretrainConfig(
            total_steps=20,
            warmup_steps=2,
            decay_steps=4,
            eval_interval=10,
            save_interval=0,
            device="cpu",
            mixed_precision="fp32",
        )
        self.trial_budget = trial_budget or BudgetConfig(max_steps=self.base_train_config.total_steps)
        self.global_budget = global_budget or BudgetConfig()
        self.clock = clock
        self.results: list[TrialResult] = []

    def _write_leaderboards(self) -> tuple[Path, Path]:
        ranked = sorted(self.results, key=_rank_key)
        json_path = self.output_dir / "leaderboard.json"
        md_path = self.output_dir / "leaderboard.md"
        payload = {
            "num_trials": len(ranked),
            "best_trial_id": ranked[0].trial_id if ranked and ranked[0].status == "ok" else None,
            "results": [r.to_dict() for r in ranked],
        }
        _atomic_write_text(json_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        _atomic_write_text(md_path, format_leaderboard_markdown(ranked))
        return json_path, md_path

    def run(self, trials: Sequence[SweepTrialConfig]) -> list[TrialResult]:
        guard_kwargs: dict[str, Any] = {}
        if self.clock is not None:
            guard_kwargs["clock"] = self.clock
        global_guard = BudgetGuard(self.global_budget, **guard_kwargs)

        with global_guard:
            for idx, trial_cfg in enumerate(trials):
                chk = global_guard.check(idx)
                if chk.should_stop:
                    break

                trial_dir = self.output_dir / trial_cfg.trial_id
                try:
                    model = self.model_factory(trial_cfg)
                    train_loader = self.train_loader_factory(trial_cfg)
                    val_loader = (
                        self.val_loader_factory(trial_cfg)
                        if self.val_loader_factory is not None
                        else None
                    )

                    t_cfg = PretrainConfig(
                        **{
                            **asdict(self.base_train_config),
                            "output_dir": str(trial_dir),
                            "muon_lr": trial_cfg.muon_lr,
                            "adamw_lr": trial_cfg.adamw_lr,
                            "muon_momentum": trial_cfg.muon_momentum,
                            "l1_target_weight": trial_cfg.l1_weight,
                            "seed": trial_cfg.seed,
                            "max_steps": self.trial_budget.max_steps,
                            "max_minutes": self.trial_budget.max_minutes,
                            "max_cu": self.trial_budget.max_cu,
                            "cu_per_hour": self.trial_budget.cu_per_hour,
                            "colab_unassign_on_exit": False,
                            "drive_sync_dir": None,
                        }
                    )
                    trainer = KerbalTrainer(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        config=t_cfg,
                        budget_config=self.trial_budget,
                        clock=self.clock,
                    )
                    summary = trainer.train()
                    val_loss = float(summary.get("val_loss", float("nan")))
                    if math.isnan(val_loss) and summary.get("train_loss") is not None:
                        val_loss = float(summary["train_loss"])
                    val_ppl = (
                        math.exp(min(20.0, val_loss))
                        if not math.isnan(val_loss)
                        else float("nan")
                    )
                    self.results.append(
                        TrialResult(
                            trial_id=trial_cfg.trial_id,
                            config=trial_cfg,
                            val_loss=val_loss,
                            val_ppl=val_ppl,
                            train_loss=summary.get("train_loss"),
                            steps_completed=int(summary.get("steps_completed", 0)),
                            elapsed_seconds=float(summary.get("elapsed_seconds", 0.0)),
                            estimated_cu=float(summary.get("estimated_cu", 0.0)),
                            tokens_per_sec=float(summary.get("tokens_per_sec", 0.0)),
                            mean_sparsity=summary.get("mean_sparsity"),
                            stop_reason=str(summary.get("stop_reason", "completed")),
                            status="ok",
                        )
                    )
                except Exception as exc:
                    self.results.append(
                        TrialResult(
                            trial_id=trial_cfg.trial_id,
                            config=trial_cfg,
                            val_loss=float("nan"),
                            val_ppl=float("nan"),
                            train_loss=None,
                            steps_completed=0,
                            elapsed_seconds=0.0,
                            estimated_cu=0.0,
                            tokens_per_sec=0.0,
                            mean_sparsity=None,
                            stop_reason="error",
                            status="failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                finally:
                    self._write_leaderboards()

        self._write_leaderboards()
        return sorted(self.results, key=_rank_key)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-autoresearch",
        description="Run budgeted nano-150M hyperparameter ablation sweeps.",
    )
    parser.add_argument("--config", type=str, required=True, help="Base nano-150M config path.")
    parser.add_argument("--data-dir", type=str, required=True, help="Shard directory with manifest.json.")
    parser.add_argument("--output-dir", type=str, default="out/autoresearch")
    parser.add_argument("--mode", type=str, default="coordinate", choices=("coordinate", "grid", "random"))
    parser.add_argument("--max-trials", type=int, default=8)
    parser.add_argument("--trial-max-steps", type=int, default=100)
    parser.add_argument("--trial-max-minutes", type=float, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=1.96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, xla, cpu.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable per-block activation checkpointing to reduce VRAM/HBM usage.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        from dataclasses import replace

        from kerbal.config import load_config  # type: ignore[import-not-found]
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "kerbal-autoresearch CLI requires kerbal.config and kerbal.model.modeling_kerbal."
        ) from exc

    base_model_cfg, base_train_cfg, _infer_cfg = load_config(args.config)
    base_pre = PretrainConfig.from_train_config(
        base_train_cfg,
        total_steps=args.trial_max_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=args.device,
        compile_model=args.compile,
        grad_checkpointing=args.grad_checkpointing,
    )

    def _model_factory(tc: SweepTrialConfig) -> nn.Module:
        m_cfg = base_model_cfg
        if hasattr(m_cfg, "deltanet_ratio"):
            m_cfg = replace(m_cfg, deltanet_ratio=tc.deltanet_gqa_ratio)
        elif hasattr(m_cfg, "deltanet_gqa_ratio"):
            m_cfg = replace(m_cfg, deltanet_gqa_ratio=tc.deltanet_gqa_ratio)
        return KerbalForCausalLM(m_cfg)

    def _train_loader(tc: SweepTrialConfig) -> ShardDataLoader:
        return ShardDataLoader(
            args.data_dir,
            split="train",
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=tc.seed,
        )

    def _val_loader(tc: SweepTrialConfig) -> ShardDataLoader:
        return ShardDataLoader(
            args.data_dir,
            split="val",
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            shuffle=False,
            seed=tc.seed,
        )

    runner = AutoResearchRunner(
        output_dir=args.output_dir,
        model_factory=_model_factory,
        train_loader_factory=_train_loader,
        val_loader_factory=_val_loader,
        base_train_config=base_pre,
        trial_budget=BudgetConfig(
            max_steps=args.trial_max_steps,
            max_minutes=args.trial_max_minutes,
            cu_per_hour=args.cu_per_hour,
        ),
        global_budget=BudgetConfig(
            max_minutes=args.max_minutes,
            max_cu=args.max_cu,
            cu_per_hour=args.cu_per_hour,
        ),
    )
    trials = generate_sweep_trials(mode=args.mode, max_trials=args.max_trials, seed=args.seed)
    ranked = runner.run(trials)
    print(format_leaderboard_markdown(ranked))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

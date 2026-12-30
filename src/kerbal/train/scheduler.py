"""Warmup-Stable-Decay (WSD) LR schedule with QAT warmup and ReLU^2 L1 ramp."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

from torch.optim import Optimizer

DecayType = Literal["cosine", "linear"]
SchedulePhase = Literal["warmup", "stable", "decay"]


@dataclass
class WSDScheduleConfig:
    """Configuration for the WSD learning-rate, QAT, and L1 sparsity schedules."""

    total_steps: int
    warmup_steps: int
    decay_steps: int
    min_lr_ratio: float = 0.0
    decay_type: DecayType = "cosine"
    qat_warmup_steps: int = 0
    l1_target_weight: float = 1e-4
    l1_warmup_start_step: int = 0
    l1_ramp_steps: int = 0

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {self.total_steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}")
        if self.decay_steps < 0:
            raise ValueError(f"decay_steps must be non-negative, got {self.decay_steps}")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + decay_steps ({self.decay_steps}) "
                f"exceeds total_steps ({self.total_steps})."
            )
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if self.decay_type not in ("cosine", "linear"):
            raise ValueError(f"decay_type must be 'cosine' or 'linear', got {self.decay_type!r}")
        if self.qat_warmup_steps < 0:
            raise ValueError(f"qat_warmup_steps must be non-negative, got {self.qat_warmup_steps}")
        if self.l1_target_weight < 0.0:
            raise ValueError(f"l1_target_weight must be non-negative, got {self.l1_target_weight}")
        if self.l1_warmup_start_step < 0:
            raise ValueError(
                f"l1_warmup_start_step must be non-negative, got {self.l1_warmup_start_step}"
            )
        if self.l1_ramp_steps < 0:
            raise ValueError(f"l1_ramp_steps must be non-negative, got {self.l1_ramp_steps}")


@dataclass(frozen=True)
class ScheduleState:
    """Evaluated scheduler values at a single training step."""

    step: int
    phase: SchedulePhase
    lr_mult: float
    qat_factor: float
    l1_weight: float


class WSDScheduler:
    """Warmup-Stable-Decay scheduler supporting branchable cooldowns."""

    def __init__(self, config: WSDScheduleConfig) -> None:
        self.config = config
        self.last_step = -1

    @property
    def stable_start(self) -> int:
        return self.config.warmup_steps

    @property
    def decay_start(self) -> int:
        return self.config.total_steps - self.config.decay_steps

    def get_phase(self, step: int) -> SchedulePhase:
        if step < self.config.warmup_steps:
            return "warmup"
        if step < self.decay_start:
            return "stable"
        return "decay"

    def get_lr_mult(self, step: int) -> float:
        cfg = self.config
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")

        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return float(step + 1) / float(cfg.warmup_steps)

        if step < self.decay_start:
            return 1.0

        if cfg.decay_steps <= 0 or step >= cfg.total_steps:
            return float(cfg.min_lr_ratio)

        progress = float(step - self.decay_start + 1) / float(cfg.decay_steps)
        progress = max(0.0, min(1.0, progress))
        if cfg.decay_type == "cosine":
            return float(
                cfg.min_lr_ratio
                + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            )
        return float(cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * (1.0 - progress))

    def get_qat_factor(self, step: int) -> float:
        if self.config.qat_warmup_steps <= 0:
            return 1.0
        return min(1.0, float(step + 1) / float(self.config.qat_warmup_steps))

    def get_l1_weight(self, step: int) -> float:
        cfg = self.config
        if step < cfg.l1_warmup_start_step:
            return 0.0
        if cfg.l1_ramp_steps <= 0:
            return float(cfg.l1_target_weight)
        ramp = float(step - cfg.l1_warmup_start_step + 1) / float(cfg.l1_ramp_steps)
        return float(cfg.l1_target_weight * min(1.0, max(0.0, ramp)))

    def state_at(self, step: int) -> ScheduleState:
        return ScheduleState(
            step=int(step),
            phase=self.get_phase(step),
            lr_mult=self.get_lr_mult(step),
            qat_factor=self.get_qat_factor(step),
            l1_weight=self.get_l1_weight(step),
        )

    def apply(self, optimizer: Optimizer, step: int) -> ScheduleState:
        """Apply LR multiplier at ``step`` to every parameter group in ``optimizer``."""
        state = self.state_at(step)
        for group in optimizer.param_groups:
            base_lr = float(group.setdefault("initial_lr", float(group["lr"])))
            group["lr"] = base_lr * state.lr_mult
        self.last_step = int(step)
        return state

    @classmethod
    def for_cooldown(
        cls,
        start_step: int,
        cooldown_steps: int,
        *,
        decay_type: DecayType = "cosine",
        min_lr_ratio: float = 0.0,
        l1_target_weight: float = 1e-4,
    ) -> "WSDScheduler":
        """Create a WSD scheduler that branches directly into decay at ``start_step``."""
        if start_step < 0:
            raise ValueError(f"start_step must be non-negative, got {start_step}")
        if cooldown_steps <= 0:
            raise ValueError(f"cooldown_steps must be positive, got {cooldown_steps}")
        return cls(
            WSDScheduleConfig(
                total_steps=start_step + cooldown_steps,
                warmup_steps=0,
                decay_steps=cooldown_steps,
                min_lr_ratio=min_lr_ratio,
                decay_type=decay_type,
                qat_warmup_steps=0,
                l1_target_weight=l1_target_weight,
                l1_warmup_start_step=0,
                l1_ramp_steps=0,
            )
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "config" in state:
            self.config = WSDScheduleConfig(**state["config"])
        self.last_step = int(state.get("last_step", -1))

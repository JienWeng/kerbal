"""Hard wall-clock, step, and Colab Compute Unit (CU) budget guard."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class BudgetConfig:
    """Hard execution budget limits for training and autoresearch runs."""

    max_steps: int | None = None
    max_minutes: float | None = None
    max_cu: float | None = None
    cu_per_hour: float = 1.96
    safety_margin_seconds: float = 0.0
    colab_unassign_on_exit: bool = False
    drive_sync_dir: str | None = None

    def __post_init__(self) -> None:
        if self.max_steps is not None and self.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative or None, got {self.max_steps}")
        if self.max_minutes is not None and self.max_minutes < 0:
            raise ValueError(f"max_minutes must be non-negative or None, got {self.max_minutes}")
        if self.max_cu is not None and self.max_cu < 0:
            raise ValueError(f"max_cu must be non-negative or None, got {self.max_cu}")
        if self.cu_per_hour < 0:
            raise ValueError(f"cu_per_hour must be non-negative, got {self.cu_per_hour}")
        if self.safety_margin_seconds < 0:
            raise ValueError(
                f"safety_margin_seconds must be non-negative, got {self.safety_margin_seconds}"
            )


@dataclass(frozen=True)
class BudgetStopReason:
    """Evaluation snapshot returned by :meth:`BudgetGuard.check`."""

    should_stop: bool
    reason: str | None
    elapsed_seconds: float
    estimated_cu: float
    steps_completed: int


def unassign_colab_runtime() -> bool:
    """Release the active Google Colab runtime when running inside Colab."""
    try:
        from google.colab import runtime  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("Colab runtime module unavailable; skipping runtime.unassign().")
        return False

    try:
        runtime.unassign()
        return True
    except Exception as exc:
        logger.warning("runtime.unassign() failed: %s", exc)
        return False


def sync_to_drive(src_path: str | Path, drive_dir: str | Path) -> Path:
    """Atomically copy a checkpoint or artifact into ``drive_dir``."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"Cannot sync missing path to Drive: {src}")
    dest_dir = Path(drive_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    dest = dest_dir / src.name
    tmp = dest_dir / f".{src.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)
    return dest


class BudgetGuard:
    """Tracks elapsed steps/time/CU and triggers clean save, sync, and exit hooks."""

    def __init__(
        self,
        config: BudgetConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        on_save_checkpoint: Callable[[str], Path | None] | None = None,
        on_unassign: Callable[[], bool] | None = None,
        install_signal_handlers: bool = False,
    ) -> None:
        self.config = config
        self._clock = clock
        self._on_save_checkpoint = on_save_checkpoint
        self._on_unassign = on_unassign or unassign_colab_runtime
        self._install_signal_handlers = install_signal_handlers

        self._start_time: float | None = None
        self._signal_reason: str | None = None
        self._graceful_stop_triggered = False
        self._last_saved_path: Path | None = None
        self._prev_handlers: dict[int, Any] = {}
        self.stop_reason: str | None = None

    def start(self) -> None:
        """Start (or reset) the budget timer."""
        self._start_time = float(self._clock())
        self._signal_reason = None
        self._graceful_stop_triggered = False
        self._last_saved_path = None
        self.stop_reason = None

    def elapsed_seconds(self) -> float:
        if self._start_time is None:
            return 0.0
        return max(0.0, float(self._clock()) - self._start_time)

    def estimated_cu(self, elapsed_seconds: float | None = None) -> float:
        elapsed = self.elapsed_seconds() if elapsed_seconds is None else max(0.0, elapsed_seconds)
        return (elapsed / 3600.0) * float(self.config.cu_per_hour)

    def check(self, steps_completed: int) -> BudgetStopReason:
        """Check all configured stop conditions and return a ``BudgetStopReason``."""
        elapsed = self.elapsed_seconds()
        effective = elapsed + float(self.config.safety_margin_seconds)
        est_cu = self.estimated_cu(elapsed)
        effective_cu = (effective / 3600.0) * float(self.config.cu_per_hour)

        reason: str | None = None
        if self._signal_reason is not None:
            reason = self._signal_reason
        elif self.config.max_steps is not None and steps_completed >= self.config.max_steps:
            reason = f"max_steps={self.config.max_steps}"
        elif self.config.max_minutes is not None and effective >= self.config.max_minutes * 60.0:
            reason = f"max_minutes={self.config.max_minutes}"
        elif self.config.max_cu is not None and effective_cu >= self.config.max_cu:
            reason = f"max_cu={self.config.max_cu}"

        if reason is not None:
            self.stop_reason = reason
        return BudgetStopReason(
            should_stop=reason is not None,
            reason=reason,
            elapsed_seconds=elapsed,
            estimated_cu=est_cu,
            steps_completed=int(steps_completed),
        )

    def trigger_graceful_stop(self, reason: str) -> Path | None:
        """Idempotently invoke checkpoint save callback and optional Drive sync."""
        self.stop_reason = reason
        if self._graceful_stop_triggered:
            return self._last_saved_path
        self._graceful_stop_triggered = True

        saved_path: Path | None = None
        if self._on_save_checkpoint is not None:
            result = self._on_save_checkpoint(reason)
            if result is not None:
                saved_path = Path(result)
                self._last_saved_path = saved_path

        if saved_path is not None and self.config.drive_sync_dir:
            sync_to_drive(saved_path, self.config.drive_sync_dir)

        return saved_path

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"SIG{signum}"
        self._signal_reason = f"signal:{name}"

    def _install_handlers(self) -> None:
        if not self._install_signal_handlers:
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):
                # Non-main thread or unsupported platform.
                pass

    def _restore_handlers(self) -> None:
        for sig, handler in self._prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()

    def __enter__(self) -> BudgetGuard:
        self.start()
        self._install_handlers()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        try:
            self._restore_handlers()
        finally:
            if self.config.colab_unassign_on_exit:
                self._on_unassign()
        return False

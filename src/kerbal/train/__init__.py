"""Kerbal training stack: Muon+AdamW, WSD scheduler, BudgetGuard, pretrain & SFT."""

from kerbal.train.budget_guard import (
    BudgetConfig,
    BudgetGuard,
    BudgetStopReason,
    sync_to_drive,
    unassign_colab_runtime,
)
from kerbal.train.muon import MuonAdamW, newton_schulz_5, partition_parameters
from kerbal.train.scheduler import ScheduleState, WSDScheduleConfig, WSDScheduler
from kerbal.train.sft import (
    IGNORE_INDEX,
    SFTConfig,
    SFTDataset,
    SFTTrainer,
    collate_sft_batch,
    format_chat_and_mask,
    load_sft_records,
    normalize_messages,
)
from kerbal.train.trainer import (
    KerbalTrainer,
    LiveVitals,
    PretrainConfig,
    compute_distillation_loss,
)
from kerbal.train.xla_utils import (
    get_xla_device,
    has_xla,
    is_xla_device,
    resolve_device,
    state_dict_to_cpu,
    xla_sync,
)

__all__ = [
    "IGNORE_INDEX",
    "BudgetConfig",
    "BudgetGuard",
    "BudgetStopReason",
    "KerbalTrainer",
    "LiveVitals",
    "MuonAdamW",
    "PretrainConfig",
    "SFTConfig",
    "SFTDataset",
    "SFTTrainer",
    "ScheduleState",
    "WSDScheduleConfig",
    "WSDScheduler",
    "collate_sft_batch",
    "compute_distillation_loss",
    "format_chat_and_mask",
    "get_xla_device",
    "has_xla",
    "is_xla_device",
    "load_sft_records",
    "newton_schulz_5",
    "normalize_messages",
    "partition_parameters",
    "resolve_device",
    "state_dict_to_cpu",
    "sync_to_drive",
    "unassign_colab_runtime",
    "xla_sync",
]

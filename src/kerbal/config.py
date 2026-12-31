"""Configuration dataclasses and YAML loaders for Kerbal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DATA_MIX: dict[str, float] = {
    "starcoder2": 0.50,
    "fineweb_edu": 0.35,
    "finemath": 0.15,
}


def _coerce_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"Expected boolean for {name}, got {value!r}")


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"Expected integer for {name}, got bool {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value.strip())
    raise ValueError(f"Expected integer for {name}, got {value!r}")


def _coerce_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"Expected float for {name}, got bool {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # Handles PyYAML 1.1 strings such as "1e-5" without decimal point.
        return float(value.strip())
    raise ValueError(f"Expected float for {name}, got {value!r}")


def _coerce_fields(
    raw: dict[str, Any],
    *,
    int_fields: set[str] = frozenset(),  # type: ignore[assignment]
    opt_int_fields: set[str] = frozenset(),  # type: ignore[assignment]
    float_fields: set[str] = frozenset(),  # type: ignore[assignment]
    bool_fields: set[str] = frozenset(),  # type: ignore[assignment]
    allowed_fields: set[str] = frozenset(),  # type: ignore[assignment]
    cls_name: str = "Config",
) -> dict[str, Any]:
    unknown = set(raw.keys()) - allowed_fields
    if unknown:
        raise ValueError(f"Unknown fields for {cls_name}: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in opt_int_fields:
            out[k] = None if v is None else _coerce_int(v, f"{cls_name}.{k}")
        elif k in int_fields:
            out[k] = _coerce_int(v, f"{cls_name}.{k}")
        elif k in float_fields:
            out[k] = _coerce_float(v, f"{cls_name}.{k}")
        elif k in bool_fields:
            out[k] = _coerce_bool(v, f"{cls_name}.{k}")
        else:
            out[k] = v
    return out


PRESET_CONFIG_FILES: dict[str, str] = {
    "nano_150m": "nano_150m.yaml",
    "mini_500m": "mini_500m.yaml",
    "base_1_5b": "base_1_5b.yaml",
}


def resolve_config_path(path: str | Path) -> Path:
    """Resolve a YAML config path or preset shorthand (e.g. ``nano-150m``)."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate

    raw_key = str(path).strip().lower()
    for suffix in (".yaml", ".yml"):
        if raw_key.endswith(suffix):
            raw_key = raw_key[: -len(suffix)]
            break
    normalized = raw_key.replace("-", "_").replace(".", "_")
    preset_file = PRESET_CONFIG_FILES.get(normalized)
    if preset_file is not None:
        repo_configs = Path(__file__).resolve().parents[2] / "configs" / preset_file
        if repo_configs.is_file():
            return repo_configs
        cwd_configs = Path("configs") / preset_file
        if cwd_configs.is_file():
            return cwd_configs

    return candidate


def _read_yaml_dict(path: str | Path) -> dict[str, Any]:
    resolved = resolve_config_path(path)
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")
    return data


@dataclass
class ModelConfig:
    """Architecture configuration for a Kerbal hybrid model."""

    name: str = "nano-150m"
    vocab_size: int = 32768
    eos_token_id: int | None = None
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    deltanet_ratio: int = 3
    deltanet_chunk_size: int = 64
    ffn_hidden: int = 2048
    max_seq_len: int = 32768
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    use_bitlinear: bool = True
    bitlinear_group_size: int | None = 128
    relu2_l1_weight: float = 1e-5

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.eos_token_id is not None and not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(
                f"eos_token_id must be in [0, {self.vocab_size}), got {self.eos_token_id}"
            )
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0 or self.n_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("n_heads, n_kv_heads, and head_dim must be positive")
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if self.ffn_hidden <= 0 or self.ffn_hidden % 64 != 0:
            raise ValueError(
                f"ffn_hidden must be a positive multiple of 64 for BP2/T5 packing, "
                f"got {self.ffn_hidden}"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.deltanet_ratio < 0:
            raise ValueError(f"deltanet_ratio must be >= 0, got {self.deltanet_ratio}")
        if self.deltanet_chunk_size <= 0:
            raise ValueError(
                f"deltanet_chunk_size must be positive, got {self.deltanet_chunk_size}"
            )
        if self.bitlinear_group_size is not None and self.bitlinear_group_size <= 0:
            raise ValueError(
                f"bitlinear_group_size must be positive or None, got {self.bitlinear_group_size}"
            )
        if self.eos_token_id is not None and self.eos_token_id < 0:
            raise ValueError(
                f"eos_token_id must be non-negative or None, got {self.eos_token_id}"
            )

    def layer_types(self) -> list[str]:
        """Return per-layer mixer type: 'gqa' every (deltanet_ratio + 1)th layer, else 'deltanet'."""
        period = self.deltanet_ratio + 1
        return ["gqa" if (i + 1) % period == 0 else "deltanet" for i in range(self.n_layers)]

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelConfig:
        """Construct ``ModelConfig`` from a dictionary with type coercion."""
        coerced = _coerce_fields(
            d,
            int_fields={
                "vocab_size",
                "d_model",
                "n_layers",
                "n_heads",
                "n_kv_heads",
                "head_dim",
                "deltanet_ratio",
                "deltanet_chunk_size",
                "ffn_hidden",
                "max_seq_len",
            },
            opt_int_fields={"bitlinear_group_size", "eos_token_id"},
            float_fields={"rope_theta", "rms_norm_eps", "relu2_l1_weight"},
            bool_fields={"tie_word_embeddings", "use_bitlinear"},
            allowed_fields=set(cls.__dataclass_fields__.keys()),
            cls_name="ModelConfig",
        )
        return cls(**coerced)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load ``ModelConfig`` from a flat YAML file or one with a ``model:`` section."""
        raw = _read_yaml_dict(path)
        section = raw["model"] if "model" in raw and isinstance(raw["model"], dict) else raw
        return cls.from_dict(section)


@dataclass
class TrainConfig:
    """Training hyperparameters and schedule configuration for Kerbal."""

    data_mix: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_DATA_MIX))
    seq_len: int = 2048
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    muon_lr: float = 2e-2
    adamw_lr: float = 3e-4
    weight_decay: float = 0.01
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    warmup_steps: int = 200
    stable_steps: int = 4000
    decay_steps: int = 800
    qat_warmup_steps: int = 100
    relu2_l1_weight: float = 1e-5
    grad_clip: float = 1.0
    max_steps: int = 5000
    max_minutes: float = 60.0
    checkpoint_every: int = 500
    eval_every: int = 250
    out_dir: str = "out"
    drive_sync_dir: str | None = None
    cloud_sync_cmd: str | None = None
    seed: int = 42
    compile_model: bool = False
    compile_teacher: bool = False
    grad_checkpointing: bool = False
    lm_head_chunk_size: int | None = 1024
    anneal_manifest: str | None = None
    anneal_start_step: int | None = None
    anneal_seq_len: int | None = None
    teacher_checkpoint: str | None = None
    teacher_model: str | None = None
    distill_alpha: float = 0.5
    distill_temp: float = 2.0
    distill_topk: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        """Construct ``TrainConfig`` from a dictionary with type coercion."""
        coerced = _coerce_fields(
            d,
            int_fields={
                "seq_len",
                "micro_batch_size",
                "grad_accum_steps",
                "muon_ns_steps",
                "warmup_steps",
                "stable_steps",
                "decay_steps",
                "qat_warmup_steps",
                "max_steps",
                "checkpoint_every",
                "eval_every",
                "seed",
            },
            opt_int_fields={
                "anneal_start_step",
                "anneal_seq_len",
                "distill_topk",
                "lm_head_chunk_size",
            },
            float_fields={
                "muon_lr",
                "adamw_lr",
                "weight_decay",
                "muon_momentum",
                "relu2_l1_weight",
                "grad_clip",
                "max_minutes",
                "distill_alpha",
                "distill_temp",
            },
            bool_fields={"compile_model", "compile_teacher", "grad_checkpointing"},
            allowed_fields=set(cls.__dataclass_fields__.keys()),
            cls_name="TrainConfig",
        )
        if "data_mix" in coerced:
            if not isinstance(coerced["data_mix"], dict):
                raise ValueError("TrainConfig.data_mix must be a mapping")
            coerced["data_mix"] = {
                str(k): _coerce_float(v, f"TrainConfig.data_mix.{k}")
                for k, v in coerced["data_mix"].items()
            }
        return cls(**coerced)


@dataclass
class InferConfig:
    """Packed inference and decoding configuration for Kerbal."""

    checkpoint_path: str = ""
    pack_format: str = "T5_160"
    runtime_format: str = "BP2_200"
    max_seq_len: int = 32768
    max_batch_size: int = 1
    use_cuda_graph: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 256

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InferConfig:
        """Construct ``InferConfig`` from a dictionary with type coercion."""
        coerced = _coerce_fields(
            d,
            int_fields={"max_seq_len", "max_batch_size", "max_new_tokens"},
            float_fields={"temperature", "top_p"},
            bool_fields={"use_cuda_graph"},
            allowed_fields=set(cls.__dataclass_fields__.keys()),
            cls_name="InferConfig",
        )
        return cls(**coerced)


def load_config(path: str | Path) -> tuple[ModelConfig, TrainConfig, InferConfig]:
    """Load ``(ModelConfig, TrainConfig, InferConfig)`` from a YAML file."""
    raw = _read_yaml_dict(path)
    model_raw = raw.get("model") or {}
    train_raw = raw.get("train") or {}
    infer_raw = raw.get("infer") or {}
    if not isinstance(model_raw, dict):
        raise TypeError(f"Expected mapping for 'model' section in {path}")
    if not isinstance(train_raw, dict):
        raise TypeError(f"Expected mapping for 'train' section in {path}")
    if not isinstance(infer_raw, dict):
        raise TypeError(f"Expected mapping for 'infer' section in {path}")
    return (
        ModelConfig.from_dict(model_raw),
        TrainConfig.from_dict(train_raw),
        InferConfig.from_dict(infer_raw),
    )

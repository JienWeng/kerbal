"""Supervised fine-tuning (SFT) trainer with strict assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from kerbal.data.prepare_shards import load_tokenizer
from kerbal.train.budget_guard import BudgetConfig, BudgetGuard, sync_to_drive
from kerbal.train.muon import MuonAdamW
from kerbal.train.scheduler import WSDScheduleConfig, WSDScheduler
from kerbal.train.trainer import _atomic_torch_save, _autocast_ctx, resolve_device, set_global_seed
from kerbal.train.xla_utils import is_xla_device, state_dict_to_cpu, xla_sync

ROLE_PREFIXES: dict[str, str] = {
    "system": "<|system|>\n",
    "user": "<|user|>\n",
    "assistant": "<|assistant|>\n",
}
TURN_END_MARKER = "<|eos|>\n"
IGNORE_INDEX = -100
DEFAULT_HF_SFT_DATASET = "HuggingFaceTB/smol-smoltalk"


def normalize_messages(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """Normalize SmolTalk, Tulu-3, ShareGPT, or prompt/response records to chat turns."""
    out: list[dict[str, str]] = []
    if "messages" in record and isinstance(record["messages"], Sequence):
        for msg in record["messages"]:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "")).strip().lower()
            if role in ("human", "instruction"):
                role = "user"
            elif role in ("gpt", "bot", "model"):
                role = "assistant"
            if role not in ("system", "user", "assistant"):
                continue
            content = str(msg.get("content", ""))
            out.append({"role": role, "content": content})
        return out

    if "conversations" in record and isinstance(record["conversations"], Sequence):
        for msg in record["conversations"]:
            if not isinstance(msg, Mapping):
                continue
            raw_role = str(msg.get("from", msg.get("role", ""))).strip().lower()
            if raw_role in ("human", "user"):
                role = "user"
            elif raw_role in ("gpt", "assistant", "model"):
                role = "assistant"
            elif raw_role == "system":
                role = "system"
            else:
                continue
            content = str(msg.get("value", msg.get("content", "")))
            out.append({"role": role, "content": content})
        return out

    if "prompt" in record and "response" in record:
        if record.get("system"):
            out.append({"role": "system", "content": str(record["system"])})
        out.append({"role": "user", "content": str(record["prompt"])})
        out.append({"role": "assistant", "content": str(record["response"])})
        return out

    raise ValueError(f"Unsupported SFT record schema keys: {sorted(record.keys())}")


def _resolve_eos_id(tokenizer: Any) -> int:
    """Dynamically resolve the EOS token ID from a tokenizer (never hardcode eos_id=1)."""
    for attr in ("eos_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            return int(val)
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(token_to_id):
        for candidate in ("<|eos|>", "<|endoftext|>", "</s>"):
            val = token_to_id(candidate)
            if val is not None:
                return int(val)
    raise ValueError(
        "Could not resolve EOS token ID from tokenizer; expected 'eos_id', "
        "'eos_token_id', or token_to_id('<|eos|>')."
    )


def _encode_chat_tokens_and_mask(
    messages: Sequence[Mapping[str, str]],
    tokenizer: Any,
    *,
    append_end_token: bool = True,
) -> tuple[list[int], list[bool]]:
    """Encode chat messages into unshifted token IDs and an assistant-only boolean mask."""
    tokens: list[int] = []
    is_assistant: list[bool] = []

    bos_id = getattr(tokenizer, "bos_id", None)
    if bos_id is not None:
        tokens.append(int(bos_id))
        is_assistant.append(False)

    for msg in messages:
        role = str(msg["role"]).strip().lower()
        content = str(msg.get("content", ""))
        prefix = ROLE_PREFIXES.get(role)
        if prefix is None:
            continue

        prefix_ids = [int(t) for t in tokenizer.encode(prefix)]
        content_ids = [int(t) for t in tokenizer.encode(content)]
        end_ids = [int(t) for t in tokenizer.encode(TURN_END_MARKER)] if append_end_token else []

        if role == "assistant":
            tokens.extend(prefix_ids)
            is_assistant.extend([False] * len(prefix_ids))
            tokens.extend(content_ids)
            is_assistant.extend([True] * len(content_ids))
            if end_ids:
                tokens.extend(end_ids)
                is_assistant.extend([True] * len(end_ids))
        else:
            tokens.extend(prefix_ids)
            is_assistant.extend([False] * len(prefix_ids))
            tokens.extend(content_ids)
            is_assistant.extend([False] * len(content_ids))
            if end_ids:
                tokens.extend(end_ids)
                is_assistant.extend([False] * len(end_ids))

    return tokens, is_assistant


def format_chat_and_mask(
    messages: Sequence[Mapping[str, str]],
    tokenizer: Any,
    *,
    max_seq_len: int = 2048,
    append_end_token: bool = True,
) -> tuple[list[int], list[int]]:
    """Format chat turns and mask loss strictly to ``<|assistant|>`` reply tokens.

    System turns, user turns, and ``<|assistant|>\\n`` headers are masked to
    ``-100`` BEFORE applying the causal LM shift ``input_ids = tokens[:-1]``,
    ``labels = tokens[1:]``. Thus the final token of ``<|assistant|>\\n``
    predicts the first assistant reply token.
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    tokens, is_assistant = _encode_chat_tokens_and_mask(
        messages, tokenizer, append_end_token=append_end_token
    )

    limit = max_seq_len + 1
    if len(tokens) > limit:
        tokens = tokens[:limit]
        is_assistant = is_assistant[:limit]

    if len(tokens) < 2:
        raise ValueError("Formatted conversation produced fewer than 2 tokens.")

    input_ids = tokens[:-1]
    labels = [
        tok if mask else IGNORE_INDEX
        for tok, mask in zip(tokens[1:], is_assistant[1:])
    ]
    return input_ids, labels


def iter_sft_records(
    source: str | Path,
    *,
    max_samples: int | None = None,
    split: str = "train",
    hf_name: str | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Lazily stream chat records from local ``.jsonl``, shortcut name, or HF dataset ID."""
    src_str = str(source)
    p = Path(src_str)
    yielded = 0

    if p.is_file():
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                yield normalize_messages(obj)
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return
        return

    dataset_map: dict[str, tuple[str, str | None]] = {
        "smol-smoltalk": ("HuggingFaceTB/smol-smoltalk", None),
        "smoltalk": ("HuggingFaceTB/smoltalk", "all"),
        "tulu3": ("allenai/tulu-3-sft-mixture", None),
    }
    key = src_str.lower()
    if key in dataset_map:
        hf_path, default_name = dataset_map[key]
        resolved_name = hf_name if hf_name is not None else default_name
    elif "/" in src_str:
        hf_path = src_str
        resolved_name = hf_name
    else:
        raise FileNotFoundError(
            f"SFT source {source!r} is neither an existing file, an HF repo ID, nor one of "
            f"{sorted(dataset_map)}."
        )

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Loading SFT dataset {source!r} requires the 'datasets' package."
        ) from exc

    ds = load_dataset(hf_path, name=resolved_name, split=split, streaming=True)
    for row in ds:
        yield normalize_messages(row)
        yielded += 1
        if max_samples is not None and yielded >= max_samples:
            return


def load_sft_records(
    source: str | Path,
    *,
    max_samples: int | None = None,
    split: str = "train",
    hf_name: str | None = None,
) -> list[list[dict[str, str]]]:
    """Load chat records from local ``.jsonl``, shortcut name, or Hugging Face dataset ID."""
    return list(
        iter_sft_records(source, max_samples=max_samples, split=split, hf_name=hf_name)
    )


class SFTDataset(Dataset[tuple[list[int], list[int]]]):
    """In-memory tokenized chat SFT dataset with assistant-only loss masking."""

    def __init__(
        self,
        conversations: Sequence[Sequence[Mapping[str, str]]],
        tokenizer: Any,
        *,
        max_seq_len: int = 2048,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for conv in conversations:
            input_ids, labels = format_chat_and_mask(conv, tokenizer, max_seq_len=max_seq_len)
            self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


class PackedSFTDataset(IterableDataset[tuple[list[int], list[int]]]):
    """Streaming constant-length packed SFT dataset with assistant-only loss masking.

    Packs multiple chat conversations (separated by the tokenizer's dynamic EOS ID)
    into exact ``max_seq_len`` blocks, eliminating pad waste and enabling static-shape
    ``torch.compile`` on CUDA and XLA on TPU. Accepts either an iterable of
    conversations or a zero-argument factory returning a fresh streaming iterator.
    """

    def __init__(
        self,
        conversations: (
            Iterable[Sequence[Mapping[str, str]]]
            | Callable[[], Iterable[Sequence[Mapping[str, str]]]]
        ),
        tokenizer: Any,
        *,
        max_seq_len: int = 2048,
        eos_id: int | None = None,
        pad_id: int | None = None,
        append_end_token: bool = True,
        drop_remainder: bool = True,
        drop_all_masked: bool = True,
        shuffle_buffer_size: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        self._conversations = conversations
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.eos_id = int(eos_id) if eos_id is not None else _resolve_eos_id(tokenizer)
        self.pad_id = int(pad_id) if pad_id is not None else int(getattr(tokenizer, "pad_id", 0))
        self.append_end_token = bool(append_end_token)
        self.drop_remainder = bool(drop_remainder)
        self.drop_all_masked = bool(drop_all_masked)
        self.shuffle_buffer_size = max(0, int(shuffle_buffer_size))
        self.seed = int(seed)
        self._epoch = 0

    def _open_stream(self) -> Iterator[Sequence[Mapping[str, str]]]:
        src = self._conversations() if callable(self._conversations) else self._conversations
        if self.shuffle_buffer_size <= 1:
            yield from src
            return
        rng = random.Random(self.seed + self._epoch)
        buf: list[Sequence[Mapping[str, str]]] = []
        for conv in src:
            buf.append(conv)
            if len(buf) >= self.shuffle_buffer_size:
                idx = rng.randrange(len(buf))
                buf[idx], buf[-1] = buf[-1], buf[idx]
                yield buf.pop()
        rng.shuffle(buf)
        yield from buf

    def __iter__(self) -> Iterator[tuple[list[int], list[int]]]:
        self._epoch += 1
        buf_tokens: list[int] = []
        buf_mask: list[bool] = []
        window = self.max_seq_len + 1
        yielded = 0

        for conv in self._open_stream():
            tokens, is_assistant = _encode_chat_tokens_and_mask(
                conv, self.tokenizer, append_end_token=self.append_end_token
            )
            if not tokens:
                continue
            buf_tokens.extend(tokens)
            buf_mask.extend(is_assistant)
            # Separate packed conversations with the tokenizer's dynamic EOS ID
            # and mask it (False) so no loss leaks across conversation boundaries.
            buf_tokens.append(self.eos_id)
            buf_mask.append(False)

            while len(buf_tokens) >= window:
                block_tokens = buf_tokens[:window]
                block_mask = buf_mask[:window]
                del buf_tokens[: self.max_seq_len]
                del buf_mask[: self.max_seq_len]

                input_ids = block_tokens[:-1]
                labels = [
                    tok if m else IGNORE_INDEX
                    for tok, m in zip(block_tokens[1:], block_mask[1:])
                ]
                if self.drop_all_masked and all(lbl == IGNORE_INDEX for lbl in labels):
                    continue
                yielded += 1
                yield input_ids, labels

        if len(buf_tokens) >= 2 and (not self.drop_remainder or yielded == 0):
            input_ids = buf_tokens[:-1][: self.max_seq_len]
            labels = [
                tok if m else IGNORE_INDEX
                for tok, m in zip(buf_tokens[1:], buf_mask[1:])
            ][: self.max_seq_len]
            pad_len = self.max_seq_len - len(input_ids)
            if pad_len > 0:
                input_ids = input_ids + [self.pad_id] * pad_len
                labels = labels + [IGNORE_INDEX] * pad_len
            if not self.drop_all_masked or any(lbl != IGNORE_INDEX for lbl in labels):
                yield input_ids, labels


def collate_sft_batch(
    batch: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_id: int = 0,
    max_seq_len: int | None = None,
    pad_to_max_len: bool = False,
) -> tuple[Tensor, Tensor]:
    """Pad variable-length SFT examples (`input_ids` with ``pad_id``, `labels` with ``-100``)."""
    if not batch:
        raise ValueError("Cannot collate an empty SFT batch.")
    if pad_to_max_len and max_seq_len is not None:
        target_len = int(max_seq_len)
    else:
        target_len = max(len(x) for x, _y in batch)
        if max_seq_len is not None:
            target_len = min(target_len, int(max_seq_len))

    bsz = len(batch)
    input_ids = torch.full((bsz, target_len), int(pad_id), dtype=torch.long)
    labels = torch.full((bsz, target_len), IGNORE_INDEX, dtype=torch.long)

    for i, (inp, lbl) in enumerate(batch):
        length = min(len(inp), target_len)
        input_ids[i, :length] = torch.tensor(inp[:length], dtype=torch.long)
        labels[i, :length] = torch.tensor(lbl[:length], dtype=torch.long)
    return input_ids, labels


@dataclass
class SFTConfig:
    """Configuration for Kerbal chat/code instruction SFT."""

    output_dir: str = "out/sft"
    total_steps: int = 200
    warmup_steps: int = 20
    decay_steps: int = 40
    min_lr_ratio: float = 0.0
    decay_type: str = "cosine"
    muon_lr: float = 5e-3
    adamw_lr: float = 1e-4
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.01
    adamw_weight_decay: float = 0.01
    batch_size: int = 4
    max_seq_len: int = 2048
    pack_sequences: bool = True
    eval_interval: int = 0
    val_max_batches: int | None = None
    grad_accum_steps: int = 1
    grad_clip_norm: float = 1.0
    mixed_precision: str = "bf16"
    device: str = "auto"
    compile_model: bool = False
    grad_checkpointing: bool = False
    seed: int = 42
    max_steps: int | None = None
    max_minutes: float | None = None
    max_cu: float | None = None
    cu_per_hour: float = 1.96
    colab_unassign_on_exit: bool = False
    drive_sync_dir: str | None = None


class SFTTrainer:
    """Assistant-masked SFT trainer sharing ``MuonAdamW``, ``WSDScheduler``, and ``BudgetGuard``."""

    def __init__(
        self,
        model: nn.Module,
        dataset: Dataset[Any] | IterableDataset[Any],
        config: SFTConfig,
        *,
        val_dataset: Dataset[Any] | IterableDataset[Any] | None = None,
        pad_id: int = 0,
        optimizer: MuonAdamW | None = None,
        scheduler: WSDScheduler | None = None,
        budget_config: BudgetConfig | None = None,
        clock: Any | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self._is_xla = is_xla_device(self.device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        set_global_seed(config.seed)
        self.model = model.to(self.device)
        set_gc = getattr(self.model, "set_gradient_checkpointing", None)
        if callable(set_gc):
            set_gc(bool(config.grad_checkpointing))
        if config.compile_model and self.device.type == "cuda":
            self._forward_model: nn.Module = torch.compile(self.model)  # type: ignore[assignment]
        else:
            self._forward_model = self.model
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.pad_id = int(pad_id)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = optimizer or MuonAdamW.from_model(
            self.model,
            muon_lr=config.muon_lr,
            adamw_lr=config.adamw_lr,
            muon_momentum=config.muon_momentum,
            muon_weight_decay=config.muon_weight_decay,
            adamw_weight_decay=config.adamw_weight_decay,
        )
        self.scheduler = scheduler or WSDScheduler(
            WSDScheduleConfig(
                total_steps=config.total_steps,
                warmup_steps=config.warmup_steps,
                decay_steps=config.decay_steps,
                min_lr_ratio=config.min_lr_ratio,
                decay_type="cosine" if config.decay_type not in ("cosine", "linear") else config.decay_type,  # type: ignore[arg-type]
                qat_warmup_steps=0,
                l1_target_weight=0.0,
            )
        )
        self.step = 0
        self.loss_history: list[float] = []
        self.val_history: list[dict[str, float]] = []
        self.best_val_loss: float = math.inf

        b_cfg = budget_config or BudgetConfig(
            max_steps=config.max_steps if config.max_steps is not None else config.total_steps,
            max_minutes=config.max_minutes,
            max_cu=config.max_cu,
            cu_per_hour=config.cu_per_hour,
            colab_unassign_on_exit=config.colab_unassign_on_exit,
            drive_sync_dir=config.drive_sync_dir,
        )
        guard_kwargs: dict[str, Any] = {
            "on_save_checkpoint": lambda reason: self.save_checkpoint(f"sft_stop_{self.step}", reason=reason),
        }
        if clock is not None:
            guard_kwargs["clock"] = clock
        self.budget_guard = BudgetGuard(b_cfg, **guard_kwargs)

    def _masked_loss(self, input_ids: Tensor, labels: Tensor) -> Tensor:
        try:
            out = self._forward_model(input_ids, labels=labels)
        except TypeError:
            out = self._forward_model(input_ids)

        if isinstance(out, dict):
            logits = out.get("logits")
            if logits is not None:
                return F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
            loss = out.get("loss")
            if loss is not None:
                return loss
            raise ValueError("Model output dict must contain 'logits' or 'loss'.")
        return F.cross_entropy(
            out.reshape(-1, out.size(-1)).float(),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )

    def save_checkpoint(self, tag: str = "sft_latest", *, reason: str | None = None) -> Path:
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model_state = self.model.state_dict()
        opt_state = self.optimizer.state_dict()
        if self._is_xla:
            xla_sync()
            model_state = state_dict_to_cpu(model_state)
            opt_state = state_dict_to_cpu(opt_state)
        payload = {
            "step": self.step,
            "stop_reason": reason,
            "model": model_state,
            "optimizer": opt_state,
            "scheduler": self.scheduler.state_dict(),
            "sft_config": asdict(self.config),
        }
        saved = _atomic_torch_save(payload, ckpt_dir / f"{tag}.pt")
        latest = _atomic_torch_save(payload, ckpt_dir / "latest.pt")
        if self.config.drive_sync_dir:
            sync_to_drive(latest, self.config.drive_sync_dir)
        return saved

    def _build_loader(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
        *,
        shuffle: bool,
        drop_last_xla: bool,
    ) -> DataLoader[Any]:
        is_iterable = isinstance(dataset, IterableDataset)
        if is_iterable:
            eff_batch_size = max(1, int(self.config.batch_size))
            use_shuffle = False
            use_drop_last = bool(drop_last_xla and self._is_xla)
        else:
            ds_len = len(dataset)  # type: ignore[arg-type]
            eff_batch_size = min(int(self.config.batch_size), max(1, ds_len))
            use_shuffle = bool(shuffle)
            use_drop_last = bool(drop_last_xla and self._is_xla and ds_len >= eff_batch_size)
        return DataLoader(
            dataset,
            batch_size=eff_batch_size,
            shuffle=use_shuffle,
            drop_last=use_drop_last,
            collate_fn=lambda b: collate_sft_batch(
                b,
                pad_id=self.pad_id,
                max_seq_len=self.config.max_seq_len,
                pad_to_max_len=self._is_xla,
            ),
        )

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Evaluate on ``val_dataset``, log ``val_loss`` / ``val_ppl``, and save best checkpoint."""
        if self.val_dataset is None:
            return {}
        val_loader = self._build_loader(self.val_dataset, shuffle=False, drop_last_xla=False)
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        try:
            for batch_idx, (input_ids, labels) in enumerate(val_loader):
                if (
                    self.config.val_max_batches is not None
                    and batch_idx >= self.config.val_max_batches
                ):
                    break
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                active = int((labels != IGNORE_INDEX).sum().item())
                if active <= 0:
                    continue
                with _autocast_ctx(self.device, self.config.mixed_precision):
                    loss = self._masked_loss(input_ids, labels)
                total_loss += float(loss.item()) * active
                total_tokens += active
        finally:
            if was_training:
                self.model.train()

        if total_tokens <= 0:
            val_loss = math.nan
            val_ppl = math.nan
        else:
            val_loss = total_loss / float(total_tokens)
            val_ppl = math.exp(min(val_loss, 50.0))

        record = {
            "step": float(self.step),
            "val_loss": val_loss,
            "val_ppl": val_ppl,
        }
        self.val_history.append(record)
        metrics_path = self.output_dir / "sft_metrics.jsonl"
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

        if math.isfinite(val_loss) and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.save_checkpoint("best", reason=f"best_val_loss={val_loss:.4f}")

        return {"val_loss": val_loss, "val_ppl": val_ppl}

    def train(self) -> dict[str, Any]:
        """Run assistant-masked SFT under ``BudgetGuard``."""
        loader = self._build_loader(self.dataset, shuffle=True, drop_last_xla=True)
        data_iter = iter(loader)

        self.model.train()
        start = time.monotonic()
        stop_reason = "completed"
        last_eval_step = -1
        with self.budget_guard:
            while True:
                chk = self.budget_guard.check(self.step)
                if chk.should_stop:
                    stop_reason = chk.reason or "budget_exhausted"
                    self.budget_guard.trigger_graceful_stop(stop_reason)
                    break

                self.scheduler.apply(self.optimizer, self.step)
                self.optimizer.zero_grad(set_to_none=True)
                step_loss_t: Tensor | None = None
                for _ in range(self.config.grad_accum_steps):
                    try:
                        input_ids, labels = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        input_ids, labels = next(data_iter)

                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)
                    if not self._is_xla and not bool((labels != IGNORE_INDEX).any().item()):
                        continue
                    with _autocast_ctx(self.device, self.config.mixed_precision):
                        loss = self._masked_loss(input_ids, labels)
                        (loss / float(self.config.grad_accum_steps)).backward()
                    loss_det = loss.detach()
                    step_loss_t = loss_det if step_loss_t is None else step_loss_t + loss_det

                if self.config.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.optimizer.step()
                if self._is_xla:
                    xla_sync()
                self.step += 1
                step_loss = (
                    float(step_loss_t.item()) / float(self.config.grad_accum_steps)
                    if step_loss_t is not None
                    else 0.0
                )
                self.loss_history.append(step_loss)

                if (
                    self.val_dataset is not None
                    and self.config.eval_interval > 0
                    and self.step % self.config.eval_interval == 0
                ):
                    self.evaluate()
                    last_eval_step = self.step

        if self.val_dataset is not None and last_eval_step != self.step:
            self.evaluate()

        elapsed = max(1e-9, time.monotonic() - start)
        final_loss = self.loss_history[-1] if self.loss_history else math.nan
        summary: dict[str, Any] = {
            "stop_reason": stop_reason,
            "steps_completed": self.step,
            "final_loss": final_loss,
            "elapsed_seconds": elapsed,
            "estimated_cu": self.budget_guard.estimated_cu(elapsed),
        }
        if self.val_history:
            summary["val_loss"] = self.val_history[-1]["val_loss"]
            summary["val_ppl"] = self.val_history[-1]["val_ppl"]
            summary["best_val_loss"] = self.best_val_loss
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-sft",
        description="Run assistant-masked chat/code instruction SFT for Kerbal.",
    )
    parser.add_argument("--config", type=str, required=True, help="Model/train config path.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Local JSONL, shortcut ('smol-smoltalk', 'smoltalk', 'tulu3'), or HF dataset ID.",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_SFT_DATASET,
        help=f"Hugging Face SFT dataset repo ID used when --dataset is omitted (default: {DEFAULT_HF_SFT_DATASET}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split for Hugging Face SFT datasets (default: train).",
    )
    parser.add_argument(
        "--hf-config",
        type=str,
        default=None,
        help="Optional Hugging Face dataset subset/config name.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Pretrained .pt checkpoint to load.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path.")
    parser.add_argument("--output-dir", type=str, default="out/sft")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=1.96)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument(
        "--pack-sequences",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack conversations into constant-length max-seq-len blocks (default: enabled).",
    )
    parser.add_argument(
        "--val-split",
        type=str,
        default=None,
        help="Optional validation split: float ratio in (0, 1) or HF split name (e.g. 'test').",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=None,
        help="Optional maximum number of validation conversations.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=0,
        help="Run validation every N steps when a validation split is configured (0 = end only).",
    )
    parser.add_argument("--colab-unassign-on-exit", action="store_true")
    parser.add_argument("--drive-sync-dir", type=str, default=None)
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
        from kerbal.config import load_config  # type: ignore[import-not-found]
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "kerbal-sft CLI requires kerbal.config and kerbal.model.modeling_kerbal."
        ) from exc

    model_cfg, _train_cfg, _infer_cfg = load_config(args.config)
    model = KerbalForCausalLM(model_cfg)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)

    tokenizer = load_tokenizer(args.tokenizer, vocab_size=int(getattr(model_cfg, "vocab_size", 32000)))
    source = args.dataset if args.dataset is not None else args.hf_dataset

    val_ratio: float | None = None
    val_split_name: str | None = None
    if args.val_split is not None:
        try:
            parsed_ratio = float(args.val_split)
            if 0.0 < parsed_ratio < 1.0:
                val_ratio = parsed_ratio
            else:
                raise ValueError("--val-split float ratio must be strictly between 0 and 1.")
        except ValueError:
            val_split_name = str(args.val_split)

    val_dataset: Dataset[Any] | IterableDataset[Any] | None = None
    dataset: Dataset[Any] | IterableDataset[Any]
    if val_ratio is not None:
        all_records = load_sft_records(
            source,
            max_samples=args.max_samples,
            split=args.split,
            hf_name=args.hf_config,
        )
        rng = random.Random(args.seed)
        indices = list(range(len(all_records)))
        rng.shuffle(indices)
        n_val = max(1, round(len(all_records) * val_ratio))
        if args.val_samples is not None:
            n_val = min(n_val, int(args.val_samples))
        val_records = [all_records[i] for i in indices[:n_val]]
        train_records = [all_records[i] for i in indices[n_val:]] or val_records
        if args.pack_sequences:
            dataset = PackedSFTDataset(
                train_records, tokenizer, max_seq_len=args.max_seq_len, seed=args.seed
            )
            val_dataset = PackedSFTDataset(
                val_records, tokenizer, max_seq_len=args.max_seq_len, seed=args.seed
            )
        else:
            dataset = SFTDataset(train_records, tokenizer, max_seq_len=args.max_seq_len)
            val_dataset = SFTDataset(val_records, tokenizer, max_seq_len=args.max_seq_len)
    else:
        if args.pack_sequences:
            dataset = PackedSFTDataset(
                lambda: iter_sft_records(
                    source,
                    max_samples=args.max_samples,
                    split=args.split,
                    hf_name=args.hf_config,
                ),
                tokenizer,
                max_seq_len=args.max_seq_len,
                seed=args.seed,
            )
        else:
            records = load_sft_records(
                source,
                max_samples=args.max_samples,
                split=args.split,
                hf_name=args.hf_config,
            )
            dataset = SFTDataset(records, tokenizer, max_seq_len=args.max_seq_len)

        if val_split_name is not None:
            if args.pack_sequences:
                val_dataset = PackedSFTDataset(
                    lambda: iter_sft_records(
                        source,
                        max_samples=args.val_samples,
                        split=val_split_name,
                        hf_name=args.hf_config,
                    ),
                    tokenizer,
                    max_seq_len=args.max_seq_len,
                    seed=args.seed,
                )
            else:
                val_records = load_sft_records(
                    source,
                    max_samples=args.val_samples,
                    split=val_split_name,
                    hf_name=args.hf_config,
                )
                val_dataset = SFTDataset(val_records, tokenizer, max_seq_len=args.max_seq_len)

    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        pack_sequences=args.pack_sequences,
        eval_interval=args.eval_interval,
        max_steps=args.max_steps,
        max_minutes=args.max_minutes,
        max_cu=args.max_cu,
        cu_per_hour=args.cu_per_hour,
        colab_unassign_on_exit=args.colab_unassign_on_exit,
        drive_sync_dir=args.drive_sync_dir,
        device=args.device,
        compile_model=args.compile,
        grad_checkpointing=args.grad_checkpointing,
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model,
        dataset,
        sft_cfg,
        val_dataset=val_dataset,
        pad_id=int(getattr(tokenizer, "pad_id", 0)),
    )
    summary = trainer.train()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

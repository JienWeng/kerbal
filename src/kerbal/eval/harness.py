"""Evaluation harness: validation PPL, zero-shot multiple choice, and NIAH retrieval."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kerbal.data.dataloader import ShardDataLoader
from kerbal.data.prepare_shards import load_tokenizer
from kerbal.infer.engine import GenerationConfig, KerbalEngine

MCTask = Literal["hellaswag", "arc_easy", "piqa"]


def _forward_logits(model: nn.Module, input_ids: Tensor) -> Tensor:
    try:
        out = model(input_ids, cache=None)
    except TypeError:
        out = model(input_ids)
    if isinstance(out, dict):
        return out["logits"]
    return out


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    val_source: ShardDataLoader | str | Path,
    *,
    batch_size: int = 8,
    seq_len: int = 2048,
    max_batches: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Compute validation cross-entropy loss and perplexity over ``.bin`` val shards."""
    target_device = torch.device(device)
    owns_loader = False
    if isinstance(val_source, ShardDataLoader):
        loader = val_source
        if hasattr(loader, "reset"):
            loader.reset()
    else:
        loader = ShardDataLoader(
            val_source,
            split="val",
            batch_size=batch_size,
            seq_len=seq_len,
            shuffle=False,
            infinite=False,
            drop_last=False,
        )
        owns_loader = True

    was_training = model.training
    model.eval()
    model.to(target_device)

    total_nll = 0.0
    total_tokens = 0
    num_batches = 0
    try:
        for input_ids, labels in loader:
            if max_batches is not None and num_batches >= max_batches:
                break
            input_ids = input_ids.to(target_device)
            labels = labels.to(target_device)
            logits = _forward_logits(model, input_ids).float()
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            valid = int((labels != -100).sum().item())
            total_nll += float(loss_sum.item())
            total_tokens += valid
            num_batches += 1
    finally:
        if was_training:
            model.train()
        if owns_loader:
            loader.close()

    if total_tokens == 0:
        return {
            "val_loss": float("nan"),
            "val_ppl": float("nan"),
            "num_tokens": 0.0,
            "num_batches": float(num_batches),
        }

    mean_loss = total_nll / float(total_tokens)
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(20.0, mean_loss)),
        "num_tokens": float(total_tokens),
        "num_batches": float(num_batches),
    }


@dataclass(frozen=True)
class MultipleChoiceItem:
    """Single zero-shot multiple-choice evaluation item."""

    context: str
    choices: list[str]
    label: int


@torch.no_grad()
def score_choice_loglikelihood(
    model: nn.Module,
    context_ids: Sequence[int],
    choice_ids: Sequence[int],
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    """Return ``(sum_logprob, mean_logprob)`` strictly over ``choice_ids``."""
    if not choice_ids:
        return float("-inf"), float("-inf")
    if not context_ids:
        raise ValueError("context_ids must contain at least 1 token.")

    target_device = torch.device(device)
    full_ids = list(context_ids) + list(choice_ids)
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=target_device)
    tgt = torch.tensor(choice_ids, dtype=torch.long, device=target_device)

    logits = _forward_logits(model, inp).float()
    log_probs = F.log_softmax(logits[0], dim=-1)

    start = len(context_ids) - 1
    end = start + len(choice_ids)
    choice_lp = log_probs[start:end]
    token_scores = choice_lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    total_lp = float(token_scores.sum().item())
    mean_lp = total_lp / float(len(choice_ids))
    return total_lp, mean_lp


def load_mc_benchmark(
    task: MCTask,
    *,
    max_samples: int | None = None,
    local_jsonl: str | Path | None = None,
) -> list[MultipleChoiceItem]:
    """Load HellaSwag, ARC-Easy, or PIQA from local JSONL or Hugging Face ``datasets``."""
    items: list[MultipleChoiceItem] = []
    if local_jsonl is not None:
        with Path(local_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                items.append(
                    MultipleChoiceItem(
                        context=str(obj["context"]),
                        choices=[str(c) for c in obj["choices"]],
                        label=int(obj["label"]),
                    )
                )
                if max_samples is not None and len(items) >= max_samples:
                    break
        return items

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Loading benchmark {task!r} requires the 'datasets' package or --local-jsonl."
        ) from exc

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
        for row in ds:
            items.append(
                MultipleChoiceItem(
                    context=str(row["ctx"]),
                    choices=[str(e) for e in row["endings"]],
                    label=int(row["label"]),
                )
            )
            if max_samples is not None and len(items) >= max_samples:
                break
    elif task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", name="ARC-Easy", split="test", streaming=True)
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = [str(t) for t in row["choices"]["text"]]
            answer = str(row["answerKey"])
            if answer not in labels:
                continue
            items.append(
                MultipleChoiceItem(
                    context=f"Question: {row['question']}\nAnswer:",
                    choices=texts,
                    label=labels.index(answer),
                )
            )
            if max_samples is not None and len(items) >= max_samples:
                break
    elif task == "piqa":
        ds = load_dataset("ybisk/piqa", split="validation", streaming=True)
        for row in ds:
            items.append(
                MultipleChoiceItem(
                    context=str(row["goal"]),
                    choices=[str(row["sol1"]), str(row["sol2"])],
                    label=int(row["label"]),
                )
            )
            if max_samples is not None and len(items) >= max_samples:
                break
    else:
        raise ValueError(f"Unsupported multiple-choice task: {task!r}")

    return items


@torch.no_grad()
def evaluate_multiple_choice(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[MultipleChoiceItem],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate zero-shot multiple-choice accuracy and length-normalized accuracy."""
    if not items:
        return {"acc": 0.0, "acc_norm": 0.0, "num_items": 0.0}

    target_device = torch.device(device)
    was_training = model.training
    model.eval()
    model.to(target_device)

    correct_raw = 0
    correct_norm = 0
    try:
        for item in items:
            ctx_ids = [int(t) for t in tokenizer.encode(item.context)]
            if not ctx_ids:
                ctx_ids = [int(getattr(tokenizer, "bos_id", 1))]
            raw_scores: list[float] = []
            norm_scores: list[float] = []
            for choice in item.choices:
                ch_ids = [int(t) for t in tokenizer.encode(" " + choice)]
                if not ch_ids:
                    ch_ids = [int(getattr(tokenizer, "eos_id", 2))]
                total_lp, mean_lp = score_choice_loglikelihood(
                    model, ctx_ids, ch_ids, device=target_device
                )
                raw_scores.append(total_lp)
                norm_scores.append(mean_lp)

            pred_raw = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
            pred_norm = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
            if pred_raw == item.label:
                correct_raw += 1
            if pred_norm == item.label:
                correct_norm += 1
    finally:
        if was_training:
            model.train()

    n = float(len(items))
    return {
        "acc": float(correct_raw) / n,
        "acc_norm": float(correct_norm) / n,
        "num_items": n,
    }


def _build_haystack_prompt(
    tokenizer: Any,
    target_tokens: int,
    depth: float,
    passkey: str,
) -> list[int]:
    filler = " The quick brown fox observes distant mountains under clear skies."
    needle = f" Remember this secret passkey: {passkey}."
    query = " What is the secret passkey mentioned above? Passkey:"

    filler_ids = [int(t) for t in tokenizer.encode(filler)]
    needle_ids = [int(t) for t in tokenizer.encode(needle)]
    query_ids = [int(t) for t in tokenizer.encode(query)]
    if not filler_ids:
        filler_ids = [32]

    budget = max(0, int(target_tokens) - len(needle_ids) - len(query_ids))
    reps = (budget // len(filler_ids)) + 1
    hay_ids = (filler_ids * reps)[:budget]
    insert_at = max(0, min(len(hay_ids), int(round(len(hay_ids) * depth))))
    return hay_ids[:insert_at] + needle_ids + hay_ids[insert_at:] + query_ids


@torch.no_grad()
def evaluate_needle_in_haystack(
    engine: KerbalEngine,
    tokenizer: Any,
    *,
    context_lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    depths: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
    max_new_tokens: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Needle-in-a-Haystack passkey retrieval across ``context_lengths x depths``."""
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    hits = 0
    total = 0

    for ctx_len in context_lengths:
        for depth in depths:
            passkey = str(rng.randint(100000, 999999))
            prompt_ids = _build_haystack_prompt(tokenizer, int(ctx_len), float(depth), passkey)
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
            gen_cfg = GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                use_cuda_graph=engine.use_cuda_graph,
            )
            out_ids = engine.generate(inp, gen_config=gen_cfg)
            new_ids = out_ids[0, len(prompt_ids) :].tolist()
            reply = tokenizer.decode(new_ids)
            matched = passkey in reply
            hits += int(matched)
            total += 1
            results.append(
                {
                    "context_len": int(ctx_len),
                    "depth": float(depth),
                    "passkey": passkey,
                    "reply": reply,
                    "matched": bool(matched),
                }
            )

    return {
        "accuracy": (float(hits) / float(total)) if total > 0 else 0.0,
        "hits": hits,
        "total": total,
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal-eval",
        description="Run Kerbal perplexity, multiple-choice, and NIAH evaluations.",
    )
    parser.add_argument("--model", type=str, required=True, help="Path to .bitbin or .pt model.")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--val-dir", type=str, default=None, help="Directory with val .bin shards.")
    parser.add_argument("--tasks", type=str, default="ppl", help="Comma-separated: ppl,hellaswag,arc_easy,piqa,niah")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--niah-lengths", type=str, default="4096,8192,32768")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    tokenizer = load_tokenizer(args.tokenizer)
    if args.model.endswith(".bitbin"):
        engine = KerbalEngine.from_bitbin(args.model, tokenizer=tokenizer, device=device)
        model = engine.model
    else:
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]

        payload = torch.load(args.model, map_location=device, weights_only=False)
        model_cfg = payload.get("model_config") if isinstance(payload, dict) else None
        model = KerbalForCausalLM(model_cfg)
        model.load_state_dict(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)
        engine = KerbalEngine(model, tokenizer=tokenizer, model_config=model_cfg, device=device)

    report: dict[str, Any] = {}
    for task in [t.strip().lower() for t in args.tasks.split(",") if t.strip()]:
        if task == "ppl":
            if not args.val_dir:
                raise ValueError("--val-dir is required for task='ppl'.")
            report["ppl"] = evaluate_perplexity(
                model,
                args.val_dir,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                max_batches=args.max_batches,
                device=device,
            )
        elif task in ("hellaswag", "arc_easy", "piqa"):
            items = load_mc_benchmark(task, max_samples=args.max_samples)  # type: ignore[arg-type]
            report[task] = evaluate_multiple_choice(model, tokenizer, items, device=device)
        elif task == "niah":
            lengths = [int(x.strip()) for x in args.niah_lengths.split(",") if x.strip()]
            report["niah"] = evaluate_needle_in_haystack(
                engine, tokenizer, context_lengths=lengths
            )
        else:
            raise ValueError(f"Unknown eval task: {task!r}")

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

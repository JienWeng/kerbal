"""Unified Kerbal CLI: run, chat, serve, bench, export, prepare-data, train, sft, eval, autoresearch."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from kerbal.data.prepare_shards import load_tokenizer
from kerbal.infer.engine import GenerationConfig, KerbalEngine


def _build_chat_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    parts: list[str] = []
    for msg in messages:
        parts.append(f"<|{msg['role']}|>\n{msg['content']}<|eos|>\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def _resolve_eos_token_id(tokenizer: Any) -> int | None:
    """Resolve ``<|eos|>`` token ID via ``token_to_id`` with ``eos_id`` fallback."""
    if tokenizer is None:
        return None
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(token_to_id):
        tid = token_to_id("<|eos|>")
        if tid is not None:
            return int(tid)
    eos_id = getattr(tokenizer, "eos_id", None)
    return None if eos_id is None else int(eos_id)


def _cmd_chat(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kerbal chat",
        description="Interactive streaming chat REPL for a Kerbal .bitbin or .pt checkpoint.",
    )
    parser.add_argument("--model", type=str, required=True, help="Path to .bitbin or .pt model.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer file.")
    parser.add_argument("--system", type=str, default="You are Kerbal, a concise coding assistant.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args(argv)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    tokenizer = load_tokenizer(args.tokenizer)
    if args.model.endswith(".bitbin"):
        engine = KerbalEngine.from_bitbin(
            args.model,
            tokenizer=tokenizer,
            device=device,
            use_cuda_graph=not args.no_cuda_graph,
        )
    else:
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]

        payload = torch.load(args.model, map_location=device, weights_only=False)
        model_cfg = payload.get("model_config") if isinstance(payload, dict) else None
        model = KerbalForCausalLM(model_cfg)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        model.load_state_dict(state)
        engine = KerbalEngine(
            model=model,
            tokenizer=tokenizer,
            model_config=model_cfg,
            device=device,
            use_cuda_graph=not args.no_cuda_graph,
        )

    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    eos_token_id = _resolve_eos_token_id(tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=eos_token_id,
        use_cuda_graph=not args.no_cuda_graph,
    )
    print("Kerbal chat ready. Type /reset to clear history or /exit to quit.")
    while True:
        try:
            user_text = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text == "/exit":
            break
        if user_text == "/reset":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("Conversation cleared.")
            continue

        history.append({"role": "user", "content": user_text})
        prompt = _build_chat_prompt(history)
        print("assistant> ", end="", flush=True)
        reply_parts: list[str] = []
        for piece in engine.stream_text(prompt, gen_config=gen_cfg):
            if piece == "<|eos|>":
                break
            print(piece, end="", flush=True)
            reply_parts.append(piece)
        print()
        history.append({"role": "assistant", "content": "".join(reply_parts)})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal",
        description="Kerbal 1.58-bit Hybrid DeltaNet + GQA LLM toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", add_help=False, help="Run a Kerbal GGUF model via llama.cpp (local or HF).")
    sub.add_parser("chat", add_help=False, help="Interactive chat REPL.")
    sub.add_parser("serve", add_help=False, help="Local OpenAI + Ollama-compatible HTTP server.")
    sub.add_parser("bench", add_help=False, help="Benchmark .bitbin vs BF16 throughput & energy.")
    sub.add_parser("export", add_help=False, help="Export checkpoint to verified .bitbin.")
    sub.add_parser("export-gguf", add_help=False, help="Export checkpoint to GGUF v3 (TQ1_0/TQ2_0).")
    sub.add_parser(
        "export-hf",
        add_help=False,
        help="Export checkpoint to a self-contained Hugging Face directory.",
    )
    sub.add_parser("prepare-data", add_help=False, help="Build uint16 .bin shards and manifest.")
    sub.add_parser("train", add_help=False, help="Run Muon+AdamW WSD QAT pre-training.")
    sub.add_parser("sft", add_help=False, help="Run assistant-masked chat/code SFT.")
    sub.add_parser("eval", add_help=False, help="Run perplexity, MC, and NIAH evaluation.")
    sub.add_parser("autoresearch", add_help=False, help="Run budgeted nano-150M ablation sweep.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0

    cmd, rest = raw_argv[0], raw_argv[1:]
    if cmd == "run":
        from kerbal.infer.runner import main as sub_main

        return sub_main(rest)
    if cmd == "chat":
        return _cmd_chat(rest)
    if cmd == "serve":
        from kerbal.infer.server import main as sub_main

        return sub_main(rest)
    if cmd == "prepare-data":
        from kerbal.data.prepare_shards import main as sub_main

        return sub_main(rest)
    if cmd == "train":
        from kerbal.train.trainer import main as sub_main

        return sub_main(rest)
    if cmd == "sft":
        from kerbal.train.sft import main as sub_main

        return sub_main(rest)
    if cmd == "export":
        from kerbal.infer.exporter import main as sub_main

        return sub_main(rest)
    if cmd == "export-gguf":
        from kerbal.export.gguf import main as sub_main

        return sub_main(rest)
    if cmd == "export-hf":
        from kerbal.export.hf import main as sub_main

        return sub_main(rest)
    if cmd == "bench":
        from kerbal.eval.bench_e2e import main as sub_main

        return sub_main(rest)
    if cmd == "eval":
        from kerbal.eval.harness import main as sub_main

        return sub_main(rest)
    if cmd == "autoresearch":
        from kerbal.eval.autoresearch import main as sub_main

        return sub_main(rest)

    print(f"Unknown command: {cmd!r}", file=sys.stderr)
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

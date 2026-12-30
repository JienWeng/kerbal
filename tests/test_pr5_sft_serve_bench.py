"""Unit tests for PR #5: <|eos|> SFT/chat alignment, OpenAI+Ollama server, and SmolLM2 bench."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from kerbal.data.prepare_shards import FallbackTokenizer
from kerbal.infer.cli import _build_chat_prompt, _resolve_eos_token_id
from kerbal.infer.cli import build_parser as build_cli_parser
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.server import create_server
from kerbal.tokenizer.bpe32k import KerbalTokenizer
from kerbal.train.sft import (
    DEFAULT_HF_SFT_DATASET,
    IGNORE_INDEX,
    TURN_END_MARKER,
    format_chat_and_mask,
    load_sft_records,
)
from kerbal.train.sft import build_arg_parser as build_sft_parser


class _DeterministicScriptedLM(nn.Module):
    """Tiny scripted causal LM that emits a fixed sequence of token IDs, ending in EOS."""

    def __init__(self, vocab_size: int, scripted_ids: list[int], delay_s: float = 0.0) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.scripted_ids = list(scripted_ids)
        self.delay_s = float(delay_s)
        self._dummy = nn.Parameter(torch.zeros(1))
        self._step = 0
        self._prev_seq_len: int | None = None
        self.active_calls = 0
        self.max_concurrent_calls = 0
        self._counter_lock = threading.Lock()

    def forward(self, input_ids: Tensor, cache: Any | None = None) -> dict[str, Tensor]:
        with self._counter_lock:
            self.active_calls += 1
            self.max_concurrent_calls = max(self.max_concurrent_calls, self.active_calls)
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            bsz, seq_len = input_ids.shape
            is_continuation = self._prev_seq_len is not None and (
                seq_len == 1 or seq_len == self._prev_seq_len + 1
            )
            if not is_continuation:
                self._step = 0
            idx = min(self._step, len(self.scripted_ids) - 1)
            next_id = self.scripted_ids[idx]
            self._step += 1
            self._prev_seq_len = seq_len
            logits = torch.full((bsz, seq_len, self.vocab_size), -10.0, device=input_ids.device)
            logits[:, -1, next_id] = 10.0
            return {"logits": logits}
        finally:
            with self._counter_lock:
                self.active_calls -= 1


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


# ---------------------------------------------------------------------------
# (a) <|eos|> SFT formatting, assistant-only masking, and --hf-dataset support
# ---------------------------------------------------------------------------


def test_sft_turn_end_eos_marker_and_strict_assistant_masking_bpe32k() -> None:
    assert TURN_END_MARKER == "<|eos|>\n"
    tok = KerbalTokenizer.train_from_iterator(
        ["Hello world! Python code def add(a, b): return a + b"],
        vocab_size=300,
        min_frequency=1,
        use_fallback=True,
    )
    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id == 1

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hi."},
        {"role": "assistant", "content": "Hi!"},
    ]
    input_ids, labels = format_chat_and_mask(messages, tok, max_seq_len=256)
    assert len(input_ids) == len(labels)

    # Reconstruct exact token stream and mask.
    expected_tokens = [tok.bos_id]
    expected_mask = [False]
    for msg in messages:
        p_ids = tok.encode(f"<|{msg['role']}|>\n")
        c_ids = tok.encode(msg["content"])
        e_ids = tok.encode("<|eos|>\n")
        assert e_ids[0] == eos_id
        expected_tokens.extend(p_ids + c_ids + e_ids)
        if msg["role"] == "assistant":
            expected_mask.extend([False] * len(p_ids) + [True] * (len(c_ids) + len(e_ids)))
        else:
            expected_mask.extend([False] * (len(p_ids) + len(c_ids) + len(e_ids)))

    assert input_ids == expected_tokens[:-1]
    expected_labels = [
        t if m else IGNORE_INDEX for t, m in zip(expected_tokens[1:], expected_mask[1:])
    ]
    assert labels == expected_labels

    # Specifically verify <|eos|> is masked on system/user turns and unmasked on assistant turn.
    unmasked_eos_positions = [i for i, lbl in enumerate(labels) if lbl == eos_id]
    assert len(unmasked_eos_positions) == 1
    # All tokens before the assistant reply content must be masked (-100).
    first_active = next(i for i, lbl in enumerate(labels) if lbl != IGNORE_INDEX)
    assert all(lbl == IGNORE_INDEX for lbl in labels[:first_active])


def test_sft_cli_hf_dataset_defaults_and_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_sft_parser()
    args = parser.parse_args(["--config", "configs/nano_150m.yaml", "--max-samples", "32", "--max-minutes", "5"])
    assert args.dataset is None
    assert args.hf_dataset == DEFAULT_HF_SFT_DATASET == "HuggingFaceTB/smol-smoltalk"
    assert args.split == "train"
    assert args.max_samples == 32
    assert args.max_minutes == 5.0

    # Mock datasets.load_dataset to verify HF repo ID routing without network access.
    captured: dict[str, Any] = {}

    def _fake_load_dataset(path: str, name: str | None = None, split: str = "train", streaming: bool = False):
        captured["path"] = path
        captured["name"] = name
        captured["split"] = split
        captured["streaming"] = streaming
        return [
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "4"},
                ]
            },
        ]

    import datasets as hf_datasets

    monkeypatch.setattr(hf_datasets, "load_dataset", _fake_load_dataset)
    records = load_sft_records("HuggingFaceTB/smol-smoltalk", max_samples=1, split="train")
    assert captured == {
        "path": "HuggingFaceTB/smol-smoltalk",
        "name": None,
        "split": "train",
        "streaming": True,
    }
    assert len(records) == 1
    assert records[0][1] == {"role": "assistant", "content": "Hi there!"}


# ---------------------------------------------------------------------------
# (b) kerbal chat prompt format & EOS stop token wiring
# ---------------------------------------------------------------------------


def test_chat_prompt_format_and_eos_stop_token_wiring() -> None:
    prompt = _build_chat_prompt(
        [
            {"role": "system", "content": "You are Kerbal."},
            {"role": "user", "content": "Ping"},
            {"role": "assistant", "content": "Pong"},
            {"role": "user", "content": "Again"},
        ]
    )
    assert "<|end|>" not in prompt
    assert prompt == (
        "<|system|>\nYou are Kerbal.<|eos|>\n"
        "<|user|>\nPing<|eos|>\n"
        "<|assistant|>\nPong<|eos|>\n"
        "<|user|>\nAgain<|eos|>\n"
        "<|assistant|>\n"
    )

    bpe_tok = KerbalTokenizer.train_from_iterator(["hello world"], vocab_size=300, min_frequency=1, use_fallback=True)
    assert _resolve_eos_token_id(bpe_tok) == bpe_tok.token_to_id("<|eos|>") == 1

    fb_tok = FallbackTokenizer(vocab_size=512)
    assert _resolve_eos_token_id(fb_tok) == fb_tok.token_to_id("<|eos|>") == 2

    # Verify KerbalEngine halts immediately when EOS is emitted.
    reply_ids = bpe_tok.encode("OK") + [bpe_tok.token_to_id("<|eos|>")]
    model = _DeterministicScriptedLM(vocab_size=bpe_tok.vocab_size, scripted_ids=reply_ids)
    engine = KerbalEngine(model, tokenizer=bpe_tok, device="cpu", use_cuda_graph=False)
    gen_cfg = GenerationConfig(
        max_new_tokens=32,
        temperature=0.0,
        eos_token_id=_resolve_eos_token_id(bpe_tok),
        use_cuda_graph=False,
    )
    inp = torch.tensor([bpe_tok.encode(prompt)], dtype=torch.long)
    emitted = [int(t[0, 0].item()) for t in engine.generate_tokens(inp, gen_config=gen_cfg)]
    assert emitted == reply_ids

    # Verify 'serve' subcommand is registered on top-level CLI parser.
    cli_parser = build_cli_parser()
    parsed = cli_parser.parse_args(["serve"])
    assert parsed.command == "serve"


# ---------------------------------------------------------------------------
# (c) kerbal serve endpoints (OpenAI + Ollama, streaming & non-streaming)
# ---------------------------------------------------------------------------


@pytest.fixture()
def running_server():
    tok = KerbalTokenizer.train_from_iterator(
        ["Hello from Kerbal!"],
        vocab_size=300,
        min_frequency=1,
        use_fallback=True,
    )
    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id is not None
    scripted = tok.encode("Hi!") + [eos_id]
    model = _DeterministicScriptedLM(vocab_size=tok.vocab_size, scripted_ids=scripted, delay_s=0.005)
    engine = KerbalEngine(model, tokenizer=tok, device="cpu", use_cuda_graph=False)
    server = create_server(
        engine,
        host="127.0.0.1",
        port=0,
        model_name="kerbal-nano-150m",
        model_size=123456,
        model_format="bitbin",
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, model
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_serve_health_and_api_tags(running_server: tuple[str, _DeterministicScriptedLM]) -> None:
    base_url, _model = running_server

    status, _headers, body = _http_request(f"{base_url}/health")
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["status"] == "ok"
    assert data["model"] == "kerbal-nano-150m"

    status, _headers, body = _http_request(f"{base_url}/api/tags")
    assert status == 200
    tags = json.loads(body.decode("utf-8"))
    assert "models" in tags and len(tags["models"]) == 1
    assert tags["models"][0]["name"] == "kerbal-nano-150m"
    assert tags["models"][0]["size"] == 123456

    # Unknown route returns 404 JSON.
    status, _headers, _body = _http_request(f"{base_url}/does-not-exist")
    assert status == 404


def test_serve_openai_chat_completions_non_streaming_and_streaming(
    running_server: tuple[str, _DeterministicScriptedLM],
) -> None:
    base_url, _model = running_server

    # Non-streaming
    status, _headers, body = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 16,
        },
    )
    assert status == 200
    resp = json.loads(body.decode("utf-8"))
    assert resp["object"] == "chat.completion"
    assert resp["model"] == "kerbal-nano-150m"
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": "Hi!"}
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert resp["usage"]["completion_tokens"] > 0

    # Streaming SSE
    status, headers, body = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": 16,
        },
    )
    assert status == 200
    assert "text/event-stream" in headers.get("Content-Type", "")
    raw_text = body.decode("utf-8")
    events = [line for line in raw_text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(line[len("data: ") :]) for line in events[:-1]]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    streamed_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed_text == "Hi!"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_serve_ollama_api_chat_non_streaming_and_streaming(
    running_server: tuple[str, _DeterministicScriptedLM],
) -> None:
    base_url, _model = running_server

    # Non-streaming
    status, _headers, body = _http_request(
        f"{base_url}/api/chat",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 16},
        },
    )
    assert status == 200
    resp = json.loads(body.decode("utf-8"))
    assert resp["done"] is True
    assert resp["done_reason"] == "stop"
    assert resp["message"] == {"role": "assistant", "content": "Hi!"}
    assert resp["eval_count"] > 0

    # Streaming NDJSON
    status, headers, body = _http_request(
        f"{base_url}/api/chat",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "options": {"temperature": 0.0, "num_predict": 16},
        },
    )
    assert status == 200
    assert "application/x-ndjson" in headers.get("Content-Type", "")
    lines = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) >= 2
    assert all(not item["done"] for item in lines[:-1])
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "stop"
    streamed_text = "".join(item["message"]["content"] for item in lines[:-1])
    assert streamed_text == "Hi!"


def test_serve_thread_safe_concurrent_requests_and_validation(
    running_server: tuple[str, _DeterministicScriptedLM],
) -> None:
    base_url, model = running_server

    # Invalid payload returns 400.
    status, _headers, _body = _http_request(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={"model": "kerbal-nano-150m", "messages": []},
    )
    assert status == 400

    # Fire 4 concurrent requests and verify inference lock serializes model forward calls.
    def _call(idx: int) -> str:
        st, _h, b = _http_request(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "kerbal-nano-150m",
                "messages": [{"role": "user", "content": f"Req {idx}"}],
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 16,
            },
        )
        assert st == 200
        return json.loads(b.decode("utf-8"))["choices"][0]["message"]["content"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, range(4)))
    assert results == ["Hi!", "Hi!", "Hi!", "Hi!"]
    assert model.max_concurrent_calls == 1


# ---------------------------------------------------------------------------
# (d) scripts/bench_vs_smollm2.py CLI --help & smoke import check
# ---------------------------------------------------------------------------


def test_bench_vs_smollm2_cli_help_and_import() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "bench_vs_smollm2.py"
    assert script_path.is_file()

    # Subprocess --help check
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--kerbal-bf16" in proc.stdout
    assert "--kerbal-int8" in proc.stdout
    assert "--val-bin" in proc.stdout
    assert "--run-evals" in proc.stdout

    # Direct module import + Markdown formatter smoke check
    spec = importlib.util.spec_from_file_location("bench_vs_smollm2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_vs_smollm2"] = mod
    spec.loader.exec_module(mod)

    md = mod.format_markdown_report(
        {
            "gpu": {"name": "TestGPU", "device": "cpu"},
            "models": [
                {
                    "label": "kerbal_nano150m_int8",
                    "disk_size_mb": 42.5,
                    "throughput": [
                        {
                            "model": "kerbal_nano150m_int8",
                            "context_len": 2048,
                            "prefill_tok_per_sec": 1200.0,
                            "decode_tok_per_sec": 150.0,
                            "peak_vram_mb": 210.0,
                            "avg_watts": 45.0,
                            "mj_per_token": 12.34,
                            "used_cuda_graph": True,
                            "error": None,
                        }
                    ],
                    "val_ppl": {"val_ppl": 14.25},
                    "evals": {"hellaswag": {"acc_norm": 0.42}},
                    "niah": {"accuracy": 1.0},
                    "samples": {"python_fibonacci": "def fib(n): ..."},
                }
            ],
        }
    )
    assert "kerbal_nano150m_int8" in md
    assert "42.50" in md
    assert "14.25" in md
    assert "0.420" in md

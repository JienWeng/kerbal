"""Unit tests for PR #7: Built-in Web Chat UI, CORS + OPTIONS preflight, and /v1/completions."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from kerbal.infer.engine import KerbalEngine
from kerbal.infer.server import create_server
from kerbal.tokenizer.bpe32k import KerbalTokenizer


class _RecordingScriptedLM(nn.Module):
    """Tiny scripted causal LM that records the exact prompt token IDs passed to forward()."""

    def __init__(self, vocab_size: int, scripted_ids: list[int]) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.scripted_ids = list(scripted_ids)
        self._dummy = nn.Parameter(torch.zeros(1))
        self._step = 0
        self._prev_seq_len: int | None = None
        self.recorded_prompt_ids: list[list[int]] = []

    def forward(self, input_ids: Tensor, cache: Any | None = None) -> dict[str, Tensor]:
        bsz, seq_len = input_ids.shape
        is_continuation = (
            self._prev_seq_len is not None
            and self._step < len(self.scripted_ids)
            and (seq_len == 1 or seq_len == self._prev_seq_len + 1)
        )
        if not is_continuation:
            self._step = 0
            self.recorded_prompt_ids.append([int(x) for x in input_ids[0].tolist()])
        idx = min(self._step, len(self.scripted_ids) - 1)
        next_id = self.scripted_ids[idx]
        self._step += 1
        self._prev_seq_len = seq_len
        logits = torch.full((bsz, seq_len, self.vocab_size), -10.0, device=input_ids.device)
        logits[:, -1, next_id] = 10.0
        return {"logits": logits}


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
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _assert_cors_headers(headers: dict[str, str]) -> None:
    assert headers.get("access-control-allow-origin") == "*"
    allow_methods = headers.get("access-control-allow-methods", "")
    for method in ("GET", "POST", "OPTIONS"):
        assert method in allow_methods
    allow_headers = headers.get("access-control-allow-headers", "")
    assert "Content-Type" in allow_headers
    assert "Authorization" in allow_headers


@pytest.fixture()
def webui_server():
    tok = KerbalTokenizer.train_from_iterator(
        ["Once upon a time in Kerbal space!"],
        vocab_size=300,
        min_frequency=1,
        use_fallback=True,
    )
    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id is not None
    scripted = tok.encode(" world!") + [eos_id]
    model = _RecordingScriptedLM(vocab_size=tok.vocab_size, scripted_ids=scripted)
    engine = KerbalEngine(model, tokenizer=tok, device="cpu", use_cuda_graph=False)
    server = create_server(
        engine,
        host="127.0.0.1",
        port=0,
        model_name="kerbal-nano-150m",
        model_size=47552921,
        model_format="bitbin",
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, model, tok
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_get_root_returns_webui_html_and_cors(
    webui_server: tuple[str, _RecordingScriptedLM, KerbalTokenizer],
) -> None:
    base_url, _model, _tok = webui_server

    status, headers, body = _http_request(f"{base_url}/")
    assert status == 200
    assert "text/html" in headers.get("content-type", "")
    _assert_cors_headers(headers)

    html = body.decode("utf-8")
    assert "<!DOCTYPE html>" in html
    # Zero external CDN dependencies
    assert "https://" not in html
    assert "http://" not in html
    # Dynamic header badges & API wiring
    assert "/health" in html
    assert "/api/tags" in html
    assert "1.58-bit" in html
    assert "CUDA Graph" in html
    # Mode toggle, sliders, and clear button
    assert "Chat" in html
    assert "Base Autocomplete" in html
    assert "/v1/chat/completions" in html
    assert "/v1/completions" in html
    assert 'id="temp-slider"' in html
    assert 'id="max-tokens-slider"' in html
    assert 'id="clear-btn"' in html
    assert "tok/s" in html
    # Live SSE streaming via ReadableStream + TextDecoder
    assert "stream: true" in html
    assert "getReader()" in html
    assert "TextDecoder" in html


def test_options_preflight_and_cors_headers(
    webui_server: tuple[str, _RecordingScriptedLM, KerbalTokenizer],
) -> None:
    base_url, _model, _tok = webui_server

    for path in ("/v1/chat/completions", "/v1/completions", "/health", "/api/tags"):
        status, headers, body = _http_request(f"{base_url}{path}", method="OPTIONS")
        assert status == 204
        assert body == b""
        _assert_cors_headers(headers)

    # Also verify CORS on standard GET endpoints
    status, headers, _body = _http_request(f"{base_url}/health")
    assert status == 200
    _assert_cors_headers(headers)


def test_v1_completions_non_streaming_and_streaming(
    webui_server: tuple[str, _RecordingScriptedLM, KerbalTokenizer],
) -> None:
    base_url, model, tok = webui_server

    # Non-streaming JSON
    raw_prompt = "Once upon a"
    status, headers, body = _http_request(
        f"{base_url}/v1/completions",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "prompt": raw_prompt,
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 0.9,
            "stream": False,
        },
    )
    assert status == 200
    _assert_cors_headers(headers)
    resp = json.loads(body.decode("utf-8"))
    assert resp["object"] == "text_completion"
    assert resp["id"].startswith("cmpl-")
    assert resp["model"] == "kerbal-nano-150m"
    assert resp["choices"][0]["text"] == " world!"
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert resp["usage"]["prompt_tokens"] == len(tok.encode(raw_prompt))
    assert resp["usage"]["completion_tokens"] > 0

    # Confirm raw prompt was sent WITHOUT <|user|>/<|assistant|> chat wrapping
    assert model.recorded_prompt_ids[-1] == tok.encode(raw_prompt)

    # Streaming SSE
    status, headers, body = _http_request(
        f"{base_url}/v1/completions",
        method="POST",
        payload={
            "model": "kerbal-nano-150m",
            "prompt": raw_prompt,
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 0.9,
            "stream": True,
        },
    )
    assert status == 200
    _assert_cors_headers(headers)
    assert "text/event-stream" in headers.get("content-type", "")
    events = [line for line in body.decode("utf-8").splitlines() if line.startswith("data: ")]
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(line[len("data: ") :]) for line in events[:-1]]
    assert all(c["object"] == "text_completion" for c in chunks)
    streamed_text = "".join(c["choices"][0]["text"] for c in chunks)
    assert streamed_text == " world!"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    # Missing/invalid prompt returns 400
    status, headers, _body = _http_request(
        f"{base_url}/v1/completions",
        method="POST",
        payload={"model": "kerbal-nano-150m"},
    )
    assert status == 400
    _assert_cors_headers(headers)


class _ByteLevelSplitTokenizer:
    """Minimal byte-level tokenizer to test incremental UTF-8-safe multi-byte streaming."""

    bos_id = 0
    eos_id = 1
    vocab_size = 260

    def token_to_id(self, tok: str) -> int | None:
        return self.eos_id if tok == "<|eos|>" else None

    def encode(self, text: str) -> list[int]:
        return [b + 4 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytes(i - 4 for i in ids if 4 <= i < 260)
        return raw.decode("utf-8", errors="replace")


def test_incremental_streaming_multiple_chunks_and_utf8_safety() -> None:
    tok = _ByteLevelSplitTokenizer()
    target_text = "Hi 🚀!"
    scripted = tok.encode(target_text) + [tok.eos_id]
    model = _RecordingScriptedLM(vocab_size=tok.vocab_size, scripted_ids=scripted)
    engine = KerbalEngine(model, tokenizer=tok, device="cpu", use_cuda_graph=False)
    server = create_server(
        engine,
        host="127.0.0.1",
        port=0,
        model_name="kerbal-utf8-test",
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"

    try:
        # 1. /v1/chat/completions incremental SSE with multi-byte UTF-8 emoji
        status, headers, body = _http_request(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "kerbal-utf8-test",
                "messages": [{"role": "user", "content": "Go"}],
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 32,
            },
        )
        assert status == 200
        assert "text/event-stream" in headers.get("content-type", "")
        assert headers.get("cache-control") == "no-cache"
        events = [line for line in body.decode("utf-8").splitlines() if line.startswith("data: ")]
        assert events[-1] == "data: [DONE]"
        chunks = [json.loads(line[len("data: ") :]) for line in events[:-1]]
        content_pieces = [c["choices"][0]["delta"].get("content", "") for c in chunks]
        non_empty = [p for p in content_pieces if p]
        assert len(non_empty) >= 4
        assert all("\ufffd" not in p for p in non_empty)
        assert "".join(non_empty) == target_text

        # 2. /v1/completions incremental SSE with multi-byte UTF-8 emoji
        status, headers, body = _http_request(
            f"{base_url}/v1/completions",
            method="POST",
            payload={
                "model": "kerbal-utf8-test",
                "prompt": "Go",
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 32,
            },
        )
        assert status == 200
        assert "text/event-stream" in headers.get("content-type", "")
        events = [line for line in body.decode("utf-8").splitlines() if line.startswith("data: ")]
        assert events[-1] == "data: [DONE]"
        chunks = [json.loads(line[len("data: ") :]) for line in events[:-1]]
        text_pieces = [c["choices"][0]["text"] for c in chunks if c["choices"][0]["text"]]
        assert len(text_pieces) >= 4
        assert all("\ufffd" not in p for p in text_pieces)
        assert "".join(text_pieces) == target_text

        # 3. /api/chat incremental NDJSON with multi-byte UTF-8 emoji
        status, headers, body = _http_request(
            f"{base_url}/api/chat",
            method="POST",
            payload={
                "model": "kerbal-utf8-test",
                "messages": [{"role": "user", "content": "Go"}],
                "stream": True,
                "options": {"temperature": 0.0, "num_predict": 32},
            },
        )
        assert status == 200
        assert "application/x-ndjson" in headers.get("content-type", "")
        lines = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        assert lines[-1]["done"] is True
        ndjson_pieces = [item["message"]["content"] for item in lines[:-1] if item["message"]["content"]]
        assert len(ndjson_pieces) >= 4
        assert all("\ufffd" not in p for p in ndjson_pieces)
        assert "".join(ndjson_pieces) == target_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


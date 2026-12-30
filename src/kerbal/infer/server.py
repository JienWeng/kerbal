"""Local OpenAI + Ollama-compatible HTTP inference server using Python stdlib only."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from kerbal.data.prepare_shards import load_tokenizer
from kerbal.infer.cli import _build_chat_prompt, _resolve_eos_token_id
from kerbal.infer.engine import GenerationConfig, KerbalEngine
from kerbal.infer.webui import get_webui_html

_CORS_ALLOW_METHODS = "GET, POST, OPTIONS"
_CORS_ALLOW_HEADERS = "Content-Type, Authorization"


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_stop_sequences(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, Sequence):
        return [str(s) for s in raw_stop if s]
    return []


def _normalize_request_messages(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of {role, content} objects.")
    out: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, Mapping):
            raise TypeError("Each item in 'messages' must be an object with 'role' and 'content'.")
        role = str(item.get("role", "")).strip().lower()
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported message role: {role!r}")
        content = str(item.get("content", ""))
        out.append({"role": role, "content": content})
    return out


def _normalize_completion_prompt(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list) and raw_prompt and all(isinstance(x, str) for x in raw_prompt):
        return raw_prompt[0]
    raise ValueError("'prompt' must be a string (or non-empty list of strings).")


class KerbalInferenceServer(ThreadingHTTPServer):
    """Multi-threaded stdlib HTTP server wrapping a single thread-safe ``KerbalEngine``."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: KerbalEngine,
        *,
        model_name: str = "kerbal",
        model_size: int = 0,
        model_format: str = "bitbin",
        model_digest: str | None = None,
        quiet: bool = False,
    ) -> None:
        super().__init__(server_address, _KerbalRequestHandler)
        self.engine = engine
        self.inference_lock = threading.Lock()
        self.model_name = str(model_name)
        self.model_size = int(model_size)
        self.model_format = str(model_format)
        self.model_digest = model_digest or hashlib.sha256(self.model_name.encode("utf-8")).hexdigest()
        self.modified_at = _utc_iso_now()
        self.eos_token_id = _resolve_eos_token_id(engine.tokenizer)
        self.quiet = bool(quiet)

    def stream_prompt_tokens(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        stop_sequences: Sequence[str] = (),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Serialize raw-prompt generation on ``inference_lock`` and yield decoded text pieces."""
        tokenizer = self.engine.tokenizer
        if tokenizer is None:
            raise RuntimeError("KerbalEngine requires a tokenizer to serve completions.")

        prompt_ids = [int(t) for t in tokenizer.encode(prompt)]
        if not prompt_ids:
            prompt_ids = [int(getattr(tokenizer, "bos_id", 1))]

        gen_cfg = GenerationConfig(
            max_new_tokens=max(1, int(max_new_tokens)),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            eos_token_id=self.eos_token_id,
            use_cuda_graph=bool(self.engine.use_cuda_graph),
        )

        generated_ids: list[int] = []
        printed_len = 0
        completion_tokens = 0
        finish_reason = "length"
        hit_stop = False

        with self.inference_lock:
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.engine.device)
            for tok in self.engine.generate_tokens(inp, gen_config=gen_cfg):
                tid = int(tok[0, 0].item())
                if self.eos_token_id is not None and tid == self.eos_token_id:
                    finish_reason = "stop"
                    break
                generated_ids.append(tid)
                decoded = tokenizer.decode(generated_ids)
                if decoded.endswith("<|eos|>"):
                    before_eos = decoded[: -len("<|eos|>")]
                    rem = before_eos[printed_len:]
                    if rem and "\ufffd" not in rem:
                        printed_len += len(rem)
                        yield rem
                    finish_reason = "stop"
                    hit_stop = True
                    break

                completion_tokens += 1

                if stop_sequences:
                    earliest_stop: int | None = None
                    for seq in stop_sequences:
                        if seq:
                            idx = decoded.find(seq)
                            if idx != -1 and (earliest_stop is None or idx < earliest_stop):
                                earliest_stop = idx
                    if earliest_stop is not None:
                        rem = decoded[printed_len:earliest_stop]
                        if rem and "\ufffd" not in rem:
                            printed_len += len(rem)
                            yield rem
                        finish_reason = "stop"
                        hit_stop = True
                        break

                delta = decoded[printed_len:]
                if not delta:
                    continue
                if "\ufffd" in delta:
                    safe_delta = delta.split("\ufffd", 1)[0]
                else:
                    safe_delta = delta
                if safe_delta:
                    printed_len += len(safe_delta)
                    yield safe_delta

            if not hit_stop and generated_ids:
                decoded = tokenizer.decode(generated_ids)
                rem = decoded[printed_len:]
                if rem and rem != "<|eos|>":
                    yield rem

        if stats_out is not None:
            stats_out["prompt_tokens"] = len(prompt_ids)
            stats_out["completion_tokens"] = completion_tokens
            stats_out["total_tokens"] = len(prompt_ids) + completion_tokens
            stats_out["finish_reason"] = finish_reason

    def stream_chat_tokens(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        stop_sequences: Sequence[str] = (),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Serialize chat generation on ``inference_lock`` and yield decoded text pieces."""
        prompt = _build_chat_prompt(messages)
        yield from self.stream_prompt_tokens(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            stats_out=stats_out,
        )


class _KerbalRequestHandler(BaseHTTPRequestHandler):
    server: KerbalInferenceServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", _CORS_ALLOW_METHODS)
        self.send_header("Access-Control-Allow-Headers", _CORS_ALLOW_HEADERS)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header.")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise ValueError("Negative Content-Length.")
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(obj, dict):
            raise TypeError("Request JSON body must be an object.")
        return obj

    def do_GET(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path in ("/", "/index.html"):
            self._send_html(HTTPStatus.OK, get_webui_html())
            return

        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": self.server.model_name,
                    "device": str(self.server.engine.device),
                    "cuda_graph": bool(self.server.engine.use_cuda_graph),
                },
            )
            return

        if path == "/api/tags":
            self._send_json(
                HTTPStatus.OK,
                {
                    "models": [
                        {
                            "name": self.server.model_name,
                            "model": self.server.model_name,
                            "modified_at": self.server.modified_at,
                            "size": self.server.model_size,
                            "digest": self.server.model_digest,
                            "details": {
                                "format": self.server.model_format,
                                "family": "kerbal",
                                "families": ["kerbal"],
                                "quantization_level": "1.58bit",
                            },
                        }
                    ]
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/v1/chat/completions":
            self._handle_openai_chat_completions()
            return
        if path == "/v1/completions":
            self._handle_openai_completions()
            return
        if path == "/api/chat":
            self._handle_ollama_chat()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def _handle_openai_chat_completions(self) -> None:
        try:
            req = self._read_json_body()
            messages = _normalize_request_messages(req.get("messages"))
        except (TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        model_name = str(req.get("model") or self.server.model_name)
        stream = bool(req.get("stream", False))
        temperature = float(req.get("temperature", 0.7))
        top_p = float(req.get("top_p", 0.9))
        top_k = int(req.get("top_k", 0))
        max_tokens = int(req.get("max_tokens", req.get("max_completion_tokens", 256)))
        stop_seqs = _parse_stop_sequences(req.get("stop"))

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stats: dict[str, Any] = {}

        if stream:
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            role_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

            for piece in self.server.stream_chat_tokens(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            ):
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        pieces = list(
            self.server.stream_chat_tokens(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            )
        )
        content = "".join(pieces)
        self._send_json(
            HTTPStatus.OK,
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": int(stats.get("prompt_tokens", 0)),
                    "completion_tokens": int(stats.get("completion_tokens", 0)),
                    "total_tokens": int(stats.get("total_tokens", 0)),
                },
            },
        )

    def _handle_openai_completions(self) -> None:
        try:
            req = self._read_json_body()
            prompt = _normalize_completion_prompt(req.get("prompt"))
        except (TypeError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
            )
            return

        model_name = str(req.get("model") or self.server.model_name)
        stream = bool(req.get("stream", False))
        temperature = float(req.get("temperature", 0.7))
        top_p = float(req.get("top_p", 0.9))
        top_k = int(req.get("top_k", 0))
        max_tokens = int(req.get("max_tokens", req.get("max_completion_tokens", 256)))
        stop_seqs = _parse_stop_sequences(req.get("stop"))

        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stats: dict[str, Any] = {}

        if stream:
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            for piece in self.server.stream_prompt_tokens(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            ):
                chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"text": piece, "index": 0, "logprobs": None, "finish_reason": None}
                    ],
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            final_chunk = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "text": "",
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        pieces = list(
            self.server.stream_prompt_tokens(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            )
        )
        content = "".join(pieces)
        self._send_json(
            HTTPStatus.OK,
            {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "text": content,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": int(stats.get("prompt_tokens", 0)),
                    "completion_tokens": int(stats.get("completion_tokens", 0)),
                    "total_tokens": int(stats.get("total_tokens", 0)),
                },
            },
        )

    def _handle_ollama_chat(self) -> None:
        try:
            req = self._read_json_body()
            messages = _normalize_request_messages(req.get("messages"))
        except (TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        model_name = str(req.get("model") or self.server.model_name)
        stream = bool(req.get("stream", True))
        options = req.get("options") if isinstance(req.get("options"), Mapping) else {}
        temperature = float(options.get("temperature", req.get("temperature", 0.7)))
        top_p = float(options.get("top_p", req.get("top_p", 0.9)))
        top_k = int(options.get("top_k", req.get("top_k", 0)))
        max_tokens = int(options.get("num_predict", req.get("max_tokens", 256)))
        stop_seqs = _parse_stop_sequences(options.get("stop", req.get("stop")))

        stats: dict[str, Any] = {}
        t0 = time.perf_counter()

        if stream:
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            for piece in self.server.stream_chat_tokens(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            ):
                line_obj = {
                    "model": model_name,
                    "created_at": _utc_iso_now(),
                    "message": {"role": "assistant", "content": piece},
                    "done": False,
                }
                self.wfile.write((json.dumps(line_obj, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

            total_ns = int((time.perf_counter() - t0) * 1e9)
            final_obj = {
                "model": model_name,
                "created_at": _utc_iso_now(),
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": stats.get("finish_reason", "stop"),
                "total_duration": total_ns,
                "prompt_eval_count": int(stats.get("prompt_tokens", 0)),
                "eval_count": int(stats.get("completion_tokens", 0)),
            }
            self.wfile.write((json.dumps(final_obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()
            return

        pieces = list(
            self.server.stream_chat_tokens(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop_seqs,
                stats_out=stats,
            )
        )
        total_ns = int((time.perf_counter() - t0) * 1e9)
        self._send_json(
            HTTPStatus.OK,
            {
                "model": model_name,
                "created_at": _utc_iso_now(),
                "message": {"role": "assistant", "content": "".join(pieces)},
                "done": True,
                "done_reason": stats.get("finish_reason", "stop"),
                "total_duration": total_ns,
                "prompt_eval_count": int(stats.get("prompt_tokens", 0)),
                "eval_count": int(stats.get("completion_tokens", 0)),
            },
        )


def create_server(
    engine: KerbalEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 11435,
    model_name: str = "kerbal",
    model_size: int = 0,
    model_format: str = "bitbin",
    model_digest: str | None = None,
    quiet: bool = False,
) -> KerbalInferenceServer:
    """Create a configured ``KerbalInferenceServer`` bound to ``(host, port)``."""
    return KerbalInferenceServer(
        (host, int(port)),
        engine,
        model_name=model_name,
        model_size=model_size,
        model_format=model_format,
        model_digest=model_digest,
        quiet=quiet,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerbal serve",
        description="Serve a Kerbal .bitbin or .pt model via OpenAI + Ollama-compatible HTTP APIs.",
    )
    parser.add_argument("--model", type=str, required=True, help="Path to .bitbin or .pt model.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to tokenizer.json.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=11435, help="Bind port (default: 11435).")
    parser.add_argument("--model-name", type=str, default=None, help="Advertised model name.")
    parser.add_argument("--device", type=str, default="auto", help="Target device (auto, cpu, cuda).")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA-Graph decode.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    model_path = Path(args.model)
    model_size = model_path.stat().st_size if model_path.is_file() else 0
    model_name = args.model_name or model_path.stem
    tokenizer = load_tokenizer(args.tokenizer)

    if str(model_path).endswith(".bitbin"):
        engine = KerbalEngine.from_bitbin(
            model_path,
            tokenizer=tokenizer,
            device=device,
            use_cuda_graph=not args.no_cuda_graph,
        )
        model_format = "bitbin"
    else:
        from kerbal.model.modeling_kerbal import KerbalForCausalLM  # type: ignore[import-not-found]

        payload = torch.load(model_path, map_location=device, weights_only=False)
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
        model_format = "pt"

    server = create_server(
        engine,
        host=args.host,
        port=args.port,
        model_name=model_name,
        model_size=model_size,
        model_format=model_format,
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"Kerbal server listening on http://{bound_host}:{bound_port} (model={model_name}, device={device})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Kerbal server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One-command ``kerbal run <model-or-hf-repo>`` launcher for ``llama.cpp``."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "kerbal"
DEFAULT_MODELS_DIR = DEFAULT_CACHE_DIR / "models"
DEFAULT_BIN_DIR = DEFAULT_CACHE_DIR / "bin"
FALLBACK_LLAMA_BIN_DIRS: tuple[Path, ...] = (
    Path("/home/jienweng/orca/projects/llama.cpp/build-cuda/bin"),
)
DEFAULT_CTX_SIZE = 8192
DEFAULT_N_GPU_LAYERS = 99
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
PREFERRED_QUANTS: tuple[str, ...] = ("tq2_0", "tq1_0", "q8_0", "f16")


@dataclass(frozen=True)
class HFModelSpec:
    """Parsed Hugging Face GGUF model specification."""

    repo_id: str
    filename: str | None = None
    quant: str | None = None

    @property
    def cache_subdir(self) -> str:
        return self.repo_id.replace("/", "__")

    def predicted_filename(self) -> str:
        if self.filename:
            return Path(self.filename).name
        repo_name = self.repo_id.split("/")[-1]
        if self.quant:
            return f"{repo_name}-{self.quant}.gguf"
        return f"{repo_name}.gguf"


def _is_windows_drive_path(spec: str) -> bool:
    return len(spec) >= 3 and spec[0].isalpha() and spec[1] == ":" and spec[2] in ("\\", "/")


def is_local_model_spec(spec: str) -> bool:
    """Return True if *spec* refers to a local filesystem path rather than an HF repo."""
    if not spec:
        return False
    if _is_windows_drive_path(spec):
        return True
    if spec.startswith(("/", "./", "../", "~")):
        return True
    expanded = Path(spec).expanduser()
    if expanded.exists():
        return True
    # Bare filename ending in .gguf (no slash, no colon) is a local path.
    return spec.endswith(".gguf") and "/" not in spec and ":" not in spec


def parse_hf_spec(spec: str) -> HFModelSpec:
    """Parse an HF GGUF spec such as ``owner/repo:tq2_0`` or ``owner/repo/model.gguf``.

    Supported forms:
    - ``owner/repo:quant`` (e.g. ``JienWeng/kerbal-mini-500m-GGUF:tq2_0``)
    - ``owner/repo:file.gguf``
    - ``owner/repo/path/to/file.gguf``
    - ``owner/repo`` (auto-selects a ``.gguf`` file from the repo)
    """
    cleaned = spec.strip().removeprefix("hf://")
    if not cleaned:
        raise ValueError("Model specification cannot be empty.")

    if ":" in cleaned and not _is_windows_drive_path(cleaned):
        repo_part, tag = cleaned.split(":", 1)
        repo_part = repo_part.strip("/")
        tag = tag.strip()
        if "/" not in repo_part or not tag:
            raise ValueError(
                f"Invalid Hugging Face spec {spec!r}. Expected 'owner/repo:quant' or 'owner/repo:file.gguf'."
            )
        if tag.lower().endswith(".gguf"):
            return HFModelSpec(repo_id=repo_part, filename=tag, quant=None)
        return HFModelSpec(repo_id=repo_part, filename=None, quant=tag)

    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 3 and parts[-1].lower().endswith(".gguf"):
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
        return HFModelSpec(repo_id=repo_id, filename=filename, quant=None)
    if len(parts) == 2 and not parts[1].lower().endswith(".gguf"):
        return HFModelSpec(repo_id=f"{parts[0]}/{parts[1]}", filename=None, quant=None)

    raise ValueError(
        f"Unrecognized Hugging Face model spec {spec!r}. "
        "Use 'owner/repo:quant', 'owner/repo/file.gguf', or a local .gguf path."
    )


def select_gguf_filename(files: Sequence[str], quant: str | None = None) -> str:
    """Pick the best matching ``.gguf`` file from a repository file listing."""
    gguf_files = sorted(f for f in files if f.lower().endswith(".gguf"))
    if not gguf_files:
        raise FileNotFoundError("No .gguf files found in Hugging Face repository.")

    if quant:
        needle = quant.lower()
        matches = [f for f in gguf_files if needle in Path(f).name.lower()]
        if not matches:
            raise FileNotFoundError(
                f"No .gguf file matching quant {quant!r} found. Available: {', '.join(gguf_files)}"
            )
        return matches[0]

    for pref in PREFERRED_QUANTS:
        for f in gguf_files:
            if pref in Path(f).name.lower():
                return f
    return gguf_files[0]


def _list_hf_repo_files_urllib(repo_id: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "kerbal-runner/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    siblings = payload.get("siblings", [])
    return [item["rfilename"] for item in siblings if isinstance(item, dict) and "rfilename" in item]


def _download_hf_file_urllib(repo_id: str, filename: str, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "kerbal-runner/0.1"})
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest_path


def download_hf_gguf(spec: HFModelSpec, cache_dir: Path | None = None) -> Path:
    """Download a GGUF model from Hugging Face into ``~/.cache/kerbal/models/``."""
    models_root = Path(cache_dir) if cache_dir is not None else DEFAULT_MODELS_DIR
    repo_dir = models_root / spec.cache_subdir
    repo_dir.mkdir(parents=True, exist_ok=True)

    # Check if an exact filename is already cached locally.
    if spec.filename:
        direct_cached = repo_dir / Path(spec.filename).name
        if direct_cached.is_file() and direct_cached.stat().st_size > 0:
            return direct_cached

    # Try huggingface_hub first, then fall back to stdlib urllib.
    try:
        from huggingface_hub import HfApi, hf_hub_download

        filename = spec.filename
        if filename is None:
            files = HfApi().list_repo_files(spec.repo_id)
            filename = select_gguf_filename(files, quant=spec.quant)
        cached = repo_dir / Path(filename).name
        if cached.is_file() and cached.stat().st_size > 0:
            return cached
        downloaded = hf_hub_download(
            repo_id=spec.repo_id,
            filename=filename,
            local_dir=str(repo_dir),
        )
        return Path(downloaded)
    except ImportError:
        pass

    filename = spec.filename
    if filename is None:
        files = _list_hf_repo_files_urllib(spec.repo_id)
        filename = select_gguf_filename(files, quant=spec.quant)
    dest_path = repo_dir / Path(filename).name
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    return _download_hf_file_urllib(spec.repo_id, filename, dest_path)


def resolve_model_path(
    model_spec: str,
    *,
    cache_dir: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Resolve a local ``.gguf`` path or Hugging Face repo spec to a local path."""
    if is_local_model_spec(model_spec):
        path = Path(model_spec).expanduser()
        if not dry_run and not path.is_file():
            raise FileNotFoundError(f"Local GGUF model not found: {path}")
        return path.resolve() if path.exists() else path

    hf_spec = parse_hf_spec(model_spec)
    if dry_run:
        models_root = Path(cache_dir) if cache_dir is not None else DEFAULT_MODELS_DIR
        return models_root / hf_spec.cache_subdir / hf_spec.predicted_filename()
    return download_hf_gguf(hf_spec, cache_dir=cache_dir)


def _exe_candidates(binary_name: str) -> tuple[str, ...]:
    if sys.platform == "win32" and not binary_name.lower().endswith(".exe"):
        return (f"{binary_name}.exe", binary_name)
    return (binary_name, f"{binary_name}.exe")


def _find_in_dir(directory: Path, binary_name: str) -> Path | None:
    if not directory.is_dir():
        return None
    for name in _exe_candidates(binary_name):
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def find_llama_binary(
    binary_name: str = "llama-cli",
    *,
    explicit_bin: str | Path | None = None,
    bin_dir: Path | None = None,
    fallback_dirs: Sequence[Path] = FALLBACK_LLAMA_BIN_DIRS,
    allow_missing: bool = False,
) -> Path:
    """Locate ``llama-cli`` or ``llama-server``.

    Search order:
    1. Explicit ``--llama-bin`` path (file or directory)
    2. ``KERBAL_LLAMA_BIN`` environment variable (file or directory)
    3. ``~/.cache/kerbal/bin/``
    4. System ``PATH`` (via ``shutil.which``)
    5. ``/home/jienweng/orca/projects/llama.cpp/build-cuda/bin/``
    """
    explicit_sources: list[Path] = []
    if explicit_bin is not None:
        explicit_sources.append(Path(explicit_bin).expanduser())
    env_bin = os.environ.get("KERBAL_LLAMA_BIN")
    if env_bin:
        explicit_sources.append(Path(env_bin).expanduser())

    for source in explicit_sources:
        if source.is_dir():
            found = _find_in_dir(source, binary_name)
            if found is not None:
                return found
        elif source.is_file() and os.access(source, os.X_OK):
            if source.stem == binary_name or source.name == binary_name:
                return source
            sibling = _find_in_dir(source.parent, binary_name)
            if sibling is not None:
                return sibling
            return source

    local_bin_dir = Path(bin_dir) if bin_dir is not None else DEFAULT_BIN_DIR
    found = _find_in_dir(local_bin_dir, binary_name)
    if found is not None:
        return found

    which_hit = shutil.which(binary_name)
    if which_hit:
        return Path(which_hit)

    for fb_dir in fallback_dirs:
        found = _find_in_dir(fb_dir, binary_name)
        if found is not None:
            return found

    if allow_missing:
        return Path(binary_name)

    raise FileNotFoundError(
        f"Could not locate {binary_name!r}. Set KERBAL_LLAMA_BIN, install binaries into "
        f"{local_bin_dir}, add {binary_name!r} to PATH, or build from deploy/llama-cpp/README.md."
    )


def resolve_chat_template(explicit_path: str | Path | None = None) -> Path | None:
    """Locate ``kerbal-chat.jinja`` from an explicit path, repo checkout, or cache."""
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Chat template not found: {path}")
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        repo_root / "deploy" / "llama-cpp" / "kerbal-chat.jinja",
        Path.cwd() / "deploy" / "llama-cpp" / "kerbal-chat.jinja",
        DEFAULT_BIN_DIR / "kerbal-chat.jinja",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_llama_command(
    *,
    binary_path: Path,
    model_path: Path,
    serve: bool = False,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
    prompt: str | None = None,
    system_prompt: str | None = None,
    chat_template: Path | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Assemble the exact ``llama-cli`` or ``llama-server`` argv list."""
    cmd: list[str] = [
        str(binary_path),
        "-m",
        str(model_path),
        "-c",
        str(ctx_size),
        "-ngl",
        str(n_gpu_layers),
    ]
    if chat_template is not None:
        cmd.extend(["--jinja", "--chat-template-file", str(chat_template)])

    if serve:
        cmd.extend(["--host", host, "--port", str(port)])
    else:
        if system_prompt:
            cmd.extend(["-sys", system_prompt])
        if prompt is not None:
            cmd.extend(["-p", prompt, "-st"])

    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_run_parser() -> argparse.ArgumentParser:
    """Construct the ``kerbal run`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="kerbal run",
        description="Run a Kerbal GGUF model locally or from Hugging Face via llama.cpp.",
    )
    parser.add_argument(
        "model",
        type=str,
        help="Local .gguf path or Hugging Face spec (e.g. JienWeng/kerbal-mini-500m-GGUF:tq2_0).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch llama-server instead of interactive llama-cli.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Bind host for --serve (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Bind port for --serve (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--ctx-size",
        "-c",
        type=int,
        default=DEFAULT_CTX_SIZE,
        help=f"Context window size (default: {DEFAULT_CTX_SIZE}).",
    )
    parser.add_argument(
        "-ngl",
        "--n-gpu-layers",
        dest="n_gpu_layers",
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help=f"Number of layers to offload to GPU (default: {DEFAULT_N_GPU_LAYERS}).",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default=None,
        help="Non-interactive single-turn prompt for llama-cli.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Optional system prompt passed to llama-cli.",
    )
    parser.add_argument(
        "--chat-template-file",
        type=str,
        default=None,
        help="Path to Jinja chat template (defaults to deploy/llama-cpp/kerbal-chat.jinja).",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Do not pass --jinja / --chat-template-file.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override model cache directory (default: ~/.cache/kerbal/models).",
    )
    parser.add_argument(
        "--llama-bin",
        type=str,
        default=None,
        help="Explicit path to llama-cli / llama-server binary or directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved llama.cpp command without executing it.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``kerbal run``."""
    parser = build_run_parser()
    args, extra_args = parser.parse_known_args(list(argv) if argv is not None else None)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    binary_name = "llama-server" if args.serve else "llama-cli"
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None

    model_path = resolve_model_path(args.model, cache_dir=cache_dir, dry_run=args.dry_run)
    binary_path = find_llama_binary(
        binary_name,
        explicit_bin=args.llama_bin,
        allow_missing=args.dry_run,
    )
    chat_template = (
        None if args.no_chat_template else resolve_chat_template(args.chat_template_file)
    )

    cmd = build_llama_command(
        binary_path=binary_path,
        model_path=model_path,
        serve=args.serve,
        host=args.host,
        port=args.port,
        ctx_size=args.ctx_size,
        n_gpu_layers=args.n_gpu_layers,
        prompt=args.prompt,
        system_prompt=args.system,
        chat_template=chat_template,
        extra_args=extra_args,
    )

    if args.dry_run:
        print(shlex.join(cmd))
        return 0

    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

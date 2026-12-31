"""Validation tests for the zero-install Hugging Face Space Docker template."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_SPACE_DIR = REPO_ROOT / "deploy" / "hf-space"


def _extract_yaml_frontmatter(markdown_text: str) -> dict:
    match = re.match(r"\A---\n(.*?)\n---\n", markdown_text, flags=re.DOTALL)
    assert match is not None, "README.md must start with YAML frontmatter delimited by ---"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict), "YAML frontmatter must parse to a mapping"
    return parsed


def test_hf_space_files_exist() -> None:
    expected = [
        HF_SPACE_DIR / "README.md",
        HF_SPACE_DIR / "Dockerfile",
        HF_SPACE_DIR / "entrypoint.sh",
        HF_SPACE_DIR / "kerbal-chat.jinja",
    ]
    for path in expected:
        assert path.is_file(), f"Missing HF Space template file: {path}"


def test_readme_has_valid_hf_spaces_yaml_frontmatter() -> None:
    readme_text = (HF_SPACE_DIR / "README.md").read_text(encoding="utf-8")
    meta = _extract_yaml_frontmatter(readme_text)

    assert meta.get("sdk") == "docker"
    assert meta.get("app_port") == 7860
    assert meta.get("hardware") == "cpu-basic"
    assert isinstance(meta.get("title"), str) and meta["title"].strip()
    assert isinstance(meta.get("emoji"), str) and meta["emoji"].strip()
    assert isinstance(meta.get("short_description"), str) and meta["short_description"].strip()
    assert len(meta["short_description"]) <= 60


def test_dockerfile_requirements() -> None:
    dockerfile = (HF_SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")

    from_lines = re.findall(r"(?m)^FROM\s+.+$", dockerfile)
    assert len(from_lines) >= 2, "Dockerfile must use a multi-stage build"

    user_matches = re.findall(r"(?m)^USER\s+(\S+)\s*$", dockerfile)
    assert user_matches, "Dockerfile must specify a non-root USER"
    assert all(u not in {"root", "0"} for u in user_matches), (
        f"Dockerfile USER must be non-root, got {user_matches}"
    )

    assert re.search(r"(?m)^EXPOSE\s+7860\b", dockerfile), "Dockerfile must EXPOSE 7860"
    assert "43f93ee" in dockerfile, "Dockerfile must pin llama.cpp commit 43f93ee"
    assert "-DGGML_NATIVE=OFF" in dockerfile, (
        "Dockerfile must build with -DGGML_NATIVE=OFF for portable CPU execution"
    )
    assert "kerbal-arch.patch" in dockerfile, "Dockerfile must apply kerbal-arch.patch"
    assert "llama-server" in dockerfile, "Dockerfile must build and copy llama-server"


def test_entrypoint_syntax_and_server_flags() -> None:
    entrypoint = HF_SPACE_DIR / "entrypoint.sh"
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        pytest.skip("bash not available on PATH")

    proc = subprocess.run(
        [bash_bin, "-n", str(entrypoint)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    script = entrypoint.read_text(encoding="utf-8")
    assert "llama-server" in script
    assert "7860" in script
    assert "KERBAL_GGUF_REPO" in script
    assert "KERBAL_GGUF_FILE" in script
    assert "HF_TOKEN" in script
    assert "/tmp/models" in script
    assert "--jinja" in script
    assert "--ctx-size" in script
    assert "8192" in script


def test_kerbal_chat_jinja_tokens() -> None:
    template = (HF_SPACE_DIR / "kerbal-chat.jinja").read_text(encoding="utf-8")
    for marker in ("<|system|>", "<|user|>", "<|assistant|>", "<|eos|>"):
        assert marker in template, f"Missing Kerbal chat marker {marker} in kerbal-chat.jinja"
    assert "add_generation_prompt" in template

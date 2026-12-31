"""Unit tests for deploy/llama-cpp patch, release workflow, chat template, and kerbal run."""

from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path

import jinja2
import pytest
import yaml

from kerbal.infer.cli import _build_chat_prompt
from kerbal.infer.cli import main as cli_main
from kerbal.infer.runner import (
    DEFAULT_CTX_SIZE,
    DEFAULT_HOST,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_PORT,
    HFModelSpec,
    build_llama_command,
    build_run_parser,
    find_llama_binary,
    is_local_model_spec,
    parse_hf_spec,
    resolve_chat_template,
    resolve_model_path,
    select_gguf_filename,
)
from kerbal.infer.runner import main as run_main

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy" / "llama-cpp"
PATCH_PATH = DEPLOY_DIR / "kerbal-arch.patch"
UPSTREAM_COMMIT_PATH = DEPLOY_DIR / "UPSTREAM_COMMIT"
CHAT_TEMPLATE_PATH = DEPLOY_DIR / "kerbal-chat.jinja"
DEPLOY_README_PATH = DEPLOY_DIR / "README.md"
RELEASE_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release-llama.yml"


def _make_executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestDeployLlamaCppPackage:
    def test_patch_exists_and_contains_kerbal_arch(self) -> None:
        assert PATCH_PATH.is_file(), f"Missing patch file: {PATCH_PATH}"
        content = PATCH_PATH.read_text(encoding="utf-8")
        assert len(content) > 1000
        assert "LLM_ARCH_KERBAL" in content
        assert "src/models/kerbal.cpp" in content
        assert "src/llama-arch.cpp" in content
        assert "src/llama-arch.h" in content
        assert "src/llama-model.cpp" in content
        assert "src/models/models.h" in content

    def test_upstream_commit_and_readme(self) -> None:
        assert UPSTREAM_COMMIT_PATH.is_file()
        assert UPSTREAM_COMMIT_PATH.read_text(encoding="utf-8").strip() == "43f93ee"

        assert DEPLOY_README_PATH.is_file()
        readme = DEPLOY_README_PATH.read_text(encoding="utf-8")
        assert "43f93ee" in readme
        assert "-DGGML_METAL=ON" in readme
        assert "-DGGML_CUDA=ON" in readme
        assert "kerbal-chat.jinja" in readme
        assert "Windows" in readme

    def test_kerbal_chat_jinja_matches_cli_prompt(self) -> None:
        assert CHAT_TEMPLATE_PATH.is_file()
        template = jinja2.Template(CHAT_TEMPLATE_PATH.read_text(encoding="utf-8"))
        messages = [
            {"role": "system", "content": "You are Kerbal, a concise coding assistant."},
            {"role": "user", "content": "Write hello world in Python."},
            {"role": "assistant", "content": "print('hello world')"},
            {"role": "user", "content": "Now in C."},
        ]
        rendered = template.render(messages=messages, add_generation_prompt=True)
        expected = _build_chat_prompt(messages)
        assert rendered == expected

        rendered_no_gen = template.render(messages=messages[:2], add_generation_prompt=False)
        assert rendered_no_gen == (
            "<|system|>\nYou are Kerbal, a concise coding assistant.<|eos|>\n"
            "<|user|>\nWrite hello world in Python.<|eos|>\n"
        )


class TestReleaseLlamaWorkflow:
    def test_workflow_yaml_and_matrix_targets(self) -> None:
        assert RELEASE_WORKFLOW_PATH.is_file()
        data = yaml.safe_load(RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

        # PyYAML parses unquoted 'on:' as boolean True.
        triggers = data.get("on", data.get(True))
        assert isinstance(triggers, dict)
        assert "workflow_dispatch" in triggers
        assert "llama-v*" in triggers["push"]["tags"]

        assert data["env"]["LLAMA_CPP_COMMIT"].startswith("43f93ee")

        build_job = data["jobs"]["build"]
        includes = build_job["strategy"]["matrix"]["include"]
        targets = {entry["target"]: entry for entry in includes}
        expected_targets = {
            "macos-arm64-metal",
            "linux-x86_64-cpu",
            "linux-x86_64-cuda",
            "windows-x86_64-cpu",
        }
        assert set(targets.keys()) == expected_targets
        assert targets["macos-arm64-metal"]["os"] == "macos-14"
        assert "-DGGML_METAL=ON" in targets["macos-arm64-metal"]["cmake_args"]
        assert targets["linux-x86_64-cpu"]["os"] == "ubuntu-latest"
        assert targets["linux-x86_64-cuda"]["use_cuda"] is True
        assert "-DGGML_CUDA=ON" in targets["linux-x86_64-cuda"]["cmake_args"]
        assert targets["windows-x86_64-cpu"]["os"] == "windows-latest"
        assert targets["windows-x86_64-cpu"]["archive_ext"] == "zip"

        assert "release" in data["jobs"]
        assert data["jobs"]["release"]["needs"] == "build"


class TestKerbalRunLauncher:
    def test_cli_arg_parsing_defaults_and_flags(self) -> None:
        parser = build_run_parser()
        args = parser.parse_args(["JienWeng/kerbal-mini-500m-GGUF:tq2_0"])
        assert args.model == "JienWeng/kerbal-mini-500m-GGUF:tq2_0"
        assert args.serve is False
        assert args.host == DEFAULT_HOST
        assert args.port == DEFAULT_PORT
        assert args.ctx_size == DEFAULT_CTX_SIZE
        assert args.n_gpu_layers == DEFAULT_N_GPU_LAYERS
        assert args.prompt is None
        assert args.dry_run is False

        serve_args = parser.parse_args(
            [
                "./model.gguf",
                "--serve",
                "--host",
                "0.0.0.0",
                "--port",
                "9090",
                "--ctx-size",
                "4096",
                "-ngl",
                "32",
                "--dry-run",
            ]
        )
        assert serve_args.serve is True
        assert serve_args.host == "0.0.0.0"
        assert serve_args.port == 9090
        assert serve_args.ctx_size == 4096
        assert serve_args.n_gpu_layers == 32
        assert serve_args.dry_run is True

    def test_hf_spec_parsing_and_file_selection(self) -> None:
        spec1 = parse_hf_spec("JienWeng/kerbal-mini-500m-GGUF:tq2_0")
        assert spec1 == HFModelSpec(
            repo_id="JienWeng/kerbal-mini-500m-GGUF", filename=None, quant="tq2_0"
        )
        assert spec1.cache_subdir == "JienWeng__kerbal-mini-500m-GGUF"

        spec2 = parse_hf_spec("JienWeng/kerbal-mini-500m-GGUF:kerbal-mini-500m-tq1_0.gguf")
        assert spec2 == HFModelSpec(
            repo_id="JienWeng/kerbal-mini-500m-GGUF",
            filename="kerbal-mini-500m-tq1_0.gguf",
            quant=None,
        )

        spec3 = parse_hf_spec("JienWeng/kerbal-mini-500m-GGUF/kerbal-mini-500m-tq2_0.gguf")
        assert spec3 == HFModelSpec(
            repo_id="JienWeng/kerbal-mini-500m-GGUF",
            filename="kerbal-mini-500m-tq2_0.gguf",
            quant=None,
        )

        spec4 = parse_hf_spec("hf://JienWeng/kerbal-mini-500m-GGUF")
        assert spec4 == HFModelSpec(
            repo_id="JienWeng/kerbal-mini-500m-GGUF", filename=None, quant=None
        )

        files = [
            "README.md",
            "kerbal-mini-500m-tq1_0.gguf",
            "kerbal-mini-500m-tq2_0.gguf",
        ]
        assert select_gguf_filename(files, quant="tq1_0") == "kerbal-mini-500m-tq1_0.gguf"
        assert select_gguf_filename(files, quant=None) == "kerbal-mini-500m-tq2_0.gguf"

        with pytest.raises(ValueError, match="Invalid Hugging Face spec"):
            parse_hf_spec("not-a-repo:tq2_0")

    def test_local_gguf_resolution(self, tmp_path: Path) -> None:
        local_gguf = tmp_path / "kerbal-mini.gguf"
        local_gguf.write_bytes(b"GGUF")
        assert is_local_model_spec(str(local_gguf)) is True
        assert is_local_model_spec("JienWeng/kerbal-mini-500m-GGUF:tq2_0") is False

        resolved = resolve_model_path(str(local_gguf))
        assert resolved == local_gguf.resolve()

        hf_dry = resolve_model_path(
            "JienWeng/kerbal-mini-500m-GGUF:tq2_0", cache_dir=tmp_path, dry_run=True
        )
        assert hf_dry == tmp_path / "JienWeng__kerbal-mini-500m-GGUF" / "kerbal-mini-500m-GGUF-tq2_0.gguf"

    def test_find_llama_binary_via_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        cli_bin = _make_executable(bin_dir / "llama-cli")
        srv_bin = _make_executable(bin_dir / "llama-server")

        monkeypatch.setenv("KERBAL_LLAMA_BIN", str(bin_dir))
        assert find_llama_binary("llama-cli", fallback_dirs=()) == cli_bin
        assert find_llama_binary("llama-server", fallback_dirs=()) == srv_bin

        monkeypatch.setenv("KERBAL_LLAMA_BIN", str(cli_bin))
        assert find_llama_binary("llama-cli", fallback_dirs=()) == cli_bin
        assert find_llama_binary("llama-server", fallback_dirs=()) == srv_bin

    def test_dry_run_llama_cli_and_serve(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        bin_dir = tmp_path / "llama-bin"
        bin_dir.mkdir()
        cli_bin = _make_executable(bin_dir / "llama-cli")
        srv_bin = _make_executable(bin_dir / "llama-server")
        model_file = tmp_path / "kerbal.gguf"
        model_file.write_bytes(b"GGUF")
        monkeypatch.setenv("KERBAL_LLAMA_BIN", str(bin_dir))

        rc = run_main(
            [
                str(model_file),
                "--prompt",
                "Hello Kerbal",
                "--ctx-size",
                "4096",
                "-ngl",
                "42",
                "--dry-run",
            ]
        )
        assert rc == 0
        cli_tokens = shlex.split(capsys.readouterr().out.strip())
        assert cli_tokens[0] == str(cli_bin)
        assert "-m" in cli_tokens and str(model_file.resolve()) in cli_tokens
        assert "-c" in cli_tokens and "4096" in cli_tokens
        assert "-ngl" in cli_tokens and "42" in cli_tokens
        assert "--jinja" in cli_tokens
        assert "--chat-template-file" in cli_tokens
        assert str(resolve_chat_template()) in cli_tokens
        assert "-p" in cli_tokens and "Hello Kerbal" in cli_tokens
        assert "-st" in cli_tokens

        rc_serve = cli_main(
            [
                "run",
                "JienWeng/kerbal-mini-500m-GGUF:tq2_0",
                "--serve",
                "--host",
                "0.0.0.0",
                "--port",
                "11434",
                "--cache-dir",
                str(tmp_path / "cache"),
                "--dry-run",
            ]
        )
        assert rc_serve == 0
        srv_tokens = shlex.split(capsys.readouterr().out.strip())
        assert srv_tokens[0] == str(srv_bin)
        assert "--host" in srv_tokens and "0.0.0.0" in srv_tokens
        assert "--port" in srv_tokens and "11434" in srv_tokens
        assert "-c" in srv_tokens and str(DEFAULT_CTX_SIZE) in srv_tokens
        assert "-ngl" in srv_tokens and str(DEFAULT_N_GPU_LAYERS) in srv_tokens
        assert "--jinja" in srv_tokens
        assert "--chat-template-file" in srv_tokens

    def test_build_llama_command_helper(self) -> None:
        cmd = build_llama_command(
            binary_path=Path("/usr/local/bin/llama-cli"),
            model_path=Path("/models/kerbal.gguf"),
            serve=False,
            prompt="Hi",
            system_prompt="Be brief.",
            chat_template=CHAT_TEMPLATE_PATH,
        )
        assert cmd == [
            "/usr/local/bin/llama-cli",
            "-m",
            "/models/kerbal.gguf",
            "-c",
            "8192",
            "-ngl",
            "99",
            "--jinja",
            "--chat-template-file",
            str(CHAT_TEMPLATE_PATH),
            "-sys",
            "Be brief.",
            "-p",
            "Hi",
            "-st",
        ]
        assert os.path.isfile(CHAT_TEMPLATE_PATH)

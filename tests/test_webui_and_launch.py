"""Tests for the built-in Web UI (`GET /`, `/v1/vtrino/info`) and launch UX (`vtrino run`, `vtrino pull`)."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests.test_server_http import TEMPLATE, _serve, _text_script
from vtrino_engine import cli
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.launch import format_ready_banner, pull_model


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def test_server_serves_webui_and_info_endpoint(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """`GET /`, `GET /index.html`, and `GET /v1/vtrino/info` work cleanly without affecting API routes."""
    server, addr = _serve(tokenizer, template, _text_script("hello"))
    try:
        for path in ("/", "/index.html", "/?theme=dark"):
            with urllib.request.urlopen(f"http://{addr}{path}", timeout=5) as res:
                assert res.status == 200
                assert "text/html" in res.headers.get("Content-Type", "")
                assert res.headers.get("X-Content-Type-Options") == "nosniff"
                body = res.read().decode("utf-8")
                assert "Vtrino-Engine" in body
                assert "/v1/chat/completions" in body
                assert "/v1/vtrino/stats" in body
        with urllib.request.urlopen(f"http://{addr}/v1/vtrino/info", timeout=5) as res:
            assert res.status == 200
            info = json.loads(res.read().decode("utf-8"))
            assert info["model"] == "Vtrino-V1-Flash"
            assert isinstance(info["backend"], str) and info["backend"]
            assert info["max_total_tokens"] > 0
            assert info["max_output_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()


def test_connect_guide_includes_webui_url(tokenizer: ChatTokenizer, template: ChatTemplate,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    """`vtrino connect` includes the Built-in Web UI URL and quick curl snippet."""
    server, addr = _serve(tokenizer, template, _text_script("ok"))
    try:
        host, port = addr.split(":")
        assert cli.main(["connect", "--host", host, "--port", port]) == 0
        out = capsys.readouterr().out
        assert f"http://{host}:{port}/" in out
        assert "Built-in Web UI:" in out
        assert f"http://{host}:{port}/v1/chat/completions" in out
    finally:
        server.shutdown()
        server.server_close()


def test_ready_banner_formats_loopback_and_wildcard_hosts() -> None:
    """`format_ready_banner` renders a clean box and maps 0.0.0.0 to 127.0.0.1 for clickable local URLs."""
    box = format_ready_banner(host="0.0.0.0", port=18085, backend_label="CUDA (RTX 3090)")
    assert "http://127.0.0.1:18085/" in box
    assert "http://127.0.0.1:18085/v1" in box
    assert "CUDA (RTX 3090)" in box
    assert "vtrino top --port 18085" in box


def test_cli_run_rejects_remote_without_flag_and_missing_dir_with_no_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino run` enforces loopback safety and fails clearly on missing model with `--no-download`."""
    assert cli.main(["run", "--host", "0.0.0.0"]) == 2
    assert "--allow-remote" in capsys.readouterr().err

    missing = tmp_path / "does-not-exist"
    assert cli.main(["run", str(missing), "--backend", "reference", "--no-download"]) == 2
    assert "vtrino-manifest.json" in capsys.readouterr().err


def test_pull_model_skips_download_when_manifest_matches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`pull_model` returns immediately when a local directory already matches the pinned manifest SHA-256."""
    root = tmp_path.resolve()
    payload = b'{"schema_version": 1}\n'
    (root / "vtrino-manifest.json").write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    got = pull_model(target_dir=root, manifest_sha256=sha)
    assert got == root
    assert "already verified" in capsys.readouterr().err


def test_cli_pull_rejects_mismatched_manifest_after_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino pull` fails closed if the downloaded manifest SHA-256 does not match the pin."""
    import huggingface_hub

    root = tmp_path.resolve()

    def fake_download(*, repo_id: str, local_dir: str, **_kw: Any) -> str:
        del repo_id
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "vtrino-manifest.json").write_bytes(b"{}")
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    assert cli.main(["pull", "--dir", str(root), "--manifest-sha256", "0" * 64]) == 2
    assert "does not match expected pin" in capsys.readouterr().err

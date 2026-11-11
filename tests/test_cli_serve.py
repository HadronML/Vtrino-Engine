"""CLI `vtrino serve`: 起動の検査と、実重みの読込が範囲外であることの明示（CPU・loopback）。"""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from vtrino_engine.cli import main


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_serve_root_requires_manifest_pin_and_excludes_toy(tmp_path: Path) -> None:
    """配布 root は manifest の外部 SHA pin が必須。--toy との同時指定は拒否（どちらで起動したか曖昧にしない）。"""
    assert main(["serve", "--root", str(tmp_path), "--backend", "reference"]) != 0
    assert main(["serve", "--root", str(tmp_path), "--toy", "--backend", "reference", "--manifest-sha256", "0" * 64]) != 0


def test_serve_root_with_wrong_pin_is_blocked(tmp_path: Path) -> None:
    """manifest の SHA が pin と違えば起動しない（重みを読む前に止める）。"""
    (tmp_path / "vtrino-manifest.json").write_text("{}")
    assert main(["serve", "--root", str(tmp_path), "--backend", "reference", "--manifest-sha256", "0" * 64]) != 0


def test_serve_requires_backend_choice() -> None:
    """backend は明示が必要（黙って既定の計算を選ばない）。"""
    rc = main(["serve", "--toy"])
    assert rc != 0


def test_serve_rejects_non_loopback_host_without_explicit_opt_in() -> None:
    """外部公開は既定で拒否する（loopback 以外の bind は明示の危険フラグが必要）。"""
    rc = main(["serve", "--toy", "--host", "0.0.0.0", "--port", str(_free_port())])
    assert rc != 0


def test_toy_serve_answers_health_and_models() -> None:
    """toy の合成モデルで起動し、/health と /v1/models が応答する（別 process・実 CLI）。"""
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "vtrino_engine", "serve", "--toy", "--backend", "reference", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        body = None
        while time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/health")
                body = json.loads(conn.getresponse().read())
                conn.close()
                break
            except (ConnectionRefusedError, OSError):
                if proc.poll() is not None:
                    raise AssertionError(proc.stderr.read() if proc.stderr else "exit")
                time.sleep(0.5)
        assert body == {"status": "ok"}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/v1/models")
        models = json.loads(conn.getresponse().read())
        conn.close()
        assert models["data"][0]["id"] == "Vtrino-V1-Flash"
    finally:
        proc.terminate()
        proc.wait(timeout=30)


@pytest.mark.parametrize("command", ["check", "serve"])
def test_known_commands_are_listed_in_help(command: str) -> None:
    """ヘルプに両コマンドが出る（serve を未実装のまま成功扱いしない）。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "--help"], capture_output=True, text=True, check=False)
    assert command in result.stdout

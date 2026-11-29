"""E-H16a: glibc の malloc の設定（mmap 閾値の固定・malloc_trim）の CPU 検査。

- glibc 以外（macOS）は何もせず applied=false と理由を返す（黙って成功扱いにしない）。
- 値の検査（正の整数）。
- Linux（glibc）では mallopt・malloc_trim が成功する（Linux でだけ実行）。
"""

from __future__ import annotations

import sys

import pytest

from vtrino_engine import runtime_malloc as rm


def test_non_glibc_platform_reports_not_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rm, "_libc", lambda: None)
    assert rm.configure() == {"applied": False, "reason": "glibc mallopt is not available on this platform"}
    assert rm.trim()["applied"] is False


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_thresholds_must_be_positive_integers(bad: object) -> None:
    with pytest.raises(ValueError):
        rm.configure(mmap_threshold=bad)  # type: ignore[arg-type]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc が要る")
def test_linux_configure_and_trim() -> None:
    got = rm.configure()
    assert got["applied"] is True and got["mallopt_rc"] == [1, 1]
    assert rm.trim()["applied"] is True


def test_cli_passes_the_malloc_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """`vtrino serve --malloc fixed-trim` が serve に渡る（既定は default）。"""
    from typing import Any

    from vtrino_engine import cli, serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64, "--backend", "torch", "--device", "cuda:0"]
    assert cli.main([*base, "--malloc", "fixed-trim"]) == 0 and got["malloc_policy"] == "fixed-trim"
    assert cli.main(base) == 0 and got["malloc_policy"] == "default"


def test_server_trims_after_each_request_only_when_asked(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """ServerConfig(trim_after_request=True) の時だけ、各 request の後に runtime_malloc.trim を呼ぶ。"""
    import json
    import threading
    import urllib.request
    from pathlib import Path

    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
    from vtrino_engine.server.app import ServerConfig, make_server

    calls: list[int] = []
    monkeypatch.setattr(rm, "trim", lambda: calls.append(1) or {"applied": True})
    root = Path(str(tmp_path))
    _, sha = _write_distribution(root, toy_geometry())
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None))
    for flag, want in ((False, 0), (True, 1)):
        calls.clear()
        server = make_server(eng, ServerConfig(host="127.0.0.1", port=0, max_queue=1, request_timeout=60.0, trim_after_request=flag))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            body = json.dumps({"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": f"t{flag}"}], "max_tokens": 2}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                assert resp.status == 200
        finally:
            server.shutdown()
            server.server_close()
        assert len(calls) == want

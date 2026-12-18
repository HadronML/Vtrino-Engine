"""CLI `vtrino serve`: 起動の検査と、実重みの読込が範囲外であることの明示（CPU・loopback）。"""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.cli import main


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_serve_root_defaults_to_official_manifest_pin_and_excludes_toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """配布 root の --manifest-sha256 省略時は公式 pin を既定とし、明示指定で上書き可能。--toy との同時指定は拒否。"""
    from vtrino_engine.launch import OFFICIAL_MANIFEST_SHA256

    assert main(["serve", "--root", str(tmp_path), "--backend", "reference"]) != 0
    assert main(["serve", "--root", str(tmp_path), "--toy", "--backend", "reference"]) != 0

    captured: list[str] = []

    def _fake_serve(**kw: object) -> int:
        captured.append(str(kw["manifest_sha256"]))
        return 0

    monkeypatch.setattr("vtrino_engine.serve.run_distribution_server", _fake_serve)
    assert main(["serve", "--root", str(tmp_path), "--backend", "reference"]) == 0
    assert captured[-1] == OFFICIAL_MANIFEST_SHA256
    custom = "a" * 64
    assert main(["serve", "--root", str(tmp_path), "--manifest-sha256", custom, "--backend", "reference"]) == 0
    assert captured[-1] == custom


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
        [sys.executable, "-m", "vtrino_engine", "serve", "--toy", "--backend", "reference", "--speculative", "off", "--host", "127.0.0.1", "--port", str(port)],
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


@pytest.mark.parametrize("mode", [None, "dynamic", "fixed"])
@pytest.mark.parametrize("backend", ["toy", "reference", "torch", "mlx"])
def test_serve_forwards_p2t_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str | None, backend: str,
) -> None:
    """既定の dynamic と明示した方式を、backend を問わず起動経路へそのまま渡す。"""
    from vtrino_engine import serve

    captured: dict[str, Any] = {}

    def run_server(**kwargs: Any) -> int:
        captured.update(kwargs)
        return 17

    monkeypatch.setattr(serve, "run_toy_server", run_server)
    monkeypatch.setattr(serve, "run_distribution_server", run_server)
    if backend == "toy":
        arguments = ["serve", "--toy", "--backend", "reference"]
    else:
        arguments = ["serve", "--root", str(tmp_path), "--manifest-sha256", "0" * 64, "--backend", backend]
        if backend == "torch":
            arguments.extend(["--device", "cpu"])
        if backend == "mlx":
            arguments.extend(["--speculative", "off"])  # MLX の投機は E-G 以降（既定の auto は明示 BLOCK）
    if mode is not None:
        arguments.extend(["--p2t-mode", mode])

    assert main(arguments) == 17
    assert captured["p2t_mode"] == ("dynamic" if mode is None else mode)


@pytest.mark.parametrize("mode_arguments", [["--p2t-mode", "unknown"], ["--p2t-mode", "Dynamic"], ["--p2t-mode"]])
def test_serve_rejects_invalid_p2t_mode_before_startup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode_arguments: list[str],
) -> None:
    """未知の方式・大文字の方式・値の省略は、起動前に argparse で拒否する。"""
    from vtrino_engine import serve

    def unexpected_start(**kwargs: Any) -> int:
        pytest.fail("Invalid P2T modes must not start a server.")

    monkeypatch.setattr(serve, "run_toy_server", unexpected_start)
    with pytest.raises(SystemExit) as error:
        main(["serve", "--toy", "--backend", "reference", *mode_arguments])
    assert error.value.code == 2
    assert "--p2t-mode" in capsys.readouterr().err


def test_serve_help_describes_p2t_modes_and_default(capsys: pytest.CaptureFixture[str]) -> None:
    """ヘルプは公開名 --p2pr-*（--p2pr-mode と既定 dynamic・比較用途 fixed）を表示し、旧 --p2t-* は隠す。"""
    with pytest.raises(SystemExit) as error:
        main(["serve", "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--p2pr-mode {dynamic,fixed}" in help_text
    assert "--p2t-mode" not in help_text
    assert "default: dynamic" in help_text
    assert "comparison" in help_text


def test_p2pr_flags_and_legacy_p2t_aliases_both_work(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """公開 --p2pr-* と後方互換 --p2t-* の両方が serve / check で同じ設定値へ解決される。"""
    from vtrino_engine import check, serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.clear()
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64, "--backend", "reference"]
    assert main([*base, "--p2pr-mode", "fixed", "--p2pr-threshold", "0.03", "--p2pr-budget-slots", "4000",
                 "--p2pr-policy-experiment"]) == 0
    assert got["p2t_mode"] == "fixed"
    assert got["policy_experiment"] is True
    assert got["settings_overrides"]["p2t_threshold"] == pytest.approx(0.03)
    assert got["settings_overrides"]["p2t_budget_slots"] == 4000

    # check --help shows --vtrino-p2pr-* and hides --vtrino-p2t-*, while both work at runtime
    with pytest.raises(SystemExit):
        check.main(["--help"])
    chk_help = capsys.readouterr().out
    assert "--vtrino-p2pr-budget-slots" in chk_help
    assert "--vtrino-p2t-budget-slots" not in chk_help
    assert check.main(["--target", "nvidia-32gb-12gb", "--vtrino-p2pr-budget-slots", "5500", "--json"]) == 0
    assert check.main(["--target", "nvidia-32gb-12gb", "--vtrino-p2t-budget-slots", "5500", "--json"]) == 0


@pytest.mark.parametrize("command", ["check", "serve"])
def test_known_commands_are_listed_in_help(command: str) -> None:
    """ヘルプに両コマンドが出る（serve を未実装のまま成功扱いしない）。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "--help"], capture_output=True, text=True, check=False)
    assert command in result.stdout


def test_toy_serve_default_speculation_is_a_reasoned_block(capsys: pytest.CaptureFixture[str]) -> None:
    """既定の投機（auto）は toy の配布（drafter 無し）で理由付き BLOCK。投機なしは --speculative off の明示だけ（E-F4）。

    toy は配布を持たないため、auto は drafter で解決できない。起動の前に BLOCK し、stderr に理由を出して非 0 で終わる。
    """
    rc = main(["serve", "--toy", "--backend", "reference", "--port", str(_free_port())])
    assert rc != 0
    assert "speculative=auto" in capsys.readouterr().err


def test_mlx_serve_checks_pin_before_backend_capabilities(capsys: pytest.CaptureFixture[str]) -> None:
    """MLXも先に外部pinを検査し、autoを理由に固定の入口BLOCKへ落とさない。"""
    rc = main(["serve", "--root", "/nonexistent-root-for-check", "--backend", "mlx", "--manifest-sha256", "0" * 64])
    assert rc != 0
    assert "vtrino-manifest.json" in capsys.readouterr().err


def test_speculative_option_maps_auto_off_and_blocks() -> None:
    """--speculative の値: auto は既定の語（auto）、off は None、4/8 は明示の block。語彙外は argparse が拒否する。"""
    from vtrino_engine.cli import _speculative_option
    from vtrino_engine.engine import SPECULATIVE_AUTO
    from vtrino_engine.speculative import SpeculativeConfig

    assert _speculative_option("auto") == SPECULATIVE_AUTO
    assert _speculative_option("off") is None
    assert _speculative_option("8") == SpeculativeConfig(block=8)
    with pytest.raises(SystemExit):
        main(["serve", "--toy", "--backend", "reference", "--speculative", "16"])


def test_serve_cuda_fast_path_defaults_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA では高速経路と `--gpu-standin balanced` が既定 on、`--no-...`/`--gpu-standin 0` で個別無効化でき、他 backend は既定 off。"""
    from vtrino_engine import serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.clear()
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64]

    # CUDA 既定: 高速経路すべて on + gpu_standin="auto"（24GB+/5000slot以上は0、12-16GBはbalanced）+ verify_graph=None(auto)
    assert main([*base, "--backend", "torch", "--device", "cuda:0"]) == 0
    for key in ("qsa_prefill_batched", "qsa_triton_attention", "routed_prefill_bf16", "prefill_observe_gpu",
                "ram_handshake", "ram_handshake_loads", "spec_state_capture", "drafter_shared_head",
                "routed_int8", "expert_prefetch", "prefetch_rule"):
        assert got[key] is True, key
    assert got["gpu_standin"] == "auto"
    assert got["verify_graph"] is None

    # 明示指定: --gpu-standin balanced はそのまま渡る
    assert main([*base, "--backend", "torch", "--device", "cuda:0", "--gpu-standin", "balanced"]) == 0
    assert got["gpu_standin"] == "balanced"

    # 明示 opt-out: --no-prefill-fast, --no-ram-handshake, --gpu-standin 0, --no-routed-int8
    assert main([*base, "--backend", "torch", "--device", "cuda:0",
                 "--no-prefill-fast", "--no-ram-handshake", "--gpu-standin", "0", "--no-routed-int8"]) == 0
    for key in ("qsa_prefill_batched", "qsa_triton_attention", "routed_prefill_bf16", "prefill_observe_gpu",
                "ram_handshake", "ram_handshake_loads", "prefetch_rule", "routed_int8"):
        assert got[key] is False, key
    assert got["gpu_standin"] == "0"

    # torch CPU / reference は CUDA・MLX 高速経路すべて既定 off
    for extra in (["--backend", "torch", "--device", "cpu"], ["--backend", "reference"]):
        assert main([*base, *extra]) == 0
        for key in ("qsa_prefill_batched", "qsa_triton_attention", "routed_prefill_bf16", "prefill_observe_gpu",
                    "ram_handshake", "ram_handshake_loads", "spec_state_capture", "drafter_shared_head",
                    "verify_graph", "routed_int8", "expert_prefetch", "prefetch_rule"):
            assert got[key] is False, (extra, key)
        assert got["gpu_standin"] == "0"

    # MLX は CUDA 専用経路は off、MLX 高速経路（dynamic_block=1, gdn_kernel=on, routed_kernel=on, spec_state_capture, expert_prefetch）は既定 on
    assert main([*base, "--backend", "mlx"]) == 0
    for key in ("qsa_prefill_batched", "qsa_triton_attention", "routed_prefill_bf16", "prefill_observe_gpu",
                "ram_handshake", "ram_handshake_loads", "drafter_shared_head", "verify_graph", "routed_int8",
                "prefetch_rule"):
        assert got[key] is False, key
    assert got["gpu_standin"] == "0"
    assert got["mlx_dynamic_block"] == 1
    assert got["mlx_gdn_kernel"] is True
    assert got["mlx_routed_kernel"] is True
    assert got["spec_state_capture"] is True
    assert got["expert_prefetch"] is True
    # MLX 明示 opt-out
    assert main([*base, "--backend", "mlx", "--mlx-dynamic-block", "32", "--mlx-gdn-kernel", "off",
                 "--mlx-routed-kernel", "off", "--no-spec-state-capture", "--no-expert-prefetch"]) == 0
    assert got["mlx_dynamic_block"] == 32
    assert got["mlx_gdn_kernel"] is False
    assert got["mlx_routed_kernel"] is False
    assert got["spec_state_capture"] is False
    assert got["expert_prefetch"] is False
    # 非 MLX バックエンドに --mlx-routed-kernel を渡すとエラー終了する
    assert main([*base, "--backend", "torch", "--device", "cpu", "--mlx-routed-kernel", "on"]) == 2
    # --request-timeout 既定は無制限（None）、正数指定はその秒数、負数はエラー終了
    assert main([*base, "--backend", "torch", "--device", "cuda:0"]) == 0
    assert got["request_timeout"] is None
    assert main([*base, "--backend", "torch", "--device", "cuda:0", "--request-timeout", "45.5", "--kv-placement", "ram_pinned"]) == 0
    assert got["request_timeout"] == 45.5
    assert got["settings_overrides"]["kv_placement"] == "ram_pinned"
    assert main([*base, "--backend", "torch", "--device", "cuda:0", "--request-timeout", "-1"]) == 2

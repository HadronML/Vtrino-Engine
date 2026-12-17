"""Tests for `vtrino chat` terminal REPL, `vtrino run` / `vtrino pull` launch UX, preflight checks, and `/v1/vtrino/info`."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.request
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

from tests.test_server_http import TEMPLATE, _serve, _text_script
from vtrino_engine import cli
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.config.hardware import GiB, HardwareInfo
from vtrino_engine.errors import BlockError
from vtrino_engine.launch import format_ready_banner, preflight_hardware_check, pull_model
from vtrino_engine.repl import ChatSession, handle_slash_command, run_chat_repl


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def test_server_exposes_api_info_without_webui(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """API servers expose `/v1/vtrino/info` and do not serve a Web UI at `/`."""
    server, addr = _serve(tokenizer, template, _text_script("hello"))
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://{addr}/", timeout=5)
        assert exc_info.value.code == 404

        with urllib.request.urlopen(f"http://{addr}/v1/vtrino/info", timeout=5) as res:
            assert res.status == 200
            info = json.loads(res.read().decode("utf-8"))
            assert info["model"] == "Vtrino-V1-Flash"
            assert isinstance(info["backend"], str) and info["backend"]
            assert info["max_total_tokens"] > 0
            assert info["max_output_tokens"] > 0
            assert info["fast_mode"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_connect_guide_includes_api_and_terminal_chat(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """`vtrino connect` prints OpenAI, Anthropic, terminal chat attach command, and quick curl snippet."""
    server, addr = _serve(tokenizer, template, _text_script("ok"))
    try:
        host, port = addr.split(":")
        assert cli.main(["connect", "--host", host, "--port", port]) == 0
        out = capsys.readouterr().out
        assert f"vtrino chat --url http://{host}:{port}" in out
        assert f"http://{host}:{port}/v1/chat/completions" in out
        assert "Built-in Web UI" not in out
    finally:
        server.shutdown()
        server.server_close()


def test_ready_banner_formats_api_endpoints_and_chat_attach() -> None:
    """`format_ready_banner` renders API endpoints + chat attach/monitor/connect commands without Web UI."""
    box = format_ready_banner(host="0.0.0.0", port=18085, backend_label="CUDA (RTX 3090)")
    assert "Vtrino-Engine API ready" in box
    assert "http://127.0.0.1:18085/v1" in box
    assert "vtrino chat --attach --port 18085" in box
    assert "vtrino top --port 18085" in box
    assert "Web UI" not in box


def test_chat_repl_streams_thinking_and_answer_and_handles_commands(
    tokenizer: ChatTokenizer, template: ChatTemplate,
) -> None:
    """`vtrino chat` REPL streams thinking + content, supports multi-line input, slash commands, and `/bye`."""
    server, addr = _serve(tokenizer, template, _text_script("step 1</think>\n\nHello from Vtrino!"))
    try:
        session = ChatSession(base_url=f"http://{addr}", verbose=True)
        user_script = io.StringIO(
            "/?\n"
            "/think low\n"
            "/system Be concise.\n"
            '"""\n'
            "hello\n"
            "world\n"
            '"""\n'
            "/stats\n"
            "/clear\n"
            "/bye\n"
        )
        out = io.StringIO()
        err = io.StringIO()
        rc = run_chat_repl(session, header="Test Chat", interactive=True, inp=user_script, out=out, err=err)
        assert rc == 0
        assert err.getvalue() == ""
        rendered = out.getvalue()
        assert "Available commands:" in rendered
        assert "Reasoning effort set to low." in rendered
        assert "System prompt updated." in rendered
        assert "Thinking..." in rendered
        assert "step 1" in rendered
        assert "...done thinking." in rendered
        assert "Hello from Vtrino!" in rendered
        assert "tok/s" in rendered
        assert "Last turn:" in rendered
        assert "Cleared conversation history." in rendered
        assert session.messages == []
    finally:
        server.shutdown()
        server.server_close()


def test_chat_cli_attach_one_shot_and_unreachable_block(
    tokenizer: ChatTokenizer, template: ChatTemplate, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino chat --url ... -p ...` streams one reply and exits 0; unreachable server exits 2 with BLOCK."""
    server, addr = _serve(tokenizer, template, _text_script("thought</think>\n\nQuick answer"))
    try:
        assert cli.main(["chat", "--url", f"http://{addr}", "--no-show-thinking", "-p", "hi"]) == 0
        out = capsys.readouterr().out
        assert "Quick answer" in out
        assert "thought" not in out
    finally:
        server.shutdown()
        server.server_close()

    assert cli.main(["chat", "--url", f"http://{addr}", "-p", "hi"]) == 2
    assert "cannot reach Vtrino-Engine" in capsys.readouterr().err


def test_chat_slash_command_validation() -> None:
    """Slash commands validate arguments cleanly without raising uncaught exceptions."""
    session = ChatSession(base_url="http://127.0.0.1:18085")
    buf = io.StringIO()
    assert handle_slash_command(session, "/think invalid", out=buf) is None
    assert "Unknown reasoning level" in buf.getvalue()

    buf = io.StringIO()
    assert handle_slash_command(session, "/set temperature 0.6", out=buf) is None
    assert session.temperature == pytest.approx(0.6)

    buf = io.StringIO()
    assert handle_slash_command(session, "/set max_tokens 1024", out=buf) is None
    assert session.max_tokens == 1024

    buf = io.StringIO()
    assert handle_slash_command(session, "/show-thinking off", out=buf) is None
    assert session.show_thinking is False

    buf = io.StringIO()
    assert handle_slash_command(session, "/bye", out=buf) == "exit"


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


_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _disk(free_gib: float) -> Any:
    free = int(free_gib * GiB)
    return lambda _path: _DiskUsage(free * 2, free, free)


def test_preflight_blocks_low_memory_apple_and_nvidia_before_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Preflight rejects <32 GB Apple Silicon, 8 GB NVIDIA VRAM, 16 GB RAM + 12 GB VRAM, and low disk BEFORE download."""
    root = tmp_path / "model"

    for ram_gb, metal_gb in ((16, 11), (24, 18)):
        hw_mac = HardwareInfo(
            ram_gb * GiB, ram_gb * GiB, ram_gb * GiB, 0, True, f"Apple {ram_gb}GB",
            host_available_bytes=(ram_gb - 4) * GiB, metal_working_set_bytes=metal_gb * GiB,
            nvme_capacity_known=False,
        )
        with pytest.raises(BlockError) as exc_info:
            preflight_hardware_check(
                backend="mlx", device=None, root=root, will_download=True,
                detect=lambda _hw=hw_mac, **_kw: _hw, disk_usage=_disk(300),
            )
        msg = str(exc_info.value)
        assert "at least 32 GB unified memory" in msg
        assert "sudo sysctl iogpu.wired_limit_mb=" not in msg
        assert "--ignore-hardware-check" in msg

    hw_8g = HardwareInfo(
        8 * GiB, int(7.5 * GiB), 32 * GiB, 0, False, "RTX 4060 8GB",
        host_available_bytes=28 * GiB, nvme_capacity_known=False,
    )
    with pytest.raises(BlockError) as exc_info:
        preflight_hardware_check(
            backend="torch", device="cuda:0", root=root, will_download=True,
            detect=lambda **_kw: hw_8g, disk_usage=_disk(300),
        )
    assert "at least 12 GB GPU VRAM" in str(exc_info.value)

    hw_16g_ram = HardwareInfo(
        12 * GiB, int(11.4 * GiB), 16 * GiB, 0, False, "RTX 3060 12GB",
        host_available_bytes=14 * GiB, nvme_capacity_known=False,
    )
    with pytest.raises(BlockError) as exc_info:
        preflight_hardware_check(
            backend="torch", device="cuda:0", root=root, will_download=True,
            detect=lambda **_kw: hw_16g_ram, disk_usage=_disk(300),
        )
    assert "Insufficient system RAM" in str(exc_info.value)

    hw_ok = HardwareInfo(
        12 * GiB, int(11.4 * GiB), 32 * GiB, 0, False, "RTX 3060 12GB",
        host_available_bytes=27 * GiB, nvme_capacity_known=False,
    )
    with pytest.raises(BlockError) as exc_info:
        preflight_hardware_check(
            backend="torch", device="cuda:0", root=root, will_download=True,
            detect=lambda **_kw: hw_ok, disk_usage=_disk(50),
        )
    assert "insufficient disk space" in str(exc_info.value)

    warnings = preflight_hardware_check(
        backend="torch", device="cuda:0", root=root, will_download=True,
        ignore_hardware_check=True, detect=lambda **_kw: hw_8g, disk_usage=_disk(50),
    )
    assert warnings == []
    assert "WARNING: --ignore-hardware-check bypassed" in capsys.readouterr().err


def test_preflight_passes_valid_hardware_and_warns_when_headroom_is_tight(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Valid 32 GB+ systems pass; 24 GB RAM / busy 32 GB Mac emit clear headroom warnings; 64 GB stays quiet."""
    root = tmp_path / "model"

    hw_mac32 = HardwareInfo(
        32 * GiB, 32 * GiB, 32 * GiB, 0, True, "Apple M6 32GB",
        host_available_bytes=27 * GiB, metal_working_set_bytes=26_800_603_136,
        nvme_capacity_known=False,
    )
    warns = preflight_hardware_check(
        backend="mlx", device=None, root=root, will_download=False,
        detect=lambda **_kw: hw_mac32, disk_usage=_disk(10),
    )
    assert len(warns) == 1
    assert "tight unified memory headroom" in warns[0]
    assert "WARNING:" in capsys.readouterr().err

    hw_mac64 = HardwareInfo(
        64 * GiB, 64 * GiB, 64 * GiB, 0, True, "Apple M4 Max 64GB",
        host_available_bytes=52 * GiB, metal_working_set_bytes=48 * GiB,
        nvme_capacity_known=False,
    )
    assert preflight_hardware_check(
        backend="mlx", device=None, root=root, will_download=False,
        detect=lambda **_kw: hw_mac64,
    ) == []
    assert capsys.readouterr().err == ""

    hw_24g_ram = HardwareInfo(
        12 * GiB, int(11.4 * GiB), 24 * GiB, 0, False, "RTX 3060 12GB",
        host_available_bytes=20 * GiB, nvme_capacity_known=False,
    )
    warns_cuda = preflight_hardware_check(
        backend="torch", device="cuda:0", root=root, will_download=True,
        detect=lambda **_kw: hw_24g_ram, disk_usage=_disk(200),
    )
    assert any("32 GB+ recommended" in w for w in warns_cuda)
    assert "WARNING:" in capsys.readouterr().err

    hw_24vram_busy = HardwareInfo(
        24 * GiB, int(23.4 * GiB), 32 * GiB, 0, False, "RTX 3090 24GB",
        host_available_bytes=16 * GiB, nvme_capacity_known=False,
    )
    assert preflight_hardware_check(
        backend="torch", device="cuda:0", root=root, will_download=False,
        detect=lambda **_kw: hw_24vram_busy,
    ) == []


def test_cli_run_and_chat_stop_at_preflight_before_calling_pull_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Neither `vtrino run` nor `vtrino chat` invokes `pull_model` when preflight rejects insufficient hardware."""
    from vtrino_engine import launch, repl
    from vtrino_engine.config import hardware

    pulled = False

    def fail_if_called(**_kw: Any) -> Path:
        nonlocal pulled
        pulled = True
        raise AssertionError("pull_model must not be called after preflight block")

    hw_16g_mac = HardwareInfo(
        16 * GiB, 16 * GiB, 16 * GiB, 0, True, "Apple M2 16GB",
        host_available_bytes=12 * GiB, metal_working_set_bytes=11 * GiB,
        nvme_capacity_known=False,
    )
    monkeypatch.setattr(launch, "pull_model", fail_if_called)
    monkeypatch.setattr(repl, "pull_model", fail_if_called)
    monkeypatch.setattr(hardware, "detect_hardware", lambda **_kw: hw_16g_mac)

    for sub in ("run", "chat"):
        rc = cli.main([sub, str(tmp_path / "missing-model"), "--backend", "mlx"])
        assert rc == 2
        assert not pulled
        assert "at least 32 GB unified memory" in capsys.readouterr().err


def test_serve_cuda_capacity_gate_blocks_low_vram_and_forwards_ignore_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cuda_capacity_gate` blocks 8 GB VRAM / 16 GB RAM before weight load, and `vtrino serve` wires `--ignore-hardware-check`."""
    from vtrino_engine import serve
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.memory import target_geometry
    from vtrino_engine.config.resolved import ResolvedExecutionPlan

    g = target_geometry()
    cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": g.hidden, "num_hidden_layers": g.num_layers, "num_experts": g.routed_experts,
            "num_experts_per_tok": g.top_k, "moe_intermediate_size": g.moe_intermediate,
            "shared_expert_intermediate_size": g.shared_intermediate, "num_attention_heads": g.query_heads,
            "num_key_value_heads": g.kv_heads, "head_dim": g.head_dim, "layer_types": list(g.layer_types),
            "linear_num_key_heads": g.gdn_key_heads, "linear_num_value_heads": g.gdn_value_heads,
            "linear_key_head_dim": g.gdn_key_dim, "linear_value_head_dim": g.gdn_value_dim,
            "linear_conv_kernel_dim": g.gdn_conv_kernel, "indexer_n_heads": g.indexer_heads,
            "indexer_head_dim": g.indexer_head_dim, "indexer_compress_ratio": g.indexer_compress_ratio,
            "hc_count": g.hc_count, "hc_lowrank": g.hc_lowrank, "ngram_size": g.ngram_size,
            "heads_per_ngram": g.heads_per_ngram, "ple_embed_dim": g.ple_embed_dim,
            "ple_conv_kernel_size": g.ple_conv_kernel, "ple_layer_ids": list(g.ple_layer_ids),
            "vocab_size": g.vocab_size, "ngram_vocab_size_base": g.ngram_base,
            "make_ngram_vocab_size_divisible_by": g.vocab_divisor, "rope_parameters": {},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "vtrino-manifest.json").write_text("{}", encoding="utf-8")
    pin = hashlib.sha256(b"{}").hexdigest()

    settings = load_settings(None, {"backend": "torch", "device": "cuda:0", "kv_placement": "ram_pinned"})
    execution = ResolvedExecutionPlan.from_settings(settings)

    hw_ok = HardwareInfo(12 * GiB, int(11.4 * GiB), 32 * GiB, 0, False, "RTX 3060 12GB", host_available_bytes=26 * GiB, nvme_capacity_known=False)
    plan = serve.cuda_capacity_gate(tmp_path, manifest_sha256=pin, settings=settings, execution=execution, gpu_slots=1836, detect=lambda **_kw: hw_ok)
    assert plan.fits

    hw_8g = HardwareInfo(8 * GiB, int(7.5 * GiB), 32 * GiB, 0, False, "RTX 4060 8GB", host_available_bytes=26 * GiB, nvme_capacity_known=False)
    with pytest.raises(BlockError, match="at least 12 GB GPU VRAM"):
        serve.cuda_capacity_gate(tmp_path, manifest_sha256=pin, settings=settings, execution=execution, gpu_slots=0, detect=lambda **_kw: hw_8g)

    with pytest.raises(BlockError, match="does not match external pin"):
        serve.cuda_capacity_gate(tmp_path, manifest_sha256="0" * 64, settings=settings, execution=execution, detect=lambda **_kw: hw_ok)

    captured: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    assert cli.main([
        "serve", "--root", str(tmp_path), "--manifest-sha256", pin,
        "--backend", "torch", "--device", "cuda:0", "--ignore-hardware-check",
    ]) == 0
    assert captured["ignore_hardware_check"] is True


def test_detect_hardware_cuda_marks_nvme_unknown_without_nvme_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`detect_hardware(backend='cuda')` must set `nvme_capacity_known=False` when `nvme_dir=None` (regression test)."""
    import sys
    import types

    from vtrino_engine.config import hardware

    class _FakeProps:
        name = "NVIDIA GeForce RTX 3090"
        is_integrated = False

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda _idx: _FakeProps(),
        mem_get_info=lambda _idx: (23 * GiB, 24 * GiB),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(hardware, "_host_available_bytes", lambda: 180 * GiB)

    hw_no_dir = hardware.detect_hardware(backend="cuda", device_index=0)
    assert hw_no_dir.nvme_capacity_known is False
    assert hw_no_dir.nvme_free_bytes == 0

    hw_with_dir = hardware.detect_hardware(nvme_dir=str(tmp_path), backend="cuda", device_index=0)
    assert hw_with_dir.nvme_capacity_known is True
    assert hw_with_dir.nvme_free_bytes > 0


def test_select_best_cuda_device_picks_max_free_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-GPU auto-selection picks the CUDA device with the most free VRAM (tie-breaking on total VRAM, then index)."""
    import sys

    from vtrino_engine.launch import CudaGpuInfo, detect_default_backend, select_best_cuda_device

    gpus_busy0 = [
        CudaGpuInfo(0, "RTX 3090", int(1.5 * GiB), 24 * GiB),
        CudaGpuInfo(1, "RTX 3090", int(23.4 * GiB), 24 * GiB),
    ]
    assert select_best_cuda_device(gpus_busy0).index == 1

    gpus_mixed = [
        CudaGpuInfo(0, "RTX 4060", int(7.5 * GiB), 8 * GiB),
        CudaGpuInfo(1, "RTX 4090", int(23.1 * GiB), 24 * GiB),
    ]
    assert select_best_cuda_device(gpus_mixed).index == 1

    gpus_tie_free = [
        CudaGpuInfo(0, "RTX 3060", 12 * GiB, 12 * GiB),
        CudaGpuInfo(1, "RTX 3090", 12 * GiB, 24 * GiB),
    ]
    assert select_best_cuda_device(gpus_tie_free).index == 1

    gpus_exact_tie = [
        CudaGpuInfo(0, "RTX 3090", 23 * GiB, 24 * GiB),
        CudaGpuInfo(1, "RTX 3090", 23 * GiB, 24 * GiB),
    ]
    assert select_best_cuda_device(gpus_exact_tie).index == 0

    monkeypatch.setattr(sys, "platform", "linux")
    backend, device, label = detect_default_backend(list_gpus=lambda: gpus_busy0)
    assert backend == "torch"
    assert device == "cuda:1"
    assert "cuda:1" in label and "2 GPUs" in label


def test_check_port_available_messages_for_vtrino_multi_gpu_and_other_process() -> None:
    """Port precheck distinguishes running Vtrino (with/without spare GPU+RAM) from unrelated processes."""
    from vtrino_engine.launch import CudaGpuInfo, check_port_available

    # Ephemeral port 0 is always allowed
    check_port_available("127.0.0.1", 0, port_in_use=lambda _h, _p: True)

    running = {"base_url": "http://127.0.0.1:18085", "models": ["Vtrino-V1-Flash"], "backend": "cuda"}
    gpus_spare = [
        CudaGpuInfo(0, "RTX 3090", int(1.5 * GiB), 24 * GiB),
        CudaGpuInfo(1, "RTX 3090", int(23.4 * GiB), 24 * GiB),
    ]

    # Case 1: Vtrino running + spare GPU + enough free RAM -> block AND show 2nd-instance command
    with pytest.raises(BlockError) as exc1:
        check_port_available(
            "127.0.0.1", 18085, command_name="vtrino run",
            port_in_use=lambda _h, p: p == 18085,
            probe=lambda _h, _p: running,
            list_gpus=lambda: gpus_spare,
            host_avail=lambda: 120 * GiB,
        )
    msg1 = str(exc1.value)
    assert "Vtrino-Engine is already running at http://127.0.0.1:18085" in msg1
    assert "vtrino chat --attach --port 18085" in msg1
    assert "vtrino run --device cuda:1 --port 18086" in msg1

    # Case 2: Vtrino running + spare GPU BUT low free host RAM -> do NOT suggest 2nd instance
    with pytest.raises(BlockError) as exc2:
        check_port_available(
            "127.0.0.1", 18085, command_name="vtrino run",
            port_in_use=lambda _h, p: p == 18085,
            probe=lambda _h, _p: running,
            list_gpus=lambda: gpus_spare,
            host_avail=lambda: 8 * GiB,
        )
    msg2 = str(exc2.value)
    assert "vtrino chat --attach --port 18085" in msg2
    assert "none currently have enough free VRAM/RAM" in msg2
    assert "--device cuda:1" not in msg2

    # Case 3: Unrelated process on port -> suggest --port
    with pytest.raises(BlockError) as exc3:
        check_port_available(
            "127.0.0.1", 18085, command_name="vtrino serve",
            port_in_use=lambda _h, p: p == 18085,
            probe=lambda _h, _p: None,
        )
    msg3 = str(exc3.value)
    assert "another process" in msg3
    assert "vtrino serve --port 18086" in msg3


def test_live_port_conflict_and_chat_auto_attach(
    tokenizer: ChatTokenizer, template: ChatTemplate,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Real loopback server: `vtrino run` and `vtrino serve` fail fast before load, while plain `vtrino chat` auto-attaches."""
    from vtrino_engine import repl

    srv, addr = _serve(tokenizer, template, _text_script("auto attached reply"))
    port = int(addr.split(":")[1])
    try:
        # 1. `vtrino run --toy --port <occupied>` fails fast with Vtrino running message
        rc_run = cli.main(["run", "--toy", "--port", str(port)])
        assert rc_run == 2
        err_run = capsys.readouterr().err
        assert f"Vtrino-Engine is already running at http://127.0.0.1:{port}" in err_run
        assert f"vtrino chat --attach --port {port}" in err_run

        # 2. `vtrino serve --toy --backend reference --port <occupied>` also fails fast before constructing Engine
        rc_serve = cli.main(["serve", "--toy", "--backend", "reference", "--port", str(port)])
        assert rc_serve == 2
        err_serve = capsys.readouterr().err
        assert f"Vtrino-Engine is already running at http://127.0.0.1:{port}" in err_serve

        # 3. Plain `vtrino chat -p hello` probes default port and auto-attaches seamlessly
        real_probe = repl.probe_vtrino_server
        monkeypatch.setattr(repl, "probe_vtrino_server", lambda h, _p: real_probe(h, port))
        rc_chat = cli.main(["chat", "-p", "hello"])
        assert rc_chat == 0
        out_chat = capsys.readouterr().out
        assert "auto attached reply" in out_chat
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_fast_mode_wiring_guards_and_info_flag(
    tmp_path: Path, tokenizer: ChatTokenizer, template: ChatTemplate,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino run --fast` / `vtrino chat --fast` wire `fast_mode=True`, reject incompatible flags, and skip auto-attach."""
    from vtrino_engine import launch, repl, serve
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.routed.dynamic_types import LAYER_THRESHOLDS_FAST, DynamicPolicy
    from vtrino_engine.server.app import ServerConfig, make_server

    # Reject ambiguous combinations
    assert cli.main(["run", "--toy", "--fast"]) == 2
    assert "--fast cannot be combined with --toy" in capsys.readouterr().err

    assert cli.main(["chat", "--toy", "--fast"]) == 2
    assert "--fast cannot be combined with --toy" in capsys.readouterr().err

    assert cli.main(["chat", "--attach", "--fast"]) == 2
    assert "--fast cannot be combined with --attach/--url/--port" in capsys.readouterr().err

    assert cli.main(["chat", "--port", "18085", "--fast"]) == 2
    assert "--fast cannot be combined with --attach/--url/--port" in capsys.readouterr().err

    # Prepare dummy model dir with matching manifest pin to verify run/chat forwarding without network/load
    (tmp_path / "vtrino-manifest.json").write_text("{}", encoding="utf-8")
    dummy_sha = hashlib.sha256(b"{}").hexdigest()
    captured: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        captured.clear()
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    monkeypatch.setattr(launch, "preflight_hardware_check", lambda **_kw: [])
    monkeypatch.setattr(repl, "preflight_hardware_check", lambda **_kw: [])

    assert cli.main(["run", str(tmp_path), "--manifest-sha256", dummy_sha, "--backend", "mlx", "--fast", "--port", "0"]) == 0
    assert captured["fast_mode"] is True
    assert captured["expert_prefetch"] is False
    assert "fast" in captured["backend_label"]

    assert cli.main(["run", str(tmp_path), "--manifest-sha256", dummy_sha, "--backend", "mlx", "--port", "0"]) == 0
    assert captured["fast_mode"] is False
    assert captured["expert_prefetch"] is True

    # `vtrino chat --fast` must NOT auto-attach to a running default server
    probe_called = False

    def fail_probe(_h: str, _p: int) -> dict[str, Any] | None:
        nonlocal probe_called
        probe_called = True
        return {"base_url": "http://127.0.0.1:18085", "models": ["Vtrino-V1-Flash"], "backend": "running"}

    monkeypatch.setattr(repl, "probe_vtrino_server", fail_probe)
    monkeypatch.setattr(repl, "default_model_dir", lambda: tmp_path)
    monkeypatch.setattr(repl, "detect_default_backend", lambda: ("reference", None, "CPU reference"))
    assert cli.main(["chat", "--manifest-sha256", dummy_sha, "--fast"]) == 0
    assert not probe_called
    assert captured["fast_mode"] is True
    assert "fast" in captured["backend_label"]

    # `/v1/vtrino/info` reports fast_mode=True when engine uses LAYER_THRESHOLDS_FAST
    fast_policy = DynamicPolicy(
        threshold=0.075, token_cap=24, layer_cap=1, layer_thresholds=LAYER_THRESHOLDS_FAST,
    )
    fast_engine = Engine.toy(
        tokenizer=tokenizer,
        template=template,
        config=EngineConfig(dynamic_policy=fast_policy, speculative=None),
    )
    fast_srv = make_server(fast_engine, ServerConfig(host="127.0.0.1", port=0))
    import threading
    t = threading.Thread(target=fast_srv.serve_forever, daemon=True)
    t.start()
    try:
        fast_port = int(fast_srv.server_address[1])
        with urllib.request.urlopen(f"http://127.0.0.1:{fast_port}/v1/vtrino/info", timeout=5) as res:
            info = json.loads(res.read().decode("utf-8"))
        assert info["fast_mode"] is True
        assert "fast" in repl.check_server_ready(f"http://127.0.0.1:{fast_port}")
        probed = launch.probe_vtrino_server("127.0.0.1", fast_port)
        assert probed is not None and "fast" in probed["backend"]
    finally:
        fast_srv.shutdown()
        t.join(timeout=5)
        fast_srv.server_close()


def test_run_and_chat_auto_sync_and_safe_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino run` / `vtrino chat` auto-sync outdated manifests online and safely fall back only for verified previous releases offline."""
    import huggingface_hub

    from vtrino_engine import launch, repl, serve

    old_bytes = b'{"release":"v1-old"}\n'
    new_bytes = b'{"release":"v1-new"}\n'
    tampered_bytes = b'{"release":"tampered"}\n'
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    tampered_sha = hashlib.sha256(tampered_bytes).hexdigest()

    monkeypatch.setattr(launch, "OFFICIAL_MANIFEST_SHA256", new_sha)
    monkeypatch.setattr(repl, "OFFICIAL_MANIFEST_SHA256", new_sha)
    monkeypatch.setattr(launch, "PREVIOUS_OFFICIAL_MANIFEST_SHA256S", frozenset({old_sha}))
    monkeypatch.setattr(launch, "preflight_hardware_check", lambda **_kw: [])
    monkeypatch.setattr(repl, "preflight_hardware_check", lambda **_kw: [])
    monkeypatch.setattr(repl, "probe_vtrino_server", lambda _h, _p: None)

    captured: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> int:
        captured.append(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)

    # 1. Online: outdated official local manifest triggers delta sync via snapshot_download and launches with new SHA
    d_online = tmp_path / "online"
    d_online.mkdir()
    (d_online / "vtrino-manifest.json").write_bytes(old_bytes)
    dl_calls: list[str] = []

    def fake_sync(*, repo_id: str, local_dir: str, **_kw: Any) -> str:
        dl_calls.append(repo_id)
        (Path(local_dir) / "vtrino-manifest.json").write_bytes(new_bytes)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_sync)
    assert cli.main(["run", str(d_online), "--backend", "reference", "--port", "0"]) == 0
    assert len(dl_calls) == 1
    assert captured[-1]["manifest_sha256"] == new_sha

    # 2. Already up-to-date: zero network calls even when offline (HF_HUB_OFFLINE=1)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert cli.main(["run", str(d_online), "--backend", "reference", "--port", "0"]) == 0
    assert len(dl_calls) == 1
    assert captured[-1]["manifest_sha256"] == new_sha
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # 3. Offline (network error) + verified previous official release -> warns and continues with previous pin
    d_prev = tmp_path / "prev"
    d_prev.mkdir()
    (d_prev / "vtrino-manifest.json").write_bytes(old_bytes)

    def fake_offline(*, repo_id: str, local_dir: str, **_kw: Any) -> str:
        del repo_id, local_dir
        raise ConnectionError("network is unreachable")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_offline)
    capsys.readouterr()
    assert cli.main(["run", str(d_prev), "--backend", "reference", "--port", "0"]) == 0
    assert captured[-1]["manifest_sha256"] == old_sha
    assert "continuing with verified previous official release" in capsys.readouterr().err

    assert cli.main(["chat", str(d_prev), "--backend", "reference"]) == 0
    assert captured[-1]["manifest_sha256"] == old_sha
    assert "continuing with verified previous official release" in capsys.readouterr().err

    # 4. Offline + verified previous release + --non-routed-nvfp4 (missing overlay) -> clear BLOCK
    assert cli.main(["run", str(d_prev), "--backend", "reference", "--non-routed-nvfp4", "--port", "0"]) == 2
    err_nv4 = capsys.readouterr().err
    assert "does not include non-routed-nvfp4/" in err_nv4
    assert "omit `--non-routed-nvfp4`" in err_nv4

    # 5. --no-download + verified previous release -> zero network calls, runs with previous pin
    def fail_if_downloaded(**_kw: Any) -> str:
        raise AssertionError("snapshot_download must not be called with --no-download")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_if_downloaded)
    assert cli.main(["run", str(d_prev), "--backend", "reference", "--no-download", "--port", "0"]) == 0
    assert captured[-1]["manifest_sha256"] == old_sha

    # 6. Offline / --no-download + UNKNOWN/TAMPERED local manifest -> strictly BLOCK (never silently trust)
    d_bad = tmp_path / "tampered"
    d_bad.mkdir()
    (d_bad / "vtrino-manifest.json").write_bytes(tampered_bytes)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_offline)
    assert cli.main(["run", str(d_bad), "--backend", "reference", "--port", "0"]) == 2
    err_bad = capsys.readouterr().err
    assert tampered_sha[:12] in err_bad
    assert "does not match pinned SHA" in err_bad

    assert cli.main(["run", str(d_bad), "--backend", "reference", "--no-download", "--port", "0"]) == 2
    assert "does not match pinned SHA" in capsys.readouterr().err

    # 7. Offline + explicit --manifest-sha256 mismatch -> strictly BLOCK (never weaken explicit pin)
    assert cli.main(["run", str(d_prev), "--backend", "reference", "--manifest-sha256", new_sha, "--port", "0"]) == 2
    assert "does not match pinned SHA" in capsys.readouterr().err


"""E-H19 7: KV を host の RAM に置く（`kv_placement=ram_pinned`、resident QSA の `kv_host`）。

- 値: device に置く場合（kv_host=False）と出力・状態が bit 一致（CPU。prefill・decode・検証 block・容量の伸長・budget 超え）。
- 置き場: KV の code は host、圧縮 key は device（CPU の検査では両方 cpu なので、kv_host の経路を通ったことを属性で確かめる）。
- 設定: ram_pinned は torch・CUDA だけ（MLX は BLOCK）、GPU に一部を残す枠（kv_gpu_budget_bytes）は未実装で BLOCK。
- 容量: 8GB＋32GB の target は ram_pinned で 262K の理論容量 PASS（KV が VRAM から RAM へ移る）。
"""
from __future__ import annotations

import pytest
import torch

from tests.test_qsa_resident import LAYER, assert_same, drive, geometries, qsa_snapshot, qsa_weights
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError


@pytest.mark.parametrize("cfg", geometries(), ids=["toy", "wider"])
def test_kv_in_host_ram_equals_kv_on_the_device(cfg: object) -> None:
    w = qsa_weights(cfg, LAYER, seed=3)  # type: ignore[arg-type]
    dev = TorchDeviceBackend("cpu", qsa_resident=True, qsa_capacity_step=16)
    host = TorchDeviceBackend("cpu", qsa_resident=True, qsa_capacity_step=16, kv_host=True)
    assert host.kv_host and host._qsa is not None and host._qsa.kv_host
    chunks = (7, 1, 1, 4, 8, 1, 3, 13, 1, 8, 2, 1)
    st_d, st_h = dev.new_state(cfg, "a"), host.new_state(cfg, "a")  # type: ignore[arg-type]
    for i, (a, b) in enumerate(zip(drive(dev, st_d, chunks, cfg, w), drive(host, st_h, chunks, cfg, w), strict=True)):  # type: ignore[arg-type]
        assert_same(a, b, f"chunk {i}")
    assert_same(qsa_snapshot(dev, st_d), qsa_snapshot(host, st_h), "state")
    bufs = host._qsa.bufs[LAYER]
    assert bufs.k.device.type == "cpu" and bufs.groups.device == host.device


def test_kv_host_needs_the_resident_qsa_path() -> None:
    with pytest.raises(BlockError, match="resident QSA"):
        TorchDeviceBackend("cpu", qsa_resident=False, kv_host=True)


def test_settings_accept_ram_pinned_only_for_torch_and_reject_partial_budget() -> None:
    from vtrino_engine.config import load_settings

    assert load_settings(None, {"kv_placement": "ram_pinned"}).kv_placement == "ram_pinned"
    with pytest.raises(Exception, match="MLX uses unified memory"):
        load_settings(None, {"backend": "mlx", "kv_placement": "ram_pinned"})
    with pytest.raises(Exception, match="kv_gpu_budget_bytes"):
        load_settings(None, {"kv_placement": "ram_pinned", "kv_gpu_budget_bytes": 2**30})


def test_8gb_target_does_not_fit_262k_even_with_kv_in_host_ram(capsys: pytest.CaptureFixture[str]) -> None:
    """8GB は KV を host に置いても VRAM を超える（BLOCK）。12GB/16GB/24GB CUDA は全 slot＋KV が VRAM に収まらないため
    自動で ram_pinned を選び、32GB+ VRAM は gpu のまま、Apple は unified のまま、明示 gpu はそのまま尊重する。"""
    import json
    from dataclasses import replace

    from vtrino_engine.check import run
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.hardware import GiB, target_hardware
    from vtrino_engine.config.memory import target_geometry
    from vtrino_engine.config.placement import auto_kv_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan

    assert run(["--target", "nvidia-32gb-8gb", "--capacity-only", "--json", "--vtrino-kv-placement", "ram_pinned"]) != 0
    out = json.loads(capsys.readouterr().out)
    assert out["capacity_status"] == "BLOCK"
    assert run(["--target", "nvidia-32gb-8gb", "--capacity-only", "--json"]) != 0
    capsys.readouterr()
    for target, kv in (("nvidia-32gb-12gb", "ram_pinned"), ("nvidia-24gb-12gb", "ram_pinned"), ("apple-32gb", "unified")):
        assert run(["--target", target, "--capacity-only", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["settings"]["kv_placement"] == kv, target
    # 明示の gpu 指定は上書きしない
    assert run(["--target", "nvidia-32gb-12gb", "--capacity-only", "--json", "--vtrino-kv-placement", "gpu"]) == 0
    assert json.loads(capsys.readouterr().out)["settings"]["kv_placement"] == "gpu"
    # 16GB / 24GB VRAM は自動 ram_pinned、32GB VRAM（全 6,076 slot＋KV が収まる）は gpu 維持
    g = target_geometry()
    base_hw = target_hardware("nvidia-32gb-12gb")
    s_auto = load_settings(None, {"backend": "torch", "device": "cuda:0"})
    ex = ResolvedExecutionPlan.from_settings(s_auto)
    for vram_gb, want_kv in ((16, "ram_pinned"), (24, "ram_pinned"), (32, "gpu")):
        hw = replace(base_hw, host_ram_bytes=64 * GiB, gpu_total_bytes=vram_gb * GiB)
        chosen, _ = auto_kv_placement(s_auto, g, hw, execution=ex)
        assert chosen.kv_placement == want_kv, (vram_gb, chosen.kv_placement)



def test_engine_end_to_end_kv_in_host_ram_gives_the_same_tokens_and_routed_outputs(tmp_path: object) -> None:
    """Engine → TorchDeviceBackend（2 段 cache・常駐 QSA）→ 2 turn（2 turn 目は splice）で、KV を host に置いても token 列と
    routed の出力（全層・全 forward）が device に置く場合と bit 一致する（serve の `kv_placement=ram_pinned` の経路）。"""
    from pathlib import Path

    from tests.test_reference_loader import _write_distribution
    from tests.test_torch_device_two_tier_engine import BUDGET, _run
    from vtrino_engine.engine import toy_geometry

    root = Path(str(tmp_path))
    _, sha = _write_distribution(root, toy_geometry(), budget=BUDGET)

    def backend(kv_host: bool) -> TorchDeviceBackend:
        return TorchDeviceBackend("cpu", device_slots=True, gpu_slots=BUDGET // 2, ram_tier_kernel="torch",
                                  qsa_resident=True, kv_host=kv_host)

    dev_tokens, dev_outs, _ = _run(root, sha, backend(False))
    host_tokens, host_outs, eng = _run(root, sha, backend(True))
    assert host_tokens == dev_tokens
    assert len(host_outs) == len(dev_outs) > 0
    for a, b in zip(host_outs, dev_outs, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert isinstance(eng.backend, TorchDeviceBackend) and eng.backend.kv_host

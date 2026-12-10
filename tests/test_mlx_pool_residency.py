"""MLX（Apple unified）で pool の全部を常駐させる方針 A の検査（2026-11-12 ユーザー決定「まずAの方針で作ろ」）。

- 設定 `pool_resident_all=True`: 論理 pool を全部メモリに置く。足りなければ BLOCK し、必要な
  `sudo sysctl iogpu.wired_limit_mb=<値>` を示す（engine は wired limit を自動で変えない、design §2.3）。
- 2026-11-16 の決定: 既定の論理 pool は 5,500 slot の全部動的 cache（全部動的・LRU）。Metal の推奨上限（24.96GiB）に
  余裕 約 1.46GiB で収まる（理論値）。旧の 6,300 全部常駐は超過するので、その BLOCK 経路は **6,300 を明示した構成**で検査する。
- 実機の上限は起動時に `mx.device_info()['max_recommended_working_set_size']` と `sysctl iogpu.wired_limit_mb`
  から読む（wired limit が 0 より大きければそちらが Metal の上限）。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from vtrino_engine.config import load_settings
from vtrino_engine.config.hardware import GiB, HardwareInfo, detect_hardware
from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry
from vtrino_engine.errors import BlockError

MIB = 2**20
# 旧の論理 pool（全部常駐の BLOCK 経路を検査するための明示値）。既定は 5,500（DEFAULT_P2T_BUDGET_SLOTS）。
LEGACY_SLOTS = 6300


def _apple(metal: int, total: int = 36 * GiB) -> HardwareInfo:
    return HardwareInfo(total, total, total, 0, True, "test apple", metal_working_set_bytes=metal, nvme_capacity_known=False)


def _settings(**kw: object) -> object:
    return load_settings(None, {"backend": "mlx", "pool_resident_all": True, **kw})


def test_pool_resident_all_keeps_the_whole_logical_pool() -> None:
    """全部常駐の論理 pool は既定の 5,500 slot。Metal の上限 26.6GiB 以内で PASS する。"""
    s = _settings()
    plan = compute_plan(s, target_geometry(), _apple(int(26.6 * GiB)))  # type: ignore[arg-type]
    assert plan.resident_pool_slots == 5500
    require_fits(plan)


def test_legacy_6300_all_resident_blocks_with_the_needed_wired_limit() -> None:
    """旧の 6,300 slot を全部常駐にすると、実機の推奨上限（M6 32GiB の 24.96GiB）を超え、sysctl の値を示して BLOCK する。

    実測（2026-11-16、apple-32gb）: 5,500 は 23.499 GiB で PASS、6,300 は 25.559 GiB で BLOCK（sysctl 27197 MiB）。
    """
    s = _settings(p2t_budget_slots=LEGACY_SLOTS)
    plan = compute_plan(s, target_geometry(), _apple(int(24.96 * GiB)))  # type: ignore[arg-type]
    with pytest.raises(BlockError) as err:
        require_fits(plan)
    assert "sudo sysctl iogpu.wired_limit_mb=" in str(err.value)


def test_short_metal_limit_blocks_with_the_needed_wired_limit() -> None:
    s = _settings()
    plan = compute_plan(s, target_geometry(), _apple(20_000_000_000))  # type: ignore[arg-type]
    with pytest.raises(BlockError) as err:
        require_fits(plan)
    msg = str(err.value)
    assert "sudo sysctl iogpu.wired_limit_mb=" in msg
    needed = int(msg.split("iogpu.wired_limit_mb=")[1].split()[0])
    metal_used = sum(i.bytes for i in plan.items if i.declared == "gpu")
    assert needed * MIB >= metal_used + GiB  # 1 GiB の余裕を含む値を示す
    # 示した値で上限を上げれば通る。
    require_fits(compute_plan(s, target_geometry(), _apple(needed * MIB)))  # type: ignore[arg-type]


def test_pool_resident_all_conflicts_with_explicit_resident_bytes() -> None:
    with pytest.raises(Exception, match="pool_resident_all"):
        load_settings(None, {"backend": "mlx", "pool_resident_all": True, "pool_resident_bytes": 2**30})


def _fake_mlx(monkeypatch: pytest.MonkeyPatch, recommended: int, memory: int) -> None:
    core = types.ModuleType("mlx.core")
    core.device_info = lambda: {"max_recommended_working_set_size": recommended, "memory_size": memory,  # type: ignore[attr-defined]
                                "device_name": "Apple M6"}
    pkg = types.ModuleType("mlx")
    pkg.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)


@pytest.mark.parametrize(("wired_mb", "expected"), [(0, 28_600_000_000), (30000, 30000 * MIB)])
def test_detect_hardware_mlx_uses_wired_limit_when_set(monkeypatch: pytest.MonkeyPatch, wired_mb: int, expected: int) -> None:
    from vtrino_engine.config import hardware

    _fake_mlx(monkeypatch, 28_600_000_000, 36 * GiB)
    monkeypatch.setattr(hardware, "_iogpu_wired_limit_mb", lambda: wired_mb)
    hw = detect_hardware(backend="mlx")
    assert hw.unified and hw.metal_working_set_bytes == expected and hw.gpu_total_bytes == 36 * GiB
    assert "Apple M6" in hw.device_name and f"wired_limit_mb={wired_mb}" in hw.device_name


def test_check_apple36_defaults_to_whole_pool_and_reports_sysctl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """apple-36gb の既定は、E-H19（MLX の drafter を BF16・codebook 1 本・embed/lm_head 共有、embedding は memmap）の後は
    全常駐で理論 PASS。Metal の上限を小さく注入すると BLOCK して sysctl を案内し、28.6GB の注入でも PASS する。"""
    from vtrino_engine.check import run

    code = run(["--target", "apple-36gb", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["settings"]["pool_resident_all"] is True and out["plan"]["resident_pool_slots"] == 5500
    assert code == 0 and out["capacity_status"] == "PASS"
    short = tmp_path / "short.json"
    short.write_text(json.dumps({"gpu_total_bytes": 36 * GiB, "gpu_free_bytes": 36 * GiB, "host_ram_bytes": 36 * GiB,
                                 "nvme_free_bytes": 0, "unified": True, "device_name": "M6 (short limit)",
                                 "metal_working_set_bytes": 20_000_000_000, "nvme_capacity_known": False}))
    assert run(["--target", "apple-36gb", "--hardware-json", str(short), "--json"]) != 0
    out_short = json.loads(capsys.readouterr().out)
    assert "iogpu.wired_limit_mb=" in json.dumps(out_short, ensure_ascii=False)
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps({"gpu_total_bytes": 36 * GiB, "gpu_free_bytes": 36 * GiB, "host_ram_bytes": 36 * GiB,
                              "nvme_free_bytes": 0, "unified": True, "device_name": "M6 (injected)",
                              "metal_working_set_bytes": 28_600_000_000, "nvme_capacity_known": False}))
    assert run(["--target", "apple-36gb", "--hardware-json", str(hw), "--json"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["plan"]["resident_pool_slots"] == 5500


def test_serve_mlx_capacity_gate_blocks_before_loading_weights(tmp_path: Path, text_config: dict[str, object]) -> None:
    """serve --backend mlx は重みを読む前に、配布 config（実寸法）と実機の上限で pool 全部常駐の容量を判定する。"""
    import hashlib

    from vtrino_engine import serve

    (tmp_path / "config.json").write_text(json.dumps(text_config))  # 公開 config と同じ形（model_type＋text_config）
    (tmp_path / "vtrino-manifest.json").write_text("{}")
    pin = hashlib.sha256(b"{}").hexdigest()
    plan = serve.mlx_capacity_gate(tmp_path, manifest_sha256=pin, detect=lambda **_: _apple(int(26.6 * GiB)))
    assert plan.resident_pool_slots == 5500
    with pytest.raises(BlockError, match="iogpu.wired_limit_mb="):
        serve.mlx_capacity_gate(tmp_path, manifest_sha256=pin, detect=lambda **_: _apple(20_000_000_000))
    with pytest.raises(BlockError, match="does not match external pin"):  # pin が違えば config を読む前に止まる
        serve.mlx_capacity_gate(tmp_path, manifest_sha256="0" * 64, detect=lambda **_: _apple(int(26.6 * GiB)))


def test_pool_resident_all_uses_measured_reserves_unless_explicit() -> None:
    """全部常駐の MLX 既定: workspace 0.65 GiB（M2 実測）・file cache 0.25 GiB・extra 0。明示値は変えない。"""
    s = _settings()
    assert (s.workspace_reserve_gib, s.file_cache_reserve_bytes, s.extra_reserve_bytes) == (0.65, 2**28, 0)  # type: ignore[attr-defined]
    s2 = _settings(workspace_reserve_gib=1.0)
    assert s2.workspace_reserve_gib == 1.0  # type: ignore[attr-defined]
    partial = load_settings(None, {"backend": "mlx"})
    assert (partial.workspace_reserve_gib, partial.pool_resident_bytes) == (0.65, 9 * GiB)  # E-H28: 部分常駐も 0.65 GiB へ圧縮


def test_m6_32gib_final_policy_and_legacy_6300_are_blocked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """E-H19 の後、最終の 5,500（全常駐・262K）は Apple32 で理論 PASS。旧 6,300 は統合メモリの総量を超えて BLOCK（sysctl では直らない）。"""
    from vtrino_engine.check import run

    assert run(["--target", "apple-32gb", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["settings"]["pool_resident_all"] is True and out["plan"]["resident_pool_slots"] == 5500
    hw = tmp_path / "m6.json"
    hw.write_text(json.dumps({"gpu_total_bytes": 34_359_738_368, "gpu_free_bytes": 34_359_738_368,
                              "host_ram_bytes": 34_359_738_368, "nvme_free_bytes": 0, "unified": True,
                              "device_name": "M6 after sysctl", "metal_working_set_bytes": 27_197 * MIB,
                              "nvme_capacity_known": False}))
    # E-H28 で MLX Drafter を −0.85 GiB 削減した結果、6,300 枠も理論 30.95/32 GiB に収まるため、
    # 統合メモリ総量を超える 7,000 枠で BLOCK されることを確認する
    assert run(["--target", "apple-32gb", "--vtrino-p2t-budget-slots", "7000", "--hardware-json", str(hw), "--json"]) != 0
    out_legacy = json.loads(capsys.readouterr().out)
    reason = out_legacy["capacity_block_reason"]
    assert "unified RAM (total)" in reason  # 統合メモリの総量が超過（sysctl では解決しない）
    assert run(["--target", "apple-32gb", "--hardware-json", str(hw), "--json"]) == 0  # 最終の 5,500 は収まる（E-H19）
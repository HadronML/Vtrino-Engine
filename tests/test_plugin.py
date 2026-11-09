"""プラグイン入口・vLLM 版検査・SHA 差し込み検査・CLI の検査。vLLM は入れず、fake module と注入で検査する。"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from vtrino_vllm import plugin
from vtrino_vllm.check import main as check_main
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import GiB, HardwareInfo
from vtrino_vllm.patches import PatchTarget, verify_patch_targets


def _hw_dict(unified: bool = False) -> dict[str, Any]:
    """CLI テスト用の注入ハードウェア（実機問い合わせはしない）。"""
    return {"gpu_total_bytes": 512 * GiB if unified else 96 * GiB, "gpu_free_bytes": 500 * GiB if unified else 95 * GiB,
            "host_ram_bytes": 512 * GiB if unified else 256 * GiB, "nvme_free_bytes": 2000 * GiB,
            "unified": unified, "device_name": "synthetic"}


def _write_bf16_config(tmp_path: Path) -> Path:
    """既定の kv_mode は部品D 未実装で BLOCK するため、テストでは bf16 を明示した設定ファイルを使う。"""
    path = tmp_path / "vtrino-bf16.json"
    path.write_text(json.dumps({"kv_mode": "bf16"}), encoding="utf-8")
    return path


def _write_model_config(tmp_path: Path, text_config: dict[str, Any]) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(text_config), encoding="utf-8")
    return path


# --- プラグイン入口 -----------------------------------------------------------

def test_register_without_vllm_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM が無い環境では import も register も落ちない。"""
    monkeypatch.setitem(sys.modules, "vllm", None)  # import vllm を ImportError にする
    assert plugin.register() is None


def test_register_blocks_on_other_vllm_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.31.0 以外は BLOCK する。"""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.30.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    with pytest.raises(BlockError, match="0.31.0"):
        plugin.register()


def test_register_runs_startup_check_when_vllm_present(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]) -> None:
    """vLLM 0.31.0 があれば env の設定と model config を読み、検査とメモリ計算を走らせる。"""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.31.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    model = _write_model_config(tmp_path, text_config)
    monkeypatch.setenv(plugin.ENV_MODEL_CONFIG, str(model))
    monkeypatch.setenv(plugin.ENV_DIST_ROOT, str(tmp_path))
    monkeypatch.setenv(plugin.ENV_CONFIG, str(_write_bf16_config(tmp_path)))
    monkeypatch.delenv(plugin.ENV_VLLM_ROOT, raising=False)
    monkeypatch.setattr(plugin, "detect_hardware", lambda **_: HardwareInfo(**_hw_dict(unified=True)))
    installed: list[object] = []
    monkeypatch.setattr(plugin, "install_ngram", lambda settings, root: installed.append(settings.ngram))
    monkeypatch.setattr(plugin, "install_server", lambda settings, root: installed.append("server"))
    monkeypatch.setattr(plugin, "install_moe_hook", lambda root, targets: installed.append("moe_hook"))
    monkeypatch.setattr(plugin, "install_routed", lambda **kwargs: installed.append("routed"))
    assert plugin.register() is None
    # VTRINO_VLLM_VLLM_ROOT が無い本番経路では moe_hook の SHA 検査を呼ばない（install_server と同じ扱い）。
    assert installed == ["cpu", "server", "routed"]


def test_register_blocks_without_model_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.31.0 がある状態で model config 指定が無ければ黙って進まず BLOCK する。"""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.31.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.delenv(plugin.ENV_MODEL_CONFIG, raising=False)
    with pytest.raises(BlockError, match=plugin.ENV_MODEL_CONFIG):
        plugin.register()


def test_register_blocks_when_memory_does_not_fit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]) -> None:
    """容量不足は startup で BLOCK（内訳はメッセージに入る）。"""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.31.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setenv(plugin.ENV_MODEL_CONFIG, str(_write_model_config(tmp_path, text_config)))
    monkeypatch.setenv(plugin.ENV_CONFIG, str(_write_bf16_config(tmp_path)))
    small = {**_hw_dict(), "gpu_total_bytes": 16 * GiB, "gpu_free_bytes": 15 * GiB}
    monkeypatch.setattr(plugin, "detect_hardware", lambda **_: HardwareInfo(**small))
    with pytest.raises(BlockError, match="prompt_pool"):
        plugin.register()


# --- SHA 差し込み検査 --------------------------------------------------------

def test_empty_patch_targets_pass(tmp_path: Path) -> None:
    """対象一覧が空なら何も検査せず通る（仕組みだけ）。"""
    verify_patch_targets(tmp_path, ())


def test_patch_target_sha_match_passes(tmp_path: Path) -> None:
    """SHA が一致すれば通る。"""
    f = tmp_path / "pkg" / "mod.py"
    f.parent.mkdir()
    f.write_bytes(b"x = 1\n")
    sha = hashlib.sha256(b"x = 1\n").hexdigest()
    verify_patch_targets(tmp_path, (PatchTarget("pkg/mod.py", sha),))


def test_patch_target_sha_mismatch_blocks(tmp_path: Path) -> None:
    """SHA 不一致は BLOCK（黙って差し込まない）。"""
    f = tmp_path / "mod.py"
    f.write_bytes(b"x = 2\n")
    with pytest.raises(BlockError, match="SHA"):
        verify_patch_targets(tmp_path, (PatchTarget("mod.py", hashlib.sha256(b"x = 1\n").hexdigest()),))


def test_patch_target_missing_file_blocks(tmp_path: Path) -> None:
    """対象が無ければ BLOCK。"""
    with pytest.raises(BlockError):
        verify_patch_targets(tmp_path, (PatchTarget("nope.py", "0" * 64),))


@pytest.mark.parametrize("relpath", ["../x.py", "/etc/passwd", "a/../../b.py"])
def test_patch_target_path_escape_blocks(tmp_path: Path, relpath: str) -> None:
    """vLLM root の外を指す相対 path は拒否する。"""
    with pytest.raises(BlockError):
        verify_patch_targets(tmp_path, (PatchTarget(relpath, "0" * 64),))


# --- CLI ----------------------------------------------------------------------

def test_cli_pass_json(tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any]) -> None:
    """既定構成は PASS、JSON 出力で内訳を含み、終了コード 0。"""
    model = _write_model_config(tmp_path, text_config)
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps(_hw_dict(unified=True)), encoding="utf-8")
    code = check_main(["--model-config", str(model), "--hardware-json", str(hw), "--vtrino-kv-mode", "bf16", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["status"] == "PASS"
    names = {item["name"] for item in out["plan"]["items"]}
    assert {"non_routed", "routed_all", "kv"} <= names


def test_cli_block_exit_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any]) -> None:
    """容量不足は BLOCK と非0終了。"""
    model = _write_model_config(tmp_path, text_config)
    hw = tmp_path / "hw.json"
    small = {**_hw_dict(), "gpu_total_bytes": 16 * GiB, "gpu_free_bytes": 15 * GiB}
    hw.write_text(json.dumps(small), encoding="utf-8")
    code = check_main(["--model-config", str(model), "--hardware-json", str(hw), "--vtrino-kv-mode", "bf16"])
    assert code != 0
    assert "BLOCK" in capsys.readouterr().out


def test_cli_flag_overrides_config_file(tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any]) -> None:
    """CLI の --vtrino-* がファイルより優先される（JSON 出力で確認）。"""
    model = _write_model_config(tmp_path, text_config)
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps(_hw_dict(unified=True)), encoding="utf-8")
    cfg = tmp_path / "vtrino.json"
    cfg.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 512}), encoding="utf-8")
    code = check_main(["--config", str(cfg), "--model-config", str(model), "--hardware-json", str(hw),
                       "--vtrino-max-total-tokens", "8192", "--vtrino-kv-mode", "bf16", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["settings"]["max_total_tokens"] == 8192
    assert out["settings"]["max_output_tokens"] == 512


def test_cli_warns_above_native_context(tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any]) -> None:
    """262K 超は警告に出るが PASS（BLOCK しない）。"""
    model = _write_model_config(tmp_path, text_config)
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps(_hw_dict(unified=True)), encoding="utf-8")
    code = check_main(["--model-config", str(model), "--hardware-json", str(hw), "--vtrino-max-total-tokens", "300000", "--vtrino-kv-mode", "bf16", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert any("262144" in w for w in out["warnings"])


def test_cli_blocks_unimplemented_combination(tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any]) -> None:
    """未実装の組合せは PASS させない。"""
    model = _write_model_config(tmp_path, text_config)
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps(_hw_dict(unified=True)), encoding="utf-8")
    code = check_main(["--model-config", str(model), "--hardware-json", str(hw), "--vtrino-tensor-parallel", "2", "--vtrino-kv-mode", "bf16", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code != 0
    assert out["status"] == "BLOCK"
    assert "tensor_parallel" in out["block_reason"]


def test_check_text_output_lists_items_once_on_block(tmp_path: Path, text_config: dict[str, Any],
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """BLOCK のとき、内訳は1回だけ表示する。"""
    from vtrino_vllm import check

    hw = _hw_dict(unified=True)
    hw.update(gpu_total_bytes=32 * GiB, gpu_free_bytes=28 * GiB, host_ram_bytes=32 * GiB)
    hw_path = tmp_path / "hw.json"
    hw_path.write_text(json.dumps(hw), encoding="utf-8")
    rc = check.run(["--model-config", str(_write_model_config(tmp_path, text_config)), "--hardware-json", str(hw_path), "--vtrino-kv-mode", "bf16"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("- non_routed") == 1

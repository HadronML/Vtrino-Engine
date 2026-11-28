"""E-H15-4 段 3: check の runtime 判定が serve の実経路（backend=torch・device=cuda:0）と一致すること（CPU のみ）。

- 旧: 既定の cuda を「専用 executor 未実装」と判定し、実際の serve（torch 経路）と食い違っていた。
- 新: cuda の既定は serve の NVIDIA 経路（torch・cuda:0）で判定し、経路を runtime_path に明記する。
- 黙って PASS にしない: 実経路に残る未対応（NVMe の nvme_dir・k_fp8_v_nvfp4 の storage kernel）は BLOCK のまま出す。
"""
from __future__ import annotations

import json

import pytest

from vtrino_engine import check


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, object]:
    check.main(["--target", "nvidia-32gb-12gb", "--json", *argv])
    return json.loads(capsys.readouterr().out)


def test_runtime_path_is_the_serve_torch_path(capsys: pytest.CaptureFixture[str]) -> None:
    """runtime_path は serve の NVIDIA 経路（torch・cuda:0）を指す。専用 cuda executor の文言は出ない。"""
    out = _run(capsys)
    assert str(out["runtime_path"]).startswith("serve backend=torch device=cuda:0")
    reason = str(out["runtime_block_reason"])
    assert "backend=cuda is not implemented" not in reason


def test_runtime_stays_block_for_the_real_remaining_gates(capsys: pytest.CaptureFixture[str]) -> None:
    """黙って PASS にしない: NVMe の nvme_dir は実経路で残る未対応として BLOCK のまま。

    K FP8・V NVFP4 の KV の格納は torch の backend で実装済み（reference の演算と E-H14 の常駐 QSA、
    `backends/torch_device/backend.py` の kv_append。2026-11-28 に RTX 3060 の実機で serve が動いた）なので理由に出さない。
    """
    out = _run(capsys)
    assert out["runtime_status"] == "BLOCK"
    reason = str(out["runtime_block_reason"])
    assert "nvme_dir" in reason
    assert "k_fp8_v_nvfp4" not in reason


def test_capacity_is_unaffected_by_the_runtime_path_fix(capsys: pytest.CaptureFixture[str]) -> None:
    """容量の判定（capacity）は runtime の経路の修正で変わらない（PASS のまま）。"""
    out = _run(capsys)
    assert out["capacity_status"] == "PASS"


def test_runtime_path_for_mlx_is_the_mlx_backend(capsys: pytest.CaptureFixture[str]) -> None:
    """Apple target は backend=mlx の経路で判定する（既存の経路。変えていない）。"""
    check.main(["--target", "apple-32gb", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["runtime_path"] == "serve backend=mlx"

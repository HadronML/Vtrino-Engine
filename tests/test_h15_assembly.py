"""E-H15-4 段 2b: 組立て plan の生成（元 manifest・plan の外部 SHA 束縛、drafter・K 校正の role 束縛）の契約テスト（CPU のみ）。

- 生成する plan は既存の `BuildPlan`（dist/__init__.py）の形式。新しい build は作らない（既存 build を呼ぶ）。
- 固定来歴（PINS・DRAFTER_PIN）と外部 SHA の照合を通し、どれかが違えば BLOCK（推測で埋めない）。
- 判断 8: K 校正は既存 ROLES の `calibration`（build が kv/k-calibration.json として出力に入れる）。
"""
from __future__ import annotations

import pytest

from vtrino_engine.dist import PINS, ROLES, pinned_drafter_identity, pinned_identity
from vtrino_engine.errors import BlockError


def test_roles_include_calibration_for_the_k_calibration_pin() -> None:
    """判断 8: K 校正は既存の `calibration` role で束縛する（ROLES に既にある）。"""
    assert "calibration" in ROLES


def test_pinned_identities_are_the_recorded_revisions() -> None:
    """判断 6: 材料の固定来歴は既存の PINS と DRAFTER_PIN（設計どおり）。"""
    assert pinned_identity("routed") == ("brulee-1/Qwen3.8-Flash-Next-self-mse-nvfp4-cache-v1",
                                         "8eb273f44ed1e35d025e5a3e60649acb23cd7026")
    assert pinned_identity("decode_router") == ("HadronML/PromptRouter-D1", "da254c3236bad0f07ce866db59ce283c92c3f9ce")
    assert pinned_identity("recovery") == ("HadronML/Vtrino-V1-Flash-Recovery", "9de7705bb3046b366944de2d3e327652302a9a5e")
    assert pinned_drafter_identity() == ("HadronML/Vtrino-V1-Flash-Recovery-Checkpoints",
                                         "711b499284f9ba64b940945db99aed18021a5bc3")


def test_unfixed_role_revision_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """revision が未確定の role は BLOCK（黙って古い値を使わない）。"""
    from vtrino_engine import dist

    monkeypatch.setitem(dist.PINS, "recovery", ("HadronML/Vtrino-V1-Flash-Recovery", None))
    with pytest.raises(BlockError, match="recovery"):
        pinned_identity("recovery")


def test_plan_builder_binds_the_external_pins_and_the_policy() -> None:
    """組立て plan の生成: 元 plan の materials（固定 revision）・budget 5,500・drafter・calibration を束縛する。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    materials = {role: {"root": f"/tmp/{role}", "repo_id": PINS[role][0], "revision": PINS[role][1] or "0" * 40,
                        "files": {}} for role in ("source", "recovery", "routed", "router", "decode_router", "calibration", "assets")}
    drafter_files = {"config.json": {"sha256": "a" * 64, "size": 1}, "model.safetensors": {"sha256": "b" * 64, "size": 2}}
    materials["drafter"] = {"root": "/tmp/drafter-repacked", "repo_id": pinned_drafter_identity()[0],
                            "revision": pinned_drafter_identity()[1], "files": drafter_files}
    plan = build_assembly_plan(origin="production", budget=5500, materials=materials,
                               drafter={"repo_id": pinned_drafter_identity()[0], "revision": pinned_drafter_identity()[1],
                                        "default_block": 4, "supported_blocks": [4]},
                               dense_fp8_components=["hc_low_rank", "in_proj_z", "lm_head"])
    assert plan["budget"] == 5500
    assert plan["origin"] == "production"
    assert plan["drafter"]["default_block"] == 4
    assert set(plan["materials"]) == set(ROLES) | {"drafter"}
    # 2026-11-28 実機で発見した不具合の回帰: drafter の material の root と 2 file の pin を落とさない
    assert plan["materials"]["drafter"]["files"] == drafter_files
    assert plan["materials"]["drafter"]["root"] == "/tmp/drafter-repacked"


@pytest.mark.parametrize("files", [{}, {"config.json": {"sha256": "a" * 64, "size": 1}}, None])
def test_plan_builder_blocks_a_drafter_material_without_both_pinned_files(files: object) -> None:
    """drafter の material は再梱包の出力 2 file（config.json・model.safetensors）の pin を必須にする（空・欠落は BLOCK）。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    materials = {role: {"root": f"/tmp/{role}", "repo_id": PINS[role][0], "revision": PINS[role][1] or "0" * 40,
                        "files": {}} for role in ("source", "recovery", "routed", "router", "decode_router", "calibration", "assets")}
    item = {"repo_id": pinned_drafter_identity()[0], "revision": pinned_drafter_identity()[1], "default_block": 4, "supported_blocks": [4]}
    if files is not None:
        materials["drafter"] = {"root": "/tmp/d", "repo_id": item["repo_id"], "revision": item["revision"], "files": files}
    with pytest.raises(BlockError, match="drafter material"):
        build_assembly_plan(origin="production", budget=5500, materials=materials, drafter=item,
                            dense_fp8_components=["hc_low_rank", "in_proj_z", "lm_head"])


def test_plan_builder_blocks_a_budget_outside_the_policy() -> None:
    """予算は policy の範囲（5,500 と配布の既定。6,300 の production は旧値として BLOCK）。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    with pytest.raises(BlockError, match="budget"):
        build_assembly_plan(origin="production", budget=6300, materials={}, drafter=None, dense_fp8_components=[])


def test_plan_builder_blocks_drafter_block_outside_the_supported_set() -> None:
    """drafter の既定 block は supported_blocks の中。外は BLOCK。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    with pytest.raises(BlockError, match="block"):
        build_assembly_plan(origin="production", budget=5500, materials={},
                            drafter={"repo_id": "a/b", "revision": "0" * 40, "default_block": 8, "supported_blocks": [4]},
                            dense_fp8_components=[])

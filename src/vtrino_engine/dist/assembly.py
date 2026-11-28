"""配布の組立て plan の生成（E-H15-4 段 2b）。既存の `BuildPlan`（dist/__init__.py）の形式を作るだけで、build 自体は既存の `build` を呼ぶ。

- 固定来歴（`dist.PINS`・`DRAFTER_PIN`）の revision を、revision が未確定の role は BLOCK（推測で埋めない）。
- budget は production の 5,500 だけを受ける（判断 1〜2 の最終 policy。旧 6,300 の元 plan は build 側の
  `_router_parts` で 6,300→5,500 の対応として扱う。新 plan は 5,500 で書く）。
- drafter は NVFP4 の既定 block（4）と supported_blocks を `normalize_drafter_item` の規則で検査する。
- K 校正は既存 ROLES の `calibration`。
"""
from __future__ import annotations

from typing import Any

from vtrino_engine.dist import ROLES, pinned_drafter_identity, pinned_identity
from vtrino_engine.dist.contract import normalize_components
from vtrino_engine.dist.drafter_manifest import normalize_drafter_item
from vtrino_engine.errors import BlockError

PRODUCTION_BUDGET = 5500


def build_assembly_plan(*, origin: str, budget: int, materials: dict[str, dict[str, Any]],
                        drafter: dict[str, Any] | None, dense_fp8_components: list[str]) -> dict[str, Any]:
    """`build()` へ渡す plan（BuildPlan の形式）を作る。外部 SHA はこの戻り値を書き出した後で付ける。

    materials は role → {root, repo_id, revision, files} の辞書（files は build の材料 allowlist の pin）。
    """
    if origin != "production":
        raise BlockError("BLOCK assembly plan origin must be production")
    if type(budget) is not int or budget != PRODUCTION_BUDGET:
        raise BlockError(f"BLOCK assembly plan budget must be {PRODUCTION_BUDGET} (final policy); got {budget}")
    drafter_item = normalize_drafter_item(drafter) if drafter is not None else None  # block・supported の検査を先に行う
    components = list(normalize_components(dense_fp8_components))
    bound: dict[str, dict[str, Any]] = {}
    for role in sorted(ROLES):
        repo, revision = pinned_identity(role)
        material = materials.get(role)
        if material is None:
            raise BlockError(f"BLOCK assembly plan missing material role: {role}")
        if (material.get("repo_id"), material.get("revision")) != (repo, revision):
            raise BlockError(f"BLOCK assembly plan material identity mismatch: {role}")
        bound[role] = dict(material)
    result: dict[str, Any] = {"schema_version": 1, "origin": origin, "budget": budget,
                              "dense_fp8_components": components, "materials": bound}
    if drafter is not None and drafter_item is not None:
        repo, revision = pinned_drafter_identity()
        if (drafter_item["repo_id"], drafter_item["revision"]) != (repo, revision):
            raise BlockError("BLOCK assembly plan drafter identity mismatch")
        # 2026-11-28（実機で発見）: drafter の material（再梱包の出力の root と 2 file の pin）を materials から受けて束縛する。
        # 以前は files を空にしており、build の allowlist 検査（dist/__init__.py の len(m.files)）で止まった。
        material = materials.get("drafter")
        if material is None:
            raise BlockError("BLOCK assembly plan missing drafter material (repacked config.json and model.safetensors)")
        if (material.get("repo_id"), material.get("revision")) != (repo, revision):
            raise BlockError("BLOCK assembly plan drafter material identity mismatch")
        files = material.get("files")
        if not isinstance(files, dict) or set(files) != {"config.json", "model.safetensors"} or not material.get("root"):
            raise BlockError("BLOCK assembly plan drafter material must pin root, config.json and model.safetensors")
        result["drafter"] = drafter
        result["materials"]["drafter"] = {"repo_id": repo, "revision": revision, "root": material["root"], "files": dict(files)}
    elif "drafter" in materials:
        raise BlockError("BLOCK assembly plan has a drafter material without a drafter item")
    return result

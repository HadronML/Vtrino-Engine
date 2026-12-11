"""H15-2: 実配布のCPU契約を正例と負例で検査する。GPU/Metalは使わない。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.engine import EngineConfig, _resolve_speculation
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy
from vtrino_engine.speculative import SpeculativeConfig


def test_final_policy_and_resolved_capacity() -> None:
    """明示policyも容量とEngineへ同じ値を渡し、offでも検証1の予備を確保する。"""
    from vtrino_engine.config.hardware import target_hardware
    from vtrino_engine.config.memory import compute_plan, target_geometry
    from vtrino_engine.config.resolved import ResolvedExecutionPlan

    assert DynamicPolicy() == DynamicPolicy(threshold=.015, token_cap=96, layer_cap=2, prefill_cap=8, selection="refill")
    settings = VtrinoSettings(p2t_threshold=.02, p2t_token_cap=48, speculative_block=8)
    plan = ResolvedExecutionPlan.from_settings(settings)
    assert plan.reserve_slots == (48 + 48) * 8
    assert EngineConfig.from_execution_plan(plan).reserve_slots == plan.reserve_slots
    memory = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"), execution=plan)
    assert next(i.bytes for i in memory.items if i.name == "verify_reserve") == plan.reserve_slots * 2764812
    off = ResolvedExecutionPlan.from_settings(VtrinoSettings(speculative_block=0))
    assert off.reserve_slots == 144
    assert off.document()["policy"]["token_cap"] == 96
    b1 = ResolvedExecutionPlan(speculative_block=1)
    assert b1.speculative_block == 0 and not b1.document()["speculative"]
    assert EngineConfig.from_execution_plan(b1).resolved_execution() == b1


def test_missing_policy_requires_explicit_legacy() -> None:
    """配布の旧policyを明示せずに新既定へ読み替えない。"""
    from vtrino_engine.config.resolved import distribution_policy

    with pytest.raises(BlockError, match="legacy"):
        distribution_policy({}, allow_legacy=False)
    assert distribution_policy({}, allow_legacy=True) == DynamicPolicy(threshold=.005, token_cap=16, layer_thresholds=None)
    # 旧 5 項目 policy 文書（layer_thresholds なし）も legacy 扱いとなり、allow_legacy=False では拒否される
    legacy_uniform = {"routing_policy": {"threshold": .015, "token_cap": 96, "layer_cap": 2, "prefill_cap": 8, "selection": "refill"}}
    with pytest.raises(BlockError, match="legacy"):
        distribution_policy(legacy_uniform, allow_legacy=False)
    assert distribution_policy(legacy_uniform, allow_legacy=True) == DynamicPolicy(layer_thresholds=None)
    with pytest.raises(BlockError):
        distribution_policy({"routing_policy": {"threshold": .01}}, allow_legacy=True)


def test_drafter_metadata_has_default_and_supported_without_runtime_enable() -> None:
    """対応集合をschema検査してもB2を実利用可能にはしない。"""
    from vtrino_engine.dist.drafter_manifest import normalize_drafter_item

    old = {"repo_id": "toy/draft", "revision": "a" * 40, "block": 8}
    assert normalize_drafter_item(old)["block"] == 8
    new = {"repo_id": "toy/draft", "revision": "a" * 40, "default_block": 8, "supported_blocks": [2, 4, 8]}
    checked = normalize_drafter_item(new)
    assert checked["block"] == 8 and checked["supported_blocks"] == [2, 4, 8]
    for bad in ({**new, "default_block": 1}, {**new, "supported_blocks": [8, 8]}, {**new, "extra": 1}):
        with pytest.raises(BlockError):
            normalize_drafter_item(bad)
    with pytest.raises(BlockError):
        SpeculativeConfig(block=2)


def test_fp8_drafter_head_is_restored_and_draft_matches_independent_reference() -> None:
    """非zero scaleのFP8 headを実解決器へ通し、BF16独立参照の草案/値と一致する。"""
    from tests.dflash2_dist_support import drafter_shape, random_weights
    from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
    from vtrino_engine.backends.reference.drafter import DrafterWeights
    from vtrino_engine.backends.reference.ops import e4m3_encode

    shape = drafter_shape(hidden=16, vocab=32)
    weights = DrafterWeights.from_logical(shape, random_weights(shape))
    gen = torch.Generator().manual_seed(42)
    embed = torch.randn(32, 16, generator=gen).to(torch.bfloat16)
    raw_head = torch.randn(32, 16, generator=gen).to(torch.bfloat16)
    codes = e4m3_encode(raw_head.float() * 4)
    # torch.float8へのviewで独立にcodeを復元。block_dequantは参照側では使わない。
    restored = (codes.view(torch.float8_e4m3fn).float() * .25).to(torch.bfloat16)
    loaded = SimpleNamespace(drafter=SimpleNamespace(block=8, shape=shape, weights=weights))
    config = EngineConfig(speculative=SpeculativeConfig(block=8))
    _, source = _resolve_speculation(config, loaded, {"embed.weight": embed, "lm_head.weight": codes,
                                                      "lm_head.weight.scale": torch.tensor([[.25]], dtype=torch.bfloat16)})
    assert source.lm_head.dtype == torch.bfloat16 and torch.equal(source.lm_head, restored)
    assert all(v.device.type == "cpu" for v in source.weights.tensors.values())
    ref = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=restored)
    taps = [{k: torch.randn(16, generator=gen).to(torch.bfloat16) for k in shape.layer_ids} for _ in range(3)]
    source.observe_inputs(taps)
    ref.observe_inputs(taps)
    assert source.draft(3, 8, 3) == ref.draft(3, 8, 3)
    with pytest.raises((BlockError, ValueError), match="scale"):
        _resolve_speculation(config, loaded, {"embed.weight": embed, "lm_head.weight": codes})


def test_preflight_checks_files_before_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """改変payloadをtokenizer/templateの解釈より前に拒否する。"""
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.dist.io import file_pin
    from vtrino_engine.dist.preflight import preflight

    _, sha = _write_distribution(tmp_path, Geometry.toy())
    verified = preflight(tmp_path, manifest_sha256=sha)
    assert verified.manifest["routing_policy"]["threshold"] == .015
    payload = tmp_path / "non-routed/global.safetensors"
    with payload.open("ab") as handle:
        handle.write(b"corrupt")
    from vtrino_engine.engine import Engine

    def unexpected_asset(*args: object, **kwargs: object) -> None:
        pytest.fail("asset parsing must follow file verification")

    monkeypatch.setattr("vtrino_engine.dist.assets.check_chat_template", unexpected_asset)
    with pytest.raises(BlockError, match="SHA|size"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    with pytest.raises(BlockError, match="SHA|size"):
        preflight(tmp_path, manifest_sha256=sha)
    assert file_pin(payload)["size"] > 0
    with pytest.raises(BlockError, match="manifest"):
        preflight(tmp_path, manifest_sha256="0" * 64)


def test_production_router_digest_survives_budget_rebind(tmp_path: Path) -> None:
    """元combined両familyをhashし、出力5500でも元budgetの来歴を保持する。"""
    from test_dist import materials

    from vtrino_engine.dist import BuildPlan, _router_parts, _verify_inputs
    from vtrino_engine.dist.io import file_pin, json_bytes, read_json, read_tensors

    path, _ = materials(tmp_path / "inputs")
    plan = BuildPlan.model_validate(read_json(path))
    rcpath = tmp_path / "inputs/router/router_config.json"
    rc = read_json(rcpath)
    rc["budget"] = 6300
    tensors = read_tensors(tmp_path / "inputs/router/model.safetensors")
    families = {}
    for family in ("prefill", "decode"):
        digest = hashlib.sha256()
        for key in sorted(n for n in tensors if n.startswith(family + ".")):
            name = key.split(".", 1)[1]
            t = tensors[key]
            dtype = "torch.float32" if t.spec.dtype == "F32" else "torch.float64"
            digest.update(repr((name, dtype, t.spec.shape)).encode())
            digest.update(t.read(0, t.spec.size))
        families[family] = digest.hexdigest()
    rc["parameter_digest"] = hashlib.sha256(json.dumps(families, sort_keys=True, allow_nan=False).encode()).hexdigest()
    rcpath.write_bytes(json_bytes(rc))
    plan.materials["router"].files["router_config.json"] = __import__("vtrino_engine.dist", fromlist=["Pin"]).Pin(**file_pin(rcpath))
    _verify_inputs(plan)
    # productionのdigest口を小さい同形材料で検査する。production pinそのものを偽造しない。
    plan = plan.model_copy(update={"origin": "production", "budget": 5500})
    _, configs = _router_parts(plan, read_json(tmp_path / "inputs/source/config.json"), max_router_bytes=2**20)
    assert configs["prouter/P1s/config.json"]["budget"] == 5500
    from vtrino_engine.dist.io import Tensor
    from vtrino_engine.dist.router_digest import check_combined_router

    check_combined_router(tensors, rc, layers=2, experts=2)
    with pytest.raises(BlockError, match="shape"):
        check_combined_router({k: v for k, v in tensors.items() if k != "decode.prior"}, rc, layers=2, experts=2)
    original = tensors["decode.weights"]
    raw = original.read(0, original.spec.size)
    import struct

    for value, reason in ((3.5, "digest"), (float("nan"), "non-finite")):
        changed = struct.pack("<f", value) + raw[4:]
        bad = {**tensors, "decode.weights": Tensor(original.spec, lambda o, n, raw=changed: raw[o:o+n])}
        with pytest.raises(BlockError, match=reason):
            check_combined_router(bad, rc, layers=2, experts=2)
    rc["parameter_digest"] = "0" * 64
    rcpath.write_bytes(json_bytes(rc))
    plan.materials["router"]._identities.pop("router_config.json", None)
    with pytest.raises(BlockError, match="digest"):
        _router_parts(plan, read_json(tmp_path / "inputs/source/config.json"), max_router_bytes=2**20)

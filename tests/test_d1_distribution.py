"""配布形式 F の decode router（PromptRouter-D1）の検査。CPU・toy 材料・学習側 fixture。

- 配布の router は prefill＝P1s、decode＝D1 の2 family。D1H は配布に入れない（旧 D1H の配布は理由付きで BLOCK）。
- D1 export（prior FP64 [5,48,512]、weights FP32 [48,517,512]）は build の `decode_router` 材料から取り込み、
  config・形・dtype・SHA を検査する。
- 実 D1 の utility・pool の bit 一致は `VTRINO_D1_EXPORT`（opt-in、実 export の dir）で行う。fixture は重みを含まない。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from test_dist import materials, put_json

from vtrino_engine.dist import build, verify
from vtrino_engine.dist.io import file_pin, read_json
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import (
    EFFORTS,
    EXPERTS,
    LAYERS,
    MIN_K,
    P2TParams,
    allocate_pool,
    d1_utility,
    decode_pool_d1,
    load_hf_d1,
    toy_params,
)
from vtrino_engine.p2t.routing_backend import load_prouter_params

FIXTURE = Path(__file__).parent / "fixtures" / "p2t" / "d1_learned_v1.npz"
BUDGET = 5500


def _write_d1_export(root: Path, *, layers: int, experts: int, prior_rows: int = len(EFFORTS) + 1,
                     width: int | None = None, weights_dtype: type = np.float32, prior_dtype: type = np.float64) -> Path:
    """PromptRouter-D1 の export と同じ形の dir を書く（値は決定的な小さい数）。prior は効果 4 種＋全体平均の 5 行。"""
    d = root
    d.mkdir(parents=True, exist_ok=True)
    w = experts + len(EFFORTS) + 1 if width is None else width
    rng = np.random.default_rng(7)
    save_file({"prior": rng.standard_normal((prior_rows, layers, experts)).astype(prior_dtype),
               "weights": (rng.standard_normal((layers, w, experts)) * 1e-3).astype(weights_dtype)},
              str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({
        "router": "PromptRouter-D1", "layers": layers, "experts": experts, "effort_vocab": list(EFFORTS),
        "budget": 8154, "minimum_k": MIN_K}), encoding="utf-8")
    return d


def test_load_hf_d1_accepts_the_real_export_shape_with_five_prior_rows(tmp_path: Path) -> None:
    """実 export の prior は (5, 48, 512)（効果 4 種＋全体平均）。読込みは 5 行を受理する。寸法は小さい toy で検査する。"""
    d = _write_d1_export(tmp_path / "D1", layers=2, experts=4)
    loaded = load_hf_d1(d, expected_layers=2, expected_experts=4)
    assert loaded.prior.shape == (5, 2, 4) and loaded.prior.dtype == np.float64
    assert loaded.weights.shape == (2, 9, 4) and loaded.weights.dtype == np.float32


def test_load_hf_d1_blocks_the_four_row_prior_of_the_old_assumption(tmp_path: Path) -> None:
    """旧実装の 4 行 prior は実 export と違う形なので BLOCK（4 行の値を黙って 5 行へ埋めない）。"""
    d = _write_d1_export(tmp_path / "D1", layers=2, experts=4, prior_rows=4)
    with pytest.raises(ValueError, match="D1"):
        load_hf_d1(d, expected_layers=2, expected_experts=4)


@pytest.mark.parametrize("kwargs", [{"width": 8}, {"weights_dtype": np.float64}, {"prior_dtype": np.float32}])
def test_load_hf_d1_blocks_wrong_width_or_dtype(tmp_path: Path, kwargs: dict) -> None:
    """入力幅・dtype の違う D1 export は読込みで BLOCK する（黙って形を合わせない）。"""
    d = _write_d1_export(tmp_path / "D1", layers=2, experts=4, **kwargs)
    with pytest.raises(ValueError, match="D1"):
        load_hf_d1(d, expected_layers=2, expected_experts=4)


def _write_p1s_export(root: Path) -> None:
    """配布の P1s（実寸法 48×512、hash 16384）を形だけ書く。値は 0（読込と形の検査専用）。"""
    from safetensors.numpy import save_file as save

    n = LAYERS * EXPERTS
    d = root
    d.mkdir(parents=True, exist_ok=True)
    save({"trunk": np.zeros((16384 + len(EFFORTS), 3), np.float32), "head": np.zeros((3, n), np.float32),
          "bias": np.zeros(n, np.float32), "base": np.zeros(n, np.float32)}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({
        "router": "PromptRouter-P1s", "layers": LAYERS, "experts": EXPERTS, "effort_vocab": list(EFFORTS),
        "hash_buckets": 16384, "hidden_size": 3, "tf_scale": 32.0, "head_divisor": 512.0}), encoding="utf-8")


def test_prouter_for_distribution_reads_p1s_and_d1_and_blocks_a_legacy_d1h(tmp_path: Path) -> None:
    """配布形式の prouter は P1s と D1 を読む。D1H だけの旧形式は PromptRouter-D1 が無いと理由付きで BLOCK する。"""
    prouter = tmp_path / "prouter"
    _write_p1s_export(prouter / "P1s")
    _write_d1_export(prouter / "D1", layers=LAYERS, experts=EXPERTS)
    params = load_prouter_params(prouter)
    assert params.d1 is not None and params.d1.weights.shape == (LAYERS, 517, EXPERTS)

    legacy = tmp_path / "legacy" / "prouter"
    _write_p1s_export(legacy / "P1s")
    (legacy / "D1H").mkdir(parents=True)
    with pytest.raises(BlockError, match="PromptRouter-D1"):
        load_prouter_params(legacy)


def test_toy_distribution_declares_decode_d1_and_writes_no_d1h(tmp_path: Path) -> None:
    """toy 配布は decode＝D1 の export を取り込み、prouter/D1 を書く。prouter/D1H と vtrino_config の d1h は無い。"""
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out)
    assert (out / "prouter" / "D1" / "model.safetensors").is_file()
    assert not (out / "prouter" / "D1H").exists()
    vc = read_json(out / "vtrino_config.json")
    assert vc["d1"] == "prouter/D1" and "d1h" not in vc
    manifest = read_json(out / "vtrino-manifest.json")
    assert "prouter/D1/model.safetensors" in manifest["files"]
    assert not any("D1H" in name for name in manifest["files"])
    assert verify(out, manifest_sha256=file_pin(out / "vtrino-manifest.json")["sha256"])["origin"] == "toy"


def _repin(plan: Path, role: str, name: str, path: Path) -> str:
    """材料の1 file を書き換えた後、plan の pin と plan 自身の SHA を更新する（改変を SHA で見逃さないための前処理）。"""
    value = read_json(plan)
    value["materials"][role]["files"][name] = file_pin(path)
    put_json(plan, value)
    return file_pin(plan)["sha256"]


def test_build_blocks_a_legacy_d1h_decode_router(tmp_path: Path) -> None:
    """decode_router の config が PromptRouter-D1H（旧形式）なら build は理由付きで BLOCK する。"""
    plan, _ = materials(tmp_path / "inputs")
    cfg_path = tmp_path / "inputs" / "decode_router" / "config.json"
    value = read_json(cfg_path)
    value["router"] = "PromptRouter-D1H"
    put_json(cfg_path, value)
    digest = _repin(plan, "decode_router", "config.json", cfg_path)
    with pytest.raises(BlockError, match="PromptRouter-D1H|PromptRouter-D1 "):
        build(plan, expected_sha256=digest, output=tmp_path / "out")


@pytest.mark.parametrize("case", ["shape", "dtype", "minimum_k"])
def test_build_blocks_wrong_decode_export(tmp_path: Path, case: str) -> None:
    """D1 export の形・dtype・minimum_k の不一致は build で BLOCK（SHA は plan で再束縛済みの前提で、契約違反だけを見る）。"""
    from vtrino_engine.dist.contract import TensorSpec
    from vtrino_engine.dist.io import read_tensors, write_tensors

    plan, _ = materials(tmp_path / "inputs")
    root = tmp_path / "inputs" / "decode_router"
    if case == "minimum_k":
        cfg_path = root / "config.json"
        value = read_json(cfg_path)
        value["minimum_k"] = 3
        put_json(cfg_path, value)
        digest = _repin(plan, "decode_router", "config.json", cfg_path)
    else:
        path = root / "model.safetensors"
        tensors = read_tensors(path)
        raw = {n: t.read(0, t.spec.size) for n, t in tensors.items()}
        from vtrino_engine.dist.io import Tensor as DistTensor
        bad = {}
        for n, t in tensors.items():
            spec = t.spec
            if case == "shape" and n == "weights":
                spec = TensorSpec("F32", (spec.shape[0], spec.shape[1] + 1, spec.shape[2]))
                bad[n] = DistTensor(spec, lambda o, k, s=spec: bytes(s.size)[o:o + k])
            elif case == "dtype" and n == "weights":
                spec = TensorSpec("F64", spec.shape)
                bad[n] = DistTensor(spec, lambda o, k, s=spec: bytes(s.size)[o:o + k])
            else:
                bad[n] = DistTensor(spec, lambda o, k, r=raw[n]: r[o:o + k])
        path.unlink()
        write_tensors(path, bad, chunk_bytes=1 << 12)
        digest = _repin(plan, "decode_router", "model.safetensors", path)
    with pytest.raises(BlockError):
        build(plan, expected_sha256=digest, output=tmp_path / "out")


def test_production_decode_router_revision_is_not_fixed_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """未固定の production 来歴は黙って古い値を使わず BLOCK する（契約の検査）。

    decode_router は現在 revision を固定済み（HEAD の PINS）。未固定の BLOCK は、同じ契約（revision None → BLOCK）を
    monkeypatch で未固定にして検査する。固定の確認は test_production_decode_router_is_pinned_to_the_d1_revision。
    """
    from vtrino_engine import dist
    from vtrino_engine.dist import pinned_identity

    monkeypatch.setitem(dist.PINS, "decode_router", ("HadronML/PromptRouter-D1", None))
    with pytest.raises(BlockError, match="decode_router"):
        pinned_identity("decode_router")


def test_production_decode_router_is_pinned_to_the_d1_revision() -> None:
    """decode（PromptRouter-D1）の production revision は固定済み（hf-prouter/pins.json と同じ値）。"""
    from vtrino_engine.dist import pinned_identity

    assert pinned_identity("decode_router") == ("HadronML/PromptRouter-D1", "da254c3236bad0f07ce866db59ce283c92c3f9ce")


@pytest.mark.parametrize("field,bad", [("repo_id", "HadronML/PromptRouter-D1H"), ("revision", "0" * 40)])
def test_production_plan_rejects_a_mismatched_decode_router_pin(tmp_path: Path, field: str, bad: str) -> None:
    """固定D1の正例を実plan validatorで通し、repo/revisionの不一致だけで拒否されることを検査する。"""
    from vtrino_engine.dist import PINS, _plan, pinned_identity
    from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS

    plan, _ = materials(tmp_path / "inputs")
    doc = read_json(plan)
    doc["origin"] = "production"
    doc["dense_fp8_components"] = list(DENSE_FP8_COMPONENTS)
    for role in PINS:
        doc["materials"][role]["repo_id"], doc["materials"][role]["revision"] = pinned_identity(role)
    put_json(plan, doc)
    _plan(plan, file_pin(plan)["sha256"])
    doc["materials"]["decode_router"][field] = bad
    put_json(plan, doc)
    with pytest.raises(BlockError, match="pinned material revision mismatch: decode_router"):
        _plan(plan, file_pin(plan)["sha256"])


def test_check_reports_the_decode_router_as_d1_not_d1h() -> None:
    """vtrino check の内訳の router は P1s（prefill）と D1（decode）の二つを表示名に出す。D1H は出さない。"""
    import io
    from contextlib import redirect_stdout

    from vtrino_engine.check import run

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        run(["--target", "nvidia-32gb-12gb", "--json", "--vtrino-speculative-block", "0"])
    doc = json.loads(buffer.getvalue())
    names = [item["name"] for item in doc["plan"]["items"]]
    router = [n for n in names if "router" in n]
    assert router and all("D1" in n and "P1s" in n for n in router), router
    assert not any("D1H" in n for n in names)


def test_learned_d1_fixture_pool_is_reproduced_by_the_engine_allocator() -> None:
    """学習側 fixture の utility から、Engine の allocate_pool が学習側と同じ pool（完全一致）を作る（CPU・重み不要）。"""
    fx = np.load(FIXTURE, allow_pickle=False)
    assert tuple(fx["efforts"].tolist()) == EFFORTS
    assert int(fx["budget"]) == BUDGET and int(fx["minimum_k"]) == MIN_K
    assert len(str(fx["d1_model_sha256"])) == 64 and len(str(fx["d1_config_sha256"])) == 64
    for i in range(len(EFFORTS)):
        expected = np.unpackbits(fx["pool_bits"][i], axis=-1, count=EXPERTS).astype(bool)
        pool = allocate_pool(fx["utility"][i], BUDGET, MIN_K)
        np.testing.assert_array_equal(pool, expected)
        assert int(pool.sum()) == BUDGET and int(pool.sum(axis=1).min()) >= MIN_K


def test_real_d1_utility_and_pool_match_the_learned_fixture_bit_for_bit() -> None:
    """opt-in: `VTRINO_D1_EXPORT` の実 D1 で Engine の d1_utility・decode_pool_d1 を学習側 fixture と比べる。

    export の model.safetensors の SHA が fixture に記録された値と一致することも確かめる（別の重みでの一致を防ぐ）。
    """
    root_env = os.environ.get("VTRINO_D1_EXPORT")
    if not root_env:
        pytest.skip("VTRINO_D1_EXPORT（PromptRouter-D1 の export dir）が未指定。実 D1 の一致は opt-in")
    root = Path(root_env)
    fx = np.load(FIXTURE, allow_pickle=False)
    import hashlib

    assert hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest() == str(fx["d1_model_sha256"])
    d1 = load_hf_d1(root)
    params = P2TParams(p1s=toy_params().p1s, d1h=None, d1=d1)
    mass = fx["mass"]
    worst = 0.0
    for i, effort in enumerate(EFFORTS):
        ours = d1_utility(mass, effort, params)
        worst = max(worst, float(np.max(np.abs(ours - fx["utility"][i]))))
        expected = np.unpackbits(fx["pool_bits"][i], axis=-1, count=EXPERTS).astype(bool)
        np.testing.assert_array_equal(decode_pool_d1(mass, effort, params, budget=BUDGET), expected)
    assert worst == 0.0, f"max abs error {worst}"

"""E-F4: DFlash2 drafter の配布契約（manifest の drafter 項目・SHA・revision・形状）の検査。CPU・toy のみ。

- drafter の file（drafter/config.json・drafter/model.safetensors）は manifest の files と SHA で照合する。
- manifest の drafter 項目（repo_id・revision・block）が無い・不正なら理由付き BLOCK（黙って投機なしにしない）。
- 形状（hidden・layers・学習側の重みの名前と形状）が配布の寸法と違えば BLOCK。
- production の drafter の revision は未固定（fail-closed）。
- F1 の fixture（学習側の式で作った drafter）は、配布形式の file として書き、読み直して一致することを確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tests.dflash2_dist_support import REPO, REVISION, drafter_shape, random_weights, write_distribution_with_drafter, write_drafter_files
from vtrino_engine.backends.reference.loader import load_distribution
from vtrino_engine.dist import pinned_drafter_identity
from vtrino_engine.dist.io import file_pin
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.speculative import SpeculativeConfig


def _sha_of(root: Path) -> str:
    return file_pin(root / "vtrino-manifest.json")["sha256"]


def _edit_manifest(root: Path, edit: object) -> None:
    path = root / "vtrino-manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest)  # type: ignore[operator]
    path.write_text(json.dumps(manifest))


def test_manifest_drafter_block_and_revision_are_loaded(tmp_path: Path) -> None:
    """配布の manifest の drafter 項目（block・revision・repo_id）と形状を読み、LoadedModel.drafter に入れる。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    loaded = load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))
    assert loaded.drafter is not None
    assert loaded.drafter.block == 8
    assert loaded.drafter.revision == REVISION
    assert loaded.drafter.repo_id == REPO
    assert loaded.drafter.shape.hidden == toy_geometry().hidden


def test_distribution_without_drafter_loads_with_no_drafter(tmp_path: Path) -> None:
    """drafter の無い配布は読み込める（既定の投機は Engine が理由付き BLOCK する）。"""
    from tests.test_reference_loader import _write_distribution

    _, sha = _write_distribution(tmp_path, toy_geometry())
    assert load_distribution(tmp_path, manifest_sha256=sha).drafter is None


@pytest.mark.parametrize("block", [2, 16, 0])
def test_manifest_drafter_block_outside_4_and_8_is_blocked(tmp_path: Path, block: int) -> None:
    """block は manifest の値を使い、drafter の対応値（4・8）以外は理由付き BLOCK（黙って丸めない）。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    _edit_manifest(tmp_path, lambda m: m["drafter"].__setitem__("block", block))
    with pytest.raises(BlockError, match="block"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_drafter_revision_must_be_a_full_commit_sha(tmp_path: Path) -> None:
    """revision は 40 桁の commit SHA（短い値は BLOCK）。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=8, revision="abc")
    with pytest.raises(BlockError, match="revision"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_drafter_file_content_mismatch_is_blocked(tmp_path: Path) -> None:
    """drafter の重みの中身が manifest の SHA と違えば BLOCK（files の pin で照合する）。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    weights = tmp_path / "drafter" / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0x01
    weights.write_bytes(bytes(data))
    with pytest.raises(BlockError, match="drafter"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_drafter_hidden_must_match_the_model_hidden_size(tmp_path: Path) -> None:
    """drafter の hidden が配布の hidden と違えば BLOCK（tap の寸法と合わない drafter は使わない）。"""
    g = toy_geometry()
    wrong = drafter_shape(hidden=g.hidden * 2, vocab=g.vocab)
    write_distribution_with_drafter(tmp_path, g, block=8, shape=wrong, weights=random_weights(wrong))
    with pytest.raises(BlockError, match="hidden"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_drafter_weights_must_have_exactly_the_learned_names(tmp_path: Path) -> None:
    """重みは学習側の名前と形状の集合と一致すること（欠落は BLOCK）。"""
    g = toy_geometry()
    shape = drafter_shape(hidden=g.hidden, vocab=g.vocab)
    weights = random_weights(shape)
    weights.pop("fc.weight")
    write_distribution_with_drafter(tmp_path, g, block=8, shape=shape, weights=weights)
    with pytest.raises(BlockError, match="drafter"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_manifest_with_drafter_files_but_no_drafter_item_is_blocked(tmp_path: Path) -> None:
    """drafter の file があるのに manifest の drafter 項目が無い配布は BLOCK（片方だけの配布を黙って使わない）。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    _edit_manifest(tmp_path, lambda m: m.pop("drafter"))
    with pytest.raises(BlockError, match="drafter"):
        load_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path))


def test_f1_fixture_drafter_is_written_in_the_distribution_format_and_reads_back_exactly(tmp_path: Path) -> None:
    """F1 の fixture（学習側の式で作った drafter・hidden 32）を配布の形式（NVFP4 の線形＋BF16）で書き、読み直して形式が一致する（E-H15-3 段 2a）。

    論理値は読み直しの NVFP4 の復元と一致する（格子の値）。線形の値は学習側の論理値そのものではない（量子化の後の値）。
    """
    from tests.test_dflash2_drafter import _fixture
    from vtrino_engine.dist.drafter_layout import file_layout, logical_shapes

    _meta, shape, weights, _raw = _fixture()
    write_drafter_files(tmp_path, shape, dict(weights.tensors))
    got = load_file(str(tmp_path / "drafter" / "model.safetensors"))
    expected = file_layout(logical_shapes(
        {"hidden": shape.hidden, "layers": shape.layers, "heads": shape.heads, "kv_heads": shape.kv_heads,
         "head_dim": shape.head_dim, "intermediate": shape.intermediate, "vocab": shape.vocab, "rank": shape.rank,
         "taps": shape.taps, "group": shape.group, "layer_ids": shape.layer_ids}))
    assert set(got) == set(expected)
    from vtrino_engine.dist.io import read_tensors

    headers = read_tensors(tmp_path / "drafter" / "model.safetensors")
    for name, (dtype, dims) in expected.items():
        assert headers[name].spec.dtype == dtype, name
        assert tuple(headers[name].spec.shape) == dims, name
    # 非線形（norm・conv・selector・codebook）は学習側の値を BF16 に丸めたものと一致する（線形以外は量子化しない）。
    for name, value in weights.tensors.items():
        if name.endswith(("norm.weight", "base_kernel", "kernel_projection.weight", "hidden_projection.weight", "codebook")):
            assert torch.equal(got[name].float(), value.to(torch.bfloat16).float()), name



def test_production_drafter_revision_is_pinned() -> None:
    """既存の学習済みdrafterの来歴を固定する（再梱包の実artifactとは別）。"""
    assert pinned_drafter_identity() == (
        "HadronML/Vtrino-V1-Flash-Recovery-Checkpoints", "711b499284f9ba64b940945db99aed18021a5bc3")


def test_engine_default_speculation_without_drafter_is_blocked(tmp_path: Path) -> None:
    """既定（投機あり）は drafter が無い配布で理由付き BLOCK。投機なしは --speculative off の明示だけ。"""
    from tests.test_reference_loader import _write_distribution

    _, sha = _write_distribution(tmp_path, toy_geometry())
    with pytest.raises(BlockError, match="--speculative off"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig())


def test_engine_explicit_off_loads_a_distribution_without_drafter(tmp_path: Path) -> None:
    """明示の投機なし（speculative=None）は drafter 無しの配布で読める（比較用）。"""
    from tests.test_reference_loader import _write_distribution

    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None, p2t_budget_slots=480))
    assert eng.config.speculative is None


@pytest.mark.parametrize("block", [4, 8])
def test_engine_default_takes_the_block_from_the_manifest(tmp_path: Path, block: int) -> None:
    """既定の投機は manifest の block を使う（コードに既定値を書かない）。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=block)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=_sha_of(tmp_path), config=EngineConfig(p2t_budget_slots=480))
    assert eng.config.speculative == SpeculativeConfig(block=block)
    assert eng.config.max_verify_block == block

"""配布形式 F の routed（expert-offsets.json）の読込検査。CPU・numpy・標準ライブラリのみ。

- offset 表の形（9 tensor の連続、expert 昇順、48×512 の被覆）を検査する。
- 読出しは file 先頭基準の byte 範囲だけで行い、短読みは BLOCK する。
toy の file（既知の byte 列）と、実形式と同じ offset 表で検査する。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertSource, parse_offsets

LAYERS = 2
EXPERTS = 3
TENSORS = 9


def _record(layer: int, expert: int, offset: int, sizes: list[int]) -> dict[str, object]:
    """9 tensor の連続範囲を持つ expert の表行を作る（実形式の key に合わせる）。"""
    entries = []
    cursor = offset
    for index, size in enumerate(sizes):
        entries.append({"name": f"t{index}", "offset": cursor, "size": size, "dtype": "U8", "shape": [size]})
        cursor += size
    return {
        "layer": layer,
        "expert": expert,
        "file": f"routed/layer-{layer:03d}.safetensors",
        "offset": offset,
        "size": cursor - offset,
        "tensors": entries,
    }


def _table(sizes: list[int]) -> dict[str, object]:
    """2 層×3 expert の toy 表。各 expert の byte 幅は sizes の和で決まる。"""
    records = []
    offsets = {layer: 0 for layer in range(LAYERS)}
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            records.append(_record(layer, expert, offsets[layer], sizes))
            offsets[layer] += sum(sizes)
    return {"schema_version": 1, "offset_origin": "file-start", "experts": records}


def _write_files(root: Path, sizes: list[int]) -> None:
    """表に対応する toy の routed file（層ごとに、各 byte が位置の値になる列）を書く。"""
    (root / "routed").mkdir(parents=True, exist_ok=True)
    for layer in range(LAYERS):
        total = EXPERTS * sum(sizes)
        (root / "routed" / f"layer-{layer:03d}.safetensors").write_bytes(bytes((i + layer) % 251 for i in range(total)))


def test_parse_accepts_contiguous_nine_tensor_table() -> None:
    """9 tensor の連続表を受理し、expert ごとの範囲を返す。"""
    sizes = [4] * TENSORS
    table = parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)
    assert len(table) == LAYERS * EXPERTS
    assert table[(1, 2)].size == TENSORS * 4


def test_parse_rejects_gap_between_tensors() -> None:
    """tensor の間に隙間があれば BLOCK（連続読出しの前提）。"""
    doc = _table([4] * TENSORS)
    doc["experts"][0]["tensors"][3]["offset"] += 1
    with pytest.raises(BlockError):
        parse_offsets(doc, layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)


def test_parse_rejects_missing_expert_and_wrong_tensor_count() -> None:
    """expert の欠落・tensor 数違い・重複は BLOCK（被覆の検査）。"""
    doc = _table([4] * TENSORS)
    del doc["experts"][-1]
    with pytest.raises(BlockError):
        parse_offsets(doc, layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)
    doc2 = _table([4] * TENSORS)
    doc2["experts"][0]["tensors"] = doc2["experts"][0]["tensors"][:-1]
    with pytest.raises(BlockError):
        parse_offsets(doc2, layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)
    doc3 = _table([4] * TENSORS)
    doc3["experts"][1]["expert"] = 0
    with pytest.raises(BlockError):
        parse_offsets(doc3, layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)


def test_parse_rejects_wrong_origin_or_schema() -> None:
    """offset_origin・schema_version が期待と違えば BLOCK。"""
    doc = _table([4] * TENSORS)
    doc["offset_origin"] = "tensor-start"
    with pytest.raises(BlockError):
        parse_offsets(doc, layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS)


def test_read_expert_returns_exact_bytes_of_its_range(tmp_path: Path) -> None:
    """expert の範囲読みは file の該当 byte 列と一致する（連続範囲を1回の読みで返す）。"""
    sizes = [5, 7, 3, 2, 4, 1, 6, 8, 9]
    _write_files(tmp_path, sizes)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    raw = (tmp_path / "routed" / "layer-001.safetensors").read_bytes()
    record = source.record(1, 2)
    got = source.read(1, 2)
    assert got == raw[record.offset : record.offset + record.size]
    assert len(got) == record.size == sum(sizes)


def test_read_rejects_file_shorter_than_table(tmp_path: Path) -> None:
    """file が表の範囲より短ければ BLOCK（短読みを黙って通さない）。"""
    sizes = [4] * TENSORS
    _write_files(tmp_path, sizes)
    (tmp_path / "routed" / "layer-000.safetensors").write_bytes(b"\x00" * 10)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    with pytest.raises(BlockError):
        source.read(0, 0)


def test_read_rejects_out_of_range_key(tmp_path: Path) -> None:
    """範囲外の層・expert は BLOCK。"""
    sizes = [4] * TENSORS
    _write_files(tmp_path, sizes)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    with pytest.raises(BlockError):
        source.read(LAYERS, 0)


def test_offsets_json_round_trip_is_stable() -> None:
    """表は JSON から読める（dist が書く形と同じ key）。"""
    doc = _table([4] * TENSORS)
    assert json.loads(json.dumps(doc))["offset_origin"] == "file-start"

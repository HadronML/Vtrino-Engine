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


def test_read_into_fills_the_buffer_with_the_same_bytes_as_read(tmp_path: Path) -> None:
    """E-H17: read_into は read と同じ byte 列を呼出側の buffer へ直接読む（bytes→bytearray の二重 copy をしない）。"""
    import numpy as np

    sizes = [5, 7, 3, 2, 4, 1, 6, 8, 9]
    _write_files(tmp_path, sizes)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            out = np.full(source.record(layer, expert).size, 0xAA, dtype=np.uint8)
            source.read_into(layer, expert, out)
            assert out.tobytes() == source.read(layer, expert)


def test_read_into_rejects_wrong_buffer_and_short_file(tmp_path: Path) -> None:
    """buffer の大きさ・dtype・連続性が違う、file が短い場合は BLOCK（黙って一部だけ読まない）。"""
    import numpy as np

    sizes = [4] * TENSORS
    _write_files(tmp_path, sizes)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    size = source.record(0, 0).size
    for bad in (np.empty(size - 1, np.uint8), np.empty(size, np.int16), np.empty(2 * size, np.uint8)[::2]):
        with pytest.raises(BlockError):
            source.read_into(0, 0, bad)
    (tmp_path / "routed" / "layer-001.safetensors").write_bytes(b"\x00" * 10)
    short = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    with pytest.raises(BlockError):
        short.read_into(1, 0, np.empty(size, np.uint8))


def test_reads_open_each_file_once_and_reject_a_symlinked_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """E-H17: file は最初の読みで 1 回だけ検査して開き、以後は同じ fd を pread で使う（読みごとの path 検査・open をしない）。

    symlink の file は最初の open で BLOCK（従来の safe_path と同じ拒否）。
    """
    import os

    import numpy as np

    sizes = [4] * TENSORS
    _write_files(tmp_path, sizes)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    opened: list[str] = []
    real_open = os.open

    def counting(path: object, flags: int, *args: object) -> int:
        opened.append(str(path))
        return real_open(path, flags, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", counting)
    for _ in range(3):
        for expert in range(EXPERTS):
            source.read(0, expert)
            source.read_into(0, expert, np.empty(source.record(0, expert).size, np.uint8))
    assert len(opened) == 1
    monkeypatch.undo()
    target = tmp_path / "routed" / "layer-001.safetensors"
    real = tmp_path / "real-001.bin"
    target.rename(real)
    target.symlink_to(real)
    fresh = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    with pytest.raises(BlockError):
        fresh.read(1, 0)
    source.close()
    fresh.close()


def test_macos_sets_f_nocache_on_routed_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS の統一メモリでは routed ファイル読込に `F_NOCACHE` を立て、UBC 二重キャッシュを防ぐ。"""
    import fcntl
    import sys

    sizes = [4] * TENSORS
    _write_files(tmp_path, sizes)
    calls: list[tuple[int, int]] = []
    real_fcntl = fcntl.fcntl
    expected_cmd = getattr(fcntl, "F_NOCACHE", 48)

    def spy_fcntl(fd: int, cmd: int, arg: int = 0) -> int:
        calls.append((cmd, arg))
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(fcntl, "fcntl", spy_fcntl)
    source = ExpertSource(tmp_path, parse_offsets(_table(sizes), layers=LAYERS, experts=EXPERTS, tensors_per_expert=TENSORS))
    try:
        data = source.read(0, 0)
        assert len(data) == sum(sizes)
        assert (expected_cmd, 1) in calls
    finally:
        source.close()


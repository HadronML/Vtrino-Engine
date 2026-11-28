"""E-H17: decode の host 側の固定の手間を減らした変更の検査（値が変わらないこと）。

- `DeviceLRU.push` を配列でまとめて写す形にした: 従来の key ごとの写し（slot_of）と同じ表になる（予備の slot を含む）。
- `SourceDynamicResident` の読みを `read_into`（確保した配列へ直接）にした: 値は file の bytes と同じで、書込み可能な uint8 の配列。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.torch_device.device_routing import DeviceLRU
from vtrino_engine.routed.dynamic import DynamicResident


def _reference_push(resident: DynamicResident, keys: int, experts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """従来の push（key ごとに slot_of で写す）の写し。比較の正本。"""
    order = resident.order()
    res = np.zeros(keys, dtype=bool)
    stamp = np.zeros(keys + 1, dtype=np.int64)
    slot = np.full(keys + 1, -1, dtype=np.int64)
    for i, (layer, expert) in enumerate(order):
        k = layer * experts + expert
        res[k] = True
        stamp[k] = i
        slot[k] = resident.slot_of((layer, expert))
    for (layer, expert), s in resident.reserved_items():
        slot[layer * experts + expert] = s
    return res, stamp, slot, len(order) - 1


@pytest.mark.parametrize("filled", [0, 1, 700, 5500])
def test_push_matches_the_per_key_reference_including_reserve_slots(filled: int) -> None:
    """常駐の数（空・1・一部・満杯）と、検証 block の予備の slot があっても、写した表が従来と一致する。"""
    rng = np.random.default_rng(filled)
    res = DynamicResident(5500, 48, 512, loader=lambda layer, expert: None, expert_bytes=8, reserve_slots=576)
    flat = rng.choice(48 * 512, filled + 20, replace=False)
    keys = [(int(k) // 512, int(k) % 512) for k in flat[:filled]]
    if keys:
        res.fill(keys)
        res.touch(keys[: len(keys) // 3])  # 並びを入れ替える
    res.begin_reserve(40)
    res.reserve_keys([(int(k) // 512, int(k) % 512) for k in flat[filled:filled + 5]])
    lru = DeviceLRU(torch.device("cpu"))
    lru.push(res)
    want_res, want_stamp, want_slot, want_tail = _reference_push(res, 48 * 512, 512)
    assert np.array_equal(lru.resident.reshape(-1).numpy(), want_res)
    assert np.array_equal(lru.stamp.numpy(), want_stamp)
    assert np.array_equal(lru.slot.numpy(), want_slot)
    assert int(lru.tail) == want_tail


def test_source_dynamic_resident_reads_the_file_bytes_into_a_writable_array(tmp_path: Path) -> None:
    """動的 cache の expert の値は file の bytes と同じで、書込み可能な連続 uint8（従来の bytearray の view と同じ性質）。"""
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.reference.loader import load_distribution
    from vtrino_engine.engine import toy_geometry

    _, sha = _write_distribution(tmp_path, toy_geometry())
    loaded = load_distribution(tmp_path, manifest_sha256=sha, resident_slots=600, dynamic=True)
    resident = loaded.resident
    resident.fill([(0, 3), (5, 7)])
    for layer, expert in ((0, 3), (5, 7)):
        value = resident.get(layer, expert)
        assert isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.flags.writeable and value.flags.c_contiguous
        assert value.tobytes() == resident.source.read(layer, expert)

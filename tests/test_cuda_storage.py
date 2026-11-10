"""旧B4からCUDA単体の変換・領域・転送検査を保持する。vLLMの偽module/runnerは使わない。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.cuda.routed_convert import KERNEL_EXPERT_BYTES
from vtrino_engine.backends.cuda.routed_layout import RoutedKernelTable, convert_layer_to_bytes, kernel_expert_nbytes, kernel_regions
from vtrino_engine.backends.cuda.routed_store import RegionStore
from vtrino_engine.backends.cuda.transfer_runner import SharedTransferRunner
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedStore

HIDDEN = 128
MID = 64
SLOTS = 12
LAYERS = 2
EXPERTS = 16


def toy_pool() -> np.ndarray:
    """転送のためだけの小規模論理pool。"""
    pool = np.zeros((LAYERS, EXPERTS), dtype=bool)
    pool[:, :10] = True
    return pool


class FakeChild:
    """`CopyChild` の偽物。copy の呼出し（slot・payload）と event の状態を記録する。"""

    def __init__(self, slots: int, nbytes: int) -> None:
        """slots 個の領域を確保する。address は確保ごとに一意。"""
        self.buffer = torch.zeros((slots, nbytes), dtype=torch.uint8)
        self.address = int(self.buffer.data_ptr())
        self.log: list[str] = []
        self._complete = True

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ書く（非同期の代用として、event 完了まで done は False）。"""
        self.buffer[slot] = torch.tensor(list(payload), dtype=torch.uint8)
        self.log.append("copy")
        self._complete = False

    def record(self) -> None:
        """event を記録する。"""
        self.log.append("record")

    def done(self) -> bool:
        """完了したか。"""
        return self._complete

    def synchronize(self) -> None:
        """完了させる（graph の外での待機の代用）。"""
        self.log.append("sync")
        self._complete = True


def _expert_regions_only(seed: int) -> dict[str, torch.Tensor]:
    """toy の 1 expert（B3 の `_expert` と同じ論理形）。"""
    gen = torch.Generator().manual_seed(seed)
    half = HIDDEN // 2
    return {
        "gate_weight": torch.randint(0, 255, (MID, half), generator=gen, dtype=torch.uint8),
        "up_weight": torch.randint(0, 255, (MID, half), generator=gen, dtype=torch.uint8),
        "down_weight": torch.randint(0, 255, (HIDDEN, MID // 2), generator=gen, dtype=torch.uint8),
        "gate_scale": (torch.rand((MID, HIDDEN // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "up_scale": (torch.rand((MID, HIDDEN // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "down_scale": (torch.rand((HIDDEN, MID // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "gate_scale_2": torch.tensor([0.5], dtype=torch.float32),
        "up_scale_2": torch.tensor([0.75], dtype=torch.float32),
        "down_scale_2": torch.tensor([0.25], dtype=torch.float32),
    }


def fake_repack(name: str, weight: torch.Tensor) -> torch.Tensor:
    """gptq_marlin_repack の偽物（vLLM と同じ引数名で呼ばれる）。入力 byte を決定的に並べ替え、byte 数を保つ。"""
    flat = weight.reshape(-1)
    return torch.roll(flat, 1).reshape(weight.shape).contiguous()


def test_kernel_regions_total_matches_b3_constant_at_real_dimensions() -> None:
    """実寸法（hidden 2560・mid 640）の領域合計が、B3 の定数 KERNEL_EXPERT_BYTES（2,764,808 B）と一致する。"""
    regions = kernel_regions(2560, 640)
    assert kernel_expert_nbytes(regions) == KERNEL_EXPERT_BYTES


def test_kernel_regions_are_contiguous_and_named() -> None:
    """領域は offset が連続で、vLLM の parameter 名（w13/w2 の weight・scale・scale_2）を持つ。"""
    regions = kernel_regions(HIDDEN, MID)
    assert [r.name for r in regions] == ["w13_weight", "w13_scale", "w13_scale_2", "w2_weight", "w2_scale", "w2_scale_2"]
    cursor = 0
    for region in regions:
        assert region.offset == cursor
        cursor += region.nbytes


def test_kernel_regions_block_on_bad_dimensions() -> None:
    """Marlin の tile に合わない寸法は BLOCK する。"""
    with pytest.raises(BlockError):
        kernel_regions(100, 64)


def test_layer_bytes_per_expert_match_regions_and_order() -> None:
    """層の変換は expert ごとに領域の合計 byte 数の payload を返す（各領域の byte 数を検査する）。"""
    experts = {i: _expert_regions_only(i) for i in range(4)}
    out = convert_layer_to_bytes(experts, hidden=HIDDEN, mid=MID, repack=fake_repack)
    regions = kernel_regions(HIDDEN, MID)
    assert set(out) == {0, 1, 2, 3}
    assert all(len(payload) == kernel_expert_nbytes(regions) for payload in out.values())


def test_layer_bytes_block_on_gap_in_expert_numbers() -> None:
    """expert 番号が 0.. の連続でなければ BLOCK（欠落を黙って詰めない）。"""
    experts = {0: _expert_regions_only(0), 2: _expert_regions_only(2)}
    with pytest.raises(BlockError):
        convert_layer_to_bytes(experts, hidden=HIDDEN, mid=MID, repack=fake_repack)


def test_table_put_twice_and_missing_read_block() -> None:
    """kernel 形式の表は二重登録と未登録の読込を BLOCK する（0埋めしない）。"""
    table = RoutedKernelTable()
    table.put(0, 0, b"abc")
    with pytest.raises(BlockError):
        table.put(0, 0, b"def")
    with pytest.raises(BlockError):
        table.read(0, 1)


def _store(slots: int = SLOTS) -> RegionStore:
    """偽の子で領域の置き場を作る。"""
    return RegionStore(kernel_regions(HIDDEN, MID), slots=slots, make_child=FakeChild)


def test_region_store_copy_splits_payload_per_region_and_records_every_child() -> None:
    """1 expert の payload は領域ごとに分けて各子へ copy され、全子に record が入る。"""
    store = _store()
    payload = bytes(range(256)) * (store.payload_bytes // 256) + bytes(store.payload_bytes % 256)
    store.copy(3, payload)
    store.record()
    offset = 0
    for region in store.regions:
        child: FakeChild = store.child(region.name)  # type: ignore[assignment]
        assert child.log[-1] == "record"
        assert bytes(child.buffer[3].tolist()) == payload[offset : offset + region.nbytes]
        offset += region.nbytes


def test_region_store_rejects_bad_slot_and_size() -> None:
    """slot 番号と payload の長さを CUDA に触れる前に検査する。"""
    store = _store()
    with pytest.raises(BlockError):
        store.copy(SLOTS, b"x" * store.payload_bytes)
    with pytest.raises(BlockError):
        store.copy(0, b"x")


def test_transfer_publish_only_after_every_child_is_done() -> None:
    """転送の publish は全子が完了した後だけ（旧表で新しい置き場を読まない）。"""
    store = _store(slots=LAYERS * 10)
    table = RoutedKernelTable()
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            table.put(layer, expert, b"\x00" * store.payload_bytes)
    published: list[np.ndarray] = []
    transfer = SharedTransferRunner(
        SharedStore(slots=LAYERS * 10, layers=LAYERS, experts=EXPERTS, min_k=10), store, table, lambda m: published.append(m.copy())
    )
    pool = toy_pool()
    transfer.initial_load(pool)
    assert transfer.busy
    transfer.ensure_ready()
    assert transfer.busy and published == []
    store.synchronize()
    transfer.ensure_ready()
    assert not transfer.busy and len(published) == 1

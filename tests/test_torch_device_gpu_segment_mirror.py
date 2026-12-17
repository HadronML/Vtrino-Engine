"""E-H10: 2 段 cache の device slot（GPU 段だけを VRAM に確保し、段は GpuSegment の (層, expert) の集合で決める）。

- device の row は GPU 段の容量（GpuSegment の capacity）だけ。GPU 段の expert は置いた時に空き row へ発行し、host の bytes は
  手放す（`OnDevice` の印。RAM の計上は RAM 段だけ）。RAM 段の expert は発行せず、host の bytes を C kernel が読む。
- 動的 cache の状態機械（LRU・対応表・追い出し・読込み数）は段の選び方に依らない（routing は配置で変わらない）。
- turn の始まりの選び直し（`retier`）: GPU 段から外れた expert は device から host へ読み戻し（bytes は不変）、
  新たに GPU 段に入った常駐の expert は発行する。検証 block の最中は BLOCK。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_two_tier_mirror import _Stage as _FakeStage
from vtrino_engine.backends.torch_device.cpu_route import bases_from_resident
from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror, OnDevice
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.gpu_segment import GpuSegment, TopUtilityPolicy

LAYERS, EXPERTS, NB = 2, 8, 8


class _CopyRing:
    """偽の staging（発行を記録し、payload を同期に device の代用 buffer の row へ写す）。"""

    def __init__(self, buffer: torch.Tensor) -> None:
        self.buffer = buffer
        self.submitted: list[int] = []

    def submit(self, slot: int, payload: bytes | np.ndarray, *, after: object) -> object:
        src = np.frombuffer(payload, dtype=np.uint8) if isinstance(payload, bytes) else payload
        self.buffer[slot].copy_(torch.from_numpy(np.array(src, dtype=np.uint8)))
        self.submitted.append(slot)
        return object()

    def drain(self) -> None:
        return None


class _Stage(_FakeStage):
    """偽の stage（row は GPU 段の容量。copy は同期）。"""

    def __init__(self, rows: int, nbytes: int) -> None:
        super().__init__(rows, nbytes)
        self.ring = _CopyRing(self.buffer)  # type: ignore[assignment]


def _bytes(layer: int, expert: int) -> np.ndarray:
    return np.full(NB, layer * 16 + expert, dtype=np.uint8)


def _setup(capacity: int, utility: np.ndarray, *, cache: int = 6, reserve: int = 0) -> tuple[DynamicResident, DeviceSlotMirror, GpuSegment, _Stage]:
    """動的 cache（loader は (層, expert) の bytes）・GPU 段・鏡。stage の row は GPU 段の容量だけ。"""
    r = DynamicResident(capacity=cache, layers=LAYERS, experts=EXPERTS, loader=_bytes, expert_bytes=NB, reserve_slots=reserve)
    seg = GpuSegment(layers=LAYERS, experts=EXPERTS, capacity=capacity, policy=TopUtilityPolicy())
    seg.begin_turn(utility)
    stage = _Stage(max(1, capacity), NB)
    mirror = DeviceSlotMirror(r, stage, segment=seg, release_host=True)  # type: ignore[arg-type]
    return r, mirror, seg, stage


def _utility(top: list[tuple[int, int]]) -> np.ndarray:
    u = np.zeros((LAYERS, EXPERTS))
    for rank, (layer, expert) in enumerate(top):
        u[layer, expert] = 10.0 - rank
    return u


def test_only_segment_experts_get_device_rows_and_release_their_host_bytes() -> None:
    """GPU 段の expert だけが row へ発行され、host の bytes は OnDevice の印になる。RAM 段は host の bytes のまま。"""
    r, mirror, _seg, stage = _setup(2, _utility([(0, 1), (1, 3)]))
    for key in [(0, 0), (0, 1), (1, 3), (1, 2)]:
        r.admit(key)
    assert stage.ring.submitted == [0, 1]  # row は GPU 段の容量（2）の中
    for key in [(0, 1), (1, 3)]:
        slot = r.slot_of(key)
        assert isinstance(r.get(*key), OnDevice)
        assert mirror.is_gpu(slot)
    for key in [(0, 0), (1, 2)]:
        assert np.array_equal(r.get(*key), _bytes(*key))
        assert not mirror.is_gpu(r.slot_of(key))
        with pytest.raises(BlockError, match="RAM tier"):
            mirror.read(r.slot_of(key))


def test_device_rows_hold_the_expert_bytes_and_are_reused_after_eviction() -> None:
    """GPU 段の row の bytes は配布の bytes。追い出した GPU 段の expert の row は空きに戻り、次の GPU 段の expert が使う。"""
    r, mirror, _seg, stage = _setup(1, _utility([(0, 1), (0, 2)]), cache=2)
    r.admit((0, 1))
    row_bytes = mirror.read(r.slot_of((0, 1)))
    assert torch.equal(row_bytes, torch.from_numpy(_bytes(0, 1)))
    r.admit((0, 5))
    r.admit((0, 6))  # (0, 1) を追い出す（LRU の先頭）
    assert not r.contains((0, 1))
    assert mirror.rows_in_use() == 0
    r.admit((0, 1))  # 同じ turn で GPU 段の expert を読み直すと、空いた row へ発行する
    assert torch.equal(mirror.read(r.slot_of((0, 1))), torch.from_numpy(_bytes(0, 1)))
    assert stage.ring.submitted == [0, 0]


def test_the_cache_state_machine_does_not_depend_on_the_segment() -> None:
    """同じ読込み列なら、GPU 段の選び方（空・一部・別の一部）に依らず LRU の並び・対応表・統計が同じ（routing は配置に依らない）。"""
    seq = [(0, 0), (0, 1), (1, 3), (1, 2), (0, 4), (1, 7), (0, 6), (1, 1), (0, 0)]
    states = []
    for top in ([], [(0, 1), (1, 3)], [(0, 0), (1, 7), (0, 6)]):
        r, _mirror, _seg, _stage = _setup(len(top), _utility(top))
        for key in seq:
            if r.contains(key):
                r.touch([key])
            else:
                r.admit(key)
        states.append((r.order(), [r.slot_of(k) for k in r.order()], r.loads, r.evictions, r.hits))
    assert states[0] == states[1] == states[2]


def test_retier_reads_back_demoted_bytes_and_issues_promoted_ones() -> None:
    """turn の始まりの選び直し: 外れた expert は device から host へ同じ bytes を読み戻し、入った expert は発行して host を手放す。"""
    r, mirror, seg, stage = _setup(2, _utility([(0, 1), (1, 3)]))
    for key in [(0, 0), (0, 1), (1, 3), (1, 2)]:
        r.admit(key)
    seg.end_turn()
    seg.begin_turn(_utility([(0, 0), (1, 3)]))
    moved = mirror.retier()
    assert moved == {"promoted": 1, "demoted": 1}
    assert np.array_equal(r.get(0, 1), _bytes(0, 1))  # 読み戻した bytes は配布の bytes
    assert isinstance(r.get(0, 0), OnDevice)
    assert torch.equal(mirror.read(r.slot_of((0, 0))), torch.from_numpy(_bytes(0, 0)))
    assert torch.equal(mirror.read(r.slot_of((1, 3))), torch.from_numpy(_bytes(1, 3)))
    assert stage.ring.submitted[-1] in (0, 1)
    assert mirror.rows_in_use() == 2


def test_retier_inside_a_verify_block_is_blocked() -> None:
    """検証 block の最中（予備が開いている）は選び直さない（BLOCK）。"""
    r, mirror, seg, _stage = _setup(1, _utility([(0, 1)]), reserve=4)
    r.begin_reserve(2)
    seg.end_turn()
    seg.begin_turn(_utility([(0, 2)]))
    with pytest.raises(BlockError, match="verify block"):
        mirror.retier()


def test_reserved_segment_experts_get_rows_and_keep_them_when_installed() -> None:
    """検証 block の予備に読んだ GPU 段の expert も row へ発行し、block 末に常駐へ入れても row はそのまま（copy しない）。"""
    r, mirror, _seg, stage = _setup(2, _utility([(0, 1), (0, 2)]), reserve=4)
    r.begin_reserve(2)
    r.reserve_keys([(0, 1), (0, 3)])
    slot = r.slot_of((0, 1))
    assert mirror.is_gpu(slot) and not mirror.is_gpu(r.slot_of((0, 3)))
    r.install_reserved((0, 1), at_head=False)
    r.end_reserve()  # (0, 3) は捨てる
    assert r.slot_of((0, 1)) == slot and mirror.is_gpu(slot)
    assert stage.ring.submitted == [0]


def test_the_cpu_path_refuses_bytes_that_live_on_the_device() -> None:
    """CPU 経路（C kernel の base）は GPU 段の expert（host に bytes が無い）を読まない（BLOCK、黙ってゼロを読まない）。"""
    from vtrino_engine.backends.base import Route

    r, _mirror, _seg, _stage = _setup(1, _utility([(0, 1)]))
    r.admit((0, 1))
    r.store = type("S", (), {"experts": EXPERTS})()  # type: ignore[attr-defined]
    route = Route(torch.tensor([[1] * 10]), torch.full((1, 10), 0.1))
    with pytest.raises(BlockError, match="device"):
        bases_from_resident(r, layer=0, route=route)  # type: ignore[arg-type]


def test_the_stage_must_hold_the_segment_capacity() -> None:
    """stage の row が GPU 段の容量より少なければ BLOCK（黙って row を共有しない）。release_host は段の構成だけ。"""
    r = DynamicResident(capacity=4, layers=LAYERS, experts=EXPERTS, loader=_bytes, expert_bytes=NB)
    seg = GpuSegment(layers=LAYERS, experts=EXPERTS, capacity=3, policy=TopUtilityPolicy())
    with pytest.raises(BlockError, match="segment"):
        DeviceSlotMirror(r, _Stage(2, NB), segment=seg, release_host=True)  # type: ignore[arg-type]
    with pytest.raises(BlockError, match="release"):
        DeviceSlotMirror(r, _Stage(r.physical_slots, NB), release_host=True)  # type: ignore[arg-type]


def test_over_budget_segment_promotes_only_accepted_keys_and_recycles_evicted_rows() -> None:
    """gpu_slots > budget の構成では、採用キーのみ空き GPU row へ即時昇格し、不採用キーは RAM に留まる。"""
    u = np.arange(LAYERS * EXPERTS, dtype=np.float64).reshape(LAYERS, EXPERTS)
    # cache=4, reserve=4, segment.capacity=5 (> cache=4); _setup が seg.begin_turn(u) 済み
    r, mirror, _seg, _ = _setup(5, u, cache=4, reserve=4)
    r.pool_loader(None, ((6, 7), (6, 7)))
    mirror.retier()
    assert mirror.rows_in_use() == 4
    # (0, 0) は採用キー、(0, 1) は不採用キーとして予備ロード
    r.begin_reserve(4)
    mirror._adopt_promote_keys = {(0, 0)}
    try:
        r.reserve_keys([(0, 0), (0, 1)])
    finally:
        mirror._adopt_promote_keys = None
    assert mirror.is_gpu(r.slot_of((0, 0)))
    assert not mirror.is_gpu(r.slot_of((0, 1)))
    mirror.await_all(host=True)
    r.end_reserve()


def test_min_per_layer_floor_blocks_cross_layer_theft_and_refills_from_ram() -> None:
    """When `min_per_layer > 0`, evicting a floor-layer GPU expert must never donate its row to another layer; refill restores floor."""
    # 2 layers, 8 experts, cache=8 (4 per layer), GPU segment capacity=5 with min_per_layer=2 (layer 0 starts at 2, layer 1 at 3).
    u = np.zeros((LAYERS, EXPERTS), dtype=np.float64)
    u[1, 0], u[1, 1], u[1, 2] = 10.0, 9.0, 8.0
    u[0, 0], u[0, 1] = 7.0, 6.0
    r = DynamicResident(capacity=8, layers=LAYERS, experts=EXPERTS, loader=_bytes, expert_bytes=NB, reserve_slots=2)
    seg = GpuSegment(layers=LAYERS, experts=EXPERTS, capacity=5, policy=TopUtilityPolicy(min_per_layer=2))
    seg.begin_turn(u)
    assert seg.layer_counts == (2, 3)
    stage = _Stage(5, NB)
    mirror = DeviceSlotMirror(r, stage, segment=seg, release_host=True)  # type: ignore[arg-type]

    # Fill LRU: layer 0 has (0,0),(0,1) on GPU and (0,2),(0,3) on RAM; layer 1 has (1,0),(1,1),(1,2) on GPU and (1,3) on RAM.
    # Insert (0,0) oldest so the next admit evicts (0,0) (a floor-layer GPU expert!).
    for key in [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]:
        r.admit(key)
    mirror.await_all(host=True)
    assert mirror.rows_in_use() == 5

    # Evict (0, 0) by admitting a new layer-1 expert (1, 4), and attempt cross-layer promotion of (1, 4).
    r.admit((1, 4))
    assert (0, 0) not in r._lru
    assert len(mirror._free_rows) == 1
    # Promote (1, 4): layer 0 is at floor (2 == min_per_layer), so (1, 4) MUST NOT steal (0, 0)'s dead GPU slot!
    # Instead, `_refill_under_floor_layers()` refills layer 0 with its live RAM-tier LRU expert ((0, 3) or (0, 2)).
    promoted = mirror.promote_free_rows([(1, 4)])
    mirror.await_all(host=True)
    assert promoted == 1
    assert not mirror.is_gpu(r.slot_of((1, 4)))
    live_counts = [0, 0]
    for slot in mirror._row_of:
        live_counts[mirror._key_of[slot][0]] += 1
    assert live_counts == [2, 3]
    assert seg.layer_counts == (2, 3)

    # Now evict (1, 0) (layer 1 is ABOVE floor: 3 > 2): layer 0 IS allowed to take that dead row.
    # Touch layer-0 keys and (1,1),(1,2),(1,3),(1,4) so (1, 0) becomes oldest in LRU.
    for key in [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (1, 4)]:
        if key in r._lru:
            r._lru.move_to_end(key)
    r.admit((0, 4))
    assert (1, 0) not in r._lru
    promoted2 = mirror.promote_free_rows([(0, 4)])
    mirror.await_all(host=True)
    assert promoted2 == 1
    assert mirror.is_gpu(r.slot_of((0, 4)))
    live_counts2 = [0, 0]
    for slot in mirror._row_of:
        live_counts2[mirror._key_of[slot][0]] += 1
    assert live_counts2 == [3, 2]
    assert seg.layer_counts == (3, 2)

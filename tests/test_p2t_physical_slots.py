"""E-F2c: 物理 slot の間接参照（予備は常駐へ対応表の付け替えだけで移す）・物理 slot 超過の BLOCK・予備の guard の検査。

CUDA の代用は偽 lane（RecordingLane）。偽 lane は copy の発行・実行を trace に残すので、
「付け替えで copy が起きない」「物理 slot の超過は読込み前に BLOCK する」「空き slot への copy は guard の後」を順序で確かめる。
実 CUDA の帯域・重なりは gpu-pending（ここでは順序と対応表だけを検査する）。
"""

from __future__ import annotations

import pytest

from tests.test_torch_device_slots import NBYTES, RESERVE, Trace, payload, recording_stage
from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident


def _mirror(trace: Trace, capacity: int, reserve: int) -> tuple[DynamicResident, DeviceSlotMirror]:
    """偽 lane の device slot 付きの置き場（物理 slot = capacity + reserve）。"""
    resident = DynamicResident(capacity, 48, 512, reserve_slots=reserve,
                               loader=lambda layer, expert: payload(layer, expert), expert_bytes=NBYTES)
    return resident, DeviceSlotMirror(resident, recording_stage(trace, resident))


def _copies(trace: Trace) -> list[str]:
    """copy の発行と実行の印だけを取り出す（順序の検査用）。"""
    return [e for e in trace.events if e.startswith(("issue", "run"))]


def test_install_reserved_moves_the_physical_slot_without_a_copy() -> None:
    """予備から常駐への付け替えは対応表だけを変える。発行・実行（copy）は増えず、物理 slot は同じ番号のまま。"""
    trace = Trace()
    resident, mirror = _mirror(trace, capacity=4, reserve=RESERVE)
    resident.fill([(0, 1), (0, 2)])
    resident.begin_reserve(RESERVE)
    resident.reserve_keys([(0, 5)])
    mirror.await_all(host=True)
    reserved_slot = resident.slot_of((0, 5))
    issued_before = mirror.issued
    trace.events.clear()
    resident.install_reserved((0, 5), at_head=False)
    assert mirror.issued == issued_before  # 発行は増えない
    assert _copies(trace) == []  # copy（issue・run）は1つも起きない
    assert resident.slot_of((0, 5)) == reserved_slot  # 同じ物理 slot を指す（対応表の付け替えだけ）
    resident.end_reserve()


def test_block_commit_moves_reserved_experts_without_copies_when_full() -> None:
    """常駐が満杯の時も、予備の付け替えは LRU の先頭を追い出した後に、予備の物理 slot をそのまま常駐にする（copy 無し）。"""
    trace = Trace()
    resident, mirror = _mirror(trace, capacity=4, reserve=RESERVE)
    resident.fill([(0, 1), (0, 2), (0, 3), (0, 4)])
    resident.begin_reserve(RESERVE)
    resident.reserve_keys([(0, 10), (0, 11)])
    mirror.await_all(host=True)
    slots = {k: resident.slot_of(k) for k in [(0, 10), (0, 11)]}
    trace.events.clear()
    resident.install_reserved((0, 10), at_head=False)  # 満杯なので LRU の先頭 (0,1) を追い出す
    resident.install_reserved((0, 11), at_head=False)  # 次の先頭 (0,2) を追い出す
    assert _copies(trace) == []
    assert resident.evictions == 2
    assert {k: resident.slot_of(k) for k in slots} == slots  # 付け替えた物理 slot は予備の時と同じ番号
    resident.end_reserve()


def test_reserve_beyond_the_physical_slots_is_blocked_before_any_read() -> None:
    """物理 slot を超える予備の読込みは、読込みの前に全件を検査して BLOCK する（途中の読込みを残さない）。

    begin_reserve は件数を予備の物理数以下に制限するため、通常は件数の検査が先に効く。ここでは件数の上限だけを
    検査用に緩め、物理 slot の検査（常駐 2 ＋ 予備 3 = 5 > 物理 4）に届かせる。
    """
    trace = Trace()
    resident, _unused = _mirror(trace, capacity=2, reserve=2)
    resident.fill([(0, 1), (0, 2)])
    resident.begin_reserve(2)
    resident._reserve_limit = 10  # 検査用: 件数の上限だけを緩める（物理の検査に届かせる）
    before = len(trace.events)  # fill の発行の後の位置（ここから先に copy が増えないこと）
    with pytest.raises(BlockError, match="physical slots"):
        resident.reserve_keys([(0, 5), (0, 6), (0, 7)])
    assert resident.reserve_count() == 0
    assert len(trace.events) == before  # BLOCK の前に何も発行・実行していない（全件を検査してから読む）
    resident.end_reserve()


def test_reserve_limit_above_the_physical_reserve_is_blocked_at_open() -> None:
    """block の予備の上限が物理の予備 slot 数を超えると、開く時に BLOCK する（入らない block を読まない）。"""
    resident = DynamicResident(4, 48, 512, reserve_slots=8, loader=None, expert_bytes=1)
    with pytest.raises(BlockError, match="reserve slots"):
        resident.begin_reserve(RESERVE)


def test_reserved_copy_into_a_freed_slot_waits_for_the_last_read_guard() -> None:
    """予備の copy が、追い出した物理 slot の空きへ入る時は、その slot の最後の読み（guard）の後に走る。

    常駐 1 ＋ 予備 1（物理 2）で、常駐の slot 0 を計算が読んだ印（guard）を付ける。予備の expert は空きの slot 1 へ発行する。
    その後、常駐の 0 を追い出して空いた slot 0 を次の読込みが再利用する時、その copy は guard-done slot0 の後に走る。
    OrderedLane の trace で「guard-done slot0」が「run slot0」より前にあることを確かめる。
    """
    import numpy as np

    from tests.test_torch_device_slot_compute import OrderedLane
    from vtrino_engine.backends.cuda.staging import DEFAULT_STAGING_ROWS, Stage, StagingRing

    trace = Trace()
    resident = DynamicResident(1, 48, 512, reserve_slots=1,
                               loader=lambda layer, expert: payload(layer, expert), expert_bytes=NBYTES)
    host = np.zeros((DEFAULT_STAGING_ROWS, NBYTES), dtype=np.uint8)
    lane = OrderedLane(trace, slots=resident.physical_slots, nbytes=NBYTES, host=host)
    ring = StagingRing(host=host, slots=resident.physical_slots, payload_bytes=NBYTES, lane=lane)
    mirror = DeviceSlotMirror(resident, Stage(ring=ring, lane=lane, pinned=True))
    resident.fill([(0, 1)])  # 物理 slot 0 が常駐（追い出し候補）
    mirror.await_all(host=True)
    old = resident.slot_of((0, 1))
    assert old == 0
    lane.slot_of_mark = old
    mirror.mark_guard(old)  # 計算が slot 0 を読み終えた印（slot 0 の次の copy の guard）
    trace.events.clear()
    resident.begin_reserve(1)
    resident.reserve_keys([(0, 5)])  # 空きの物理 slot 1 へ発行
    mirror.await_all(host=True)
    resident.install_reserved((0, 5), at_head=False)  # 満杯 → (0,1) を追い出し、slot 0 は空きへ戻る
    resident.end_reserve()
    # 次の読込み（空きの slot 0 を使う）。その copy は slot 0 の guard の後に実行される。
    resident.admit((0, 9))
    mirror.await_all(host=True)
    assert resident.slot_of((0, 9)) == old
    events = trace.events
    guard_at = events.index(f"guard-done slot{old}")
    run_at = events.index(f"run slot{old}")
    assert guard_at < run_at, events


def test_discard_block_keeps_the_cache_and_the_physical_slots_consistent() -> None:
    """block を捨てると、予備の物理 slot は空きに戻り、常駐の対応表は変わらない（次の block で同じ slot を使える）。"""
    trace = Trace()
    resident, mirror = _mirror(trace, capacity=2, reserve=RESERVE)
    resident.fill([(0, 1), (0, 2)])
    before = resident.order()
    resident.begin_reserve(RESERVE)
    resident.reserve_keys([(0, 9)])
    mirror.await_all(host=True)
    resident.end_reserve()
    assert resident.order() == before
    assert resident.reserve_count() == 0
    assert len(resident.occupied_slots()) == 2  # 常駐 2 件だけが物理 slot を占める

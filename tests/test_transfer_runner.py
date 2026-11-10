"""共有置き場への差分転送 runner の順序検査（CPU・偽の copy backend）。

CUDA の stream・event・pinned は CPU では代用する。ここで検査するのは呼出し順序と状態の規則:
- 同じ (層, expert) は転送しない。転送は差分だけ。
- 対応表（publish）は転送の event が完了した後にだけ更新される。
- 転送中（busy）は forward を BLOCK する（旧対応表が上書き中の slot を指すため）。
- 置き場の payload の address は更新で変わらない（graph 両立のための固定 address）。
GPU 上で同じ順序が成り立つかは GPU 検証で確かめる（報告の項目）。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.backends.cuda.transfer_runner import FakeCopyBackend, SharedTransferRunner
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedSlotPlan, SharedStore, slot_map

LAYERS = 48
EXPERTS = 512
BUDGET = 6300
PAYLOAD = 16  # toy の 1 expert の byte 数（実寸は 2,764,812 B）


class ToySource:
    """expert の payload を決定的に返す（実際は CPU pinned の読込結果）。"""

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) から一意な PAYLOAD バイトを返す。"""
        base = (layer * EXPERTS + expert) % 251
        return bytes((base + i) % 256 for i in range(PAYLOAD))


def _pool(counts: list[int], seed: int) -> np.ndarray:
    """層別本数を決定的に選んだ bool pool。"""
    rng = np.random.default_rng(seed)
    pool = np.zeros((LAYERS, EXPERTS), dtype=bool)
    for layer, k in enumerate(counts):
        pool[layer, rng.choice(EXPERTS, size=k, replace=False)] = True
    return pool


def _counts(total: int, seed: int) -> list[int]:
    """各層 10 以上・合計 total の偏った層別本数（決定的）。"""
    rng = np.random.default_rng(seed)
    weights = rng.random(LAYERS) ** 2 + 0.05
    counts = np.full(LAYERS, 10, dtype=np.int64)
    rest = total - 10 * LAYERS
    alloc = np.floor(weights / weights.sum() * rest).astype(np.int64)
    counts += np.minimum(alloc, EXPERTS - 10)
    left = total - int(counts.sum())
    for layer in np.argsort(-weights, kind="stable"):
        if left <= 0:
            break
        take = min(EXPERTS - int(counts[layer]), left)
        counts[layer] += take
        left -= take
    return [int(c) for c in counts]


def _runner(pool: np.ndarray) -> tuple[SharedTransferRunner, FakeCopyBackend, list[np.ndarray]]:
    """初回配置の event を完了させ、publish 済みの runner と、publish された対応表の記録を作る。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    published: list[np.ndarray] = []
    backend = FakeCopyBackend(slots=BUDGET, payload_bytes=PAYLOAD)
    runner = SharedTransferRunner(store, backend, ToySource(), publish=lambda m: published.append(m.copy()))
    runner.initial_load(pool)
    backend.complete_all()
    runner.ensure_ready()
    return runner, backend, published


def test_initial_load_places_pool_and_publishes_once() -> None:
    """初回配置は pool 全体を転送し、event 完了後に対応表を1回 publish する。"""
    pool = _pool(_counts(BUDGET, seed=1), seed=2)
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    published: list[np.ndarray] = []
    backend = FakeCopyBackend(slots=BUDGET, payload_bytes=PAYLOAD)
    runner = SharedTransferRunner(store, backend, ToySource(), publish=lambda m: published.append(m.copy()))
    runner.initial_load(pool)
    assert published == []  # event 未完了の間は publish しない
    assert runner.busy
    backend.complete_all()
    runner.ensure_ready()
    assert len(published) == 1
    assert np.array_equal(published[0] >= 0, pool)
    assert backend.copies == int(pool.sum())


def test_apply_moves_only_missing_experts_and_keeps_slot_addresses() -> None:
    """差分転送は (層, expert) の不足分だけ。置き場の address は変わらない。"""
    old = _pool(_counts(BUDGET, seed=3), seed=4)
    new = _pool(_counts(BUDGET, seed=5), seed=6)
    runner, backend, _ = _runner(old)
    address = backend.address
    copies_before = backend.copies
    result = runner.apply(new)
    assert result.count == int((new & ~old).sum())
    assert backend.copies - copies_before == result.count
    assert backend.address == address


def test_publish_happens_only_after_the_copy_event_completes() -> None:
    """対応表は event 完了（ensure_ready）の後にだけ更新される。完了前の ensure_ready では publish しない。"""
    old = _pool(_counts(BUDGET, seed=7), seed=8)
    new = _pool(_counts(BUDGET, seed=9), seed=10)
    runner, backend, published = _runner(old)
    runner.apply(new)
    runner.ensure_ready()  # event 未完了
    assert len(published) == 1
    assert runner.busy
    backend.complete_all()
    runner.ensure_ready()
    assert len(published) == 2
    assert not runner.busy
    assert np.array_equal(published[-1] >= 0, new)


def test_forward_is_blocked_while_copy_is_in_flight() -> None:
    """転送中の forward は BLOCK（旧表が上書き中の slot を指すため）。"""
    old = _pool(_counts(BUDGET, seed=11), seed=12)
    new = _pool(_counts(BUDGET, seed=13), seed=14)
    runner, _, _ = _runner(old)
    runner.apply(new)
    with pytest.raises(BlockError):
        runner.assert_idle()


def test_apply_while_busy_is_rejected() -> None:
    """前の転送が未完了なら次の apply は BLOCK（順序の逆転を防ぐ）。"""
    old = _pool(_counts(BUDGET, seed=15), seed=16)
    new = _pool(_counts(BUDGET, seed=17), seed=18)
    runner, _, _ = _runner(old)
    runner.apply(new)
    with pytest.raises(BlockError):
        runner.apply(old)


def test_copy_event_must_be_recorded_after_all_copies() -> None:
    """event は全 copy の後に記録される（呼出し順の検査）。"""
    old = _pool(_counts(BUDGET, seed=19), seed=20)
    new = _pool(_counts(BUDGET, seed=21), seed=22)
    runner, backend, _ = _runner(old)
    runner.apply(new)
    kinds = [event[0] for event in backend.log[-(backend.last_apply_size + 1) :]]
    assert kinds[-1] == "record"
    assert all(kind == "copy" for kind in kinds[:-1])


def test_published_map_matches_plan_after_sequence_of_switches() -> None:
    """切替えを連続しても、publish 済みの表は常に計画（SharedSlotPlan）と一致する。"""
    pools = [_pool(_counts(BUDGET, seed=30 + i), seed=40 + i) for i in range(3)]
    runner, backend, published = _runner(pools[0])
    for pool in pools[1:]:
        runner.apply(pool)
        backend.complete_all()
        runner.ensure_ready()
        assert np.array_equal(published[-1] >= 0, pool)
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    assert np.array_equal(slot_map(SharedSlotPlan.initial(pools[-1], store)) >= 0, pools[-1])

"""E-H18 D2: expert の先読み（次の層の router を今の層の入力に当てて読む）。値を変えないことと、先読みの規則の検査。"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.prefetch import ExpertPrefetcher

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _reader(fail: tuple[int, int] | None = None) -> tuple[Any, list[tuple[int, int]]]:
    calls: list[tuple[int, int]] = []
    lock = threading.Lock()

    def read(layer: int, expert: int) -> Any:
        with lock:
            calls.append((layer, expert))
        if (layer, expert) == fail:
            raise BlockError("BLOCK cannot read (test)")
        return np.array([layer, expert], dtype=np.int64)

    return read, calls


def test_prefetcher_hands_over_once_and_drops_stale_layers() -> None:
    """先読みは 1 回だけ渡す。過ぎた層は捨てる。上限を超える分は出さない。失敗は None（本番の読みに任せる）。"""
    read, calls = _reader(fail=(3, 7))
    with ThreadPoolExecutor(4) as pool:
        pf = ExpertPrefetcher(read, pool, max_inflight=3)
        assert pf.hint([(2, 1), (2, 1), (3, 5), (3, 7), (4, 0)]) == 3  # 重複は 1 回、4 件目は上限で出さない
        assert pf.stats["skipped_full"] == 1
        got = pf.take(2, 1)
        assert got is not None and got.tolist() == [2, 1]
        assert pf.take(2, 1) is None  # 2 回目は無い（本番が普通に読む）
        assert pf.take(3, 7) is None and pf.stats["failed"] == 1
        pf.hint([(1, 9)])
        pf.drop_below(3)
        assert pf.pending() == 1 and pf.take(1, 9) is None  # 層 1 は捨てた、層 3 の 5 は残る
        pf.clear()
        assert pf.pending() == 0
    assert (4, 0) not in calls


def _engine(root: Path, sha: str, prefetch: bool, backend: str = "reference") -> Engine:
    chosen: Any = None
    if backend == "torch":
        from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

        chosen = TorchDeviceBackend("cpu")
    return Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None, expert_prefetch=prefetch),
                                    backend=chosen)


@pytest.mark.parametrize("backend", ["reference", "torch"])
def test_prefetch_keeps_tokens_and_cache_state_identical(tmp_path: Path, backend: str) -> None:
    """先読み on/off で、生成 token・動的 cache の読込み数・LRU の並びが同じ。on では先読みが実際に出て、使われる。"""
    if backend == "torch":
        ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry())
    msgs = [{"role": "user", "content": "先読みの検査の入力です。" * 6}]
    results = []
    for prefetch in (False, True):
        eng = _engine(tmp_path, sha, prefetch, backend)
        out = eng.generate(msgs, sampling=GREEDY, max_tokens=6, stop=(), request_id=f"p{int(prefetch)}")
        resident = eng.dynamic.resident
        results.append((out.generated, resident.loads, resident.order(), getattr(resident, "prefetcher", None)))
    (tok_off, loads_off, order_off, pf_off), (tok_on, loads_on, order_on, pf_on) = results
    assert pf_off is None and pf_on is not None
    assert tok_on == tok_off and loads_on == loads_off and order_on == order_off
    assert pf_on.stats["issued"] > 0, pf_on.stats
    print("prefetch stats", backend, pf_on.stats)
    st = pf_on.stats
    assert st["used"] + st["wasted"] + pf_on.pending() + st["failed"] + st["cancelled"] == st["issued"]


def test_prefetch_hint_picks_absent_experts_above_the_threshold(tmp_path: Path) -> None:
    """候補は各 token の上位 10 のうち、確率が閾値以上で常駐・予備に無いもの（確率の高い順に per_row 個まで）。"""
    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = _engine(tmp_path, sha, True)
    dyn = eng.dynamic
    pf = dyn.resident.prefetcher
    layer = 5
    resident_ids = set(dyn.resident.resident_ids(layer))
    absent = [e for e in range(512) if e not in resident_ids][:6]
    logits = np.full((1, 512), -30.0)
    for rank, e in enumerate(absent):
        logits[0, e] = 5.0 - rank  # 6 個の非常駐を上位に（確率は閾値を超える）
    some_resident = sorted(resident_ids)[:1]
    for e in some_resident:
        logits[0, e] = 10.0  # 常駐は最上位でも対象外
    assert dyn.prefetch_hint(layer, logits, per_row=4) == 4
    assert {k for k in pf._inflight} == {(layer, e) for e in absent[:4]}
    with pytest.raises(BlockError, match="512"):
        dyn.prefetch_hint(layer, np.zeros((1, 10)))


def test_prefetch_needs_a_file_backed_dynamic_cache(byte_tokenizer: ChatTokenizer) -> None:
    """先読みは file から読む動的 cache が条件（toy の合成 expert では BLOCK、黙って無効にしない）。"""
    template = ChatTemplate((Path(__file__).parent / "fixtures/chat/chat_template.jinja").read_text())
    with pytest.raises(BlockError, match="expert_prefetch"):
        Engine.toy(tokenizer=byte_tokenizer, template=template, config=EngineConfig(speculative=None, expert_prefetch=True))


def test_take_does_not_wait_for_a_queued_prefetch_in_a_full_pool() -> None:
    """読みの thread が全部ふさがっている時、列で待つ先読みは take で取り消して None（待ち合いで止まらない）。"""
    gate = threading.Event()

    def blocking_read(layer: int, expert: int) -> Any:
        gate.wait(5)
        return np.array([layer, expert])

    with ThreadPoolExecutor(1) as pool:
        busy = pool.submit(gate.wait, 5)  # 唯一の thread をふさぐ
        pf = ExpertPrefetcher(blocking_read, pool)
        pf.hint([(1, 2)])
        assert pf.take(1, 2) is None and pf.stats["cancelled"] == 1
        gate.set()
        busy.result()

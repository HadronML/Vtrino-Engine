"""pool の RAM 常駐（`routed/resident.py`）の検査。合成 toy 配布物（test_reference_loader の書き出し）を使う。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry
from vtrino_engine.dist.io import read_json
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource, parse_offsets


def _pool(g: Geometry, rng: np.random.Generator, k: int) -> np.ndarray:
    pool = np.zeros((g.layers, g.experts), bool)
    for layer in range(g.layers):
        pool[layer, rng.choice(g.experts, size=k, replace=False)] = True
    return pool


def _resident(root: Path, g: Geometry, slots: int) -> tuple[ResidentPool, ExpertSource]:
    table = parse_offsets(read_json(root / "routed" / "expert-offsets.json"), layers=g.layers, experts=g.experts, tensors_per_expert=9)
    source = ExpertSource(root, table)
    return ResidentPool(source, SharedStore(slots=slots, layers=g.layers, experts=g.experts, min_k=10)), source


def test_switch_loads_only_the_difference_and_bytes_match_source(tmp_path: Path) -> None:
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, source = _resident(tmp_path, g, slots=g.layers * 11)
    rng = np.random.default_rng(0)
    first, second = _pool(g, rng, 10), _pool(g, rng, 11)
    assert resident.switch(first) == int(first.sum())
    expected = int((second & ~first).sum())
    assert resident.switch(second) == expected
    assert resident.loaded == int(first.sum()) + expected
    for layer, expert in zip(*np.nonzero(second), strict=True):
        assert bytes(resident.raw(int(layer), int(expert))) == source.read(int(layer), int(expert))
    # pool 外は None（呼出側が miss として扱う）。
    out = np.argwhere(~second)[0]
    assert resident.raw(int(out[0]), int(out[1])) is None


def test_pool_larger_than_slots_is_blocked(tmp_path: Path) -> None:
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, _ = _resident(tmp_path, g, slots=g.layers * 10)
    with pytest.raises(BlockError):
        resident.switch(_pool(g, np.random.default_rng(1), 11))


def test_executor_on_resident_pool_matches_on_demand_reads(tmp_path: Path) -> None:
    """常駐 pool 経由の forward は、毎回 file から読む経路と同じ logits を返し、pool 外の読みは発生しない。"""
    from vtrino_engine.backends.reference.loader import load_distribution
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.model.executor import Executor
    from vtrino_engine.model.pool import TwoPhasePool

    g = Geometry.toy()
    _, sha = _write_distribution(tmp_path, g)
    rng = np.random.default_rng(2)
    pool = _pool(g, rng, 10)
    allowed = tuple(tuple(int(e) for e in np.flatnonzero(row)) for row in pool)
    outs = []
    for slots in (None, g.layers * 10):
        loaded = load_distribution(tmp_path, manifest_sha256=sha, resident_slots=slots)
        if loaded.resident is not None:
            loaded.resident.switch(pool)
        tp = TwoPhasePool(prefill=allowed, decide_decode=lambda _m, a=allowed: a, layers=g.layers, experts=g.experts)
        ex = Executor(ReferenceBackend(), g, loaded.weights, loaded.experts, tp, loaded.kv_scale, identity="r")
        outs.append(ex.forward((1, 2, 3), phase="prefill", last_only=True).logits)
        if loaded.resident is not None:
            assert loaded.resident.misses == 0
    assert torch.equal(outs[0], outs[1])


def test_engine_from_distribution_keeps_the_p2t_pool_resident(tmp_path: Path) -> None:
    """配布物から作った engine は P2T pool を RAM に常駐させ、pool 外の読み（miss）を起こさない。

    48 層×512 expert（P2T の固定寸法）・幅だけ縮めた toy 配布物。2 turn 目は pool の差分だけを読む。
    """
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=48 * 10 + 960)
    budget = 48 * 10 + 960
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(
        p2t_budget_slots=budget, turn_store_max_records=8, max_total_tokens=8192, max_output_tokens=4, p2t_mode="fixed",
        speculative=None))
    resident = eng.residency
    assert resident is not None and resident.store.slots == budget
    msgs = [{"role": "user", "content": "q"}]
    first = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="d1", seed=1,
                         template_kwargs={"enable_thinking": False})
    assert resident.misses == 0
    after_first = resident.loaded
    assert after_first >= budget  # 最初の pool を全部読み、prefill→decode で差分を読む
    second = eng.generate([{"role": "user", "content": "別"}], sampling=None, max_tokens=3, stop=(), request_id="d2",
                          seed=1, template_kwargs={"enable_thinking": False})
    assert resident.misses == 0
    assert resident.loaded - after_first == second.p2t.loaded_experts
    del first

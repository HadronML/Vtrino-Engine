"""MLX 経路の routed pool は MLX の置き場だけを持つ（RAM の numpy 置き場を作らない＝二重持ちをしない）の検査（第4段）。

- factory 経路（loader）は CPU でも確かめられる。MLX の置き場の実体は Metal が要る。
- reference・torch の既存経路（numpy の `ResidentPool`）は変わらないことも確かめる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import loader as loader_mod
from vtrino_engine.backends.reference.loader import load_distribution
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedStore

# toy（4 層×12 expert・top-10）では slot は層×K（40）以上・層×expert（48）以下。
TOY_SLOTS = 44


def _forbid_ram_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAM の numpy 置き場（`ResidentPool`）を作ろうとしたら失敗させる（factory 経路で二重持ちをしない検査）。"""

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("RAM ResidentPool must not be created on the factory path (double residency)")

    monkeypatch.setattr(loader_mod, "ResidentPool", boom)


def _allowed(g: Geometry, slots: int) -> tuple[tuple[int, ...], ...]:
    """層ごとに先頭の expert を許可し、総数を slots に合わせる（K 下限を満たす）。"""
    per = [slots // g.layers + (1 if layer < slots % g.layers else 0) for layer in range(g.layers)]
    return tuple(tuple(range(n)) for n in per)


def test_factory_path_creates_no_ram_pool_and_reads_experts_through_the_factory(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """factory を渡すと置き場は factory が作る。expert 読みは factory の get_expert から行われ、値は参照と一致する。"""
    g = Geometry.toy()
    _, sha = _write_distribution(tmp_path, g)
    reference = load_distribution(tmp_path, manifest_sha256=sha)  # 検証用の LRU 読み（置き場なし）
    _forbid_ram_pool(monkeypatch)
    made: dict[str, Any] = {}

    class FakePool:
        def __init__(self, store: SharedStore, get_expert: Any) -> None:
            self.store, self.get_expert = store, get_expert
            made["pool"] = self

        def layer(self, layer: int) -> tuple[str, int]:
            return ("view", layer)

    loaded = load_distribution(tmp_path, manifest_sha256=sha, resident_slots=TOY_SLOTS,
                               resident_factory=lambda store, get: FakePool(store, get))
    pool = made["pool"]
    assert isinstance(loaded.resident, FakePool)
    assert pool.store.slots == TOY_SLOTS and pool.store.min_k == g.top_k
    assert loaded.experts[1] == ("view", 1)  # 層の view は factory の置き場が作る（RAM の dict ではない）
    got = pool.get_expert(2, 3)
    want = reference.experts[2][3]
    assert set(got) == set(want)
    for key in want:
        assert torch.equal(got[key].reshape(want[key].shape), want[key]), key


def test_factory_without_resident_slots_is_blocked(tmp_path: Path) -> None:
    """置き場の寸法（P2T budget）無しに factory を渡すのは理由付きで BLOCK（黙って RAM 経路へ落とさない）。"""
    _, sha = _write_distribution(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="resident_slots"):
        load_distribution(tmp_path, manifest_sha256=sha, resident_factory=lambda store, get: None)


def test_numpy_ram_path_is_unchanged_without_factory(tmp_path: Path) -> None:
    """factory を渡さなければ従来どおり RAM の ResidentPool を作る（reference・torch の経路は変えない）。"""
    _, sha = _write_distribution(tmp_path, Geometry.toy())
    loaded = load_distribution(tmp_path, manifest_sha256=sha, resident_slots=TOY_SLOTS)
    assert type(loaded.resident).__name__ == "ResidentPool"
    assert isinstance(loaded.experts[0], loader_mod.RoutedExperts)


mx = pytest.importorskip("mlx.core")

_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")


@metal_only
def test_mlx_engine_holds_only_the_mlx_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MLX の engine: 置き場は MLX の `MLXResidentPool` だけ（numpy の RAM buffer は作らない）。層の view は `ResidentLayer`。"""
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.resident import MLXResidentPool, ResidentLayer
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    g = toy_geometry()  # P2T は 48 層×512 expert 固定（from_distribution の前提）
    sha = _write_distribution(tmp_path, g)[1]
    _forbid_ram_pool(monkeypatch)
    engine = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_mode="fixed", speculative=None), backend=MLXBackend())
    assert isinstance(engine.residency, MLXResidentPool)
    assert not hasattr(engine.residency, "buffer")
    assert all(isinstance(engine.experts[layer], ResidentLayer) for layer in range(g.layers))


@metal_only
def test_mlx_pool_memory_is_the_block_arrays_and_switch_rewrites_only_the_diff(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """置き場の MLX 配列だけが増える: 切替えの後の active memory の増分は作った block の bytes と一致し、差分は書換えだけ。"""
    import mlx.core as mx_

    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.resident import MLXResidentPool

    g = Geometry.toy()
    _, sha = _write_distribution(tmp_path, g)
    _forbid_ram_pool(monkeypatch)
    loaded = load_distribution(tmp_path, manifest_sha256=sha, resident_slots=TOY_SLOTS,
                               resident_factory=lambda store, get: MLXBackend().make_resident_pool(store, get))
    pool = loaded.resident
    assert isinstance(pool, MLXResidentPool)
    before = mx_.get_active_memory()
    pool.pool_loader((), _allowed(g, TOY_SLOTS))
    mx_.eval(*[a for blk in pool.blocks if blk is not None for d in (blk.w, blk.s, blk.g) for a in d.values()])
    grown = mx_.get_active_memory() - before
    block_bytes = sum(a.nbytes for blk in pool.blocks if blk is not None for d in (blk.w, blk.s, blk.g) for a in d.values())
    assert pool.loaded == TOY_SLOTS and 1 <= pool.block_rebuilds <= pool.n_blocks
    assert grown <= block_bytes + 2**20 and grown >= block_bytes - 2**20  # 増えたのは置き場の block だけ（二重持ちなし）
    # 2 回目は差分のみ（同じ許可集合なら書換え 0）
    loaded_before = pool.loaded
    pool.pool_loader((), _allowed(g, TOY_SLOTS))
    assert pool.loaded == loaded_before

"""MLX の動的 cache の置き場（slot の block・LRU・読込み）の検査。

- 寸法・範囲・二重登録・容量超えは BLOCK（黙って直さない）。
- 読込みは空き slot へ置き、満杯なら LRU の先頭を追い出す。使う常駐は保護する（`DynamicResident` の規則）。
- 置き場の値は MLX の block 配列（`MLXResidentPool` と同じ作り直し規則）。1 件の書換えは block 1 個分の作り直し。
- 同じ expert の計算は、置き場の内容が参照（numpy の expert）と一致する（Metal が要る検査は metal_only）。

CPU で確かめられる寸法・規則の検査は Metal 不要。MLX の配列の実体を見る検査は Metal が無ければ skip。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vtrino_engine.errors import BlockError

mx = pytest.importorskip("mlx.core")

_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")


class _FakeExpert:
    """置き場の検査用の expert（寸法の合う nvfp4 の 9 tensor を返す）。値は (層, expert) から決まる（決定的）。

    gate/up/down は全て [O=4, I=16] → data U8 [4, 8]・scale U8 [4, 1]（U32 packing は I/2=8 が 4 の倍数で満たす）。
    """

    def __init__(self, layers: int, experts: int) -> None:
        self.layers, self.experts = layers, experts
        self.reads: list[tuple[int, int]] = []

    def __call__(self, layer: int, expert: int) -> dict[str, Any]:
        self.reads.append((layer, expert))
        rng = np.random.default_rng(1000 * layer + expert)
        out: dict[str, Any] = {}
        for proj in ("gate", "up", "down"):
            out[proj] = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
            out[proj + ".scale"] = rng.integers(0, 256, size=(4, 1), dtype=np.uint8)
            out[proj + ".global"] = np.array([0.5], dtype=np.float32)
        return out


def test_dynamic_store_rejects_bad_dimensions_and_keys() -> None:
    """寸法（容量・層・expert・block）と範囲外の key は BLOCK する（黙って直さない）。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    fake = _FakeExpert(2, 4)
    with pytest.raises(BlockError):
        MLXDynamicStore(capacity=0, layers=2, experts=4, get_expert=fake)
    with pytest.raises(BlockError):
        MLXDynamicStore(capacity=3, layers=2, experts=4, get_expert=fake, block=0)
    store = MLXDynamicStore(capacity=3, layers=2, experts=4, get_expert=fake, block=2)
    with pytest.raises(BlockError):
        store.resident.admit((2, 0))  # 層の範囲外
    with pytest.raises(BlockError):
        store.resident.get(0, 1)  # 常駐でない expert は黙って読まない


def test_dynamic_store_uses_the_resident_lru_rules() -> None:
    """LRU の規則: 空きがあれば読む。満杯なら先頭（最も古い）を追い出す。touch は末尾へ。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    fake = _FakeExpert(2, 4)
    store = MLXDynamicStore(capacity=2, layers=2, experts=4, get_expert=fake, block=2)
    r = store.resident
    r.admit((0, 0))
    r.admit((0, 1))
    r.touch([(0, 0)])  # (0,0) を末尾へ → 次の追い出しは (0,1)
    evicted = r.admit((1, 2))
    assert evicted == (0, 1)
    assert r.contains((0, 0)) and r.contains((1, 2)) and not r.contains((0, 1))
    assert r.evictions == 1


def test_dynamic_store_protects_used_experts_from_eviction_in_the_same_layer() -> None:
    """同じ層で使う常駐は、同じ呼出しの読込みのために追い出さない（候補が無ければ BLOCK）。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    fake = _FakeExpert(2, 4)
    store = MLXDynamicStore(capacity=2, layers=2, experts=4, get_expert=fake, block=2)
    r = store.resident
    r.admit((0, 0))
    r.admit((0, 1))
    with pytest.raises(BlockError):
        r.admit_many([(1, 2), (1, 3)], protect=[(0, 0), (0, 1)])
    assert r.contains((0, 0)) and r.contains((0, 1))  # 途中で何も追い出さない


@metal_only
def test_dynamic_store_values_are_mlx_blocks_and_match_the_source_expert() -> None:
    """Metal 上の動的置き場: 読んだ expert の nvfp4 配列（packed・E4M3 生 byte・global）は元の expert と bit 一致する。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.backends.mlx.resident import expert_arrays
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    model = synthetic_model(Geometry.toy())
    cfg = model.cfg

    def get(layer: int, expert: int) -> dict[str, Any]:
        return model.experts[layer][expert]

    store = MLXDynamicStore(capacity=3, layers=cfg.layers, experts=cfg.experts, get_expert=get, block=2)
    store.resident.admit((1, 5))
    slot = store.resident.slot_of((1, 5))
    want = expert_arrays(model.experts[1][5])
    got = store.slot_arrays(slot)
    for proj in ("gate", "up", "down"):
        assert np.array_equal(np.array(got[proj][0]), np.array(want[proj][0]))
        assert np.array_equal(np.array(got[proj][1]), np.array(want[proj][1]))
    assert store.block_rebuilds >= 1


def test_dynamic_store_batch_reads_place_each_expert_in_its_own_slot() -> None:
    """複数件の読込み（fill・admit_many・reserve_keys は全件を読んでから順に置く、E-H18 D1）でも、各 slot は自分の expert の値。

    2026-12-02 の退行の検査: 置き場が「直前に読んだ 1 件」（side-channel）を書いていた時は、全 slot が最後の expert になった。
    """
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.backends.mlx.resident import expert_arrays
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    model = synthetic_model(Geometry.toy())
    cfg = model.cfg

    def get(layer: int, expert: int) -> dict[str, Any]:
        return model.experts[layer][expert]

    store = MLXDynamicStore(capacity=6, layers=cfg.layers, experts=cfg.experts, get_expert=get, block=2, reserve_slots=4)
    store.resident.fill([(0, 1), (0, 2), (0, 3)])
    store.resident.admit_many([(1, 4), (1, 6)])
    store.resident.begin_reserve(3)
    store.resident.reserve_keys([(2, 7), (2, 8)])
    for key in [(0, 1), (0, 2), (0, 3), (1, 4), (1, 6), (2, 7), (2, 8)]:
        got = store.slot_arrays(store.resident.slot_of(key))
        want = expert_arrays(model.experts[key[0]][key[1]])
        for proj in ("gate", "up", "down"):
            assert np.array_equal(np.array(got[proj][0]), np.array(want[proj][0])), (key, proj)
            assert np.array_equal(np.array(got[proj][1]), np.array(want[proj][1])), (key, proj)


def test_dynamic_store_deferred_rebuild_matches_eager_rebuild() -> None:
    """block の作り直しをまとめても（E-H18）、値のある全 slot の中身が、置くたびに作り直す従来と bit で同じ。作り直しの回数は減る。"""
    import random

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    model = synthetic_model(Geometry.toy())
    cfg = model.cfg

    def get(layer: int, expert: int) -> dict[str, Any]:
        return model.experts[layer][expert]

    def make() -> MLXDynamicStore:
        return MLXDynamicStore(capacity=12, layers=cfg.layers, experts=cfg.experts, get_expert=get, block=4, reserve_slots=6)

    eager, lazy = make(), make()
    real_place = eager._place

    def place_now(slot: int, layer: int, expert: int) -> None:
        real_place(slot, layer, expert)
        eager.flush()  # 置くたびに作り直す（従来の挙動）

    eager.resident._place = place_now
    rng = random.Random(5)
    for store in (eager, lazy):
        store.resident.fill([(0, e) for e in range(8)])
    for step in range(30):
        layer = 1 + step % 3
        present = [k for k in lazy.resident.order() if k[0] == layer]
        new = [(layer, e) for e in rng.sample(range(cfg.experts), 3) if not lazy.resident.present((layer, e))]
        if step % 2 == 0:
            for store in (eager, lazy):
                store.resident.admit_many(new, protect=present[:2])
        else:
            for store in (eager, lazy):
                store.resident.begin_reserve(6)
                store.resident.reserve_keys(new)
                for key in new[:1]:
                    store.resident.install_reserved(key, at_head=False)
                store.resident.end_reserve()
        assert eager.resident.order() == lazy.resident.order()
        # 計算が読むのは値のある slot の行だけ（使われていない行は、従来は古い値・まとめた後は 0 で、どちらも読まれない）
        for slot in range(eager.physical_slots):
            assert eager.resident.has_value(slot) == lazy.resident.has_value(slot)
            if eager.resident.has_value(slot):
                x, y = eager.slot_arrays(slot), lazy.slot_arrays(slot)
                for proj in ("gate", "up", "down"):
                    for k in range(3):
                        assert np.array_equal(np.array(x[proj][k]), np.array(y[proj][k])), (step, slot, proj, k)
    assert lazy.block_rebuilds < eager.block_rebuilds


def test_dynamic_store_releases_slot_values_once_they_are_in_a_block() -> None:
    """E-H19（M6 32GB の実配布で swap 8GB）: block を作った後は slot ごとの値（MLX 配列）を手放し、unified memory に
    二重に持たない。block の中身（計算に使う値）は変わらない。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.routed.dynamic import DynamicResident

    fake = _FakeExpert(2, 4)
    store = MLXDynamicStore(capacity=4, layers=2, experts=4, get_expert=fake, block=2)
    r = store.resident
    for key in ((0, 0), (0, 1), (1, 2)):
        r.admit(key)
    before = {slot: {p: np.array(a) for p, (a, _s, _g) in r.slot_value(slot).items()} for slot in range(3)}
    store.flush()
    assert all(r._values[slot] is DynamicResident.SETTLED for slot in range(3))
    assert all(r.has_value(slot) for slot in range(3))
    with pytest.raises(BlockError, match="settled"):
        r.slot_value(0)
    for slot, arrays in before.items():
        got = store.slot_arrays(slot)
        for proj, a in arrays.items():
            assert np.array_equal(np.array(got[proj][0]), a.reshape(np.array(got[proj][0]).shape))
    r.admit((1, 3))  # 新しい値は block を作り直す時に使われ、その後また手放す
    store.flush()
    assert r._values[3] is DynamicResident.SETTLED


def test_dynamic_store_pool_loader_streams_in_batches_and_frees_empty_blocks() -> None:
    """M6 32GB 対策: pool_loader は大量読込をバッチ単位で block 反映＋手放し、全件同時保持スパイクを起こさず、空 block を解放する。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.routed.dynamic import DynamicResident

    fake = _FakeExpert(2, 64)
    store = MLXDynamicStore(capacity=48, layers=2, experts=64, get_expert=fake, block=4)
    # テスト用にバッチサイズを小さくして複数バッチ経由を強制確認する
    store.resident._bulk_batch_size = 8
    max_unsettled = 0
    orig_read = store._read

    def spy_read(layer: int, expert: int) -> Any:
        nonlocal max_unsettled
        unsettled = sum(
            1 for s in range(store.physical_slots)
            if store.resident.has_value(s) and store.resident._values[s] is not DynamicResident.SETTLED
        )
        max_unsettled = max(max_unsettled, unsettled)
        return orig_read(layer, expert)

    store.resident._loader = spy_read
    # 初期 fill（40 件）
    store.resident.fill([(0, e) for e in range(20)] + [(1, e) for e in range(20)])
    assert max_unsettled == 0  # バッチ境界で毎回 settle 済み
    assert all(store.resident._values[s] is DynamicResident.SETTLED for s in range(40))

    # 全入れ替え（40 件 -> 別の 40 件）: 追い出し後にバッチ単位で読み込み、ピーク未確定数は常に 0（バッチ境界で都度 settle）
    max_unsettled = 0
    loaded = store.resident.pool_loader(None, (tuple(range(20, 40)), tuple(range(20, 40))))
    assert loaded == 40
    assert max_unsettled == 0
    assert all(store.resident._values[s] is DynamicResident.SETTLED for s in range(40))
    for layer in (0, 1):
        for e in range(20, 40):
            got = store.slot_arrays(store.resident.slot_of((layer, e)))
            assert got["gate"][0].shape == (4, 2)

    # 縮小（restore で 40 件 -> 4 件）: 追い出しで空になった block は None になって Metal メモリを解放する
    store.resident.restore(((0, 20), (0, 21), (1, 20), (1, 21)))
    non_empty_blocks = sum(1 for blk in store._blocks if blk is not None)
    assert non_empty_blocks <= 2


def test_dynamic_store_block1_zero_copy_parallel_and_prefetch() -> None:
    """block=1 ゼロコピー更新 + 並列読込 + 先読み（enable_prefetch）が単一スレッド読込と bit 一致する。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    fake = _FakeExpert(2, 32)
    store = MLXDynamicStore(capacity=16, layers=2, experts=32, get_expert=fake, block=1, read_workers=4)
    prefetcher = store.resident.enable_prefetch(max_inflight=16)  # type: ignore[attr-defined]
    prefetcher.hint([(0, 0), (0, 1), (0, 2), (1, 3)])
    store.resident.fill([(0, e) for e in range(8)] + [(1, e) for e in range(8)])
    assert prefetcher.stats["used"] >= 1
    for layer in (0, 1):
        for e in range(8):
            got = store.slot_arrays(store.resident.slot_of((layer, e)))
            want = fake(layer, e)
            assert np.array_equal(np.array(got["gate"][0]), np.ascontiguousarray(want["gate"]).view(np.uint32))
            assert np.array_equal(np.array(got["gate"][1]), want["gate.scale"])


@metal_only
def test_mlx_spec_state_capture_gdn_and_qsa_truncate_match_prefix() -> None:
    """MLX の `gdn_rows_capture`・`qsa_truncate`・`capture_state`/`install_state` が部分採用の prefix 実行と一致する。"""
    from dataclasses import replace

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.backend import MLXBackend

    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    rng = np.random.default_rng(42)
    kh, kd, vh, vd, h = cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim, cfg.hidden
    ch = 2 * kh * kd + vh * vd

    def bf(*shape: int, sc: float = 0.05) -> Any:
        return mx.array((rng.standard_normal(shape) * sc).astype(np.float32)).astype(mx.bfloat16)

    # 1. GDN rows capture（gdn_kernel on / off 両方）が 1 行ずつの gdn 状態遷移と一致する
    w_gdn = {
        "layers.0.linear_attn.in_proj_qkv.weight": bf(ch, h),
        "layers.0.linear_attn.in_proj_z.weight": bf(vh * vd, h),
        "layers.0.linear_attn.in_proj_a.weight": bf(vh, h),
        "layers.0.linear_attn.in_proj_b.weight": bf(vh, h),
        "layers.0.linear_attn.out_proj.weight": bf(h, vh * vd),
        "layers.0.linear_attn.conv1d.weight": bf(ch, 4, sc=0.3),
        "layers.0.linear_attn.A_log": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)),
        "layers.0.linear_attn.dt_bias": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)),
        "layers.0.linear_attn.norm.weight": bf(vd, sc=0.2),
    }
    x4 = bf(4, h, sc=0.3)
    for use_k in (False, True):
        b = MLXBackend(gdn_kernel=use_k)
        st_cap = b.new_state(cfg, "cap")
        out_cap, states = b.gdn_rows_capture(x4, w_gdn, st_cap, 0, cfg)
        assert len(states) == 4
        # k=2 に切り戻した状態が、先頭 2 行だけ 1 行ずつ回した状態と一致する
        st_ref = b.new_state(cfg, "ref")
        y_ref = [b.gdn(x4[t:t + 1], w_gdn, st_ref, 0, cfg) for t in range(2)]
        b.install_state(st_cap, states[1])
        assert np.allclose(np.array(out_cap[:2].astype(mx.float32)),
                           np.array(mx.concatenate(y_ref, axis=0).astype(mx.float32)), rtol=2e-2, atol=2e-2)
        assert np.allclose(np.array(st_cap.data["gdn.0.S"]), np.array(st_ref.data["gdn.0.S"]), rtol=1e-3, atol=1e-4)
        assert np.allclose(np.array(st_cap.data["gdn.0.ctx"].astype(mx.float32)),
                           np.array(st_ref.data["gdn.0.ctx"].astype(mx.float32)), rtol=2e-2, atol=2e-2)

    # 2. QSA truncate が全剰余 (length % 4 == 0, 1, 2, 3) で groups・tail・tail_pos・KV を厳密復元する
    b = MLXBackend()
    ih, idim = cfg.index_heads, cfg.index_dim
    w_qsa = {
        "layers.3.self_attn.indexer.index_qk_proj.weight": bf((ih + 1) * idim, h),
        "layers.3.self_attn.indexer.q_layernorm.weight": bf(idim, sc=0.2),
        "layers.3.self_attn.indexer.k_layernorm.weight": bf(idim, sc=0.2),
    }
    x_pre = bf(6, h, sc=0.3)
    k_pre = bf(6, cfg.kv_heads, cfg.head_dim, sc=0.3)
    v_pre = bf(6, cfg.kv_heads, cfg.head_dim, sc=0.3)
    x_blk = bf(4, h, sc=0.3)
    k_blk = bf(4, cfg.kv_heads, cfg.head_dim, sc=0.3)
    v_blk = bf(4, cfg.kv_heads, cfg.head_dim, sc=0.3)
    for keep_k in (1, 2, 3):  # new length = 7 (rem=3), 8 (rem=0), 9 (rem=1)
        st = b.new_state(cfg, f"q{keep_k}")
        b.kv_append(st, 3, k_pre, v_pre, k_scale=0.5)
        b.qsa_index(x_pre, w_qsa, st, 3, tuple(range(6)), cfg)
        b.kv_append(st, 3, k_blk, v_blk, k_scale=0.5)
        b.qsa_index(x_blk, w_qsa, st, 3, tuple(range(6, 10)), cfg)
        b.qsa_truncate(st, 3, 6 + keep_k)

        st_ref = b.new_state(cfg, f"r{keep_k}")
        b.kv_append(st_ref, 3, k_pre, v_pre, k_scale=0.5)
        b.qsa_index(x_pre, w_qsa, st_ref, 3, tuple(range(6)), cfg)
        b.kv_append(st_ref, 3, k_blk[:keep_k], v_blk[:keep_k], k_scale=0.5)
        b.qsa_index(x_blk[:keep_k], w_qsa, st_ref, 3, tuple(range(6, 6 + keep_k)), cfg)

        idx_got: Any = st.data["idx.3"]
        idx_ref: Any = st_ref.data["idx.3"]
        assert set(idx_got) == {"groups", "tail", "tail_pos"}
        assert idx_got["tail_pos"] == idx_ref["tail_pos"]
        assert np.allclose(np.array(idx_got["groups"].astype(mx.float32)),
                           np.array(idx_ref["groups"].astype(mx.float32)), rtol=2e-2, atol=2e-2)
        assert np.allclose(np.array(idx_got["tail"].astype(mx.float32)),
                           np.array(idx_ref["tail"].astype(mx.float32)), rtol=2e-2, atol=2e-2)
        # conversation layout 検査も通ること（st.data に余計な key を増やさない）
        assert idx_got["groups"].shape == ((6 + keep_k) // 4, idim)
        assert idx_got["tail"].shape == ((6 + keep_k) % 4, idim)


@metal_only
def test_mlx_nvfp4_routed_kernel_matches_gather_qmm_at_real_size() -> None:
    """実寸（hidden=2560, inter=640）で `routed_kernel=True` が `gather_qmm` と丸め誤差内で一致する。"""
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    h, inter = 2560, 640
    rng = np.random.default_rng(19)
    exps = []
    for _ in range(16):
        exps.append({
            "gate": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
            "gate.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
            "gate.global": np.array([1.0], dtype=np.float32),
            "up": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
            "up.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
            "up.global": np.array([1.0], dtype=np.float32),
            "down": rng.integers(0, 256, (h, inter // 2), dtype=np.uint8),
            "down.scale": rng.integers(0x30, 0x38, (h, inter // 16), dtype=np.uint8),
            "down.global": np.array([1.0], dtype=np.float32),
        })
    store = MLXDynamicStore(capacity=16, layers=48, experts=512, get_expert=lambda _l, e: exps[e], block=1, read_workers=1)
    store.resident.fill([(0, e) for e in range(16)])
    ref_b = MLXBackend(dynamic_block=1, routed_kernel=False)
    fast_b = MLXBackend(dynamic_block=1, routed_kernel=True)
    emap = {e: e for e in range(512)}
    for n in (1, 4):
        x = mx.array((rng.standard_normal((n, h)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
        ids = np.stack([rng.choice(16, 10, replace=False) for _ in range(n)]).astype(np.int64)
        rw = np.full((n, 10), 0.1, dtype=np.float32)
        o_ref = ref_b.routed_moe(x, Route(ids=ids, weights=rw), store.layer(0), emap)
        o_fast = fast_b.routed_moe(x, Route(ids=ids, weights=rw), store.layer(0), emap)
        mx.eval(o_ref, o_fast)
        a, b_arr = np.array(o_ref.astype(mx.float32)), np.array(o_fast.astype(mx.float32))
        rel_l2 = float(np.linalg.norm(a - b_arr) / max(float(np.linalg.norm(a)), 1e-6))
        assert rel_l2 < 5e-3, (n, rel_l2)
    assert fast_b.route_counts["nvfp4_routed_kernel"] > 0
    assert fast_b.route_counts.get("nvfp4_routed_kernel_x5", 0) > 0
    # 5 本並列 x5・可変 m batch カーネルは 1 本ずつ実行した結果と bit 完全一致すること
    from vtrino_engine.backends.mlx.nvfp4_moe_kernel import (
        expert_ffn_weighted,
        expert_ffn_weighted_batch,
        expert_ffn_weighted_x5,
    )

    x4 = mx.array((rng.standard_normal((4, h)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    tidx5 = mx.array(np.array([0, 1, 2, 3, 0], dtype=np.uint32))
    rw5 = mx.array(np.array([0.1, 0.2, 0.3, 0.15, 0.25], dtype=np.float32))
    blks5 = (store.blocks[0], store.blocks[1], store.blocks[2], store.blocks[3], store.blocks[4])
    got5 = expert_ffn_weighted_x5(x4, tidx5, rw5, blks5)
    ref5 = mx.concatenate([expert_ffn_weighted(x4, tidx5[i:i + 1], rw5[i:i + 1], blks5[i]) for i in range(5)], axis=0)
    mx.eval(got5, ref5)
    assert np.array_equal(np.array(got5), np.array(ref5))

    tidx_v = mx.array(np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint32))
    rw_v = mx.array(np.full((8,), 0.125, dtype=np.float32))
    offs_v = mx.array(np.array([0, 2, 4, 7, 8], dtype=np.uint32))
    got_v = expert_ffn_weighted_batch(x4, tidx_v, rw_v, offs_v, list(blks5[:4]), max_m=3)
    ref_v = mx.concatenate([
        expert_ffn_weighted(x4, tidx_v[0:2], rw_v[0:2], blks5[0]),
        expert_ffn_weighted(x4, tidx_v[2:4], rw_v[2:4], blks5[1]),
        expert_ffn_weighted(x4, tidx_v[4:7], rw_v[4:7], blks5[2]),
        expert_ffn_weighted(x4, tidx_v[7:8], rw_v[7:8], blks5[3]),
    ], axis=0)
    mx.eval(got_v, ref_v)
    assert np.array_equal(np.array(got_v), np.array(ref_v))
    assert fast_b.route_counts.get("nvfp4_routed_kernel_var", 0) > 0


@metal_only
def test_mlx_qsa_index_attention_zero_sync_matches_fallback() -> None:
    """qsa_index の GPU 組立と qsa_attention の同期なし経路が外部 selection 経路と bit 一致し、不正入力は ValueError。"""
    from dataclasses import replace

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.backend import MLXBackend

    cfg = replace(
        Geometry(), layers=4, hidden=64, experts=16,
        query_heads=4, kv_heads=2, head_dim=32, rotary_dim=16, key_heads=2, key_dim=32, value_heads=4, value_dim=32,
        index_heads=2, index_dim=32, block_budget=4, vocab=128, eos=127,
    )
    rng = np.random.default_rng(23)
    b = MLXBackend()
    st = b.new_state(cfg, "qsa-sync")
    p = "layers.3.self_attn."
    pi = p + "indexer."

    def bf(*shape: int) -> Any:
        return mx.array((rng.standard_normal(shape) * 0.2).astype(np.float32)).astype(mx.bfloat16)

    w = {
        p + "q_proj.weight": bf(cfg.query_heads * 2 * cfg.head_dim, cfg.hidden),
        p + "k_proj.weight": bf(cfg.kv_heads * cfg.head_dim, cfg.hidden),
        p + "v_proj.weight": bf(cfg.kv_heads * cfg.head_dim, cfg.hidden),
        p + "q_norm.weight": bf(cfg.head_dim),
        p + "k_norm.weight": bf(cfg.head_dim),
        pi + "index_qk_proj.weight": bf((cfg.index_heads + 1) * cfg.index_dim, cfg.hidden),
        pi + "q_layernorm.weight": bf(cfg.index_dim),
        pi + "k_layernorm.weight": bf(cfg.index_dim),
    }
    x_pre = bf(24, cfg.hidden)
    q_p, k_p, v_p, g_p = b.qsa_project(x_pre, w, 3, tuple(range(24)), cfg)
    b.kv_append(st, 3, k_p, v_p, k_scale=0.5)
    sel_p = b.qsa_index(x_pre, w, st, 3, tuple(range(24)), cfg)
    out_p_fast = b.qsa_attention(q_p, g_p, sel_p, st, 3, tuple(range(24)), cfg)
    out_p_slow = b.qsa_attention(q_p, g_p, np.array(sel_p), st, 3, tuple(range(24)), cfg)
    assert np.array_equal(np.array(out_p_fast.astype(mx.float32)), np.array(out_p_slow.astype(mx.float32)))

    x_blk = bf(4, cfg.hidden)
    pos = tuple(range(24, 28))
    q_b, k_b, v_b, g_b = b.qsa_project(x_blk, w, 3, pos, cfg)
    b.kv_append(st, 3, k_b, v_b, k_scale=0.5)
    sel_b = b.qsa_index(x_blk, w, st, 3, pos, cfg)
    out_fast = b.qsa_attention(q_b, g_b, sel_b, st, 3, pos, cfg)
    out_slow = b.qsa_attention(q_b, g_b, np.array(sel_b), st, 3, pos, cfg)
    assert np.array_equal(np.array(out_fast.astype(mx.float32)), np.array(out_slow.astype(mx.float32)))

    # 改ざんコピー（未来トークン参照）は従来どおり ValueError
    bad = np.array(sel_b, copy=True)
    bad[0, 0] = 999
    with pytest.raises(ValueError, match="invalid selection"):
        b.qsa_attention(q_b, g_b, bad, st, 3, pos, cfg)


@metal_only
def test_mlx_cross_thread_place_weights_and_packed_drafter() -> None:
    """メインスレッドで構築した MLXBackend.place_weights・MLXPackedWeights を別スレッドから評価しても stream 違反にならない。"""
    import threading

    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.drafter import MLXPackedWeights
    from vtrino_engine.backends.mlx.nvfp4_moe_kernel import nvfp4_linear_f32
    from vtrino_engine.backends.mlx.quant import nvfp4_encode

    rng = np.random.default_rng(31)
    # 1. place_weights(release_source=False) の FP8 / BF16 配列
    b = MLXBackend()
    raw_weights = {
        "layers.0.linear_attn.out_proj.weight": rng.integers(0, 120, (16, 16), dtype=np.uint8),
        "layers.0.linear_attn.out_proj.weight.scale": np.ones((1, 1), dtype=np.float32),
        "norm.weight": rng.standard_normal(16).astype(np.float32),
    }
    placed, _ = b.place_weights(raw_weights, release_source=False)

    # 2. MLXPackedWeights（NVFP4 遅延 view を含んでいた箇所）
    wf = mx.array((rng.standard_normal((16, 32)) * 0.2).astype(np.float32))
    g = mx.array([1.0], dtype=mx.float32)
    data_u8, scale_u8 = nvfp4_encode(wf, g)
    mx.eval(data_u8, scale_u8)
    packed = MLXPackedWeights(
        nvfp4={"w_nv": (data_u8, scale_u8, g)},
        bf16_raw={"w_bf": mx.array((rng.standard_normal((16, 32)) * 0.2).astype(np.float32)).astype(mx.bfloat16)},
        dense={"w_dense": mx.array((rng.standard_normal((16, 32)) * 0.2).astype(np.float32))},
    )

    err: list[BaseException] = []

    def worker() -> None:
        try:
            x = mx.array((rng.standard_normal((2, 32)) * 0.2).astype(np.float32))
            nv = packed.nvfp4_packed("w_nv")
            assert nv is not None
            y1 = nvfp4_linear_f32(x, nv[0], nv[1], nv[2])
            y2 = mx.matmul(x, packed["w_bf"].T)
            y3 = mx.matmul(x, packed["w_dense"].T)
            n = placed["norm.weight"]
            mx.eval(y1, y2, y3, n)
        except Exception as exc:  # noqa: BLE001
            err.append(exc)

    th = threading.Thread(target=worker)
    th.start()
    th.join(timeout=15)
    assert not err, err[0]


@metal_only
def test_mlx_serve_two_sequential_http_requests(tmp_path: Any) -> None:
    """メインスレッドで構築した MLX Engine（投機+高速経路）を make_server の専用生成スレッドで 2 連続 HTTP 処理しても stream 違反にならない。"""
    import http.client
    import json
    import threading

    from tests.dflash2_dist_support import write_distribution_with_drafter
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.dist.io import file_pin
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
    from vtrino_engine.server.app import ServerConfig, make_server

    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=5500)
    sha = file_pin(tmp_path / "vtrino-manifest.json")["sha256"]
    cfg = EngineConfig(p2t_budget_slots=5500, speculative="auto", max_verify_block=4, spec_state_capture=True)
    eng = Engine.from_distribution(
        tmp_path, manifest_sha256=sha, config=cfg,
        backend=MLXBackend(dynamic_block=1, gdn_kernel=True, routed_kernel=True),
    )
    server = make_server(eng, ServerConfig(host="127.0.0.1", port=0, max_queue=2, request_timeout=60.0))
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    host, port = server.server_address[:2]
    addr = f"{host}:{port}"
    try:
        for i in range(2):
            conn = http.client.HTTPConnection(addr, timeout=60)
            body = json.dumps({
                "model": "Vtrino-V1-Flash",
                "messages": [{"role": "user", "content": f"hi {i}"}],
                "max_tokens": 4,
                "temperature": 0.0,
            }).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read().decode("utf-8")
            conn.close()
            assert res.status == 200, (i, res.status, raw)
            data = json.loads(raw)
            assert data["choices"][0]["message"]["role"] == "assistant"
    finally:
        server.shutdown()
        server.server_close()


@metal_only
def test_mlx_routed_moe_prefill_hybrid_matches_gather_qmm() -> None:
    """prefill（n > MAX_TOKENS, block=1）のハイブリッド routed_moe（m=1 x5 / 2<=m<=4 var_batch / m>4 deq+matmul）が参照経路と一致する。"""
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicLayer, MLXDynamicStore

    rng = np.random.default_rng(77)
    h, inter, n_exp, n_tok = 64, 32, 32, 20
    exps = [{
        "gate": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "gate.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "gate.global": np.array([0.4], dtype=np.float32),
        "up": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "up.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "up.global": np.array([0.4], dtype=np.float32),
        "down": rng.integers(0, 256, (h, inter // 2), dtype=np.uint8),
        "down.scale": rng.integers(0x30, 0x38, (h, inter // 16), dtype=np.uint8),
        "down.global": np.array([0.4], dtype=np.float32),
    } for _ in range(n_exp)]
    store = MLXDynamicStore(capacity=n_exp, layers=4, experts=n_exp, get_expert=lambda _l, e: exps[e], block=1, read_workers=1)
    store.resident.fill([(0, e) for e in range(n_exp)])
    layer_view = MLXDynamicLayer(store, 0)
    emap = {i: i for i in range(n_exp)}

    # m=1（x5 経路）, 2<=m<=4（var_batch 経路）, m>4（deq+matmul 経路）の 3 系統をすべて踏む割当を作る
    a = mx.array((rng.standard_normal((n_tok, h)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    eids_np = np.zeros((n_tok, 10), dtype=np.int64)
    for t in range(n_tok):
        # 0..6 は人気（m=20）、7..20 と 27..31 は中人気（m=2..3）、21..26 は t=0..5 のみ出現（m=1 を 6 件）
        rare = 21 + t if t < 6 else 27 + (t % 5)
        eids_np[t] = [0, 1, 2, 3, 4, 5, 6, 7 + (t % 7), 14 + (t % 7), rare]
    rw_np = rng.uniform(0.05, 0.2, (n_tok, 10)).astype(np.float32)
    mx.eval(a)

    b_fast = MLXBackend(dynamic_block=1, routed_kernel=True)
    b_ref = MLXBackend(dynamic_block=1, routed_kernel=False)
    y_fast = b_fast._routed_moe_resident(a, eids_np, rw_np, layer_view, emap)
    y_ref = b_ref._routed_moe_resident(a, eids_np, rw_np, layer_view, emap)
    mx.eval(y_fast, y_ref)

    yf = np.array(y_fast.astype(mx.float32))
    yr = np.array(y_ref.astype(mx.float32))
    assert np.isfinite(yf).all()
    rel = float(np.linalg.norm(yf - yr) / max(np.linalg.norm(yr), 1e-8))
    assert rel < 5e-3, f"rel_l2={rel}"
    assert b_fast.route_counts.get("nvfp4_routed_kernel_x5", 0) >= 1
    assert b_fast.route_counts.get("nvfp4_routed_kernel_var", 0) >= 1
    assert b_fast.route_counts.get("nvfp4_routed_deq_mm", 0) >= 4
    assert b_fast.route_counts.get("nvfp4_routed_kernel_blob", 0) >= 2


@metal_only
def test_mlx_block1_one_blob_zero_copy_views_and_blob24_kernels() -> None:
    """block=1 の 1-blob-per-expert 格納はゼロコピー view で追加確保 0、24 本並列 m=1 / 可変 m(<=12) が bit・精度一致する。"""
    import threading

    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicLayer, MLXDynamicStore
    from vtrino_engine.backends.mlx.nvfp4_moe_kernel import (
        BLOB_MULTI_EXP,
        MAX_TOKENS,
        expert_ffn_weighted_blob_batch,
        expert_ffn_weighted_blob_m1,
    )

    h, inter, n_exp = 2560, 640, BLOB_MULTI_EXP + 2
    rng = np.random.default_rng(103)
    exps = [{
        "gate": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "gate.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "gate.global": np.array([0.5], dtype=np.float32),
        "up": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "up.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "up.global": np.array([0.5], dtype=np.float32),
        "down": rng.integers(0, 256, (h, inter // 2), dtype=np.uint8),
        "down.scale": rng.integers(0x30, 0x38, (h, inter // 16), dtype=np.uint8),
        "down.global": np.array([0.5], dtype=np.float32),
    } for _ in range(n_exp)]

    store = MLXDynamicStore(capacity=n_exp, layers=4, experts=n_exp, get_expert=lambda _l, e: exps[e], block=1, read_workers=4)
    store.resident.fill([(0, e) for e in range(n_exp)])
    blks = [store.blocks[i] for i in range(n_exp)]
    assert all(b is not None and b.blob is not None and b.blob_layout is not None for b in blks)

    # ゼロコピー view の遅延生成で Metal active memory が増えないこと & 別スレッドから安全に評価できること
    mx.synchronize()
    m_before = mx.get_active_memory()
    _ = blks[0].w["gate"]  # type: ignore[union-attr]
    _ = blks[0].s["down"]  # type: ignore[union-attr]
    _ = blks[0].g["up"]  # type: ignore[union-attr]
    mx.synchronize()
    m_after = mx.get_active_memory()
    assert m_after == m_before

    err: list[BaseException] = []

    def _worker() -> None:
        try:
            b1 = blks[1]
            assert b1 is not None
            v = mx.dequantize(b1.w["gate"][0], b1.s["gate"][0], None, group_size=16, bits=4,
                              mode="nvfp4", global_scale=b1.g["gate"][0], dtype=mx.bfloat16)
            mx.eval(v)
        except Exception as exc:  # noqa: BLE001
            err.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    th.join(timeout=15)
    assert not err, err[0]

    # 24 本同時 m=1 カーネルと可変 m カーネル（max_m=1）が bit 完全一致すること
    x = mx.array((rng.standard_normal((MAX_TOKENS, h)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    tidx24 = mx.array(np.arange(BLOB_MULTI_EXP, dtype=np.uint32) % MAX_TOKENS)
    rw24 = mx.array(rng.uniform(0.05, 0.2, (BLOB_MULTI_EXP,)).astype(np.float32))
    offs24 = mx.array(np.arange(BLOB_MULTI_EXP + 1, dtype=np.uint32))
    mx.eval(x, tidx24, rw24, offs24)
    y_m1 = expert_ffn_weighted_blob_m1(x, tidx24, rw24, blks[:BLOB_MULTI_EXP])
    y_v1 = expert_ffn_weighted_blob_batch(x, tidx24, rw24, offs24, blks[:BLOB_MULTI_EXP], max_m=1)
    mx.eval(y_m1, y_v1)
    assert np.array_equal(np.array(y_m1), np.array(y_v1))

    # m=5..12（旧実装で deq+matmul へ落ちていた prefill 帯）が blob_var で参照経路と一致すること
    n_tok = 16
    a = mx.array((rng.standard_normal((n_tok, h)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    eids = np.zeros((n_tok, 10), dtype=np.int64)
    for t in range(n_tok):
        # 0..3 は m=16（>12 で deq+matmul）、4..15 は m=8（5..12 帯で blob_var）、16..25 は m=2..4（blob_var）
        eids[t] = [0, 1, 2, 3, 4 + (t % 2) * 6, 5 + (t % 2) * 6, 6 + (t % 2) * 6,
                   7 + (t % 2) * 6, 8 + (t % 2) * 6, 16 + (t % 10)]
    rw_np = rng.uniform(0.05, 0.2, (n_tok, 10)).astype(np.float32)
    mx.eval(a)
    b_fast = MLXBackend(dynamic_block=1, routed_kernel=True)
    b_ref = MLXBackend(dynamic_block=1, routed_kernel=False)
    y_fast = b_fast._routed_moe_resident(a, eids, rw_np, MLXDynamicLayer(store, 0), {i: i for i in range(n_exp)})
    y_ref = b_ref._routed_moe_resident(a, eids, rw_np, MLXDynamicLayer(store, 0), {i: i for i in range(n_exp)})
    mx.eval(y_fast, y_ref)
    yf, yr = np.array(y_fast.astype(mx.float32)), np.array(y_ref.astype(mx.float32))
    rel = float(np.linalg.norm(yf - yr) / max(float(np.linalg.norm(yr)), 1e-8))
    assert rel < 5e-3, f"rel_l2={rel}"
    assert b_fast.route_counts.get("nvfp4_routed_deq_mm", 0) == 4  # 0..3 (m=16) のみ deq+matmul
    assert b_fast.route_counts.get("nvfp4_routed_kernel_blob", 0) >= 1


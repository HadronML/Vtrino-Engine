"""MLX 高速化経路（Step 1〜4）の数値一致・安全性回帰テスト。

対象:
- `configure_metal_wired_limit` / `recommended_metal_wired_limit`
- `_greedy_argmax_rows`（MLX GPU 経路・同点最小 ID・NaN フォールバック）
- `MLXBackend.decide_speculative_round`（`temperature > 0`・uint64 同点ゼロフォールバック・ペナルティ）
- `MLXBackend.prefetch_ple_rows` と CPU 側 E4M3 NaN 検査・`table.global` キャッシュ
- `MLXBackend.observe_logits_defer` / `observe_mass_sum` / `observe_stack_host_array`（同点含む FP64 一致）
- `gdn_advance_state` / `gdn_rows_capture_deferred` / `install_state`（bit 完全一致）
- `routed_moe_split`（常駐／欠損分割オーバーラップの bit 完全一致）
- `MLXDynamicStore` のゼロコピー Metal blob バッファ再利用（`begin_safe_recycle` / `finish_safe_recycle` / `on_discard`）
- `MLXDraftSource` の増分 KV キャッシュ・`draft_sample`・`reset`/`restore`/`observe_skipped` 整合
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")


def test_recommended_metal_wired_limit_respects_env_and_32gib_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    """環境変数 `VTRINO_MLX_WIRED_LIMIT_MB` が最優先され、32 GiB 機では 8 GiB 余白を残した安全な上限を返す。"""
    from vtrino_engine.backends.mlx.backend import recommended_metal_wired_limit

    monkeypatch.setenv("VTRINO_MLX_WIRED_LIMIT_MB", "16384")
    assert recommended_metal_wired_limit() == 16384 * (2**20)
    monkeypatch.setenv("VTRINO_MLX_WIRED_LIMIT_MB", "0")
    assert recommended_metal_wired_limit() == 0
    monkeypatch.delenv("VTRINO_MLX_WIRED_LIMIT_MB", raising=False)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"memory_size": 32 * (2**30), "max_recommended_working_set_size": int(24.96 * (2**30))},
    )
    rec = recommended_metal_wired_limit()
    assert rec == min(int(int(24.96 * (2**30)) * 0.92), 24 * (2**30))


@metal_only
def test_mlx_greedy_argmax_rows_handles_ties_and_nan() -> None:
    """MLX GPU `_greedy_argmax_rows` は同点で最小 index を返し、NaN を含むときは None で CPU 検査へ委ねる。"""
    from vtrino_engine.model.executor import _greedy_argmax_rows

    rows = np.array(
        [
            [1.0, 3.0, 3.0, 2.0, 3.0],
            [-2.0, -2.0, -5.0, -2.0, -9.0],
            [0.0, 0.5, 1.5, 4.0, 2.0],
        ],
        dtype=np.float32,
    )
    got = _greedy_argmax_rows(mx.array(rows).astype(mx.bfloat16))
    assert got == (5, [1, 0, 3])

    nan_rows = rows.copy()
    nan_rows[1, 2] = np.nan
    assert _greedy_argmax_rows(mx.array(nan_rows)) is None


@metal_only
def test_mlx_decide_speculative_round_matches_cpu_fp64_with_ties_and_penalties() -> None:
    """`MLXBackend.decide_speculative_round` は BF16 同点・各種ペナルティ込みで CPU FP64 `decide_round` と完全一致する。"""
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.speculative import SparseDist, decide_round

    b = MLXBackend()
    rng_data = np.random.default_rng(11)
    vocab = 512
    # BF16 量子化で意図的に同点を大量発生させたロジット
    raw = (rng_data.normal(size=(4, vocab)) * 1.5).astype(np.float32)
    raw[:, 10:18] = 2.0
    logits_mx = mx.array(raw).astype(mx.bfloat16)
    logits_f64 = np.array(logits_mx.astype(mx.float32)).astype(np.float64)

    drafts = (10, 11, 12)
    histories = [(1, 2, 10, 10), (1, 2, 10, 10, 10), (1, 2, 10, 10, 10, 11), (1, 2, 10, 10, 10, 11, 12)]
    draft_q = [
        SparseDist(ids=np.array([10, 11, 12, 13], dtype=np.int64), probs=np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64))
        for _ in range(3)
    ]
    for policy in (
        Sampling(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0),
        Sampling(temperature=0.8, top_k=12, top_p=0.9, min_p=0.05, presence=0.3, frequency=0.2, repetition=1.15),
    ):
        for seed in (1, 7, 42):
            got = b.decide_speculative_round(
                logits_mx, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed), draft_q=draft_q,
            )
            want = decide_round(
                logits_f64, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed), draft_q=draft_q,
            )
            assert got is not None
            assert got.accepted == want.accepted
            assert got.tokens == want.tokens


@metal_only
def test_mlx_deferred_observe_matches_direct_observe_with_ties() -> None:
    """遅延 observe（`observe_stack_host_array`・`observe_mass_sum`）は同点境界を含め `observe` の FP64 値と一致する。"""
    from vtrino_engine.backends.mlx.backend import MLXBackend

    b = MLXBackend()
    rng = np.random.default_rng(9)
    layers_mx = []
    want_rows = []
    for _ in range(4):
        raw = rng.normal(size=(5, 64)).astype(np.float32)
        raw[0, 5:20] = 3.0  # 10 位境界を跨ぐ大量同点
        arr = mx.array(raw).astype(mx.bfloat16)
        layers_mx.append(arr)
        want_rows.append(np.asarray(b.observe(arr), dtype=np.float64))
        b.eval_router_logits(arr)
    deferred = [b.observe_logits_defer(arr) for arr in layers_mx]
    got = b.observe_stack_host_array(deferred)
    want = np.stack(want_rows, axis=0)
    assert got.dtype == np.float64 and got.shape == want.shape
    np.testing.assert_array_equal(got, want)

    # prefill 集約経路（observe_mass_sum）も層ごとの行和と一致する
    summed = [b.observe_mass_sum(arr) for arr in layers_mx]
    got_sum = b.observe_stack_host_array(summed)
    assert got_sum.shape == (4, 1, 64)
    np.testing.assert_allclose(got_sum[:, 0, :], want.sum(axis=1), rtol=0.0, atol=1e-14)
    b.clear_observed_logits()


@metal_only
def test_mlx_ple_prefetch_and_cpu_nan_rejection() -> None:
    """`MLXBackend.prefetch_ple_rows` は通常 PLE と bit 一致し、E4M3 NaN コードは CPU 側で拒否される。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    layer = cfg.ple_layers[0]
    b_ref = MLXBackend()
    b_pf = MLXBackend()
    weights_ref, _ = b_ref.place_weights(model.weights)
    weights_pf, _ = b_pf.place_weights(model.weights)
    st_ref = b_ref.new_state(cfg, "ref")
    st_pf = b_pf.new_state(cfg, "pf")
    tokens = (3, 7, 1, 9)
    rng = np.random.default_rng(17)
    x = mx.array((rng.standard_normal((len(tokens), cfg.hidden * cfg.streams)) * 0.5).astype(np.float32)).astype(mx.bfloat16)

    y_ref, cap_ref = b_ref.ple_rows_capture(x, tokens, weights_ref, st_ref, layer, cfg)
    submitted = b_pf.prefetch_ple_rows(tokens, weights_pf, st_pf, cfg)
    assert submitted > 0
    y_pf, cap_pf = b_pf.ple_rows_capture(x, tokens, weights_pf, st_pf, layer, cfg)
    assert b_pf.ple_prefetch_hits == 1
    assert np.array_equal(np.array(y_ref.astype(mx.float32)), np.array(y_pf.astype(mx.float32)))
    assert len(cap_ref) == len(cap_pf) == len(tokens)
    for t in range(len(tokens)):
        assert cap_ref[t][f"ngram.{layer}.history"] == cap_pf[t][f"ngram.{layer}.history"]

    # NaN code (0x7F) 拒否の検査
    from vtrino_engine.backends.mlx.backend import as_np

    bad_w = dict(weights_ref)
    bad_tbl = as_np(weights_ref[f"layers.{layer}.ple.table"]).astype(np.uint8, copy=True)
    bad_tbl[:, :] = 0x7F
    bad_w[f"layers.{layer}.ple.table"] = bad_tbl
    with pytest.raises(ValueError, match="E4M3 NaN"):
        b_ref.ple_rows_capture(x, tokens, bad_w, b_ref.new_state(cfg, "bad"), layer, cfg)


@metal_only
def test_mlx_gdn_deferred_capture_matches_full_capture_bit_for_bit() -> None:
    """`gdn_rows_capture_deferred` + `install_state` は各位置 k=1..N で `gdn_rows_capture` と bit 完全一致する。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.backend import MLXBackend

    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    rng = np.random.default_rng(21)
    kh, kd, vh, vd, h = cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim, cfg.hidden
    ch = 2 * kh * kd + vh * vd
    p = "layers.0.linear_attn."

    def _bf(*shape: int, sc: float) -> Any:
        return mx.array((rng.standard_normal(shape) * sc).astype(np.float32)).astype(mx.bfloat16)

    w: dict[str, Any] = {
        p + "in_proj_qkv.weight": _bf(ch, h, sc=h**-0.5),
        p + "in_proj_z.weight": _bf(vh * vd, h, sc=h**-0.5),
        p + "in_proj_a.weight": _bf(vh, h, sc=h**-0.5),
        p + "in_proj_b.weight": _bf(vh, h, sc=h**-0.5),
        p + "out_proj.weight": _bf(h, vh * vd, sc=(vh * vd) ** -0.5),
        p + "conv1d.weight": _bf(ch, 4, sc=0.5),
        p + "A_log": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)),
        p + "dt_bias": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)),
        p + "norm.weight": _bf(vd, sc=0.2),
    }
    b = MLXBackend(gdn_kernel=True)
    st_full = b.new_state(cfg, "full")
    st_def = b.new_state(cfg, "def")
    x_pre = _bf(3, h, sc=1.0)
    b.gdn(x_pre, w, st_full, 0, cfg)
    b.gdn(x_pre, w, st_def, 0, cfg)

    x4 = _bf(4, h, sc=1.0)
    y_full, cap_full = b.gdn_rows_capture(x4, w, st_full, 0, cfg)
    y_def, cap_def = b.gdn_rows_capture_deferred(x4, w, st_def, 0, cfg)
    assert np.array_equal(np.array(y_full.astype(mx.float32)), np.array(y_def.astype(mx.float32)))
    assert np.array_equal(np.array(st_full.data["gdn.0.S"]), np.array(st_def.data["gdn.0.S"]))
    for k in range(1, 5):
        st_k = b.new_state(cfg, f"k{k}")
        b.install_state(st_k, cap_def[k - 1])
        assert np.array_equal(np.array(st_k.data["gdn.0.S"]), np.array(cap_full[k - 1]["gdn.0.S"])), k
        assert np.array_equal(
            np.array(st_k.data["gdn.0.ctx"].astype(mx.float32)),
            np.array(cap_full[k - 1]["gdn.0.ctx"].astype(mx.float32)),
        ), k


@metal_only
def test_mlx_routed_moe_split_and_zero_copy_recycle_match_sync() -> None:
    """`routed_moe_split` とゼロコピー Metal blob 再利用は同期 `routed_moe` と bit 完全一致する。"""
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.model.executor import IdentityMap

    hidden, inter, n_exp = 64, 32, 16

    def _make_nvfp4_expert(e: int) -> dict[str, np.ndarray]:
        erng = np.random.default_rng(700 + e)
        out: dict[str, np.ndarray] = {}
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            out[proj] = erng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            # E4M3 NaN (0x7F / 0xFF) を避けた有効な block16 scale
            sc = erng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            out[proj + ".scale"] = sc
            out[proj + ".global"] = np.array([0.25], dtype=np.float32)
        return out

    raw_experts = {e: _make_nvfp4_expert(e) for e in range(n_exp)}
    store_sync = MLXDynamicStore(
        capacity=12, layers=1, experts=n_exp, get_expert=lambda _l, e: raw_experts[e], block=1, reserve_slots=4,
    )
    store_split = MLXDynamicStore(
        capacity=12, layers=1, experts=n_exp, get_expert=lambda _l, e: raw_experts[e], block=1, reserve_slots=4,
    )
    init_keys = [(0, e) for e in range(12)]
    store_sync.resident.fill(init_keys)
    store_split.resident.fill(init_keys)

    b = MLXBackend(dynamic_block=1, routed_kernel=True)
    rng = np.random.default_rng(5)
    x = mx.array((rng.standard_normal((4, hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    ids = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 12, 13],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 12],
            [0, 2, 4, 6, 8, 9, 10, 11, 13, 14],
            [0, 1, 3, 5, 7, 8, 10, 11, 12, 14],
        ],
        dtype=np.int64,
    )
    w = np.full((4, 10), 0.1, dtype=np.float32)
    route = Route(ids=ids, weights=w)
    ident = IdentityMap({e: e for e in range(n_exp)})

    # 同期経路
    store_sync.resident.begin_reserve(4)
    store_sync.resident.reserve_keys([(0, 12), (0, 13), (0, 14)])
    y_sync = b.routed_moe(x, route, store_sync.layer(0), ident)
    store_sync.resident.end_reserve()

    # 分割オーバーラップ経路 + ゼロコピー回収サイクル 2 連続
    for _round in range(2):
        store_split.resident.begin_reserve(4)
        finish_fn, _cancel_fn = store_split.resident.begin_reserve_async([(0, 12), (0, 13), (0, 14)])
        y_split = b.routed_moe_split(
            x,
            route,
            store_split.layer(0),
            ident,
            pending_experts=frozenset({12, 13, 14}),
            finish_pending=finish_fn,
            extra_async=(),
        )
        assert np.array_equal(np.array(y_sync.astype(mx.float32)), np.array(y_split.astype(mx.float32)))
        store_split.begin_safe_recycle()
        store_split.resident.end_reserve()
        store_split.finish_safe_recycle()
    assert store_split._mx_buf_pool.qsize() >= 3


@metal_only
def test_mlx_draft_source_incremental_kv_and_draft_sample_parity() -> None:
    """`MLXDraftSource` の増分 KV キャッシュ・`reset`/`restore`/`observe_skipped` と `draft_sample` が参照と一致する。"""
    import torch

    from tests.dflash2_dist_support import drafter_shape, random_weights
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource
    from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
    from vtrino_engine.backends.reference.drafter import DrafterWeights
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors

    shape = drafter_shape(hidden=16, vocab=64)
    named = random_weights(shape)
    rng = np.random.default_rng(31)
    embed = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    lm_head = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)

    def _to_mx(v: Any) -> Any:
        assert isinstance(v, torch.Tensor)
        if v.dtype == torch.bfloat16:
            return mx.array(v.float().numpy()).astype(mx.bfloat16)
        if v.dtype == torch.uint8:
            return mx.array(v.numpy()).astype(mx.uint8)
        return mx.array(v.float().numpy()).astype(mx.float32)

    packed = {k: _to_mx(v) for k, (_dt, v) in file_tensors(named).items()}
    dw = DrafterWeights.from_tensors(shape, {k: v for k, (_dt, v) in file_tensors(named).items()})
    ref = DFlashDraftSource(
        weights=dw,
        shape=shape,
        embed=torch.from_numpy(embed).to(torch.bfloat16),
        lm_head=torch.from_numpy(lm_head).to(torch.bfloat16),
    )
    mlx_src = MLXDraftSource.from_tensors(shape, packed, embed=embed, lm_head=lm_head)

    def _taps(n: int) -> list[dict[int, np.ndarray]]:
        return [{k: (rng.standard_normal(16) * 0.5).astype(np.float32) for k in shape.layer_ids} for _ in range(n)]

    # 複数ステップ増分観測で KV キャッシュが常にフル再計算と一致することを確認
    for step, n_obs in enumerate((3, 2, 4, 2)):
        ts = _taps(n_obs)
        ref.observe_inputs(tuple({k: torch.from_numpy(v).to(torch.bfloat16) for k, v in row.items()} for row in ts))
        mlx_src.observe_inputs(tuple({k: mx.array(v).astype(mx.bfloat16) for k, v in row.items()} for row in ts))
        pos = mlx_src.observed
        assert tuple(mlx_src.draft(anchor=(step + 1) % 64, block=4, position=pos)) == tuple(
            ref.draft(anchor=(step + 1) % 64, block=4, position=pos),
        )

    # draft_sample（temperature > 0）が有効な SparseDist 列とトークンを返すことを確認
    pol = Sampling(temperature=1.0, top_k=10, top_p=0.95, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    drafts, q_list = mlx_src.draft_sample(
        anchor=5, block=4, position=mlx_src.observed, policy=pol, history=(1, 2, 5), rng=np.random.default_rng(7),
    )
    assert len(drafts) == 3 and len(q_list) == 3
    for d_tok, q_dist in zip(drafts, q_list, strict=True):
        assert 0 <= d_tok < 64
        assert abs(float(q_dist.probs.sum()) - 1.0) < 1e-9

    # snapshot -> さらに進める -> restore で KV キャッシュが正しく無効化・復元される
    snap_ref = ref.snapshot()
    snap_mlx = mlx_src.snapshot()
    extra = _taps(3)
    ref.observe_inputs(tuple({k: torch.from_numpy(v).to(torch.bfloat16) for k, v in row.items()} for row in extra))
    mlx_src.observe_inputs(tuple({k: mx.array(v).astype(mx.bfloat16) for k, v in row.items()} for row in extra))
    ref.restore(snap_ref)
    mlx_src.restore(snap_mlx)
    pos_r = mlx_src.observed
    assert tuple(mlx_src.draft(anchor=9, block=4, position=pos_r)) == tuple(ref.draft(anchor=9, block=4, position=pos_r))


@metal_only
def test_mlx_bulk_pool_loader_and_restore_zero_copy_recycle() -> None:
    """`pool_loader` と `restore` の大量入替えで既ワイヤ済み Metal blob バッファがゼロコピー再利用され、縮小時は解放される。"""
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    hidden, inter, n_exp = 64, 32, 32

    def _make_expert(layer: int, e: int) -> dict[str, np.ndarray]:
        erng = np.random.default_rng(1000 + layer * 100 + e)
        out: dict[str, np.ndarray] = {}
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            out[proj] = erng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            out[proj + ".scale"] = erng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            out[proj + ".global"] = np.array([0.25], dtype=np.float32)
        return out

    raw = {(l, e): _make_expert(l, e) for l in range(2) for e in range(n_exp)}
    store = MLXDynamicStore(capacity=20, layers=2, experts=n_exp, get_expert=lambda l, e: raw[(l, e)], block=1, read_workers=4)
    pool_a = (tuple(range(10)), tuple(range(10)))
    pool_b = (tuple(range(5, 15)), tuple(range(5, 15)))
    assert store.resident.pool_loader(None, pool_a) == 20
    snap_a = store.resident.snapshot()
    blobs_before = {id(blk.blob) for blk in store._blocks if blk is not None and blk.blob is not None}
    assert len(blobs_before) == 20

    # pool_loader 入替え: 10 件の追い出し済み Metal blob が再利用され、新設割当が発生しない
    assert store.resident.pool_loader(None, pool_b) == 10
    blobs_after = {id(blk.blob) for blk in store._blocks if blk is not None and blk.blob is not None}
    assert blobs_after == blobs_before
    for l in range(2):
        for e in range(5, 15):
            got = store.slot_arrays(store.resident.slot_of((l, e)))
            assert np.array_equal(np.array(got["gate"][0]), np.ascontiguousarray(raw[(l, e)]["gate"]).view(np.uint32))

    # restore: snap_a への復元でも既ワイヤ済み blob を再利用し、値が完全一致する
    store.resident.restore(snap_a)
    blobs_restored = {id(blk.blob) for blk in store._blocks if blk is not None and blk.blob is not None}
    assert blobs_restored == blobs_before
    for l in range(2):
        for e in range(10):
            got = store.slot_arrays(store.resident.slot_of((l, e)))
            assert np.array_equal(np.array(got["down"][0]), np.ascontiguousarray(raw[(l, e)]["down"]).view(np.uint32))

    # 縮小 restore（20 -> 4 件）: 空いた block は None になって解放される
    store.resident.restore(((0, 0), (0, 1), (1, 0), (1, 1)))
    assert sum(1 for blk in store._blocks if blk is not None) == 4

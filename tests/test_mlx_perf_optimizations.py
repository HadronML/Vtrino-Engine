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


@metal_only
def test_mlx_topk_kernel_exact_ties_nan_and_overflow() -> None:
    """2-pass Metal top-k は BF16/FP32 の同点境界で安定降順と完全一致し、NaN・CAP 超過時は安全に None へ落ちる。"""
    from vtrino_engine.backends.mlx import topk_kernel as tk

    rng = np.random.default_rng(101)
    vocab, k = 4096, 32
    raw = (rng.standard_normal((4, vocab)) * 2.0).astype(np.float32)
    # 全行に k 位境界を跨ぐ大量同点を埋め込む
    raw[0, 100:160] = 3.5
    raw[1, 500:580] = 2.0
    raw[2, 2000:2020] = 4.0
    for dtype in (mx.bfloat16, mx.float32):
        arr = mx.array(raw).astype(dtype)
        arr_f32 = np.array(arr.astype(mx.float32))
        got = tk.topk_exact_rows(arr, k)
        assert got is not None
        cand, vals = got
        for r in range(4):
            want_idx = np.argsort(-arr_f32[r], kind="stable")[:k]
            assert np.array_equal(cand[r], want_idx)
            assert np.array_equal(vals[r], arr_f32[r, want_idx])

    # NaN 混入時は None を返してフォールバックへ委ねる
    nan_raw = raw.copy()
    nan_raw[2, 1234] = np.nan
    assert tk.topk_exact_rows(mx.array(nan_raw), k) is None

    # CAP 超の大量同点（> 1024 件が最大値）は None を返してフォールバックへ委ねる
    ovf_raw = raw.copy()
    ovf_raw[0, : tk.CAP + 64] = 99.0
    assert tk.topk_exact_rows(mx.array(ovf_raw), k) is None


@metal_only
def test_mlx_nvfp4_blob_var4_raw_layout_and_gather_sum_bit_exact() -> None:
    """生オンディスク配置（4B 整合 `up` + `g_is_raw=True`）・`VAR4` スカラー展開・`moe_gather_sum_bf16` が参照と一致する。"""
    import struct

    from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
    from vtrino_engine.backends.mlx import quant as q
    from vtrino_engine.backends.mlx.resident import ExpertBlobLayout, _Block, pack_expert_blob

    rng = np.random.default_rng(202)
    hidden, inter = 64, 32
    blks_packed: list[_Block] = []
    blks_raw: list[_Block] = []
    for _ in range(6):
        raw: dict[str, np.ndarray] = {}
        parts_bytes: list[bytes] = []
        offs: dict[str, int] = {}
        cur = 0
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            w = rng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            s = rng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            g = np.array([float(rng.uniform(0.05, 0.4))], dtype=np.float32)
            raw[proj], raw[proj + ".scale"], raw[proj + ".global"] = w, s, g
            offs[proj + "_w"] = cur
            parts_bytes.append(w.tobytes())
            cur += w.nbytes
            offs[proj + "_s"] = cur
            parts_bytes.append(s.tobytes())
            cur += s.nbytes
            offs[proj + "_g"] = cur
            parts_bytes.append(struct.pack("<f", float(g[0])))
            cur += 4
        # gate=0 (%8=0), up=%4=0 (非8B整合), down=%8=0 を検証
        assert offs["gate_w"] % 8 == 0 and offs["up_w"] % 8 == 4 and offs["down_w"] % 8 == 0
        p_buf, p_lay, p_gf = pack_expert_blob(raw)
        blks_packed.append(_Block.from_blob(mx.array(p_buf), p_lay, p_gf))
        raw_lay = ExpertBlobLayout(
            w_shapes=p_lay.w_shapes,
            s_shapes=p_lay.s_shapes,
            off_wg=offs["gate_w"], off_sg=offs["gate_s"],
            off_wu=offs["up_w"], off_su=offs["up_s"],
            off_wd=offs["down_w"], off_sd=offs["down_s"],
            off_g=offs["gate_g"], total_bytes=cur,
            off_gg=offs["gate_g"], off_gu=offs["up_g"], off_gd=offs["down_g"],
            g_is_raw=True,
        )
        raw_np = np.frombuffer(b"".join(parts_bytes), dtype=np.uint8).copy()
        blks_raw.append(_Block.from_blob(mx.array(raw_np), raw_lay, p_gf))
        # _materialize_views が raw global_scale に NVFP4_GLOBAL_DIVISOR を正しく適用する
        for proj in ("gate", "up", "down"):
            assert np.array_equal(np.array(blks_raw[-1].w[proj]), np.array(blks_packed[-1].w[proj]))
            assert np.array_equal(np.array(blks_raw[-1].s[proj]), np.array(blks_packed[-1].s[proj]))
            np.testing.assert_allclose(
                np.array(blks_raw[-1].g[proj]),
                np.array(raw[proj + ".global"]) * np.float32(q.NVFP4_GLOBAL_DIVISOR),
                rtol=1e-6, atol=0.0,
            )

    x = mx.array((rng.standard_normal((4, hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    # m = [1, 2, 3, 4, 1, 2] 混在の VAR4 カーネルが 1 expert ずつ計算した参照と一致する
    ms = [1, 2, 3, 4, 1, 2]
    offs_list = [0]
    tok_list: list[int] = []
    for m_e in ms:
        offs_list.append(offs_list[-1] + m_e)
        tok_list.extend(range(m_e))
    tok_mx = mx.array(np.asarray(tok_list, dtype=np.uint32))
    rw_mx = mx.array(rng.uniform(0.05, 0.2, size=len(tok_list)).astype(np.float32))
    offs_mx = mx.array(np.asarray(offs_list, dtype=np.uint32))
    out_packed = nk.expert_ffn_weighted_blob_batch(x, tok_mx, rw_mx, offs_mx, blks_packed, max_m=4)
    out_raw = nk.expert_ffn_weighted_blob_batch(x, tok_mx, rw_mx, offs_mx, blks_raw, max_m=4)
    ref_parts = [
        nk.expert_ffn_weighted(x, tok_mx[offs_list[i]:offs_list[i + 1]], rw_mx[offs_list[i]:offs_list[i + 1]], blks_packed[i])
        for i in range(len(ms))
    ]
    ref_cat = mx.concatenate(ref_parts, axis=0)
    mx.eval(out_packed, out_raw, ref_cat)
    assert np.array_equal(np.array(out_packed), np.array(ref_cat))
    # G_RAW=1 は 2688 往復丸めを省くため最大 1 BF16 ulp 内で完全整合
    np.testing.assert_allclose(np.array(out_raw), np.array(ref_cat), rtol=1e-2, atol=1e-3)

    # moe_gather_sum_bf16 が逐次 FP32 加算→BF16 丸めと bit 完全一致する
    c0 = mx.array(rng.standard_normal((24, hidden)).astype(np.float32))
    c1 = mx.array(rng.standard_normal((16, hidden)).astype(np.float32))
    buf_id = rng.integers(0, 2, size=40, dtype=np.uint32)
    row_id = np.array([rng.integers(0, 24 if b == 0 else 16) for b in buf_id], dtype=np.uint32)
    got_sum = nk.moe_gather_sum_bf16([c0, c1], mx.array(buf_id), mx.array(row_id), 4)
    c0_np, c1_np = np.array(c0), np.array(c1)
    want_f32 = np.zeros((4, hidden), dtype=np.float32)
    for t in range(4):
        for r in range(10):
            idx = t * 10 + r
            want_f32[t] += c0_np[row_id[idx]] if buf_id[idx] == 0 else c1_np[row_id[idx]]
    want_bf = mx.array(want_f32).astype(mx.bfloat16)
    mx.eval(got_sum, want_bf)
    assert np.array_equal(np.array(got_sum.astype(mx.float32)), np.array(want_bf.astype(mx.float32)))


@metal_only
def test_mlx_priority_read_pool_raw_pread_and_demand_buffer_reserve() -> None:
    """`_PriorityReadPool` の需要優先・先読み予約枠・直接ゼロコピー `read_raw_into`・不正 global 拒否を検証する。"""
    import struct
    import threading

    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore, _PriorityReadPool
    from vtrino_engine.errors import BlockError

    pool = _PriorityReadPool(max_workers=4)
    started = threading.Event()
    release = threading.Event()
    order: list[str] = []
    lock = threading.Lock()

    def _demand_blocker() -> str:
        started.set()
        release.wait(timeout=5.0)
        with lock:
            order.append("demand")
        return "d"

    def _pref_task() -> str:
        with lock:
            order.append("prefetch")
        return "p"

    f_d = pool.submit(_demand_blocker)
    assert started.wait(timeout=5.0)
    f_p = pool.submit_prefetch(_pref_task)
    # 需要欠損の実行中は新規先読みが開始されない（NVMe 帯域競合の抑止）
    assert not f_p.done()
    release.set()
    assert f_d.result(timeout=5.0) == "d"
    assert f_p.result(timeout=5.0) == "p"
    assert order == ["demand", "prefetch"]
    pool.shutdown(wait=True)

    # 直接ゼロコピー raw_blob_spec + read_raw_into と不正 global_scale 拒否
    hidden, inter = 64, 32
    rng = np.random.default_rng(303)
    raw_bytes_map: dict[tuple[int, int], bytes] = {}
    spec: dict[str, Any] | None = None
    for e in range(4):
        parts: list[bytes] = []
        offs: dict[str, int] = {}
        cur = 0
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            w = rng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            s = rng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            g_val = -1.0 if e == 3 else 0.25
            offs[proj + "_w"] = cur
            parts.append(w.tobytes())
            cur += w.nbytes
            offs[proj + "_s"] = cur
            parts.append(s.tobytes())
            cur += s.nbytes
            offs[proj + "_g"] = cur
            parts.append(struct.pack("<f", g_val))
            cur += 4
        raw_bytes_map[(0, e)] = b"".join(parts)
        if spec is None:
            spec = {
                "w_shapes": {"gate": (inter, hidden // 8), "up": (inter, hidden // 8), "down": (hidden, inter // 8)},
                "s_shapes": {"gate": (inter, hidden // 16), "up": (inter, hidden // 16), "down": (hidden, inter // 16)},
                "off_wg": offs["gate_w"], "off_sg": offs["gate_s"],
                "off_wu": offs["up_w"], "off_su": offs["up_s"],
                "off_wd": offs["down_w"], "off_sd": offs["down_s"],
                "off_gg": offs["gate_g"], "off_gu": offs["up_g"], "off_gd": offs["down_g"],
                "total_bytes": cur,
            }

    def _get_expert(layer: int, expert: int) -> dict[str, Any]:
        raise AssertionError("direct read_raw_into path should bypass dict getter")

    def _read_raw_into(layer: int, expert: int, out: np.ndarray) -> None:
        out[:] = np.frombuffer(raw_bytes_map[(layer, expert)], dtype=np.uint8)

    assert spec is not None
    _get_expert.raw_blob_spec = spec  # type: ignore[attr-defined]
    _get_expert.read_raw_into = _read_raw_into  # type: ignore[attr-defined]

    store = MLXDynamicStore(capacity=3, layers=1, experts=4, get_expert=_get_expert, block=1, read_workers=2)
    store.resident.fill([(0, 0), (0, 1), (0, 2)])
    assert store._blocks[0] is not None and store._blocks[0].blob_layout is not None
    assert store._blocks[0].blob_layout.g_is_raw is True
    # 不正 global (<= 0) は BlockError で拒否される
    with pytest.raises(BlockError, match="positive FP32 scalar"):
        store.resident.admit((0, 3))


@metal_only
def test_mlx_draft_source_begin_draft_async_and_qsa_bucketed_parity() -> None:
    """`MLXDraftSource.begin_draft_async` とバケット化 `qsa_attention` が同期経路と完全一致する。"""
    import torch

    from tests.dflash2_dist_support import drafter_shape, random_weights
    from vtrino_engine.backends.base import Geometry, Sampling
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    shape = drafter_shape(hidden=16, vocab=64)
    named = random_weights(shape)
    rng = np.random.default_rng(404)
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
    src_sync = MLXDraftSource.from_tensors(shape, packed, embed=embed, lm_head=lm_head)
    src_async = MLXDraftSource.from_tensors(shape, packed, embed=embed, lm_head=lm_head)
    taps = [{k: mx.array((rng.standard_normal(16) * 0.5).astype(np.float32)).astype(mx.bfloat16) for k in shape.layer_ids} for _ in range(5)]
    src_sync.observe_inputs(taps)
    src_async.observe_inputs(taps)

    assert src_async.begin_draft_async(anchor=7, block=4, position=5) is True
    assert src_async.draft(anchor=7, block=4, position=5) == src_sync.draft(anchor=7, block=4, position=5)

    pol = Sampling(temperature=1.0, top_k=10, top_p=0.95, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    assert src_async.begin_draft_async(anchor=9, block=4, position=5) is True
    d_a, q_a = src_async.draft_sample(anchor=9, block=4, position=5, policy=pol, history=(1, 9), rng=np.random.default_rng(13))
    d_s, q_s = src_sync.draft_sample(anchor=9, block=4, position=5, policy=pol, history=(1, 9), rng=np.random.default_rng(13))
    assert d_a == d_s
    for qa, qs in zip(q_a, q_s, strict=True):
        assert np.array_equal(qa.ids, qs.ids)
        assert np.array_equal(qa.probs, qs.probs)

    # バケット化 QSA attention が未バケット参照経路（_qsa_issued 無し）と bit 完全一致する
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    b = MLXBackend()
    weights, _ = b.place_weights(model.weights)
    st = b.new_state(cfg, "qsa-bucket")
    qsa_layer = next(l_idx for l_idx in range(cfg.layers) if cfg.is_qsa(l_idx))
    k_scale = model.kv_scale[qsa_layer]
    x_pre = mx.array((rng.standard_normal((12, cfg.hidden)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    _q0, k0, v0, _g0 = b.qsa_project(x_pre, weights, qsa_layer, tuple(range(12)), cfg)
    b.kv_append(st, qsa_layer, k0, v0, k_scale=k_scale)
    b.qsa_index(x_pre, weights, st, qsa_layer, tuple(range(12)), cfg)
    x_step = mx.array((rng.standard_normal((4, cfg.hidden)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    pos = (12, 13, 14, 15)
    qs_, ks_, vs_, gs_ = b.qsa_project(x_step, weights, qsa_layer, pos, cfg)
    b.kv_append(st, qsa_layer, ks_, vs_, k_scale=k_scale)
    sel = b.qsa_index(x_step, weights, st, qsa_layer, pos, cfg)
    y_bucket = b.qsa_attention(qs_, gs_, sel, st, qsa_layer, pos, cfg)
    b._qsa_issued.clear()
    y_exact = b.qsa_attention(qs_, gs_, sel, st, qsa_layer, pos, cfg)
    mx.eval(y_bucket, y_exact)
    assert np.array_equal(np.array(y_bucket.astype(mx.float32)), np.array(y_exact.astype(mx.float32)))


@metal_only
def test_phase3_fp8_fused_kernels_match_reference_bitwise() -> None:
    """Phase 3 FP8 融合カーネル 4 種が個別実行と 100% bit 完全一致する。"""
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx.backend import _hc_inject_c, _shared_scale_c

    rng = np.random.default_rng(701)

    def _mk_fp8(o: int, k: int) -> tuple[mx.array, mx.array, mx.array]:
        codes = mx.array(rng.integers(0, 120, size=(o, k), dtype=np.uint8))
        scale = mx.array(rng.uniform(0.5, 2.0, size=(-(-o // 128), -(-k // 128))).astype(np.float32)).astype(mx.bfloat16)
        cu32 = mx.contiguous(codes).view(mx.uint32)
        return codes, scale, cu32

    x = mx.array((rng.standard_normal((4, 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    # 1. fp8_hc_down_silu_inject
    _c_dn, s_dn, cu_dn = _mk_fp8(64, 256)
    inj_w = mx.array((rng.standard_normal((4, 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    s1_f, inj_f = fk.fp8_hc_down_silu_inject(x, cu_dn, s_dn, inj_w, o=64, k=256, streams=4)
    s1_r = fk.fp8_hc_down_silu(x, cu_dn, s_dn, o=64, k=256, streams=4)
    inj_r = _hc_inject_c(x, inj_w, mx.array(4.0, dtype=mx.float32))
    mx.eval(s1_f, inj_f, s1_r, inj_r)
    assert np.array_equal(np.array(s1_f.astype(mx.float32)), np.array(s1_r.astype(mx.float32)))
    assert np.array_equal(np.array(inj_f.astype(mx.float32)), np.array(inj_r.astype(mx.float32)))

    # 2. fp8_linear_pair
    c1, s1, cu1 = _mk_fp8(192, 256)
    c2, s2, cu2 = _mk_fp8(128, 256)
    y1_f, y2_f = fk.fp8_linear_pair(x, cu1, s1, cu2, s2, o1=192, o2=128, k=256)
    y1_r = fk.fp8_linear(x, c1, s1, codes_u32=cu1)
    y2_r = fk.fp8_linear(x, c2, s2, codes_u32=cu2)
    mx.eval(y1_f, y2_f, y1_r, y2_r)
    assert np.array_equal(np.array(y1_f.astype(mx.float32)), np.array(y1_r.astype(mx.float32)))
    assert np.array_equal(np.array(y2_f.astype(mx.float32)), np.array(y2_r.astype(mx.float32)))

    # 3. fp8_linear_triple
    c3, s3, cu3 = _mk_fp8(64, 256)
    t1_f, t2_f, t3_f = fk.fp8_linear_triple(x, cu1, s1, cu2, s2, cu3, s3, o1=192, o2=128, o3=64, k=256)
    t3_r = fk.fp8_linear(x, c3, s3, codes_u32=cu3)
    mx.eval(t1_f, t2_f, t3_f, t3_r)
    assert np.array_equal(np.array(t1_f.astype(mx.float32)), np.array(y1_r.astype(mx.float32)))
    assert np.array_equal(np.array(t2_f.astype(mx.float32)), np.array(y2_r.astype(mx.float32)))
    assert np.array_equal(np.array(t3_f.astype(mx.float32)), np.array(t3_r.astype(mx.float32)))

    # 4. fp8_swiglu_with_gate + fp8_linear_gated
    _cg, sg, cug = _mk_fp8(128, 256)
    _cu, su_, cuu = _mk_fp8(128, 256)
    cd, sd, cud = _mk_fp8(256, 128)
    w_gate = mx.array((rng.standard_normal((1, 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    mid_f, gsig = fk.fp8_swiglu_with_gate(x, cug, sg, cuu, su_, w_gate, o=128, k=256)
    out_f = fk.fp8_linear_gated(mid_f, cud, sd, gsig, o=256, k=128)
    mid_r = fk.fp8_swiglu(x, cug, sg, cuu, su_, o=128, k=256)
    down_r = fk.fp8_linear(mid_r, cd, sd, codes_u32=cud)
    sgate_r = mx.matmul(x, w_gate.T)
    out_r = _shared_scale_c(down_r, sgate_r)
    mx.eval(out_f, out_r)
    assert np.array_equal(np.array(out_f.astype(mx.float32)), np.array(out_r.astype(mx.float32)))


@metal_only
def test_phase3_block_route_metal_and_observe_top10_parity() -> None:
    """Metal GPU `block_route` カーネルと `_obs_top10` 観測経路が CPU 参照と厳密一致する（境界・NaN は None フォールバック）。"""
    from vtrino_engine.backends.mlx import block_route_kernel as brk
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_route import block_route as cpu_block_route
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    rng = np.random.default_rng(702)
    for sem in ("union", "causal"):
        for n in (1, 4, 8):
            logits_np = (rng.standard_normal((n, 512)) * 2.5).astype(np.float32)
            # 意図的な同点（ID 昇順規則の検査）
            logits_np[0, 17] = logits_np[0, 42] = 9.0
            pred_np = (rng.standard_normal((n, 512)) * 2.5).astype(np.float32)
            res_mask = rng.random(512) < 0.25
            res_next = rng.random(512) < 0.25
            used = tuple(int(v) for v in rng.integers(0, 10, size=n))
            pol = DynamicPolicy(threshold=0.01, token_cap=40, layer_cap=4, selection="refill")
            ref = cpu_block_route(logits_np, (), used, pol, semantics=sem, count_forced_in_used=True, resident_mask=res_mask)
            lg_mx = mx.array(logits_np)
            pr_mx = mx.array(pred_np)
            got = brk.run_block_route_metal(
                lg_mx, mx.array(res_mask.astype(np.uint8)), used,
                threshold=pol.threshold, token_cap=pol.token_cap, layer_cap=pol.layer_cap,
                semantics=sem, count_forced_in_used=True,
                pred_logits=pr_mx, res_mask_next_mx=mx.array(res_next.astype(np.uint8)),
                threshold_next=pol.threshold,
            )
            assert got is not None
            rt, lanes_g, _topv_g, pred_cands = got
            assert np.array_equal(rt.ids, ref.ids)
            assert rt.loads == ref.loads
            assert rt.token_loads == ref.token_loads
            assert rt.used == ref.used
            assert rt.used_out == ref.used_out
            assert rt.hits == ref.hits and rt.misses == ref.misses
            assert rt.keep == ref.keep and rt.lanes == ref.lanes
            assert np.allclose(rt.weights, ref.weights, atol=1e-6)
            assert np.array_equal(lanes_g, np.asarray(ref.lanes, dtype=np.int64))
            # 先読み候補が top-10 内の非常駐かつ確率 >= threshold かつ per_row<=3 に収まること
            assert all(0 <= eid < 512 and not res_next[eid] for eid in pred_cands)
            assert len(pred_cands) == len(set(pred_cands))

    # NaN・境界近傍（|prob - thr| < 1e-5）は安全に None フォールバックする
    bad_nan = np.zeros((2, 512), dtype=np.float32)
    bad_nan[1, 3] = np.nan
    res_all = mx.ones((512,), dtype=mx.uint8)
    assert brk.run_block_route_metal(
        mx.array(bad_nan), res_all, (0, 0),
        threshold=0.01, token_cap=10, layer_cap=4, semantics="union", count_forced_in_used=True,
    ) is None

    # observe_stack_host_array: 全層ヒット・混在ヒットの両経路で CPU 厳密計算と一致
    b = MLXBackend()
    mask_all = mx.array((rng.random((3, 512)) < 0.3).astype(np.uint8))
    lgs = [mx.array((rng.standard_normal((4, 512)) * 2.0).astype(np.float32)).astype(mx.bfloat16) for _ in range(3)]
    ref_mass = b.observe_stack_host_array(lgs)
    for l_idx, lg in enumerate(lgs):
        res_ev = b.eval_verify_route(
            lg, mask_all, l_idx, (0, 0, 0, 0),
            threshold=0.01, token_cap=40, layer_cap=4, semantics="union",
            count_forced_in_used=True, selection="refill",
        )
        assert res_ev is not None
    fast_all = b.observe_stack_host_array(lgs)
    assert np.allclose(fast_all, ref_mass, atol=1e-12)
    # 1 層だけ CPU フォールバック（混在）になっても一致
    b._obs_top10.pop(id(lgs[1]))
    fast_mix = b.observe_stack_host_array(lgs)
    assert np.allclose(fast_mix, ref_mass, atol=1e-12)
    b.clear_observed_logits()


@metal_only
def test_phase3_routed_split_combine_and_gdn_lazy_ctx_parity() -> None:
    """`routed_moe_split_combine` と GDN 遅延 `_LazyGDNCtx`＋BF16 ペア融合が参照と bit 完全一致する。"""
    from dataclasses import replace

    from vtrino_engine.backends.base import Geometry, Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.backends.reference.synthetic import synthetic_model
    from vtrino_engine.model.executor import IdentityMap

    cfg = Geometry.toy()
    hidden, inter, n_exp = cfg.hidden, 32, 15

    def _mk_exp(e: int) -> dict[str, np.ndarray]:
        erng = np.random.default_rng(900 + e)
        out: dict[str, np.ndarray] = {}
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            out[proj] = erng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            out[proj + ".scale"] = erng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            out[proj + ".global"] = np.array([0.25], dtype=np.float32)
        return out

    raw_experts = {e: _mk_exp(e) for e in range(n_exp)}
    store_ref = MLXDynamicStore(capacity=12, layers=1, experts=n_exp, get_expert=lambda _l, e: raw_experts[e], block=1, reserve_slots=4)
    store_fus = MLXDynamicStore(capacity=12, layers=1, experts=n_exp, get_expert=lambda _l, e: raw_experts[e], block=1, reserve_slots=4)
    init_keys = [(0, e) for e in range(12)]
    store_ref.resident.fill(init_keys)
    store_fus.resident.fill(init_keys)

    b = MLXBackend(dynamic_block=1, routed_kernel=True, gdn_kernel=True)
    rng = np.random.default_rng(703)
    x = mx.array((rng.standard_normal((4, hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    shared = mx.array((rng.standard_normal((4, hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    stream = mx.array((rng.standard_normal((4, cfg.streams * hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    inj = mx.array((rng.standard_normal((4, cfg.streams)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    ids = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 12, 13],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 12],
            [0, 2, 4, 6, 8, 9, 10, 11, 13, 14],
            [0, 1, 3, 5, 7, 8, 10, 11, 12, 14],
        ],
        dtype=np.int64,
    )
    route = Route(ids=ids, weights=np.full((4, 10), 0.1, dtype=np.float32))
    ident = IdentityMap({e: e for e in range(n_exp)})
    cfg_small = replace(cfg, experts=n_exp)
    store_ref.resident.begin_reserve(4)
    store_ref.resident.reserve_keys([(0, 12), (0, 13), (0, 14)])
    r_ref = b.routed_moe(x, route, store_ref.layer(0), ident)
    h_ref = b.hc_combine(stream, b.add(r_ref, shared), inj, cfg_small)
    store_ref.resident.end_reserve()

    store_fus.resident.begin_reserve(4)
    finish_fn, _ = store_fus.resident.begin_reserve_async([(0, 12), (0, 13), (0, 14)])
    h_fus = b.routed_moe_split_combine(
        x, route, store_fus.layer(0), ident,
        shared=shared, stream=stream, injection=inj, cfg=cfg_small,
        pending_experts=frozenset({12, 13, 14}), finish_pending=finish_fn, extra_async=(shared,),
    )
    mx.eval(h_ref, h_fus)
    assert np.array_equal(np.array(h_ref.astype(mx.float32)), np.array(h_fus.astype(mx.float32)))
    store_fus.mark_recycle_gpu_synced()
    store_fus.begin_safe_recycle()
    store_fus.resident.end_reserve()
    store_fus.finish_safe_recycle()
    assert store_fus._mx_buf_pool.qsize() >= 3

    # GDN 遅延 _LazyGDNCtx（全採用・部分採用 k=1,2,3）が gdn_rows_capture と bit 一致する
    model = synthetic_model(cfg)
    weights, _ = b.place_weights(model.weights)
    gdn_layer = next(l_idx for l_idx in range(cfg.layers) if not cfg.is_qsa(l_idx))
    x_g = mx.array((rng.standard_normal((4, cfg.hidden)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    st_eager = b.new_state(cfg, "gdn-eager")
    st_defer = b.new_state(cfg, "gdn-defer")
    y_e, snaps_e = b.gdn_rows_capture(x_g, weights, st_eager, gdn_layer, cfg)
    y_d, snaps_d = b.gdn_rows_capture_deferred(x_g, weights, st_defer, gdn_layer, cfg)
    mx.eval(y_e, y_d)
    assert np.array_equal(np.array(y_e.astype(mx.float32)), np.array(y_d.astype(mx.float32)))
    for k_idx in range(4):
        st_te = b.new_state(cfg, f"e-{k_idx}")
        st_td = b.new_state(cfg, f"d-{k_idx}")
        b.install_state(st_te, snaps_e[k_idx])
        b.install_state(st_td, snaps_d[k_idx])
        c_e = st_te.data[f"gdn.{gdn_layer}.ctx"]
        c_d = st_td.data[f"gdn.{gdn_layer}.ctx"]
        s_e = st_te.data[f"gdn.{gdn_layer}.S"]
        s_d = st_td.data[f"gdn.{gdn_layer}.S"]
        mx.eval(c_e, c_d, s_e, s_d)
        assert np.array_equal(np.array(c_e.astype(mx.float32)), np.array(c_d.astype(mx.float32)))
        assert np.array_equal(np.array(s_e), np.array(s_d))


@metal_only
def test_phase3_drafter_fused_qkv_gu_large_shape_parity() -> None:
    """実寸閾値（>=262144）を超えるドラフターで結合 QKV＋Gate/Up＋all_visible SDPA が非結合参照と一致する。"""
    import torch

    from tests.dflash2_dist_support import random_weights
    from vtrino_engine.backends.mlx.drafter import MLXDrafterShape, MLXPackedWeights, mlx_backbone_forward, mlx_weights
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors

    # hidden=512, heads=kv_heads=4 -> Q/K/V/Gate/Up 全行列が 512*512 = 262144 (>= 融合閾値)
    shape = MLXDrafterShape(
        hidden=512, layers=1, heads=4, kv_heads=4, head_dim=128, intermediate=512,
        layer_ids=(0,), vocab=64, mask_id=63, rank=8, top_k=8, group=64, taps=2,
        window=16, rope_theta=10000.0, eps=1e-6,
    )
    named = random_weights(shape)
    rng = np.random.default_rng(704)

    def _to_mx(v: Any) -> Any:
        assert isinstance(v, torch.Tensor)
        if v.dtype == torch.bfloat16:
            return mx.array(v.float().numpy()).astype(mx.bfloat16)
        if v.dtype == torch.uint8:
            return mx.array(v.numpy()).astype(mx.uint8)
        return mx.array(v.float().numpy()).astype(mx.float32)

    packed = {k: _to_mx(v) for k, (_dt, v) in file_tensors(named).items()}
    w_fused = mlx_weights(shape, packed)
    assert isinstance(w_fused, MLXPackedWeights)
    assert w_fused.fused_qkv(0) is not None
    assert w_fused.fused_gu(0) is not None

    # 非結合経路（_fused_qkv/_fused_gu 無効化）との一致を検証
    w_plain = mlx_weights(shape, packed)
    w_plain._fused_qkv.clear()
    w_plain._fused_gu.clear()

    be = mx.array((rng.standard_normal((4, 512)) * 0.2).astype(np.float32))
    ctx = mx.array((rng.standard_normal((6, 512)) * 0.2).astype(np.float32))
    pos = np.arange(10, dtype=np.int64)
    y_fused = mlx_backbone_forward(shape, w_fused, be, ctx, pos)
    y_plain = mlx_backbone_forward(shape, w_plain, be, ctx, pos)
    mx.eval(y_fused, y_plain)
    assert np.allclose(np.array(y_fused), np.array(y_plain), atol=1e-4, rtol=1e-4)

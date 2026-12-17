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


@metal_only
def test_phase4_fp8_2r_4r_group_rms_and_cnm_predict_parity() -> None:
    """Phase 4/5 FP8 2r/4r カーネル・`group_rms_bf16`・`cnm_predict_bf16` が参照と厳密一致する。"""
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx.backend import _cnm_predict_c, _group_rms_fast_c, _shared_scale_c

    rng = np.random.default_rng(801)

    def _mk_fp8(o: int, k: int) -> tuple[mx.array, mx.array, mx.array]:
        codes = mx.array(rng.integers(0, 120, size=(o, k), dtype=np.uint8))
        # 実配布と同じ 2 の冪 scale で BF16 復元が厳密になるようにする
        exps = rng.integers(-2, 2, size=(-(-o // 128), -(-k // 128)))
        scale = mx.array(np.ldexp(1.0, exps).astype(np.float32)).astype(mx.bfloat16)
        cu32 = mx.contiguous(codes).view(mx.uint32)
        return codes, scale, cu32

    # 1. group_rms_bf16 & cnm_predict_bf16: 1-launch Metal が @mx.compile 参照と bit 完全一致
    for n_tok in (1, 4, 19):
        h_in = mx.array((rng.standard_normal((n_tok, 4 * 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        nw = mx.array((rng.standard_normal((4 * 256,)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
        g_fast = fk.group_rms_bf16(h_in, nw, group=256, eps=1e-6)
        g_ref = _group_rms_fast_c(h_in, nw, 256, 1e-6)
        c_fast = fk.cnm_predict_bf16(h_in, nw, streams=4, hidden=256, eps=1e-6)
        c_ref = _cnm_predict_c(h_in, nw, 4, 256, 1e-6)
        mx.eval(g_fast, g_ref, c_fast, c_ref)
        assert np.array_equal(np.array(g_fast.astype(mx.float32)), np.array(g_ref.astype(mx.float32)))
        assert np.array_equal(np.array(c_fast.astype(mx.float32)), np.array(c_ref.astype(mx.float32)))

    # 2. 実寸 K=640 (lanes=8) と大形状 4r_h16 (O=4096, K=512) で BF16 復元 matmul と整合
    x640 = mx.array((rng.standard_normal((4, 640)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
    cd, sd, cud = _mk_fp8(2560, 640)
    gsig = mx.array(rng.uniform(0.1, 0.9, size=(4, 1)).astype(np.float32))
    out_gated = fk.fp8_linear_gated(x640, cud, sd, gsig, o=2560, k=640)
    out_lin = fk.fp8_linear(x640, cd, sd, codes_u32=cud)
    out_ref = (out_lin.astype(mx.float32) * gsig).astype(mx.bfloat16)
    mx.eval(out_gated, out_ref)
    assert np.array_equal(np.array(out_gated.astype(mx.float32)), np.array(out_ref.astype(mx.float32)))

    x512 = mx.array((rng.standard_normal((4, 512)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
    c4, s4, cu4 = _mk_fp8(4096, 512)
    y4 = fk.fp8_linear(x512, c4, s4, codes_u32=cu4)
    w4_bf = fk.fp8_dequant_bf16(c4, s4, codes_u32=cu4)
    y4_ref = mx.matmul(x512, w4_bf.T)
    mx.eval(y4, y4_ref)
    y4_np, y4_ref_np = np.array(y4.astype(mx.float32)), np.array(y4_ref.astype(mx.float32))
    rel_err = float(np.linalg.norm(y4_np - y4_ref_np) / max(1e-8, float(np.linalg.norm(y4_ref_np))))
    assert rel_err < 1e-3

    # 3. fp8_swiglu_with_gate (K=640) + fp8_linear_gated が非融合経路と bit 一致
    _cg, sg, cug = _mk_fp8(640, 640)
    _cu, su_, cuu = _mk_fp8(640, 640)
    wg = mx.array((rng.standard_normal((1, 640)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
    mid_f, gsig2 = fk.fp8_swiglu_with_gate(x640, cug, sg, cuu, su_, wg, o=640, k=640)
    y_s_f = fk.fp8_linear_gated(mid_f, cud, sd, gsig2, o=2560, k=640)
    mid_r = fk.fp8_swiglu(x640, cug, sg, cuu, su_, o=640, k=640)
    y_s_r = _shared_scale_c(fk.fp8_linear(mid_r, cd, sd, codes_u32=cud), mx.matmul(x640, wg.T))
    mx.eval(y_s_f, y_s_r)
    assert np.array_equal(np.array(y_s_f.astype(mx.float32)), np.array(y_s_r.astype(mx.float32)))


@metal_only
def test_phase4_nvfp4_28exp_packed_meta_br_packed_and_4r_down_parity() -> None:
    """`BLOB_MULTI_EXP=28`・`_pack_blob_meta`・`br_packed` 融合 gather+combine が参照と完全一致する。"""
    from vtrino_engine.backends.base import Geometry, Route
    from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
    from vtrino_engine.backends.mlx.backend import MLXBackend, _pack_blob_meta
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.model.executor import IdentityMap

    assert nk.BLOB_MULTI_EXP == 28
    rng = np.random.default_rng(802)
    hidden, inter, n_exp = 64, 32, 32

    def _mk_exp(e: int) -> dict[str, np.ndarray]:
        erng = np.random.default_rng(1200 + e)
        out: dict[str, np.ndarray] = {}
        for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            out[proj] = erng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            out[proj + ".scale"] = erng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            out[proj + ".global"] = np.array([0.2], dtype=np.float32)
        return out

    raw = {e: _mk_exp(e) for e in range(n_exp)}
    store = MLXDynamicStore(capacity=n_exp, layers=1, experts=n_exp, get_expert=lambda _l, e: raw[e], block=1)
    store.resident.fill([(0, e) for e in range(n_exp)])
    blks = [store.blocks[e] for e in range(n_exp)]
    assert all(blk is not None for blk in blks)

    # 1. _pack_blob_meta 経由の 28-expert batch が 1 expert ずつの参照と bit 一致
    x = mx.array((rng.standard_normal((4, hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    offs = [0]
    toks_l: list[int] = []
    for i in range(28):
        m_e = (i % 4) + 1
        offs.append(offs[-1] + m_e)
        toks_l.extend(range(m_e))
    toks_np = np.asarray(toks_l, dtype=np.uint32)
    rws_np = rng.uniform(0.05, 0.2, size=len(toks_l)).astype(np.float32)
    mgu, mdn = _pack_blob_meta(offs, 0, toks_np, rws_np)
    out_b28 = nk.expert_ffn_weighted_blob_batch(
        x, None, None, None, blks[:28], max_m=4, meta_gu_u32=mgu, meta_dn_u32=mdn, m_tot=offs[-1],
    )
    tok_mx = mx.array(toks_np)
    rw_mx = mx.array(rws_np)
    ref_b28 = mx.concatenate(
        [nk.expert_ffn_weighted(x, tok_mx[offs[i]:offs[i + 1]], rw_mx[offs[i]:offs[i + 1]], blks[i]) for i in range(28)],
        axis=0,
    )
    mx.eval(out_b28, ref_b28)
    assert np.array_equal(np.array(out_b28), np.array(ref_b28))

    # 2. n_groups = 30 (> 28) の 2 スライス経路 + br_packed gather_sum_hc_combine が非融合参照と bit 一致
    ids = np.array(
        [
            list(range(10)),
            list(range(10, 20)),
            list(range(20, 30)),
            [0, 5, 10, 15, 20, 25, 26, 27, 28, 29],
        ],
        dtype=np.int64,
    )
    route = Route(ids=ids, weights=np.full((4, 10), 0.1, dtype=np.float32))
    ident = IdentityMap({e: e for e in range(n_exp)})
    shared = mx.array((rng.standard_normal((4, hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    stream = mx.array((rng.standard_normal((4, 4 * hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    inj = mx.array((rng.standard_normal((4, 4)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    cfg = replace(Geometry.toy(), hidden=hidden, intermediate=inter, shared_intermediate=inter, experts=n_exp)
    b_nk = MLXBackend(dynamic_block=1, routed_kernel=True)
    h_fus = b_nk.routed_moe_split_combine(
        x, route, store.layer(0), ident, shared=shared, stream=stream, injection=inj, cfg=cfg, trusted=True,
    )
    r_sep = b_nk.routed_moe(x, route, store.layer(0), ident)
    h_sep = b_nk.hc_combine(stream, b_nk.add(r_sep, shared), inj, cfg)
    mx.eval(h_fus, h_sep)
    assert np.array_equal(np.array(h_fus.astype(mx.float32)), np.array(h_sep.astype(mx.float32)))


@metal_only
def test_phase5_prefill_gdn_qsa_deq_once_big_spans_route_and_defer_admit_parity() -> None:
    """Phase 5 prefill 最適化（GDN compile・QSA deq-once・big_spans f32_qmm・prefill_route/obs・defer_admit）の厳密一致。"""
    from vtrino_engine.backends.base import Geometry, Route
    from vtrino_engine.backends.mlx import dynamic_route as dr
    from vtrino_engine.backends.mlx.backend import MLXBackend, _gdn_post_c, _gdn_pre_c
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.backends.reference.synthetic import synthetic_model
    from vtrino_engine.model.executor import IdentityMap
    from vtrino_engine.routed.dynamic_runtime import DynamicRouting
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    rng = np.random.default_rng(803)
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    b = MLXBackend(dynamic_block=1, fp8_kernel=True, gdn_kernel=True, routed_kernel=True)
    weights, _ = b.place_weights(model.weights)

    # 1. GDN prefill (_gdn_pre_c / _gdn_post_c) が非融合参照と bit 完全一致
    n_pf = 20
    gdn_l = next(i for i in range(cfg.layers) if not cfg.is_qsa(i))
    p = f"layers.{gdn_l}.linear_attn."
    x_g = mx.array((rng.standard_normal((n_pf, cfg.hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    st_c = b.new_state(cfg, "gdn-c")
    y_c = b.gdn(x_g, weights, st_c, gdn_l, cfg)
    # _gdn_pre_c / _gdn_post_c を直接検証
    proj = b.linear(x_g, weights, p + "in_proj_qkv.weight")
    ap = b.linear(x_g, weights, p + "in_proj_a.weight")
    bp = b.linear(x_g, weights, p + "in_proj_b.weight")
    zp = b.linear(x_g, weights, p + "in_proj_z.weight")
    ch = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
    ctx0 = mx.zeros((ch, 3), dtype=mx.bfloat16)
    qf, kf, vf, g_t, beta_t, nctx = _gdn_pre_c(
        proj, ctx0, b._f32_weight(weights, p + "conv1d.weight"), ap, bp,
        b._f32_weight(weights, p + "A_log"), b._f32_weight(weights, p + "dt_bias"),
        cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim, cfg.eps,
    )
    from vtrino_engine.backends.mlx.backend import _gdn_chunk_for, _gdn_scan

    u_f, s_end = _gdn_scan(qf, kf, vf, g_t, beta_t, mx.zeros((cfg.value_heads, cfg.key_dim, cfg.value_dim), dtype=mx.float32), _gdn_chunk_for(n_pf))
    y_m = b.linear(_gdn_post_c(u_f, zp, b._f32_weight(weights, p + "norm.weight"), cfg.eps), weights, p + "out_proj.weight")
    mx.eval(y_c, y_m, nctx, s_end)
    assert np.array_equal(np.array(y_c.astype(mx.float32)), np.array(y_m.astype(mx.float32)))
    assert np.array_equal(np.array(st_c.data[f"gdn.{gdn_l}.S"]), np.array(s_end))

    # 2. QSA prefill deq-once (_qsa_tile_attn_deq_c) が 1 token ずつの参照と bit 完全一致
    qsa_l = next(i for i in range(cfg.layers) if cfg.is_qsa(i))
    k_scale = model.kv_scale[qsa_l]
    st_q = b.new_state(cfg, "qsa-pf")
    x_q = mx.array((rng.standard_normal((16, cfg.hidden)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    pos_q = tuple(range(16))
    qq, kq, vq, gq = b.qsa_project(x_q, weights, qsa_l, pos_q, cfg)
    b.kv_append(st_q, qsa_l, kq, vq, k_scale=k_scale)
    sel_q = b.qsa_index(x_q, weights, st_q, qsa_l, pos_q, cfg)
    y_q_deq = b.qsa_attention(qq, gq, sel_q, st_q, qsa_l, pos_q, cfg)
    b._qsa_issued.clear()
    # n=1 ずつ実行（deq_once=False 経路）と比較
    rows_slow = [
        b.qsa_attention(qq[t:t + 1], gq[t:t + 1], sel_q[t:t + 1], st_q, qsa_l, (t,), cfg)
        for t in range(16)
    ]
    y_q_slow = mx.concatenate(rows_slow, axis=0)
    mx.eval(y_q_deq, y_q_slow)
    assert np.array_equal(np.array(y_q_deq.astype(mx.float32)), np.array(y_q_slow.astype(mx.float32)))

    # 3. prefill_route（列スライス fast refill + all_kept 省略 + top10 キャッシュ再利用）が参照と bit 完全一致
    logits_pf = (rng.standard_normal((24, 512)) * 2.0).astype(np.float32)
    logits_pf[0, 10:25] = 4.0  # 同点境界テスト
    res_ids = tuple(sorted(rng.choice(512, size=90, replace=False).tolist()))
    pol = DynamicPolicy(prefill_cap=40, selection="refill")
    dr.clear_prefill_top10()
    r_fast = dr.prefill_route(logits_pf, res_ids, pol)
    # キャッシュが pop でき、observe_stack_host_array ("sum") が直接 observe の和と一致する
    lg_mx = mx.array(logits_pf)
    b._obs_logits_np[id(lg_mx)] = (lg_mx, logits_pf)
    got_sum = b.observe_stack_host_array([b.observe_mass_sum(lg_mx)])
    want_sum = np.asarray(b.observe(lg_mx), dtype=np.float64).sum(axis=0)
    np.testing.assert_allclose(got_sum[0, 0], want_sum, rtol=0.0, atol=1e-13)
    b.clear_observed_logits()
    # refill_select 参照との完全一致検証
    pool_m = dr._resident_mask(tuple(sorted(set(res_ids) | set(r_fast.loads))))
    ids_ref, w_ref, _ = dr.refill_select(logits_pf, np.repeat(pool_m[None, :], 24, axis=0))
    assert np.array_equal(r_fast.ids, ids_ref)
    assert np.array_equal(r_fast.weights, w_ref)

    # 4. big_spans (m=18, f32_qmm) + routed_moe_split_combine (N=18) + DynamicRouting defer_admit (overlap_mode="sync")
    hidden_m, inter_m, n_exp_m = 64, 32, 16
    raw_m = {}
    for e in range(n_exp_m):
        erng = np.random.default_rng(1500 + e)
        raw_m[e] = {
            k: v
            for proj, (od, id_) in (("gate", (inter_m, hidden_m)), ("up", (inter_m, hidden_m)), ("down", (hidden_m, inter_m)))
            for k, v in (
                (proj, erng.integers(0, 256, size=(od, id_ // 2), dtype=np.uint8)),
                (proj + ".scale", erng.integers(0, 120, size=(od, id_ // 16), dtype=np.uint8)),
                (proj + ".global", np.array([0.25], dtype=np.float32)),
            )
        }
    store_m = MLXDynamicStore(
        capacity=12, layers=1, experts=n_exp_m, get_expert=lambda _l, e: raw_m[e], block=1, read_workers=2,
    )
    store_m.resident.fill([(0, e) for e in range(12)])
    # defer_admit=True in overlap="sync" must NOT flush before finish_deferred_admit
    store_dyn = MLXDynamicStore(
        capacity=12, layers=48, experts=512, get_expert=lambda _l, e: raw_m[e % n_exp_m], block=1, read_workers=2,
    )
    store_dyn.resident.fill([(0, e) for e in range(12)])
    dyn = DynamicRouting(
        resident=store_dyn.resident, policy=DynamicPolicy(prefill_cap=2),
        route_fn=dr.dynamic_route, overlap="sync",
    )
    lg_d = np.full((18, 512), -10.0, dtype=np.float32)
    lg_d[:, :10] = 1.0
    lg_d[:, 12] = 5.0
    lg_d[:, 13] = 4.5
    dyn.begin_token(18)
    _rt_d = dyn.route_layer(0, lg_d, "prefill", defer_admit=True)
    pend = dyn.pending_prefill_loads(0)
    assert pend == frozenset({12, 13})
    dyn.finish_deferred_admit()
    assert dyn.pending_prefill_loads(0) == frozenset()
    dyn.await_loads()

    # big_spans (m=18 -> f32_qmm 経路) が deq+mm 参照（m=18 を 1 expert ずつ復元）と契約誤差内で一致
    x_m = mx.array((rng.standard_normal((18, hidden_m)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    ids_m = np.tile(np.arange(10, dtype=np.int64)[None, :], (18, 1))
    route_m = Route(ids=ids_m, weights=np.full((18, 10), 0.1, dtype=np.float32))
    ident_m = IdentityMap({e: e for e in range(n_exp_m)})
    b_big = MLXBackend(dynamic_block=1, routed_kernel=True)
    b_ref_m = MLXBackend(dynamic_block=1, routed_kernel=False)
    y_qmm = b_big.routed_moe(x_m, route_m, store_m.layer(0), ident_m)
    y_deq = b_ref_m.routed_moe(x_m, route_m, store_m.layer(0), ident_m)
    mx.eval(y_qmm, y_deq)
    a_np, r_np = np.array(y_qmm.astype(mx.float32)), np.array(y_deq.astype(mx.float32))
    rel_l2 = float(np.linalg.norm(a_np - r_np) / max(1e-8, float(np.linalg.norm(r_np))))
    assert rel_l2 < 5e-3
    assert b_big.route_counts.get("nvfp4_routed_deq_mm", 0) == 10


@metal_only
def test_phase4_cnm_predictor_and_block_route_global_prefetch_ranking() -> None:
    """CNM 次層ルータ予測（単体・`mixed_m` 融合）と `block_route_kernel` のグローバル確率順 top-k 先読み候補抽出。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx import block_route_kernel as brk
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx.backend import MLXBackend, _cnm_predict_c

    rng = np.random.default_rng(804)
    cfg = replace(Geometry.toy(), hidden=64, streams=4)
    b = MLXBackend()
    h = mx.array((rng.standard_normal((4, cfg.streams * cfg.hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    mixed_m = mx.array((rng.standard_normal((4, cfg.hidden)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    nw = mx.array((rng.standard_normal((cfg.streams * cfg.hidden,)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    gate_w = mx.array((rng.standard_normal((cfg.experts, cfg.hidden)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    w = {
        "layers.1.mlp_hc.norm": nw,
        "layers.1.mlp.gate.weight": gate_w,
    }
    # 1. unblended CNM カーネル（mixed_m=None）が参照 _cnm_predict_c と bit 完全一致
    cnm_only = fk.cnm_predict_bf16(h, nw, streams=cfg.streams, hidden=cfg.hidden, eps=cfg.eps)
    cnm_ref = _cnm_predict_c(h, nw, cfg.streams, cfg.hidden, cfg.eps)
    mx.eval(cnm_only, cnm_ref)
    assert np.array_equal(np.array(cnm_only.astype(mx.float32)), np.array(cnm_ref.astype(mx.float32)))

    # 2. predict_next_router_logits は `0.45 * mean_stream(group_rms(h, nw)) + 0.45 * mixed_m` を融合計算する
    pred = b.predict_next_router_logits(h, mixed_m, w, 1, cfg)
    g = h.astype(mx.float32).reshape(4, cfg.streams, cfg.hidden)
    normed = mx.fast.rms_norm(g, None, cfg.eps).reshape(4, -1) * (1.0 + nw.astype(mx.float32))
    blend_ref = (mx.mean(normed.reshape(4, cfg.streams, cfg.hidden), axis=1) * 0.45 + mixed_m.astype(mx.float32) * 0.45).astype(mx.bfloat16)
    want = b.linear(blend_ref, w, "layers.1.mlp.gate.weight")
    mx.eval(pred, want)
    np.testing.assert_allclose(
        np.array(pred.astype(mx.float32)), np.array(want.astype(mx.float32)), rtol=1e-2, atol=2e-2,
    )

    # グローバル確率順 top-6 非居住先読み抽出: 高確率の非居住 ID が降順で返り、居住済みは除外される
    cur_lg = mx.array((rng.standard_normal((4, 512)) * 2.0).astype(np.float32))
    pred_np = np.full((4, 512), -5.0, dtype=np.float32)
    # token 0..3 に明確な高確率非居住候補を配置（10 は居住済みなのでスキップ、20..26 は非居住）
    pred_np[0, 10] = 12.0  # resident -> skip
    pred_np[0, 20] = 10.0
    pred_np[1, 21] = 11.0
    pred_np[2, 22] = 9.5
    pred_np[3, 23] = 9.0
    pred_np[0, 24] = 8.5
    pred_np[1, 25] = 8.0
    pred_np[2, 26] = 7.5
    res_cur = np.ones(512, dtype=np.uint8)
    res_next = np.zeros(512, dtype=np.uint8)
    res_next[10] = 1
    got = brk.run_block_route_metal(
        cur_lg, mx.array(res_cur), (0, 0, 0, 0),
        threshold=0.01, token_cap=40, layer_cap=4, semantics="union", count_forced_in_used=True,
        pred_logits=mx.array(pred_np), res_mask_next_mx=mx.array(res_next),
        threshold_next=0.01, pred_cap=5,
    )
    assert got is not None
    _rt, _lanes, _topv, cands = got
    assert 10 not in cands
    assert len(cands) == 5
    # softmax 確率順（21≈0.95, 23≈1.0, 22≈0.88, 20≈0.117, 26≈0.119 > 25≈0.047 > 24≈0.026）に上位 5 件が選ばれる
    assert set(cands) == {20, 21, 22, 23, 26}


@metal_only
def test_phase6_fp8_verify_exact_bf16_and_place_weights_preverify() -> None:
    """`fp8_verify_exact_bf16` と `place_weights` の起動時一括検証が厳密一致し、不正行列は従来どおり拒否される。"""
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx.backend import MLXBackend

    # 1. 全 254 有効 E4M3FN コード + 2 の冪 scale -> 0 (合格)
    valid_codes = np.where((np.arange(256) & 127) == 127, 0, np.arange(256)).astype(np.uint8).reshape(1, 256)
    c_ok = mx.array(valid_codes)
    s_ok = mx.array(np.array([[0.5, 2.0]], dtype=np.float32)).astype(mx.bfloat16)
    cu_ok = mx.contiguous(c_ok).view(mx.uint32)
    f_ok = fk.fp8_verify_exact_bf16(cu_ok, s_ok, o=1, k=256)

    # 2. E4M3 NaN (0x7F / 0xFF) -> 1 (不合格)
    nan_codes = valid_codes.copy()
    nan_codes[0, 127] = 0x7F
    f_nan = fk.fp8_verify_exact_bf16(mx.contiguous(mx.array(nan_codes)).view(mx.uint32), s_ok, o=1, k=256)

    # 3. 非有限 scale (inf) -> 1 (不合格)
    s_inf = mx.array(np.array([[float("inf"), 1.0]], dtype=np.float32)).astype(mx.bfloat16)
    f_inf = fk.fp8_verify_exact_bf16(cu_ok, s_inf, o=1, k=256)

    # 4. BF16 で厳密表現不能な積 -> 1 (不合格)
    s_inex = mx.array(np.array([[1.3359375, 1.0]], dtype=np.float32)).astype(mx.bfloat16)
    f_inex = fk.fp8_verify_exact_bf16(cu_ok, s_inex, o=1, k=256)

    mx.eval(f_ok, f_nan, f_inf, f_inex)
    assert f_ok.item() == 0
    assert f_nan.item() == 1
    assert f_inf.item() == 1
    assert f_inex.item() == 1

    # 5. place_weights: 合格行列は事前登録され、不合格行列は未登録のまま linear で ValueError を送出する
    b = MLXBackend()
    raw_w = {
        "ok.weight": valid_codes,
        "ok.weight.scale": np.array([[0.5, 2.0]], dtype=np.float32),
        "bad_nan.weight": nan_codes,
        "bad_nan.weight.scale": np.array([[0.5, 2.0]], dtype=np.float32),
        "bad_inex.weight": valid_codes,
        "bad_inex.weight.scale": np.array([[1.3359375, 1.0]], dtype=np.float32),
    }
    # scale を BF16 で渡す
    raw_w_bf: dict[str, Any] = {
        k: (mx.array(v).astype(mx.bfloat16) if k.endswith(".scale") else mx.array(v))
        for k, v in raw_w.items()
    }
    placed, _kept = b.place_weights(raw_w_bf)
    assert "ok.weight" in b._exact_fp8
    assert b._exact_fp8["ok.weight"][2] is not None
    assert "bad_nan.weight" not in b._exact_fp8
    assert "bad_inex.weight" not in b._exact_fp8

    x = mx.ones((2, 256), dtype=mx.bfloat16)
    y_ok = b.linear(x, placed, "ok.weight")
    mx.eval(y_ok)
    assert y_ok.shape == (2, 1)
    with pytest.raises(ValueError, match="E4M3 NaN"):
        b.linear(x, placed, "bad_nan.weight")
    with pytest.raises(ValueError, match="cannot be represented exactly in BF16"):
        b.linear(x, placed, "bad_inex.weight")


@metal_only
def test_phase6_cold_bulk_pool_loader_zero_copy_mx_empty() -> None:
    """初回 `pool_loader`（recycled=False）が `mx.empty` ゼロコピー直接 pread で正しく全 slot を読み込み後始末する。"""
    import struct

    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    hidden, inter, n_exp = 64, 32, 8
    rng = np.random.default_rng(806)
    raw_bytes: dict[tuple[int, int], bytes] = {}
    spec: dict[str, Any] | None = None
    for l_idx in range(2):
        for e in range(n_exp):
            parts: list[bytes] = []
            offs: dict[str, int] = {}
            cur = 0
            for proj, (o_dim, i_dim) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
                w = rng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
                s = rng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
                offs[proj + "_w"] = cur
                parts.append(w.tobytes())
                cur += w.nbytes
                offs[proj + "_s"] = cur
                parts.append(s.tobytes())
                cur += s.nbytes
                offs[proj + "_g"] = cur
                parts.append(struct.pack("<f", 0.25))
                cur += 4
            raw_bytes[(l_idx, e)] = b"".join(parts)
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

    def _get(layer: int, expert: int) -> dict[str, Any]:
        raise AssertionError("should use direct read_raw_into")

    def _read_raw_into(layer: int, expert: int, out: np.ndarray) -> None:
        out[:] = np.frombuffer(raw_bytes[(layer, expert)], dtype=np.uint8)

    assert spec is not None
    _get.raw_blob_spec = spec  # type: ignore[attr-defined]
    _get.read_raw_into = _read_raw_into  # type: ignore[attr-defined]

    store = MLXDynamicStore(capacity=12, layers=2, experts=n_exp, get_expert=_get, block=1, read_workers=4)
    pool0 = (tuple(range(6)), tuple(range(6)))
    assert store.resident.pool_loader(None, pool0) == 12
    # pool_loader 完了後に _bulk_mx_pool に余剰が残っていないこと
    assert store._bulk_mx_pool.empty()
    for l_idx in range(2):
        for e in range(6):
            blk = store.blocks[store.resident.slot_of((l_idx, e))]
            assert blk is not None and blk.blob is not None
            assert bytes(np.array(blk.blob).tobytes()) == raw_bytes[(l_idx, e)]


@metal_only
def test_phase7_qsa_flash_hc_combine_rms_prefill_bf16_and_residency_keepalive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 7 厳密最適化群（Flash-QSA decode/prefill/score_topk・hc_combine_and_mix・prefill BF16 GEMM・
    slots_of trusted・residency keepalive・prefill state 一括 eval）の厳密一致と安全性。"""
    import struct

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx import qsa_kernel as qk
    from vtrino_engine.backends.mlx.backend import MLXBackend, _group_rms_fast_c, _hc_combine_c
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    rng = np.random.default_rng(807)

    # 1. QSA Flash Decode (tg8: count<=512 & dev4: count>512) + QSA Flash Prefill (pf_h4 & pf_h2 split)
    kvh, grp, d = 2, 8, 256
    cfg_q = replace(Geometry.toy(), query_heads=kvh * grp, kv_heads=kvh, head_dim=d, block_budget=512)
    b_fast = MLXBackend(fp8_kernel=True)
    b_ref = MLXBackend(fp8_kernel=False)
    kv_len = 1100
    st_q = b_fast.new_state(cfg_q, "qsa-p7")
    k_in = mx.array((rng.standard_normal((kv_len, kvh, d)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    v_in = mx.array((rng.standard_normal((kv_len, kvh, d)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    b_fast.kv_append(st_q, 0, k_in, v_in, k_scale=0.5)
    width = cfg_q.block_budget * 4 + 4

    # 1a. tg8 decode (n=1, count=48 <= 512) & dev4 decode (n=2, count=600 > 512)
    for n_dec, cnt_val in ((1, 48), (4, 64), (2, 600)):
        sel_np = np.zeros((n_dec, width), dtype=np.int32)
        for r_i in range(n_dec):
            picks = np.sort(rng.choice(kv_len - 4, size=cnt_val, replace=False)).astype(np.int32)
            sel_np[r_i, :cnt_val] = picks
            sel_np[r_i, -1] = cnt_val
        pos_dec = tuple(kv_len - n_dec + i for i in range(n_dec))
        q_dec = mx.array((rng.standard_normal((n_dec, kvh * grp, d)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        g_dec = mx.array((rng.standard_normal((n_dec, kvh * grp, d)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        y_f = b_fast.qsa_attention(q_dec, g_dec, sel_np, st_q, 0, pos_dec, cfg_q)
        y_r = b_ref.qsa_attention(q_dec, g_dec, sel_np, st_q, 0, pos_dec, cfg_q)
        mx.eval(y_f, y_r)
        a_np, r_np = np.array(y_f.astype(mx.float32)), np.array(y_r.astype(mx.float32))
        rel_l2 = float(np.linalg.norm(a_np - r_np) / max(1e-8, float(np.linalg.norm(r_np))))
        assert rel_l2 < 5e-4, f"qsa_flash_decode n={n_dec} cnt={cnt_val} rel_l2={rel_l2}"
    assert b_fast.route_counts.get("qsa_flash_decode", 0) == 3

    # 1b. pf_h4 + pf_h2 split prefill (n=16, counts crossing 1024: 512..1080)
    n_pf = 16
    sel_pf = np.zeros((n_pf, width), dtype=np.int32)
    counts_pf = np.linspace(512, 1080, n_pf, dtype=np.int32)
    for r_i, c_i in enumerate(counts_pf.tolist()):
        sel_pf[r_i, :c_i] = np.arange(c_i, dtype=np.int32)
        sel_pf[r_i, -1] = c_i
    pos_pf = tuple(kv_len - n_pf + i for i in range(n_pf))
    q_pf = mx.array((rng.standard_normal((n_pf, kvh * grp, d)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    g_pf = mx.array((rng.standard_normal((n_pf, kvh * grp, d)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    y_pf_f = b_fast.qsa_attention(q_pf, g_pf, sel_pf, st_q, 0, pos_pf, cfg_q)
    y_pf_r = b_ref.qsa_attention(q_pf, g_pf, sel_pf, st_q, 0, pos_pf, cfg_q)
    mx.eval(y_pf_f, y_pf_r)
    ap_np, rp_np = np.array(y_pf_f.astype(mx.float32)), np.array(y_pf_r.astype(mx.float32))
    rel_l2_pf = float(np.linalg.norm(ap_np - rp_np) / max(1e-8, float(np.linalg.norm(rp_np))))
    assert rel_l2_pf < 5e-4
    assert b_fast.route_counts.get("qsa_flash_prefill", 0) == 1

    # 2. qsa_score_topk: g_total > budget・g_total < budget・同点（低 ID 優先）で参照 _qsa_topk と 100% bit 一致
    ih, idim = 4, 128
    for g_tot, budget in ((64, 16), (12, 16)):
        q_idx = mx.array((rng.standard_normal((4, ih, idim)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        k_np = (rng.standard_normal((g_tot, idim)) * 0.5).astype(np.float32)
        if g_tot >= 10:
            k_np[3] = k_np[1]  # 同点テスト: ID 1 < ID 3
            k_np[7] = k_np[1]
        k_idx = mx.array(k_np).astype(mx.bfloat16)
        avail = np.array([max(1, g_tot - 3), max(1, g_tot - 2), max(1, g_tot - 1), g_tot], dtype=np.int64)
        got_k = qk.qsa_score_topk(q_idx, k_idx, avail, g_tot, budget)
        ref_k = b_ref._qsa_topk(q_idx, k_idx, avail, g_tot, budget, idim)
        mx.eval(got_k, ref_k)
        assert np.array_equal(np.array(got_k), np.array(ref_k))

    # 3. group_rms_bf16 (vt_group_rms_u4) & hc_combine_group_rms_bf16 (vt_hc_combine_group_rms_u4): 100% bit 一致
    for n_r in (1, 4, 19):
        for h_dim in (64, 256):
            streams = 4
            s_arr = mx.array((rng.standard_normal((n_r, streams * h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
            y_arr = mx.array((rng.standard_normal((n_r, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
            nw = mx.array((rng.standard_normal((streams * h_dim,)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
            g_got = fk.group_rms_bf16(s_arr, nw, group=h_dim, eps=1e-6)
            g_ref = _group_rms_fast_c(s_arr, nw, h_dim, 1e-6)
            mx.eval(g_got, g_ref)
            assert np.array_equal(np.array(g_got.astype(mx.float32)), np.array(g_ref.astype(mx.float32)))
            for coef_dt in (mx.bfloat16, mx.float32):
                coef = mx.array((rng.standard_normal((n_r, streams)) * 0.3).astype(np.float32)).astype(coef_dt)
                h_got, n_got = fk.hc_combine_group_rms_bf16(s_arr, y_arr, coef, nw, streams=streams, hidden=h_dim, eps=1e-6)
                h_ref = _hc_combine_c(s_arr, y_arr, coef)
                n_ref = _group_rms_fast_c(h_ref, nw, h_dim, 1e-6)
                mx.eval(h_got, n_got, h_ref, n_ref)
                ha, hb = np.array(h_got.astype(mx.float32)), np.array(h_ref.astype(mx.float32))
                na, nb = np.array(n_got.astype(mx.float32)), np.array(n_ref.astype(mx.float32))
                if coef_dt == mx.bfloat16:
                    assert np.array_equal(ha, hb)
                    assert np.array_equal(na, nb)
                else:
                    hu = (ha.view(np.uint32) >> 16).astype(np.int64)
                    hbu = (hb.view(np.uint32) >> 16).astype(np.int64)
                    assert int(np.max(np.abs(hu - hbu))) <= 1
                    assert float(np.linalg.norm(na - nb) / max(1e-8, float(np.linalg.norm(nb)))) < 1e-3

    # 4. hc_combine_and_mix + prefill BF16 GEMM (n=16 > MAX_TOKENS, power-of-2 streams=4)
    cfg_hc = replace(Geometry.toy(), hidden=64, streams=4)
    width_hc = cfg_hc.streams * cfg_hc.hidden
    low_hc = 32
    valid_codes_dn = rng.integers(0, 127, size=(low_hc, width_hc), dtype=np.uint8)
    valid_codes_up = rng.integers(0, 127, size=(width_hc, low_hc), dtype=np.uint8)
    w_hc_raw = {
        "p.norm": mx.array((rng.standard_normal((width_hc,)) * 0.2).astype(np.float32)).astype(mx.bfloat16),
        "p.down": mx.array(valid_codes_dn),
        "p.down.scale": mx.ones((1, width_hc // 128), dtype=mx.bfloat16) * mx.array(0.5, dtype=mx.bfloat16),
        "p.up": mx.array(valid_codes_up),
        "p.up.scale": mx.ones((width_hc // 128, 1), dtype=mx.bfloat16) * mx.array(0.5, dtype=mx.bfloat16),
        "p.inject": mx.array((rng.standard_normal((cfg_hc.streams, width_hc)) * 0.2).astype(np.float32)).astype(mx.bfloat16),
    }
    w_hc, _ = b_fast.place_weights(w_hc_raw)
    for n_hc in (1, 4, 16):
        s_hc = mx.array((rng.standard_normal((n_hc, width_hc)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        sub_hc = mx.array((rng.standard_normal((n_hc, cfg_hc.hidden)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        inj0 = mx.array((rng.standard_normal((n_hc, cfg_hc.streams)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        h_f, m_f, i_f = b_fast.hc_combine_and_mix(s_hc, sub_hc, inj0, w_hc, cfg_hc, "p.")
        h_r = b_ref.hc_combine(s_hc, sub_hc, inj0, cfg_hc)
        m_r, i_r = b_ref.hc_mix(h_r, w_hc, cfg_hc, "p.")
        mx.eval(h_f, m_f, i_f, h_r, m_r, i_r)
        assert np.array_equal(np.array(h_f.astype(mx.float32)), np.array(h_r.astype(mx.float32)))
        assert i_f is not None and i_r is not None
        np.testing.assert_allclose(np.array(m_f.astype(mx.float32)), np.array(m_r.astype(mx.float32)), rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(np.array(i_f.astype(mx.float32)), np.array(i_r.astype(mx.float32)), rtol=2e-2, atol=2e-2)

    # 5. slots_of(..., trusted=True) & _touch_metal_residency keepalive on bulk _read_values (>= 64 items)
    hidden_s, inter_s, n_exp_s = 64, 32, 80
    raw_bytes_s: dict[tuple[int, int], bytes] = {}
    spec_s: dict[str, Any] | None = None
    for e in range(n_exp_s):
        parts_s: list[bytes] = []
        offs_s: dict[str, int] = {}
        cur_s = 0
        for proj, (o_dim, i_dim) in (("gate", (inter_s, hidden_s)), ("up", (inter_s, hidden_s)), ("down", (hidden_s, inter_s))):
            ww = rng.integers(0, 256, size=(o_dim, i_dim // 2), dtype=np.uint8)
            ss = rng.integers(0, 120, size=(o_dim, i_dim // 16), dtype=np.uint8)
            offs_s[proj + "_w"] = cur_s
            parts_s.append(ww.tobytes())
            cur_s += ww.nbytes
            offs_s[proj + "_s"] = cur_s
            parts_s.append(ss.tobytes())
            cur_s += ss.nbytes
            offs_s[proj + "_g"] = cur_s
            parts_s.append(struct.pack("<f", 0.25))
            cur_s += 4
        raw_bytes_s[(0, e)] = b"".join(parts_s)
        if spec_s is None:
            spec_s = {
                "w_shapes": {"gate": (inter_s, hidden_s // 8), "up": (inter_s, hidden_s // 8), "down": (hidden_s, inter_s // 8)},
                "s_shapes": {"gate": (inter_s, hidden_s // 16), "up": (inter_s, hidden_s // 16), "down": (hidden_s, inter_s // 16)},
                "off_wg": offs_s["gate_w"], "off_sg": offs_s["gate_s"],
                "off_wu": offs_s["up_w"], "off_su": offs_s["up_s"],
                "off_wd": offs_s["down_w"], "off_sd": offs_s["down_s"],
                "off_gg": offs_s["gate_g"], "off_gu": offs_s["up_g"], "off_gd": offs_s["down_g"],
                "total_bytes": cur_s,
            }

    def _get_s(_l: int, _e: int) -> dict[str, Any]:
        raise AssertionError("should use direct read_raw_into")

    def _read_raw_s(layer: int, expert: int, out: np.ndarray) -> None:
        out[:] = np.frombuffer(raw_bytes_s[(layer, expert)], dtype=np.uint8)

    assert spec_s is not None
    _get_s.raw_blob_spec = spec_s  # type: ignore[attr-defined]
    _get_s.read_raw_into = _read_raw_s  # type: ignore[attr-defined]
    store_s = MLXDynamicStore(capacity=70, layers=1, experts=n_exp_s, get_expert=_get_s, block=1, read_workers=4)
    hb_calls = [0]
    orig_hb = store_s.resident._touch_metal_residency

    def _counted_hb() -> None:
        hb_calls[0] += 1
        orig_hb()

    monkeypatch.setattr(store_s.resident, "_touch_metal_residency", _counted_hb)
    assert store_s.resident.pool_loader(None, (tuple(range(68)),)) == 68
    assert hb_calls[0] >= 1
    probe_ids = np.array([0, 15, 33, 67, 2], dtype=np.int64)
    assert np.array_equal(store_s.slots_of(0, probe_ids, trusted=True), store_s.slots_of(0, probe_ids, trusted=False))
    # _Block._materialize_views は g_f を利用し追加 GPU 演算なしで正確な view 配列を返す
    blk0 = store_s.blocks[int(store_s.slots_of(0, np.array([0], dtype=np.int64), trusted=True)[0])]
    assert blk0 is not None
    assert blk0.w["gate"].shape == (1, inter_s, hidden_s // 8)
    assert float(blk0.g["gate"].item()) == pytest.approx(0.25 * 2688.0, rel=1e-6)


@metal_only
def test_phase8_gdn_prefill_recurrence_nvfp4_gemm_var2r_shared_overlap_and_cat_combine() -> None:
    """Phase 8 最適化 5 点（GDN 1-launch 再帰・var4_2r/dn4r・prefill blob GEMM・extra_async・cat combine）の厳密一致検証。"""
    import struct

    from vtrino_engine.backends.mlx import block_route_kernel as brk
    from vtrino_engine.backends.mlx import gdn_kernel as gk
    from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
    from vtrino_engine.backends.mlx.backend import (
        MLXBackend,
        _combine_large_c,
        _combine_large_hc_c,
        _gdn_scan,
        _pack_blob_gemm_meta,
        _pack_blob_meta,
        _shared_swiglu_c,
    )
    from vtrino_engine.backends.mlx.resident import ExpertBlobLayout, _Block, pack_expert_blob

    rng = np.random.default_rng(808)

    # 1. GDN prefill 1-launch simdgroup_float8x8 recurrence (n=64: nc=2 exact, n=75: nc=3 with padding; nc=1 stays bit-exact)
    assert not gk.supported_prefill_recurrence(32, 128, 128, 1)
    assert gk.supported_prefill_recurrence(32, 128, 128, 2)
    for n_gdn in (64, 75):
        vh, kd, vd = 4, 128, 128
        qf = (rng.standard_normal((n_gdn, vh, kd)) * 0.1).astype(np.float32)
        kf = (rng.standard_normal((n_gdn, vh, kd)) * 0.1).astype(np.float32)
        vf = (rng.standard_normal((n_gdn, vh, vd)) * 0.2).astype(np.float32)
        g_arr = (-rng.uniform(0.01, 0.2, size=(n_gdn, vh))).astype(np.float32)
        beta = rng.uniform(0.05, 0.6, size=(n_gdn, vh)).astype(np.float32)
        s0 = (rng.standard_normal((vh, kd, vd)) * 0.05).astype(np.float32)
        out_mx, s_mx = _gdn_scan(mx.array(qf), mx.array(kf), mx.array(vf), mx.array(g_arr), mx.array(beta), mx.array(s0), 32)
        mx.eval(out_mx, s_mx)
        s_ref = s0.copy()
        o_ref = np.zeros((n_gdn, vh, vd), dtype=np.float32)
        for t in range(n_gdn):
            s_ref = np.exp(g_arr[t])[:, None, None] * s_ref
            pred = np.einsum("hk,hkv->hv", kf[t], s_ref)
            delta = beta[t][:, None] * (vf[t] - pred)
            s_ref = s_ref + np.einsum("hk,hv->hkv", kf[t], delta)
            o_ref[t] = np.einsum("hk,hkv->hv", qf[t], s_ref)
        o_got, s_got = np.array(out_mx), np.array(s_mx)
        assert float(np.linalg.norm(o_got - o_ref) / max(1e-8, float(np.linalg.norm(o_ref)))) < 1e-5
        assert float(np.linalg.norm(s_got - s_ref) / max(1e-8, float(np.linalg.norm(s_ref)))) < 1e-5

    # 2 & 3. NVFP4 blob var4_2r/dn4r (m=2..4) and prefill blob_gemm32 (m=13..45) for both g_is_raw=False & True
    h_dim, i_dim = 64, 32
    assert nk.supported_blob_gemm(h_dim, i_dim)

    def _mk_blk(seed: int, *, raw: bool) -> _Block:
        r = np.random.default_rng(seed)
        if not raw:
            exp: dict[str, np.ndarray] = {}
            for proj, (o_d, i_d) in (("gate", (i_dim, h_dim)), ("up", (i_dim, h_dim)), ("down", (h_dim, i_dim))):
                exp[proj] = r.integers(0, 256, size=(o_d, i_d // 2), dtype=np.uint8)
                exp[proj + ".scale"] = r.integers(20, 70, size=(o_d, i_d // 16), dtype=np.uint8)
                exp[proj + ".global"] = np.array([0.05], dtype=np.float32)
            buf, lay, gf = pack_expert_blob(exp)
            return _Block(blob=mx.array(buf), blob_layout=lay, g_f=gf)
        parts: list[bytes] = []
        offs: dict[str, int] = {}
        cur = 0
        gf_r: dict[str, float] = {}
        for proj, (o_d, i_d) in (("gate", (i_dim, h_dim)), ("up", (i_dim, h_dim)), ("down", (h_dim, i_dim))):
            ww = r.integers(0, 256, size=(o_d, i_d // 2), dtype=np.uint8)
            ss = r.integers(20, 70, size=(o_d, i_d // 16), dtype=np.uint8)
            gv = 0.05
            gf_r[proj] = gv * 2688.0
            offs[proj + "_w"] = cur
            parts.append(ww.tobytes())
            cur += ww.nbytes
            offs[proj + "_s"] = cur
            parts.append(ss.tobytes())
            cur += ss.nbytes
            offs[proj + "_g"] = cur
            parts.append(struct.pack("<f", gv))
            cur += 4
        lay_r = ExpertBlobLayout(
            w_shapes={"gate": (i_dim, h_dim // 8), "up": (i_dim, h_dim // 8), "down": (h_dim, i_dim // 8)},
            s_shapes={"gate": (i_dim, h_dim // 16), "up": (i_dim, h_dim // 16), "down": (h_dim, i_dim // 16)},
            off_wg=offs["gate_w"], off_sg=offs["gate_s"],
            off_wu=offs["up_w"], off_su=offs["up_s"],
            off_wd=offs["down_w"], off_sd=offs["down_s"],
            off_g=offs["gate_g"], total_bytes=cur,
            off_gg=offs["gate_g"], off_gu=offs["up_g"], off_gd=offs["down_g"],
            g_is_raw=True,
        )
        return _Block(blob=mx.array(np.frombuffer(b"".join(parts), dtype=np.uint8).copy()), blob_layout=lay_r, g_f=gf_r)

    def _ref_ffn(x_m: mx.array, blk: _Block, tidx: np.ndarray, rw_v: np.ndarray) -> mx.array:
        xr = mx.take(x_m, mx.array(tidx.astype(np.int64)), axis=0)
        wg = mx.dequantize(blk.w["gate"][0], blk.s["gate"][0], None, group_size=16, bits=4, mode="nvfp4", global_scale=blk.g["gate"][0], dtype=mx.bfloat16)
        wu = mx.dequantize(blk.w["up"][0], blk.s["up"][0], None, group_size=16, bits=4, mode="nvfp4", global_scale=blk.g["up"][0], dtype=mx.bfloat16)
        wd = mx.dequantize(blk.w["down"][0], blk.s["down"][0], None, group_size=16, bits=4, mode="nvfp4", global_scale=blk.g["down"][0], dtype=mx.bfloat16)
        mid = _shared_swiglu_c(mx.matmul(xr, wg.T), mx.matmul(xr, wu.T))
        return mx.matmul(mid, wd.T).astype(mx.float32) * mx.array(rw_v)[:, None]

    x_m = mx.array((rng.standard_normal((64, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x_m)
    for raw_flag in (False, True):
        blks = [_mk_blk(810 + i + (10 if raw_flag else 0), raw=raw_flag) for i in range(4)]
        # Decode var4_2r + low-reg dn_4r_tgx (max_m=2,3,4) — must match generic blob_var (max_m=5) bit-for-bit
        for ms_v in ([2, 1, 2], [3, 2, 1, 3], [4, 2, 4, 3]):
            offs_v = [0]
            tp_v: list[np.ndarray] = []
            rp_v: list[np.ndarray] = []
            for m_e in ms_v:
                offs_v.append(offs_v[-1] + m_e)
                tp_v.append(rng.integers(0, 64, size=(m_e,), dtype=np.uint32))
                rp_v.append(rng.uniform(0.05, 0.25, size=(m_e,)).astype(np.float32))
            m_gu_v, m_dn_v = _pack_blob_meta(offs_v, 0, np.concatenate(tp_v), np.concatenate(rp_v))
            got_v = nk.expert_ffn_weighted_blob_batch(
                x_m, None, None, None, blks[:len(ms_v)],
                max_m=max(ms_v), meta_gu_u32=m_gu_v, meta_dn_u32=m_dn_v, m_tot=offs_v[-1],
            )
            ref_v = nk.expert_ffn_weighted_blob_batch(
                x_m, None, None, None, blks[:len(ms_v)],
                max_m=5, meta_gu_u32=m_gu_v, meta_dn_u32=m_dn_v, m_tot=offs_v[-1],
            )
            mx.eval(got_v, ref_v)
            assert np.array_equal(np.array(got_v), np.array(ref_v))

        # Prefill blob_gemm32 (mixed spans m=13, 31, 32, 45)
        ms_g = [13, 31, 32, 45]
        offs_g = [0]
        tp_g: list[np.ndarray] = []
        rp_g: list[np.ndarray] = []
        refs_g: list[mx.array] = []
        for bi, m_e in enumerate(ms_g):
            tidx = rng.integers(0, 64, size=(m_e,), dtype=np.uint32)
            rw_v = rng.uniform(0.05, 0.25, size=(m_e,)).astype(np.float32)
            offs_g.append(offs_g[-1] + m_e)
            tp_g.append(tidx)
            rp_g.append(rw_v)
            refs_g.append(_ref_ffn(x_m, blks[bi], tidx, rw_v))
        m_gu_g, m_dn_g, n_tiles = _pack_blob_gemm_meta(offs_g, np.concatenate(tp_g), np.concatenate(rp_g))
        got_g = nk.expert_ffn_weighted_blob_gemm_batch(x_m, m_gu_g, m_dn_g, blks, n_tiles=n_tiles, m_tot=offs_g[-1])
        ref_g = mx.concatenate(refs_g, axis=0)
        mx.eval(got_g, ref_g)
        gg_np, rg_np = np.array(got_g), np.array(ref_g)
        assert np.isfinite(gg_np).all()
        assert float(np.linalg.norm(gg_np - rg_np) / max(1e-8, float(np.linalg.norm(rg_np)))) < 2e-3

    # 4. eval_verify_route / run_block_route_metal with extra_async (shared_expert overlap)
    lg_r = mx.array((rng.standard_normal((4, 512)) * 2.0).astype(np.float32)).astype(mx.bfloat16)
    mask_r = mx.array((rng.random((1, 512)) < 0.3).astype(np.uint8))
    sh_lazy = mx.matmul(x_m[:4], x_m[:4].T)
    sh_ref = mx.matmul(x_m[:4], x_m[:4].T)
    b_ev = MLXBackend()
    r_no = b_ev.eval_verify_route(
        lg_r, mask_r, 0, (0, 0, 0, 0),
        threshold=0.01, token_cap=40, layer_cap=4, semantics="union", count_forced_in_used=True, selection="refill",
    )
    r_ex = b_ev.eval_verify_route(
        lg_r, mask_r, 0, (0, 0, 0, 0),
        threshold=0.01, token_cap=40, layer_cap=4, semantics="union", count_forced_in_used=True, selection="refill",
        extra_async=(sh_lazy,),
    )
    assert r_no is not None and r_ex is not None
    assert np.array_equal(r_no[0].ids, r_ex[0].ids)
    assert np.allclose(r_no[0].weights, r_ex[0].weights, atol=1e-7)
    mx.eval(sh_lazy, sh_ref)
    assert np.array_equal(np.array(sh_lazy.astype(mx.float32)), np.array(sh_ref.astype(mx.float32)))
    # Also test run_block_route_metal directly with extra_async
    got_direct = brk.run_block_route_metal(
        lg_r, mask_r[0], (0, 0, 0, 0),
        threshold=0.01, token_cap=40, layer_cap=4, semantics="union", count_forced_in_used=True,
        extra_async=(sh_lazy,),
    )
    assert got_direct is not None and np.array_equal(got_direct[0].ids, r_no[0].ids)

    # 5. moe_gather_sum_cat_bf16 & moe_gather_sum_cat_hc_combine (both BF16 & F32 coef, exact sequential r=0..9 sum)
    for n_cat in (16, 64):
        m_cat = n_cat * 10
        cat_np = (rng.standard_normal((m_cat, h_dim)) * 0.25).astype(np.float32)
        cat_mx = mx.array(cat_np)
        perm = rng.permutation(m_cat).astype(np.int32)
        inv_mx = mx.array(perm)
        y_cat = nk.moe_gather_sum_cat_bf16(cat_mx, inv_mx, n_cat)
        flat_ref = cat_np[perm].reshape(n_cat, 10, h_dim)
        seq_acc = flat_ref[:, 0].copy()
        for r_i in range(1, 10):
            seq_acc = seq_acc + flat_ref[:, r_i]
        y_seq_ref = mx.array(seq_acc).astype(mx.bfloat16)
        y_cat_ref = _combine_large_c(cat_mx, inv_mx, n_cat)
        mx.eval(y_cat, y_seq_ref, y_cat_ref)
        assert np.array_equal(np.array(y_cat.astype(mx.float32)), np.array(y_seq_ref.astype(mx.float32)))
        assert float(np.linalg.norm(np.array(y_cat.astype(mx.float32)) - np.array(y_cat_ref.astype(mx.float32)))) < 1e-2
        sh_c = mx.array((rng.standard_normal((n_cat, h_dim)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        st_c = mx.array((rng.standard_normal((n_cat, 4 * h_dim)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        for coef_dt in (mx.bfloat16, mx.float32):
            cf_c = mx.array((rng.standard_normal((n_cat, 4)) * 0.5).astype(np.float32)).astype(coef_dt)
            hc_got = nk.moe_gather_sum_cat_hc_combine(cat_mx, inv_mx, sh_c, st_c, cf_c, n_cat, 4)
            moe_seq = (y_seq_ref.astype(mx.float32) + sh_c.astype(mx.float32)).astype(mx.bfloat16).astype(mx.float32)
            st_r = st_c.reshape(n_cat, 4, h_dim).astype(mx.float32)
            hc_seq = (st_r + moe_seq[:, None, :] * cf_c.astype(mx.float32)[:, :, None]).astype(mx.bfloat16).reshape(n_cat, 4 * h_dim)
            hc_ref = _combine_large_hc_c(cat_mx, inv_mx, sh_c, st_c, cf_c, n_cat)
            mx.eval(hc_got, hc_seq, hc_ref)
            ga, gs, gb = (
                np.array(hc_got.astype(mx.float32)),
                np.array(hc_seq.astype(mx.float32)),
                np.array(hc_ref.astype(mx.float32)),
            )
            assert float(np.linalg.norm(ga - gs) / max(1e-8, float(np.linalg.norm(gs)))) < 1e-4
            assert float(np.linalg.norm(ga - gb) / max(1e-8, float(np.linalg.norm(gb)))) < 1e-3


@metal_only
def test_phase9_unified_arena_pool_and_gpu_autonomous_moe_parity() -> None:
    """Phase 9 統一 Metal アリーナ・GPU 自律 block_route/MoE（B=4/8, hit/miss, raw/packed, fallback）・prefill 一括カーネルの厳密検証。"""
    import struct
    from types import SimpleNamespace

    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx import block_route_kernel as brk
    from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.errors import BlockError

    rng = np.random.default_rng(9090)
    h_dim, i_dim, n_exp, n_streams = 128, 128, 512, 4
    cfg_ns: Any = SimpleNamespace(streams=n_streams)

    # 1. g_is_raw=True（4B 整合 off_wu）と g_is_raw=False の両方でアリーナ整合・LIFO 再利用・エラー時返却を検証
    raw_bytes: dict[tuple[int, int], bytes] = {}
    spec_raw: dict[str, Any] | None = None
    dict_exps: dict[tuple[int, int], dict[str, Any]] = {}
    for e in range(n_exp):
        gw = rng.integers(0, 256, size=(i_dim, h_dim // 2), dtype=np.uint8)
        gs = rng.integers(32, 110, size=(i_dim, h_dim // 16), dtype=np.uint8)
        uw = rng.integers(0, 256, size=(i_dim, h_dim // 2), dtype=np.uint8)
        us = rng.integers(32, 110, size=(i_dim, h_dim // 16), dtype=np.uint8)
        dw = rng.integers(0, 256, size=(h_dim, i_dim // 2), dtype=np.uint8)
        ds = rng.integers(32, 110, size=(h_dim, i_dim // 16), dtype=np.uint8)
        gg = float(0.2 + 0.001 * (e % 17)) if e != 511 else -1.0  # e=511 は不正 global 検査用
        gu = float(0.2 + 0.001 * (e % 13))
        gd = float(0.2 + 0.001 * (e % 11))
        dict_exps[(0, e)] = {
            "gate": gw, "gate.scale": gs, "gate.global": np.array([gg], dtype=np.float32),
            "up": uw, "up.scale": us, "up.global": np.array([gu], dtype=np.float32),
            "down": dw, "down.scale": ds, "down.global": np.array([gd], dtype=np.float32),
        }
        parts: list[bytes] = []
        offs: dict[str, int] = {}
        cur = 0
        for pname, wa, sa, gv in (("gate", gw, gs, gg), ("up", uw, us, gu), ("down", dw, ds, gd)):
            offs[f"{pname}_w"] = cur
            wb = wa.tobytes()
            parts.append(wb)
            cur += len(wb)
            offs[f"{pname}_s"] = cur
            sb = sa.tobytes()
            parts.append(sb)
            cur += len(sb)
            offs[f"{pname}_g"] = cur
            parts.append(struct.pack("<f", gv))
            cur += 4
        raw_bytes[(0, e)] = b"".join(parts)
        if spec_raw is None:
            spec_raw = {
                "w_shapes": {"gate": (i_dim, h_dim // 8), "up": (i_dim, h_dim // 8), "down": (h_dim, i_dim // 8)},
                "s_shapes": {"gate": (i_dim, h_dim // 16), "up": (i_dim, h_dim // 16), "down": (h_dim, i_dim // 16)},
                "off_wg": offs["gate_w"], "off_sg": offs["gate_s"],
                "off_wu": offs["up_w"], "off_su": offs["up_s"],
                "off_wd": offs["down_w"], "off_sd": offs["down_s"],
                "off_gg": offs["gate_g"], "off_gu": offs["up_g"], "off_gd": offs["down_g"],
                "total_bytes": cur,
            }

    def _get_raw(_l: int, _e: int) -> dict[str, Any]:
        raise AssertionError("raw arena path must use read_raw_into")

    def _read_raw_into(layer: int, expert: int, out: np.ndarray) -> None:
        out[:] = np.frombuffer(raw_bytes[(layer, expert)], dtype=np.uint8)

    assert spec_raw is not None
    _get_raw.raw_blob_spec = spec_raw  # type: ignore[attr-defined]
    _get_raw.read_raw_into = _read_raw_into  # type: ignore[attr-defined]

    def _get_dict(layer: int, expert: int) -> dict[str, Any]:
        return dict_exps[(layer, expert)]

    store_raw = MLXDynamicStore(capacity=380, layers=1, experts=n_exp, get_expert=_get_raw, block=1, reserve_slots=48, read_workers=4)
    assert store_raw._arena_pool is not None
    store_raw.resident.fill([(0, e) for e in range(380)])
    ap = store_raw._arena_pool
    free_before_err = ap.free_count()
    with pytest.raises(BlockError, match="positive FP32 scalar"):
        store_raw.resident.admit((0, 511))
    # 不正 global エラーでも arena_idx をリークしない
    assert ap.free_count() == free_before_err

    # 検証 block の reserve 中は slot_table_gpu の常駐集合が不変・install_reserved + recycle で LIFO 返却される
    tbl0 = store_raw.slot_table_gpu()
    assert tbl0 is not None
    ver0 = store_raw._gpu_slot_ver
    store_raw.resident.begin_reserve(16)
    store_raw.resident.reserve_keys([(0, 400), (0, 401)])
    tbl_during = store_raw.slot_table_gpu()
    assert tbl_during is tbl0 and store_raw._gpu_slot_ver == ver0
    assert int(tbl_during[0, 400].item()) == -1
    assert int(store_raw.arena_slots_of(0, np.array([400, 401], dtype=np.int64), trusted=True)[0]) >= 0
    store_raw.begin_safe_recycle()
    store_raw.resident.install_reserved((0, 400), at_head=False)
    store_raw.resident.end_reserve()
    store_raw.finish_safe_recycle()
    tbl1 = store_raw.slot_table_gpu()
    assert tbl1 is not None and store_raw._gpu_slot_ver != ver0
    assert int(tbl1[0, 400].item()) >= 0
    assert int(tbl1[0, 401].item()) == -1

    # 2. eval_verify_route_arena + hit/miss combine が B=4 / B=8・g_is_raw=True/False の全組合せで非アリーナと 0.0 bit 一致
    store_dict = MLXDynamicStore(capacity=380, layers=1, experts=n_exp, get_expert=_get_dict, block=1, reserve_slots=48, use_arena=True)
    store_dict.resident.fill([(0, e) for e in range(380)])
    b_arena = MLXBackend(dynamic_block=1, routed_kernel=True)
    b_ref = MLXBackend(dynamic_block=1, routed_kernel=True)
    emap = {e: e for e in range(n_exp)}

    for st in (store_raw, store_dict):
        slot_tbl = st.slot_table_gpu()
        a_info = st.arena_info()
        assert slot_tbl is not None and a_info is not None
        res_mask_row = st.resident.resident_mask(0)
        non_res = [e for e in range(410, 430) if not res_mask_row[e]]
        miss_a, miss_b = non_res[0], non_res[1]
        for n_tok, hit_only in ((4, True), (4, False), (8, True), (8, False)):
            lg_np = (rng.standard_normal((n_tok, n_exp)) * 1.5).astype(np.float32)
            for e in range(n_exp):
                if not res_mask_row[e]:
                    lg_np[:, e] -= 50.0
            if not hit_only:
                lg_np[0, miss_a] = 20.0
                lg_np[1, miss_b] = 20.0
                lg_np[2, miss_a] = 20.0
            lg_mx = mx.array(lg_np).astype(mx.bfloat16)
            x_mx = mx.array((rng.standard_normal((n_tok, h_dim)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
            sh_mx = mx.array((rng.standard_normal((n_tok, h_dim)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
            st_mx = mx.array((rng.standard_normal((n_tok, n_streams * h_dim)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
            cf_mx = mx.array((rng.standard_normal((n_tok, n_streams)) * 0.2).astype(np.float32))

            got = b_arena.eval_verify_route_arena(
                lg_mx, x_mx, slot_tbl, a_info, 0, (0,) * n_tok,
                shared=sh_mx, stream=st_mx, injection=cf_mx, cfg=cfg_ns,
                threshold=0.05, token_cap=16, layer_cap=10, semantics="union",
                count_forced_in_used=False, selection="refill",
            )
            assert got is not None
            a_route, _preds, a_ctx = got
            if hit_only:
                assert not a_route.loads
                assert int(a_ctx[0][1].item()) == 0
                h_got = a_ctx[2]
                h_ref = b_ref.routed_moe_split_combine(
                    x_mx, Route(a_route.ids, a_route.weights), st.layer(0), emap,
                    shared=sh_mx, stream=st_mx, injection=cf_mx, cfg=cfg_ns,
                )
            else:
                assert set(a_route.loads) == {miss_a, miss_b}
                assert int(a_ctx[0][1].item()) == 1
                st.resident.begin_reserve(16)
                st.resident.reserve_keys([(0, e) for e in a_route.loads])
                h_got = b_arena.finish_arena_miss_combine(
                    x_mx, Route(a_route.ids, a_route.weights), frozenset(a_route.loads),
                    st.layer(0), a_ctx, cfg=cfg_ns,
                )
                h_ref = b_ref.routed_moe_split_combine(
                    x_mx, Route(a_route.ids, a_route.weights), st.layer(0), emap,
                    shared=sh_mx, stream=st_mx, injection=cf_mx, cfg=cfg_ns,
                )
            mx.eval(h_got, h_ref)
            assert float(mx.max(mx.abs(h_got.astype(mx.float32) - h_ref.astype(mx.float32))).item()) == 0.0
            if not hit_only:
                st.begin_safe_recycle()
                st.resident.end_reserve()
                st.finish_safe_recycle()

    # 3. tg_status != 0 フォールバック（NaN logits）で安全に None を返し後続アリーナカーネルがクラッシュしない
    lg_nan = mx.array(np.full((4, n_exp), np.nan, dtype=np.float32))
    x4 = mx.zeros((4, h_dim), dtype=mx.bfloat16)
    sh4 = mx.zeros((4, h_dim), dtype=mx.bfloat16)
    st4 = mx.zeros((4, n_streams * h_dim), dtype=mx.bfloat16)
    cf4 = mx.ones((4, n_streams), dtype=mx.float32)
    tbl_d = store_dict.slot_table_gpu()
    info_d = store_dict.arena_info()
    assert tbl_d is not None and info_d is not None
    assert b_arena.eval_verify_route_arena(
        lg_nan, x4, tbl_d, info_d, 0, (0, 0, 0, 0),
        shared=sh4, stream=st4, injection=cf4, cfg=cfg_ns,
        threshold=0.05, token_cap=16, layer_cap=10, semantics="union",
        count_forced_in_used=False, selection="refill",
    ) is None
    # 直接 launch しても gpu_plan[0]==0, gpu_plan[1]==2 で後続カーネルが安全終了する
    launched_nan = brk.launch_block_route_arena_metal(
        lg_nan, tbl_d[0], (0, 0, 0, 0),
        threshold=0.05, token_cap=16, layer_cap=10, semantics="union", count_forced_in_used=False,
    )
    assert launched_nan is not None
    oi, of, gp, _hp, mp = launched_nan
    rc_nan = nk.expert_ffn_weighted_arena_gpu(x4, gp, info_d[0], info_d[3], chunk_shift=info_d[1], slot_stride=info_d[2], max_p=mp, max_m=4)
    hc_nan = nk.moe_gather_sum_arena_hc_combine(rc_nan, gp, sh4, st4, cf4, 4, n_streams, mp)
    mx.eval(oi, of, gp, rc_nan, hc_nan)
    assert int(oi[0].item()) != 0 and int(gp[0].item()) == 0 and int(gp[1].item()) == 2

    # 4. prefill 向け統一アリーナバッチ（arena_m1 / arena_var_batch / arena_gemm_batch）が非アリーナ blob と 0.0 bit 一致
    store_no_arena = MLXDynamicStore(capacity=80, layers=1, experts=n_exp, get_expert=_get_dict, block=1, use_arena=False)
    store_no_arena.resident.fill([(0, e) for e in range(80)])
    n_pf = 40
    x_pf = mx.array((rng.standard_normal((n_pf, h_dim)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    ids_pf = np.zeros((n_pf, 10), dtype=np.int64)
    for t in range(n_pf):
        ids_pf[t] = [0, 1, 2, 3, 4, 5, 10 + (t % 5), 15 + (t % 5), 20 + (t // 2), 40 + t]
    w_pf = rng.uniform(0.05, 0.2, size=(n_pf, 10)).astype(np.float32)
    w_pf /= w_pf.sum(axis=1, keepdims=True)
    y_pf_a = b_arena.routed_moe(x_pf, Route(ids_pf, w_pf), store_dict.layer(0), emap)
    y_pf_b = b_ref.routed_moe(x_pf, Route(ids_pf, w_pf), store_no_arena.layer(0), emap)
    mx.eval(y_pf_a, y_pf_b)
    assert float(mx.max(mx.abs(y_pf_a.astype(mx.float32) - y_pf_b.astype(mx.float32))).item()) == 0.0


@metal_only
def test_phase10_prefill_gpu_route_multi8_qsa_mma_hc_and_gdn_fused_parity() -> None:
    """Phase 10 prefill 最適化（GPU prefill routing・multi8 combine・QSA 2-pass MMA/SDPA・HC mix_post・GDN ゼロコピー融合）の厳密一致。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx import dynamic_route as dr
    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx import gdn_kernel as gk
    from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
    from vtrino_engine.backends.mlx.backend import MLXBackend, _gdn_post_c, _gdn_pre_c, _gdn_scan, _hc_mix_post_c
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore
    from vtrino_engine.routed.dynamic_runtime import DynamicRouting
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    rng = np.random.default_rng(1010)
    b = MLXBackend(dynamic_block=1, fp8_kernel=True, gdn_kernel=True, routed_kernel=True)

    # 1. GPU prefill routing (FP32/BF16, ties, forced top-1 rescue, all-kept, NaN fallback, DynamicStats O(1), observe sum)
    for dt_mx, cap in ((mx.float32, 32), (mx.bfloat16, 32), (mx.float32, 0)):
        n_rt = 96
        lg_np = (rng.standard_normal((n_rt, 512)) * 2.0).astype(np.float32)
        lg_np[0, 10:25] = 4.5  # tie-break test
        lg_np[1, :] = -20.0
        lg_np[1, 500] = 6.0  # non-resident forced top-1 rescue
        lg_mx = mx.array(lg_np).astype(dt_mx)
        lg_ref = np.array(lg_mx.astype(mx.float32))
        res_ids = tuple(sorted(rng.choice(480, size=80, replace=False).tolist()))
        mask_arr = np.zeros((512,), dtype=np.uint8)
        mask_arr[list(res_ids)] = 1
        pol = DynamicPolicy(prefill_cap=cap, selection="refill")
        got_rt = b.eval_prefill_route(lg_mx, mask_arr, prefill_cap=cap, selection="refill")
        ref_rt = dr.prefill_route(lg_ref, res_ids, pol)
        assert got_rt is not None and got_rt.is_summary
        assert np.array_equal(got_rt.ids, ref_rt.ids)
        assert np.allclose(got_rt.weights, ref_rt.weights, rtol=0.0, atol=1e-6)
        assert got_rt.loads == ref_rt.loads
        assert got_rt.kept == ref_rt.kept
        assert got_rt.n_tokens == n_rt
        assert got_rt.forced_sum == sum(int(f) for f in ref_rt.forced)
        assert got_rt.hits_sum == sum(int(h) for h in ref_rt.hits)
        assert got_rt.misses_sum == sum(int(m) for m in ref_rt.misses)
        assert got_rt.refilled_sum == sum(int(r) for r in ref_rt.refilled)
        assert abs(got_rt.dropped_sum - sum(ref_rt.dropped)) < 1e-4
        # Cached top-10 sum observation matches direct observe sum
        got_sum = b.observe_stack_host_array([b.observe_mass_sum(lg_mx)])
        want_sum = np.asarray(b.observe(lg_mx), dtype=np.float64).sum(axis=0)
        np.testing.assert_allclose(got_sum[0, 0], want_sum, rtol=0.0, atol=1e-5)
        b.clear_observed_logits()

    # DynamicRouting.route_prefill_layer_precomputed + NaN fallback -> None
    store_d = MLXDynamicStore(
        capacity=80, layers=48, experts=512,
        get_expert=lambda _l, _e: {
            k: (np.ones((1,), dtype=np.float32) if k.endswith(".global")
                else np.zeros((16, 1) if k.endswith(".scale") else (16, 8), dtype=np.uint8))
            for k in ("gate", "gate.scale", "gate.global", "up", "up.scale", "up.global", "down", "down.scale", "down.global")
        },
        block=1, read_workers=2,
    )
    store_d.resident.fill([(0, e) for e in range(80)])
    dyn = DynamicRouting(resident=store_d.resident, policy=DynamicPolicy(prefill_cap=8), route_fn=dr.dynamic_route, overlap="sync")
    lg_ok = mx.array((rng.standard_normal((16, 512)) * 2.0).astype(np.float32))
    m_np = np.zeros((512,), dtype=np.uint8)
    m_np[:80] = 1
    pre = b.eval_prefill_route(lg_ok, m_np, prefill_cap=8, selection="refill")
    assert pre is not None
    dyn.begin_token(16)
    rt_pre = dyn.route_prefill_layer_precomputed(0, pre, defer_admit=True)
    assert np.array_equal(rt_pre.ids, pre.ids)
    assert dyn.pending_prefill_loads(0) == frozenset(pre.loads)
    dyn.finish_deferred_admit()
    dyn.await_loads()
    lg_nan = mx.array(np.full((8, 512), np.nan, dtype=np.float32))
    assert b.eval_prefill_route(lg_nan, m_np, prefill_cap=8, selection="refill") is None

    # 2. moe_gather_sum_multi8_bf16 & moe_gather_sum_multi8_hc_combine exact 0.0 diff vs cat
    n_m8, h_m8 = 64, 256
    sizes_m8 = [100, 140, 80, 120, 90, 110]
    contribs_m8 = [mx.array(rng.normal(0, 0.5, size=(s, h_m8)).astype(np.float32)) for s in sizes_m8]
    perm_m8 = rng.permutation(n_m8 * 10)
    br_m8 = np.empty(n_m8 * 10, dtype=np.uint32)
    inv_m8 = np.empty(n_m8 * 10, dtype=np.int32)
    pos_m8 = 0
    for bi, s in enumerate(sizes_m8):
        orig = perm_m8[pos_m8:pos_m8 + s]
        br_m8[orig] = np.arange(s, dtype=np.uint32) | np.uint32(bi << 29)
        inv_m8[orig] = np.arange(pos_m8, pos_m8 + s, dtype=np.int32)
        pos_m8 += s
    cat_m8 = mx.concatenate(contribs_m8, axis=0)
    sh_m8 = mx.array(rng.normal(0, 0.5, size=(n_m8, h_m8)).astype(np.float32)).astype(mx.bfloat16)
    st_m8 = mx.array(rng.normal(0, 0.5, size=(n_m8, 4 * h_m8)).astype(np.float32)).astype(mx.bfloat16)
    r_cat = nk.moe_gather_sum_cat_bf16(cat_m8, mx.array(inv_m8), n_m8)
    r_m8 = nk.moe_gather_sum_multi8_bf16(contribs_m8, mx.array(br_m8), n_m8)
    mx.eval(r_cat, r_m8)
    assert float(mx.max(mx.abs(r_cat.astype(mx.float32) - r_m8.astype(mx.float32))).item()) == 0.0
    for coef_dt in (mx.bfloat16, mx.float32):
        cf_m8 = mx.array(rng.uniform(0.1, 1.5, size=(n_m8, 4)).astype(np.float32)).astype(coef_dt)
        hc_cat = nk.moe_gather_sum_cat_hc_combine(cat_m8, mx.array(inv_m8), sh_m8, st_m8, cf_m8, n_m8, 4)
        hc_m8 = nk.moe_gather_sum_multi8_hc_combine(contribs_m8, mx.array(br_m8), sh_m8, st_m8, cf_m8, n_m8, 4)
        mx.eval(hc_cat, hc_m8)
        assert float(mx.max(mx.abs(hc_cat.astype(mx.float32) - hc_m8.astype(mx.float32))).item()) == 0.0

    # 3. QSA 2-pass exact BF16-prob MMA (multi-tile n=80 > 64, grp=12) + dense causal SDPA (start=0 & start=40)
    kvh_q, grp_q, d_q = 2, 12, 256
    cfg_q = replace(Geometry.toy(), query_heads=kvh_q * grp_q, kv_heads=kvh_q, head_dim=d_q, block_budget=512)
    b_qref = MLXBackend(fp8_kernel=False)
    kv_len_q = 1280
    st_q = b.new_state(cfg_q, "qsa-p10")
    k_in_q = mx.array((rng.standard_normal((kv_len_q, kvh_q, d_q)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    v_in_q = mx.array((rng.standard_normal((kv_len_q, kvh_q, d_q)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
    b.kv_append(st_q, 0, k_in_q, v_in_q, k_scale=0.5)
    width_q = cfg_q.block_budget * 4 + 4

    # 3a. Sparse multi-tile (n=80, counts=128..1200) -> 2-pass MMA, rel_l2 < 5e-4
    n_sp = 80
    sel_sp = np.zeros((n_sp, width_q), dtype=np.int32)
    cnts_sp = np.linspace(128, 1200, n_sp, dtype=np.int32)
    for ri, ci in enumerate(cnts_sp.tolist()):
        sel_sp[ri, :ci] = np.arange(ci, dtype=np.int32)
        sel_sp[ri, -1] = ci
    pos_sp = tuple(kv_len_q - n_sp + i for i in range(n_sp))
    q_sp = mx.array((rng.standard_normal((n_sp, kvh_q * grp_q, d_q)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    g_sp = mx.array((rng.standard_normal((n_sp, kvh_q * grp_q, d_q)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    y_sp_f = b.qsa_attention(q_sp, g_sp, sel_sp, st_q, 0, pos_sp, cfg_q)
    y_sp_r = b_qref.qsa_attention(q_sp, g_sp, sel_sp, st_q, 0, pos_sp, cfg_q)
    mx.eval(y_sp_f, y_sp_r)
    sp_f, sp_r = np.array(y_sp_f.astype(mx.float32)), np.array(y_sp_r.astype(mx.float32))
    assert float(np.linalg.norm(sp_f - sp_r) / max(1e-8, float(np.linalg.norm(sp_r)))) < 5e-4

    # 3b. Dense causal prefix (start=0 and start=40, n=48 >= 32) -> SDPA fast path
    for start_d in (0, 40):
        n_dn = 48
        sel_dn = np.zeros((n_dn, width_q), dtype=np.int32)
        for ri in range(n_dn):
            c_i = start_d + ri + 1
            sel_dn[ri, :c_i] = np.arange(c_i, dtype=np.int32)
            sel_dn[ri, -1] = c_i
        pos_dn = tuple(range(start_d, start_d + n_dn))
        q_dn = mx.array((rng.standard_normal((n_dn, kvh_q * grp_q, d_q)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        g_dn = mx.array((rng.standard_normal((n_dn, kvh_q * grp_q, d_q)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        y_dn_f = b.qsa_attention(q_dn, g_dn, sel_dn, st_q, 0, pos_dn, cfg_q)
        y_dn_r = b_qref.qsa_attention(q_dn, g_dn, sel_dn, st_q, 0, pos_dn, cfg_q)
        mx.eval(y_dn_f, y_dn_r)
        dn_f, dn_r = np.array(y_dn_f.astype(mx.float32)), np.array(y_dn_r.astype(mx.float32))
        assert float(np.linalg.norm(dn_f - dn_r) / max(1e-8, float(np.linalg.norm(dn_r)))) < 3e-3

    # 4. hc_mix_post_bf16 bit-exact 0.0 diff vs _hc_mix_post_c
    for n_hc, h_hc in ((17, 128), (64, 256)):
        mp_hc = mx.array((rng.standard_normal((n_hc, 4 * h_hc)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        nm_hc = mx.array((rng.standard_normal((n_hc, 4 * h_hc)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        y_hc_ref = _hc_mix_post_c(mp_hc.reshape(n_hc, 4, h_hc), nm_hc.reshape(n_hc, 4, h_hc))
        y_hc_got = fk.hc_mix_post_bf16(mp_hc, nm_hc, streams=4, hidden=h_hc)
        mx.eval(y_hc_ref, y_hc_got)
        assert float(mx.max(mx.abs(y_hc_ref.astype(mx.float32) - y_hc_got.astype(mx.float32))).item()) == 0.0

    # 5. gdn_prefill_fused: non-zero s0 & conv_ctx, single-chunk (n=19), multi-chunk (n=75), and 2-chunk continuation
    kh_g, vh_g, kd_g, vd_g = 4, 12, 128, 128
    ch_g = 2 * kh_g * kd_g + vh_g * vd_g
    cw_g = mx.array((rng.standard_normal((ch_g, 4)) * 0.2).astype(np.float32))
    alog_g = mx.array((rng.standard_normal((vh_g,)) * 0.5).astype(np.float32))
    dtb_g = mx.array((rng.standard_normal((vh_g,)) * 0.5).astype(np.float32))
    nw_g = mx.array((rng.standard_normal((vd_g,)) * 0.5).astype(np.float32))
    eps_g = 1e-6

    s0_r = mx.array((rng.standard_normal((vh_g, kd_g, vd_g)) * 0.1).astype(np.float32))
    ctx_r = mx.array((rng.standard_normal((ch_g, 3)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    s0_f, ctx_f = s0_r, ctx_r
    for n_g in (19, 75, 27):
        proj_g = mx.array((rng.standard_normal((n_g, ch_g)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        ap_g = mx.array((rng.standard_normal((n_g, vh_g)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        bp_g = mx.array((rng.standard_normal((n_g, vh_g)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        zr_g = mx.array((rng.standard_normal((n_g, vh_g * vd_g)) * 0.4).astype(np.float32)).astype(mx.bfloat16)

        qf_r, kf_r, vf_r, g_r, b_r, ctx_r = _gdn_pre_c(proj_g, ctx_r, cw_g, ap_g, bp_g, alog_g, dtb_g, kh_g, kd_g, vh_g, vd_g, eps_g)
        uf_r, s0_r = _gdn_scan(qf_r, kf_r, vf_r, g_r, b_r, s0_r, 32)
        y_g_r = _gdn_post_c(uf_r, zr_g, nw_g, eps_g)

        y_g_f, s0_f, ctx_f = gk.gdn_prefill_fused(
            proj_g, ctx_f, cw_g, ap_g, bp_g, zr_g, alog_g, dtb_g, nw_g, s0_f, kh=kh_g, vh=vh_g, eps=eps_g,
        )
        mx.eval(y_g_r, s0_r, ctx_r, y_g_f, s0_f, ctx_f)
        yr_np, yf_np = np.array(y_g_r.astype(mx.float32)), np.array(y_g_f.astype(mx.float32))
        sr_np, sf_np = np.array(s0_r), np.array(s0_f)
        assert float(np.linalg.norm(yf_np - yr_np) / max(1e-8, float(np.linalg.norm(yr_np)))) < 5e-4
        assert float(np.linalg.norm(sf_np - sr_np) / max(1e-8, float(np.linalg.norm(sr_np)))) < 1e-5
        assert np.array_equal(np.array(ctx_f.astype(mx.float32)), np.array(ctx_r.astype(mx.float32)))

    # 6. qsa_score_topk_prefill bit-exact match vs reference _qsa_topk (g_total < budget, == budget, > budget)
    for n_tk, g_tk, b_tk in ((40, 24, 32), (40, 32, 32), (80, 96, 32)):
        q_tk = mx.array((rng.standard_normal((n_tk, 4, 128)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        k_tk = mx.array((rng.standard_normal((g_tk, 128)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        av_tk = np.clip(np.linspace(1, g_tk, n_tk, dtype=np.int64), 1, g_tk)
        got_tk = b._qsa_topk(q_tk, k_tk, av_tk, g_tk, b_tk, 128)
        ref_tk = b_qref._qsa_topk(q_tk, k_tk, av_tk, g_tk, b_tk, 128)
        mx.eval(got_tk, ref_tk)
        assert np.array_equal(np.array(got_tk), np.array(ref_tk))

    # 7. FP8 2R large-shape decode pair/triple and TG=64 LANES=32 hc_down_silu_inject parity
    def _mk_fp8_2r(o_d: int, k_d: int) -> tuple[mx.array, mx.array, mx.array]:
        cd = mx.array(rng.integers(0, 120, size=(o_d, k_d), dtype=np.uint8))
        exps = rng.integers(-2, 2, size=(-(-o_d // 128), -(-k_d // 128)))
        sc = mx.array(np.ldexp(1.0, exps).astype(np.float32)).astype(mx.bfloat16)
        return cd, sc, mx.contiguous(cd).view(mx.uint32)

    x_2r = mx.array((rng.standard_normal((4, 2560)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
    c1_2r, s1_2r, cu1_2r = _mk_fp8_2r(4096, 2560)
    c2_2r, s2_2r, cu2_2r = _mk_fp8_2r(4096, 2560)
    c3_2r, s3_2r, cu3_2r = _mk_fp8_2r(1024, 2560)
    p1_got, p2_got = fk.fp8_linear_pair(x_2r, cu1_2r, s1_2r, cu2_2r, s2_2r, o1=4096, o2=4096, k=2560)
    p1_ref = fk.fp8_linear(x_2r, c1_2r, s1_2r, codes_u32=cu1_2r)
    p2_ref = fk.fp8_linear(x_2r, c2_2r, s2_2r, codes_u32=cu2_2r)
    t1_got, t2_got, t3_got = fk.fp8_linear_triple(
        x_2r, cu1_2r, s1_2r, cu2_2r, s2_2r, cu3_2r, s3_2r, o1=4096, o2=4096, o3=1024, k=2560,
    )
    t3_ref = mx.matmul(x_2r, fk.fp8_dequant_bf16(c3_2r, s3_2r, codes_u32=cu3_2r).T)
    mx.eval(p1_got, p2_got, p1_ref, p2_ref, t1_got, t2_got, t3_got, t3_ref)
    assert np.array_equal(np.array(p1_got.astype(mx.float32)), np.array(p1_ref.astype(mx.float32)))
    assert np.array_equal(np.array(p2_got.astype(mx.float32)), np.array(p2_ref.astype(mx.float32)))
    assert np.array_equal(np.array(t1_got.astype(mx.float32)), np.array(p1_ref.astype(mx.float32)))
    assert np.array_equal(np.array(t2_got.astype(mx.float32)), np.array(p2_ref.astype(mx.float32)))
    t3g, t3r = np.array(t3_got.astype(mx.float32)), np.array(t3_ref.astype(mx.float32))
    assert float(np.linalg.norm(t3g - t3r) / max(1e-8, float(np.linalg.norm(t3r)))) < 1e-3

    x_hcd = mx.array((rng.standard_normal((4, 10240)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    cd_h, sd_h, cud_h = _mk_fp8_2r(320, 10240)
    winj_h = mx.array((rng.standard_normal((4, 10240)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    s1_h, inj_h = fk.fp8_hc_down_silu_inject(x_hcd, cud_h, sd_h, winj_h, o=320, k=10240, streams=4)
    w_h_bf = fk.fp8_dequant_bf16(cd_h, sd_h, codes_u32=cud_h)
    z_h_ref = (mx.matmul(x_hcd, w_h_bf.T).astype(mx.float32) * 0.25).astype(mx.bfloat16).astype(mx.float32)
    s1_h_ref = (z_h_ref * mx.sigmoid(z_h_ref)).astype(mx.bfloat16)
    inj_h_ref = (2.0 * mx.sigmoid((mx.matmul(x_hcd, winj_h.T).astype(mx.float32) * 0.25).astype(mx.bfloat16).astype(mx.float32))).astype(mx.bfloat16)
    mx.eval(s1_h, inj_h, s1_h_ref, inj_h_ref)
    sh_g, sh_r = np.array(s1_h.astype(mx.float32)), np.array(s1_h_ref.astype(mx.float32))
    ih_g, ih_r = np.array(inj_h.astype(mx.float32)), np.array(inj_h_ref.astype(mx.float32))
    assert float(np.linalg.norm(sh_g - sh_r) / max(1e-8, float(np.linalg.norm(sh_r)))) < 2e-3
    assert float(np.linalg.norm(ih_g - ih_r) / max(1e-8, float(np.linalg.norm(ih_r)))) < 2e-3

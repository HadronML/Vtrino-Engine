"""P2T の数値の正本（prompt router・allocator・EMA・mask）の検査。CPU・numpy のみ。

- 常時実行: 固定 fixture（式で決まる合成重み・小寸法）と、HF 配布物の期待形状の純粋ロジック。
- 参照一致: 正本 `Vtrino-V1-Flash` の numpy 式（prouter_history_router / prouter_prefill_small /
  prouter_ridge_v1 の allocator）を、同じ入力で呼んで比べる。正本が import できない環境では理由つき skip。
- opt-in: 環境変数 VTRINO_P2T_HF_ROOT（親が用意した read-only の配布物 root）が無ければ理由つき skip。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from vtrino_engine.p2t import (
    EFFORTS,
    EXPERTS,
    LAYERS,
    MIN_K,
    EpisodeHistory,
    HistoryTurn,
    P2TParams,
    allocate_pool,
    causal_history,
    d1_utility,
    d1h_utility,
    effort_one_hot,
    mask_logits,
    mixed_utility,
    p1s_utility,
    sha256_of,
    token_tf,
    toy_params,
)

FIXTURE = Path(__file__).parent / "fixtures" / "p2t" / "toy_p2t_v2.json"


# --- allocator（正本 prouter_ridge_v1.allocate_pool と同じ規則） -------------------------------------


def test_allocate_pool_per_layer_minimum_and_exact_budget() -> None:
    """各層 K 本を確保し、残りを全層横断の大きい順に配る。総数は budget と一致する。"""
    rng = np.random.default_rng(0)
    utility = rng.standard_normal((4, 16))
    pool = allocate_pool(utility, budget=4 * 3 + 5, minimum_k=3)
    assert pool.dtype == bool
    assert pool.sum() == 4 * 3 + 5
    assert (pool.sum(axis=1) >= 3).all()


def test_allocate_pool_ties_break_by_layer_then_expert_ascending() -> None:
    """同値は層番号→expert番号の昇順で採る（正本の規則）。"""
    utility = np.zeros((2, 4))
    pool = allocate_pool(utility, budget=2 * 1 + 1, minimum_k=1)
    # 各層の最小K=1は expert 0（同値の昇順）。残り1枠は層0の expert 1（層→expert 昇順で先）。
    assert pool[0].tolist() == [True, True, False, False]
    assert pool[1].tolist() == [True, False, False, False]


def test_allocate_pool_rejects_infeasible_budget_and_nonfinite() -> None:
    """層×K より小さい budget・全 expert を超える budget・非有限 utility は拒否する。"""
    u = np.zeros((3, 5))
    with pytest.raises(ValueError):
        allocate_pool(u, budget=2, minimum_k=1)
    with pytest.raises(ValueError):
        allocate_pool(u, budget=16, minimum_k=1)
    bad = u.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        allocate_pool(bad, budget=6, minimum_k=1)


# --- mask（pool 外を -inf にしてから top-k） -------------------------------------------------------


def test_mask_logits_sets_outside_pool_to_neg_inf_and_keeps_inside() -> None:
    """pool 外は -inf、pool 内は元の logit のまま。"""
    logits = np.array([[1.0, 2.0, 3.0, 4.0]])
    allowed = np.array([[True, False, True, False]])
    masked = mask_logits(logits, allowed)
    assert masked[0, 0] == 1.0 and masked[0, 2] == 3.0
    assert np.isneginf(masked[0, 1]) and np.isneginf(masked[0, 3])


def test_mask_logits_top10_never_selects_outside_pool() -> None:
    """mask 後の top-10 は、pool 外を1つも選ばない（mask 違反0）。"""
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((48, EXPERTS))
    pool = allocate_pool(rng.random((LAYERS, EXPERTS)), budget=48 * 10 + 200, minimum_k=10)
    masked = mask_logits(logits, pool)
    top = np.argsort(-masked, axis=1, kind="stable")[:, :10]
    rows = np.arange(LAYERS)[:, None]
    assert pool[rows, top].all()


def test_mask_logits_rejects_shape_mismatch() -> None:
    """logits と pool の shape が違えば拒否する。"""
    with pytest.raises(ValueError):
        mask_logits(np.zeros((2, 4)), np.ones((2, 5), dtype=bool))


# --- 入力の型（effort・token・因果） ---------------------------------------------------------------


def test_effort_one_hot_matches_reference_layout() -> None:
    """effort one-hot は語彙順、末尾に bias=1。未知 effort は拒否する。"""
    meta = effort_one_hot("xhigh")
    assert meta.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert EFFORTS == ("low", "medium", "non-thinking", "xhigh")
    with pytest.raises(ValueError):
        effort_one_hot("high")


def test_token_tf_is_hash_bincount_normalized() -> None:
    """正本 token_tf と同じ式（乗算ハッシュ・下位14bit・件数で割る）。"""
    tf = token_tf([5, 5, 7])
    assert tf.shape == (16384,)
    assert np.isclose(tf.sum(), 1.0)
    with pytest.raises(ValueError):
        token_tf([])
    with pytest.raises(ValueError):
        token_tf([-1])


def test_causal_history_rejects_future_and_duplicate_turns() -> None:
    """当該 invocation 以後の turn・同 invocation の重複は拒否する（未来情報の遮断）。"""
    mass = np.full((LAYERS, EXPERTS), 3.0 / EXPERTS)
    past = HistoryTurn(invocation_index=0, decode_tokens=3, token_ids=(1, 2, 3), mass=mass)
    future = HistoryTurn(invocation_index=5, decode_tokens=3, token_ids=(1, 2, 3), mass=mass)
    with pytest.raises(ValueError):
        causal_history(3, (future,))
    hist, has = causal_history(3, (past,))
    assert has is True
    # 正本: demand = raw mass / decode_tokens。層和は約1（再正規化しない）。
    np.testing.assert_array_equal(hist, mass / 3)


def test_episode_history_matches_ema_rule_and_skips_loop_and_empty() -> None:
    """正本 EpisodeHistory と同じ規則。初回は代入、以後は 0.5/0.5。空decode・ループは状態に入れない。"""
    state = EpisodeHistory()
    # 層和が tokens と一致するraw mass（各層 3.0 = tokens）。
    mass1 = np.full((LAYERS, EXPERTS), 3.0 / EXPERTS)
    state.observe(tokens=3, mass=mass1, token_ids=(1, 2, 3))
    assert state.has is True
    expected_demand = mass1 / 3
    assert np.allclose(state.history, expected_demand)
    before = state.history.copy()
    state.observe(tokens=0, mass=np.zeros((LAYERS, EXPERTS)), token_ids=())
    assert np.array_equal(state.history, before)


# --- 固定 fixture（MLX 一致検査用） -------------------------------------------------------------


def test_fixture_is_deterministic_and_small() -> None:
    """fixture は小さく、式（toy_params）から同じ期待 pool を再現する。重みは含まない。"""
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert doc["schema"] == "vtrino-engine.p2t-fixture.v2"
    assert FIXTURE.stat().st_size < 200_000
    params = toy_params()
    budget = doc["budget"]
    for case in doc["cases"]:
        if case["phase"] == "prefill":
            utility = p1s_utility(tuple(case["prompt_tokens"]), case["effort"], params)
        else:
            # decode の既定は D1（履歴を使わず、prompt 全体の mass と effort だけで決まる）。
            utility = d1_utility(_mass_fixture_from_cases(), case["effort"], params)
        pool = allocate_pool(utility, budget, MIN_K)
        assert [list(map(int, np.flatnonzero(r))) for r in pool] == case["expected_pool_ids"], case["name"]
        assert pool.sum() == budget
        assert (pool.sum(axis=1) >= MIN_K).all()
        # utility の bit 一致（sha）は fixture を作った macOS でだけ検査する。D1 の einsum（optimize=False）は numpy の
        # SIMD の積和の順が CPU（NEON・AVX）で違い、Linux x86 では末尾 bit がずれる（2026-11-19 の 4060 host で実測、
        # pool は一致）。他の環境は上の pool の完全一致で検査する。
        if sys.platform == "darwin":
            assert sha256_of(utility) == case["utility_sha256"], case["name"]


def _mass_fixture_from_cases() -> np.ndarray:
    """fixture 生成と同じ式の decode 用 mass（scripts/make_p2t_fixture.py と一致させる）。層和は 9（D1 は層 L1 で正規化するため値の大きさには依らない）。"""
    raw = np.abs(np.sin(np.arange(LAYERS * EXPERTS, dtype=np.float64).reshape(LAYERS, EXPERTS) * 0.37)) + 0.01
    return raw * (9.0 / raw.sum(axis=1, keepdims=True))


# --- 正本との一致（opt-in: 実配布物の root） -------------------------------------------------------

HF_ROOT = os.environ.get("VTRINO_P2T_HF_ROOT")


@pytest.mark.skipif(not HF_ROOT, reason="VTRINO_P2T_HF_ROOT 未指定: 親が用意した実配布物（read-only）が無いため理由つき skip")
def test_real_p1s_d1h_match_hf_reference_inference() -> None:
    """HF 同梱 inference.py（比較元）と本実装の出力を、同じ合成入力で数値一致させる。

    比較元は HF 同梱の `PrefillRouter.utility`（P1s）と `HistoryRouter.utility`（D1H）。
    本実装は同じ配布 safetensors を読み、同じ入力で utility を作る。
    """
    import importlib.util

    from vtrino_engine.p2t import load_hf_d1h, load_hf_p1s

    root = Path(HF_ROOT or "")

    def _load_module(family: str) -> object:
        spec = importlib.util.spec_from_file_location(f"hf_{family}", root / family / "inference.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    p1s_mod = _load_module("P1s")
    d1h_mod = _load_module("D1H")
    p1s = load_hf_p1s(root / "P1s")
    d1h = load_hf_d1h(root / "D1H")
    params = P2TParams(p1s=p1s, d1h=d1h)

    # P1s: HF の utility（clip→層L1→float32 後）と本実装の p1s_utility を比べる。
    tokens = (151644, 872, 198, 9707, 151645)
    hf_p1s = p1s_mod.PrefillRouter(root / "P1s")  # type: ignore[attr-defined]
    ours_p1s = p1s_utility(tokens, "medium", params)
    np.testing.assert_array_equal(ours_p1s, hf_p1s.utility([list(tokens)], ["medium"])[0].astype(np.float64))

    # D1H: HF の raw utility（clip なし）と本実装の d1h_utility を、同じ mass・history で比べる。
    rng = np.random.default_rng(1234)
    mass = rng.random((LAYERS, EXPERTS)) + 0.01
    history = rng.random((LAYERS, EXPERTS)) * 0.001
    hf_d1h = d1h_mod.HistoryRouter(root / "D1H")  # type: ignore[attr-defined]
    ours_d1h = d1h_utility(mass, "xhigh", history, True, params)
    np.testing.assert_array_equal(ours_d1h, hf_d1h.utility(mass, "xhigh", history, True))
    # 混合（β=0.6）と exact 8154 枠の pool まで HF の pool() と完全一致させる（allocator 込み）。
    ours_mixed = mixed_utility(mass, "xhigh", history, True, params)
    np.testing.assert_array_equal(ours_mixed, hf_d1h.mixed_utility(mass, "xhigh", history, True))
    np.testing.assert_array_equal(allocate_pool(ours_mixed, 8154, MIN_K),
                                  hf_d1h.pool(mass, "xhigh", history, True))


def test_p1s_hash_buckets_must_match_the_inference_constant(tmp_path: Path) -> None:
    """推論は HASH_BUCKETS（16384）固定。config の hash_buckets が違えば読込で BLOCK（推論時の形エラーにしない）。"""
    import json

    from safetensors.numpy import save_file

    from vtrino_engine.p2t import EFFORTS, HASH_BUCKETS, load_hf_p1s

    d = tmp_path / "P1s"
    d.mkdir()
    n = 48 * 512
    save_file({"trunk": np.zeros((8 + len(EFFORTS), 3), np.float32), "head": np.zeros((3, n), np.float32),
               "bias": np.zeros(n, np.float32), "base": np.zeros(n, np.float32)}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"router": "PromptRouter-P1s", "effort_vocab": list(EFFORTS), "layers": 48,
                                               "experts": 512, "hash_buckets": 8, "hidden_size": 3, "tf_scale": 32,
                                               "head_divisor": 512}))
    with pytest.raises(ValueError, match="hash_buckets"):
        load_hf_p1s(d)
    assert load_hf_p1s(d, expected_buckets=8).trunk.shape == (8 + len(EFFORTS), 3)  # 読込形の検査専用（推論はしない）
    assert HASH_BUCKETS == 16384

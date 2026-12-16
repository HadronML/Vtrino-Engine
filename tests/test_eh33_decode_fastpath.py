"""E-H33: GPU greedy 採否・FiniteGuard capture 畳み込み・16-lane FP8 GEMV の検査。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.state import FiniteGuard
from vtrino_engine.backends.torch_device.speculative import decide_round_cuda
from vtrino_engine.errors import BlockError
from vtrino_engine.model.executor import _greedy_argmax_rows
from vtrino_engine.speculative import SparseDist, decide_round, decide_round_greedy_ids, decide_round_topk_rows


def test_greedy_ids_matches_decide_round_including_ties() -> None:
    """同点（ID 昇順最小）・途中不一致・全採用で `decide_round_greedy_ids` が `decide_round` と一致する。"""
    # 行 0 は index 3 と index 7 が同点最大 → 最小の 3 を選ぶ
    logits = torch.tensor(
        [
            [0.0, 1.0, 2.0, 5.0, 1.0, 2.0, 5.0, 5.0],
            [0.0, 4.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [9.0, 1.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    policy = Sampling(temperature=0.0, repetition=1.0, presence=0.0, frequency=0.0)
    histories: list[tuple[int, ...]] = [(0,), (0, 3), (0, 3, 1), (0, 3, 1, 0)]
    rows = logits.double().numpy()
    for drafts in ((3, 1, 0), (3, 2, 0), (7, 1, 0)):
        ref = decide_round(rows, drafts, policy=policy, histories=histories, rng=None)
        got_ids = _greedy_argmax_rows(logits)
        assert got_ids is not None
        vocab, top_ids = got_ids
        fast = decide_round_greedy_ids(top_ids, vocab, drafts, policy=policy, histories=histories)
        assert fast == ref


def test_greedy_ids_validates_history_and_policy() -> None:
    """範囲外の history や不正な policy は `decide_round` と同じく BLOCK する。"""
    policy = Sampling(temperature=0.0, repetition=1.0, presence=0.0, frequency=0.0)
    with pytest.raises(BlockError):
        decide_round_greedy_ids([1, 2], 8, (1,), policy=policy, histories=[(99,), (0,)])
    with pytest.raises(BlockError):
        decide_round_greedy_ids([1, 2], 8, (1,), policy=Sampling(temperature=0.0, repetition=1.1), histories=[(0,), (0,)])


def test_finite_guard_defer_and_batched_capture_flags() -> None:
    """`defer_checks` 中の中間 check は省略し、kernel 内 `check_flags` と出入口 check は従来どおり BLOCK する。"""
    g = FiniteGuard()
    g.slot_buffer(torch.device("cpu"))
    shared_err = torch.zeros(1, dtype=torch.int32)
    ok_flag = torch.zeros(1, dtype=torch.int32)
    bad_bool = torch.tensor([True], dtype=torch.bool)

    g.begin_capture()
    g.check(torch.tensor([1.0, 2.0], dtype=torch.bfloat16), "entry")
    with g.defer_checks():
        # 中間 check は defer されるが、check_flags は有効のまま（同じ tensor の重複登録も 1 回に畳む）
        g.check(torch.tensor([float("nan")], dtype=torch.bfloat16), "ignored_mid")
        g.check_flags(shared_err, "handshake")
        g.check_flags(shared_err, "handshake")
        g.check_flags(ok_flag, "hc_mix")
        g.check_flags(bad_bool, "qsa_sel")
    g.check(torch.tensor([3.0, 4.0], dtype=torch.bfloat16), "exit")
    slot = g.end_capture("verify_whole")
    assert slot == 0
    g.mark_slots()
    with pytest.raises(BlockError, match="qsa_sel"):
        g.flush()

    # 出入口の NaN も capture_sums 経路で確実に BLOCK する
    g2 = FiniteGuard()
    g2.slot_buffer(torch.device("cpu"))
    g2.begin_capture()
    with g2.defer_checks():
        g2.check_flags(shared_err, "handshake")
    g2.check(torch.tensor([1.0, float("nan")], dtype=torch.bfloat16), "exit_logits")
    g2.end_capture("verify_whole")
    g2.mark_slots()
    with pytest.raises(BlockError, match="exit_logits"):
        g2.flush()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_argmax_tiebreak_and_fp8_w16_u2_accuracy() -> None:
    """CUDA 上で argmax の最小 ID 同点規則と、FP8 w16_u2 カーネルの数値一致を検証する。"""
    from vtrino_engine.backends.torch_device.fp8_linear import linear_cuda, prepare_fp8_weights

    # 1. argmax tie-break on CUDA ([4, 262144] BF16)
    logits = torch.full((4, 262144), -1.0, dtype=torch.bfloat16, device="cuda")
    logits[0, 1234] = 5.0
    logits[0, 200000] = 5.0
    logits[1, 0] = 3.0
    logits[1, 1] = 3.0
    logits[2, 262143] = 7.0
    logits[3, 555] = 2.5
    logits[3, 556] = 2.5
    got = _greedy_argmax_rows(logits)
    assert got == (262144, [1234, 0, 262143, 555])

    # 2. FP8 w16_u2 (large-N / K%8==0) & smalln_sk (N<512, K>=1024, e.g. hc_mix.down [320, 10240]) accuracy
    gen = torch.Generator(device="cuda").manual_seed(42)
    for n, k in ((1024, 2048), (320, 10240), (2560, 320)):
        exps = torch.randint(-10, -4, (-(-n // 128), -(-k // 128)), generator=gen, device="cuda")
        scale = (2.0 ** exps.float()).to(torch.bfloat16)
        codes = torch.randint(0, 120, (n, k), generator=gen, device="cuda", dtype=torch.uint8)
        signs = torch.randint(0, 2, (n, k), generator=gen, device="cuda", dtype=torch.uint8) << 7
        codes = (codes | signs).contiguous()
        q = codes.view(torch.float8_e4m3fn).float()
        sc_exp = scale.float().repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
        w_ref = q * sc_exp

        prepared = prepare_fp8_weights({"w": codes, "w.scale": scale.contiguous()}, device=torch.device("cuda:0"))["w"]
        for m in (1, 2, 3, 4, 8):
            x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
            ref = torch.matmul(x.float(), w_ref.t())
            out_f32 = linear_cuda(x, prepared, prec=1, out_f32=True)
            out_bf16 = linear_cuda(x, prepared, prec=1, out_f32=False)
            err_f32 = float((out_f32 - ref).abs().max().item())
            err_bf16 = float((out_bf16.float() - ref.to(torch.bfloat16).float()).abs().max().item())
            assert err_f32 < 3e-3, f"(N={n},K={k}) M={m} err_f32={err_f32}"
            assert err_bf16 <= 0.125, f"(N={n},K={k}) M={m} err_bf16={err_bf16}"
            assert np.isfinite(err_f32)


def test_decide_round_topk_rows_matches_decide_round() -> None:
    """`decide_round_topk_rows` が同点・top_p・min_p・全採用・途中棄却で `decide_round` と完全一致する。"""
    rng_data = np.random.default_rng(12345)
    rows = rng_data.normal(size=(4, 64))
    # 明示的に同点を作る（行 0 の上位 2 つが同値）
    rows[0, 5] = 4.5
    rows[0, 12] = 4.5
    policy = Sampling(temperature=0.9, top_p=0.92, top_k=12, min_p=0.02, presence=0.0, frequency=0.0, repetition=1.0)
    histories: list[tuple[int, ...]] = [(1,), (1, 5), (1, 5, 2), (1, 5, 2, 3)]
    vals = np.empty((4, policy.top_k), dtype=np.float64)
    idxs = np.empty((4, policy.top_k), dtype=np.int64)
    for i in range(4):
        order = np.argsort(-rows[i], kind="stable")[: policy.top_k]
        vals[i] = rows[i, order]
        idxs[i] = order
    for seed in range(25):
        drafts = (int(idxs[0, 0]), int(idxs[1, 0]), int(idxs[2, 1]))
        ref = decide_round(rows, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
        fast = decide_round_topk_rows(vals, idxs, 64, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
        assert fast == ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decide_round_cuda_matches_cpu_reference() -> None:
    """CUDA の `decide_round_cuda` が top_k=20（既定）・境界同点・top_k=0・penalty 付きで CPU 参照と一致する。"""
    gen = torch.Generator(device="cuda").manual_seed(77)
    logits = torch.randn((4, 4096), generator=gen, device="cuda", dtype=torch.bfloat16)
    # 境界同点テスト用に行 1 に多数の同値を入れる
    logits_tie = logits.clone()
    logits_tie[1, 100:130] = 3.5
    histories: list[tuple[int, ...]] = [(3, 3, 7), (3, 3, 7, 10), (3, 3, 7, 10, 20), (3, 3, 7, 10, 20, 30)]
    top0 = logits.argmax(dim=-1).cpu().tolist()
    drafts = (int(top0[0]), int(top0[1]), int(top0[2]))

    for mat, policy in (
        (logits, Sampling(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)),
        (logits_tie, Sampling(temperature=0.8, top_p=0.9, top_k=16, min_p=0.01)),
        (logits, Sampling(temperature=1.0, top_p=0.95, top_k=0, min_p=0.02)),
        (logits, Sampling(temperature=0.9, top_p=0.95, top_k=20, min_p=0.0, presence=0.3, frequency=0.1, repetition=1.1)),
    ):
        rows_cpu = mat.double().cpu().numpy()
        for seed in range(10):
            ref = decide_round(rows_cpu, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
            got = decide_round_cuda(mat, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
            assert got == ref, (policy, seed, got, ref)


def test_decide_round_cuda_tensor_helper_matches_cpu_reference_on_cpu_tensors() -> None:
    """`decide_round_cuda` 本体が CPU tensor 上でも CPU 参照と一致し、CPU backend の hook は None でフォールバックする。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    gen = torch.Generator().manual_seed(77)
    logits = torch.randn((4, 256), generator=gen, dtype=torch.bfloat16)
    histories: list[tuple[int, ...]] = [(3, 3, 7), (3, 3, 7, 10), (3, 3, 7, 10, 20), (3, 3, 7, 10, 20, 30)]
    top0 = logits.argmax(dim=-1).tolist()
    drafts = (int(top0[0]), int(top0[1]), int(top0[2]))
    policy = Sampling(temperature=0.9, top_p=0.95, top_k=20, min_p=0.01, presence=0.2, frequency=0.1, repetition=1.05)
    rows_cpu = logits.double().numpy()
    for seed in range(5):
        ref = decide_round(rows_cpu, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
        got = decide_round_cuda(logits, drafts, policy=policy, histories=histories, rng=np.random.default_rng(seed))
        assert got == ref
    backend = TorchDeviceBackend("cpu")
    assert backend.decide_speculative_round(logits, drafts, policy=policy, histories=histories, rng=np.random.default_rng(0)) is None


def test_decide_round_topk_rows_soft_draft_q_exact_marginal_and_parity() -> None:
    """疎なソフト提案分布 `SparseDist` が `decide_round` と完全一致し、部分重複支持でも厳密に target 周辺分布 p に一致する。"""
    p = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=np.float64)
    # 提案分布 q は語彙 5..7（p=0 の語彙）にも確率を持ち、p と部分重複する
    q_ids = np.array([0, 2, 4, 6], dtype=np.int64)
    q_probs = np.array([0.30, 0.30, 0.20, 0.20], dtype=np.float64)
    q_sparse = SparseDist(ids=q_ids, probs=q_probs)
    q_dense = np.zeros(8, dtype=np.float64)
    q_dense[q_ids] = q_probs
    row0 = np.full(8, -1e9, dtype=np.float64)
    row0[:5] = np.log(p)
    rows = np.stack([row0, row0])
    policy = Sampling(temperature=1.0, top_p=1.0, top_k=5, min_p=0.0)
    vals = np.stack([row0[:5], row0[:5]])
    idxs = np.stack([np.arange(5, dtype=np.int64), np.arange(5, dtype=np.int64)])

    # 1. decide_round (dense q) と完全一致
    for seed in range(20):
        for d in q_ids.tolist():
            ref = decide_round(rows, (d,), policy=policy, histories=[(), ()], rng=np.random.default_rng(seed), draft_q=[q_dense])
            got = decide_round_topk_rows(vals, idxs, 8, (d,), policy=policy, histories=[(), ()], rng=np.random.default_rng(seed), draft_q=[q_sparse])
            assert got == ref

    # 2. χ² 検定（20,000 試行、df=4、α=0.001 臨界値 18.467）で周辺分布が厳密に p に一致する
    rng = np.random.default_rng(20261213)
    trials = 20000
    counts = np.zeros(5, dtype=np.float64)
    for _ in range(trials):
        d = int(rng.choice(q_ids, p=q_probs))
        out = decide_round_topk_rows(vals, idxs, 8, (d,), policy=policy, histories=[(), ()], rng=rng, draft_q=[q_sparse])
        counts[out.tokens[0]] += 1
    chi2 = float(np.sum((counts - p * trials) ** 2 / (p * trials)))
    assert chi2 < 18.467, f"chi2={chi2}"

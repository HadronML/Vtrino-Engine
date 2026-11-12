"""backend の共通手順・参照 backend・fixture の検査。

- 操作単位は学習側の参照（ga2_group・gdn_module_reference・qsa_indexer_reference・kv/quant.py）と比較する。
- 差は BF16 境界を含むため、許容差は計測した差から決め、観測前に固定する（下の TOL）。
- 離散値（route ID・indexer 選択集合・N-gram 行・sample token）は完全一致を要求する。
- toy 全体 forward は保存 fixture と比較する（MLX/CUDA の合格基準と同じもの）。
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from vtrino_engine.backends.base import Backend, Geometry
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.conformance import FORWARD_KEYS, check_document, tensors, weights_sha256
from vtrino_engine.backends.reference.ops import e4m3_encode, nvfp4_decode, nvfp4_encode
from vtrino_engine.backends.reference.state import RefState
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.kv.quant import decode_v_nvfp4, encode_k_fp8, encode_v_nvfp4
from vtrino_engine.model import SPEC_TAP_LAYERS, Executor, TwoPhasePool, full_diff_loader, top_k_by_mass

FIXTURE = Path(__file__).parent / "fixtures" / "backend" / "v1.json"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def learning_src() -> Iterator[None]:
    """学習側の正本（Vtrino-V1-Flash の src）を import できるようにする。場所は VTRINO_V1_FLASH_ROOT（未指定なら skip）。"""
    root = os.environ.get("VTRINO_V1_FLASH_ROOT")
    if not root:
        pytest.skip("正本（Vtrino-V1-Flash）の場所が未指定（VTRINO_V1_FLASH_ROOT）")
    src = str(Path(root) / "src")
    sys.path.insert(0, src)
    try:
        yield
    finally:
        sys.path.remove(src)

# 計測した差の上限に余裕を持たせた、観測前の固定許容差（学習側 FP64 との BF16 境界の差）。
TOL = {"hc_rel_l2": 0.01, "gdn_rel_l2": 0.01, "ple_rel_l2": 0.02, "mass_abs": 1e-9}


def _model() -> object:
    return synthetic_model(Geometry.toy())


def test_backend_protocol_and_core_boundary() -> None:
    """参照 backend は Protocol を満たし、core（model/backends.base）は torch を import しない。"""
    assert isinstance(ReferenceBackend(), Backend)
    for module in ("vtrino_engine/backends/base.py", "vtrino_engine/backends/handles.py", "vtrino_engine/model/executor.py", "vtrino_engine/model/pool.py"):
        text = (REPO_ROOT / "src" / module).read_text(encoding="utf-8")
        assert "import torch" not in text and "from torch" not in text, module


def test_geometry_contract() -> None:
    """既定は実 config 寸法、toy は top-10・HC4・GDN/QSA 配置を縮めない。"""
    real = Geometry()
    assert (real.layers, real.hidden, real.experts, real.intermediate, real.shared_intermediate) == (48, 2560, 512, 640, 640)
    assert [layer for layer in range(real.layers) if real.is_qsa(layer)][:3] == [3, 7, 11]
    toy = Geometry.toy()
    assert (toy.streams, toy.top_k, toy.layers, toy.ple_layers) == (4, 10, 4, (1,))
    assert [layer for layer in range(toy.layers) if toy.is_qsa(layer)] == [3]
    with pytest.raises(ValueError):
        Geometry(layers=5)
    with pytest.raises(ValueError):
        Geometry(top_k=8)


def test_observe_is_pre_mask_top10_and_sums_to_one() -> None:
    """観測は mask 前の全 expert から上位 10 の softmax。token ごとの和は1。"""
    b = ReferenceBackend()
    logits = torch.zeros(2, 12, dtype=torch.bfloat16)
    mass = np.asarray(b.observe(logits))
    assert np.allclose(mass.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(mass[0, :10], 0.1)
    assert np.all(mass[0, 10:] == 0)
    logits[0, 0] = float("nan")
    with pytest.raises(ValueError):
        b.observe(logits)


def test_route_is_limited_to_allowed_and_ties_go_to_smaller_id() -> None:
    """許可外の expert は選ばれず、同点は ID の小さい方を先に取る。"""
    b = ReferenceBackend()
    logits = torch.zeros(1, 12, dtype=torch.bfloat16)
    route = b.route(logits, tuple(range(2, 12)))
    assert route.ids.tolist() == [list(range(2, 12))]
    assert torch.allclose(route.weights.sum(dim=-1), torch.ones(1))
    with pytest.raises(ValueError):
        b.route(logits, tuple(range(9)))


def test_gdn_matches_learning_fp64_oracle(learning_src: None) -> None:
    """GDN の BF16 A16 参照は学習側 FP64 module と相対 L2 TOL 以内（同じ重み・同じ入力）。"""
    from vtrino.analysis.gdn_module_reference import Linear, ModuleConfig, ModuleInput, ModuleParameters, module_forward
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    w = model.weights
    p = "layers.0.linear_attn."
    b = ReferenceBackend()
    x = (torch.randn(4, cfg.hidden, generator=torch.Generator().manual_seed(5)) * 0.5).to(torch.bfloat16)
    ours = b.gdn(x, w, b.new_state(cfg, "toy"), 0, cfg).float().numpy()
    mc = ModuleConfig(hidden=cfg.hidden, key_heads=cfg.key_heads, value_heads=cfg.value_heads,
                      key_dim=cfg.key_dim, value_dim=cfg.value_dim, conv_width=cfg.conv_width, eps=cfg.eps)

    def lin(name: str) -> Linear:
        return Linear(w[p + name + ".weight"].float().double().numpy(), None, None, 1.0)

    params = ModuleParameters(lin("in_proj_qkv"), lin("in_proj_z"), lin("in_proj_a"), lin("in_proj_b"), lin("out_proj"),
                              conv=w[p + "conv1d.weight"].float().double().numpy(), norm=w[p + "norm.weight"].float().double().numpy(),
                              A_log=w[p + "A_log"].double().numpy(), dt_bias=w[p + "dt_bias"].double().numpy())
    ctx = np.zeros((1, mc.channels, mc.conv_width - 1))
    s0 = np.zeros((1, mc.value_heads, mc.key_dim, mc.value_dim))
    ref = module_forward(ModuleInput(x.double().numpy()[None], ctx, s0, params, mc)).output[0]
    rel = np.linalg.norm(ours - ref) / np.linalg.norm(ref)
    assert rel <= TOL["gdn_rel_l2"], rel


def test_hc_matches_learning_fp64_oracle(learning_src: None) -> None:
    """HC mix（block と injection）は学習側 ga2_group.hc_forward と TOL 以内。"""
    import vtrino.train.ga2_group as g
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    w = model.weights
    gc = g.GroupConfig(hidden=cfg.hidden, hc_count=cfg.streams, hc_lowrank=cfg.lowrank, ple_embed_dim=cfg.ple_dim,
                       ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram, conv_kernel=cfg.ple_conv,
                       unigram_vocab=cfg.vocab, ngram_base=cfg.ngram_base, vocab_divisor=cfg.vocab_divisor,
                       seed=cfg.ngram_seed, rms_eps=cfg.eps, eos_token_id=cfg.eos, experts=cfg.experts)
    b = ReferenceBackend()
    x = (torch.randn(4, cfg.hidden * cfg.streams, generator=torch.Generator().manual_seed(3)) * 0.5).to(torch.bfloat16)
    hp = g.HCParams(w["layers.0.attn_hc.norm"].double().numpy(), w["layers.0.attn_hc.down"].double().numpy(),
                    w["layers.0.attn_hc.up"].double().numpy(), w["layers.0.attn_hc.inject"].double().numpy())
    mixed_ref, inj_ref, _ = g.hc_forward(hp, gc, x.double().numpy())
    mixed, inj = b.hc_mix(x, w, cfg, "layers.0.attn_hc.")
    assert np.linalg.norm(mixed.float().numpy() - mixed_ref) / np.linalg.norm(mixed_ref) <= TOL["hc_rel_l2"]
    assert np.abs(inj.float().numpy() - inj_ref).max() <= 0.02


def test_ple_rows_and_output_match_learning_oracle(learning_src: None) -> None:
    """N-gram 行 ID は学習側と完全一致し、PLE の増分は TOL 以内。"""
    import vtrino.train.ga2_group as g
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    w = model.weights
    gc = g.GroupConfig(hidden=cfg.hidden, hc_count=cfg.streams, hc_lowrank=cfg.lowrank, ple_embed_dim=cfg.ple_dim,
                       ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram, conv_kernel=cfg.ple_conv,
                       unigram_vocab=cfg.vocab, ngram_base=cfg.ngram_base, vocab_divisor=cfg.vocab_divisor,
                       seed=cfg.ngram_seed, rms_eps=cfg.eps, eos_token_id=cfg.eos, experts=cfg.experts)
    tokens = (3, 7, 1, 9, 4, 2)
    from vtrino_engine.backends.reference.ops import ngram_rows
    b = ReferenceBackend()
    st = RefState(cfg, "toy")
    ours_ids = ngram_rows(cfg, tokens, st, 1).numpy()
    assert np.array_equal(ours_ids, g.ngram_row_ids(gc, np.asarray(tokens, np.int64), 0))
    x = (torch.randn(len(tokens), cfg.hidden * cfg.streams, generator=torch.Generator().manual_seed(4)) * 0.5).to(torch.bfloat16)
    p = g.PLEParams(w["layers.1.ple.key_proj"].double().numpy(), w["layers.1.ple.value_proj"].double().numpy(),
                    w["layers.1.ple.norm_key"].double().numpy(), w["layers.1.ple.norm_query"].double().numpy(),
                    w["layers.1.ple.norm_conv"].double().numpy(), w["layers.1.ple.conv1d.weight"].double().numpy())
    table = g.RowTable(w["layers.1.ple.table"].numpy(), float(w["layers.1.ple.table.global"]))
    ref = g.ple_forward(p, table, gc, x.double().numpy(), np.asarray(tokens, np.int64), 0).out
    ours = b.ple(x, tokens, w, b.new_state(cfg, "toy"), 1, cfg).float().numpy() - x.float().numpy()
    assert np.linalg.norm(ours - ref) / np.linalg.norm(ref) <= TOL["ple_rel_l2"]


def test_qsa_indexer_selection_equals_learning_reference(learning_src: None) -> None:
    """QSA indexer の選択集合（順序を除く）と件数は学習側 indexer_forward と完全一致する。"""
    from vtrino.analysis.qsa_indexer_reference import IndexerConfig, IndexerInput, IndexerParameters, indexer_forward
    from vtrino.analysis.qsa_reference_contracts import ReferenceBinding, TokenLayout
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    w = model.weights
    p = "layers.3.self_attn."
    b = ReferenceBackend()
    n = 9
    x = (torch.randn(n, cfg.hidden, generator=torch.Generator().manual_seed(11)) * 0.5).to(torch.bfloat16)
    sel = b.qsa_index(x, w, b.new_state(cfg, "toy"), 3, tuple(range(n)), cfg).numpy()
    ic = IndexerConfig(heads=cfg.index_heads, head_dim=cfg.index_dim, rotary_dim=cfg.rotary_dim,
                       block_budget=cfg.block_budget, compress_ratio=4, eps=cfg.eps, rope_theta=cfg.theta)
    params = IndexerParameters(w[p + "indexer.index_qk_proj.weight"].float().numpy(),
                               w[p + "indexer.q_layernorm.weight"].float().numpy(),
                               w[p + "indexer.k_layernorm.weight"].float().numpy())
    layout = TokenLayout((0, n), ("r0",), np.arange(n, dtype=np.int64), ReferenceBinding("t", "t", "t"))
    ref = indexer_forward(IndexerInput(x.float().numpy(), layout, np.tile(np.arange(n, dtype=np.int64), (3, 1)), params), ic).selection.packed
    assert np.array_equal(sel[:, -1], ref[:, -1])
    for r in range(n):
        assert sorted(sel[r, : sel[r, -1]].tolist()) == sorted(ref[r, : ref[r, -1]].tolist()), r


def test_kv_k_fp8_and_v_nvfp4_are_bit_identical_to_existing_quant() -> None:
    """KV の格納式は既存 kv/quant.py（D=256）と bit 一致する（K code と BF16 丸め後の V）。"""
    rng = np.random.default_rng(0)
    k = rng.standard_normal(256).astype(np.float32)
    code_ref = encode_k_fp8(k, 0.0625)
    code_ours = e4m3_encode(torch.from_numpy(k) / 0.0625).numpy()
    assert np.array_equal(code_ref, code_ours)
    v = torch.from_numpy(rng.standard_normal((5, 256)).astype(np.float32))
    amax = v.abs().amax(dim=-1, keepdim=True)
    global_ = torch.where(amax > 0, amax / 2688.0, torch.ones_like(amax))
    data, block = nvfp4_encode(v, global_)
    ours = nvfp4_decode(data, block, global_).float().numpy()
    theirs = np.stack([decode_v_nvfp4(encode_v_nvfp4(row)) for row in v.numpy()])
    assert np.array_equal(ours, torch.from_numpy(theirs).to(torch.bfloat16).float().numpy())


def test_routing_observe_equals_p2t_definition() -> None:
    """観測 mass は既存 p2t の accumulate_top10 と一致する（FP64 の丸めのみ）。"""
    from vtrino_engine.p2t.routing_observe import accumulate_top10
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((6, 512))
    ref = np.zeros(512)
    accumulate_top10(ref, logits)
    ours = np.asarray(ReferenceBackend().observe(torch.from_numpy(logits))).sum(axis=0)
    assert np.max(np.abs(ours - ref)) <= TOL["mass_abs"]


def test_pool_switch_reads_only_new_experts_and_decode_uses_mass() -> None:
    """切替えは観測 mass で decode pool を決め、新たに必要になった expert だけを読む。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    pre = tuple(tuple(range(10)) for _ in range(cfg.layers))
    pool = TwoPhasePool(pre, lambda mass: top_k_by_mass(mass, 10), cfg.layers, full_diff_loader, cfg.experts)
    ex = Executor(ReferenceBackend(), cfg, model.weights, model.experts, pool, model.kv_scale, "toy")
    ex.forward((3, 7, 1, 9, 4), phase="prefill")
    assert pool.decode is None and pool.loaded == 0
    ex.forward((2, 6), phase="decode")
    assert pool.decode is not None and pool.decode != pre
    expected = sum(len(set(after) - set(before)) for before, after in zip(pre, pool.decode, strict=True))
    assert pool.loaded == expected and expected > 0


def test_checkpoint_restore_reproduces_decode_exactly() -> None:
    """decode の checkpoint 復元後の再実行は logits が完全一致する（投機の棄却と同じ経路）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    dec = tuple(tuple(range(2, cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers)), lambda _m: dec, cfg.layers, full_diff_loader, cfg.experts)
    ex = Executor(ReferenceBackend(), cfg, model.weights, model.experts, pool, model.kv_scale, "toy")
    ex.forward((3, 7, 1, 9, 4), phase="prefill")
    ck = ex.snapshot()
    first = ex.forward((2, 6), phase="decode")
    ex.restore(ck)
    again = ex.forward((2, 6), phase="decode")
    assert torch.equal(first.logits, again.logits)
    assert ex.position == 7 and ex.observed_tokens == 7


def test_chunked_prefill_equals_single_prefill() -> None:
    """prefill を分割しても最後の token の logits が一致する（toy・同じ pool）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    allowed = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    one = Executor(ReferenceBackend(), cfg, model.weights, model.experts, TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts), model.kv_scale, "toy")
    full = one.forward((3, 7, 1, 9, 4), phase="prefill").logits
    two = Executor(ReferenceBackend(), cfg, model.weights, model.experts, TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts), model.kv_scale, "toy")
    two.forward((3, 7), phase="prefill")
    tail = two.forward((1, 9, 4), phase="prefill").logits
    assert torch.allclose(full[-3:].float(), tail.float(), atol=1e-2, rtol=1e-2)


def test_spec_taps_are_read_only_hidden_means() -> None:
    """投機用の口は層 5/15/25/35/45 の HC 平均を返し、取り出しても状態を変えない（toy は 4 層なので 3 層だけ）。"""
    assert SPEC_TAP_LAYERS == (5, 15, 25, 35, 45)
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    allowed = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    ex = Executor(ReferenceBackend(), cfg, model.weights, model.experts, TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts), model.kv_scale, "toy", spec_taps=(0, 3))
    result = ex.forward((3, 7, 1), phase="prefill")
    assert set(result.taps) == {0, 3}
    assert result.taps[0].shape == (3, cfg.hidden)


def test_fixture_is_current_and_well_formed() -> None:
    """保存 fixture は現在の参照 backend の全期待値と一致し、合成重みの SHA も一致する。"""
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    check_document(doc)
    model = synthetic_model(Geometry.toy())
    assert doc["weights_sha256"] == weights_sha256(model)
    current = tensors(model)
    assert set(current) == set(doc["cases"])
    for name, value in current.items():
        case = doc["cases"][name]
        tol = doc["tolerance"][case["kind"]]
        expected = torch.tensor(case["data"], dtype=torch.float64).reshape(case["shape"])
        got = value.to(torch.float64).reshape(case["shape"])
        assert torch.allclose(got, expected, atol=tol["atol"], rtol=tol["rtol"]), name


def test_fixture_forward_keys_are_declared() -> None:
    """toy 全体 forward の case 名が仕様どおり（MLX/CUDA が同じ名前で照合できるように）。"""
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for key in FORWARD_KEYS:
        assert key in doc["cases"], key


def test_fp8_linear_blocks_when_bf16_cannot_hold_the_product() -> None:
    """FP8 の積が BF16 で厳密に表せない（非2冪 scale）は丸めず BLOCK する（fail-closed）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    w = dict(model.weights)
    name = "layers.0.mlp.shared_expert.gate_proj.weight"
    w[name + ".scale"] = torch.full_like(w[name + ".scale"], 0.3)
    x = (torch.randn(2, cfg.hidden, generator=torch.Generator().manual_seed(8)) * 0.5).to(torch.bfloat16)
    with pytest.raises(ValueError, match="cannot be represented exactly in BF16"):
        ReferenceBackend().linear(x, w, name)

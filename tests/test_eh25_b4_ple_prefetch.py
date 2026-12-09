"""B4: PLE N-gram の草案時先読み（背景 thread で gather し、`host_rows` が再利用する。値・state は bit 一致）。"""

from __future__ import annotations

import torch

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.ngram_math import ngram_row_ids
from vtrino_engine.backends.reference.state import RefState
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend


def test_ple_prefetch_reuses_background_gather_for_block_and_per_token_bit_identically() -> None:
    """`prefetch_ple_rows` の結果が block 一括（verify_whole）と token ごと（_rowwise）の両方で再利用され、通常経路と bit 一致する。"""
    cfg = Geometry.toy()
    weights = synthetic_model(cfg).weights
    layer = cfg.ple_layers[0]
    table = weights[f"layers.{layer}.ple.table"]
    assert isinstance(table, torch.Tensor)
    tokens = (3, 7, 1, 9)

    b = TorchDeviceBackend("cpu", fused_routed=False)
    b._host_checked[id(table)] = table
    st = RefState(cfg, "toy")
    hist_before = list(st.data.get(f"ngram.{layer}.history", [cfg.eos] * (cfg.ngram_size - 1)))

    # 基準: 先読みなしの通常 host_rows
    hist = list(hist_before)
    per_tok_ids: list[torch.Tensor] = []
    all_ids_list: list[int] = []
    for t in tokens:
        rows_t, hist = ngram_row_ids(cfg, (t,), hist)
        flat_t = [int(v) for row in rows_t for v in row]
        per_tok_ids.append(torch.tensor(flat_t, dtype=torch.int64))
        all_ids_list.extend(flat_t)
    all_ids = torch.tensor(all_ids_list, dtype=torch.int64)
    want_all = b.host_rows(table, all_ids, "ple table")
    want_toks = [b.host_rows(table, tids, "ple table") for tids in per_tok_ids]

    # 先読みあり（block 全体）: state は書き換わらず、block 全体と token ごとの両方が hit して bit 一致
    submitted = b.prefetch_ple_rows(tokens, weights, st, cfg)
    assert submitted == len(all_ids_list)
    assert b.ple_prefetch_submitted == 1
    assert list(st.data.get(f"ngram.{layer}.history", [cfg.eos] * (cfg.ngram_size - 1))) == hist_before

    got_all = b.host_rows(table, all_ids, "ple table")
    assert torch.equal(got_all, want_all)
    assert b.ple_prefetch_hits == 1

    for tids, want_t in zip(per_tok_ids, want_toks, strict=True):
        got_t = b.host_rows(table, tids, "ple table")
        assert torch.equal(got_t, want_t)
    assert b.ple_prefetch_hits == 1 + len(tokens)


def test_ple_prefetch_anchor_then_block_does_not_change_ple_output() -> None:
    """草案前（anchor のみ）→ 草案後（block 全体）の 2 回先読みしても、PLE の出力と state が先読みなしと bit 一致する。"""
    cfg = Geometry.toy()
    weights = synthetic_model(cfg).weights
    layer = cfg.ple_layers[0]
    table = weights[f"layers.{layer}.ple.table"]
    assert isinstance(table, torch.Tensor)
    tokens = (5, 2, 8, 4)
    x = (torch.randn(len(tokens), cfg.hidden * cfg.streams, generator=torch.Generator().manual_seed(17)) * 0.5).to(torch.bfloat16)

    b_ref = TorchDeviceBackend("cpu", fused_routed=False)
    b_ref.ple_warm = False
    b_ref._host_checked[id(table)] = table
    st_ref = RefState(cfg, "toy")
    want = [b_ref.ple(x[j:j + 1], (t,), weights, st_ref, layer, cfg) for j, t in enumerate(tokens)]

    b_pf = TorchDeviceBackend("cpu", fused_routed=False)
    b_pf._host_checked[id(table)] = table
    st_pf = RefState(cfg, "toy")
    b_pf.prefetch_ple_rows((tokens[0],), weights, st_pf, cfg)
    b_pf.prefetch_ple_rows(tokens, weights, st_pf, cfg)
    got = [b_pf.ple(x[j:j + 1], (t,), weights, st_pf, layer, cfg) for j, t in enumerate(tokens)]

    for j in range(len(tokens)):
        assert torch.equal(got[j], want[j])
    assert torch.equal(st_pf.data[f"ple.{layer}.conv"], st_ref.data[f"ple.{layer}.conv"])
    assert st_pf.data[f"ngram.{layer}.history"] == st_ref.data[f"ngram.{layer}.history"]
    assert b_pf.ple_prefetch_hits == len(tokens)

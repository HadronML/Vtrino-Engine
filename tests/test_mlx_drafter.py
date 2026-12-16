"""MLX 版 DFlash2 drafter の二系統の検査（CPU/Metal、1 プロセス・直列）。

基準（親が固定。変更しない）:
- 論理 F32 は保存済み学習側 golden と比較する（実装の一致）。
- 配布 NVFP4 は同じ fixture の 36 線形に学習側 recipe を適用した torch 参照と比較する。
- 草案 token・候補・経路は完全一致、logits・hidden の最大差は各 0.05 以下。
torch はテストの参照計算だけで使い、MLX の本体には持ち込まない。
GPU 禁止時は pytest 起動前に mx.set_default_device(mx.cpu) を明示する。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "dflash2"
TOL = 0.05  # 親が固定した基準（草案 logits・hidden の最大差）


def _meta() -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / "drafter_toy.json").read_text(encoding="utf-8"))


def _shape(meta: dict[str, Any]) -> Any:
    from vtrino_engine.backends.mlx.drafter import MLXDrafterShape

    s = meta["shape"]
    return MLXDrafterShape(hidden=s["hidden"], layers=s["layers"], heads=s["heads"], kv_heads=s["kv_heads"],
                           head_dim=s["head_dim"], intermediate=s["intermediate"], layer_ids=tuple(s["layer_ids"]),
                           vocab=s["vocab"], mask_id=s["mask_id"], rank=s["rank"], top_k=s["top_k"], group=s["group"],
                           taps=s["taps"], window=s["window"], rope_theta=s["rope_theta"], eps=s["eps"])


def _raw() -> dict[str, np.ndarray]:
    """fixture の safetensors を MLX で読み、FP32 の numpy にする（bf16 は FP32 へ広げる。値は変えない）。"""
    loaded = mx.load(str(FIXTURE_DIR / "drafter_toy.safetensors"))
    return {k: np.array(v.astype(mx.float32)) for k, v in loaded.items()}


def _case(meta: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in meta["cases"] if c["name"] == name)


@pytest.mark.parametrize(("case_name", "block"), [("c0", 8), ("c0", 4), ("c1", 8), ("c1", 4)])
def test_mlx_drafter_matches_the_training_side_fixture(case_name: str, block: int) -> None:
    """草案・候補・経路が学習側 fixture と完全一致し、hidden・logits の最大差は 0.05 以下。"""
    from vtrino_engine.backends.mlx.drafter import mlx_draft_block, mlx_project_context, mlx_weights
    from vtrino_engine.errors import BlockError

    meta, raw = _meta(), _raw()
    shape = _shape(meta)
    logical = {k.removeprefix("weights/"): v for k, v in raw.items() if k.startswith("weights/")}
    # 論理 F32 はテスト内の計算へ直接渡す。配布入口は引き続き拒否する。
    with pytest.raises(BlockError, match="tensor names missing="):
        mlx_weights(shape, logical)
    weights = {name: mx.array(value, dtype=mx.float32) for name, value in logical.items()}
    case = _case(meta, case_name)
    t = int(case["anchor_pos"])
    lo = max(0, t + 1 - shape.window)
    taps = {k: mx.array(raw[f"{case_name}/tap{k}"][lo:t]).astype(mx.bfloat16) for k in shape.layer_ids}
    context = mlx_project_context(weights, shape, taps, anchor_pos=t - lo - 1)
    out = mlx_draft_block(weights, shape, context=context, anchor_id=case["anchor_id"],
                          embed=mx.array(raw["embed"]).astype(mx.bfloat16), lm_head=mx.array(raw["lm_head"]).astype(mx.bfloat16),
                          block=block, context_start=lo)
    key = f"{case_name}/b{block}"
    assert list(out.draft_tokens) == meta["results"][f"{case_name}-b{block}"]["draft"]
    assert list(out.draft_tokens) == raw[f"{key}/draft"].astype(np.int64).tolist()
    assert np.array_equal(np.array(out.candidate_ids), raw[f"{key}/candidates"].astype(np.int64))
    assert list(out.path_indices) == raw[f"{key}/path"].astype(np.int64).tolist()
    logits = np.array(out.logits.astype(mx.float32))
    hidden = np.array(out.hidden.astype(mx.float32))
    assert float(np.abs(logits - raw[f"{key}/logits"]).max()) <= TOL
    assert float(np.abs(hidden - raw[f"{key}/hidden"]).max()) <= TOL
    print(f"F32 {case_name}-b{block}: logits={np.abs(logits - raw[f'{key}/logits']).max():.9g}, "
          f"hidden={np.abs(hidden - raw[f'{key}/hidden']).max():.9g}")


@pytest.mark.parametrize(("case_name", "block"), [("c0", 8), ("c0", 4), ("c1", 8), ("c1", 4)])
def test_mlx_nvfp4_drafter_matches_same_fixture_qdq_reference(
    case_name: str, block: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同じ 36 線形・学習側 recipe の QDQ を持つ torch 参照に、配布入口の MLX を照合する。"""
    import torch
    from safetensors.torch import load_file

    from tests.test_dflash2_drafter import _shape as reference_shape
    from tests.test_mlx_draft_source import _mx
    from vtrino_engine.backends.mlx.drafter import mlx_draft_block, mlx_project_context, mlx_weights
    from vtrino_engine.backends.reference.drafter import DrafterWeights, draft_block, project_context
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors
    from vtrino_engine.dist.drafter_layout import is_linear

    # 群 A と同じ学習側正本。Engine の decoder を oracle として使い回さない。
    train_src = Path(__file__).resolve().parents[2] / "Vtrino-V1-Flash" / "src"
    if not train_src.is_dir():
        pytest.skip(f"training-side repo not present: {train_src}")
    monkeypatch.syspath_prepend(str(train_src))
    from vtrino.analysis import nvfp4_reference as nv_ref

    meta = _meta()
    raw = load_file(str(FIXTURE_DIR / "drafter_toy.safetensors"), device="cpu")
    logical = {k.removeprefix("weights/"): v for k, v in raw.items() if k.startswith("weights/")}
    shape, ref_shape = _shape(meta), reference_shape(meta)
    linears = {"fc.weight"} | {
        f"layers.{i}.{part}.{proj}_proj.weight"
        for i in range(shape.layers)
        for part, projections in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
        for proj in projections
    }
    assert len(linears) == 36
    assert linears == {name for name in logical if is_linear(name)}
    assert len(logical) == 81
    packed = file_tensors(logical)
    oracle = {}
    for name, value in logical.items():
        if name in linears:
            quant = nv_ref.quantize(value.float().numpy())
            base = name.removesuffix(".weight")
            assert np.array_equal(packed[base + ".weight"][1].numpy(), quant.data), name
            assert np.array_equal(packed[base + ".weight_scale"][1].numpy(), quant.scales), name
            assert packed[base + ".weight_scale_2"][1].item() == float(quant.global_scale), name
            value = torch.from_numpy(nv_ref.unpack(quant).astype(np.float32))
        # 非線形 45 本も配布と同じ BF16。torch はこの QDQ 値を F32 の計算に使う。
        oracle[name] = value.to(torch.bfloat16).float()
    ref_weights = DrafterWeights.from_logical(ref_shape, oracle)
    weights = mlx_weights(shape, {name: _mx(value) for name, (_dtype, value) in packed.items()})
    for name, expected in oracle.items():
        assert np.array_equal(np.array(weights[name].astype(mx.float32)), expected.numpy()), name  # 線形は BF16 で常駐（E-H19）

    case = _case(meta, case_name)
    t = int(case["anchor_pos"])
    lo = max(0, t + 1 - shape.window)
    ref_taps = {k: raw[f"{case_name}/tap{k}"][lo:t] for k in shape.layer_ids}
    ref_context = project_context(ref_weights, ref_shape, ref_taps, anchor_pos=t - lo - 1)
    reference = draft_block(ref_weights, ref_shape, context=ref_context, anchor_id=case["anchor_id"],
                            embed=raw["embed"], lm_head=raw["lm_head"], block=block, context_start=lo)
    taps = {k: _mx(value) for k, value in ref_taps.items()}
    context = mlx_project_context(weights, shape, taps, anchor_pos=t - lo - 1)
    out = mlx_draft_block(weights, shape, context=context, anchor_id=case["anchor_id"],
                          embed=_mx(raw["embed"]), lm_head=_mx(raw["lm_head"]), block=block, context_start=lo)
    assert out.draft_tokens == reference.draft_tokens
    assert np.array_equal(out.candidate_ids, reference.candidate_ids.numpy())
    assert out.path_indices == reference.path_indices
    assert tuple(out.hidden.shape) == tuple(reference.hidden.shape) == (block - 1, shape.hidden)
    assert tuple(out.logits.shape) == tuple(reference.logits.shape) == (block - 1, shape.vocab)
    logits_error = float(np.abs(np.array(out.logits.astype(mx.float32)) - reference.logits.float().numpy()).max())
    hidden_error = float(np.abs(np.array(out.hidden.astype(mx.float32)) - reference.hidden.float().numpy()).max())
    assert logits_error <= TOL
    assert hidden_error <= TOL
    print(f"NVFP4 {case_name}-b{block}: logits={logits_error:.9g}, hidden={hidden_error:.9g}")

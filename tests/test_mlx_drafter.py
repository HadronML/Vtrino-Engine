"""MLX 版 DFlash2 drafter（E-G）の検査。Metal が要る（無ければ skip）。1 プロセス・直列で実行する。

基準（親が事前に固定。変更しない）:
- toy fixture（tests/fixtures/dflash2）で、MLX drafter の草案 token・候補・経路が reference と完全一致。
- 草案 logits の最大差 ≤ 0.05（fixture の学習側参照値と、MLX 版の両方に対して）。
- hidden の最大差も同じ基準（≤ 0.05）で報告する。
torch は import しない（MLX 経路へ持ち込まない）。fixture の読込みは safetensors の numpy 経路で行う。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")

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


@metal_only
@pytest.mark.parametrize(("case_name", "block"), [("c0", 8), ("c0", 4), ("c1", 8), ("c1", 4)])
def test_mlx_drafter_matches_the_training_side_fixture(case_name: str, block: int) -> None:
    """草案・候補・経路が学習側 fixture と完全一致し、hidden・logits の最大差は 0.05 以下。"""
    from vtrino_engine.backends.mlx.drafter import mlx_draft_block, mlx_project_context, mlx_weights

    meta, raw = _meta(), _raw()
    shape = _shape(meta)
    weights = mlx_weights(shape, {k.removeprefix("weights/"): v for k, v in raw.items() if k.startswith("weights/")})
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

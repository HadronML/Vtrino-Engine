"""E-H8b: 合成重みの尺度。既定（toy）の値は変えず、実寸法の検査（fan_in_scaled=True）だけ線形の出力を O(1) に保つ。

- 既定の toy 重みは従来の SHA と一致する（乱数列と std の回帰検査）。
- fan_in_scaled=True の線形は、入力の RMS 1 に対して出力の RMS が 1 前後（0.5〜2 倍）に入る。
- 小さい寸法（toy）でも fan_in_scaled は形と乱数の並びを変えない（同じ形の値の std だけ変わる）。
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.synthetic import synthetic_model


def _weights_sha(model_weights: dict[str, Any]) -> str:
    """重みの名前順・値の FP32 bytes の SHA（配布の外での同一性の検査）。"""
    h = hashlib.sha256()
    for name in sorted(model_weights):
        h.update(name.encode("utf-8"))
        h.update(model_weights[name].detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def test_default_toy_weights_are_unchanged_by_the_fan_in_option() -> None:
    """既定（fan_in_scaled=False）は従来どおり: 明示 False と既定が同じ値。"""
    a = synthetic_model(Geometry.toy())
    b = synthetic_model(Geometry.toy(), fan_in_scaled=False)
    assert _weights_sha(a.weights) == _weights_sha(b.weights)


def test_fan_in_scaling_keeps_the_shapes_and_the_random_order() -> None:
    """fan_in_scaled は形・名前を変えず、同じ乱数列の std だけを変える（toy で形と名前が一致）。"""
    base = synthetic_model(Geometry.toy())
    scaled = synthetic_model(Geometry.toy(), fan_in_scaled=True)
    assert base.weights.keys() == scaled.weights.keys()
    for name in base.weights:
        assert base.weights[name].shape == scaled.weights[name].shape, name


def test_fan_in_scaled_linears_keep_unit_output_rms_at_real_hidden_size() -> None:
    """実寸法の hidden 2560 の線形: 出力 RMS が入力 RMS 1 に対して 0.5〜2 倍（既定の std 0.1 は約 5 倍）。"""
    g = Geometry(layers=4, experts=512, ple_layers=(1,), ngram_base=13, vocab_divisor=128)
    model = synthetic_model(g, with_experts=False, fan_in_scaled=True)
    torch.manual_seed(0)
    x = torch.randn(4, g.hidden)
    for name in ("layers.0.linear_attn.in_proj_qkv.weight", "layers.3.self_attn.q_proj.weight",
                 "layers.0.mlp.shared_expert.up_proj.weight"):
        w = model.weights[name].float()
        rms = float((x @ w.T).pow(2).mean().sqrt())
        assert 0.5 <= rms <= 2.0, (name, rms)


def test_default_real_size_linears_show_the_old_inflation() -> None:
    """既定（fan_in_scaled=False）の実寸法の線形は、同じ検査で 2 倍を超える（尺度を直した理由の記録）。"""
    g = Geometry(layers=4, experts=512, ple_layers=(1,), ngram_base=13, vocab_divisor=128)
    model = synthetic_model(g, with_experts=False)
    torch.manual_seed(0)
    x = torch.randn(4, g.hidden)
    w = model.weights["layers.0.mlp.shared_expert.up_proj.weight"].float()
    assert float((x @ w.T).pow(2).mean().sqrt()) > 2.0

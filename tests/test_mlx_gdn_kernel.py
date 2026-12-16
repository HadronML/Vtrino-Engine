"""E-H18 B 段 4（実験、既定 off）: GDN の decode・検証 block を 1 kernel で（`--mlx-gdn-kernel`）。

- 既定は off（従来の chunk 版、bit 一致）。on は 1〜15 行だけ kernel、16 行以上（prefill）は従来の経路。
- on と off の差は FP32 の加算の順だけ: 実寸（48 value head・16 key head・128×128）で、出力（BF16）の差は BF16 の数 ulp、
  再帰の状態 S の差は相対 1e-3 以内（q・k・v の BF16 の丸めが境界で 1 ulp 変わる分）で、20 step 続けても広がらない。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.errors import BlockError


def _weights(cfg: Any, rng: np.random.Generator) -> dict[str, Any]:
    kh, kd, vh, vd, h = cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim, cfg.hidden
    channels = 2 * kh * kd + vh * vd
    p = "layers.0.linear_attn."

    def bf(*shape: int, sc: float) -> Any:
        return mx.array((rng.standard_normal(shape) * sc).astype(np.float32)).astype(mx.bfloat16)

    return {p + "in_proj_qkv.weight": bf(channels, h, sc=h ** -0.5), p + "in_proj_z.weight": bf(vh * vd, h, sc=h ** -0.5),
            p + "in_proj_a.weight": bf(vh, h, sc=h ** -0.5), p + "in_proj_b.weight": bf(vh, h, sc=h ** -0.5),
            p + "out_proj.weight": bf(h, vh * vd, sc=(vh * vd) ** -0.5), p + "conv1d.weight": bf(channels, 4, sc=0.5),
            p + "A_log": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)), p + "dt_bias": mx.array(rng.uniform(-1, 1, vh).astype(np.float32)),
            p + "norm.weight": bf(vd, sc=0.2)}


def _np(a: Any) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def test_default_is_off_and_type_checked() -> None:
    assert MLXBackend().gdn_kernel is False
    with pytest.raises(BlockError, match="gdn_kernel"):
        MLXBackend(gdn_kernel=1)  # type: ignore[arg-type]


def test_on_matches_off_within_rounding_and_the_state_does_not_drift() -> None:
    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    rng = np.random.default_rng(0)
    w = _weights(cfg, rng)
    off, on = MLXBackend(gdn_kernel=False), MLXBackend(gdn_kernel=True)
    st_off, st_on = off.new_state(cfg, "a"), on.new_state(cfg, "a")
    for step, n in enumerate((1, 1, 3, 8, 1, 15, 2) + (1,) * 13):
        x = mx.array(rng.standard_normal((n, cfg.hidden)).astype(np.float32)).astype(mx.bfloat16)
        y_off, y_on = _np(off.gdn(x, w, st_off, 0, cfg)), _np(on.gdn(x, w, st_on, 0, cfg))
        scale = np.abs(y_off).max()
        assert np.abs(y_on - y_off).max() <= 0.02 * scale, step  # out_proj の後で BF16 の数 ulp 程度
        s_off, s_on = np.array(st_off.data["gdn.0.S"]), np.array(st_on.data["gdn.0.S"])
        # q・k・v の BF16 の丸めが境界で 1 ulp 変わると、その行の S が一時的に相対 1〜2e-3 ほど動く（Apple GPU 世代の FMA 差を含む）。
        # 20 step 続けても広がらず収束する（最終 step <= 1e-3）。
        s_rel = float(np.abs(s_on - s_off).max()) / max(float(np.abs(s_off).max()), 1e-30)
        assert s_rel <= 2e-3, (step, s_rel)
        if step == 19:
            assert s_rel <= 1e-3, (step, s_rel)
        assert np.array_equal(_np(st_off.data["gdn.0.ctx"]), _np(st_on.data["gdn.0.ctx"]))
    assert on.route_counts["gdn_kernel"] == 20


def test_on_keeps_prefill_rows_on_the_chunk_path() -> None:
    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    rng = np.random.default_rng(1)
    w = _weights(cfg, rng)
    off, on = MLXBackend(gdn_kernel=False), MLXBackend(gdn_kernel=True)
    x = mx.array(rng.standard_normal((16, cfg.hidden)).astype(np.float32)).astype(mx.bfloat16)
    assert np.array_equal(_np(on.gdn(x, w, on.new_state(cfg, "a"), 0, cfg)), _np(off.gdn(x, w, off.new_state(cfg, "a"), 0, cfg)))
    assert "gdn_kernel" not in on.route_counts


def test_gdn_rows_capture_1pass_matches_reference_at_real_size() -> None:
    """実寸 (VH=48, KH=16, D=128) で gdn_rows_capture の 1-pass kernel 出力と各位置状態が chunk 版と丸め差以内で一致する。"""
    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    rng = np.random.default_rng(7)
    w = _weights(cfg, rng)
    off, on = MLXBackend(gdn_kernel=False), MLXBackend(gdn_kernel=True)
    st_off, st_on = off.new_state(cfg, "cap"), on.new_state(cfg, "cap")
    # 事前に 3 token 進めて conv_ctx と S を非ゼロにする
    x_pre = mx.array(rng.standard_normal((3, cfg.hidden)).astype(np.float32)).astype(mx.bfloat16)
    off.gdn(x_pre, w, st_off, 0, cfg)
    on.gdn(x_pre, w, st_on, 0, cfg)
    x4 = mx.array(rng.standard_normal((4, cfg.hidden)).astype(np.float32)).astype(mx.bfloat16)
    y_off, st_list_off = off.gdn_rows_capture(x4, w, st_off, 0, cfg)
    y_on, st_list_on = on.gdn_rows_capture(x4, w, st_on, 0, cfg)
    y_off_np, y_on_np = _np(y_off), _np(y_on)
    assert np.abs(y_on_np - y_off_np).max() <= 0.02 * np.abs(y_off_np).max()
    assert len(st_list_on) == 4
    for t in range(4):
        assert np.array_equal(_np(st_list_off[t]["gdn.0.ctx"]), _np(st_list_on[t]["gdn.0.ctx"]))
        s_off_t = np.array(st_list_off[t]["gdn.0.S"])
        s_on_t = np.array(st_list_on[t]["gdn.0.S"])
        assert np.abs(s_on_t - s_off_t).max() <= 1e-3 * max(np.abs(s_off_t).max(), 1e-30)


def test_cli_rejects_the_flag_without_mlx(capsys: pytest.CaptureFixture[str]) -> None:
    from vtrino_engine.cli import main

    assert main(["serve", "--toy", "--backend", "reference", "--mlx-gdn-kernel", "on"]) == 2
    assert "--mlx-gdn-kernel can only be specified with --backend mlx" in capsys.readouterr().err


@pytest.mark.parametrize("chunk", [2, 16, 32, 64])
def test_gdn_scan_solve_tril_is_stable_on_correlated_keys(chunk: int) -> None:
    """相関の強い key 列（反復・符号反転）の 329 tok prefill でも `_gdn_scan` が発散・NaN せず 1 token 逐次参照と一致する。"""
    from vtrino_engine.backends.mlx.backend import _gdn_scan

    rng = np.random.default_rng(42)
    n, vh, kd, vd = 329, 4, 128, 128
    k_base = rng.standard_normal((1, vh, kd)).astype(np.float32)
    k_base /= np.linalg.norm(k_base, axis=-1, keepdims=True)
    kf_rep = np.repeat(k_base, n, axis=0)
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None, None].astype(np.float32)
    qf = kf_rep.copy() * (kd ** -0.5)
    vf = rng.standard_normal((n, vh, vd)).astype(np.float32)
    g = np.full((n, vh), -1e-4, dtype=np.float32)
    beta = np.full((n, vh), 0.99, dtype=np.float32)
    s0 = np.zeros((vh, kd, vd), dtype=np.float32)

    for k_arr in (kf_rep, kf_rep * signs):
        out, s = _gdn_scan(mx.array(qf), mx.array(k_arr), mx.array(vf), mx.array(g), mx.array(beta), mx.array(s0), chunk)
        mx.eval(out, s)
        o_np, s_np = np.array(out), np.array(s)
        assert np.isfinite(o_np).all() and np.isfinite(s_np).all()
        s_ref = s0.copy()
        o_ref = np.zeros_like(o_np)
        for t in range(n):
            s_ref = np.exp(g[t])[:, None, None] * s_ref
            pred = np.einsum("hk,hkv->hv", k_arr[t], s_ref)
            delta = beta[t][:, None] * (vf[t] - pred)
            s_ref = s_ref + np.einsum("hk,hv->hkv", k_arr[t], delta)
            o_ref[t] = np.einsum("hk,hkv->hv", qf[t], s_ref)
        assert np.max(np.abs(o_np - o_ref)) < 1e-5
        assert np.max(np.abs(s_np - s_ref)) < 1e-4

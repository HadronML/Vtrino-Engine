"""E-H18 B 段 3（既定 on、ユーザー決定 2026-12-03）: FP8 を直接読む Metal kernel（`--mlx-fp8-kernel on|off`）。

- 既定は on。off は従来の経路と bit 一致。on でも 9 行以上（prefill）と未検査の重みは従来の経路。
- on の 1〜8 行: 重みの復元は従来と同じ値（BF16 へ丸めた E4M3×scale）。差は FP32 の加算の順だけなので、
  float64 で計算した真値との差は従来の経路と同程度、従来の出力との差は BF16 の数 ulp 以内。
- 全 256 個の E4M3 code（NaN を除く）・subnormal を含む復元が従来の復元と一致する（単位行列との積で確かめる）。
"""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from vtrino_engine.backends.mlx import quant as q
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.errors import BlockError


def _weights(rng: np.random.Generator, o: int, k: int) -> dict[str, mx.array]:
    codes = rng.integers(0, 256, (o, k), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] -= 1  # NaN の code を避ける
    scale = (2.0 ** rng.integers(-10, -4, (-(-o // 128), -(-k // 128)))).astype(np.float32)
    return {"w": mx.array(codes), "w.scale": mx.array(scale).astype(mx.bfloat16)}


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def test_default_is_on_and_type_checked() -> None:
    assert MLXBackend().fp8_kernel is True
    assert MLXBackend(fp8_kernel=False).fp8_kernel is False
    with pytest.raises(BlockError, match="fp8_kernel"):
        MLXBackend(fp8_kernel=1)  # type: ignore[arg-type]


def test_every_e4m3_code_decodes_like_the_reference() -> None:
    """全 code（0x7F・0xFF を除く 254 個）を 1 行ずつ並べ、単位行列との積で kernel 内の復元が従来の復元と一致することを確かめる。"""
    from vtrino_engine.backends.mlx import fp8_kernel as fk

    codes = np.array([c for c in range(256) if c & 0x7F != 0x7F], dtype=np.uint8)
    k = 256
    w = np.zeros((k, k), dtype=np.uint8)
    w[np.arange(254), np.arange(254)] = codes  # 対角に各 code（残りは 0）
    scale = np.array([[2.0**-3, 1.0], [1.0, 1.0]], dtype=np.float32)
    w_mx, s_mx = mx.array(w), mx.array(scale).astype(mx.bfloat16)
    for start in range(0, k, 8):
        x = mx.eye(k, dtype=mx.bfloat16)[start:start + 8]
        got = _np(fk.fp8_linear(x, w_mx, s_mx))
        want = _np(mx.matmul(x, q.bf(q.block_dequant(w_mx, s_mx)).T))
        assert np.array_equal(got, want), start


@pytest.mark.parametrize("n", [1, 3, 8])
def test_on_matches_the_reference_within_bf16_rounding_and_float64(n: int) -> None:
    rng = np.random.default_rng(n)
    weights = _weights(rng, 1024, 2560)
    x = mx.array(rng.standard_normal((n, 2560)).astype(np.float32)).astype(mx.bfloat16)
    off, on = MLXBackend(fp8_kernel=False), MLXBackend(fp8_kernel=True)
    off.linear(x, weights, "w")
    on.linear(x, weights, "w")  # 1 回目は検査（従来の経路）
    base = _np(off.linear(x, weights, "w"))
    got = _np(on.linear(x, weights, "w"))
    assert on.route_counts.get("fp8_kernel") == 1
    truth = _np(x).astype(np.float64) @ _np(q.bf(q.block_dequant(weights["w"], weights["w.scale"]))).astype(np.float64).T
    ulp = np.abs(base) * 2.0**-7 + 1e-30
    assert float((got == base).mean()) > 0.99
    assert np.all(np.abs(got - base) <= 2 * ulp)  # BF16 の 2 ulp 以内
    err_on, err_off = np.abs(got - truth).max(), np.abs(base - truth).max()
    assert err_on <= 1.5 * err_off + 1e-6  # 真値への近さは従来と同程度


def test_on_keeps_prefill_and_unverified_weights_on_the_reference_path() -> None:
    rng = np.random.default_rng(9)
    weights = _weights(rng, 512, 512)
    on, off = MLXBackend(fp8_kernel=True), MLXBackend(fp8_kernel=False)
    x9 = mx.array(rng.standard_normal((9, 512)).astype(np.float32)).astype(mx.bfloat16)
    x1 = x9[:1]
    assert np.array_equal(_np(on.linear(x1, weights, "w")), _np(off.linear(x1, weights, "w")))  # 1 回目（検査）は従来
    for _ in range(2):
        assert np.array_equal(_np(on.linear(x9, weights, "w")), _np(off.linear(x9, weights, "w")))  # 9 行は従来
    assert "fp8_kernel" not in on.route_counts


def test_cli_rejects_the_flag_without_mlx(capsys: pytest.CaptureFixture[str]) -> None:
    from vtrino_engine.cli import main

    assert main(["serve", "--toy", "--backend", "reference", "--mlx-fp8-kernel", "off"]) == 2
    assert "--mlx-fp8-kernel can only be specified with --backend mlx" in capsys.readouterr().err


def test_hc_mix_uses_the_kernel_for_verified_fp8_and_stays_within_bf16_rounding() -> None:
    """HC の mixer（down・up が FP8）: 2 回目以降は kernel（FP32 の和 → 従来と同じ /C・BF16 の丸め）。off との差は BF16 の丸め程度。"""
    from dataclasses import replace

    from vtrino_engine.backends.base import Geometry

    rng = np.random.default_rng(5)
    cfg = replace(Geometry(), layers=4, experts=16, vocab=4096, eos=4000)
    width, rank = cfg.streams * cfg.hidden, cfg.lowrank
    w = {}
    for name, (o, k) in {"p.down": (rank, width), "p.up": (width, rank)}.items():
        codes = rng.integers(0x20, 0x48, (o, k), dtype=np.uint8)
        w[name] = mx.array(codes)
        w[name + ".scale"] = mx.array(np.full((-(-o // 128), -(-k // 128)), 2.0 ** -7, np.float32)).astype(mx.bfloat16)
    w["p.norm"] = mx.array(rng.standard_normal(width).astype(np.float32) * 0.1).astype(mx.bfloat16)
    w["p.inject"] = mx.array(rng.standard_normal((cfg.streams, width)).astype(np.float32) * 0.01).astype(mx.bfloat16)
    s = mx.array(rng.standard_normal((3, width)).astype(np.float32)).astype(mx.bfloat16)
    on, off = MLXBackend(fp8_kernel=True), MLXBackend(fp8_kernel=False)
    first = on.hc_mix(s, w, cfg, "p.")
    assert "fp8_kernel_hc" not in on.route_counts  # 1 回目は検査（従来の経路）
    base = off.hc_mix(s, w, cfg, "p.")
    for a, b in zip(first, base, strict=True):
        assert np.array_equal(_np(a), _np(b))
    got = on.hc_mix(s, w, cfg, "p.")
    assert on.route_counts.get("fp8_kernel_hc") == 2  # down と up の 2 回（行列ごとに数える）
    for a, b in zip(got, base, strict=True):
        a_np, b_np = _np(a), _np(b)
        assert float((a_np == b_np).mean()) > 0.97
        assert np.all(np.abs(a_np - b_np) <= 4 * (np.abs(b_np) * 2.0 ** -7 + 2.0 ** -126))


def test_fp8_swiglu_and_dequant_bf16_match_reference_bitwise() -> None:
    """`fp8_swiglu`（shared_expert 融合）と `fp8_dequant_bf16`（prefill 復元）が従来経路と bit 完全一致する。"""
    from vtrino_engine.backends.mlx import fp8_kernel as fk

    rng = np.random.default_rng(17)
    # 1. fp8_dequant_bf16（全行＋tile スライス）
    w = _weights(rng, 2560, 2560)
    cu32 = mx.contiguous(w["w"]).view(mx.uint32)
    for r0, r1 in ((0, 2560), (0, 2048), (2048, 2560)):
        got = fk.fp8_dequant_bf16(w["w"][r0:r1], w["w.scale"][r0 // 128:-(-r1 // 128)], codes_u32=cu32[r0:r1])
        want = q.dequant_bf16_trusted(w["w"][r0:r1], w["w.scale"][r0 // 128:-(-r1 // 128)])
        mx.eval(got, want)
        assert np.array_equal(_np(got), _np(want))

    # 2. shared_expert の fp8_swiglu が gate/up 個別計算＋SwiGLU と bit 完全一致
    sw: dict[str, mx.array] = {}
    for sub, (o, k) in (
        ("shared_expert.gate_proj.weight", (640, 2560)),
        ("shared_expert.up_proj.weight", (640, 2560)),
        ("shared_expert.down_proj.weight", (2560, 640)),
    ):
        part = _weights(rng, o, k)
        sw["p." + sub] = part["w"]
        sw["p." + sub + ".scale"] = part["w.scale"]
    sw["p.shared_expert_gate.weight"] = mx.array((rng.standard_normal((1, 2560)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    b = MLXBackend(fp8_kernel=True)
    for n in (1, 4):
        x = mx.array((rng.standard_normal((n, 2560)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
        b.shared_expert(x, sw, "p.")  # 1 回目で FP8 検証・キャッシュ
        got_sh = b.shared_expert(x, sw, "p.")
        g_ref = b.linear(x, sw, "p.shared_expert.gate_proj.weight")
        u_ref = b.linear(x, sw, "p.shared_expert.up_proj.weight")
        gf = g_ref.astype(mx.float32)
        mixed_ref = ((gf * mx.sigmoid(gf)).astype(mx.bfloat16).astype(mx.float32) * u_ref.astype(mx.float32)).astype(mx.bfloat16)
        d_ref = b.linear(mixed_ref, sw, "p.shared_expert.down_proj.weight")
        sg_ref = b.linear(x, sw, "p.shared_expert_gate.weight")
        want_sh = (d_ref.astype(mx.float32) * mx.sigmoid(sg_ref.astype(mx.float32))).astype(mx.bfloat16)
        mx.eval(got_sh, want_sh)
        assert np.array_equal(_np(got_sh), _np(want_sh))
    assert b.route_counts.get("fp8_kernel_swiglu", 0) >= 2

    # 3. HC down+SiLU / up+mix 融合カーネルが分離経路と bit 完全一致
    hc_w = {}
    for sub, (o, k) in (("down", (320, 4 * 2560)), ("up", (4 * 2560, 320))):
        part = _weights(rng, o, k)
        hc_w[sub] = part["w"]
        hc_w[sub + ".scale"] = part["w.scale"]
    dn_u32 = mx.contiguous(hc_w["down"]).view(mx.uint32)
    up_u32 = mx.contiguous(hc_w["up"]).view(mx.uint32)
    nm = mx.array((rng.standard_normal((4, 4 * 2560)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    s1_f = fk.fp8_hc_down_silu(nm, dn_u32, hc_w["down.scale"], o=320, k=4 * 2560, streams=4)
    z_ref = (fk.fp8_linear(nm, hc_w["down"], hc_w["down.scale"], out_dtype=mx.float32, codes_u32=dn_u32) / 4.0).astype(mx.bfloat16).astype(mx.float32)
    s1_ref = (z_ref / (1.0 + mx.exp(-z_ref))).astype(mx.bfloat16)
    mx.eval(s1_f, s1_ref)
    assert np.array_equal(_np(s1_f), _np(s1_ref))
    up_f = fk.fp8_hc_up_mix(s1_f, up_u32, hc_w["up.scale"], nm, hidden=2560, k=320, streams=4)
    mp_ref = fk.fp8_linear(s1_f, hc_w["up"], hc_w["up.scale"], out_dtype=mx.float32, codes_u32=up_u32).astype(mx.bfloat16)
    up_ref = mx.mean(mx.sigmoid(mp_ref.reshape(4, 4, 2560).astype(mx.float32)).astype(mx.bfloat16).astype(mx.float32) * nm.reshape(4, 4, 2560).astype(mx.float32), axis=1).astype(mx.bfloat16)
    mx.eval(up_f, up_ref)
    assert np.array_equal(_np(up_f), _np(up_ref))

"""E-H9 段 2: HC の mix・combine の融合（Triton）の検査。CPU で配線と非有限の印、CUDA の値は cuda marker（host の 3060）。

- FiniteGuard.check_flags: 融合 kernel が書いた非有限の印（0 以外）を forward 末に BLOCK（検査点名つき）。0 なら通す。
- CUDA: hc_combine の融合は参照（同じ device の torch 演算）と bit 一致（mul と add を別々に丸める、FMA 無し）。
  非有限の入力は呼出しで止めず flush で BLOCK。
- CUDA: hc_mix の融合は E-H8c の torch 経路（W8A16）と、二乗和・内積の加算順だけが違う。実寸法（hidden 2560・4 stream・
  low-rank 320）で mixed・injection の相対 L2 ≤ 1e-2（BF16 の不一致の割合と最大の格子数は出力に出す）。
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import BF, e4m3_encode
from vtrino_engine.backends.reference.state import FiniteGuard
from vtrino_engine.backends.torch_device import fp8_linear
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


def test_check_flags_blocks_nonzero_marks_at_flush_with_the_site_name() -> None:
    """印が全て 0 なら flush は通る。0 以外が 1 つでもあれば flush で BLOCK し、検査点の名前を出す。"""
    guard = FiniteGuard()
    guard.check_flags(torch.zeros(3, dtype=torch.int32), "hc_mix")
    guard.flush()
    guard.check_flags(torch.zeros(2, dtype=torch.int32), "hc_mix")
    guard.check_flags(torch.tensor([0, 1, 0], dtype=torch.int32), "hc_combine")
    with pytest.raises(BlockError, match="hc_combine"):
        guard.flush()
    guard.flush()  # 状態は消えている


def test_fused_hc_is_rejected_off_cuda() -> None:
    """CPU の backend で融合 HC を選ぶと BLOCK（参照へ黙って戻さない）。既定は torch 経路。"""
    with pytest.raises(BlockError, match="CUDA"):
        TorchDeviceBackend("cpu", hc_kernel="triton")
    assert TorchDeviceBackend("cpu").hc_kernel == "torch"


def _fp8(rows: int, cols: int, gen: Any) -> tuple[Any, Any]:
    """BF16 に厳密な FP8 block128 の重み（code と BF16 scale）。"""
    codes = e4m3_encode(torch.randn((rows, cols), generator=gen) * 0.5)
    exps = torch.randint(-7, -3, (-(-rows // 128), -(-cols // 128)), generator=gen).float()
    return codes, torch.pow(2.0, exps).to(BF)


def _hc_weights(cfg: Geometry, prefix: str, *, inject_bf16: bool, seed: int) -> dict[str, Any]:
    """実寸法の HC の重み（norm BF16、down・up FP8、inject は BF16 か FP8）。device は cuda。"""
    gen = torch.Generator().manual_seed(seed)
    width = cfg.streams * cfg.hidden
    w: dict[str, Any] = {prefix + "norm": (torch.randn(width, generator=gen) * 0.1).to(BF)}
    for name, shape in (("down", (cfg.lowrank, width)), ("up", (width, cfg.lowrank)), ("inject", (cfg.streams, width))):
        if name == "inject" and inject_bf16:
            w[prefix + name] = (torch.randn(shape, generator=gen) * 0.02).to(BF)
            continue
        codes, scale = _fp8(*shape, gen)
        w[prefix + name] = codes
        w[prefix + name + ".scale"] = scale
    return {k: v.cuda() for k, v in w.items()}


def _pair(cfg: Geometry, w: dict[str, Any]) -> tuple[TorchDeviceBackend, TorchDeviceBackend]:
    """torch 経路（E-H8c）と融合（E-H9）の backend。FP8 は同じ準備（place_weights と同じ prepare_fp8_weights）。"""
    ref = TorchDeviceBackend("cuda:0")
    fused = TorchDeviceBackend("cuda:0", hc_kernel="triton")
    for b in (ref, fused):
        b._fp8 = fp8_linear.prepare_fp8_weights(w, device=torch.device("cuda:0"))
    return ref, fused


def _ulp_ok(got: Any, want: Any) -> tuple[float, float]:
    """BF16 の不一致の割合と、不一致が 1 格子以内かの最大（格子の数）。"""
    g, r = got.float(), want.float()
    diff = (g - r).abs()
    ulp = torch.where(r == 0, torch.full_like(r, 2.0 ** -133), 2.0 ** (torch.floor(torch.log2(r.abs())) - 7))
    return float((diff > 0).float().mean()), float((diff / ulp).max())


@needs_cuda
@pytest.mark.parametrize("with_injection", [True, False])
def test_fused_hc_combine_matches_the_reference_bit_for_bit(with_injection: bool) -> None:
    """hc_combine の融合は参照（同じ device の torch 演算）と bit 一致する。"""
    cfg = Geometry()
    gen = torch.Generator().manual_seed(4)
    n = 5
    s = (torch.randn(n, cfg.streams * cfg.hidden, generator=gen) * 3).to(BF).cuda()
    y = (torch.randn(n, cfg.hidden, generator=gen)).to(BF).cuda()
    inj = (torch.rand(n, cfg.streams, generator=gen) * 2).to(BF).cuda() if with_injection else None
    want = TorchDeviceBackend("cuda:0").hc_combine(s, y, inj, cfg)
    b = TorchDeviceBackend("cuda:0", hc_kernel="triton")
    got = b.hc_combine(s, y, inj, cfg)
    b.finite_flush()
    assert torch.equal(got, want)


@needs_cuda
def test_fused_hc_combine_defers_nonfinite_to_flush() -> None:
    """非有限の入力は呼出しで止めず、forward 末の flush で BLOCK（検査点 hc_combine）。"""
    cfg = Geometry()
    s = torch.zeros(2, cfg.streams * cfg.hidden, dtype=BF, device="cuda:0")
    y = torch.zeros(2, cfg.hidden, dtype=BF, device="cuda:0")
    y[1, 7] = float("nan")
    b = TorchDeviceBackend("cuda:0", hc_kernel="triton")
    b.hc_combine(s, y, None, cfg)
    with pytest.raises(BlockError, match="hc_combine"):
        b.finite_flush()


@needs_cuda
@pytest.mark.parametrize(("final", "inject_bf16", "n"), [(False, True, 1), (False, True, 8), (False, False, 4), (True, True, 1)])
def test_fused_hc_mix_matches_the_torch_path_within_one_ulp(final: bool, inject_bf16: bool, n: int) -> None:
    """hc_mix の融合は E-H8c の torch 経路と、二乗和・内積の加算順だけが違う（相対 L2 ≤ 1e-2、不一致は BF16 の 1 格子以内）。"""
    cfg = dataclasses.replace(Geometry())
    prefix = "final_hc." if final else "layers.0.attn_hc."
    w = _hc_weights(cfg, prefix, inject_bf16=inject_bf16, seed=7)
    ref, fused = _pair(cfg, w)
    x = (torch.randn(n, cfg.streams * cfg.hidden, generator=torch.Generator().manual_seed(3)) * 2).to(BF).cuda()
    want_mixed, want_inj = ref.hc_mix(x, w, cfg, prefix, final=final)
    got_mixed, got_inj = fused.hc_mix(x, w, cfg, prefix, final=final)
    ref.finite_flush()
    fused.finite_flush()
    rel = float((got_mixed.float() - want_mixed.float()).norm() / want_mixed.float().norm())
    frac, worst = _ulp_ok(got_mixed, want_mixed)
    print(f"mixed rel {rel:.2e} mismatch {frac:.4f} worst_ulp {worst:.1f}")
    assert rel <= 1e-2, (rel, frac, worst)
    if final:
        assert got_inj is None and want_inj is None
    else:
        assert got_inj is not None and want_inj is not None
        rel_i = float((got_inj.float() - want_inj.float()).norm() / want_inj.float().norm())
        frac_i, worst_i = _ulp_ok(got_inj, want_inj)
        print(f"injection rel {rel_i:.2e} mismatch {frac_i:.4f} worst_ulp {worst_i:.1f}")
        assert rel_i <= 1e-2, (rel_i, frac_i, worst_i)

"""参照 backend: 行列として読む重みが FP8（E4M3 code＋BF16 block scale）でも正しく復元されることの検査。

最終配布形式では HC 低ランク（down/up）と QSA indexer の index_qk_proj が FP8。以前は `.float()` で code の値を
そのまま掛けており、scale を掛けない誤った数値になっていた（toy 合成重みは BF16 だったため検出できなかった）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import ReferenceBackend, block_dequant, e4m3_encode

BF = torch.bfloat16


def _fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """block128 の 2 冪 scale で E4M3 にし、(code, BF16 scale) を返す（復元値は BF16 で厳密）。"""
    rows, cols = w.shape
    grid = torch.full((-(-rows // 128), -(-cols // 128)), 0.25)
    codes = e4m3_encode(w.float() / 0.25)
    return codes, grid.to(BF)


def test_hc_mix_dequantizes_fp8_lowrank() -> None:
    cfg = Geometry.toy()
    width = cfg.streams * cfg.hidden
    torch.manual_seed(0)
    x = torch.randn(3, width).to(BF)
    down, up = torch.randn(cfg.lowrank, width) * 0.05, torch.randn(width, cfg.lowrank) * 0.05
    dc, ds = _fp8(down)
    uc, us = _fp8(up)
    base = {"p.norm": torch.ones(width, dtype=BF), "p.inject": torch.randn(cfg.streams, width).to(BF) * 0.05}
    ref = {**base, "p.down": block_dequant(dc, ds).to(BF), "p.up": block_dequant(uc, us).to(BF)}
    fp8 = {**base, "p.down": dc, "p.down.scale": ds, "p.up": uc, "p.up.scale": us}
    b = ReferenceBackend()
    want, want_inj = b.hc_mix(x, ref, cfg, "p.")
    got, got_inj = b.hc_mix(x, fp8, cfg, "p.")
    assert torch.equal(want, got) and torch.equal(want_inj, got_inj)


def test_uint8_matrix_without_scale_is_rejected() -> None:
    """FP8 code を scale なしで渡したら、黙って code 値を使わず拒否する。"""
    cfg = Geometry.toy()
    width = cfg.streams * cfg.hidden
    codes, _ = _fp8(torch.randn(cfg.lowrank, width) * 0.05)
    up_codes, up_scale = _fp8(torch.randn(width, cfg.lowrank) * 0.05)
    w = {"p.norm": torch.ones(width, dtype=BF), "p.inject": torch.zeros(cfg.streams, width, dtype=BF),
         "p.down": codes, "p.up": up_codes, "p.up.scale": up_scale}
    with pytest.raises(ValueError, match="scale"):
        ReferenceBackend().hc_mix(torch.zeros(1, width, dtype=BF), w, cfg, "p.")

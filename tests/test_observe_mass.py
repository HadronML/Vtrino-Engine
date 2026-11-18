"""observe_mass が既存の observe と bit 一致することを確かめる（CPU、E-H2b の段 2 の検査）。

既存の observe（tuple 版）と、forward 末で使う tensor 版（observe_mass）の値が完全に一致することを確かめる。
"""

from __future__ import annotations

import torch

from vtrino_engine.backends.reference.ops import ReferenceBackend


def test_observe_mass_matches_observe_bit_for_bit() -> None:
    """tensor 版（observe_mass）を tolist した値は、既存の observe（tuple 版）と完全に一致する。"""
    b = ReferenceBackend()
    gen = torch.Generator().manual_seed(0)
    for n in (1, 3, 8):
        logits = torch.randn(n, 512, generator=gen).to(torch.bfloat16)
        tuple_form = b.observe(logits)
        mass = b.observe_mass(logits).tolist()
        assert tuple(tuple(float(v) for v in row) for row in mass) == tuple_form

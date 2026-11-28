"""2026-11-28 実機（RTX 3060）で見つけた、会話の boundary で drafter の tap を保存する検査の回帰テスト（CPU）。

以前は tap の行が CPU にあることを要求しており、CUDA の torch_device（tap は GPU 上）で最初の会話が BLOCK になった。
今は drafter の lm_head と同じ device を要求する。CPU だけで確かめるため、lm_head を meta device に置いた source で
「device が違えば BLOCK」を、CPU どうしで「同じなら通る」を確かめる。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from vtrino_engine.backends.reference.draft_source import DraftTapState, compact_snapshot, validate_compact
from vtrino_engine.errors import BlockError

HIDDEN = 8
LAYERS = (1, 3)


@dataclass
class _Shape:
    window: int = 4


class _Source:
    def __init__(self, head_device: str, observed: int = 3) -> None:
        self.shape = _Shape()
        self.lm_head = torch.zeros(2, HIDDEN, dtype=torch.bfloat16, device=head_device)
        rows = tuple({layer: torch.full((HIDDEN,), float(i + layer), dtype=torch.bfloat16) for layer in LAYERS}
                     for i in range(observed))
        self._saved = DraftTapState(observed, rows)

    def snapshot(self) -> DraftTapState:
        return self._saved

    def restore(self, state: DraftTapState) -> None:
        self._saved = state


def test_tap_rows_on_the_drafter_device_are_saved_and_validated() -> None:
    source = _Source("cpu")
    saved = compact_snapshot(source, 3, LAYERS, HIDDEN)
    assert saved is not None and set(saved.layers) == set(LAYERS)
    assert validate_compact(source, saved, 3, LAYERS, HIDDEN) is saved


def test_tap_rows_on_another_device_than_the_drafter_are_blocked() -> None:
    """tap（CPU）と drafter の lm_head（meta）の device が違えば BLOCK（CPU 固定の検査ではなく device の一致）。"""
    with pytest.raises(BlockError, match="dtype/shape/device"):
        compact_snapshot(_Source("meta"), 3, LAYERS, HIDDEN)
    saved = compact_snapshot(_Source("cpu"), 3, LAYERS, HIDDEN)
    with pytest.raises(BlockError, match="compact tap shape/dtype"):
        validate_compact(_Source("meta"), saved, 3, LAYERS, HIDDEN)


def test_source_without_lm_head_is_blocked() -> None:
    source = _Source("cpu")
    del source.lm_head
    with pytest.raises(BlockError, match="device is unknown"):
        compact_snapshot(source, 3, LAYERS, HIDDEN)

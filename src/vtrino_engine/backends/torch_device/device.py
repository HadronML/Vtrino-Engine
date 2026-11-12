"""計算 device の指定（`cpu` または `cuda:N`）。語彙外・CUDA 不在は黙って落とさず BLOCK する。"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from vtrino_engine.errors import BlockError

_CUDA = re.compile(r"cuda:(0|[1-9][0-9]*)")


@dataclass(frozen=True)
class DeviceSpec:
    """解析済みの device。kind は cpu か cuda、index は cuda の番号（cpu は None）。"""

    kind: str
    index: int | None

    @property
    def torch_device(self) -> torch.device:
        """torch の device（cuda の番号はそのまま使う）。"""
        if self.index is None:
            return torch.device("cpu")
        return torch.device("cuda", self.index)


def parse_device(text: str) -> DeviceSpec:
    """`cpu` または `cuda:N` を解析する。cuda は CUDA が有効な時だけ受理（無ければ BLOCK）。"""
    if text == "cpu":
        return DeviceSpec(kind="cpu", index=None)
    match = _CUDA.fullmatch(text)
    if match is None:
        raise BlockError(f"BLOCK device must be cpu or cuda:N: {text!r}")
    if not torch.cuda.is_available():
        raise BlockError(f"BLOCK CUDA is unavailable, but {text} was specified (no silent fallback to CPU)")
    index = int(match.group(1))
    if index >= torch.cuda.device_count():
        raise BlockError(f"BLOCK {text} does not exist (CUDA device count {torch.cuda.device_count()})")
    return DeviceSpec(kind="cuda", index=index)

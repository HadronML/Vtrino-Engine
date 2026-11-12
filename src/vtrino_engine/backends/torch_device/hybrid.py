"""hybrid routed の経路選択（純粋関数・CPU のみ）。decode は CPU、prefill は device へ送る。

- 経路は token 数だけで決める。しきい値は設定（既定 PREFILL_DEVICE_MIN_TOKENS）で、どちらを使ったかを呼出しごとに記録する。
- しきい値の根拠（既定値）: CPU 経路の 1 呼出しの固定費は約 45〜61µs（x86 実測・1〜10 token の routed 計算）、
  device 経路は expert の転送（1 expert 約 2.76MB）を伴い固定費が大きい。同じ expert を複数 token で共有できる
  token 数（既定 16）以上から device の W4A16 GEMM が転送を償却する。実測は GPU 検証で確かめる（gpu-pending）。
- 経路の選択は黙って変えない。設定が不正・経路が使えない時は BLOCK する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vtrino_engine.errors import BlockError

Route = Literal["cpu", "device"]
PREFILL_DEVICE_MIN_TOKENS = 16


@dataclass(frozen=True)
class HybridPolicy:
    """経路選択の設定。device_min_tokens 以上の呼出しだけ device 経路を使う。"""

    device_min_tokens: int = PREFILL_DEVICE_MIN_TOKENS

    def __post_init__(self) -> None:
        """しきい値は正の整数。0 や負は黙って全部 device にせず BLOCK する。"""
        if type(self.device_min_tokens) is not int or self.device_min_tokens < 1:
            raise BlockError("BLOCK hybrid の device_min_tokens は正の整数が必要")


def select_route(tokens: int, policy: HybridPolicy) -> Route:
    """token 数から経路を決める。0 token の呼出しは BLOCK（空の routed は呼ばない）。"""
    if type(tokens) is not int or tokens < 1:
        raise BlockError("BLOCK routed の token 数は1以上の整数が必要")
    return "device" if tokens >= policy.device_min_tokens else "cpu"

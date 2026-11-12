"""hybrid routed の経路選択（純粋関数・CPU のみ）。decode は CPU、prefill は device へ送る。

- 経路は token 数だけで決める。しきい値は設定で、どちらを使ったかを呼出しごとに記録する。
- **既定は device 経路を使わない（None）**: RTX 5060＋i9-14900K の実測（2026-11-12、`gb-v1/engine-impl/gpu-check/`）で、
  現行の device 経路（expert ごとの転送＋torch での NVFP4 復元）は 1〜256 token の全てで CPU（C kernel）より遅かった
  （1 token: CPU 0.98ms・device 10.5ms、256 token: CPU 64ms・device 134ms、10 expert の 1 層）。Marlin の W4A16 と
  常駐 pinned staging が入るまで、device 経路は明示したしきい値でだけ使う。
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
PREFILL_DEVICE_MIN_TOKENS = 16  # 明示して device 経路を使う時の目安（式の根拠は下）。既定ではない。


@dataclass(frozen=True)
class HybridPolicy:
    """経路選択の設定。device_min_tokens 以上の呼出しだけ device 経路を使う。"""

    device_min_tokens: int | None = None

    def __post_init__(self) -> None:
        """しきい値は None（device を使わない）か正の整数。0 や負は黙って全部 device にせず BLOCK する。"""
        if self.device_min_tokens is None:
            return
        if type(self.device_min_tokens) is not int or self.device_min_tokens < 1:
            raise BlockError("BLOCK hybrid device_min_tokens must be a positive integer")


def select_route(tokens: int, policy: HybridPolicy) -> Route:
    """token 数から経路を決める。0 token の呼出しは BLOCK（空の routed は呼ばない）。"""
    if type(tokens) is not int or tokens < 1:
        raise BlockError("BLOCK routed token count must be an integer ≥ 1")
    if policy.device_min_tokens is None:
        return "cpu"
    return "device" if tokens >= policy.device_min_tokens else "cpu"

"""routed の CPU pinned 読込と H2D の重ね合わせ（部品B3、item 5）。CPU では pinned を使わず、順序と内容だけを検査する。

- 配布形式 F の expert 単位（`ExpertSource.read`）で読み、CPU の staging（pinned の代用）へ入れる。
- 読込と転送を重ねる: 次の expert を読みながら、前の転送を発行する。転送の完了（event）を待ってから staging を再利用する。
- 全 expert を CPU に置く（routed_all = cpu）のか、共有置き場へ差分だけ入れるのかは、呼出し側が決める。ここでは pinned 全体の確保量を計算するだけ。
- NVMe 配置は本件では BLOCK（設計は報告）。`routed_all` が nvme なら BLOCK する。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertSource

ReadFn = Callable[[int, int], bytes]


def pinned_bytes_for(layers: int, experts: int, expert_bytes: int) -> int:
    """routed 全部を CPU pinned に置くときの byte 数（層×expert×1 expert）。寸法は正が必要。"""
    if min(layers, experts, expert_bytes) <= 0:
        raise BlockError("BLOCK layer, expert, and expert byte counts must be positive")
    return layers * experts * expert_bytes


def load_all_to_pinned(source: ExpertSource, pairs: Iterable[tuple[int, int]], *, sink: Callable[[int, int, bytes], None]) -> int:
    """(層, expert) の列を順に読み、sink へ渡す。読めない・短読みは ExpertSource が BLOCK する。

    sink は CPU の pinned 領域（または転送 backend）へ書く。戻り値は読んだ件数。
    """
    count = 0
    for layer, expert in pairs:
        payload = source.read(layer, expert)
        sink(layer, expert, payload)
        count += 1
    return count


def overlapped_plan(pairs: list[tuple[int, int]], *, inflight: int) -> list[list[tuple[int, int]]]:
    """読込と転送の重ね合わせの単位（inflight 個ずつの群）。順序を保ち、空の群は作らない。

    群の中の expert は同時に読める。群の転送は、次の群の読込が staging を使い終えてから発行する（規則）。
    """
    if inflight <= 0:
        raise BlockError("BLOCK inflight must be positive")
    return [pairs[i : i + inflight] for i in range(0, len(pairs), inflight)]


def check_routed_all(mode: str) -> None:
    """routed_all の配置を検査する。nvme は本件では BLOCK（設計は報告。配置の実装は無い）。"""
    if mode == "nvme":
        raise BlockError("BLOCK routed_all=nvme is not implemented (NVMe placement is design-only; see the report)")
    if mode != "cpu":
        raise BlockError(f"BLOCK invalid routed_all value: {mode}")

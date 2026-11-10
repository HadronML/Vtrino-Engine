"""routed の共有 slot 置き場（部品B2）の純粋ロジック（torch・vLLM 非依存、numpy のみ）。

旧設計（層ごとの均等容量）は廃止した。P2T の allocator は層の K 下限を確保した後、残りを全層横断で配るため、
層別本数は pool ごとに大きく変わり、均等容量では実 pool が BLOCK する（実測の報告を参照）。
本モジュールの中身は `vtrino_engine.routed.shared_slot` の共有置き場を指す。ここは後方互換のための薄い再公開だけを持つ。
"""

from __future__ import annotations

from vtrino_engine.routed.shared_slot import SharedSlotPlan, SharedStore, SlotDiff, apply_diff, diff_pool, slot_map

__all__ = ["SharedSlotPlan", "SharedStore", "SlotDiff", "apply_diff", "diff_pool", "slot_map"]

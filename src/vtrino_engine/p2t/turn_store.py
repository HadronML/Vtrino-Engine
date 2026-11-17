"""会話の過去 turn の記録ストア（prefix 照合・LRU・欠落時の has=False と件数化）。CPU のみ・vLLM 非依存。

配布エンジンでは request が独立に届くため、完了した turn の記録（prefix の token 列、過去 turn の ID の鎖、
mask 前の decode 集約・prefix 内の累積観測）をプロセス内に保持する。学習側（Vtrino-V1-Flash `src/vtrino/train/gb2_prompt_context.py:96`）
は過去 turn が欠ければ BLOCK するが、配布エンジンでは LRU 退避・別モデルからの切替え・再起動で記録が消えうる。
そのため欠落は BLOCK せず has=False（履歴なし）として扱い、件数を数えてログに出す（黙らない）。D1 は履歴を入力にしない。
未来の turn・同じ invocation の重複・同じ turn の二重登録は記録の不整合なので引き続き BLOCK する。

- 記録は request の完了（COMPLETE）後にだけ登録する（呼出側 `request_flow.RequestFlow.complete` が行う）。
- 照合: prompt の先頭に一致する記録のうち最長のものを選ぶ。chat template の差などで一致しなければ記録なし。
- 鎖: 一致した記録の過去 turn ID（`past_ids`）を全て引けた時だけ履歴として返す。1件でも欠ければ履歴なし。
- 上限: 記録数 `max_records`。超過時は最も古く使われた記録から退避し、件数 `evicted` に残す。
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, HistoryTurn, causal_history

logger = logging.getLogger(__name__)


def token_array(tokens: object) -> np.ndarray:
    """token 列を非空・非負・1次元の int64 配列にする。型違いは BLOCK する。"""
    values: np.ndarray
    if isinstance(tokens, np.ndarray):
        if tokens.ndim != 1 or tokens.size == 0 or not np.issubdtype(tokens.dtype, np.integer):
            raise BlockError("BLOCK token sequence must be a non-empty 1-D integer array")
        values = tokens.astype(np.int64)
    elif isinstance(tokens, (list, tuple)):
        if len(tokens) == 0 or any(type(t) is not int for t in tokens):
            raise BlockError("BLOCK token sequence must be a non-empty integer sequence")
        values = np.asarray(list(tokens), dtype=np.int64)
    else:
        raise BlockError("BLOCK invalid token sequence type")
    if np.any(values < 0):
        raise BlockError("BLOCK token ID must be non-negative")
    return values


def prefix_key(tokens: np.ndarray) -> str:
    """token 列（int64）の SHA-256。同じ列は同じ key になる。"""
    return hashlib.sha256(np.ascontiguousarray(tokens, dtype=np.int64).tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class TurnRecord:
    """完了 turn の記録。

    - turn_id: request の ID（同じ ID の二重登録は拒否する）。
    - prefix: prompt＋forward 済み decode 入力。未 forward の最終生成 token は含めない。
    - cumulative_mass: prefix 内の mask 前 top-10 softmax の累積（decode 履歴とは独立）。
    - cumulative_tokens: prefix 長。完全な累積なら観測が覆う token 数に等しい。
    - cumulative_observed_tokens: 実際の観測数。不完全な cache hit の記録を完全な累積と区別する。
    - past_ids: この turn より前の turn の ID（時刻順）。履歴を引くための鎖。
    - chain_complete: past_ids が会話の全過去 turn を含むか。欠落の経緯があれば偽（履歴は作らない）。
    - turn: mask 前 decode 集約（HistoryTurn）。
    """

    turn_id: str
    prefix: np.ndarray
    past_ids: tuple[str, ...]
    turn: HistoryTurn
    cumulative_mass: np.ndarray
    cumulative_tokens: int
    cumulative_observed_tokens: int
    chain_complete: bool = True

    def __post_init__(self) -> None:
        """ID・鎖・prefix を検査し、prefix を独立コピーにする（自己参照・重複 ID は拒否）。"""
        if not self.turn_id or not isinstance(self.turn_id, str):
            raise BlockError("BLOCK turn_id must be a non-empty string")
        if type(self.past_ids) is not tuple or any(not isinstance(p, str) or not p for p in self.past_ids):
            raise BlockError("BLOCK past_ids must be a tuple of non-empty strings")
        if self.turn_id in self.past_ids or len(set(self.past_ids)) != len(self.past_ids):
            raise BlockError("BLOCK past_ids contains itself or duplicates")
        if type(self.chain_complete) is not bool or not isinstance(self.turn, HistoryTurn):
            raise BlockError("BLOCK invalid types for chain_complete and turn")
        prefix = token_array(self.prefix).copy()
        if type(self.cumulative_tokens) is not int or self.cumulative_tokens != len(prefix):
            raise BlockError("BLOCK cumulative_tokens must match the record's prefix length")
        if type(self.cumulative_observed_tokens) is not int or not 0 <= self.cumulative_observed_tokens <= self.cumulative_tokens:
            raise BlockError("BLOCK cumulative observed token count out of range")
        mass = np.asarray(self.cumulative_mass)
        if mass.shape != (LAYERS, EXPERTS) or not np.issubdtype(mass.dtype, np.floating):
            raise BlockError("BLOCK cumulative_mass must be a float 48×512 array")
        if not np.all(np.isfinite(mass)) or np.any(mass < 0):
            raise BlockError("BLOCK cumulative_mass must be non-negative and finite")
        if not np.allclose(mass.sum(axis=1), self.cumulative_observed_tokens, rtol=1e-9, atol=1e-9):
            raise BlockError("BLOCK cumulative_mass layer sums and observed token count mismatch")
        mass = mass.astype(np.float64, copy=True)
        mass.flags.writeable = False
        prefix.flags.writeable = False
        object.__setattr__(self, "prefix", prefix)
        object.__setattr__(self, "cumulative_mass", mass)


@dataclass(frozen=True)
class LookupResult:
    """会話の照合結果。found が偽のとき turns は空で、履歴なし（has=False）として扱う。

    - matched_record: 履歴の鎖が欠けて found=False でも、一致記録の累積観測は独立に利用できる。
    - invocation_index: 当該 turn の会話内の番号（一致した記録の次。一致なしは 0）。
    - next_past_ids・next_chain_complete: この turn を記録するときに使う鎖（完了時の登録に使う）。
    """

    found: bool
    matched_turn_id: str | None
    chain_ids: tuple[str, ...]
    turns: tuple[HistoryTurn, ...]
    invocation_index: int
    next_past_ids: tuple[str, ...]
    next_chain_complete: bool
    matched_record: TurnRecord | None = None


class TurnStore:
    """完了 turn の記録を保持する LRU（件数上限付き）。プロセス内・揮発。"""

    def __init__(self, max_records: int) -> None:
        """最大記録数を検査する（正の整数のみ）。"""
        if type(max_records) is not int or max_records < 1:
            raise BlockError("BLOCK LRU record limit must be a positive integer")
        self._max = max_records
        self._records: OrderedDict[str, TurnRecord] = OrderedDict()
        self.evicted = 0
        self.missing_lookups = 0
        self.incomplete_prefill_lookups = 0

    def __len__(self) -> int:
        """保持している記録数。"""
        return len(self._records)

    def commit(self, record: TurnRecord) -> None:
        """完了 turn の記録を登録する。同じ turn_id の二重登録は BLOCK し、上限超過は最も古い記録から退避する。"""
        if record.turn_id in self._records:
            raise BlockError(f"BLOCK duplicate registration of the same turn: {record.turn_id}")
        self._records[record.turn_id] = record
        while len(self._records) > self._max:
            old_id, _ = self._records.popitem(last=False)
            self.evicted += 1
            logger.info("LRU eviction: record %s (%d evicted in total)", old_id, self.evicted)

    def lookup(self, prompt: object, *, expects_past: bool) -> LookupResult:
        """prompt の先頭に一致する最長の記録から過去 turn の鎖を引く。

        記録が無い・鎖が欠ける場合は found=False（has=False）を返し、過去 turn があるはずの request
        （expects_past=True）の欠落は件数に数えてログに出す。未来・同 invocation の turn は BLOCK する。
        """
        tokens = token_array(prompt)
        best: TurnRecord | None = None
        for record in self._records.values():
            n = len(record.prefix)
            if n <= len(tokens) and np.array_equal(tokens[:n], record.prefix) and (best is None or n >= len(best.prefix)):
                best = record
        if best is None:
            if expects_past:
                self._count_missing("no matching record")
            return LookupResult(False, None, (), (), 0, (), not expects_past)

        self._records.move_to_end(best.turn_id)
        index = best.turn.invocation_index + 1
        broken = [tid for tid in best.past_ids if tid not in self._records]
        if not best.chain_complete or broken:
            reason = "chain incomplete (missing at registration)" if not best.chain_complete else f"chain record missing: {broken}"
            self._count_missing(f"{best.turn_id}: {reason}")
            return LookupResult(False, best.turn_id, (), (), index, best.past_ids + (best.turn_id,), False, best)

        chain_ids = best.past_ids + (best.turn_id,)
        turns = tuple(self._records[tid].turn for tid in chain_ids)
        try:
            causal_history(index, turns)  # 未来・重複の検査（EMA の値は呼出側が作る）
        except ValueError as exc:
            raise BlockError(f"BLOCK past-turn causal check failed: {exc}") from exc
        return LookupResult(True, best.turn_id, chain_ids, turns, index, chain_ids, True, best)

    def count_incomplete_prefill(self, request_id: str, missing_tokens: int) -> None:
        """cache があるのに累積で補えない prompt 観測を件数化する（BLOCK しない）。"""
        self.incomplete_prefill_lookups += 1
        logger.warning(
            "request %s: cannot obtain observations for the whole prompt (%d cached tokens lack observations). PromptRouter-D1 is decided from the observations obtained",
            request_id,
            missing_tokens,
        )

    def _count_missing(self, reason: str) -> None:
        """欠落を1件数え、ログに出す（黙って has=False にしない）。"""
        self.missing_lookups += 1
        logger.warning("past-turn record missing (%s). Treating the request as having no history (has=False)", reason)

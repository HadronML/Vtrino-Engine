"""会話 prefix から過去 turn を特定し、その routing 記録（mask 前 decode 集約）を引く LRU ストア。

配布エンジンでは request が独立に届くため、同じ会話の過去 turn の記録をプロセス内に保持する。
学習側の意味論（Vtrino-V1-Flash `src/vtrino/train/gb2_prompt_context.py`）に合わせ、次を守る。

- 過去 turn が1件でも欠ければ BLOCK する（`build_contexts` の `missing saved past turn` と同じ。
  黙って has=False（first turn）へ退避しない）。LRU の退避で消えた記録も同じく欠落として BLOCK する。
- 当該 request より前の turn だけを使う（未来・同 invocation を拒否。`causal_history` と同じ）。
- 記録は request の完了（COMPLETE）後にだけ登録する（`commit: after_successful_COMPLETE_publication_only`）。
- 上限付き（件数 `max_entries`）。上限超過時は最も古い会話から退避する。退避は記録し、黙って消さない。

会話の同一性: 会話 prefix のトークン列の SHA-256 で episode を決める（同じ prefix の会話は同じ episode）。
turn の順序は invocation_index（会話内の単調増加の番号）で決める。
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import HistoryTurn, causal_history


def conversation_key(prefix_tokens: tuple[int, ...]) -> str:
    """会話 prefix（chat template 後の token 列）の SHA-256。同じ prefix は同じ会話として扱う。"""
    if not prefix_tokens or any(type(t) is not int or t < 0 for t in prefix_tokens):
        raise BlockError("BLOCK 会話 prefix は非空の非負整数列が必要")
    return hashlib.sha256(",".join(str(t) for t in prefix_tokens).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class TurnRecord:
    """完了 turn の記録。会話内の位置（invocation_index）と、mask 前 decode 集約を持つ。"""

    turn_id: str
    turn: HistoryTurn


class TurnStore:
    """会話ごとの完了 turn を保持する LRU（件数上限付き）。プロセス内・揮発。"""

    def __init__(self, max_conversations: int) -> None:
        """最大会話数を検査する（正の整数のみ）。"""
        if type(max_conversations) is not int or max_conversations < 1:
            raise BlockError("BLOCK LRU の上限会話数は正の整数が必要")
        self._max = max_conversations
        self._data: OrderedDict[str, dict[str, TurnRecord]] = OrderedDict()

    def __len__(self) -> int:
        """保持している会話数。"""
        return len(self._data)

    def commit(self, conversation: str, record: TurnRecord) -> None:
        """完了 turn を登録する。同じ turn_id の再登録は拒否し、LRU の末尾へ移す。"""
        turns = self._data.get(conversation)
        if turns is None:
            turns = {}
            self._data[conversation] = turns
        if record.turn_id in turns:
            raise BlockError(f"BLOCK 同じ turn の二重登録: {record.turn_id}")
        turns[record.turn_id] = record
        self._data.move_to_end(conversation)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def history_for(self, conversation: str, current_invocation_index: int, required_ids: tuple[str, ...]) -> tuple[HistoryTurn, ...]:
        """当該 turn より前の turn を、必要な turn_id の全てが揃っている時だけ返す（欠ければ BLOCK）。

        required_ids は会話の過去 turn の全 ID（prefix から特定したもの）。1件でも記録に無ければ BLOCK する。
        未来・同 invocation の turn は BlockError で拒否する（`causal_history` の検査を通す）。
        """
        turns = self._data.get(conversation, {})
        missing = [tid for tid in required_ids if tid not in turns]
        if missing:
            raise BlockError(f"BLOCK 過去 turn の記録が欠落（LRU 退避または未登録）: {missing}")
        self._data.move_to_end(conversation)
        selected = tuple(turns[tid].turn for tid in required_ids)
        try:
            causal_history(current_invocation_index, selected)  # 未来・重複の検査（EMA の値は呼出側で作る）
        except ValueError as exc:
            raise BlockError(f"BLOCK 過去 turn の因果検査に失敗: {exc}") from exc
        return selected

"""BLOCK を表す例外。黙った fallback をせず、理由を文字列で必ず持つ。"""
from __future__ import annotations


class BlockError(RuntimeError):
    """検査で止める（起動・CLI の BLOCK）。メッセージに理由と内訳を含める。"""


class RequestLimitError(BlockError):
    """その request だけの拒否（prompt が文脈の上限に届く・出力の余地が無い）。engine は壊れていないので、以後の request は受ける。

    A30・A31 の教訓: 文脈の上限は request の性質であって engine の障害ではない。engine 障害と同じ扱いにすると serve ごと止まる。
    HTTP は 400 `context_length_exceeded`（OpenAI の慣例。agent 側は文脈超過として扱い、再試行しない）。
    """

"""BLOCK を表す例外。黙った fallback をせず、理由を文字列で必ず持つ。"""
from __future__ import annotations


class BlockError(RuntimeError):
    """検査で止める（起動・CLI の BLOCK）。メッセージに理由と内訳を含める。"""

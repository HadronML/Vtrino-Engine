"""検査用の byte 対応表（GPT-2 系 ByteLevel の標準写像）。配布 tokenizer の byte 表と同じ式。"""

from __future__ import annotations


def byte_vocab() -> dict[str, int]:
    """byte 0〜255 を ByteLevel の表示文字へ写し、対応する ID（= byte 値）の vocab を返す。"""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars = printable[:]
    extra = 0
    for b in range(256):
        if b not in printable:
            chars.append(256 + extra)
            printable.append(b)
            extra += 1
    mapping = {b: chr(c) for b, c in zip(printable, chars, strict=True)}
    return {mapping[b]: b for b in range(256)}

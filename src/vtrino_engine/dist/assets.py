"""配布 asset（chat template・generation_config）の検査と、配布版 generation_config の導出。

- chat template は engine 同梱の `chat/assets/chat_template.jinja` と byte 一致を要求する。配布の既定 system prompt
  （system 未指定時のみ入る）の有無は、描画で確かめる（`verify_default_system`）。
- generation_config は Qwen 元の値に presence_penalty 1.5 を足すだけにする（`derive_generation_config`）。
  既に別の presence_penalty があれば BLOCK（黙って上書きしない）。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from vtrino_engine.backends.base import Sampling
from vtrino_engine.errors import BlockError

BUNDLED_CHAT_TEMPLATE = Path(__file__).resolve().parents[1] / "chat" / "assets" / "chat_template.jinja"
DEFAULT_SYSTEM = "You are Vtrino-V1-Flash, a large language model developed by HadronML."


def derive_generation_config(source: dict[str, Any]) -> dict[str, Any]:
    """Qwen 元の generation_config に presence_penalty（engine 既定）だけを足す。

    元が既に presence_penalty を持つ場合は、値が engine 既定と一致する時だけ通す。異なれば BLOCK。
    """
    presence = Sampling().presence
    if "presence_penalty" in source and source["presence_penalty"] != presence:
        raise BlockError("元 generation_config の presence_penalty が engine 既定と異なる")
    return {**source, "presence_penalty": presence}


def check_chat_template(path: Path, *, bundled: Path = BUNDLED_CHAT_TEMPLATE) -> None:
    """配布 chat template が engine 同梱版と byte 一致することを検査する（ずれは BLOCK）。"""
    if not path.is_file() or not bundled.is_file():
        raise BlockError("chat template の比較元が無い")
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashlib.sha256(bundled.read_bytes()).hexdigest():
        raise BlockError("配布 chat_template が engine 同梱版と一致しない")


def verify_default_system(template: str) -> None:
    """既定 system prompt が template に入っていることを描画で確かめる（system 未指定→入る、指定→入らない）。"""
    from vtrino_engine.chat.template import ChatTemplate

    chat = ChatTemplate(template)
    unset = chat.render([{"role": "user", "content": "hi"}], None, {})
    if DEFAULT_SYSTEM not in unset:
        raise BlockError("system 未指定時に既定 system prompt が入らない")
    given = chat.render([{"role": "system", "content": "custom sys"}, {"role": "user", "content": "hi"}], None, {})
    if DEFAULT_SYSTEM in given or "custom sys" not in given:
        raise BlockError("system 指定時に既定 system prompt が入る、または指定値が入らない")

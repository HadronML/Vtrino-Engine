"""配布 asset（chat template・generation_config）の検査と、配布版 generation_config の導出。

- chat template は engine 同梱の `chat/assets/chat_template.jinja` と byte 一致を要求する。配布の既定 system prompt
  （system 未指定時のみ入る）の有無は、描画で確かめる（`verify_default_system`）。
- generation_config は Qwen 元の値に presence_penalty（engine 既定 0）を明示で足すだけにする（`derive_generation_config`）。
  既に別の presence_penalty があれば BLOCK（黙って上書きしない）。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from vtrino_engine.backends.base import Sampling
from vtrino_engine.errors import BlockError

BUNDLED_CHAT_TEMPLATE = Path(__file__).resolve().parents[1] / "chat" / "assets" / "chat_template.jinja"
# E-H19（リリースの準備、2026-12-04）: 配布の NOTICE と第三者のライセンスは engine 同梱の file から書く（材料の旧 NOTICE・
# THIRD_PARTY_NOTICES・README は配布に入れない）。SHA は同梱の file の値で固定し、build と verify が照合する。
_RELEASE_DIR = Path(__file__).resolve().parent / "release"
RELEASE_FILES: dict[str, tuple[Path, str]] = {
    "NOTICE": (_RELEASE_DIR / "NOTICE", "d1ed93d1448bc8dacdf1c72b1832103c4b11195ff68798351fad7d1128f323a6"),
    "licenses/Apache-2.0.txt": (_RELEASE_DIR / "Apache-2.0.txt", "2b30bc81b66fa0686179e0e241edcd2a2818cb9ceb869bcadc3fc768b73bf92c"),
}
# 配布の木に置いてよい、manifest の外の file（Hub の model card と Hub が作る file、huggingface_hub の local_dir の metadata）。
# engine はこれらを読まない。それ以外の未知の file は従来どおり BLOCK。
UNPINNED_ROOT_FILES = frozenset({"README.md", ".gitattributes"})
UNPINNED_PREFIXES = (".cache/huggingface/",)
# model card の画像（2026-12-05）: `assets/` 直下の画像だけ。engine は読まない。下の階層・他の拡張子は BLOCK のまま。
CARD_IMAGE_DIR = "assets"
CARD_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")


def is_unpinned_hub_file(name: str) -> bool:
    """配布の木で manifest の外に置いてよい file か（model card とその画像・.gitattributes・huggingface_hub の metadata）。"""
    parts = name.split("/")
    card_image = len(parts) == 2 and parts[0] == CARD_IMAGE_DIR and parts[1].lower().endswith(CARD_IMAGE_SUFFIXES) \
        and not parts[1].startswith(".")
    return name in UNPINNED_ROOT_FILES or name.startswith(UNPINNED_PREFIXES) or card_image


def tokenizer_config_with_template(source: Path, *, template: Path) -> bytes:
    """材料の tokenizer_config.json の `chat_template` を配布の template（`template`、配布の chat_template.jinja の元）に
    差し替えた byte を返す（production では chat_template.jinja が engine 同梱と byte 一致することを別に検査している）。

    E-H19（2026-12-05）: 配布の `chat_template.jinja`（既定 system prompt 入り）と tokenizer_config.json の中の template が
    食い違わないようにする（tokenizer を直接使う道具でも同じ template になる）。他の項目は順序ごとそのまま、書式は元と同じ
    indent 4・末尾改行。材料が JSON の object でなければ BLOCK。
    """
    import json

    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BlockError("BLOCK tokenizer_config.json is not valid JSON") from exc
    if not isinstance(doc, dict):
        raise BlockError("BLOCK tokenizer_config.json must be a JSON object")
    doc["chat_template"] = template.read_text(encoding="utf-8")
    return (json.dumps(doc, indent=4, ensure_ascii=False) + "\n").encode("utf-8")


def check_tokenizer_config_template(path: Path, *, template: Path) -> None:
    """配布の tokenizer_config.json の `chat_template` が配布の chat_template.jinja（`template`）と一致することを検査する。"""
    import json

    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BlockError("BLOCK distribution tokenizer_config.json is not valid JSON") from exc
    if not isinstance(doc, dict) or doc.get("chat_template") != template.read_text(encoding="utf-8"):
        raise BlockError("BLOCK distribution tokenizer_config.json chat_template does not match the distribution chat template")


def is_unpinned_hub_dir(name: str) -> bool:
    """huggingface_hub の metadata の dir（`.cache`・`.cache/huggingface` とその下）か。"""
    return name in (".cache", ".cache/huggingface", CARD_IMAGE_DIR) or name.startswith(UNPINNED_PREFIXES)


def check_release_file(name: str, path: Path) -> None:
    """同梱の NOTICE・ライセンスの file が engine の固定 SHA と一致することを検査する（ずれは BLOCK）。"""
    _source, sha = RELEASE_FILES[name]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise BlockError(f"BLOCK distribution {name} does not match the engine-bundled release file")
DEFAULT_SYSTEM = "You are Vtrino-V1-Flash, a large language model developed by HadronML."


def derive_generation_config(source: dict[str, Any]) -> dict[str, Any]:
    """Qwen 元の generation_config に presence_penalty（engine 既定）だけを足す。

    元が既に presence_penalty を持つ場合は、値が engine 既定と一致する時だけ通す。異なれば BLOCK。
    """
    presence = Sampling().presence
    if "presence_penalty" in source and source["presence_penalty"] != presence:
        raise BlockError("original generation_config presence_penalty differs from the engine default")
    return {**source, "presence_penalty": presence}


def check_chat_template(path: Path, *, bundled: Path = BUNDLED_CHAT_TEMPLATE) -> None:
    """配布 chat template が engine 同梱版と byte 一致することを検査する（ずれは BLOCK）。"""
    if not path.is_file() or not bundled.is_file():
        raise BlockError("no chat template to compare against")
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashlib.sha256(bundled.read_bytes()).hexdigest():
        raise BlockError("distribution chat_template does not match the engine-bundled version")


def verify_default_system(template: str) -> None:
    """既定 system prompt が template に入っていることを描画で確かめる（system 未指定→入る、指定→入らない）。"""
    from vtrino_engine.chat.template import ChatTemplate

    chat = ChatTemplate(template)
    unset = chat.render([{"role": "user", "content": "hi"}], None, {})
    if DEFAULT_SYSTEM not in unset:
        raise BlockError("default system prompt is not applied when system is unspecified")
    given = chat.render([{"role": "system", "content": "custom sys"}, {"role": "user", "content": "hi"}], None, {})
    if DEFAULT_SYSTEM in given or "custom sys" not in given:
        raise BlockError("default system prompt is applied when system is specified, or the specified value is not applied")

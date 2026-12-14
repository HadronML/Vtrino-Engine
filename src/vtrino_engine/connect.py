"""`vtrino connect`: 動いている serve に届くかを確かめ、各 tool の接続設定を表示する（U2、Strata の `strata connect` を参考）。

serve の `/health` と `/v1/models` を読んで、届かない・engine が止まっている時はその旨と理由を出して非 0 で終わる（設定だけ出して成功を
装わない）。設定例は API の形ごと（OpenAI chat.completions 互換・Anthropic Messages 互換）に出す。tool 固有の設定項目名は、その tool の
文書で確かめた範囲だけを書く（Claude Code の環境変数）。他の tool は「base URL と model 名」を渡す一般形で示す。
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from typing import Any

from vtrino_engine.chat.request import MODEL_NAME


def _get(url: str, timeout: float) -> tuple[int, Any]:
    """GET して (status, JSON)。接続できなければ (0, 理由)。"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, str(exc)


def guide(base: str) -> str:
    """接続の設定例（API の形ごと＋ターミナルチャット）。"""
    return "\n".join([
        f"Vtrino-Engine is serving {MODEL_NAME} at {base}",
        "",
        "OpenAI-compatible (chat.completions):",
        f"  base URL : {base}/v1",
        f"  model    : {MODEL_NAME}",
        "  API key  : any non-empty string (the server does not check it; it listens on loopback only)",
        "",
        "Anthropic-compatible (Messages API, e.g. Claude Code):",
        f"  export ANTHROPIC_BASE_URL={base}",
        "  export ANTHROPIC_AUTH_TOKEN=vtrino-local",
        f"  export ANTHROPIC_MODEL={MODEL_NAME}",
        "  (thinking.budget_tokens is accepted but not enforced; the length of thinking follows the model's effort setting)",
        "",
        "Terminal chat (attach to this server):",
        f"  vtrino chat --url {base}",
        "",
        "Quick curl test:",
        f"  curl {base}/v1/chat/completions -H 'Content-Type: application/json' \\",
        f'    -d \'{{"model":"{MODEL_NAME}","messages":[{{"role":"user","content":"Hello!"}}]}}\'',
        "",
        "Not supported yet: OpenAI Responses API, image input.",
    ])


def main(argv: list[str]) -> int:
    """serve に届くかを確かめて接続設定を表示する。届かない・停止中は非 0。"""
    parser = argparse.ArgumentParser(prog="vtrino connect", description="Check the running server and print connection settings")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    base = f"http://{args.host}:{args.port}"
    status, body = _get(base + "/health", args.timeout)
    if status == 0:
        print(f"BLOCK cannot reach the server at {base}: {body}. Start it with `vtrino run` or `vtrino serve` first.")
        return 2
    if status != 200:
        reason = (body or {}).get("error", {}).get("message", body) if isinstance(body, dict) else body
        print(f"BLOCK the server at {base} is not healthy (HTTP {status}): {reason}")
        return 3
    status, models = _get(base + "/v1/models", args.timeout)
    ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
    if status != 200 or MODEL_NAME not in ids:
        print(f"BLOCK the server at {base} does not list {MODEL_NAME} (HTTP {status}): {ids}")
        return 3
    print(guide(base))
    return 0


__all__ = ["guide", "main"]

"""E-H16 の CPU リハーサル（runbook-H16 §3-1・3-2 の HTTP の経路を toy で通す）。偽物は計算の最下層（toy の chooser）だけ。

経路: serve（HTTP）→ GET memory → profile start（wall）→ tool 呼出し（new）→ tool の結果（splice）→ 前 turn の書換え
（07 型＝prompt-prefix、再利用は前 turn の生成の見出しの直後まで）→ profile stop → profile start（layers）→ 新しい会話 →
profile stop → GET memory。観測点は `x_vtrino` の kv_path・kv_reused_tokens と、report の schema。
"""
from __future__ import annotations

import http.client
import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests.test_h15_rehearsal_chain import _chat, _script, _serve_engine
from tests.test_tool_call_malformed import GOOD
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _post(addr: str, body: dict[str, Any], *, path: str = "/v1/chat/completions") -> tuple[int, Any]:
    """POST して (status, JSON) を返す（`tests/test_server_http._post` と同じ形に path を足したもの）。"""
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    conn.close()
    return res.status, json.loads(raw)


def _get(addr: str, path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://{addr}{path}", timeout=60) as resp:
        assert resp.status == 200
        return json.loads(resp.read())  # type: ignore[no-any-return]


def test_h16_rehearsal_memory_profile_and_prompt_prefix_over_http(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """runbook-H16 の測る手順（memory・profile・07 型の再利用）を、HTTP の 1 本の経路で最後まで通す。"""
    server, addr, _engine = _serve_engine(tokenizer, template, _script([GOOD, "了解しました。", "書き換え後の答え。", "新しい話題です。"]))
    try:
        before = _get(addr, "/v1/vtrino/memory")
        assert before["schema"] == "vtrino.memory.v1" and before["census"] is not None
        status, started = _post(addr, {"mode": "wall"}, path="/v1/vtrino/profile/start")
        assert status == 200 and started == {"started": "wall"}

        status, t1 = _post(addr, _chat([{"role": "user", "content": "ls して"}]))
        assert status == 200 and t1["x_vtrino"]["kv_path"] == "new"
        call = t1["choices"][0]["message"]["tool_calls"][0]
        assistant = {k: v for k, v in t1["choices"][0]["message"].items() if k in ("role", "content", "tool_calls")}
        tool_result = {"role": "tool", "tool_call_id": call["id"], "content": "a.txt\nb.txt"}
        status, t2 = _post(addr, _chat([{"role": "user", "content": "ls して"}, assistant, tool_result]))
        assert status == 200 and t2["x_vtrino"]["kv_path"] == "splice"
        # 前 turn の応答を書き換えて新しい user を足す（E-H15-4 の 06 型）。t2 は splice で、KV は t1 の生成の token 列（tool 呼出し）で
        # 続いている。書き換えた履歴の描画は t1 の tool 呼出しの所で生成と違うので、境界（t2 の見出しの直後）まで一致せず new になる
        # （会話の保存は live＋boundary 1 個の設計。2026-11-28 の決定）。
        edited = {"role": "assistant", "content": "別の答え"}
        history3 = [{"role": "user", "content": "ls して"}, assistant, tool_result, edited, {"role": "user", "content": "続けて"}]
        status, t3 = _post(addr, _chat(history3))
        assert status == 200 and t3["x_vtrino"]["kv_path"] == "new"
        # 07 型: t3（全 prefill＝描画の token 列）の応答を client が書き換えて返し、新しい user を足す → splice ではなく、
        # t3 の生成の見出しの直後までの再利用（E-H15-4 では、ここが 1 token の差で new になっていた）。
        rewritten3 = {"role": "assistant", "content": "client が書き換えた答え"}
        status, t4 = _post(addr, _chat([*history3, rewritten3, {"role": "user", "content": "もう一度"}]))
        assert status == 200 and t4["x_vtrino"]["kv_path"] == "prompt-prefix"
        assert t4["x_vtrino"]["kv_reused_tokens"] > 0

        status, wall = _post(addr, {}, path="/v1/vtrino/profile/stop")
        assert status == 200 and wall["schema"] == "vtrino.profile.v1" and wall["decode_forwards"]["count"] >= 1
        status, _ = _post(addr, {"mode": "layers"}, path="/v1/vtrino/profile/start")
        assert status == 200
        status, fresh = _post(addr, _chat([{"role": "user", "content": "新しい会話"}], max_tokens=8))
        assert status == 200 and fresh["x_vtrino"]["kv_path"] == "new"
        status, layers = _post(addr, {}, path="/v1/vtrino/profile/stop")
        assert status == 200 and layers["mode"] == "layers" and layers["labels"]
        status, conflict = _post(addr, {}, path="/v1/vtrino/profile/stop")
        assert status == 409 and "error" in conflict  # 開いていない計測の stop は conflict（黙って空の report を返さない）
        after = _get(addr, "/v1/vtrino/memory")
        assert after["residency"]["available"] in (True, False)
    finally:
        server.shutdown()
        server.server_close()

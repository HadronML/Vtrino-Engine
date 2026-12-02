"""U3: `GET /v1/vtrino/stats` と `vtrino top`。request の終わりに観測が 1 件ずつ記録され（OpenAI・Anthropic の両経路）、top が表にする。"""

from __future__ import annotations

import http.client
import json

import pytest

from tests.test_server_http import TEMPLATE, _serve, _text_script
from vtrino_engine import cli
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _call(addr: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request(method, path, body=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    out = json.loads(res.read())
    conn.close()
    return res.status, out


def test_stats_record_both_apis_and_top_renders(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    server, addr = _serve(tokenizer, template, _text_script("答え"))
    try:
        assert _call(addr, "GET", "/v1/vtrino/stats")[1]["totals"]["requests"] == 0
        assert _call(addr, "POST", "/v1/chat/completions", {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}],
                                                             "chat_template_kwargs": {"enable_thinking": False}})[0] == 200
        assert _call(addr, "POST", "/v1/messages", {"model": "Vtrino-V1-Flash", "max_tokens": 16, "thinking": {"type": "disabled"},
                                                    "messages": [{"role": "user", "content": "y"}]})[0] == 200
        status, doc = _call(addr, "GET", "/v1/vtrino/stats")
        assert status == 200 and doc["schema"] == "vtrino.stats.v1" and doc["engine_failure"] is None
        assert doc["totals"]["requests"] == 2 and doc["totals"]["ok"] == 2
        apis = [r["api"] for r in doc["recent"]]
        assert apis == ["openai", "anthropic"]
        first = doc["recent"][0]
        assert first["completion_tokens"] == len("答え".encode()) and first["seconds"] >= 0 and first["kv_path"]
        host, port = addr.split(":")
        assert cli.main(["top", "--host", host, "--port", port, "--once"]) == 0
        out = capsys.readouterr().out
        assert "requests 2 (ok 2, failed 0)" in out and "anthropic" in out and "openai" in out
    finally:
        server.shutdown()
        server.server_close()

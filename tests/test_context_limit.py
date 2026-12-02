"""文脈の上限の扱い（A30・A31 の教訓）: その request だけを拒否し、engine・serve は止めない。末尾は検証 block の B−1 を残す（A31 の案 C と同じ）。"""

from __future__ import annotations

import http.client
import json

import pytest

from tests.test_server_http import EOS, TEMPLATE
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, output_limit
from vtrino_engine.errors import RequestLimitError
from vtrino_engine.server.app import ServerConfig, make_server


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def test_output_limit_reserves_the_verify_block_and_rejects_only_the_request() -> None:
    kw = {"max_total_tokens": 100, "max_output_tokens": 50}
    assert output_limit(40, None, verify_block=1, **kw) == 50  # 余地 60、出力の上限 50
    assert output_limit(90, None, verify_block=1, **kw) == 10
    assert output_limit(90, None, verify_block=8, **kw) == 3  # 余地 10 − 7
    assert output_limit(92, None, verify_block=8, **kw) == 1
    with pytest.raises(RequestLimitError, match="no output room"):
        output_limit(93, None, verify_block=8, **kw)  # 余地 7 − 7 = 0
    with pytest.raises(RequestLimitError, match="reaches the total limit"):
        output_limit(100, None, verify_block=1, **kw)
    with pytest.raises(RequestLimitError, match="exceeds the output room"):
        output_limit(90, 4, verify_block=8, **kw)  # 明示の max_tokens は黙って縮めない
    assert output_limit(90, 3, verify_block=8, **kw) == 3


def test_context_limit_is_a_400_and_the_server_stays_healthy(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    def ok(i: int, _: tuple[int, ...]) -> int:
        return EOS

    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=256, max_output_tokens=64,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=ok)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0, exit_on_engine_failure=True))
    import threading

    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    addr = f"{host}:{port}"

    def post(path: str, body: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(addr, timeout=60)
        conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        res = conn.getresponse()
        out = json.loads(res.read())
        conn.close()
        return res.status, out

    try:
        long = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x" * 400}]}
        status, body = post("/v1/chat/completions", long)
        assert status == 400 and body["error"]["code"] == "context_length_exceeded"
        status, body = post("/v1/messages", {**long, "max_tokens": 8})
        assert status == 400 and body["error"]["type"] == "invalid_request_error" and "context_length_exceeded" in body["error"]["message"]
        assert server.vtrino_app.scheduler.broken is None  # type: ignore[attr-defined]
        conn = http.client.HTTPConnection(addr, timeout=10)
        conn.request("GET", "/health")
        assert conn.getresponse().status == 200
        conn.close()
        status, _ = post("/v1/chat/completions", {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "hi"}],
                                                   "chat_template_kwargs": {"enable_thinking": False}})
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()

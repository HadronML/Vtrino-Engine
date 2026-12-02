"""`vtrino connect`: 動いている serve に届けば設定を出して 0、届かない・停止中は理由を出して非 0（成功を装わない）。"""

from __future__ import annotations

import socket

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


def test_connect_prints_settings_for_a_healthy_server(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    server, addr = _serve(tokenizer, template, _text_script("ok"))
    try:
        host, port = addr.split(":")
        assert cli.main(["connect", "--host", host, "--port", port]) == 0
        out = capsys.readouterr().out
        assert f"ANTHROPIC_BASE_URL=http://{host}:{port}" in out and "Vtrino-V1-Flash" in out and f"http://{host}:{port}/v1" in out
    finally:
        server.shutdown()
        server.server_close()


def test_connect_fails_when_nothing_listens(capsys: pytest.CaptureFixture[str]) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert cli.main(["connect", "--port", str(port), "--timeout", "1"]) == 2
    assert "cannot reach the server" in capsys.readouterr().out

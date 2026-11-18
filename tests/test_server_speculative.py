"""server 経由の x_vtrino.speculative の検査（E-F3c）。投機ありの request で出る・投機なしの request で出ない。CPU・toy のみ。

条件 A（全常駐）の toy で、投機なしの server と投機ありの server（偽 drafter）に同じ request を送り、
x_vtrino.speculative の有無と生成文の一致を確かめる。
"""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from typing import Any

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.server.app import ServerConfig, make_server
from vtrino_engine.speculative import SpeculativeConfig

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
EOS = 248044
FULL = 48 * 512
VOCAB = 248320


class _Wrong:
    """常に外す偽 drafter（正解列から切り出し、必ず違う値）。position は絶対位置なので、最初の観測の行数（prompt 長）を引く。"""

    def __init__(self, truth: list[int]) -> None:
        self.truth = truth
        self.prompt_len: int | None = None

    def observe_inputs(self, taps: Any) -> None:
        """最初の観測（prefill の全位置）の行数を prompt 長として覚える。"""
        if self.prompt_len is None:
            self.prompt_len = len(taps)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        del anchor
        assert self.prompt_len is not None, "observe_inputs must come first (the prefill taps)"
        index = position - self.prompt_len
        out = []
        for k in range(block - 1):
            idx = index + 1 + k
            true = self.truth[idx] if idx < len(self.truth) else 0
            out.append((true + 1) % VOCAB)
        return tuple(out)


def _serve(tok: ChatTokenizer, tmpl: ChatTemplate, *, spec: SpeculativeConfig | None, draft: Any) -> tuple[Any, str]:
    """全常駐の toy で server を立てる。spec が None なら投機なし。"""
    cfg = EngineConfig(p2t_budget_slots=FULL, speculative=spec, turn_store_max_records=8, max_total_tokens=4096,
                       max_output_tokens=512)
    engine = Engine.toy(tokenizer=tok, template=tmpl, config=cfg, chooser=None, draft_source=draft)
    engine.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return server, f"{host}:{port}"


def _post(addr: str, body: dict[str, Any]) -> dict[str, Any]:
    conn = http.client.HTTPConnection(addr, timeout=120)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    conn.close()
    assert res.status == 200, raw
    return json.loads(raw)


def test_server_speculative_document_present_only_when_speculating(byte_tokenizer: ChatTokenizer) -> None:
    """投機ありの request は x_vtrino.speculative を出し、投機なしは出さない。生成文は同じ（全常駐・偽 drafter）。"""
    tmpl = ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))
    body = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "q"}], "max_tokens": 6, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    # 正解列は投機なしの Engine の生成（token 列）から取る。HTTP の応答は token 列を持たないため直接は使わない。
    from vtrino_engine.backends.base import Sampling

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    plain_eng = Engine.toy(tokenizer=byte_tokenizer, template=tmpl,
                           config=EngineConfig(p2t_budget_slots=FULL, speculative=None), draft_source=None)
    plain_eng.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    truth = list(plain_eng.generate([{"role": "user", "content": "q"}], sampling=greedy, max_tokens=6, stop=(),
                                    request_id="truth", template_kwargs={"enable_thinking": False}).generated)

    plain_server, plain_addr = _serve(byte_tokenizer, tmpl, spec=None, draft=None)
    try:
        plain = _post(plain_addr, body)
    finally:
        plain_server.shutdown()
    assert "speculative" not in plain["x_vtrino"], "the plain request must not carry x_vtrino.speculative"

    spec_server, spec_addr = _serve(byte_tokenizer, tmpl, spec=SpeculativeConfig(block=4), draft=_Wrong(truth))
    try:
        spec = _post(spec_addr, body)
    finally:
        spec_server.shutdown()
    assert "speculative" in spec["x_vtrino"], "the speculative request must carry x_vtrino.speculative"
    assert spec["x_vtrino"]["speculative"]["block"] == 4
    assert spec["choices"][0]["message"]["content"] == plain["choices"][0]["message"]["content"]

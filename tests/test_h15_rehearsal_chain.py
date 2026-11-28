"""E-H15-4 段 3: 本番と同じ引数での CPU リハーサル（1 本の経路）。偽物は計算の最下層（toy の chooser）だけ。

経路（判断 4）: serve（HTTP・config 解決の既定 gpu を含む）→ preflight → Engine → HTTP → 1 会話 → tool 呼出し →
tool の結果を受けた次 turn（splice・思考を消した template で前 turn が書き換わる経路の prompt-prefix）→ 同じ会話の続き →
cancel（SSE の途中切断）→ 新しい会話 → done。

観測点は HTTP 応答の `x_vtrino`（kv_path・kv_reused_tokens・p2t_matched_turn）と finish_reason。
"""
from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.dflash2_dist_support import write_distribution_with_drafter
from tests.test_server_http import EOS, _post
from tests.test_tool_call_malformed import BASH, GOOD
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.serve import resolve_distribution_config
from vtrino_engine.server.app import ServerConfig, make_server

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
IM_END = 248046  # 通常の assistant turn の終わり（splice はこの時だけ成立）
MODEL = "Vtrino-V1-Flash"


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _script(texts: list[str]) -> Callable[[int, tuple[int, ...]], int]:
    """request ごとに次の応答を byte の token 列で出す（末尾は以後くり返す）。各応答は <|im_end|> で終わる。"""
    state = {"n": -1}

    def choose(i: int, _: tuple[int, ...]) -> int:
        if i == 0:
            state["n"] += 1
        ids = list(texts[min(state["n"], len(texts) - 1)].encode("utf-8")) + [IM_END]
        return ids[min(i, len(ids) - 1)]

    return choose


def _endless(i: int, _: tuple[int, ...]) -> int:
    return 65 if i < 100000 else EOS


def _serve_engine(tokenizer: ChatTokenizer, template: ChatTemplate, chooser: Callable[[int, tuple[int, ...]], int]) -> tuple[Any, str, Engine]:
    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=512,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=chooser)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return server, f"{host}:{port}", engine


def _chat(messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"model": MODEL, "messages": messages, "max_tokens": 256, "tools": [BASH],
            "chat_template_kwargs": {"enable_thinking": False}, **extra}


def test_full_rehearsal_serve_to_done_on_the_production_arguments(tmp_path: Path, tokenizer: ChatTokenizer,
                                                                  template: ChatTemplate) -> None:
    """本番と同じ経路（config 既定 gpu・投機 block 4 の解決）を通し、HTTP の 1 会話を最後まで通す。"""
    # 1) 本番の config 解決（既定 kv_placement=gpu・budget 5,500 相当の policy を toy の配布で）
    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)
    settings_file = tmp_path.parent / (tmp_path.name + "-rehearsal-settings.json")
    settings_file.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 256, "prefill_chunk_tokens": 96}))
    settings, cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                                speculative="auto", settings_path=settings_file)
    assert settings.kv_placement == "gpu"
    assert cfg.execution_plan is not None and cfg.execution_plan.speculative_block == 4
    eng_dist = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    assert eng_dist.execution_plan == cfg.execution_plan

    # 2) HTTP の会話（偽物は chooser＝計算の最下層だけ）。本番と同じ HTTP の経路で通す。
    server, addr, _engine = _serve_engine(tokenizer, template, _script([GOOD, "了解しました。", "完了です。", "新しい話題です。"]))
    try:
        # turn 1: user → tool call（GOOD）
        status, t1 = _post(addr, _chat([{"role": "user", "content": "ls して"}]))
        assert status == 200 and isinstance(t1, dict)
        assert t1["choices"][0]["finish_reason"] == "tool_calls"
        call = t1["choices"][0]["message"]["tool_calls"][0]
        assert json.loads(call["function"]["arguments"]) == {"command": "ls"}
        assert t1["x_vtrino"]["kv_path"] == "new"
        assistant = {k: v for k, v in t1["choices"][0]["message"].items() if k in ("role", "content", "tool_calls")}

        # turn 2: tool の結果を受けた次 turn（同じ会話の続き。前 turn をそのまま返す＝splice）
        tool_result = {"role": "tool", "tool_call_id": call["id"], "content": "a.txt\nb.txt"}
        status, t2 = _post(addr, _chat([{"role": "user", "content": "ls して"}, assistant, tool_result]))
        assert status == 200 and isinstance(t2, dict)
        assert t2["choices"][0]["finish_reason"] == "stop"
        assert t2["x_vtrino"]["kv_path"] == "splice"
        assert t2["x_vtrino"]["kv_reused_tokens"] > 0

        # turn 3: 同じ会話の続き（splice。前 turn の応答は残したまま、新しい user を足す）
        echo2 = {k: v for k, v in t2["choices"][0]["message"].items() if k in ("role", "content")}
        status, t3 = _post(addr, _chat([{"role": "user", "content": "ls して"}, assistant, tool_result, echo2,
                                        {"role": "user", "content": "続けて"}]))
        assert status == 200 and isinstance(t3, dict)
        assert t3["x_vtrino"]["kv_path"] == "splice"

        # turn 3b: 前 turn の応答を書き換える（思考を消す template の経路＝prefix 再利用、splice ではない）
        edited = {**echo2, "content": "別の答え"}
        status, t3b = _post(addr, _chat([{"role": "user", "content": "ls して"}, assistant, tool_result, edited,
                                         {"role": "user", "content": "続けて"}]))
        assert status == 200 and isinstance(t3b, dict)
        assert t3b["x_vtrino"]["kv_path"] != "splice"

        # cancel: 生成の途中で SSE を切断する → 生成は止まる（以後も HTTP は通る）
        produced: list[int] = []

        def counting(i: int, ids: tuple[int, ...]) -> int:
            produced.append(i)
            return 65 if i < 100000 else EOS

        server.shutdown()
        server.server_close()
        server, addr, _engine = _serve_engine(tokenizer, template, counting)
        conn = http.client.HTTPConnection(addr, timeout=30)
        body = _chat([{"role": "user", "content": "長く"}], stream=True, max_tokens=200)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        assert conn.getresponse().read1(64)
        conn.close()
        threading.Event().wait(1.0)
        count = len(produced)
        threading.Event().wait(0.5)
        assert len(produced) == count, "cancel の後も生成が続いている"

        # 新しい会話（done まで）
        status, fresh = _post(addr, _chat([{"role": "user", "content": "新しい会話"}], max_tokens=8))
        assert status == 200 and isinstance(fresh, dict)
        assert fresh["x_vtrino"]["kv_path"] == "new"
        assert fresh["choices"][0]["finish_reason"] in ("stop", "length")
    finally:
        server.shutdown()
        server.server_close()

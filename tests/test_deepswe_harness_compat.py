"""DeepSWE（Pier / mini-swe-agent v2.4.6 + litellm）が vtrino serve へ送る HTTP 契約と多ターン KV splice を検査する。

確認項目:
- `/health` と `/v1/models` が Pier の起動確認契約（HTTP 200・`Vtrino-V1-Flash`）を満たす。
- `mini-swe-agent` の公式 `bash` tool schema・`reasoning_effort="xhigh"`・`tool_choice="auto"` が受理される。
- 3 ターン連続の `system → user → assistant(tool_calls) → tool → ...` 折り返しで、
  `reasoning_content` を送り返した場合も省いた場合も 2 ターン目以降が `x_vtrino.kv_path == "splice"`
  かつ `x_vtrino.kv_reused_tokens > 0` で KV を再利用する。
"""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.server.app import ServerConfig, make_server

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
IM_END = 248046  # <|im_end|>（実モデルと同じ turn 終端 token）

MINI_SWE_BASH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command in the task container.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute."},
            },
            "required": ["command"],
        },
    },
}


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _post(addr: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    conn.close()
    return res.status, json.loads(raw)


def _scripted_turns(turns: list[str]) -> Any:
    """呼び出しごとに指定の UTF-8 テキスト列を返す chooser（turn 終了時に EOS）。"""
    turn_idx = -1
    cur_ids: list[int] = []

    def choose(step: int, _prompt: tuple[int, ...]) -> int:
        nonlocal turn_idx, cur_ids
        if step == 0:
            turn_idx += 1
            cur_ids = list(turns[turn_idx].encode("utf-8"))
        return cur_ids[step] if step < len(cur_ids) else IM_END

    return choose


def test_mini_swe_agent_multiturn_bash_tool_loop_hits_kv_splice(
    tokenizer: ChatTokenizer, template: ChatTemplate,
) -> None:
    """mini-swe-agent v2.4.6 の 3 ターン bash tool ループが 200 で完走し、reasoning 返送あり/なし両方とも KV splice が効く。"""
    turns = [
        '<think>check repo</think><tool_call>\n<function=bash>\n<parameter=command>ls -la</parameter>\n</function>\n</tool_call>',
        '<think>run tests</think><tool_call>\n<function=bash>\n<parameter=command>pytest -q</parameter>\n</function>\n</tool_call>',
        '<think>done</think><tool_call>\n<function=bash>\n<parameter=command>echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT</parameter>\n</function>\n</tool_call>',
    ]
    cfg = EngineConfig(
        p2t_budget_slots=48 * 10 + 960, turn_store_max_records=16,
        max_total_tokens=4096, max_output_tokens=512, speculative=None,
    )
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=_scripted_turns(turns))
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    addr = f"{host}:{port}"
    try:
        # 1. Pier の rpc_ready が見る /health と /v1/models
        conn = http.client.HTTPConnection(addr, timeout=10)
        conn.request("GET", "/health")
        hres = conn.getresponse()
        assert hres.status == 200 and json.loads(hres.read()) == {"status": "ok"}
        conn.request("GET", "/v1/models")
        models = json.loads(conn.getresponse().read())
        assert models["data"][0]["id"] == "Vtrino-V1-Flash"
        conn.close()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a helpful assistant that can interact with a computer via bash."},
            {"role": "user", "content": "Fix the cache flag bug and submit."},
        ]
        prev_reused = 0
        for turn in range(3):
            status, body = _post(addr, {
                "model": "Vtrino-V1-Flash",
                "messages": messages,
                "tools": [MINI_SWE_BASH_TOOL],
                "tool_choice": "auto",
                "reasoning_effort": "xhigh",
                "stream": False,
            })
            assert status == 200, body
            choice = body["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            msg = choice["message"]
            assert len(msg["tool_calls"]) == 1
            call = msg["tool_calls"][0]
            assert call["function"]["name"] == "bash"
            xv = body["x_vtrino"]
            assert xv["tool_call_malformed"] is None
            if turn == 0:
                assert xv["kv_path"] == "new"
                assert xv["kv_reused_tokens"] == 0
            else:
                assert xv["kv_path"] == "splice", (turn, xv)
                assert xv["kv_reused_tokens"] > prev_reused
                prev_reused = xv["kv_reused_tokens"]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content"),
                "tool_calls": msg["tool_calls"],
            }
            # turn 0→1 は reasoning_content を返送、turn 1→2 は省略して両経路とも splice することを確認
            if turn == 0 and msg.get("reasoning_content") is not None:
                assistant_msg["reasoning_content"] = msg["reasoning_content"]
            messages.append(assistant_msg)
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"returncode": 0, "output": f"ok turn {turn}"}),
            })
    finally:
        server.shutdown()
        server.server_close()


def test_deepswe_runner_nested_stages_parse_and_resume(tmp_path: Path) -> None:
    """run_deepswe_eval.py の入れ子段階（pilot1⊂fixed8⊂fixed32⊂all）・結果抽出・集計・dry-run を検証する。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_deepswe_eval", Path("scripts/run_deepswe_eval.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. 入れ子順序の契約: pilot1 ⊂ fixed8 ⊂ fixed32（重複なし）
    assert len(mod.PILOT1_TASKS) == 1
    assert len(mod.FIXED8_TASKS) == 8
    assert len(mod.FIXED32_TASKS_NESTED) == 32
    assert mod.FIXED8_TASKS[:1] == mod.PILOT1_TASKS
    assert mod.FIXED32_TASKS_NESTED[:8] == mod.FIXED8_TASKS
    assert len(set(mod.FIXED32_TASKS_NESTED)) == 32

    # 2. 合成タスクディレクトリで all 解決と dry-run が通る
    tasks_root = tmp_path / "tasks"
    all_names = [*mod.FIXED32_TASKS_NESTED, "zzz-extra-task-01", "aaa-extra-task-02"]
    for name in all_names:
        tdir = tasks_root / name
        tdir.mkdir(parents=True)
        (tdir / "task.toml").write_text(f'name = "{name}"\n', encoding="utf-8")
    resolved_all = mod.resolve_stage_tasks("all", tasks_root)
    assert resolved_all[:32] == list(mod.FIXED32_TASKS_NESTED)
    assert resolved_all[32:] == ["aaa-extra-task-02", "zzz-extra-task-01"]

    out_root = tmp_path / "out"
    assert mod.main(["--stage", "pilot1", "--tasks-root", str(tasks_root), "--output-root", str(out_root), "--dry-run"]) == 0
    assert (out_root / "stage-pilot1-tasks.json").is_file()

    # 3. Harbor/Pier 結果 JSON の抽出と集計
    tid = mod.PILOT1_TASKS[0]
    ep_root = out_root / tid
    trial_dir = ep_root / "jobs" / "vtrino-abs-a1" / f"{tid}__abc123"
    trial_dir.mkdir(parents=True)
    (ep_root / "jobs" / "vtrino-abs-a1" / "result.json").write_text("{}", encoding="utf-8")
    (trial_dir / "result.json").write_text(json.dumps({
        "task_name": tid,
        "exception_info": None,
        "verifier_result": {"rewards": {"reward": 1.0}},
        "agent_result": {"n_input_tokens": 50000, "n_output_tokens": 12000},
    }), encoding="utf-8")
    parsed = mod.parse_pier_result(ep_root, "vtrino-abs-a1", tid)
    assert parsed["status"] == "GRADED" and parsed["resolved"] is True

    delta = mod.summarize_vtrino_stats_delta(
        {"recent": [{"request_id": "r0"}]},
        {"recent": [
            {"request_id": "r0"},
            {"request_id": "r1", "kv_path": "new", "kv_reused_tokens": 0, "completion_tokens": 100, "seconds": 2.5},
            {"request_id": "r2", "kv_path": "splice", "kv_reused_tokens": 1500, "completion_tokens": 200, "seconds": 5.0},
        ]},
    )
    assert delta["vtrino_requests_observed"] == 2
    assert delta["kv_paths"] == {"new": 1, "splice": 1}
    assert delta["kv_reused_tokens_sum"] == 1500
    assert delta["mean_end_to_end_tok_s"] == 40.0

    summary = mod.build_summary(
        stage="fixed8",
        task_ids=list(mod.FIXED8_TASKS),
        records_by_id={tid: {"task_id": tid, "wall_seconds": 1800.0, "vtrino_stats": delta, **parsed}},
        profile_note="test-16gb-standin0",
    )
    assert summary["resolved"] == 1 and summary["graded"] == 1
    assert summary["nested_subsets"]["pilot1"]["resolve_rate_pct"] == 100.0
    md = mod.render_markdown_summary(summary)
    assert "abs-module-cache-flags" in md and "PASS" in md


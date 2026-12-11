"""E-H12b 段 D: prefill を 1,568 token ずつ区切る（ユーザー決定 2026-11-20、配布の設計）。

配布の設計の prefill は「新しい区間を先頭から `prefill_chunk_tokens`（既定 1,568）ずつ区切り、各区切りを 1 forward」。
最後の区切りは残りの token。区切りの routing（cache ∪ その区切りの読込み、LRU の反映）は従来の 1 forward の規則のまま。
方式 c の区間（pool の切替え）の境界でも forward を切る（区切りの格子は新しい区間の先頭から）。方式 a の過去 turn の
prompt 区間も同じ規則で区切る。toy（48 層×512 expert の合成重み、CPU 参照）で、区切りの大きさを小さくして確かめる。
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import DEFAULT_PREFILL_CHUNK_TOKENS, Engine, EngineConfig, generation_boundary
from vtrino_engine.errors import BlockError
from vtrino_engine.model import executor as executor_mod

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
IM_END = 248046
NO_THINK = {"enable_thinking": False}


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


@pytest.fixture
def prefill_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[int, int]]]:
    """Executor の prefill の forward ごとの (開始位置, token 数) を記録する（値・順序は変えない）。"""
    calls: list[tuple[int, int]] = []
    real = executor_mod.Executor.forward

    def wrapped(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        if phase == "prefill":
            calls.append((int(self.position), len(tokens)))
        return real(self, tokens, phase=phase, last_only=last_only)

    monkeypatch.setattr(executor_mod.Executor, "forward", wrapped)
    yield calls


def _engine(tokenizer: ChatTokenizer, template: ChatTemplate, chunk: int | None, turns: list[list[int]],
            **kw: Any) -> Engine:
    state = {"turn": -1}

    def choose(step: int, _history: tuple[int, ...]) -> int:
        if step == 0:
            state["turn"] += 1
        seq = turns[state["turn"]]
        return seq[min(step, len(seq) - 1)]

    extra = {} if chunk is None else {"prefill_chunk_tokens": chunk}
    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=8192, max_output_tokens=64,
                       speculative=None, **extra, **kw)
    return Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=choose)


def _grid(start: int, end: int, size: int, cuts: tuple[int, ...] = ()) -> tuple[tuple[int, int], ...]:
    """start から size ずつの格子と、追加の切れ目（区間の境界）で [start, end) を区切った列。"""
    points = sorted({*range(start, end, size), *(c for c in cuts if start < c < end), end})
    return tuple(itertools.pairwise(points))


def _ids(text: str) -> list[int]:
    return list(text.encode("utf-8"))


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "8", None])
def test_prefill_chunk_tokens_must_be_a_positive_integer(bad: Any) -> None:
    """区切りの大きさは正の整数（bool・float・文字列・None・0 以下は BLOCK、黙って直さない）。"""
    with pytest.raises(BlockError, match="prefill_chunk_tokens"):
        EngineConfig(prefill_chunk_tokens=bad, speculative=None)


def test_prefill_chunks_of_uses_the_grid_from_the_new_interval_head() -> None:
    """格子は head＋k×size（区間の内側だけ）、最後は残り。区間が格子の途中から始まっても格子は head 基準。空の区間は BLOCK。"""
    from vtrino_engine.engine import prefill_chunks_of

    assert prefill_chunks_of(0, 0, 10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert prefill_chunks_of(3, 3, 11, 4) == [(3, 7), (7, 11)]
    assert prefill_chunks_of(0, 5, 13, 4) == [(5, 8), (8, 12), (12, 13)]  # 区間の境界 5 で切れ、格子 8・12
    assert prefill_chunks_of(0, 8, 9, 4) == [(8, 9)]
    assert prefill_chunks_of(0, 0, 3136, 1568) == [(0, 1568), (1568, 3136)]
    for args in ((0, 5, 5, 4), (6, 5, 9, 4), (0, 0, 4, 0)):
        with pytest.raises(BlockError):
            prefill_chunks_of(*args)


def test_prefill_chunk_tokens_default_is_the_distribution_design() -> None:
    """既定は 2,560（RTX 3060 12GB E-H42 実測に基づく既定）。起動時設定の既定も同じ値。"""
    from vtrino_engine.config import VtrinoSettings

    assert DEFAULT_PREFILL_CHUNK_TOKENS == 2560
    assert EngineConfig(speculative=None).prefill_chunk_tokens == 2560
    assert VtrinoSettings().prefill_chunk_tokens == DEFAULT_PREFILL_CHUNK_TOKENS


@pytest.mark.parametrize("chunk", [1, 7, 16, 17])
def test_prefill_is_split_from_the_head_of_the_new_interval(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                            prefill_calls: list[tuple[int, int]], chunk: int) -> None:
    """新しい区間（KV の無い会話は 0）を先頭から chunk ずつ区切り、各区切りを 1 forward。最後は残り。receipt に区切りの列。

    E-H16b（2026-11-29）: 生成の見出しの直後 B（会話の境界）でも区切る（receipt の boundary_position）。
    """
    eng = _engine(tokenizer, template, chunk, [[*_ids("AB"), IM_END]])
    out = eng.generate([{"role": "user", "content": "こんにちは、区切りの検査です"}], sampling=None, max_tokens=None,
                       stop=(), request_id="r1", template_kwargs=NO_THINK)
    assert out.cache.boundary == "generation-heading" and 0 < out.cache.boundary_position < len(out.prompt_ids)
    expect = _grid(0, len(out.prompt_ids), chunk, (out.cache.boundary_position,))
    assert out.p2t.prefill_chunks == expect
    assert [(s, n) for s, n in prefill_calls] == [(s, e - s) for s, e in expect]
    assert out.p2t.prefill_forward_tokens == len(out.prompt_ids)
    assert out.p2t.prefill_observed_tokens == len(out.prompt_ids)
    assert len(expect) > 1 or chunk >= len(out.prompt_ids)


def test_default_chunk_keeps_a_short_prompt_in_one_forward(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                           prefill_calls: list[tuple[int, int]]) -> None:
    """既定（1,680）では短い prompt は格子では切れず、生成の見出しの直後 B（E-H16b の会話の境界）だけで 2 forward に分かれる。"""
    eng = _engine(tokenizer, template, None, [[*_ids("AB"), IM_END]])
    out = eng.generate([{"role": "user", "content": "hi"}], sampling=None, max_tokens=None, stop=(), request_id="r1",
                       template_kwargs=NO_THINK)
    b = out.cache.boundary_position
    assert out.cache.boundary == "generation-heading" and 0 < b < len(out.prompt_ids)
    assert out.p2t.prefill_chunks == ((0, b), (b, len(out.prompt_ids)))
    assert prefill_calls == [(0, b), (b, len(out.prompt_ids) - b)]


def test_reused_kv_chunks_start_at_the_new_interval(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                    prefill_calls: list[tuple[int, int]]) -> None:
    """2 turn 目（KV を再利用）は、再利用の終わり（新しい区間の先頭）から区切る。"""
    eng = _engine(tokenizer, template, 5, [[*_ids("AB"), IM_END], [*_ids("C"), IM_END]])
    first = [{"role": "user", "content": "一問目"}]
    a = eng.generate(first, sampling=None, max_tokens=None, stop=(), request_id="t1", template_kwargs=NO_THINK)
    prefill_calls.clear()
    second = [*first, {"role": "assistant", "content": a.content}, {"role": "user", "content": "二問目の質問"}]
    b = eng.generate(second, sampling=None, max_tokens=None, stop=(), request_id="t2", template_kwargs=NO_THINK)
    reused = b.cache.reused_tokens
    assert reused > 0
    heading = generation_boundary(eng.tokenizer, eng.template, second, None, NO_THINK, tuple(b.prompt_ids))
    assert heading is not None and reused < heading
    expect = _grid(reused, len(b.prompt_ids), 5, (heading,))  # E-H16b: この turn の見出しの直後でも区切る
    assert b.p2t.prefill_chunks == expect
    assert [(s, n) for s, n in prefill_calls] == [(s, e - s) for s, e in expect]


def test_history_pool_c_cuts_at_segment_bounds_on_the_head_grid(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                                prefill_calls: list[tuple[int, int]]) -> None:
    """方式 c（KV の無い会話の過去 turn ごとの pool）: 区切りの格子は新しい区間の先頭から、pool の切替え（区間の境界）でも切る。"""
    eng = _engine(tokenizer, template, 6, [[*_ids("Z"), IM_END]], history_pool="c")
    msgs = [{"role": "user", "content": "一問目です"}, {"role": "assistant", "content": "答え一"},
            {"role": "user", "content": "二問目です"}, {"role": "assistant", "content": "答え二"},
            {"role": "user", "content": "三問目"}]
    out = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="c1", template_kwargs=NO_THINK)
    assert out.cache.path == "new" and len(out.p2t.segments) == 3
    cuts = tuple(s.end for s in out.p2t.segments)
    expect = _grid(0, len(out.prompt_ids), 6, cuts)
    assert out.p2t.prefill_chunks == expect
    assert [(s, n) for s, n in prefill_calls] == [(s, e - s) for s, e in expect]
    for seg in out.p2t.segments:  # 区切りは区間を跨がない
        assert all(seg.start <= s and e <= seg.end for s, e in expect if seg.start <= s < seg.end)


def test_history_pool_a_replay_chunks_each_past_prompt_interval(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                                prefill_calls: list[tuple[int, int]]) -> None:
    """方式 a: 過去 turn の prompt 区間（前の応答の終わりから）も先頭から区切る。応答は 1 token ずつの decode のまま。"""
    eng = _engine(tokenizer, template, 4, [[*_ids("Z"), IM_END]], history_pool="a")
    msgs = [{"role": "user", "content": "一問目です"}, {"role": "assistant", "content": "答え一"},
            {"role": "user", "content": "二問目"}]
    out = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="a1", template_kwargs=NO_THINK)
    bounds = eng._history_bounds(msgs, None, NO_THINK, out.prompt_ids, strict=True)
    assert len(bounds) == 1
    (end, resp_end), = bounds
    # E-H16b: 過去 turn の区間は自前会話の見出しの直後、最後の区間はこの turn の見出しの直後でも区切る。
    own = tuple(eng.tokenizer.encode(eng.template.render(msgs[:1], None, NO_THINK)))
    past = generation_boundary(eng.tokenizer, eng.template, msgs[:1], None, NO_THINK, own)
    last = generation_boundary(eng.tokenizer, eng.template, msgs, None, NO_THINK, tuple(out.prompt_ids))
    assert past is not None and last is not None
    expect = (*_grid(0, end, 4, (past,)), *_grid(resp_end, len(out.prompt_ids), 4, (last,)))
    assert out.p2t.prefill_chunks == expect
    assert [(s, n) for s, n in prefill_calls] == [(s, e - s) for s, e in expect]


GREEDY_KW = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence": 0.0, "frequency": 0.0, "repetition": 1.0}


@pytest.mark.parametrize("mode", ["optimistic", "check"])
def test_chunked_prefill_with_device_routing_matches_the_host_routing(tmp_path: Path, mode: str) -> None:
    """torch_device（CPU の代用）の device routing でも、区切った prefill（区切りごとに host の routing の規則）の後の
    decode・観測・LRU が host の routing の Engine と一致する（同じ区切り 5）。区切りの receipt も同じ。"""
    pytest.importorskip("torch")
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import toy_geometry

    _, sha = _write_distribution(tmp_path, toy_geometry())
    config = EngineConfig(speculative=None, prefill_chunk_tokens=5)

    def make(routing: str | None) -> Engine:
        backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_routing=routing)
        return Engine.from_distribution(tmp_path, manifest_sha256=sha, config=config, backend=backend)

    host, dev = make("host"), make(mode)  # E-H12d: 比べる相手は host の routing を明示（既定は構成で決まる）
    greedy = Sampling(**GREEDY_KW)
    msgs = [{"role": "user", "content": "hi"}]
    a = host.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="h")
    b = dev.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="d")
    assert a.generated == b.generated
    assert a.p2t.prefill_chunks == b.p2t.prefill_chunks == _grid(0, len(a.prompt_ids), 5)
    backend_reads = ("device_slot_reads", "host_staged_reads", "cpu_host_reads")
    da = {k: v for k, v in (a.p2t.dynamic or {}).items() if mode == "check" or k not in backend_reads}
    db = {k: v for k, v in (b.p2t.dynamic or {}).items() if mode == "check" or k not in backend_reads}
    assert da == db and da
    assert host.residency.snapshot() == dev.residency.snapshot()


def test_chunked_prefill_on_mlx_matches_the_cpu_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Metalの区切り・自然生成を比較し、共通router入力ではroutingとgreedyの余裕まで検査する。

    旧fixtureの既定system/xhigh（312 token）は第3出力がBF16同点付近だった。明示した41 tokenの入力を使う。
    自然生成の完全一致は残し、同じrouter入力を観測にも渡す比較を追加する（Route自体はコピーしない）。
    """
    mx = pytest.importorskip("mlx.core")
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("MLX の既定 device が Metal GPU でない")
    import numpy as np
    import torch

    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.reference.dynamic_block_route import block_route as reference_block
    from vtrino_engine.backends.reference.dynamic_route import dynamic_route as reference_route
    from vtrino_engine.engine import toy_geometry
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    sha = _write_distribution(tmp_path, toy_geometry())[1]
    cfg = EngineConfig(p2t_mode="dynamic", p2t_budget_slots=5500, speculative=None, prefill_chunk_tokens=5)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    tape: list[dict[str, Any]] = []

    def array(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().float().numpy().copy()
        return np.array(value.astype(mx.float32)) if isinstance(value, mx.array) else np.asarray(value)

    def install(engine: Engine, mode: str) -> tuple[list[np.ndarray], list[int]]:
        """実routing関数を包み、自然入力のoracle一致または共通入力の全選択一致を検査する。"""
        dynamic = engine.dynamic
        final_rows: list[np.ndarray] = []
        calls = [0]

        def wrapped(fn: Any, raw: Any, resident: tuple[int, ...], used: tuple[int, ...],
                    policy: DynamicPolicy, **kwargs: Any) -> Any:
            assert cfg.dynamic_policy == DynamicPolicy()
            assert policy == cfg.dynamic_policy.for_layer(calls[0] % 48)
            out = fn(raw, resident, used, policy, **kwargs)
            raw_array = array(raw)
            if mode == "record":
                tape.append({"raw": raw_array, "resident": resident, "used": used, "kwargs": kwargs, "out": out})
            else:
                if mode == "common":
                    event = tape[calls[0]]
                    assert resident == event["resident"] and used == event["used"] and kwargs == event["kwargs"]
                    assert np.array_equal(raw_array, event["raw"])
                    expected = event["out"]
                else:
                    oracle = reference_route if "phase" in kwargs else reference_block
                    expected = oracle(torch.from_numpy(raw_array.copy()), resident, used, policy, **kwargs)
                assert np.array_equal(array(out.ids), array(expected.ids))
                for field in ("loads", "kept", "used_out", "added", "forced", "hits", "misses", "refilled"):
                    assert getattr(out, field) == getattr(expected, field), (mode, calls[0], field)
                np.testing.assert_allclose(array(out.weights), array(expected.weights), rtol=1e-6, atol=1e-7)
            calls[0] += 1
            return out

        route, block = dynamic._route_fn, dynamic._block_route_fn
        monkeypatch.setattr(dynamic, "_route_fn", lambda *args, **kwargs: wrapped(route, *args, **kwargs))
        monkeypatch.setattr(dynamic, "_block_route_fn", lambda *args, **kwargs: wrapped(block, *args, **kwargs))
        linear = engine.backend.linear

        def observed_linear(x: Any, weights: Any, name: str) -> Any:
            value: Any = linear(x, weights, name)
            if mode == "common" and name.endswith(".mlp.gate.weight"):
                # 観測→D1と動的routingの双方が同じ入力を見る。numpy側の判定・読込みは本物を通す。
                value = mx.array(tape[calls[0]]["raw"]).astype(value.dtype)
            if name == "lm_head.weight":
                final_rows.append(array(value)[-1].copy())
            return value

        monkeypatch.setattr(engine.backend, "linear", observed_linear)
        return final_rows, calls

    rows, ref_calls = install(ref, "record")
    msgs = [{"role": "system", "content": "test"}, {"role": "user", "content": "hi"}]
    greedy = Sampling(**GREEDY_KW)

    def generate(engine: Engine, request: str) -> Any:
        assert engine.config.speculative is None and engine.draft_source is None
        return engine.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id=request, template_kwargs=NO_THINK)

    a = generate(ref, "ref")
    assert len(a.prompt_ids) == 41 and len(a.p2t.prefill_chunks) > 1
    for mode in ("natural", "common"):
        mlx_eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg, backend=MLXBackend())
        mlx_rows, calls = install(mlx_eng, mode)
        b = generate(mlx_eng, mode)
        assert a.generated == b.generated == (55642, 207905, 101555)
        assert a.p2t.prefill_chunks == b.p2t.prefill_chunks == _grid(0, len(a.prompt_ids), 5)
        assert calls[0] == ref_calls[0] == (len(a.p2t.prefill_chunks) + 2) * 48
        if mode == "common":
            assert len(mlx_rows) == len(rows)
            for cpu_row, mlx_row in zip(rows[-3:], mlx_rows[-3:], strict=True):
                top = np.sort(cpu_row)[-2:]
                gap = float(top[1] - top[0])
                error = float(np.max(np.abs(cpu_row - mlx_row)))
                assert gap > 2 * error, (gap, error)  # 順位反転が不可能な余裕を要求（同点の免除ではない）。

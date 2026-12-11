"""動的 cache の Engine 配線・checkpoint・観測を CPU の実経路で検査する。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_reference_loader import _write_distribution
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, GenerationResult
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

NO_THINK = {"enable_thinking": False}
TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"


def make_engine(byte_tokenizer: ChatTokenizer, **kwargs: Any) -> Engine:
    """既存の合成モデルと tokenizer を再利用する。投機は明示 off（既定の DFlash2 は toy 配布に drafter が無いため BLOCK）。"""
    kwargs.setdefault("speculative", None)
    return Engine.toy(tokenizer=byte_tokenizer, template=ChatTemplate(TEMPLATE.read_text()),
                      config=EngineConfig(p2t_budget_slots=480, **kwargs),
                      chooser=lambda step, _history: (65, 66, 248046)[min(step, 2)])


def generate(eng: Engine, msgs: list[dict[str, Any]], rid: str, **kwargs: Any) -> GenerationResult:
    """本物の生成経路を小さい応答で実行する。"""
    return eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id=rid, template_kwargs=NO_THINK, **kwargs)


def test_default_dynamic_and_fixed_opt_in(byte_tokenizer: ChatTokenizer) -> None:
    assert EngineConfig().p2t_mode == "dynamic"
    eng = make_engine(byte_tokenizer)
    assert isinstance(eng.residency, DynamicResident)
    out = generate(eng, [{"role": "user", "content": "q"}], "d1")
    doc = out.p2t.dynamic
    assert doc is not None
    assert doc["loaded_experts"] > 480 and doc["loaded_bytes"] > 0
    assert doc["evictions"] > 0 and 0 <= doc["hit_rate"] <= 1
    assert doc["tokens"] == len(out.prompt_ids) + 2
    assert len(doc["forwards"]) == 4  # prefill を見出し（B）で 2 forward に区切り（E-H16b）、decode は生成ぶん 2 回
    assert doc["loaded_experts"] == eng.residency.loads
    assert doc["loaded_bytes"] == eng.residency.load_bytes
    fixed = generate(make_engine(byte_tokenizer, p2t_mode="fixed"), [{"role": "user", "content": "q"}], "f1")
    assert fixed.p2t.dynamic is None
    with pytest.raises(BlockError, match="p2t_mode"):
        EngineConfig(p2t_mode="other")


@pytest.mark.parametrize("path", ["splice", "prompt-prefix"])
def test_turn_restores_exact_lru_checkpoint(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    eng = make_engine(byte_tokenizer)
    msgs = [{"role": "user", "content": "q"}]
    first = generate(eng, msgs, "c1")
    conv = eng._conversation
    assert conv is not None
    snap = conv.terminal if path == "splice" else conv.boundary
    assert (snap.dynamic is None) == (path == "splice")  # terminalはliveの印だけでLRUコピーを持たない
    restored: list[Any] = []
    original = eng.residency.restore

    def restore(value: Any) -> None:
        original(value)
        assert eng.residency.snapshot() == snap.dynamic == value
        restored.append(value)

    monkeypatch.setattr(eng.residency, "restore", restore)
    # boundaryは外部touch後も正本の並びを戻す。terminalはliveそのものなので外部touchは別テストでBLOCK。
    if path == "prompt-prefix":
        eng.residency.touch(eng.residency.order()[:3])
    msgs += [{"role": "assistant", "content": first.content if path == "splice" else "changed"},
             {"role": "user", "content": "next"}]
    before = eng.residency.loads
    out = generate(eng, msgs, "c2")
    assert out.cache.path == path and len(restored) == (0 if path == "splice" else 1)
    assert out.p2t.dynamic is not None
    assert out.p2t.dynamic["loaded_experts"] == eng.residency.loads - before
    assert out.p2t.p1s_source == ("segment" if path == "splice" else "full")


def test_executor_restore_blocks_on_lru_mismatch(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = make_engine(byte_tokenizer)
    generate(eng, [{"role": "user", "content": "q"}], "bad")
    conv = eng._conversation
    assert conv is not None
    snap = conv.executor.snapshot()  # 既存full APIのLRU readback回帰は維持（会話印と混同しない）
    eng.residency.touch(eng.residency.order()[:1])
    monkeypatch.setattr(eng.residency, "restore", lambda _snap: None)
    with pytest.raises(BlockError, match="dynamic.*snapshot"):
        conv.executor.restore(snap)


@pytest.mark.parametrize("method", ["a", "b", "c"])
def test_model_switch_full_input_and_history_checkpoints(byte_tokenizer: ChatTokenizer, method: str) -> None:
    eng = make_engine(byte_tokenizer)
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "other model"},
            {"role": "user", "content": "next"}]
    out = generate(eng, msgs, "switch", history_pool=method)
    assert out.cache.path == "new" and out.cache.reused_tokens == 0
    assert out.p2t.dynamic is not None
    if method != "a":
        assert not out.p2t.has and out.p2t.p1s_source == "full"
        assert out.p2t.p1s_input_tokens == len(out.prompt_ids)
    assert eng._conversation is not None
    ex = eng._conversation.executor
    snap = ex.snapshot()
    eng.residency.touch(eng.residency.order()[:1])
    ex.restore(snap)
    assert eng.residency.snapshot() == snap.dynamic


def test_engine_decode_matches_direct_routing_then_moe(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一の mask 前 logits・入力を独立 routing→参照 MoE に渡し、全層の decode 出力を比較する。

    decode は検証 block（B=1）の規則で routing する（P2T v2）ため、観測点は `route_block_layer` の戻り（BlockRoute）にする。
    独立の routing は同じ block 規則の正本 `block_route`（torch）で、同じ入力・同じ `used`・同じ常駐から作る。
    （旧版は即時 `route_layer` を観測していた。decode の規則を block に揃えたため、観測点を移した。）
    """
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.dynamic_block_route import block_route
    from vtrino_engine.backends.reference.ops import ReferenceBackend

    eng = make_engine(byte_tokenizer)
    direct = ReferenceBackend()
    original = eng.backend.routed_moe
    pending: dict[int, Any] = {}
    compared: list[int] = []
    observed = eng.dynamic.route_block_layer

    def route_block(layer: int, inputs: Any) -> Any:
        """block の 1 層を実行し、同じ入力から独立に作った routing を pending に保存する（比較用）。"""
        used = eng.dynamic._block.used
        resident = tuple(eng.residency.resident_ids(layer))
        out = observed(layer, inputs)
        indep = block_route(inputs, resident, used, eng.dynamic.policy.for_layer(layer), semantics="union", count_forced_in_used=True)
        pending[layer] = Route(indep.ids, indep.weights)
        return out

    def moe(x: Any, routed: Any, experts: Any, expert_map: Any) -> Any:
        got = original(x, routed, experts, expert_map)
        if pending:
            layer = next(iter(pending))
            want = direct.routed_moe(x, pending.pop(layer), eng._source_experts[layer], expert_map)
            assert torch.equal(got, want)
            compared.append(layer)
        return got

    monkeypatch.setattr(eng.dynamic, "route_block_layer", route_block)
    monkeypatch.setattr(eng.backend, "routed_moe", moe)
    generate(eng, [{"role": "user", "content": "q"}], "parity")
    assert compared == list(range(48)) * 2


def test_engine_decode_caps_rescue_and_lru(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    """gate のみを制御し、実 Engine の decode で token16・層2 と全廃棄救済を起こす。"""
    eng = make_engine(byte_tokenizer, dynamic_policy=DynamicPolicy(threshold=.005, token_cap=16))
    linear = eng.backend.linear
    state = {"decode": False}
    original = eng.dynamic.route_block_layer

    def route(layer: int, logits: Any) -> Any:
        """decode の block（B=1）の入力 logits を、gate の制御値に差し替えてから block の 1 層を実行する。"""
        if eng.dynamic.block_open:
            # top10 の末尾に hit を1つ残し、上限超過後の不要な救済を避ける。
            ids = eng.residency.resident_ids(layer)
            missing = [e for e in range(512) if e not in ids][:9]
            logits = torch.full_like(logits, -20)
            logits[:, missing] = torch.linspace(9, 8, 9, dtype=logits.dtype)
            if ids:
                logits[:, ids[0]] = 7
            if state["decode"]:
                logits.fill_(0)  # 閾値1・上限0では全廃棄→top1救済
                eng.dynamic.policy = DynamicPolicy(threshold=1.0, token_cap=0, layer_cap=0)
        return original(layer, logits)

    monkeypatch.setattr(eng.dynamic, "route_block_layer", route)
    def choose(step: int, _history: Any) -> int:
        state["decode"] = step >= 1
        return (65, 66, 248046)[min(step, 2)]
    eng.chooser = choose
    out = generate(eng, [{"role": "user", "content": "q"}], "limits")
    assert out.p2t.dynamic is not None
    dec = [f for f in out.p2t.dynamic["forwards"] if f["phase"] == "decode"]
    # 1 token の読込みのうち上限内（token_cap）は救済を除いて 16。救済（全廃棄の top-1）は上限外で 1 個ずつ（block 規則）。
    assert dec[0]["loaded_experts"] - dec[0]["forced_top1"] == 16
    assert max(dec[0]["per_layer_loads"]) <= 2
    assert dec[1]["forced_top1"] > 0 and dec[1]["loaded_experts"] > 0
    assert out.p2t.dynamic["evictions"] > 0
    del linear


def test_distribution_engine_runs_dynamic_turns_with_byte_residency(tmp_path: Path) -> None:
    """配布物（bytes の SourceDynamicResident）から作った engine で、動的 cache の 2 turn が実経路で動く。"""
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
    from vtrino_engine.routed.dynamic import SourceDynamicResident

    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=48 * 10 + 960)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(
        p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=8192, max_output_tokens=4, speculative=None))
    assert isinstance(eng.residency, SourceDynamicResident)
    eng.chooser = lambda step, _history: (65, 66, 248046)[min(step, 2)]  # 通常の turn は <|im_end|> で終わる（splice の前提）
    msgs = [{"role": "user", "content": "q"}]
    first = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="dist1", seed=1,
                         template_kwargs={"enable_thinking": False})
    doc = first.p2t.dynamic
    assert doc is not None and doc["loaded_experts"] > 0
    assert doc["loaded_bytes"] == doc["loaded_experts"] * eng.residency.expert_bytes
    assert doc["tokens"] == len(first.prompt_ids) + len(first.generated) - (1 if first.finish_reason == "length" else 0)  # 最後に生成して forward しない token のみ除く
    msgs = [*msgs, {"role": "assistant", "content": first.content}, {"role": "user", "content": "二"}]
    second = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="dist2", seed=1,
                          template_kwargs={"enable_thinking": False})
    assert second.cache.path == "splice" and second.p2t.matched_turn_id == "dist1"
    assert second.p2t.dynamic is not None and second.p2t.dynamic["hit_rate"] >= 0.0


def test_mlx_dynamic_blocks_before_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MLX の実行は行わず、backend が申告する名前でロード前の明示拒否を確認する。"""
    from vtrino_engine.backends.base import Capabilities
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    backend = ReferenceBackend()
    monkeypatch.setattr(backend, "capabilities", lambda: Capabilities("mlx", (), "bf16", 262144))
    from vtrino_engine.engine import _require_p2t_backend

    with pytest.raises(BlockError, match="dynamic.*MLX"):
        _require_p2t_backend(backend, EngineConfig(speculative=None))


def test_refill_is_the_default_selection_and_drop_is_explicit(byte_tokenizer: ChatTokenizer) -> None:
    """E-H11: Engine の既定は refill（メモリにある中から top-10）。drop は dynamic_policy の明示でだけ選べる。

    両方とも実 Engine の生成経路（prefill・decode の B=1 block）を通る。refill は top-10 の外から選び直した lane を数え、
    request の観測に方式を出す（drop は 0）。
    """
    msgs = [{"role": "user", "content": "q"}]
    refill = generate(make_engine(byte_tokenizer), msgs, "refill")
    drop = generate(make_engine(byte_tokenizer, dynamic_policy=DynamicPolicy(selection="drop")), msgs, "drop")
    assert refill.p2t.dynamic is not None and drop.p2t.dynamic is not None
    assert refill.p2t.dynamic["selection"] == "refill" and drop.p2t.dynamic["selection"] == "drop"
    assert refill.p2t.dynamic["refilled_lanes"] > 0 and drop.p2t.dynamic["refilled_lanes"] == 0
    assert all(f["refilled_lanes"] == 0 for f in drop.p2t.dynamic["forwards"])
    assert any(f["refilled_lanes"] > 0 for f in refill.p2t.dynamic["forwards"] if f["phase"] == "decode")


def test_overlap_mode_is_bit_identical_to_sync_and_records_the_window(byte_tokenizer: ChatTokenizer) -> None:
    """読込みと計算の重なりの口（overlap）は sync と bit 一致の出力を出し、重なりの余地（window）を観測に出す。

    CPU の代用では転送が同期なので async_copies は 0（重なりの実測ではないことを観測で残す）。
    """
    sync_eng = make_engine(byte_tokenizer)
    overlap_eng = make_engine(byte_tokenizer, dynamic_overlap="overlap")
    msgs = [{"role": "user", "content": "q"}]
    a = generate(sync_eng, msgs, "ov-s")
    b = generate(overlap_eng, msgs, "ov-o")
    assert a.generated == b.generated
    assert a.p2t.dynamic is not None and b.p2t.dynamic is not None
    assert a.p2t.dynamic["overlap"] == "sync" and a.p2t.dynamic["overlap_window_layers"] == 0
    assert b.p2t.dynamic["overlap"] == "overlap" and b.p2t.dynamic["overlap_window_layers"] > 0
    assert b.p2t.dynamic["async_copies"] == 0
    assert b.p2t.dynamic["loaded_experts"] == a.p2t.dynamic["loaded_experts"]


def test_overlap_mode_rejects_unknown_values() -> None:
    """重なりの方針は sync か overlap だけ。黙って既定へ戻さない。"""
    with pytest.raises(BlockError, match="dynamic_overlap"):
        EngineConfig(dynamic_overlap="async")

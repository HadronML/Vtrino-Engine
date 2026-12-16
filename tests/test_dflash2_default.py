"""E-F4: 既定の投機（DFlash2）の会話（KV 再利用）・容量・MLX の BLOCK・device 経路・観測の検査。CPU・toy のみ。

- KV 再利用の会話: 2 turn 目を KV 再利用（prompt 境界、経路 prompt-prefix）で投機した草案列・生成列が、
  同じ prompt を再利用なし（経路 new、prefill 1 回）で投機した場合と一致する（全常駐の条件）。
- 保持の窓（直近 window 行）に足りない場合は理由付き BLOCK。
- 容量: 予備の物理 slot と tap の窓を、実寸法（hidden 2560・window 2048・5,500 slot・block 8）で計上する。
- MLX: 投機（既定の auto を含む）は明示 BLOCK（E-G 以降）。エラー文に `--speculative off` を示す。
- device 経路: TorchDeviceBackend（cpu）で、投機ありの生成列が reference と一致する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.dflash2_dist_support import REVISION, write_distribution_with_drafter
from tests.test_speculative_drafter_wiring import LAYER_IDS, _drafter_parts, _Recorder
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.config import load_settings
from vtrino_engine.config.hardware import target_hardware
from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.speculative import SpeculativeConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
NO_THINK = {"enable_thinking": False}
TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
FULL = 48 * 512
ALL_KEYS = [(layer, e) for layer in range(48) for e in range(512)]


def _toy_engine(tok: ChatTokenizer, drafter: Any, *, block: int) -> Engine:
    """全常駐の toy Engine（投機あり）。drafter は DraftSource（turn の上限は十分に大きい）。"""
    cfg = EngineConfig(p2t_budget_slots=FULL, speculative=SpeculativeConfig(block=block), turn_store_max_records=8,
                       max_total_tokens=8192, max_output_tokens=64)
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(TEMPLATE.read_text()), config=cfg, draft_source=drafter)
    eng.residency.fill(ALL_KEYS)
    return eng


def _adapter() -> DFlashDraftSource:
    shape, weights, embed, lm_head = _drafter_parts()
    return DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)


def _turn2(first_content: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": "一問目"}, {"role": "assistant", "content": first_content},
            {"role": "user", "content": "二問目"}]


# ---- KV 再利用の会話（全常駐） ---------------------------------------------------------------


@pytest.mark.parametrize("block", [4, 8])
def test_kv_reuse_turn_drafts_and_tokens_match_a_turn_with_no_reuse(byte_tokenizer: ChatTokenizer, block: int) -> None:
    """2 turn 目を KV 再利用（prompt-prefix）で投機した草案列・生成列が、同じ prompt を再利用なしで投機した場合と一致する。"""
    reuse_draft = _Recorder(_adapter())
    reuse = _toy_engine(byte_tokenizer, reuse_draft, block=block)
    first = reuse.generate([{"role": "user", "content": "一問目"}], sampling=GREEDY, max_tokens=3, stop=(),
                           request_id="t1", template_kwargs=NO_THINK)
    reuse_draft.calls.clear()
    second = reuse.generate(_turn2(first.content), sampling=GREEDY, max_tokens=8, stop=(), request_id="t2",
                            template_kwargs=NO_THINK)
    assert second.cache.path == "prompt-prefix" and second.cache.reused_tokens > 0

    fresh_draft = _Recorder(_adapter())
    fresh = _toy_engine(byte_tokenizer, fresh_draft, block=block)
    no_reuse = fresh.generate(_turn2(first.content), sampling=GREEDY, max_tokens=8, stop=(), request_id="t2",
                              template_kwargs=NO_THINK)
    assert no_reuse.cache.path == "new" and no_reuse.cache.reused_tokens == 0
    assert second.prompt_ids == no_reuse.prompt_ids
    assert second.generated == no_reuse.generated
    assert reuse_draft.calls == fresh_draft.calls
    assert reuse_draft.calls, "the reused turn must draft at least once"


def test_kv_reuse_turn_blocks_when_the_retained_tap_window_is_short(byte_tokenizer: ChatTokenizer) -> None:
    """保持の窓（直近 window 行）が文脈に足りない復元は理由付き BLOCK（黙って古い行を補わない）。"""
    from vtrino_engine.backends.reference.draft_source import DraftTapState

    shape, weights, embed, lm_head = _drafter_parts()
    src = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)
    # 観測 10 行のうち末尾 1 行しか保持しない状態（window 3 の文脈には直近 window 行が要る）。復元は BLOCK（不足は補わない）。
    row = {layer: torch.zeros(shape.hidden) for layer in LAYER_IDS}
    with pytest.raises(BlockError, match="cannot restore"):
        src.restore(DraftTapState(observed=10, tail=(row,)))
    # 窓の行数が揃った状態なら復元できる（BLOCK にならない）。
    full = tuple(row for _ in range(shape.window))
    src.restore(DraftTapState(observed=10, tail=full))
    assert src.observed == 10


# ---- 容量（予備の物理 slot と tap の窓） --------------------------------------------------------


def test_capacity_counts_the_verify_reserve_and_tap_window_at_real_dimensions() -> None:
    """実寸法（hidden 2560・window 2048・5,500 slot・block 8）で、予備 slot 1,152 と tap の窓 50 MiB を計上する。"""
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    settings = load_settings(None, {"backend": "cuda", "speculative_block": 8, "drafter_window_rows": 2048})
    plan = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    items = {i.name: i for i in plan.items}
    reserve_slots = (DynamicPolicy().token_cap + 48) * 8
    assert reserve_slots == 1152
    assert items["verify_reserve"].bytes == reserve_slots * target_geometry().expert_nvfp4_bytes
    assert items["drafter_tap_window"].bytes == 2048 * 5 * 2560 * 2  # window × 5 層 × hidden × BF16


def test_capacity_over_the_limit_is_a_reasoned_block() -> None:
    """予備の slot と tap 窓を含めた容量が搭載量を超えたら、理由付き BLOCK（黙って縮めない）。

    搭載量は注入する（GPU 容量 1 GiB の synthetic）。投機なしも検証B1の予備を持つがtap窓は持たない。
    """
    from vtrino_engine.config.hardware import GiB, HardwareInfo
    from vtrino_engine.config.memory import require_fits

    tiny = HardwareInfo(gpu_total_bytes=1 * GiB, gpu_free_bytes=1 * GiB, host_ram_bytes=512 * GiB, nvme_free_bytes=0,
                        unified=False, device_name="synthetic-1GiB")
    with_spec = load_settings(None, {"backend": "cuda", "speculative_block": 8, "drafter_window_rows": 2048,
                                     "os_reserve_bytes": 0, "pool_resident_bytes": 0})
    plan = compute_plan(with_spec, target_geometry(), tiny)
    assert not plan.fits
    with pytest.raises(BlockError, match="BLOCK insufficient memory"):
        require_fits(plan)
    assert "verify_reserve" in {i.name for i in plan.items}
    no_spec = load_settings(None, {"backend": "cuda", "speculative_block": 0, "os_reserve_bytes": 0,
                                   "pool_resident_bytes": 0})
    no_spec_items = {i.name: i for i in compute_plan(no_spec, target_geometry(), tiny).items}
    assert no_spec_items["verify_reserve"].bytes == 144 * target_geometry().expert_nvfp4_bytes
    assert "drafter_tap_window" not in no_spec_items


# ---- MLX・未解決の既定 --------------------------------------------------------------------------


def test_speculation_on_mlx_without_verify_routing_is_a_block_that_names_the_off_switch() -> None:
    """MLX で投機は、検証 block の routing（dynamic_block_route_fn）を持つ backend だけ（E-G）。持たなければ明示 BLOCK（--speculative off を示す）。"""
    from dataclasses import replace

    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.engine import _require_p2t_backend

    class _MLXLike(ReferenceBackend):
        def capabilities(self) -> Any:  # type: ignore[override]
            return replace(super().capabilities(), device="mlx-metal")

        def dynamic_route_fn(self) -> Any:  # type: ignore[override]
            return lambda *a, **k: None

        def make_dynamic_store(self, *a: Any, **k: Any) -> Any:  # type: ignore[override]
            return None

    config = EngineConfig(p2t_budget_slots=480, speculative=SpeculativeConfig(block=4))
    with pytest.raises(BlockError, match="--speculative off"):
        _require_p2t_backend(_MLXLike(), config)
    # 明示の off は MLX でも経路の検査を通る（投機だけを止める。fixed の比較）。
    _require_p2t_backend(_MLXLike(), EngineConfig(p2t_budget_slots=480, speculative=None, p2t_mode="fixed"))


def test_unresolved_auto_speculation_cannot_build_an_engine(byte_tokenizer: ChatTokenizer) -> None:
    """既定の auto は配布の drafter で解決してから Engine を作る。解決せずに作ろうとしたら BLOCK（投機なしに落とさない）。"""
    with pytest.raises(BlockError, match="auto"):
        Engine.toy(tokenizer=byte_tokenizer, template=ChatTemplate(TEMPLATE.read_text()), config=EngineConfig(p2t_budget_slots=480))


# ---- 観測（x_vtrino.speculative） ----------------------------------------------------------------


def test_observation_reports_block_and_drafter_revision(tmp_path: Path) -> None:
    """配布の drafter で既定（auto）の投機をし、x_vtrino.speculative に block と drafter の revision を出す。"""
    from vtrino_engine.dist.io import file_pin

    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)
    sha = file_pin(tmp_path / "vtrino-manifest.json")["sha256"]
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_budget_slots=480))
    out = eng.generate([{"role": "user", "content": "q"}], sampling=GREEDY, max_tokens=2, stop=(), request_id="obs",
                       template_kwargs=NO_THINK)
    assert out.speculative is not None
    assert out.speculative["block"] == 4
    assert out.speculative["drafter_revision"] == REVISION


# ---- CUDA の device 経路（torch_device の CPU device） -----------------------------------------


def test_torch_device_speculative_tokens_match_the_reference(tmp_path: Path) -> None:
    """torch_device（CPU device）で投機ありの生成列が reference と一致する（全常駐の条件。CUDA 経路の CPU 代替検査）。"""
    pytest.importorskip("torch")
    from tests.conftest import ensure_native_moe_lib
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    ensure_native_moe_lib()

    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    sha = _sha_of_root(tmp_path)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_budget_slots=FULL))
    dev = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_budget_slots=FULL),
                                   backend=TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=16)))
    for eng in (ref, dev):
        eng.residency.fill(ALL_KEYS)
    messages = [{"role": "user", "content": "hi"}]
    a = ref.generate(messages, sampling=GREEDY, max_tokens=3, stop=(), request_id="dev-ref", template_kwargs=NO_THINK)
    b = dev.generate(messages, sampling=GREEDY, max_tokens=3, stop=(), request_id="dev-dev", template_kwargs=NO_THINK)
    assert a.speculative is not None and b.speculative is not None
    assert a.generated == b.generated
    assert len(a.generated) == 3


def _sha_of_root(root: Path) -> str:
    from vtrino_engine.dist.io import file_pin

    return file_pin(root / "vtrino-manifest.json")["sha256"]


def test_verify_reserve_lives_with_the_dynamic_cache_slots() -> None:
    """予備 slot は動的 cache と同じ物理 slot の集合（E-F2c）なので、置き場は prompt_pool と同じ。

    回帰（親のレビュー）: 予備を GPU に固定して計上し、cache を RAM に置く構成を過大に BLOCK していた。
    段c（E-H15-3b）で会話の予約を boundary 1 個分へ置換したため、12GB の 262K・投機 8 は容量 PASS（実測）。
    置き場の一致は fits と独立に検査し、容量の判定は実測の値（fits=True、require_fits が通る）で固定する。
    """
    settings = load_settings(None, {"backend": "cuda", "speculative_block": 8, "drafter_window_rows": 2048})
    plan = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    items = {i.name: i for i in plan.items}
    assert items["verify_reserve"].declared == items["prompt_pool"].declared == "cpu"
    assert plan.fits
    require_fits(plan)

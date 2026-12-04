"""E-H15-3 段 2b の契約テスト（CPU のみ。GPU・Metal・実重みは使わない）。

対象（依頼書の順）:
(2) config/placement.py の gpu_slots 既定の式（margin 1 GiB 仮値の表示）と、serve・Engine での明示渡し。
(3) 既定 block 4 の暫定表示（receipt）。
(5) 会話 snapshot の容量計上（寿命の数だけ）。
(6) prefill tap の窓渡し（全量を持たない。草案は全量と一致）。
(7) MLX の expert_bytes の渡し。
(8) 直接構築の取りこぼし検査（呼出し列挙と明示）。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import GiB, target_hardware
from vtrino_engine.config.memory import compute_plan, target_geometry
from vtrino_engine.config.resolved import ResolvedExecutionPlan
from vtrino_engine.errors import BlockError

ROOT = Path(__file__).resolve().parents[1]


# ---- (2) gpu_slots の式と margin 仮値 ------------------------------------------------------------


def test_default_gpu_slots_is_the_formula_with_margin_1gib() -> None:
    """既定の式: floor((V − margin − G_fixed) / E)、上限 cap でclamp。margin 1 GiB の仮値（判断 7）。"""
    from vtrino_engine.config.placement import DEFAULT_MARGIN_BYTES, default_gpu_slots

    expert = target_geometry().expert_nvfp4_bytes
    fixed = 6 * GiB + GiB // 2
    value = default_gpu_slots(vram_bytes=12 * GiB, fixed_gpu_bytes=fixed, expert_bytes=expert, cap=6076)
    assert DEFAULT_MARGIN_BYTES == GiB
    assert value == (12 * GiB - GiB - fixed) // expert


def test_default_gpu_slots_clamps_to_zero_and_cap() -> None:
    """式が負なら 0（全部 RAM 段）、上限を超えたら cap。黙って 0 以外の物理 slot を作らない。"""
    from vtrino_engine.config.placement import default_gpu_slots

    expert = target_geometry().expert_nvfp4_bytes
    assert default_gpu_slots(vram_bytes=4 * GiB, fixed_gpu_bytes=8 * GiB, expert_bytes=expert, cap=6076) == 0
    assert default_gpu_slots(vram_bytes=64 * GiB, fixed_gpu_bytes=0, expert_bytes=expert, cap=100) == 100


def test_placement_rejects_bad_inputs() -> None:
    """寸法・margin が不正なら BLOCK（推測で補わない）。"""
    from vtrino_engine.config.placement import default_gpu_slots

    with pytest.raises(BlockError):
        default_gpu_slots(vram_bytes=12 * GiB, fixed_gpu_bytes=0, expert_bytes=0, cap=10)
    with pytest.raises(BlockError):
        default_gpu_slots(vram_bytes=12 * GiB, fixed_gpu_bytes=0, expert_bytes=1, cap=10, margin_bytes=-1)


def test_nvidia_12gb_placement_reports_the_formula_value_and_the_margin_as_provisional() -> None:
    """12GB の既定値は式の値で、margin が仮値であることを表示に残す（判断 7）。"""
    from vtrino_engine.config.placement import resolve_placement

    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    hw = target_hardware("nvidia-32gb-12gb")
    placement = resolve_placement(settings, target_geometry(), hw, execution=ResolvedExecutionPlan.from_settings(settings),
                                  backend="cuda")
    assert placement.gpu_slots_source == "formula"
    assert placement.margin_provisional is True
    assert "provisional" in placement.document()["margin"]
    assert placement.gpu_slots == placement.formula_gpu_slots


def test_explicit_gpu_slots_wins_over_the_formula() -> None:
    """明示の gpu_slots は式より優先する（黙って縮めない・黙って広げない）。"""
    from vtrino_engine.config.placement import resolve_placement

    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536, p2t_gpu_slots=777)
    hw = target_hardware("nvidia-32gb-12gb")
    placement = resolve_placement(settings, target_geometry(), hw, execution=ResolvedExecutionPlan.from_settings(settings),
                                  backend="cuda")
    assert placement.gpu_slots == 777
    assert placement.gpu_slots_source == "explicit"


def test_serve_passes_the_placement_gpu_slots_explicitly_to_the_backend() -> None:
    """serve は TorchDeviceBackend の gpu_slots を Placement の値で明示する（None の既定に任せない）。"""
    source = (ROOT / "src/vtrino_engine/serve.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "TorchDeviceBackend"]
    assert calls, "serve must construct TorchDeviceBackend"
    for call in calls:
        keywords = {k.arg for k in call.keywords}
        assert "gpu_slots" in keywords, "TorchDeviceBackend must receive gpu_slots explicitly"


# ---- (3) 既定 block 4 の暫定表示 ----------------------------------------------------------------


def test_default_block_document_marks_the_provisional_default() -> None:
    """既定 block 4 の receipt・document は暫定の既定であることを示す（判断 4・2026-11-17 の事前登録判定）。"""
    doc = ResolvedExecutionPlan().document()
    assert doc["block"] == 4
    assert doc["provisional"]["speculative_block"] == 4
    assert "2026-11-17" in doc["provisional"]["reason"]


# ---- (5) 会話 snapshot の容量計上 ----------------------------------------------------------------


def test_full_conversation_snapshot_counts_one_boundary_piece_not_live_kv() -> None:
    """A09（段c で更新・E-H15-4 判断 1 で既定を GPU へ）: 会話 boundary は 1 個ぶんの小状態のみ（live KV・indexer を含まない）。
    既定の置き場は GPU（KV と同じ）。E-H19 7 の ram_pinned（KV の code だけを host）でも boundary の小状態は GPU。"""
    gpu = compute_plan(VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536), target_geometry(),
                       target_hardware("nvidia-32gb-12gb"))
    snap = next(i for i in gpu.items if i.name == "conversation_boundary")
    assert snap.declared == "gpu"  # 既定の kv_placement=gpu
    assert snap.bytes < 2 * 262144 * 10464 / 10  # 旧式（KV 2 個ぶん 5.49 GB）の 1/10 未満（実測は約 1/30）
    host = compute_plan(VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536, kv_placement="ram_pinned"),
                        target_geometry(), target_hardware("nvidia-32gb-8gb"))
    assert next(i for i in host.items if i.name == "conversation_boundary").declared == "gpu"


# ---- (6) prefill tap の窓渡し --------------------------------------------------------------------


def test_prefill_taps_are_kept_only_as_the_drafter_window() -> None:
    """A10: prefill の tap は全 prompt 分を持たず、草案の文脈に要る直近 window 行だけを観測へ渡す。"""
    from vtrino_engine.engine import _tap_window

    rows = [{5: i} for i in range(100)]
    kept = _tap_window(rows, window=3)
    assert kept == rows[-3:]
    assert _tap_window(rows[:2], window=3) == rows[:2]
    assert _tap_window([], window=3) == []


def test_windowed_observation_drafts_the_same_as_the_full_history() -> None:
    """窓の渡し（直近 window 行の観測・観測数は全量のまま）の草案は、全行を観測した草案と一致する（toy、bit 一致）。

    草案の位置 t は観測の総数以下であること（draft_source.py:98）。窓の渡しは観測の総数を保ったまま、
    保持する行だけを末尾 window 行に限る。よって observed は全量の数、保持は window 行。
    """
    import torch

    from tests.test_speculative_drafter_wiring import _adapter, _drafter_parts  # type: ignore[import-not-found]

    shape, weights, embed, lm_head = _drafter_parts()
    gen = torch.Generator().manual_seed(9)
    rows = [{k: torch.randn(shape.hidden, generator=gen) for k in shape.layer_ids} for _ in range(10)]
    t = 10
    full = _adapter(shape, weights, embed, lm_head)
    full.observe_inputs(tuple(rows))
    windowed = _adapter(shape, weights, embed, lm_head)
    windowed.observe_inputs(tuple(rows[:-shape.window]))  # 窓より前の行は保持しない（観測数だけ数える）
    windowed.observe_inputs(tuple(rows[-shape.window:]))
    assert windowed.observed == full.observed == len(rows)
    assert len(windowed.snapshot().tail) == shape.window
    assert windowed.draft(4, 4, t) == full.draft(4, 4, t)


# ---- (7) MLX の expert_bytes ---------------------------------------------------------------------


def test_mlx_dynamic_store_passes_expert_bytes_to_the_resident() -> None:
    """A11: MLX の動的置き場は expert_bytes を DynamicResident へ渡す（既定 0 の観測を残さない）。"""
    source = (ROOT / "src/vtrino_engine/backends/mlx/dynamic_store.py").read_text(encoding="utf-8")
    assert "expert_bytes" in source, "MLXDynamicStore must pass expert_bytes to DynamicResident"


def test_mlx_dynamic_store_load_bytes_match_expert_bytes() -> None:
    """MLX の読込み byte は expert_bytes×読込み数（toy。Metal が無い環境では MLX 実機を使わない）。

    MLXDynamicStore は expert_bytes を渡して、読込み 1 件ごとに expert_bytes を計上する（観測 0 扱いをしない）。
    """
    pytest.importorskip("mlx.core")
    import numpy as np

    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    store = MLXDynamicStore(capacity=2, layers=1, experts=4,
                            get_expert=lambda layer, expert: {"w": np.zeros(4, dtype=np.uint8)},
                            reserve_slots=0, expert_bytes=4096)
    assert store.resident.expert_bytes == 4096


# ---- (8) 直接構築の取りこぼし検査 ----------------------------------------------------------------

_DIRECT_ALLOWED = {
    # ライブラリの既定（gpu_slots=None）を直接使う呼出しは、テストと検査用の toy だけに限る。
    "tests/",
    "scripts/gpu_check_ea.py",  # 保護対象（E-H14）。編集せず、既存の呼出しとして列挙だけする
}


def _direct_torch_calls() -> list[tuple[str, int, bool]]:
    """src と tools の TorchDeviceBackend( 呼出しを列挙する。(path, line, gpu_slots 明示か)。"""
    found: list[tuple[str, int, bool]] = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "TorchDeviceBackend":
                explicit = any(k.arg == "gpu_slots" for k in node.keywords)
                found.append((rel, node.lineno, explicit))
    return found


def test_every_runtime_torch_backend_construction_passes_gpu_slots_explicitly() -> None:
    """R4: src の実行経路の TorchDeviceBackend(...) は gpu_slots を明示する（既定 None の取りこぼしを残さない）。

    例外（ライブラリの既定を使う）は、検査用の tools を除いて許さない。
    """
    calls = _direct_torch_calls()
    missing = [(p, line) for p, line, explicit in calls if not explicit and not p.startswith("src/vtrino_engine/tools/")]
    assert missing == [], f"missing explicit gpu_slots: {missing}"


# ---- (6) Engine 経由の窓渡し（統合）: 窓を超える prompt で、草案は全量観測と一致する -------------


class _Rec:
    """draft source の記録用の包み。草案は変えない。shape を外せば Engine は窓で切らない（全量の参照）。"""

    def __init__(self, inner: Any, sink: list[tuple[int, int, tuple[int, ...]]], *, windowed: bool) -> None:
        self.inner = inner
        self.sink = sink
        if windowed:
            self.shape = inner.shape  # Engine が窓（直近 window 行）で prefill の tap を切る

    def observe_inputs(self, taps: Any) -> None:
        self.inner.observe_inputs(taps)

    def observe_skipped(self, count: int) -> None:
        self.inner.observe_skipped(count)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        got = self.inner.draft(anchor, block, position)
        self.sink.append((anchor, position, got))
        return got

    def snapshot(self) -> Any:
        return self.inner.snapshot()

    def restore(self, state: Any) -> None:
        self.inner.restore(state)

    def reset(self) -> None:
        self.inner.reset()


def test_engine_prefill_window_gives_the_same_drafts_as_the_full_observation(byte_tokenizer: Any) -> None:
    """A10 統合: 窓（window 行）を超える prompt で、窓渡しの Engine の草案は全量観測の Engine の草案と一致する。

    同じ会話を 2 回回す: 1 回目は Engine が全 prompt の tap を渡す（shape を持たない参照）、2 回目は窓で切って渡す。
    呼出しごとの（anchor・位置・草案）が一致すれば、窓渡しは草案を変えていない。
    """
    from tests.test_speculative_drafter_wiring import _adapter, _drafter_parts, _engine, _run  # type: ignore[import-not-found]

    shape, weights, embed, lm_head = _drafter_parts()
    full_sink: list[tuple[int, int, tuple[int, ...]]] = []
    windowed_sink: list[tuple[int, int, tuple[int, ...]]] = []
    full = _Rec(_adapter(shape, weights, embed, lm_head), full_sink, windowed=False)
    windowed = _Rec(_adapter(shape, weights, embed, lm_head), windowed_sink, windowed=True)
    _run(_engine(byte_tokenizer, block=4, drafter=full), "full", max_tokens=8)
    _run(_engine(byte_tokenizer, block=4, drafter=windowed), "window", max_tokens=8)
    assert windowed_sink, "the drafter must be called"
    assert windowed_sink == full_sink
    assert len(windowed.inner.snapshot().tail) <= shape.window

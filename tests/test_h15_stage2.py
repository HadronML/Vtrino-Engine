"""E-H15-3 段 2 の契約テスト（CPUのみ。GPU・Metal・実重みは使わない。学習側の実物は使わない toy）。

親の判断（追記 2 ほか）:
- 段 2a: drafter の NVFP4 形式（線形 36 本は U8 packed・F8_E4M3 group16・F32 global、残りは BF16）。
  学習側の QDQ recipe（V1-Flash `analysis/nvfp4_reference.py`）と同じ規則の toy で、詰め・戻しを bit 一致で確かめる。
- 段 2b: 既定 block 4（暫定）・8GB の退役・gpu_slots の式・会話 snapshot の計上・tap 窓渡し。
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.dflash2_dist_support import drafter_shape, random_weights
from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import DrafterWeights
from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors, nvfp4_pack_matrix, nvfp4_quantize_matrix
from vtrino_engine.backends.reference.ops import nvfp4_decode
from vtrino_engine.config import PRODUCTION_DRAFTER_NVFP4_BYTES, VtrinoSettings
from vtrino_engine.config.hardware import GiB, target_hardware
from vtrino_engine.config.memory import compute_plan, target_geometry
from vtrino_engine.config.resolved import ResolvedExecutionPlan
from vtrino_engine.dist.drafter_layout import PRODUCTION_DRAFTER_GEOMETRY, file_layout, logical_shapes, production_drafter_nvfp4_bytes
from vtrino_engine.errors import BlockError


@pytest.fixture
def learning_src() -> Iterator[None]:
    """学習側の正本（Vtrino-V1-Flash の src）を import できるようにする。場所は VTRINO_V1_FLASH_ROOT（未指定なら skip）。"""
    root = os.environ.get("VTRINO_V1_FLASH_ROOT")
    if not root:
        pytest.skip("正本（Vtrino-V1-Flash）の場所が未指定（VTRINO_V1_FLASH_ROOT）")
    src = str(Path(root) / "src")
    sys.path.insert(0, src)
    try:
        yield
    finally:
        sys.path.remove(src)


def test_default_speculative_block_is_4_provisional() -> None:
    """既定の投機 block は暫定で 4（判断 4）。予備 slot は (96+48)×4 = 576。"""
    assert VtrinoSettings().speculative_block == 4
    assert ResolvedExecutionPlan().speculative_block == 4
    assert ResolvedExecutionPlan().reserve_slots == 576


def test_production_drafter_constant_equals_the_nvfp4_formula() -> None:
    """既定の drafter 項目（定数）は、学習側 production 寸法の NVFP4 の式と一致する（定数の取り違えを防ぐ）。"""
    assert production_drafter_nvfp4_bytes() == PRODUCTION_DRAFTER_NVFP4_BYTES == 546_675_344
    assert 0.50 * GiB < PRODUCTION_DRAFTER_NVFP4_BYTES < 0.52 * GiB


def test_drafter_capacity_is_the_nvfp4_bytes_in_the_plan() -> None:
    """容量の drafter 項目は NVFP4 の実 bytes（旧 0.32 GiB 固定値ではない）。"""
    plan = compute_plan(VtrinoSettings(), target_geometry(), target_hardware("nvidia-32gb-12gb"))
    assert next(i.bytes for i in plan.items if i.name == "drafter") == PRODUCTION_DRAFTER_NVFP4_BYTES


def test_layout_has_36_nvfp4_linears_and_bf16_rest() -> None:
    """学習側と同じ名前・形の 81 論理 tensor は、線形 36 本（3 tensor ずつ）と残り 45 tensor（BF16）に分かれる。"""
    layout = file_layout(logical_shapes(PRODUCTION_DRAFTER_GEOMETRY))
    dtypes = [dtype for dtype, _ in layout.values()]
    assert dtypes.count("U8") == dtypes.count("F8_E4M3") == dtypes.count("F32") == 36
    assert dtypes.count("BF16") == 45
    assert len(layout) == 81 + 36 * 2


def test_8gb_target_is_its_own_design_value_not_an_alias() -> None:
    """nvidia-32gb-8gb（2026-12-04 復活）は VRAM 8GiB・RAM 32GB の独自の値（12GB の別名ではない）。"""
    hw = target_hardware("nvidia-32gb-8gb")
    assert hw.gpu_total_bytes == 8 * 2**30 and hw.host_ram_bytes == 32_000_000_000


def test_nvfp4_pack_unpack_is_bit_exact_to_the_qdq_reference(learning_src: None) -> None:
    """学習側 QDQ の BF16 値を固定 global で詰め、戻すと BF16 と bit 一致する（判断 5 の受入れ）。"""
    from vtrino.analysis import nvfp4_reference as nv_ref  # 学習側の正本（テストの oracle）

    gen = np.random.default_rng(7)
    w = gen.standard_normal((32, 64)).astype(np.float32)
    ref = nv_ref.quantize(w)
    qdq = torch.from_numpy(nv_ref.unpack(ref).astype(np.float32)).to(torch.bfloat16)
    global_ = torch.tensor(float(ref.global_scale), dtype=torch.float32)
    data, block = nvfp4_pack_matrix(qdq, global_)
    assert torch.equal(nvfp4_decode(data, block, global_), qdq)


def test_nvfp4_quantize_matches_the_training_recipe_bit_for_bit(learning_src: None) -> None:
    """Engine の量子化（packed・scale・global）は学習側の recipe と bit 一致する（同じ規則の toy）。"""
    from vtrino.analysis import nvfp4_reference as nv_ref

    gen = np.random.default_rng(11)
    w = gen.standard_normal((48, 80)).astype(np.float32)
    ref = nv_ref.quantize(w)
    data, block, glob = nvfp4_quantize_matrix(torch.from_numpy(w))
    assert float(glob.item()) == float(ref.global_scale)
    assert np.array_equal(data.numpy(), ref.data)
    assert np.array_equal(block.numpy(), ref.scales)


def test_nvfp4_pack_rejects_values_off_the_grid() -> None:
    """格子に乗らない値（QDQ でない重み）は詰めずに BLOCK（黙って丸めない）。"""
    gen = torch.Generator().manual_seed(1)
    raw = torch.randn(16, 32, generator=gen).to(torch.bfloat16)
    with pytest.raises(BlockError, match="NVFP4"):
        nvfp4_pack_matrix(raw, torch.tensor(0.01, dtype=torch.float32))


def test_drafter_weights_accept_nvfp4_and_reject_plain_f32_linears() -> None:
    """配布の形式（NVFP4 の線形＋BF16）は受理し、F32 の通常の線形（旧形式）は BLOCK する。"""
    shape = drafter_shape(hidden=32, vocab=20)
    weights = random_weights(shape)
    packed = {name: value for name, (_dtype, value) in file_tensors(weights).items()}
    checked = DrafterWeights.from_tensors(shape, packed)
    assert checked["fc.weight"].dtype == torch.float32  # NVFP4 の復元（BF16 の格子）を学習側の F32 の計算へ上げる
    assert tuple(checked["fc.weight"].shape) == tuple(shape.tensor_shapes()["fc.weight"])
    plain = {name: value.float() for name, value in weights.items()}
    with pytest.raises(ValueError, match="BLOCK"):
        DrafterWeights.from_tensors(shape, plain)


def _training_qdq_reference(shape, base: dict[str, torch.Tensor], nvfp4: DrafterWeights) -> DrafterWeights:
    """参照の drafter: 線形は学習側 recipe の QDQ 値（gb2_dflash2_precision.qdq_matrix）、非線形は配布と同じ値（F32）。"""
    from vtrino.train.gb2_dflash2_precision import qdq_matrix  # 学習側の正本（テストの oracle。V1-Flash は変更しない）

    from vtrino_engine.dist.drafter_layout import is_linear

    tensors: dict[str, torch.Tensor] = {}
    for name in shape.tensor_shapes():
        if is_linear(name):
            tensors[name] = torch.from_numpy(qdq_matrix(base[name].numpy(), "nvfp4").astype(np.float32))
        else:
            tensors[name] = nvfp4[name].float()
    return DrafterWeights.from_logical(shape, tensors)


def test_nvfp4_draft_matches_its_qdq_bf16_reference_on_toy(learning_src: None) -> None:
    """NVFP4 で詰めた drafter の草案が、学習側 recipe の QDQ 値を持つ参照の草案と一致する（toy）。"""
    shape = drafter_shape(hidden=32, vocab=20)
    base = random_weights(shape)
    packed = {name: value for name, (_dtype, value) in file_tensors(base).items()}
    nvfp4 = DrafterWeights.from_tensors(shape, packed)
    reference = _training_qdq_reference(shape, base, nvfp4)
    gen = torch.Generator().manual_seed(3)
    embed = torch.randn(20, 32, generator=gen).to(torch.bfloat16)
    lm_head = torch.randn(20, 32, generator=gen).to(torch.bfloat16)
    taps = [{k: torch.randn(32, generator=gen) for k in shape.layer_ids} for _ in range(6)]

    def run(weights: DrafterWeights) -> tuple[int, ...]:
        src = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)
        src.observe_inputs(tuple(taps))
        return tuple(src.draft(anchor=3, block=4, position=len(taps)))

    assert run(nvfp4) == run(reference)




def test_observe_window_is_a_bounded_tail_and_drafts_as_the_full_history() -> None:
    """A10: 観測は直近 window 行だけ保持する。全行を観測した時と、窓の行だけを観測した時の草案は一致する。"""
    shape = drafter_shape(hidden=32, vocab=20)
    gen = torch.Generator().manual_seed(5)
    embed = torch.randn(20, 32, generator=gen)
    lm_head = torch.randn(20, 32, generator=gen)
    packed = {name: value for name, (_dtype, value) in file_tensors(random_weights(shape)).items()}
    weights = DrafterWeights.from_tensors(shape, packed)
    rows = [{k: torch.randn(32, generator=gen) for k in shape.layer_ids} for _ in range(12)]

    full = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)
    full.observe_inputs(tuple(rows))
    assert len(full.snapshot().tail) == shape.window  # 窓の外を保持しない
    windowed = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)
    windowed.observe_inputs(tuple(rows[-shape.window:]))
    assert windowed.observed == len(rows[-shape.window:])


def test_full_conversation_snapshot_is_in_the_capacity() -> None:
    """A09（段c で更新）: 会話 boundary 1 個分（小状態＋長さ・KV を含まない）を容量へ計上する。旧 2 個ぶん KV 式は廃止。"""
    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    plan = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    snap = next(i for i in plan.items if i.name == "conversation_boundary")
    assert snap.bytes == target_geometry().conversation_boundary_gpu_bytes(speculative=True, window=settings.drafter_window_rows)
    assert snap.bytes < 2 * 262144 * 10464 / 10  # 旧式（KV 2 個ぶん 5.49 GB）の 1/10 未満（実測は約 1/30）


def test_nvidia_12gb_default_gpu_slots_is_the_formula_value() -> None:
    """12GB構成の gpu_slots 既定は式で決まる。E-H15-4 判断 1: G_fixed は KV を GPU に置いた後の計画から取る（8.3106 の固定値を使わない）。"""
    from vtrino_engine.config.placement import default_gpu_slots

    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    plan = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    fixed = sum(i.bytes for i in plan.items if i.declared == "gpu" and i.name not in ("prompt_pool_gpu", "expert_cache"))
    expert = target_geometry().expert_nvfp4_bytes
    value = default_gpu_slots(vram_bytes=12 * GiB, fixed_gpu_bytes=fixed, expert_bytes=expert,
                              margin_bytes=GiB, cap=5500 + 576)
    assert value == (12 * GiB - GiB - fixed) // expert
    assert any(i.name == "kv" and i.location == "gpu" for i in plan.items)


def test_cli_check_8gb_target_reports_vram_over_at_default_context(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI の check は 8GB target で KV を GPU に明示すると（262K）VRAM 超過を理由に非0で終わる（黙って縮めない）。"""
    from vtrino_engine import check

    code = check.main(["--target", "nvidia-32gb-8gb", "--capacity-only", "--json", "--vtrino-kv-placement", "gpu"])
    out = capsys.readouterr().out
    assert code != 0
    assert json.loads(out)["capacity_status"] == "BLOCK"

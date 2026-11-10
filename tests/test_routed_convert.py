"""routed の 1 expert 単位の Marlin 変換（部品B3）の検査（CPU・torch・偽の repack op）。

検査する規則:
- factor は scale だけから作る（w13 は gate/up、w2 は down。vLLM の `permute_scales` が weight ごとに呼ばれるため）。
- expert 単位の変換は、層の一括変換と全 tensor が byte 一致する（分割の正しさ）。
- 並べ直しは expert 番号の順。欠落・重複は BLOCK する。
- kernel 形式 1 expert の byte 数は、実寸法（hidden 2560・mid 640）で配布形式 F の値から計算した期待と一致する。
実 repack op（CUDA）との bit 一致は GPU 検証（B2 §7-9 の追加項目）で行う。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.cuda.routed_convert import (
    KERNEL_EXPERT_BYTES,
    LayerFactors,
    _combined_factor,
    convert_expert,
    convert_layer,
    layer_factors,
    stack_layer,
)
from vtrino_engine.errors import BlockError

HIDDEN = 128
MID = 64


def _expert(seed: int, hidden: int = HIDDEN, mid: int = MID) -> dict[str, torch.Tensor]:
    """1 expert の入力（配布形式 F の論理形）。重みは uint8 の packed fp4、scale は fp8 の正の値。"""
    gen = torch.Generator().manual_seed(seed)
    half = hidden // 2
    return {
        "gate_weight": torch.randint(0, 255, (mid, half), generator=gen, dtype=torch.uint8),
        "up_weight": torch.randint(0, 255, (mid, half), generator=gen, dtype=torch.uint8),
        "down_weight": torch.randint(0, 255, (hidden, mid // 2), generator=gen, dtype=torch.uint8),
        "gate_scale": (torch.rand((mid, hidden // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "up_scale": (torch.rand((mid, hidden // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "down_scale": (torch.rand((hidden, mid // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "gate_scale_2": torch.tensor([0.5], dtype=torch.float32),
        "up_scale_2": torch.tensor([0.75], dtype=torch.float32),
        "down_scale_2": torch.tensor([0.25], dtype=torch.float32),
    }


class FakeRepack:
    """gptq_marlin_repack の偽物。入力 byte を決定的に並べ替え、呼出し（名前と形）を記録する。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[int, ...]]] = []

    def __call__(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        self.calls.append((name, tuple(weight.shape)))
        flat = weight.reshape(-1)
        return torch.roll(flat, 1).reshape(weight.shape).contiguous()


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert set(a) == set(b)
    for name, value in a.items():
        assert value.dtype == b[name].dtype, name
        assert value.shape == b[name].shape, name
        assert value.contiguous().view(torch.uint8).equal(b[name].contiguous().view(torch.uint8)), name


def test_layer_factors_use_scales_only() -> None:
    """factor は scale tensor だけから決まる（重みを変えても factor は変わらない）。"""
    experts = [_expert(seed) for seed in range(3)]
    changed = [{**e, "gate_weight": torch.zeros_like(e["gate_weight"])} for e in experts]
    assert layer_factors(experts) == layer_factors(changed)


def test_factor_is_power_of_two_and_w13_w2_are_separate() -> None:
    """factor は 2 冪。w13 と w2 は別々の max から作る（down の scale を変えても w13 は変わらない）。"""
    experts = [_expert(seed) for seed in range(3)]
    base = layer_factors(experts)
    for value in (base.w13, base.w2):
        assert value >= 1.0
        assert float(value).is_integer() and (int(value) & (int(value) - 1)) == 0
    small_down = [{**e, "down_scale": torch.full_like(e["down_scale"], 0.01)} for e in experts]
    changed = layer_factors(small_down)
    assert changed.w2 > base.w2
    assert changed.w13 == base.w13


def test_combined_factor_matches_vllm_formula() -> None:
    """vLLM の `_nvfp4_compute_scale_factor`（max×2^7 が 448×2^7 未満のとき 2^floor(log2(448×2^7/max))）。"""
    scales = torch.tensor([1.5, 0.5], dtype=torch.float32).to(torch.bfloat16)
    # max=1.5 → ×2^7=192 → 448*128/192=298.67 → log2≈8.22 → floor 8 → 256
    assert _combined_factor(scales) == 256.0
    assert _combined_factor(torch.tensor([0.0, 0.0]).to(torch.bfloat16)) == 1.0


def test_per_expert_conversion_equals_whole_layer_conversion() -> None:
    """1 expert を単独で変換した結果は、層全体の一括変換の同じ expert と全 tensor が byte 一致する。"""
    experts = [_expert(seed) for seed in range(5)]
    whole = convert_layer(experts, repack=FakeRepack())
    factors = layer_factors(experts)
    for index, expert in enumerate(experts):
        alone = convert_expert(expert, factors=factors, repack=FakeRepack(), expert_index=index)
        _same(alone.tensors, {k: v[index] for k, v in whole.tensors.items()})


def test_stack_of_reversed_units_equals_whole_layer() -> None:
    """expert 単位の変換を逆順に作っても、番号順に並べ直せば一括変換と全 tensor が byte 一致する。"""
    experts = [_expert(seed) for seed in range(4)]
    whole = convert_layer(experts, repack=FakeRepack())
    factors = layer_factors(experts)
    units = [convert_expert(e, factors=factors, repack=FakeRepack(), expert_index=i) for i, e in reversed(list(enumerate(experts)))]
    rebuilt = stack_layer(units)
    assert rebuilt.experts == (0, 1, 2, 3)
    _same(rebuilt.tensors, whole.tensors)


def test_stack_rejects_gap_and_duplicate() -> None:
    """expert 番号が 0.. の連続でなければ BLOCK（欠落・重複の取り違えを止める）。"""
    experts = [_expert(seed) for seed in range(3)]
    factors = layer_factors(experts)
    units = [convert_expert(e, factors=factors, repack=FakeRepack(), expert_index=i) for i, e in enumerate(experts)]
    with pytest.raises(BlockError):
        stack_layer([units[0], units[0]])
    with pytest.raises(BlockError):
        stack_layer([units[0], units[2]])
    with pytest.raises(BlockError):
        stack_layer([])


def test_convert_expert_calls_repack_twice_with_expected_shapes() -> None:
    """1 expert につき repack は w13（gate+up を縦に積んだ形）と w2（down）の2回。"""
    repack = FakeRepack()
    convert_expert(_expert(0), factors=LayerFactors(w13=1.0, w2=1.0), repack=repack)
    assert [name for name, _ in repack.calls] == ["w13", "w2"]
    assert repack.calls[0][1] == (2 * MID, HIDDEN // 2)
    assert repack.calls[1][1] == (HIDDEN, MID // 2)


def test_output_tensor_names_and_dtypes() -> None:
    """出力は6 tensor（w13/w2 の weight・scale・global）。scale は fp8、global は fp32 の1要素。"""
    out = convert_expert(_expert(0), factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack()).tensors
    assert set(out) == {"w13_weight", "w13_scale", "w13_scale_2", "w2_weight", "w2_scale", "w2_scale_2"}
    assert out["w13_scale"].dtype == torch.float8_e4m3fn
    assert out["w2_scale"].dtype == torch.float8_e4m3fn
    assert out["w13_scale_2"].dtype == torch.float32 and out["w13_scale_2"].shape == (1,)


def test_w2_scale_uses_w2_factor_not_w13() -> None:
    """w2 の scale は w2 の factor で変換される（w13 の factor と取り違えない。mutation で検出する）。"""
    expert = _expert(3)
    one = convert_expert(expert, factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack()).tensors
    w2_only = convert_expert(expert, factors=LayerFactors(w13=1.0, w2=4.0), repack=FakeRepack()).tensors
    w13_only = convert_expert(expert, factors=LayerFactors(w13=4.0, w2=1.0), repack=FakeRepack()).tensors
    assert not torch.equal(one["w2_scale"].view(torch.uint8), w2_only["w2_scale"].view(torch.uint8))
    assert torch.equal(one["w2_scale"].view(torch.uint8), w13_only["w2_scale"].view(torch.uint8))
    assert torch.equal(one["w13_scale"].view(torch.uint8), w2_only["w13_scale"].view(torch.uint8))


def test_global_scale_is_divided_by_layer_factor() -> None:
    """global scale は layer の factor で割る（vLLM の `g_scales / combined_scale_factor`）。"""
    expert = _expert(0)
    base = convert_expert(expert, factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack()).tensors
    scaled = convert_expert(expert, factors=LayerFactors(w13=4.0, w2=8.0), repack=FakeRepack()).tensors
    assert float(scaled["w13_scale_2"][0]) == pytest.approx(float(base["w13_scale_2"][0]) / 4.0)
    assert float(scaled["w2_scale_2"][0]) == pytest.approx(float(base["w2_scale_2"][0]) / 8.0)


def test_real_dimensions_byte_count_matches_formula() -> None:
    """実寸法（hidden 2560・mid 640）で kernel 形式 1 expert の byte を計算し、期待値と一致させる。

    配布形式 F の 1 expert は 2,764,812 B（weight 2,457,600 + scale 307,200 + global 3×4）。
    kernel 形式は global を w13 と w2 の2個にするため 4 B 減る（2,764,808）。
    """
    expert = _expert(1, hidden=2560, mid=640)
    result = convert_expert(expert, factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack())
    result.check_bytes(KERNEL_EXPERT_BYTES)
    assert KERNEL_EXPERT_BYTES == 2_764_812 - 4


def test_bad_input_shape_blocks() -> None:
    """入力の形が期待と違えば BLOCK（黙って切り詰めない）。"""
    bad = _expert(0)
    bad["gate_weight"] = bad["gate_weight"][:, :-1]
    with pytest.raises(BlockError):
        convert_expert(bad, factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack())


def test_missing_tensor_blocks() -> None:
    """tensor 集合が期待と違えば BLOCK。"""
    bad = _expert(0)
    del bad["up_scale"]
    with pytest.raises(BlockError):
        convert_expert(bad, factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack())


def test_nonpower_factor_blocks() -> None:
    """factor は正の 2 冪でなければ BLOCK（global scale の割算を壊さないため）。"""
    for value in (0.0, 3.0, -2.0):
        with pytest.raises(BlockError):
            convert_expert(_expert(0), factors=LayerFactors(w13=value, w2=1.0), repack=FakeRepack())


def test_check_bytes_detects_mismatch() -> None:
    """byte 数が期待と違えば BLOCK。"""
    result = convert_expert(_expert(0), factors=LayerFactors(w13=1.0, w2=1.0), repack=FakeRepack())
    with pytest.raises(BlockError):
        result.check_bytes(result.nbytes + 1)


def test_empty_layer_blocks() -> None:
    """expert が0件の層は factor も変換もできない。"""
    with pytest.raises(BlockError):
        layer_factors([])
    with pytest.raises(BlockError):
        convert_layer([], repack=FakeRepack())

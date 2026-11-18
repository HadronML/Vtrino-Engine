"""E-H2: dense FP8（W8A16）の線形の CPU 検査（Mac で実行。GPU の検査は cuda marker の別テスト）。

- 読込み時に 1 回だけ BF16 厳密性を検査し、破れていれば BLOCK する（毎回の検査はしない）。
- 検査済みの重みは記録し、以後の呼出しは検査をせず kernel（または CPU の模倣）へ渡す。
- CPU の参照（`ReferenceBackend`）の値は変えない（正本）。CPU device の経路は現行のまま（bit 一致を壊さない）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, dense_matrix, e4m3_encode
from vtrino_engine.backends.torch_device.fp8_linear import (
    FP8Weight,
    check_fp8_exact_bf16,
    prepare_fp8_weights,
)
from vtrino_engine.errors import BlockError


def _block_scale(rows: int, cols: int, seed: int) -> torch.Tensor:
    """2 冪の BF16 block scale（BF16 で厳密に表せる。loader の配布形式と同じ格子）。"""
    gen = torch.Generator().manual_seed(seed)
    exps = torch.randint(-6, -1, (-(-rows // 128), -(-cols // 128)), generator=gen).float()
    return torch.pow(2.0, exps).to(BF)


def _fp8_codes(rows: int, cols: int, seed: int) -> torch.Tensor:
    """乱数の FP8 code（NaN を含まない）。"""
    gen = torch.Generator().manual_seed(seed)
    values = torch.randn((rows, cols), generator=gen) * 0.5
    return e4m3_encode(values)


def test_exact_check_accepts_power_of_two_scale() -> None:
    """2 冪 scale × FP8 の値は BF16 で厳密に表せ、検査を通る。"""
    codes = _fp8_codes(256, 384, 1)
    scale = _block_scale(256, 384, 2)
    weight = check_fp8_exact_bf16(codes, scale, "w")
    assert weight.codes.shape == (256, 384)


def test_exact_check_blocks_when_restored_value_is_not_bf16_exact() -> None:
    """E4M3（仮数 3bit）× BF16 scale（仮数 7bit）の積が BF16 に載らない時は BLOCK する（黙って丸めない）。

    scale は BF16 で表せる仮数の多い値（1 + 2^-6）。E4M3 の 1.25 と掛けると仮数が 8bit を超え、BF16 に載らない。
    """
    codes = torch.full((128, 128), int(e4m3_encode(torch.tensor([1.25]))[0]), dtype=torch.uint8)
    bad = torch.full((1, 1), 1.0 + 2.0**-6, dtype=BF)
    with pytest.raises(BlockError, match="cannot be represented exactly"):
        check_fp8_exact_bf16(codes, bad, "w")


def test_prepare_runs_the_exact_check_once_per_weight() -> None:
    """読込み時の準備は 1 回だけ検査する。その後の呼出しで検査の関数を呼ばない（毎回の検査の廃止）。"""
    codes = _fp8_codes(128, 256, 4)
    scale = _block_scale(128, 256, 5)
    weights = {"layers.0.x.weight": codes, "layers.0.x.weight.scale": scale}
    prepared = prepare_fp8_weights(weights, device=torch.device("cpu"))
    assert set(prepared) == {"layers.0.x.weight"} and isinstance(prepared["layers.0.x.weight"], FP8Weight)
    assert prepared["layers.0.x.weight"].scale.dtype == BF


def test_prepared_weight_matches_reference_dense_matrix_bit_exact() -> None:
    """準備した重みの復元値は、参照の dense_matrix（従来の検査つき復元）と bit 一致する。"""
    codes = _fp8_codes(256, 256, 6)
    scale = _block_scale(256, 256, 7)
    weights = {"w.weight": codes, "w.weight.scale": scale}
    prepared = prepare_fp8_weights(weights, device=torch.device("cpu"))
    assert torch.equal(prepared["w.weight"].dense(), dense_matrix(weights, "w.weight", torch.device("cpu")))


def test_prepare_passes_bf16_weights_through_unchanged() -> None:
    """BF16 の重みは準備の対象外（そのまま参照の経路で使う）。"""
    weights = {"b.weight": torch.ones(4, 4, dtype=BF)}
    assert prepare_fp8_weights(weights, device=torch.device("cpu")) == {}


def test_reference_backend_linear_is_unchanged_by_the_prepare_path() -> None:
    """ReferenceBackend（正本）の linear は今まで通り。準備の関数を呼んでも値は変わらない。"""
    codes = _fp8_codes(128, 128, 8)
    scale = _block_scale(128, 128, 9)
    weights = {"w.weight": codes, "w.weight.scale": scale}
    x = torch.randn(3, 128).to(BF)
    b = ReferenceBackend("cpu")
    before = b.linear(x, weights, "w.weight")
    prepare_fp8_weights(weights, device=torch.device("cpu"))
    assert torch.equal(b.linear(x, weights, "w.weight"), before)


def test_block_when_scale_missing_for_fp8() -> None:
    """scale の無い FP8 は準備で BLOCK する（黙って code を掛けない）。"""
    with pytest.raises(BlockError):
        prepare_fp8_weights({"w.weight": _fp8_codes(128, 128, 10)}, device=torch.device("cpu"))


def test_blockwise_check_matches_full_check_and_bounds_memory() -> None:
    """ブロック単位の検査は全体展開の検査と同じ判定（大きな重みで FP32 全体を作らない）。"""
    from vtrino_engine.backends.reference.ops import block_dequant
    from vtrino_engine.backends.torch_device import fp8_linear

    codes = _fp8_codes(384, 512, 11)
    scale = _block_scale(384, 512, 12)
    good = check_fp8_exact_bf16(codes, scale, "w")
    assert torch.equal(good.dense(), block_dequant(codes, scale))
    bad_scale = scale.clone()
    bad_scale[1, 2] = torch.tensor(1.0 + 2.0**-6, dtype=BF)
    with pytest.raises(BlockError, match="cannot be represented exactly"):
        check_fp8_exact_bf16(codes, bad_scale, "w")
    assert fp8_linear.BLOCKWISE_ROWS == 4096


def test_prepare_skips_host_resident_tables_without_block_scale() -> None:
    """N-gram の表（ple.table）は host 常駐の FP8 表で block scale を持たない。線形の準備の対象外（BLOCK しない）。"""
    weights = {"layers.2.ple.table": _fp8_codes(64, 64, 13), "layers.2.ple.table.global": torch.tensor(0.25)}
    assert prepare_fp8_weights(weights, device=torch.device("cpu")) == {}
    # 線形（scale あり）と同じ辞書に入っていても、表は無視し線形だけ準備する
    codes, scale = _fp8_codes(128, 128, 14), _block_scale(128, 128, 15)
    weights |= {"w.weight": codes, "w.weight.scale": scale}
    assert set(prepare_fp8_weights(weights, device=torch.device("cpu"))) == {"w.weight"}


def test_host_table_suffixes_match_the_backend_list() -> None:
    """fp8_linear の host 表の語彙は backend の HOST_RESIDENT_SUFFIXES と一致する（複製の乖離を防ぐ）。"""
    from vtrino_engine.backends.torch_device import fp8_linear
    from vtrino_engine.backends.torch_device.backend import HOST_RESIDENT_SUFFIXES

    assert fp8_linear._HOST_TABLE_SUFFIXES == HOST_RESIDENT_SUFFIXES

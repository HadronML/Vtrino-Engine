"""E-H4: routed MoE の融合（grouped GEMM・NVFP4 復元を kernel 内で行う）の CPU 検査。

- Mac では Triton が無いため、kernel と同じ並べ方（expert ごとの block・復元・加算順）を torch で模倣する。
  模倣は参照（ReferenceBackend.routed_moe）と bit 一致することを検査する（並べ方・式・加算順の正しさ）。
- CUDA の kernel と 4060 の検査は cuda marker の別テスト（host で実行。Mac は skip）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.reference.loader import ExpertPiece
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, nvfp4_decode, nvfp4_encode
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.routed_fused import (
    BM,
    TOP_K,
    FusedRouted,
    dequant_matrix_torch,
    layout_from_pieces,
    layout_sequential,
    pack_expert_bytes,
    plan_routed,
)
from vtrino_engine.errors import BlockError

H, I = 128, 64  # toy（16）より大きく、K 方向の分割（BK=64）を 2 回回す寸法


def _random_expert(gen: torch.Generator, out_dim: int, in_dim: int) -> dict[str, torch.Tensor]:
    """乱数の NVFP4 の 1 射影（reference の loader が返す形: data・scale・global）。"""
    v = torch.randn((out_dim, in_dim), generator=gen) * 0.05
    g = (v.abs().max() / (6.0 * 448.0)).reshape(1).float()
    data, block = nvfp4_encode(v, g)
    return {"data": data, "scale": block, "global": g}


def _expert(gen: torch.Generator, hidden: int, inter: int) -> dict[str, torch.Tensor]:
    """1 expert（gate・up・down）を reference と同じキー（gate・gate.scale・gate.global）で作る。"""
    out: dict[str, torch.Tensor] = {}
    for proj, (o, i) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        part = _random_expert(gen, o, i)
        out[proj] = part["data"]
        out[proj + ".scale"] = part["scale"]
        out[proj + ".global"] = part["global"]
    return out


def _route(gen: torch.Generator, tokens: int, pool: int) -> tuple[torch.Tensor, torch.Tensor]:
    """pool の中から token ごとに相異なる 10 expert を選び、softmax の正規化 FP32 の重みを付ける。"""
    ids = torch.stack([torch.randperm(pool, generator=gen)[:TOP_K] for _ in range(tokens)]).to(torch.int64)
    rw = torch.softmax(torch.randn((tokens, TOP_K), generator=gen), dim=-1).float()
    return ids, rw


def test_plan_covers_every_pair_once_and_each_block_holds_one_expert() -> None:
    """全 pair（token×slot）が 1 回ずつ行に入り、1 block の有効行は同じ expert だけ。余りは -1（pad）。"""
    ids = [[3, 7, 1, 0, 9, 4, 2, 8, 5, 6], [7, 3, 11, 0, 9, 4, 2, 8, 5, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]]
    plan = plan_routed(ids)
    flat = [v for row in ids for v in row]
    assert sorted(p for p in plan.row_pair if p >= 0) == list(range(3 * TOP_K))
    assert len(plan.row_pair) == plan.blocks * BM
    for b in range(plan.blocks):
        rows = plan.row_pair[b * BM : (b + 1) * BM]
        experts = {flat[p] for p in rows if p >= 0}
        assert experts == {plan.block_expert[b]}
    assert plan.experts == tuple(sorted(set(flat)))
    for p in range(3 * TOP_K):
        assert plan.row_pair[plan.pair_row[p]] == p


def test_plan_orders_each_token_by_expert_id_for_the_fixed_sum_order() -> None:
    """token ごとの加算順は expert ID 昇順（参照の routed_moe と同じ）。"""
    ids = [[9, 2, 5, 0, 7, 1, 3, 4, 8, 6]]
    plan = plan_routed(ids)
    assert [ids[0][slot] for slot in plan.token_slots[0]] == sorted(ids[0])


@pytest.mark.parametrize("bad", [[[1, 2, 3]], [[0, 0, 1, 2, 3, 4, 5, 6, 7, 8]], [[-1, 1, 2, 3, 4, 5, 6, 7, 8, 9]], []])
def test_plan_rejects_short_duplicate_negative_or_empty_routes(bad: list[list[int]]) -> None:
    """不正な route（10 個でない・重複・負・空）は BLOCK する（黙って詰めない）。"""
    with pytest.raises(BlockError):
        plan_routed(bad)


def _piece(key: str, begin: int, size: int, dtype: str, shape: tuple[int, ...]) -> ExpertPiece:
    """ExpertPiece の短い作り方（テスト用）。"""
    return ExpertPiece(key=key, begin=begin, size=size, dtype=dtype, shape=shape)


def test_layout_from_pieces_reads_the_offsets_and_dims_of_the_nine_tensors() -> None:
    """expert の 9 tensor の位置から、射影の offset と寸法（H・I）を決める。寸法の不一致・範囲外は BLOCK。"""
    pieces: list[ExpertPiece] = []
    cursor = 0
    for proj, (o, i) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
        pieces.append(_piece(proj, cursor, o * i // 2, "U8", (o, i // 2)))
        cursor += o * i // 2
        pieces.append(_piece(proj + ".scale", cursor, o * i // 16, "U8", (o, i // 16)))
        cursor += o * i // 16
        pieces.append(_piece(proj + ".global", cursor, 4, "F32", (1,)))
        cursor += 4
    layout = layout_from_pieces(pieces, nbytes=cursor)
    assert (layout.hidden, layout.inter, layout.nbytes) == (H, I, cursor)
    assert layout.gate.data == 0
    assert layout.up.data == I * H // 2 + I * H // 16 + 4
    assert layout.down.glob == cursor - 4
    with pytest.raises(BlockError):
        layout_from_pieces(pieces, nbytes=cursor - 1)  # 末尾の tensor が入らない


def test_dequant_formula_matches_nvfp4_decode_bit_exact() -> None:
    """kernel と同じ式（E2M1 × E4M3 scale × global を FP32 で掛けて BF16）が参照の nvfp4_decode と bit 一致する。"""
    gen = torch.Generator().manual_seed(7)
    expert = _expert(gen, H, I)
    layout = layout_sequential(hidden=H, inter=I)
    row = pack_expert_bytes(expert, layout)
    got = dequant_matrix_torch(row, layout.gate, I, H)
    want = nvfp4_decode(expert["gate"], expert["gate.scale"], expert["gate.global"])
    assert got.dtype == BF
    assert torch.equal(got, want)
    # 16 通りの nibble（符号・0・最大値を含む）を全て通す
    forced = _expert(gen, H, I)
    forced["gate"] = (torch.arange(I * H // 2) % 256).to(torch.uint8).reshape(I, H // 2)
    forced["gate.scale"] = torch.full((I, H // 16), 0x38, dtype=torch.uint8)  # E4M3 の 1.0
    forced["gate.global"] = torch.tensor([0.37], dtype=torch.float32)
    row2 = pack_expert_bytes(forced, layout)
    want2 = nvfp4_decode(forced["gate"], forced["gate.scale"], forced["gate.global"])
    assert torch.equal(dequant_matrix_torch(row2, layout.gate, I, H), want2)


@pytest.mark.parametrize("tokens", [1, 4, 8, 33])
def test_fused_emulation_is_bit_exact_to_the_reference_routed_moe(tokens: int) -> None:
    """block の並べ方・復元・加算順は、参照（ReferenceBackend.routed_moe）と bit 一致する（CPU の模倣）。"""
    gen = torch.Generator().manual_seed(100 + tokens)
    pool = 12
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids, rw = _route(gen, tokens, pool)
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts])  # 行 = plan.experts の位置
    work = FusedRouted(plan, layout, torch.device("cpu"))
    work.run_blocks(x, rows, plan.row_of_block())
    got = work.combine(rw)
    assert got.dtype == BF and got.shape == (tokens, H)
    assert torch.equal(got, ref)


def test_fused_emulation_handles_one_expert_across_many_blocks() -> None:
    """同じ expert の行が BM を超えて複数 block になる場合（prefill 相当）も参照と bit 一致する。"""
    gen = torch.Generator().manual_seed(9)
    pool, tokens = TOP_K, 40
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids = torch.tensor([list(range(TOP_K))] * tokens, dtype=torch.int64)  # 全 token が同じ 10 expert
    rw = torch.softmax(torch.randn((tokens, TOP_K), generator=gen), dim=-1).float()
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    layout = layout_sequential(hidden=H, inter=I)
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in range(pool)])
    plan = plan_routed(ids.tolist())
    assert plan.blocks == TOP_K * (-(-tokens // BM))  # 1 expert が 40 行 → 3 block
    work = FusedRouted(plan, layout, torch.device("cpu"))
    work.run_blocks(x, rows, plan.row_of_block())
    assert torch.equal(work.combine(rw), ref)


def test_fused_emulation_matches_reference_for_a_dynamic_route_with_zero_weight_fillers() -> None:
    """動的 cache の route（捨てた lane を残した expert で埋め、重み 0 の filler を含む）も、参照と bit 一致する。

    参照は expert ごとに mask 付きの重みを lane 順に足す。融合は token ごとに expert を畳み、重みを同じ順で足すので一致する。
    """
    gen = torch.Generator().manual_seed(31)
    pool, tokens = 12, 9
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    # 各 token: 残した 6 expert（重み > 0）と、残りの 4 lane は残した expert の filler（重み 0）
    ids_rows, rw_rows = [], []
    for t in range(tokens):
        kept = torch.randperm(pool, generator=gen)[:6].tolist()
        raw = torch.softmax(torch.randn(10, generator=gen), dim=-1)
        row_ids = kept + [kept[0]] * 4
        row_w = raw.clone()
        row_w[6:] = 0.0
        row_w[:6] = row_w[:6] / row_w[:6].sum()
        ids_rows.append(row_ids)
        rw_rows.append(row_w.tolist())
    ids = torch.tensor(ids_rows, dtype=torch.int64)
    rw = torch.tensor(rw_rows, dtype=torch.float32)
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts])
    work = FusedRouted(plan, layout, torch.device("cpu"))
    work.run_blocks(x, rows, plan.row_of_block())
    assert torch.equal(work.combine(rw), ref)


@pytest.mark.parametrize("resident_size", [3, 40])
def test_fused_emulation_matches_reference_for_a_refill_route(resident_size: int) -> None:
    """E-H11: refill（既定）の本物の route（top-10 の外から選び直した常駐・|A| < 10 の重み 0 の filler を含む）も参照と bit 一致する。

    route は参照の `dynamic_route`（decode、閾値 0.3 で読込みは少数）で作る。|A| < 10 の行は filler（A の最小 ID）が
    重み > 0 の lane と重複し、計画で畳まれる。
    """
    from vtrino_engine.backends.reference.dynamic_route import dynamic_route
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    gen = torch.Generator().manual_seed(53 + resident_size)
    tokens = 5
    logits = torch.randn((tokens, 512), generator=gen) * 2.0
    resident = tuple(sorted(torch.randperm(512, generator=gen)[:resident_size].tolist()))
    route = dynamic_route(logits, resident, (0,) * tokens, DynamicPolicy(threshold=0.3), phase="decode")
    assert sum(route.refilled) > 0  # top-10 の外から選び直した lane がある（refill が効いている）
    ids, rw = route.ids, route.weights
    if resident_size < 10:
        assert bool((rw == 0).any())  # |A| < 10 の重み 0 の filler を含む
    used = sorted({int(e) for e in ids.reshape(-1).tolist()})
    experts = {e: _expert(gen, H, I) for e in used}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts])
    work = FusedRouted(plan, layout, torch.device("cpu"))
    work.run_blocks(x, rows, plan.row_of_block())
    assert torch.equal(work.combine(rw), ref)


def test_fused_emulation_folds_a_real_duplicate_lane_into_the_reference_sum() -> None:
    """同じ expert が重み > 0 の複数 lane に現れる場合も、lane 重みの合計で参照と bit 一致する（畳みの式の検査）。"""
    gen = torch.Generator().manual_seed(47)
    pool, tokens = 12, 6
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids_rows, rw_rows = [], []
    for _t in range(tokens):
        base = torch.randperm(pool, generator=gen)[:8].tolist()
        row_ids = base + [base[0], base[1]]  # 先頭 2 expert が 2 回ずつ現れる（重み > 0 の本物の重複）
        raw = torch.softmax(torch.randn(10, generator=gen), dim=-1)
        ids_rows.append(row_ids)
        rw_rows.append((raw / raw.sum()).tolist())
    ids = torch.tensor(ids_rows, dtype=torch.int64)
    rw = torch.tensor(rw_rows, dtype=torch.float32)
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts])
    work = FusedRouted(plan, layout, torch.device("cpu"))
    work.run_blocks(x, rows, plan.row_of_block())
    got = work.combine(rw)
    assert torch.equal(got, ref)


def test_cpu_backend_keeps_the_reference_path_and_refuses_the_fused_flag() -> None:
    """CPU の backend は融合を使わない（既定 off）。CPU で融合を明示すると BLOCK する（黙って別経路を使わない）。"""
    assert TorchDeviceBackend("cpu").fused_routed is False
    with pytest.raises(BlockError):
        TorchDeviceBackend("cpu", fused_routed=True)


def test_fused_flag_must_be_a_bool_when_given() -> None:
    """融合の指定は bool か未指定だけ。型が違えば BLOCK する（黙って既定へ戻さない）。"""
    with pytest.raises(BlockError):
        TorchDeviceBackend("cpu", fused_routed="yes")  # type: ignore[arg-type]


def test_fused_kernel_refuses_dimensions_that_are_not_multiples_of_the_tile() -> None:
    """toy の寸法（16・16）のように BK の倍数でない layout は、融合 kernel が BLOCK する（黙って別経路へ落とさない）。"""
    from vtrino_engine.backends.torch_device.fused_routed_triton import check_cuda_dims

    toy = layout_sequential(hidden=16, inter=16)
    with pytest.raises(BlockError):
        check_cuda_dims(toy)
    check_cuda_dims(layout_sequential(hidden=128, inter=64))  # 通る寸法は通る


@pytest.mark.cuda
def test_cuda_fused_routed_matches_the_reference_within_the_tolerance() -> None:
    """CUDA の Triton kernel と参照の差（host の 4060 で実行。Mac は skip）。許容は 4060 の床で決めた値（報告）。"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（Mac は skip。host の 4060 で実行）")
    gen = torch.Generator().manual_seed(11)
    dev = torch.device("cuda:0")
    pool, tokens = 12, 8
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF).to(dev)
    ids, rw = _route(gen, tokens, pool)
    ids, rw = ids.to(dev), rw.to(dev)
    gpu_experts = {e: {k: v.to(dev) for k, v in ex.items()} for e, ex in experts.items()}
    ref = ReferenceBackend(dev).routed_moe(x, Route(ids, rw), gpu_experts, {e: e for e in gpu_experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
    work = FusedRouted(plan, layout, dev)
    work.run_blocks(x, rows, plan.row_of_block())
    got = work.combine(rw)
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
    assert rel < 1e-2


@pytest.mark.cuda
def test_cuda_triton_kernel_matches_the_reference_within_the_tolerance() -> None:
    """融合 kernel（fused_routed_cuda、Triton）と参照の差（host の 4060 で実行。Mac は skip）。

    許容は段の床に合わせる: 相対 L2 <= 1e-3、かつ 1 格子以内の割合 >= 99.9%（H2・H4b と同じ考え方）。
    M=1 は参照と bit 一致（ieee の FP32 積和）。
    """
    from vtrino_engine.backends.torch_device.fused_routed_triton import fused_routed_cuda, global_table

    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（Mac は skip。host の 4060 で実行）")
    gen = torch.Generator().manual_seed(11)
    dev = torch.device("cuda:0")
    pool, tokens = 12, 8
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF).to(dev)
    ids, rw = _route(gen, tokens, pool)
    ids, rw = ids.to(dev), rw.to(dev)
    gpu_experts = {e: {k: v.to(dev) for k, v in ex.items()} for e, ex in experts.items()}
    ref = ReferenceBackend(dev).routed_moe(x, Route(ids, rw), gpu_experts, {e: e for e in gpu_experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
    globs = global_table([(float(experts[e]["gate.global"]), float(experts[e]["up.global"]), float(experts[e]["down.global"]))
                          for e in plan.experts], dev)
    got = fused_routed_cuda(x, plan, layout, rows, globs, rw)
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
    d = (got.float() - ref.float()).abs()
    ulp = torch.pow(2.0, torch.floor(torch.log2(ref.float().abs().clamp_min(1e-38))) - 7.0)
    within = float((d <= ulp).float().mean())
    assert rel <= 1e-3
    assert within >= 0.999

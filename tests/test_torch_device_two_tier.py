"""E-H8 段 4: 2 段 cache の routed（GPU 段と RAM 段の expert を別経路で計算し、同じ式・同じ加算順で足す）の CPU 検査。

- 参照は ReferenceBackend.routed_moe（正本）。
- 段の割当（どの expert を GPU 段に置くか）を変えても、出力は参照と bit 一致する（配置に依らない routing）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, nvfp4_encode
from vtrino_engine.backends.torch_device.two_tier import two_tier_routed_cpu
from vtrino_engine.errors import BlockError

H, I, TOP_K = 128, 64, 10


def _proj(gen: torch.Generator, o: int, i: int) -> dict[str, torch.Tensor]:
    v = torch.randn((o, i), generator=gen) * 0.05
    g = (v.abs().max() / (6.0 * 448.0)).reshape(1).float()
    data, block = nvfp4_encode(v, g)
    return {"data": data, "scale": block, "global": g}


def _expert(gen: torch.Generator) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for proj, (o, i) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
        part = _proj(gen, o, i)
        out[proj] = part["data"]
        out[proj + ".scale"] = part["scale"]
        out[proj + ".global"] = part["global"]
    return out


def _case(seed: int, tokens: int, pool: int) -> tuple[torch.Tensor, Route, dict[int, dict[str, torch.Tensor]]]:
    gen = torch.Generator().manual_seed(seed)
    experts = {e: _expert(gen) for e in range(pool)}
    ids = torch.stack([torch.randperm(pool, generator=gen)[:TOP_K] for _ in range(tokens)]).to(torch.int64)
    rw = torch.softmax(torch.randn((tokens, TOP_K), generator=gen), dim=-1).float()
    x = (torch.randn((tokens, H), generator=gen) * 0.5).to(BF)
    return x, Route(ids, rw), experts


@pytest.mark.parametrize("tokens", [1, 3])
def test_any_tier_assignment_matches_the_reference_routed_moe(tokens: int) -> None:
    """段の割当（GPU 段に置く expert の集合）を変えても、2 段の routed は参照と bit 一致する。"""
    x, route, experts = _case(11, tokens, 16)
    ref = ReferenceBackend("cpu").routed_moe(x, route, experts, {e: e for e in experts})
    for gpu_set in (set(experts), set(), set(range(0, 16, 3))):
        got, _counts = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts=gpu_set, hidden=H)
        assert torch.equal(got, ref), f"tier split {sorted(gpu_set)} differs from the reference"


def test_tier_assignment_changes_nothing_across_two_splits() -> None:
    """配置を変えた 2 つの割当の出力は互いに bit 一致（段の割当が結果に影響しない）。"""
    x, route, experts = _case(21, 2, 16)
    a, _ = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts={0, 5, 9}, hidden=H)
    b, _ = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts={1, 2, 3, 4, 15}, hidden=H)
    assert torch.equal(a, b)


def test_counts_report_which_tier_computed_each_expert() -> None:
    """件数は段ごとの計算数（gpu + ram = 使った expert の数）。観測用で、出力を変えない。"""
    x, route, experts = _case(41, 2, 16)
    used = len({int(v) for v in route.ids.flatten().tolist()})
    _, counts = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts={0, 1}, hidden=H)
    assert counts.gpu + counts.ram == used
    assert counts.gpu <= 2


def test_missing_expert_is_refused_not_silently_read() -> None:
    """route の expert が表に無い時は BLOCK（黙って別の expert を読まない）。"""
    x, route, experts = _case(31, 1, 16)
    del experts[int(route.ids[0, 0])]
    with pytest.raises(BlockError):
        two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts=set(), hidden=H)

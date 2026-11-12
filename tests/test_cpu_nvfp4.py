"""CPU の NVFP4 W4A16 routed MoE（numba、`backends/cpu/nvfp4.py`）を参照 backend と照合する。

許容差は backend fixture の bf16（atol=rtol=1e-2）。重みの BF16 丸め・段ごとの BF16 丸め・expert の logical ID
昇順の加算は参照と同じ定義で、差は FP32 の積和順だけ。
"""

from __future__ import annotations

import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.cpu.nvfp4 import expert_rows, routed_moe_cpu, weight_table_exact
from vtrino_engine.backends.reference.ops import ReferenceBackend, nvfp4_decode, nvfp4_encode

BF = torch.bfloat16


def _expert(rng: np.random.Generator, hidden: int, inter: int) -> dict[str, object]:
    item: dict[str, object] = {}
    for proj, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        w = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32) * np.float32(0.1))
        g = (w.abs().amax() / 2688.0).to(torch.float32)
        data, block = nvfp4_encode(w, g)
        item[proj], item[proj + ".scale"], item[proj + ".global"] = data, block, g.reshape(1)
    return item


def test_weight_table_matches_reference_decode() -> None:
    """group ごとの bf16(m)・bf16(1.5m) の表から作った重みは、参照の nvfp4_decode と全要素一致。"""
    rng = np.random.default_rng(0)
    item = _expert(rng, 64, 32)
    want = nvfp4_decode(item["gate"], item["gate.scale"], item["gate.global"]).float().numpy()  # type: ignore[arg-type]
    got = weight_table_exact(item["gate"].numpy(), item["gate.scale"].numpy(), float(item["gate.global"]))  # type: ignore[union-attr]
    assert np.array_equal(want, got)


@pytest.mark.parametrize(("n", "hidden", "inter", "experts"), [(1, 64, 32, 12), (5, 64, 32, 12), (1, 2560, 640, 10)])
def test_routed_moe_matches_reference(n: int, hidden: int, inter: int, experts: int) -> None:
    rng = np.random.default_rng(1)
    bank = {e: _expert(rng, hidden, inter) for e in range(experts)}
    x = torch.from_numpy(rng.standard_normal((n, hidden), dtype=np.float32)).to(BF)
    ids = torch.stack([torch.from_numpy(rng.choice(experts, size=min(10, experts), replace=False)) for _ in range(n)]).long()
    if ids.shape[1] < 10:  # 実寸法の小さい bank でも top-10 の形にする（重複しない ID を補う）
        pad = torch.tensor([[e for e in range(experts) if e not in row][: 10 - ids.shape[1]] for row in ids.tolist()])
        ids = torch.cat([ids, pad.long()], dim=1) if pad.numel() else ids
    if ids.shape[1] != 10:
        pytest.skip("expert 数が10未満の bank では top-10 を作れない")
    w = torch.from_numpy(rng.random(ids.shape, dtype=np.float32))
    w = w / w.sum(dim=1, keepdim=True)
    route = Route(ids=ids, weights=w)
    emap = {e: e for e in bank}
    want = ReferenceBackend().routed_moe(x, route, bank, emap)
    got = routed_moe_cpu(x, route, bank, emap)
    assert got.dtype == BF and got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), atol=1e-2, rtol=1e-2)


def test_expert_rows_real_dims_speed_report() -> None:
    """実寸法（H=2560・I=640）の1 expert・1 token の時間を記録する（合否は形と有限性だけ。速度は報告用）。"""
    rng = np.random.default_rng(2)
    item = _expert(rng, 2560, 640)
    x = rng.standard_normal((1, 2560)).astype(np.float32)
    args = [item[k].numpy() if hasattr(item[k], "numpy") else item[k] for k in  # type: ignore[union-attr]
            ("gate", "gate.scale", "up", "up.scale", "down", "down.scale")]
    globals_ = np.array([float(item["gate.global"]), float(item["up.global"]), float(item["down.global"])], np.float32)  # type: ignore[arg-type]
    expert_rows(x, *args, globals_)  # JIT
    start = time.perf_counter()
    for _ in range(20):
        out = expert_rows(x, *args, globals_)
    per = (time.perf_counter() - start) / 20
    assert out.shape == (1, 2560) and np.isfinite(out).all()
    print(f"\nexpert_rows 実寸法 1 token: {per * 1e3:.3f} ms/expert（48 層×10 expert ≒ {per * 480 * 1e3:.1f} ms/token）")

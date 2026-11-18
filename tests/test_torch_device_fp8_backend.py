"""E-H2: TorchDeviceBackend の dense FP8 線形の配線（CPU で検査）と、CUDA の検査（cuda marker・host の 4060 で実行）。

- 読込み時（place_weights）に FP8 の検査を 1 回だけ行い、以後の linear では検査をしない。
- CPU の linear は従来どおり参照と bit 一致（CPU の bit 一致テストを壊さない）。
- CUDA の linear は W8A16 kernel（許容差は床で決める。bit 一致は要求しない）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference import ops
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, e4m3_encode
from vtrino_engine.backends.torch_device import fp8_linear
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

cuda = pytest.mark.cuda
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 4060 で実行）")


def _fp8(rows: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    codes = e4m3_encode(torch.randn((rows, cols), generator=gen) * 0.5)
    exps = torch.randint(-6, -1, (-(-rows // 128), -(-cols // 128)), generator=gen).float()
    return codes, torch.pow(2.0, exps).to(BF)


def test_cpu_place_weights_does_not_prepare_fp8_and_keeps_the_linear_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU: 準備（検査）は行わず、linear は参照と bit 一致（CPU の bit 一致テストを壊さない）。"""
    calls: list[str] = []
    real = fp8_linear.check_fp8_exact_bf16

    def counting(codes, scale, name):  # type: ignore[no-untyped-def]
        calls.append(name)
        return real(codes, scale, name)

    monkeypatch.setattr(fp8_linear, "check_fp8_exact_bf16", counting)
    codes, scale = _fp8(128, 256, 1)
    weights = {"layers.0.x.weight": codes, "layers.0.x.weight.scale": scale}
    b = TorchDeviceBackend("cpu")
    placed, _kept = b.place_weights(weights)
    assert calls == []  # CPU は FP8 の準備をしない（参照の経路のまま）
    x = torch.randn(4, 256).to(BF)
    ref = ReferenceBackend("cpu")
    out = b.linear(x, placed, "layers.0.x.weight")
    assert torch.equal(out, ref.linear(x, placed, "layers.0.x.weight"))
    assert calls == []  # linear では検査をしない（CPU は参照の dense_matrix）


@cuda
@needs_cuda
def test_cuda_linear_uses_the_w8a16_kernel_within_the_floor_tolerance() -> None:
    """CUDA: FP8 の線形は kernel を使い、参照との差は許容内（相対 L2 ≤ 1e-3）。bit 一致は要求しない。"""
    dev = "cuda:0"
    codes, scale = _fp8(2560, 10240, 2)
    weights = {"w.weight": codes, "w.weight.scale": scale}
    b = TorchDeviceBackend(dev)
    placed, _ = b.place_weights(weights)
    x = (torch.randn(8, 10240) * 0.3).to(BF).to(dev)
    out = b.linear(x, placed, "w.weight").float()
    ref = ops.bf(ops.matmul_rows(x.float(), ops.dense_matrix(placed, "w.weight", torch.device(dev)))).float()
    rel = float((out - ref).norm() / ref.norm())
    assert rel <= 1e-3, rel

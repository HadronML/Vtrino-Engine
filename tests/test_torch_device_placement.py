"""GPU 検証（RTX 5060、2026-11-12）で見つかった device 配線の不具合の回帰テスト（CPU で検出できる形）。

1. `ReferenceBackend` の method 内の `dense_matrix` 呼出しが device を渡していなかった（既定 CPU で読み、cuda で TypeError）。
   CPU の toy では device=cpu なので見つからない → AST で「method 内の dense_matrix は device 引数付き」を検査する。
2. loader は non-routed を CPU に置き、torch backend へそのまま渡していた → `place_weights` が host 常駐（embedding・
   PLE の N-gram 表 memmap）以外を device へ置くこと、host 常駐の表から引いた行が device へ来ることを検査する。
"""

from __future__ import annotations

import ast
import inspect

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference import ops
from vtrino_engine.backends.torch_device.backend import HOST_RESIDENT_SUFFIXES, TorchDeviceBackend


def test_reference_methods_pass_device_to_dense_matrix() -> None:
    tree = ast.parse(inspect.getsource(ops))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReferenceBackend")
    missing = []
    for node in ast.walk(cls):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dense_matrix"
                and len(node.args) < 3 and not any(k.arg == "device" for k in node.keywords)):
            missing.append(node.lineno)
    assert missing == [], f"device を渡していない dense_matrix 呼出し（行）: {missing}"


def test_reference_methods_pass_device_to_check_tensor() -> None:
    tree = ast.parse(inspect.getsource(ops))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReferenceBackend")
    missing = []
    for node in ast.walk(cls):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "check_tensor"
                and len(node.args) < 3 and not any(k.arg == "device" for k in node.keywords)):
            missing.append(node.lineno)
    assert missing == [], f"device を渡していない check_tensor 呼出し（行）: {missing}"


def test_place_weights_keeps_host_resident_tables_and_moves_the_rest() -> None:
    b = TorchDeviceBackend("cpu")
    weights = {"embed.weight": torch.zeros(4, 2, dtype=torch.bfloat16), "layers.3.ple.table": torch.zeros(5, 3, dtype=torch.uint8),
               "layers.0.attn_hc.down": torch.ones(2, 2, dtype=torch.bfloat16), "lm_head.weight": torch.ones(3, 2, dtype=torch.bfloat16)}
    placed, kept = b.place_weights(weights)
    assert set(kept) == {"embed.weight", "layers.3.ple.table"}
    assert placed["embed.weight"] is weights["embed.weight"] and placed["layers.3.ple.table"] is weights["layers.3.ple.table"]
    assert all(name.endswith(HOST_RESIDENT_SUFFIXES) for name in kept)


def test_host_rows_reads_cpu_table_and_returns_device_rows() -> None:
    """host 常駐の表から引いた行は値が同じで、backend の device にある（cpu では同一 device）。"""
    b = TorchDeviceBackend("cpu")
    table = torch.arange(12, dtype=torch.float32).reshape(4, 3).to(torch.bfloat16)
    ids = torch.tensor([2, 0, 3])
    rows = b.host_rows(table, ids, "embedding")
    assert torch.equal(rows, table[ids]) and rows.device == b.device


def test_default_hybrid_policy_keeps_routed_on_cpu_until_a_fast_device_kernel_exists() -> None:
    """RTX 5060＋i9-14900K 実測で、現行の device 経路は 1〜256 token の全てで CPU（C kernel）より遅かった。
    既定は device 経路を使わない（None）。明示したしきい値だけ device を使う。"""
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy, select_route

    assert HybridPolicy().device_min_tokens is None
    assert all(select_route(n, HybridPolicy()) == "cpu" for n in (1, 16, 4096))
    assert select_route(16, HybridPolicy(device_min_tokens=16)) == "device"


def test_p2t_observation_copies_device_logits_to_host() -> None:
    """P2T の観測（mask 前 logits）は device の tensor でも host へ写してから numpy にする（cuda で TypeError だった）。"""
    import numpy as np

    from vtrino_engine.engine import _to_numpy_fp32

    calls: list[str] = []

    class DeviceLike:
        def __init__(self, t: torch.Tensor) -> None:
            self.t = t

        def float(self) -> DeviceLike:
            return self

        def detach(self) -> DeviceLike:
            return self

        def cpu(self) -> torch.Tensor:
            calls.append("cpu")
            return self.t.float()

        def numpy(self) -> np.ndarray:
            raise TypeError("can't convert cuda:0 device type tensor to numpy")

    out = _to_numpy_fp32(DeviceLike(torch.tensor([[1.5, -2.0]], dtype=torch.bfloat16)))
    assert calls == ["cpu"] and out.dtype == np.float32 and out.tolist() == [[1.5, -2.0]]

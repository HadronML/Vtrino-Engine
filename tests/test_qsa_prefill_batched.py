"""E-H17（実験、既定 off）: prefill の QSA indexer を束ねた計算（`qsa_prefill_batched`）の CPU 検査。

- 既定は off で、従来の行ごとの計算（bit 一致の経路）のまま。
- on の時、prefill の選択（qsa_index の packed）が行ごとの計算と高い割合で一致し、decode（1 行）の選択は変わらない。
- 束ねた計算は bit 一致を約束しない（matmul の束ね方の差）。一致の割合は観測として出す。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _run(root: Path, sha: str, batched: bool, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[tuple[int, Any]]]:
    from vtrino_engine.backends.torch_device import qsa_resident
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    seen: list[tuple[int, Any]] = []
    real = qsa_resident.ResidentQSA.qsa_index
    real_att = qsa_resident.ResidentQSA.qsa_attention

    def spy(self: Any, x: Any, weights: Any, state: Any, layer: int, positions: tuple[int, ...], cfg: Any) -> Any:
        out = real(self, x, weights, state, layer, positions, cfg)
        seen.append((len(positions), out.clone()))
        return out

    def spy_att(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = real_att(self, *args, **kwargs)
        seen.append((-1, out.clone()))  # 行数 −1 は attention の出力の印
        return out

    monkeypatch.setattr(qsa_resident.ResidentQSA, "qsa_index", spy)
    monkeypatch.setattr(qsa_resident.ResidentQSA, "qsa_attention", spy_att)
    backend = TorchDeviceBackend("cpu", qsa_resident=True, qsa_prefill_batched=batched)
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
    text = "区切りの検査の長い入力です。" * 12
    out = eng.generate([{"role": "user", "content": text}], sampling=GREEDY, max_tokens=4, stop=(), request_id=f"b{int(batched)}")
    monkeypatch.undo()
    return out, seen


def test_batched_prefill_indexer_is_off_by_default_and_agrees_with_the_rowwise_selection(tmp_path: Path,
                                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """on/off の prefill の選択の一致の割合が高く（≥ 0.9）、decode（1 行）の選択の数は同じ。既定は off。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    assert TorchDeviceBackend("cpu", qsa_resident=True).qsa_prefill_batched is False
    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry())
    off, rows_off = _run(tmp_path, sha, False, monkeypatch)
    on, rows_on = _run(tmp_path, sha, True, monkeypatch)
    assert len(rows_off) == len(rows_on) and rows_off
    pre = [(a, b) for (n, a), (_, b) in zip(rows_off, rows_on, strict=True) if n >= 9]
    att = [(a, b) for (n, a), (_, b) in zip(rows_off, rows_on, strict=True) if n == -1]
    assert att and all(torch.allclose(a.float(), b.float(), rtol=1e-2, atol=1e-2) for a, b in att)  # CPU の観測では差 0
    assert pre, "prefill の forward（9 行以上）が無い"
    same = sum(int(torch.equal(a[i], b[i])) for a, b in pre for i in range(a.shape[0]))
    total = sum(a.shape[0] for a, _ in pre)
    assert same / total >= 0.9, (same, total)
    assert len(off.generated) == len(on.generated) == 4


def test_batched_prefill_needs_the_resident_qsa() -> None:
    """resident の QSA が無い構成で on にすると BLOCK（黙って無視しない）。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    with pytest.raises(BlockError):
        TorchDeviceBackend("cpu", qsa_resident=False, qsa_prefill_batched=True)


def test_cli_flag_reaches_the_torch_backend_and_blocks_other_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """`vtrino serve --qsa-prefill-batched` は CUDA 既定 on・`--no-qsa-prefill-batched` で off・CPU 既定 off・他 backend は BLOCK。"""
    from vtrino_engine import cli, serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64]
    assert cli.main([*base, "--backend", "torch", "--device", "cuda:0"]) == 0
    assert got["qsa_prefill_batched"] is True
    assert cli.main([*base, "--backend", "torch", "--device", "cuda:0", "--no-qsa-prefill-batched"]) == 0
    assert got["qsa_prefill_batched"] is False
    assert cli.main([*base, "--backend", "torch", "--device", "cpu"]) == 0
    assert got["qsa_prefill_batched"] is False
    assert cli.main([*base, "--backend", "torch", "--device", "cpu", "--qsa-prefill-batched"]) == 0
    assert got["qsa_prefill_batched"] is True
    assert cli.main([*base, "--qsa-prefill-batched"]) == 2

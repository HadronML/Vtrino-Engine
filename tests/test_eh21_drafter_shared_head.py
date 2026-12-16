"""E-H21: drafter が target の lm_head の線形を使う（`drafter_shared_head`、既定 off）。BF16 の head の複製を持たない。

- greedy の出力の token 列は off と同じ（草案は提案だけで、採用は target が決める）。
- on の drafter は lm_head の BF16 の複製を作らず（target の重みと同じ object を指す）、草案は target の線形を通る。
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from tests.conftest import ensure_native_moe_lib
from tests.dflash2_dist_support import write_distribution_with_drafter
from tests.test_dflash2_default import ALL_KEYS, FULL, GREEDY, NO_THINK
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry


def _engine(root: Path, *, shared: bool) -> Engine:
    sha = hashlib.sha256((root / "vtrino-manifest.json").read_bytes()).hexdigest()
    cfg = dataclasses.replace(EngineConfig(p2t_budget_slots=FULL), drafter_shared_head=shared)
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=cfg, backend=TorchDeviceBackend("cpu", qsa_resident=True))
    eng.residency.fill(ALL_KEYS)
    return eng


def test_shared_head_keeps_greedy_outputs_and_holds_no_copy(tmp_path: Path) -> None:
    ensure_native_moe_lib()
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    messages = [{"role": "user", "content": "hello there"}]
    out = {}
    engines = {}
    for shared in (False, True):
        eng = _engine(tmp_path, shared=shared)
        engines[shared] = eng
        out[shared] = eng.generate(messages, sampling=GREEDY, max_tokens=12, stop=(), request_id=f"h{shared}", template_kwargs=NO_THINK)
    assert out[True].generated == out[False].generated and len(out[True].generated) == 12
    src = engines[True].draft_source
    assert src.head_fn is not None
    assert src.lm_head is engines[True].weights["lm_head.weight"]  # 複製しない（target の重みそのもの）
    assert engines[False].draft_source.head_fn is None


def test_shared_head_needs_a_backend_linear() -> None:
    from vtrino_engine.engine import _resolve_speculation
    from vtrino_engine.errors import BlockError

    class _Loaded:
        drafter = type("D", (), {"block": 4, "weights": None, "shape": None})()

    cfg = dataclasses.replace(EngineConfig(p2t_budget_slots=FULL), drafter_shared_head=True)
    with pytest.raises(BlockError, match="drafter_shared_head"):
        _resolve_speculation(cfg, _Loaded(), {}, backend=object())

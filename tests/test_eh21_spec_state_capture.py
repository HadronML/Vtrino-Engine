"""E-H21: 投機の採用 k<B で再 forward（replay）をせず、検証 forward の位置ごとの状態へ切り替える（`spec_state_capture`）。

- CPU（torch_device・常駐 QSA）の toy で、on と off の生成列が一致する（CPU の行ごとの計算は行数に依らないので値も同じ）。
- on は replay が 0 回、off は部分採用で replay がある（toy の drafter は外れるので部分採用が起きる）。
- 常駐 QSA の無い backend（参照）は on を BLOCK（indexer を戻せない）。
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from tests.dflash2_dist_support import write_distribution_with_drafter
from tests.test_dflash2_default import ALL_KEYS, FULL, GREEDY, NO_THINK
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError


def _sha(root: Path) -> str:
    return hashlib.sha256((root / "vtrino-manifest.json").read_bytes()).hexdigest()


def _engine(root: Path, *, capture: bool, backend: object | None) -> Engine:
    cfg = dataclasses.replace(EngineConfig(p2t_budget_slots=FULL), spec_state_capture=capture)
    eng = Engine.from_distribution(root, manifest_sha256=_sha(root), config=cfg, backend=backend)  # type: ignore[arg-type]
    eng.residency.fill(ALL_KEYS)
    return eng


def test_capture_gives_the_same_tokens_without_any_replay(tmp_path: Path) -> None:
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    messages = [{"role": "user", "content": "hello there"}]
    out = {}
    for capture in (False, True):
        eng = _engine(tmp_path, capture=capture, backend=TorchDeviceBackend("cpu", qsa_resident=True))
        out[capture] = eng.generate(messages, sampling=GREEDY, max_tokens=12, stop=(), request_id=f"c{capture}",
                                    template_kwargs=NO_THINK)
    off, on = out[False], out[True]
    assert off.speculative is not None and on.speculative is not None
    assert on.generated == off.generated and len(on.generated) == 12
    assert off.speculative["replays"] > 0  # toy の drafter は外れるので部分採用（k<B）が起きる
    assert on.speculative["replays"] == 0 and on.speculative["replayed_tokens"] == 0
    assert on.speculative["verify_steps"] == off.speculative["verify_steps"]


def test_capture_needs_the_resident_qsa(tmp_path: Path) -> None:
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    eng = _engine(tmp_path, capture=True, backend=None)  # 参照の backend（indexer を戻せない）
    with pytest.raises(BlockError, match="qsa_truncate|resident QSA"):
        eng.generate([{"role": "user", "content": "hello there"}], sampling=GREEDY, max_tokens=12, stop=(), request_id="r",
                     template_kwargs=NO_THINK)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
def test_cuda_capture_runs_without_replay(tmp_path: Path) -> None:
    """CUDA（GDN の面・graph・常駐 QSA）で on が動き、replay が 0 回。値は行数で丸めが変わりうるので token 数だけ見る。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    be = TorchDeviceBackend("cuda:0", qsa_resident=True, gdn_kernel="reference", hc_kernel="torch", fused_routed=False)
    eng = _engine(tmp_path, capture=True, backend=be)
    out = eng.generate([{"role": "user", "content": "hello there"}], sampling=GREEDY, max_tokens=12, stop=(), request_id="cu",
                       template_kwargs=NO_THINK)
    assert out.speculative is not None and out.speculative["replays"] == 0 and len(out.generated) == 12


def test_capture_keeps_the_conversation_boundary_for_the_next_turn(tmp_path: Path) -> None:
    """E-H19 実機の回帰（prompt-prefix の request が 502）: on でも次の turn が前の turn の KV を再利用でき、token 列が off と同じ。"""
    from tests.test_dflash2_default import _turn2

    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    results = {}
    for capture in (False, True):
        eng = _engine(tmp_path, capture=capture, backend=TorchDeviceBackend("cpu", qsa_resident=True))
        first = eng.generate([{"role": "user", "content": "一問目"}], sampling=GREEDY, max_tokens=10, stop=(),
                             request_id=f"t1{capture}", template_kwargs=NO_THINK)
        second = eng.generate(_turn2(first.content), sampling=GREEDY, max_tokens=10, stop=(), request_id=f"t2{capture}",
                              template_kwargs=NO_THINK)
        results[capture] = (first, second)
    (f0, s0), (f1, s1) = results[False], results[True]
    assert f1.generated == f0.generated and s1.generated == s0.generated
    assert s1.cache.path == s0.cache.path and s1.cache.path != "new"  # 前の turn の KV を再利用した
    assert f1.speculative is not None and f1.speculative["replays"] == 0

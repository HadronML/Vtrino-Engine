"""MLX の投機（DFlash2・E-G）の engine 検査。Metal が要る（無ければ skip）。1 プロセス・直列で実行する。

配布（toy・drafter 付き）から MLX の engine を作り、(a)(b)(d) を検査する。drafter は配布の toy fixture の重みを
MLX で読み、torch を読まずに草案を作る（E-G 2・MLX 版 drafter）。
- (a) 全常駐・偽 drafter（正解・外す）: MLX の投機の生成列 = MLX の投機なし。
- (b) 通常容量: MLX の投機の生成列 = reference の投機の生成列（読込み数は観測のみ）。
- (d) KV 再利用の 2 turn: 同じ会話を 2 turn 続けた MLX の投機の生成列 = 同じ入力を KV 再利用なしで投機した MLX の生成列。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.dflash2_dist_support import REVISION, write_distribution_with_drafter
from tests.test_dflash2_default import GREEDY, NO_THINK
from vtrino_engine.dist.io import file_pin
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")

FULL = 5500  # 全常駐（toy の 48×512 = 24576 より大きい容量は不要。投機の検査は expert を全部常駐させる）
MSGS = [{"role": "user", "content": "hi"}]


def _sha(root: Path) -> str:
    return file_pin(root / "vtrino-manifest.json")["sha256"]


def _mlx_engine(root: Path, *, capacity: int, speculative: object) -> Engine:
    from vtrino_engine.backends.mlx.backend import MLXBackend

    cfg = EngineConfig(p2t_budget_slots=capacity, speculative=speculative, max_verify_block=4)
    return Engine.from_distribution(root, manifest_sha256=_sha(root), config=cfg, backend=MLXBackend())


@metal_only
def test_mlx_speculation_tokens_match_mlx_nonspeculative_when_fully_resident(tmp_path: Path) -> None:
    """(a) 全常駐で、MLX の投機の生成列が MLX の投機なし（speculative=None）と一致する。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    plain = _mlx_engine(tmp_path, capacity=FULL, speculative=None)
    want = plain.generate(MSGS, sampling=GREEDY, max_tokens=6, stop=(), request_id="plain",
                          template_kwargs=NO_THINK).generated
    spec = _mlx_engine(tmp_path, capacity=FULL, speculative="auto")
    got = spec.generate(MSGS, sampling=GREEDY, max_tokens=6, stop=(), request_id="spec",
                        template_kwargs=NO_THINK).generated
    assert got == want


@metal_only
def test_mlx_speculation_matches_reference_speculation_with_normal_capacity(tmp_path: Path) -> None:
    """(b) 通常容量で、MLX の投機の生成列が reference の投機の生成列と一致する（読込み数は観測のみ）。"""
    from vtrino_engine.backends.reference.ops import ReferenceBackend  # noqa: F401  (reference は既定の backend)

    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    ref_cfg = EngineConfig(p2t_budget_slots=FULL, speculative="auto")
    ref = Engine.from_distribution(tmp_path, manifest_sha256=_sha(tmp_path), config=ref_cfg)
    a = ref.generate(MSGS, sampling=GREEDY, max_tokens=6, stop=(), request_id="ref", template_kwargs=NO_THINK)
    spec = _mlx_engine(tmp_path, capacity=FULL, speculative="auto")
    b = spec.generate(MSGS, sampling=GREEDY, max_tokens=6, stop=(), request_id="mlx", template_kwargs=NO_THINK)
    assert a.speculative is not None and b.speculative is not None
    assert a.speculative["drafter_revision"] == REVISION
    assert b.speculative["drafter_revision"] == REVISION
    assert a.generated == b.generated
    assert len(b.generated) == 6


@metal_only
def test_mlx_speculation_kv_reuse_two_turns_matches_no_reuse(tmp_path: Path) -> None:
    """(d) KV 再利用の 2 turn（F4 と同じ検査）: 2 turn 目の生成列が、同じ prompt を KV 再利用なしで投機した場合と一致する。"""
    write_distribution_with_drafter(tmp_path, toy_geometry(), block=4, budget=FULL)
    turn1 = [{"role": "user", "content": "hi"}]
    turn2 = turn1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "again"}]
    reuse = _mlx_engine(tmp_path, capacity=FULL, speculative="auto")
    reuse.generate(turn1, sampling=GREEDY, max_tokens=3, stop=(), request_id="t1", template_kwargs=NO_THINK)
    two = reuse.generate(turn2, sampling=GREEDY, max_tokens=3, stop=(), request_id="t2", template_kwargs=NO_THINK)
    fresh = _mlx_engine(tmp_path, capacity=FULL, speculative="auto")
    ref2 = fresh.generate(turn2, sampling=GREEDY, max_tokens=3, stop=(), request_id="f2", template_kwargs=NO_THINK)
    assert two.generated == ref2.generated
    assert two.cache.reused_tokens > 0, "turn 2 must reuse the KV (otherwise this check proves nothing)"
    assert ref2.cache.reused_tokens == 0, "the fresh engine must not reuse"

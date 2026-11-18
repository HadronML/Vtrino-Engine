"""MLX の動的 cache の 1 request 通し検査（Metal が要る。無ければ skip）。

同じ配布（toy 48 層×512 expert）から、CPU 参照の動的 cache と MLX の動的 cache の engine を作り、同じ入力で比べる。

- greedy の token 列は一致する（必須）。
- 読込み数は一致しない場合がある。MLX の forward の logits は CPU と bf16 の丸めの差（層を経て最大約 0.03）があり、
  動的 cache の routing は閾値の離散判定なので、判定が分かれる。これは既知の境界として観測・記録する（dynamic の
  routing 式そのものは fixture で一致済み。判定が分かれるのは入力の logits の差による）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


@metal_only
def test_mlx_dynamic_greedy_tokens_match_the_cpu_reference_dynamic_cache(tmp_path: Path) -> None:
    """toy 配布: CPU 参照の動的 cache と MLX の動的 cache が同じ greedy token 列を返す（必須）。

    読込み数は観測として返す（一致を要求しない。差の原因は forward の logits の bf16 丸めで、判定の境界に効く）。
    """
    from vtrino_engine.backends.mlx.backend import MLXBackend

    sha = _write_distribution(tmp_path, toy_geometry())[1]
    cfg = EngineConfig(p2t_mode="dynamic", p2t_budget_slots=5500, speculative=None)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    mlx_eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg, backend=MLXBackend())
    msgs = [{"role": "user", "content": "hi"}]
    a = ref.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="ref")
    b = mlx_eng.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="mlx")
    assert a.generated == b.generated
    assert a.p2t.dynamic is not None and b.p2t.dynamic is not None
    assert b.p2t.dynamic["loaded_experts"] > 0

"""MLX の動的 cache の 1 request 通し検査（Metal が要る。無ければ skip）。

同じ配布（toy 48 層×512 expert）から、CPU 参照の動的 cache と MLX の動的 cache の engine を作り、同じ入力で比べる。

- greedy の token 列は一致する（必須）。加えて、各生成位置の参照の logits の上位 2 個の差が、参照と MLX の logits の差の
  2 倍より大きいこと（順位が入れ替わり得ない余裕）を要る（`test_prefill_chunks.py` の MLX の検査と同じ規則。同点の免除ではない）。
- 入力は明示した 41 token（system「test」＋user「hi」・思考なし、`test_prefill_chunks.py` と同じ）。
  2026-11-29（E-H16b）: 以前の入力（既定の system・思考あり、312 token）は、prefill を生成の見出しで区切った後に、2 token の
  forward で参照の上位 2 個の差 0.0039 に対し参照と MLX の差 0.0156 の近い同点になり、最初の token が分かれた
  （`gb-v1/engine-impl/e-h/h16-probes/probe_mlx_logits.py`）。区切る前の HEAD でも、区切りを 50 token にすると 3 token 目で
  同じ形に分かれる（入力に依る既存の性質。routing の式は reference と MLX で同じ ids・読込みを返すことを乱数 400 件で確認、
  `probe_route_parity.py`）。`test_prefill_chunks.py` も同じ理由で 41 token の入力にしている。
- 読込み数は一致しない場合がある。MLX の forward の logits は CPU と bf16 の丸めの差があり、
  動的 cache の routing は閾値の離散判定なので、判定が分かれる。これは既知の境界として観測・記録する（dynamic の
  routing 式そのものは fixture で一致済み。判定が分かれるのは入力の logits の差による）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
NO_THINK = {"enable_thinking": False}
MESSAGES = [{"role": "system", "content": "test"}, {"role": "user", "content": "hi"}]


def _host(logits: Any) -> np.ndarray:
    """最後の位置の logits を host の FP32 にする（torch・MLX の両方）。"""
    if hasattr(logits, "float") and hasattr(logits, "cpu"):
        return np.asarray(logits.float().cpu().numpy(), dtype=np.float32).reshape(-1)
    return np.asarray(logits.astype(mx.float32), dtype=np.float32).reshape(-1)


@metal_only
def test_mlx_dynamic_greedy_tokens_match_the_cpu_reference_dynamic_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """toy 配布: CPU 参照の動的 cache と MLX の動的 cache が同じ greedy token 列を返し、各位置に順位反転の余地が無い（必須）。

    読込み数は観測として返す（一致を要求しない。差の原因は forward の logits の bf16 丸めで、判定の境界に効く）。
    """
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.model import executor as executor_mod

    sha = _write_distribution(tmp_path, toy_geometry())[1]
    cfg = EngineConfig(p2t_mode="dynamic", p2t_budget_slots=5500, speculative=None)
    captured: dict[str, list[np.ndarray]] = {"ref": [], "mlx": []}
    current = {"who": "ref"}
    real_forward = executor_mod.Executor.forward

    def recording(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        out = real_forward(self, tokens, phase=phase, last_only=last_only)
        captured[current["who"]].append(_host(out.logits))
        return out

    monkeypatch.setattr(executor_mod.Executor, "forward", recording)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    mlx_eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg, backend=MLXBackend())
    a = ref.generate(MESSAGES, sampling=GREEDY, max_tokens=3, stop=(), request_id="ref", template_kwargs=NO_THINK)
    current["who"] = "mlx"
    b = mlx_eng.generate(MESSAGES, sampling=GREEDY, max_tokens=3, stop=(), request_id="mlx", template_kwargs=NO_THINK)
    assert len(a.prompt_ids) == 41
    assert a.p2t.prefill_chunks == b.p2t.prefill_chunks
    assert a.generated == b.generated
    # 生成の i 番目の token は、最後の prefill の forward（i=0）と、その後の decode の forward（i≥1）の logits で決まる。
    first = len(a.p2t.prefill_chunks) - 1
    for i in range(len(a.generated)):
        la, lb = captured["ref"][first + i], captured["mlx"][first + i]
        top2 = np.sort(la)[-2:]
        gap = float(top2[1] - top2[0])
        error = float(np.abs(la - lb).max())
        assert gap > 2 * error, (i, gap, error)  # 順位反転が不可能な余裕を要求（同点の免除ではない）
    assert a.p2t.dynamic is not None and b.p2t.dynamic is not None
    assert b.p2t.dynamic["loaded_experts"] > 0

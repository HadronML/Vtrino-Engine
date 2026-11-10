"""P2T の toy 固定 fixture を生成する（決定的・再生成可能）。

実行: `uv run python scripts/make_p2t_fixture.py`

重みは配布物から取らず、`vtrino_engine.p2t.toy_params`（整数ハッシュの式）で作る。Apple Silicon（MLX）側は
同じ式を書けば同じ重みを再現できるため、重みは fixture に入れない（重みを hex で入れると 213MB になったため不採用）。
fixture に置くのは、入力の生成式・期待 pool（層ごとの選ばれた expert ID）・utility の SHA だけ。
寸法は 48 層×512 expert（本番と同じ）、P1s の hidden だけ toy。raw trace や実重みは含まない。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vtrino_engine.p2t import (
    EFFORTS,
    EXPERTS,
    LAYERS,
    MIN_K,
    HistoryTurn,
    allocate_pool,
    causal_history,
    mixed_utility,
    p1s_utility,
    sha256_of,
    toy_params,
)

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p2t" / "toy_p2t_v2.json"
BUDGET = LAYERS * MIN_K + 1200  # 各層10本＋残り1200枠（toy の予算）
PROMPTS: tuple[tuple[int, ...], ...] = ((151644, 872, 198, 9707, 151645), (9, 8, 7, 6, 5, 4, 3, 2, 1))


def _pool_ids(pool: np.ndarray) -> list[list[int]]:
    """bool pool を層ごとの expert ID の昇順リストにする（JSON が小さくなる）。"""
    return [[int(e) for e in np.flatnonzero(row)] for row in pool]


def _mass_fixture() -> np.ndarray:
    """decode 用の toy の mass（層和が decode_tokens=9 と一致する、式で作る非負行列）。"""
    raw = np.abs(np.sin(np.arange(LAYERS * EXPERTS, dtype=np.float64).reshape(LAYERS, EXPERTS) * 0.37)) + 0.01
    return raw * (9.0 / raw.sum(axis=1, keepdims=True))


def build_cases() -> list[dict[str, object]]:
    """prefill（2 prompt×4 effort）と decode（4 effort）のケース。期待 pool と utility の SHA を付ける。"""
    params = toy_params()
    cases: list[dict[str, object]] = []
    for i, tokens in enumerate(PROMPTS):
        for effort in EFFORTS:
            utility = p1s_utility(tokens, effort, params)
            cases.append({"name": f"prefill-{i}-{effort}", "phase": "prefill", "effort": effort,
                          "prompt_tokens": list(tokens),
                          "expected_pool_ids": _pool_ids(allocate_pool(utility, BUDGET, MIN_K)),
                          "utility_sha256": sha256_of(utility)})
    mass = _mass_fixture()
    turn = HistoryTurn(invocation_index=0, decode_tokens=9, token_ids=tuple(range(9)), mass=mass)
    history, has = causal_history(1, (turn,))
    for effort in EFFORTS:
        utility = mixed_utility(mass, effort, history, has, params)
        cases.append({"name": f"decode-{effort}", "phase": "decode", "effort": effort,
                      "mass_sha256": sha256_of(mass), "history_sha256": sha256_of(history), "has": has,
                      "expected_pool_ids": _pool_ids(allocate_pool(utility, BUDGET, MIN_K)),
                      "utility_sha256": sha256_of(utility)})
    return cases


def main() -> None:
    """fixture を書き出す。"""
    doc = {
        "schema": "vtrino-engine.p2t-fixture.v2",
        "generator": "scripts/make_p2t_fixture.py",
        "layers": LAYERS, "experts": EXPERTS, "budget": BUDGET, "minimum_k": MIN_K,
        "efforts": list(EFFORTS), "beta": 0.6, "ema_alpha": 0.5,
        "weights": "vtrino_engine.p2t.toy_params（整数ハッシュ式で生成。重みは fixture に含めない）",
        "cases": build_cases(),
        "note": "toy（式で生成）。実配布重み・raw trace・dataset は含まない。MLX の一致検査は同じ式で重みを作って行う。",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} bytes={len(text.encode('utf-8'))} cases={len(doc['cases'])}")  # type: ignore[arg-type]


if __name__ == "__main__":
    main()

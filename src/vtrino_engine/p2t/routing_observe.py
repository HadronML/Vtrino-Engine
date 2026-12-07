"""routing 観測 mass の集約（正本と同じ定義・CPU・numpy のみ・vLLM 非依存）。

定義（正本: Vtrino-V1-Flash `src/vtrino/train/gb2_engine_hooks.py` の `TensorSession.route`、
`src/vtrino/train/gb2_eval_hooks.py` の `Session.route`）:
- 各 token について、mask 前の router logit の上位 10 expert（logit 降順、同値は expert 番号の小さい順）を取る。
- その 10 個だけの softmax を、その層の該当 expert の位置へ加算する。
- よって 1 token・1 層の mass の和は 1、層ごとの総和は観測した token 数に等しい。
- 観測は mask 前の値だけで行う（pool の選択結果は観測に入れない）。
"""

from __future__ import annotations

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, TOP_K


def accumulate_top10(mass: np.ndarray, logits: np.ndarray) -> None:
    """1 層ぶんの mask 前 logit（token×expert）から上位 10 の softmax を mass（expert 長の float64）へ加算する。

    mass はその場で更新する（呼出側は 48×512 の行の view を渡せる）。shape・非有限は BLOCK し、
    失敗時には mass を変更しない。
    """
    if mass.shape != (EXPERTS,) or mass.dtype != np.float64:
        raise BlockError("BLOCK mass must be a 1-D float64 array of expert length (512)")
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != EXPERTS or x.shape[0] < 1 or not np.isfinite(x).all():
        raise BlockError("BLOCK logits must be a non-empty, finite token×512 array")
    top = np.argsort(-x, axis=1, kind="stable")[:, :TOP_K]
    vals = np.take_along_axis(x, top, axis=1)
    weights = np.exp(vals - vals.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    np.add.at(mass, top.reshape(-1), weights.reshape(-1))


def accumulate_top10_rows(mass: np.ndarray, logits: np.ndarray) -> None:
    """token ごとの mass（token×expert の float64）へ、各 token の上位 10 の softmax を加算する（検証 forward の位置ごとの観測）。

    行 j について `accumulate_top10(mass[j], logits[j:j + 1])` を呼ぶのと同じ値（上位の選び方・softmax の式・加算は行ごとに独立で、
    1 行の中で同じ expert は 1 回しか現れない）。3060 の検証 forward では行ごとの呼出しが 48 層 × 4 行で約 9ms かかっていた。
    """
    x = np.asarray(logits, dtype=np.float64)
    if (mass.ndim != 2 or mass.dtype != np.float64 or mass.shape[1] != EXPERTS or x.shape != mass.shape or x.shape[0] < 1
            or not np.isfinite(x).all()):
        raise BlockError("BLOCK per-token mass and logits must be matching finite token×512 arrays (mass float64)")
    top = np.argsort(-x, axis=1, kind="stable")[:, :TOP_K]
    vals = np.take_along_axis(x, top, axis=1)
    weights = np.exp(vals - vals.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(x.shape[0]), TOP_K)
    np.add.at(mass, (rows, top.reshape(-1)), weights.reshape(-1))

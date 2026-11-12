"""MLX/CUDA 担当向けの検証 fixture を、CPU 参照 backend から決定的に作る。

fixture は重みを含まない（重みは synthetic.py の seed 固定の式から再生成でき、その SHA を記録する）。
含むもの: 操作ごとの入力と期待出力、toy 全体 forward（prefill・P2T pool 切替え・decode・checkpoint 復元）の期待 logits。
許容差は操作ごとに定義する（exact は token ID・route ID・count・sample など離散値）。
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, cast

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry, Sampling
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.reference.state import check_tensor
from vtrino_engine.backends.reference.synthetic import SEED, SyntheticModel, synthetic_model
from vtrino_engine.model.executor import Executor
from vtrino_engine.model.pool import TwoPhasePool, full_diff_loader

SCHEMA = "vtrino-engine.backend-fixture.v1"
PROMPT: tuple[int, ...] = (3, 7, 1, 9, 4)
DECODE: tuple[int, ...] = (2, 6)
FORWARD_KEYS: tuple[str, ...] = ("forward.prefill_logits", "forward.decode_logits", "forward.redo_logits", "forward.switch_loaded", "forward.state_bytes")
TOLERANCE: dict[str, dict[str, float]] = {
    "exact": {"atol": 0.0, "rtol": 0.0},
    "bf16": {"atol": 1e-2, "rtol": 1e-2},
    "mass64": {"atol": 1e-6, "rtol": 1e-6},
}
# 操作ごとの許容差区分。離散値（ID・count・token）は exact、BF16 境界を含む連続値は bf16。
KIND: dict[str, str] = {
    "hc_mix.block": "bf16", "hc_mix.injection": "bf16", "hc_combine.output": "bf16",
    "route.ids": "exact", "route.weights": "bf16", "observe.mass": "mass64",
    "routed_moe.output": "bf16", "linear_fp8_block128.output": "bf16",
    "sample.token": "exact", "forward.prefill_logits": "bf16", "forward.decode_logits": "bf16",
    "forward.redo_logits": "exact", "forward.switch_loaded": "exact", "forward.state_bytes": "exact",
}


def pool_all(cfg: Geometry, allowed: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """全層に同じ許可集合を与える。"""
    return tuple(allowed for _ in range(cfg.layers))


def make_executor(model: SyntheticModel, pool: TwoPhasePool, identity: str = "toy-v1") -> Executor:
    """参照 backend の実行器。"""
    return Executor(ReferenceBackend(), model.cfg, model.weights, model.experts, pool, model.kv_scale, identity)


def weights_sha256(model: SyntheticModel) -> str:
    """合成重みの全 tensor を名前順・raw byte で連結した SHA。MLX/CUDA 側の再生成確認に使う。"""
    digest = hashlib.sha256()
    for name in sorted(model.weights):
        digest.update(name.encode())
        digest.update(_raw(model.weights[name]))
    for layer in sorted(model.experts):
        for expert in sorted(model.experts[layer]):
            for key in sorted(model.experts[layer][expert]):
                digest.update(f"{layer}.{expert}.{key}".encode())
                digest.update(_raw(model.experts[layer][expert][key]))
    return digest.hexdigest()


def _raw(value: Tensor) -> bytes:
    """dtype を保った raw bytes（bf16 も含む）。"""
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _encode(value: Tensor) -> dict[str, Any]:
    """fixture 用の JSON 表現。BF16/F32 は float、整数は int として厳密に保存する。"""
    flat: list[Any] = value.detach().reshape(-1).tolist()
    return {"dtype": str(value.dtype).removeprefix("torch."), "shape": list(value.shape), "data": flat}


def _op_cases(model: SyntheticModel) -> dict[str, Any]:
    """操作単位の入力・期待出力。"""
    b, cfg, w = ReferenceBackend(), model.cfg, model.weights
    gen = torch.Generator().manual_seed(SEED + 1)
    x = (torch.randn((3, cfg.hidden * cfg.streams), generator=gen) * 0.5).to(torch.bfloat16)
    mixed, inj = b.hc_mix(x, w, cfg, "layers.0.attn_hc.")
    sub = (torch.randn((3, cfg.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((3, cfg.experts), generator=gen).to(torch.bfloat16)
    allowed = tuple(range(2, cfg.experts))
    route = b.route(logits, allowed)
    all_ids = tuple(range(cfg.experts))
    full = b.route(logits, all_ids)
    xm = (torch.randn((3, cfg.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    lin_in = (torch.randn((2, cfg.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    samp = torch.tensor([0.1, 2.0, 2.0, -1.0, 0.5, 1.5], dtype=torch.float32)
    mass = torch.tensor(b.observe(logits), dtype=torch.float64)
    return {
        "hc_mix.input": x, "hc_mix.block": mixed, "hc_mix.injection": inj,
        "hc_combine.stream": x, "hc_combine.sub": sub, "hc_combine.output": b.hc_combine(x, sub, inj, cfg),
        "route.logits": logits, "route.ids": route.ids, "route.weights": route.weights,
        "observe.mass": mass,
        "routed_moe.input": xm, "routed_moe.ids": full.ids, "routed_moe.weights": full.weights,
        "routed_moe.output": b.routed_moe(xm, full, model.experts[0], {e: e for e in all_ids}),
        "linear_fp8_block128.input": lin_in,
        "linear_fp8_block128.output": b.linear(lin_in, w, "layers.0.mlp.shared_expert.gate_proj.weight"),
        "sample.logits": samp,
        "sample.token": torch.tensor(b.sample(samp, Sampling(temperature=0.7, top_k=4, top_p=0.9, min_p=0.05, repetition=1.1), (1,), uniform=0.37)),
    }


def _forward_cases(model: SyntheticModel) -> dict[str, Tensor]:
    """toy 全体: prefill→P2T pool 切替え（差分読込）→decode→checkpoint 復元→同じ decode の再現。"""
    cfg = model.cfg
    pool = TwoPhasePool(pool_all(cfg, tuple(range(cfg.experts))), lambda _m: pool_all(cfg, tuple(range(2, cfg.experts))),
                        cfg.layers, full_diff_loader, cfg.experts)
    ex = make_executor(model, pool)
    prefill = ex.forward(PROMPT, phase="prefill")
    ck = ex.snapshot()
    decode = ex.forward(DECODE, phase="decode")
    ex.restore(ck)
    redo = ex.forward(DECODE, phase="decode")
    return {
        "forward.prefill_logits": check_tensor(prefill.logits, "prefill"),
        "forward.decode_logits": check_tensor(decode.logits, "decode"),
        "forward.redo_logits": check_tensor(redo.logits, "redo"),
        "forward.switch_loaded": torch.tensor(pool.loaded, dtype=torch.int64),
        "forward.state_bytes": torch.tensor(ReferenceBackend().state_bytes(ex.state), dtype=torch.int64),
    }


def tensors(model: SyntheticModel | None = None) -> dict[str, Tensor]:
    """fixture の全期待値を tensor で返す（テストの比較用）。"""
    model = model or synthetic_model(Geometry.toy(), SEED)
    out: dict[str, Tensor] = {}
    for name, value in _op_cases(model).items():
        out[name] = value if isinstance(value, Tensor) else torch.tensor(value)
    out.update(_forward_cases(model))
    return out


def document(seed: int = SEED) -> dict[str, Any]:
    """保存する fixture 全体（決定的な JSON 互換の dict）。"""
    model = synthetic_model(Geometry.toy(), seed)
    values = tensors(model)
    cases: dict[str, Any] = {}
    for name in sorted(values):
        default = "exact" if values[name].dtype in (torch.int64, torch.int32, torch.uint8) else "bf16"
        cases[name] = {"kind": KIND.get(name, default), **_encode(values[name])}
    return {
        "schema": SCHEMA,
        "seed": seed,
        "geometry": "toy",
        "weights_sha256": weights_sha256(model),
        "prompt": list(PROMPT),
        "decode": list(DECODE),
        "tolerance": TOLERANCE,
        "cases": cases,
    }


def check_document(doc: Mapping[str, Any]) -> None:
    """保存 fixture の形式を検査する（期待値の数値は呼出側が比較する）。"""
    if doc["schema"] != SCHEMA:
        raise ValueError("fixture schema mismatch")
    for name, case in cast(Mapping[str, Mapping[str, Any]], doc["cases"]).items():
        if case["kind"] not in TOLERANCE:
            raise ValueError(f"{name}: unknown tolerance category")
        if len(case["data"]) != _numel(case["shape"]):
            raise ValueError(f"{name}: data count and shape do not match")


def _numel(shape: list[int]) -> int:
    """shape の要素数（0 次元は 1）。"""
    total = 1
    for dim in shape:
        total *= dim
    return total

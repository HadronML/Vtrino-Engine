"""配布物 → CPU 参照 backend の読込（`backends/reference/loader.py`）の検査。

合成 toy モデルから「期待する実行器の重み」を作り（配布の契約で FP8 の行列は 2 冪 scale の E4M3 に変換）、
配布の契約（`output_specs`・`layout`・`expert_offsets`）の名前・形・file 分けで配布物を書き出して読み戻す。
読み戻した重みが期待とビット一致し、実行器で forward できることを確かめる。合成モデルの形と配布の契約が
食い違えば、ここで BLOCK／不一致になる。
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry, hf_config
from vtrino_engine.backends.reference.loader import PREFIX, executor_name, load_distribution
from vtrino_engine.backends.reference.ops import e4m3_encode, ngram_multipliers, ngram_sizes
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.dist import expert_offsets, layout
from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS, ngram_geometry, output_specs
from vtrino_engine.dist.io import Tensor as DistTensor
from vtrino_engine.dist.io import TensorSpec, read_tensors, write_tensors
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import HASH_BUCKETS

BF = torch.bfloat16


def _dist(t: Any, spec: TensorSpec) -> DistTensor:
    raw = t.contiguous().numpy().tobytes() if t.dtype != BF else t.contiguous().view(torch.int16).numpy().tobytes()
    assert len(raw) == spec.size, (spec, t.shape, t.dtype)
    return DistTensor(spec, lambda o, n, raw=raw: raw[o:o + n])


def _fp8(w: Any) -> tuple[Any, Any]:
    rows, cols = w.shape
    grid = torch.tensor([[2.0 ** (-((r + c) % 3) - 2) for c in range(math.ceil(cols / 128))] for r in range(math.ceil(rows / 128))])
    expanded = grid.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
    return e4m3_encode(w.float() / expanded), grid.to(BF)


def _write_distribution(root: Path, g: Geometry, *, budget: int = 5500, policy: Any = None) -> tuple[dict[str, Any], str]:
    """合成モデルから期待重みを作り、配布物を書き出す。(期待する実行器の重み, manifest SHA) を返す。"""
    model = synthetic_model(g)
    config = hf_config(g)
    specs = output_specs(config, DENSE_FP8_COMPONENTS)
    expected: dict[str, Any] = {}
    out: dict[str, DistTensor] = {}
    table_name, _rows, _width, _ = ngram_geometry(config)
    ple = f"layers.{g.ple_layers[0]}.ple."
    for name, spec in specs.items():
        if ".mlp.experts." in name or name.endswith(".weight_scale"):
            continue
        target = executor_name(name)
        if name == table_name:
            table = model.weights[ple + "table"]
            assert tuple(table.shape) == spec.shape, (name, table.shape, spec.shape)
            expected[ple + "table"] = table
            out[name] = _dist(table, spec)
            scale_spec = specs[name.removesuffix("weight") + "weight_scale"]
            g_value = model.weights[ple + "table.global"].reshape(1).float()
            expected[ple + "table.global"] = g_value.reshape(())
            out[name.removesuffix("weight") + "weight_scale"] = _dist(g_value, scale_spec)
            continue
        if target is None:
            pre = f"{PREFIX}layers.{g.ple_layers[0]}.ple.ple_embedding."
            heads = (g.ngram_size - 1) * g.heads_per_ngram
            sizes = list(ngram_sizes(g.ngram_base, heads))
            values = {pre + "ngram_heads_vocab_sizes": sizes,
                      pre + "ngram_heads_offsets": [sum(sizes[:i]) for i in range(len(sizes))],
                      pre + "layer_multipliers": list(ngram_multipliers(g.ngram_seed, g.vocab, g.ngram_size))}[name]
            out[name] = _dist(torch.tensor(values, dtype=torch.int64), spec)
            continue
        value = model.weights[target]
        if target.endswith("conv1d.weight"):
            value = value.reshape(value.shape[0], 1, value.shape[1])
        if spec.dtype == "F8_E4M3":
            if value.dtype == BF:
                codes, grid = _fp8(value)
            else:
                codes, grid = value, model.weights[target + ".scale"]
            expected[target], expected[target + ".scale"] = codes, grid
            scale_spec = specs[name.removesuffix("weight") + "weight_scale"]
            out[name] = _dist(codes, spec)
            out[name.removesuffix("weight") + "weight_scale"] = _dist(grid.float().reshape(scale_spec.shape), scale_spec)
        else:
            value = value.to(BF) if spec.dtype == "BF16" else value
            assert tuple(value.shape) == spec.shape, (name, tuple(value.shape), spec.shape)
            expected[target] = value if not target.endswith("conv1d.weight") else value.reshape(value.shape[0], -1)
            out[name] = _dist(value, spec)
    for layer in range(g.layers):
        for e in range(g.experts):
            for proj in ("gate", "up", "down"):
                item = model.experts[layer][e]
                for suffix, key in (("weight", proj), ("weight_scale", proj + ".scale"), ("weight_scale_2", proj + ".global")):
                    name = f"{PREFIX}layers.{layer}.mlp.experts.{e}.{proj}_proj.{suffix}"
                    value = item[key].reshape(1) if suffix == "weight_scale_2" else item[key]
                    out[name] = _dist(value, specs[name])
    files: dict[str, Any] = {}
    written: dict[str, dict[str, DistTensor]] = {}
    for file, group in layout(config, DENSE_FP8_COMPONENTS).items():
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        write_tensors(path, {n: out[n] for n in group}, chunk_bytes=1 << 16)
        written[file] = read_tensors(path)
        files[file] = {}
    offsets = expert_offsets(config, {f: t for f, t in written.items() if f.startswith("routed/")})
    (root / "routed" / "expert-offsets.json").write_text(json.dumps(offsets))
    (root / "config.json").write_text(json.dumps(config))
    kv = {f"layers.{layer}.k_scale": _dist(torch.tensor([s], dtype=torch.float32), TensorSpec("F32", (1,)))
          for layer, s in model.kv_scale.items()}
    (root / "kv").mkdir()
    write_tensors(root / "kv" / "k-scales.safetensors", kv, chunk_bytes=1 << 16)
    _write_router(root, g)
    from vtrino_engine.chat.template import build_byte_tokenizer
    from vtrino_engine.dist.assets import BUNDLED_CHAT_TEMPLATE

    (root / "chat_template.jinja").write_bytes(BUNDLED_CHAT_TEMPLATE.read_bytes())
    build_byte_tokenizer(root / "tokenizer.json")
    from dataclasses import asdict

    from vtrino_engine.dist.io import file_pin
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    files = {p.relative_to(root).as_posix(): file_pin(p) for p in root.rglob("*") if p.is_file()}
    manifest = {"schema_version": 2, "format": "vtrino.dist.v2", "origin": "toy", "plan_sha256": "a" * 64,
                "budget": budget,
                "routing_policy": asdict(DynamicPolicy() if policy is None else policy), "dense_fp8_components": list(DENSE_FP8_COMPONENTS),
                "materials": {}, "transformations": [], "precision_changes": {}, "files": files}
    raw = json.dumps(manifest).encode()
    (root / "vtrino-manifest.json").write_bytes(raw)
    for k, v in model.kv_scale.items():
        expected[f"kv.{k}"] = v
    return expected, hashlib.sha256(raw).hexdigest()


def _write_router(root: Path, g: Geometry) -> None:
    """P1s/D1 を配布形式で書く（D1H は配布に入れない）。48×512（P2T の固定寸法）は toy_params の値、それ以外は 0（読込形の検査専用）。

    D1 の prior は実 export と同じ 5 行（効果 4 種＋全体平均）。
    """
    from safetensors.numpy import save_file

    from vtrino_engine.p2t import EFFORTS, toy_params

    n = g.layers * g.experts
    d1_width = g.experts + len(EFFORTS) + 1
    if (g.layers, g.experts) == (48, 512):
        params = toy_params()
        p1s = {"trunk": params.p1s.trunk, "head": params.p1s.head, "bias": params.p1s.bias, "base": params.p1s.base}
        p1s_cfg = {"hash_buckets": HASH_BUCKETS, "hidden_size": int(params.p1s.trunk.shape[1]),
                   "tf_scale": params.p1s.tf_scale, "head_divisor": params.p1s.head_divisor}
        assert params.d1 is not None
        d1 = {"prior": params.d1.prior, "weights": params.d1.weights}
    else:
        p1s = {"trunk": np.zeros((HASH_BUCKETS + len(EFFORTS), 3), np.float32), "head": np.zeros((3, n), np.float32),
               "bias": np.zeros(n, np.float32), "base": np.zeros(n, np.float32)}
        p1s_cfg = {"hash_buckets": HASH_BUCKETS, "hidden_size": 3, "tf_scale": 32, "head_divisor": 512}
        d1 = {"prior": np.zeros((len(EFFORTS) + 1, g.layers, g.experts), np.float64),
              "weights": np.zeros((g.layers, d1_width, g.experts), np.float32)}
    for family, tensors, cfg in (("P1s", p1s, p1s_cfg), ("D1", d1, {})):
        d = root / "prouter" / family
        d.mkdir(parents=True)
        save_file(tensors, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"router": f"PromptRouter-{family}", "effort_vocab": list(EFFORTS),
                                                   "layers": g.layers, "experts": g.experts, **cfg}))


def test_loaded_weights_match_expected_and_forward_runs(tmp_path: Path) -> None:
    g = Geometry.toy()
    expected, sha = _write_distribution(tmp_path, g)
    loaded = load_distribution(tmp_path, manifest_sha256=sha)
    assert loaded.cfg == g
    for key, value in expected.items():
        if key.startswith("kv."):
            assert loaded.kv_scale[int(key[3:])] == value
            continue
        got = loaded.weights[key]
        assert got.dtype == value.dtype and torch.equal(got, value), key
    assert set(loaded.weights) == {k for k in expected if not k.startswith("kv.")}
    model = synthetic_model(g)
    for layer in range(g.layers):
        assert len(loaded.experts[layer]) == g.experts
        for e in (0, g.experts - 1):
            for k, v in model.experts[layer][e].items():
                assert torch.equal(loaded.experts[layer][e][k].reshape(v.shape), v), (layer, e, k)
    # 実行器で forward できる（P2T の pool は全 expert 許可、toy の寸法）。
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.model.executor import Executor
    from vtrino_engine.model.pool import TwoPhasePool

    allowed = tuple(tuple(range(g.experts)) for _ in range(g.layers))
    pool = TwoPhasePool(prefill=allowed, decide_decode=lambda _m: allowed, layers=g.layers, experts=g.experts)
    ex = Executor(ReferenceBackend(), g, loaded.weights, loaded.experts, pool, loaded.kv_scale, identity="t")
    logits = ex.forward((1, 2, 3), phase="prefill", last_only=True).logits
    assert logits.shape == (1, g.vocab) and bool(torch.isfinite(logits.float()).all())


def test_manifest_pin_mismatch_is_blocked(tmp_path: Path) -> None:
    _, sha = _write_distribution(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="manifest"):
        load_distribution(tmp_path, manifest_sha256="0" * 64)
    del sha


def _repin_distribution(root: Path) -> str:
    """意図的なpayload負例を新しい外部pinへ束縛し、内容のvalidatorまで到達させる。"""
    from vtrino_engine.dist.io import file_pin

    path = root / "vtrino-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = {p.relative_to(root).as_posix(): file_pin(p) for p in root.rglob("*") if p.is_file() and p != path}
    path.write_text(json.dumps(manifest))
    return file_pin(path)["sha256"]


def test_ngram_hash_arrays_must_match_the_formula(tmp_path: Path) -> None:
    g = Geometry.toy()
    _, sha = _write_distribution(tmp_path, g)
    path = tmp_path / "non-routed" / f"layer-{g.ple_layers[0]:03d}.safetensors"
    tensors = read_tensors(path)
    name = f"{PREFIX}layers.{g.ple_layers[0]}.ple.ple_embedding.layer_multipliers"
    # 書き直す前に全 payload を読み出しておく（reader は元 file の inode に束縛されている）。
    payloads = {n: t.read(0, t.spec.size) for n, t in tensors.items()}
    bad = {n: DistTensor(t.spec, lambda o, k, raw=payloads[n]: raw[o:o + k]) for n, t in tensors.items()}
    bad[name] = DistTensor(tensors[name].spec, lambda o, n: struct.pack("<qqq", 1, 3, 5)[o:o + n])
    path.unlink()
    write_tensors(path, bad, chunk_bytes=1 << 16)
    sha = _repin_distribution(tmp_path)
    with pytest.raises(BlockError, match="layer_multipliers"):
        load_distribution(tmp_path, manifest_sha256=sha)


def test_engine_from_distribution_requires_p2t_geometry_and_assets(tmp_path: Path) -> None:
    """Engine.from_distribution: P2T は 48 層×512 expert 固定。それ以外の配布は理由付きで BLOCK（黙って縮めない）。"""
    from vtrino_engine.engine import Engine, EngineConfig

    _, sha = _write_distribution(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="48"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))


def test_engine_from_distribution_checks_template_before_loading(tmp_path: Path) -> None:
    """配布の chat template が同梱版と違えば、重みを読む前に BLOCK する。"""
    from vtrino_engine.engine import Engine, EngineConfig

    _, sha = _write_distribution(tmp_path, Geometry.toy())
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "tokenizer.json").write_text("{}")
    sha = _repin_distribution(tmp_path)
    with pytest.raises(BlockError, match="chat.template"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))


def test_distribution_without_d1_is_blocked(tmp_path: Path) -> None:
    """配布に PromptRouter-D1 が無ければ読込みを BLOCK する（D1H 等へ黙って退避しない、E-C2 決定 4）。"""
    import shutil

    _, sha = _write_distribution(tmp_path, Geometry.toy())
    shutil.rmtree(tmp_path / "prouter" / "D1")
    sha = _repin_distribution(tmp_path)
    with pytest.raises(BlockError, match="PromptRouter-D1 "):
        load_distribution(tmp_path, manifest_sha256=sha)

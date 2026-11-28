"""E-H4c: 合成 routed（手続き生成）の配布。配布に expert を保存せず、読込み時に決定的に生成する。

- 本番の読込み（既定）では BLOCK する。opt-in（`procedural_routed=True`）の時だけ読む。
- manifest の `routed_source` は `synthetic-procedural` と明記する。本番の配布には無い。
- 小さい寸法（Geometry.toy）で検査する。実寸法（48×512、hidden 2560）の検査は host の GPU の段で行う。
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _dist, _fp8, _write_router
from vtrino_engine.backends.base import Geometry, hf_config
from vtrino_engine.backends.ngram_math import ngram_sizes
from vtrino_engine.backends.reference.loader import PREFIX, executor_name, load_distribution
from vtrino_engine.backends.reference.ops import ngram_multipliers
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.dist import layout
from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS, ngram_geometry, output_specs
from vtrino_engine.dist.io import TensorSpec, write_tensors
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.procedural import (
    PROCEDURAL_SOURCE,
    procedural_expert_bytes,
    procedural_global,
    procedural_offsets,
)
from vtrino_engine.routed.source import parse_offsets


def _expert_nbytes(hidden: int, intermediate: int) -> int:
    """1 expert の bytes 数（gate・up・down の code・scale・global の合計）。"""
    per_proj = [(intermediate, hidden), (intermediate, hidden), (hidden, intermediate)]
    return sum(o * i // 2 + o * i // 16 + 4 for o, i in per_proj)


def _write_procedural(root: Path, g: Geometry) -> str:
    """procedural の配布を書く。非 routed は `_write_distribution` と同じ契約・同じ値で書き、routed の実 file は作らず offset 表だけにする。

    `_write_distribution` は 48×512 の expert を全部 RAM に作る（約 68GB）ため、expert の loop だけを外した。
    manifest に `routed_source` を明記する。戻り値は manifest の SHA（外部 pin 用）。
    """
    model = synthetic_model(g, with_experts=False, fan_in_scaled=True)  # routed は手続き生成（procedural_expert_bytes）で読まれる。実 expert は作らない。非 routed は E-H8b の尺度（1/sqrt(fan_in)）
    config = hf_config(g)
    specs = output_specs(config, DENSE_FP8_COMPONENTS)
    table_name, _rows, _width, _ = ngram_geometry(config)
    ple = f"layers.{g.ple_layers[0]}.ple."
    out: dict[str, Any] = {}
    for name, spec in specs.items():
        if ".mlp.experts." in name or name.endswith(".weight_scale"):
            continue
        target = executor_name(name)
        if name == table_name:
            out[name] = _dist(model.weights[ple + "table"], spec)
            scale_spec = specs[name.removesuffix("weight") + "weight_scale"]
            g_value = model.weights[ple + "table.global"].reshape(1).float()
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
            if value.dtype == torch.bfloat16:
                codes, grid = _fp8(value)
            else:
                codes, grid = value, model.weights[target + ".scale"]
            out[name] = _dist(codes, spec)
            scale_spec = specs[name.removesuffix("weight") + "weight_scale"]
            out[name.removesuffix("weight") + "weight_scale"] = _dist(grid.float().reshape(scale_spec.shape), scale_spec)
        else:
            value = value.to(torch.bfloat16) if spec.dtype == "BF16" else value
            out[name] = _dist(value, spec)
    files: dict[str, Any] = {}
    for file, group in layout(config, DENSE_FP8_COMPONENTS).items():
        if file.startswith("routed/"):
            continue
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        write_tensors(path, {n: out[n] for n in group}, chunk_bytes=1 << 16)
        files[file] = {}
    (root / "routed").mkdir(parents=True, exist_ok=True)
    offsets = procedural_offsets(layers=g.layers, experts=g.experts, hidden=g.hidden, intermediate=g.intermediate)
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
                "budget": 5500, "routing_policy": asdict(DynamicPolicy()),
                "dense_fp8_components": list(DENSE_FP8_COMPONENTS), "materials": {},
                "transformations": [], "precision_changes": {}, "files": files, "routed_source": PROCEDURAL_SOURCE}
    raw = json.dumps(manifest).encode()
    (root / "vtrino-manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_procedural_bytes_are_deterministic_and_differ_per_expert() -> None:
    """同じ (層, expert) は同じ bytes。別の expert・層は別の bytes。長さは契約どおり。"""
    g = Geometry.toy()
    a = procedural_expert_bytes(layer=0, expert=0, hidden=g.hidden, intermediate=g.intermediate)
    assert a == procedural_expert_bytes(layer=0, expert=0, hidden=g.hidden, intermediate=g.intermediate)
    assert a != procedural_expert_bytes(layer=0, expert=1, hidden=g.hidden, intermediate=g.intermediate)
    assert a != procedural_expert_bytes(layer=1, expert=0, hidden=g.hidden, intermediate=g.intermediate)
    assert len(a) == _expert_nbytes(g.hidden, g.intermediate)


def test_procedural_globals_are_positive_and_scales_are_finite_e4m3() -> None:
    """global は正の有限値、block scale は NaN にならない E4M3 の code（参照の検査を通る）。"""
    g = Geometry.toy()
    raw = procedural_expert_bytes(layer=2, expert=3, hidden=g.hidden, intermediate=g.intermediate)
    inter, hid = g.intermediate, g.hidden
    off = 0
    for out, inp in ((inter, hid), (inter, hid), (hid, inter)):
        code = out * inp // 2
        scale = out * inp // 16
        off += code
        scale_codes = np.frombuffer(raw[off:off + scale], dtype=np.uint8)
        assert not np.any((scale_codes & 0x7F) == 0x7F)  # E4M3 の NaN を含まない
        off += scale
        (glob,) = struct.unpack("<f", raw[off:off + 4])
        assert np.isfinite(glob) and glob > 0
        off += 4
    assert off == len(raw)


def test_procedural_weight_rms_matches_inverse_sqrt_fan_in() -> None:
    """E-H8b の尺度: 重み RMS が 1/sqrt(fan_in) の 0.5〜2 倍に入る（実寸法 2560・640 の両方）。"""
    from vtrino_engine.routed.procedural import _E2M1_VALUES, _SCALE_HI, _SCALE_LO, _e4m3_positive

    rng = np.random.default_rng(3)
    for fan_in in (2560, 640):
        ratios = []
        for _ in range(12):
            codes = rng.integers(0, 256, size=(256, fan_in // 2), dtype=np.uint8)
            scale = rng.integers(_SCALE_LO, _SCALE_HI + 1, size=(256, fan_in // 16), dtype=np.uint8)
            lo_n, hi_n = codes & 15, codes >> 4
            sign = lambda n: np.where(n & 8, -1.0, 1.0)
            vals = np.concatenate([_E2M1_VALUES[lo_n & 7] * sign(lo_n), _E2M1_VALUES[hi_n & 7] * sign(hi_n)], axis=1)
            glob = procedural_global(fan_in, 0.75 + 0.5 * rng.random())
            w = vals.reshape(256, -1, 16) * _e4m3_positive(scale)[..., None] * glob
            ratios.append(float(np.sqrt(np.mean(w**2)) * np.sqrt(fan_in)))
        assert all(0.5 <= r <= 2.0 for r in ratios), (fan_in, ratios)


def test_procedural_residual_scale_is_bounded_in_a_real_size_layer() -> None:
    """E-H8b: 実寸法の hidden 2560・intermediate 640 の 1 expert を通した出力 RMS が入力の O(1) に収まる（発散しない）。"""
    from vtrino_engine.routed.procedural import _E2M1_VALUES, _e4m3_positive

    g_hidden, g_inter = 2560, 640
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4, g_hidden))
    raw = procedural_expert_bytes(layer=0, expert=0, hidden=g_hidden, intermediate=g_inter)

    def proj(off: int, out: int, inp: int) -> tuple[np.ndarray, int]:
        """1 射影を重み行列へ戻す（code・scale・global の順）。"""
        code = np.frombuffer(raw[off:off + out * inp // 2], dtype=np.uint8).reshape(out, inp // 2)
        off += out * inp // 2
        scale = np.frombuffer(raw[off:off + out * inp // 16], dtype=np.uint8).reshape(out, inp // 16)
        off += out * inp // 16
        (glob,) = struct.unpack("<f", raw[off:off + 4])
        off += 4
        lo_n, hi_n = code & 15, code >> 4
        sign = lambda n: np.where(n & 8, -1.0, 1.0)
        vals = np.concatenate([_E2M1_VALUES[lo_n & 7] * sign(lo_n), _E2M1_VALUES[hi_n & 7] * sign(hi_n)], axis=1)
        w = vals.reshape(out, -1, 16) * _e4m3_positive(scale)[..., None] * float(glob)
        return w.reshape(out, inp), off

    gate, off = proj(0, g_inter, g_hidden)
    up, off = proj(off, g_inter, g_hidden)
    down, off = proj(off, g_hidden, g_inter)
    assert off == len(raw)
    h = (x @ gate.T) * (x @ up.T) / (1.0 + np.exp(-(x @ gate.T)))  # SwiGLU の形（尺度の検査用）
    out = h @ down.T
    assert 0.1 < float(np.sqrt(np.mean(out**2))) < 10.0


def test_procedural_offsets_parse_with_the_routed_source_contract() -> None:
    """offset 表は routed source の検査（連続・9 tensor・file 名）を通り、各 expert の長さは生成 bytes と一致する。"""
    g = Geometry.toy()
    doc = procedural_offsets(layers=g.layers, experts=g.experts, hidden=g.hidden, intermediate=g.intermediate)
    table = parse_offsets(doc, layers=g.layers, experts=g.experts, tensors_per_expert=9)
    record = table[(1, 2)]
    assert record.size == _expert_nbytes(g.hidden, g.intermediate)
    assert len(record.tensors) == 9
    assert [t.dtype for t in record.tensors[:3]] == ["U8", "F8_E4M3", "F32"]


def test_manifest_declares_the_synthetic_source_and_writes_no_routed_files(tmp_path: Path) -> None:
    """procedural の配布: manifest に routed_source を明記し、routed/layer の実ファイルは作らない（offset 表だけ）。"""
    sha = _write_procedural(tmp_path, Geometry.toy())
    manifest = json.loads((tmp_path / "vtrino-manifest.json").read_text(encoding="utf-8"))
    assert manifest["routed_source"] == PROCEDURAL_SOURCE
    assert not list((tmp_path / "routed").glob("layer-*.safetensors"))
    assert (tmp_path / "routed" / "expert-offsets.json").exists()
    assert hashlib.sha256((tmp_path / "vtrino-manifest.json").read_bytes()).hexdigest() == sha


def test_procedural_distribution_is_blocked_unless_opted_in(tmp_path: Path) -> None:
    """既定（本番の読込み）は BLOCK する。黙って合成の expert を使わない。"""
    sha = _write_procedural(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="synthetic-procedural"):
        load_distribution(tmp_path, manifest_sha256=sha)


def test_opt_in_reads_the_generated_experts_bit_exact(tmp_path: Path) -> None:
    """opt-in の時、読んだ expert の code・global は生成 bytes と bit 一致する。"""
    g = Geometry.toy()
    sha = _write_procedural(tmp_path, g)
    loaded = load_distribution(tmp_path, manifest_sha256=sha, procedural_routed=True)
    raw = procedural_expert_bytes(layer=1, expert=2, hidden=g.hidden, intermediate=g.intermediate)
    item = loaded.experts[1][2]
    gate_n = g.intermediate * g.hidden // 2
    assert item["gate"].numpy().tobytes() == raw[:gate_n]
    glob_at = gate_n + g.intermediate * g.hidden // 16
    assert float(item["gate.global"]) == struct.unpack("<f", raw[glob_at:glob_at + 4])[0]
    assert item["down"].shape == (g.hidden, g.intermediate // 2)


def test_opt_in_is_refused_for_a_production_manifest(tmp_path: Path) -> None:
    """procedural でない配布に opt-in を付けたら BLOCK（本番の配布を合成として読まない）。"""
    from tests.test_reference_loader import _write_distribution

    _, sha = _write_distribution(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="synthetic-procedural"):
        load_distribution(tmp_path, manifest_sha256=sha, procedural_routed=True)


def test_unknown_routed_source_is_blocked(tmp_path: Path) -> None:
    """manifest の routed_source が未知の値なら BLOCK（黙って既定の読みに落とさない）。"""
    _write_procedural(tmp_path, Geometry.toy())
    path = tmp_path / "vtrino-manifest.json"
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    doc["routed_source"] = "something-else"
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    with pytest.raises(BlockError, match="routed_source"):
        load_distribution(tmp_path, manifest_sha256=hashlib.sha256(raw).hexdigest(), procedural_routed=True)


def test_engine_from_distribution_blocks_a_procedural_distribution_by_default(tmp_path: Path) -> None:
    """Engine の既定（本番の経路）は procedural の配布を BLOCK する（opt-in は検査用の引数だけ）。"""
    sha = _write_procedural(tmp_path, Geometry.toy())
    with pytest.raises(BlockError, match="synthetic-procedural"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))


def test_procedural_opt_in_still_checks_the_payload_pin(tmp_path: Path) -> None:
    """正規fixtureはopt-inで読めるが、payloadの同サイズ改変も外部pin照合でBLOCKする。"""
    sha = _write_procedural(tmp_path, Geometry.toy())
    load_distribution(tmp_path, manifest_sha256=sha, procedural_routed=True)
    path = tmp_path / "config.json"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(BlockError, match="file SHA/size mismatch: config.json"):
        load_distribution(tmp_path, manifest_sha256=sha, procedural_routed=True)


def test_dense_precision_is_validated_and_defaults_to_tf32() -> None:
    """dense の精度: 既定 tf32（E-H8 の親の決定）、ieee（0）も選べる、それ以外は BLOCK。"""
    assert TorchDeviceBackend("cpu").dense_prec == 1
    assert TorchDeviceBackend("cpu", dense_prec=0).dense_prec == 0
    with pytest.raises(BlockError, match="dense_prec"):
        TorchDeviceBackend("cpu", dense_prec=2)

"""toy材料から配布・再開・検証・BLOCKを端から端まで検査する。"""
from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_dist_contract import toy_config

from vtrino_engine.dist import build, verify
from vtrino_engine.dist.contract import TensorSpec, ngram_geometry, ngram_heads, recovery_specs, routed_specs, source_specs
from vtrino_engine.dist.io import Tensor, file_pin, json_bytes, read_json, read_tensors, write_tensors
from vtrino_engine.errors import BlockError
from vtrino_engine.ngram import MmapTable
from vtrino_engine.p2t import load_hf_d1, load_hf_p1s


def put_json(path: Path, value: dict) -> None:
    """toyの公開JSONを作る。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def memory_tensor(spec: TensorSpec, raw: bytes | None = None) -> Tensor:
    """既知の有限値を繰り返す小さいsource readerを返す。"""
    unit = {"BF16": struct.pack("<H", 0x3e00), "F8_E4M3": b"\x38", "U8": b"\x12",
            "F32": struct.pack("<f", 0.25), "F64": struct.pack("<d", 0.125), "I64": struct.pack("<q", 1)}[spec.dtype]
    data = raw if raw is not None else unit * (spec.size // len(unit))
    assert len(data) == spec.size
    return Tensor(spec, lambda o, n: data[o:o+n])


def materials(root: Path, *, config: dict | None = None, recovery_raw: dict[str, bytes] | None = None,
              components: tuple[str, ...] = ()) -> tuple[Path, str]:
    """小さい層・expert・router・表の固定材料と外部plan SHAを作る。

    `config` を渡すと寸法だけ差し替える（既定は toy_config）。`recovery_raw` は recovery の tensor 名→raw payload で、
    既定の単一値を上書きする（FP8 code と BF16 scale の決定的な値など）。`components` は dense FP8 変種の成分（既定は空）。
    """
    c = toy_config() if config is None else config
    paths = {k: root/k for k in ("recovery", "routed", "source", "router", "decode_router", "calibration", "assets")}
    for p in paths.values():
        p.mkdir(parents=True)
    put_json(paths["source"] / "config.json", c)
    for role, specs in (("recovery", recovery_specs(c, components)), ("routed", routed_specs(c))):
        raw = recovery_raw or {} if role == "recovery" else {}
        write_tensors(paths[role] / "model.safetensors", {n: memory_tensor(s, raw.get(n)) for n, s in specs.items()}, chunk_bytes=8192)
        put_json(paths[role] / "model.safetensors.index.json", {"weight_map": {n: "model.safetensors" for n in specs},
                                                                 "metadata": {"total_size": sum(s.size for s in specs.values())}})
    key, _, _, _ = ngram_geometry(c)
    src = {n: s for n, s in source_specs(c).items() if ".ngram" in n}
    sizes, offsets = ngram_heads(c)
    raw = {key.removesuffix("ngram_embedding.weight") + "ngram_heads_vocab_sizes": struct.pack("<"+"q"*len(sizes), *sizes),
           key.removesuffix("ngram_embedding.weight") + "ngram_heads_offsets": struct.pack("<"+"q"*len(offsets), *offsets)}
    src_tensors = {n: memory_tensor(s, raw.get(n)) for n, s in src.items()}
    for n, t in list(src_tensors.items()):
        if ".shard_" in n:
            part = int(n.split(".shard_")[1].split(".")[0])
            src_tensors[n] = memory_tensor(t.spec, bytes([0x30+part])*t.spec.size)
    write_tensors(paths["source"] / "model.safetensors", src_tensors, chunk_bytes=7)
    put_json(paths["source"] / "model.safetensors.index.json", {"weight_map": {n: "model.safetensors" for n in src},
                                                               "metadata": {"total_size": sum(s.size for s in src.values())}})
    router = {"prefill.trunk": TensorSpec("F32", (12, 3)), "prefill.head": TensorSpec("F32", (3, 4)),
              "prefill.bias": TensorSpec("F32", (4,)), "prefill.base": TensorSpec("F32", (4,)),
              "decode.prior": TensorSpec("F64", (4, 2, 2)), "decode.weights": TensorSpec("F32", (2, 10, 2))}
    write_tensors(paths["router"] / "model.safetensors", {n: memory_tensor(s) for n, s in router.items()}, chunk_bytes=7)
    common = {"layers": 2, "experts": 2, "effort_vocab": ["low", "medium", "non-thinking", "xhigh"]}
    pc = common | {"router": "PromptRouter-P1s", "hash_buckets": 8, "hidden_size": 3, "tf_scale": 32, "head_divisor": 512}
    dc = common | {"router": "PromptRouter-D1H", "feature_width": 10, "beta": 0.6}
    put_json(paths["router"] / "router_config.json", {"schema_version": "vtrino.train.gb2-combined-router.v1",
        "budget": 2, "family": {"prefill": "P1s", "decode": "D1H"}, "config": {"prefill_config": pc, "decode_config": dc}})
    # decode の材料は PromptRouter-D1 の export（prior F64 [5,L,E]・weights F32 [L,E+5,E]）。combined の decode（D1H）は使わない。
    t = c["text_config"]
    d1_width = t["num_experts"] + 4 + 1
    d1 = {"prior": TensorSpec("F64", (5, t["num_hidden_layers"], t["num_experts"])),
          "weights": TensorSpec("F32", (t["num_hidden_layers"], d1_width, t["num_experts"]))}
    write_tensors(paths["decode_router"] / "model.safetensors", {n: memory_tensor(s) for n, s in d1.items()}, chunk_bytes=7)
    put_json(paths["decode_router"] / "config.json", {"router": "PromptRouter-D1", "layers": t["num_hidden_layers"],
        "experts": t["num_experts"], "effort_vocab": ["low", "medium", "non-thinking", "xhigh"], "budget": 8154, "minimum_k": 10})
    stats = {"count": 16, "amax": 1.0, "p999": 1.0, "p9999": 1.0, "histogram": [[0x3f80, 16]]}
    artifact = {"schema": "vtrino.train.k-calibration.v1", "model_identity": {k: "a"*64 for k in ("checkpoint", "p2t", "weight")},
                "input_sha256": "b"*64, "expected_rows": 1, "kv_heads": 1, "head_dim": 16,
                "population": "student-post-rope-BF16-main-K;no-indexer;no-replay", "rule": "amax/448-FP32;all-zero=1",
                "layers": [{"layer": i, "rows": 1, "statistics": stats, "k_scale": float(np.float32(1/448))}
                                       for i, kind in enumerate(c["text_config"]["layer_types"]) if kind == "full_attention"]}
    artifact["sha256"] = hashlib.sha256(json_bytes(artifact)).hexdigest()
    # toy校正も実configのhead_dimと一致させる。
    artifact["head_dim"] = 64
    for row in artifact["layers"]:
        row["statistics"] = stats | {"count": 64, "histogram": [[0x3f80, 64]]}
    artifact["sha256"] = hashlib.sha256(json_bytes({k:v for k,v in artifact.items() if k != "sha256"})).hexdigest()
    put_json(paths["calibration"] / "k-calibration.json", artifact)
    for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        put_json(paths["assets"] / n, {"toy": True})
    for n in ("chat_template.jinja", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "README.md"):
        (paths["assets"] / n).write_text("toy: 公開しない\n")
    plan = {"schema_version": 1, "origin": "toy", "budget": 2, "dense_fp8_components": list(components),
            "materials": {role: {"root": str(path), "repo_id": "toy/"+role, "revision": "a"*40,
                                  "files": {p.name: file_pin(p) for p in sorted(path.iterdir())}} for role, path in paths.items()}}
    plan_path = root / "plan.json"
    put_json(plan_path, plan)
    return plan_path, file_pin(plan_path)["sha256"]


def test_build_verify_loaders_expert_bytes_resume(tmp_path: Path) -> None:
    """build→verify→A/C loaderとexpert単位byte一致、完了file再利用を確認する。"""
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    result = build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    assert result["origin"] == "toy"
    manifest_sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    assert verify(out, manifest_sha256=manifest_sha)["origin"] == "toy"
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    build(plan, expected_sha256=digest, output=out, buffer_bytes=11)
    assert before == {p:p.stat().st_mtime_ns for p in before}
    assert load_hf_p1s(out / "prouter/P1s", expected_layers=2, expected_experts=2, expected_buckets=8).head.shape == (3, 4)
    d1 = load_hf_d1(out / "prouter/D1", expected_layers=2, expected_experts=2)
    assert d1.prior.shape == (5, 2, 2) and d1.weights.shape == (2, 2 + 4 + 1, 2)
    with pytest.raises(ValueError):
        load_hf_p1s(out / "prouter/P1s")
    with MmapTable(out / "ngram/ngram-manifest.json", cache_bytes=0, max_lookup_rows=12) as table:
        assert table.scale == 0.125
        assert table.read_segment(0, 12) == b"\x30"*48 + b"\x31"*48
    offsets = read_json(out / "routed/expert-offsets.json")
    original = read_tensors(tmp_path / "inputs/routed/model.safetensors")
    for expert in offsets["experts"]:
        path = out / expert["file"]
        with path.open("rb") as stream:
            payload = bytearray()
            for row in expert["tensors"]:
                stream.seek(row["offset"])
                raw = stream.read(row["size"])
                assert raw == original[row["name"]].read(0, row["size"])
                payload.extend(raw)
            stream.seek(expert["offset"])
            assert stream.read(expert["size"]) == payload
    cli = subprocess.run([sys.executable, "-m", "vtrino_engine.dist.verify", str(out), "--manifest-sha256", manifest_sha],
                         text=True, capture_output=True, check=False)
    assert cli.returncode == 0, cli.stderr
    cli_build = subprocess.run([sys.executable, "-m", "vtrino_engine.dist.build", "--plan", str(plan),
                                "--plan-sha256", digest, "--output", str(out), "--buffer-bytes", "7"],
                               text=True, capture_output=True, check=False)
    assert cli_build.returncode == 0, cli_build.stderr


def test_partial_resume_and_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """中断済みfileを再実行しない。完了fileの改変は上書きせず拒否する。"""
    from vtrino_engine import dist
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    real_write = dist.write_tensors
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("toy中断")
        real_write(*args, **kwargs)
    monkeypatch.setattr(dist, "write_tensors", interrupt)
    with pytest.raises(RuntimeError, match="中断"):
        build(plan, expected_sha256=digest, output=out)
    completed = {p:p.stat().st_mtime_ns for p in out.rglob("*.safetensors") if not p.name.endswith("partial")}
    assert completed
    monkeypatch.setattr(dist, "write_tensors", real_write)
    build(plan, expected_sha256=digest, output=out)
    assert all(p.stat().st_mtime_ns == time for p, time in completed.items())
    first = next(iter(completed))
    first.write_bytes(first.read_bytes()[:-1])
    with pytest.raises(BlockError, match="completed file SHA mismatch"):
        build(plan, expected_sha256=digest, output=out)


@pytest.mark.parametrize("case", ["plan_sha", "source_sha", "revision", "missing", "extra", "shape", "dtype", "gate_up", "gdn"])
def test_build_blocks(tmp_path: Path, case: str) -> None:
    """材料bindingと各tensor契約の不一致を拒否する。"""
    plan, digest = materials(tmp_path / "inputs")
    value = read_json(plan)
    if case == "plan_sha":
        digest = "0"*64
    elif case in ("source_sha", "revision"):
        if case == "source_sha":
            value["materials"]["source"]["files"]["config.json"]["sha256"] = "0"*64
        else:
            value["materials"]["source"]["revision"] = "main"
        put_json(plan, value)
        digest = file_pin(plan)["sha256"]
    elif case == "gdn":
        config_path = tmp_path / "inputs/source/config.json"
        c = read_json(config_path)
        c["text_config"]["layer_types"][0] = "linear_attention"
        put_json(config_path, c)
        value["materials"]["source"]["files"]["config.json"] = file_pin(config_path)
        put_json(plan, value)
        digest = file_pin(plan)["sha256"]
    else:
        path = tmp_path / "inputs/routed/model.safetensors"
        tensors = read_tensors(path)
        # readerのsourceを書き換える前に、小さいtoyだけを明示copyする。
        tensors = {n: memory_tensor(t.spec, t.read(0, t.spec.size)) for n,t in tensors.items()}
        name = next(n for n in tensors if n.endswith("gate_proj.weight_scale_2"))
        if case == "missing":
            tensors.pop(name)
        elif case == "extra":
            tensors["unknown"] = memory_tensor(TensorSpec("F32", (1,)))
        elif case == "shape":
            tensors[name] = memory_tensor(TensorSpec("F32", (2,)))
        elif case == "dtype":
            tensors[name] = memory_tensor(TensorSpec("BF16", (1,)))
        elif case == "gate_up":
            tensors[name] = memory_tensor(TensorSpec("F32", (1,)), struct.pack("<f", 0.5))
        path.unlink()
        write_tensors(path, tensors, chunk_bytes=8192)
        value["materials"]["routed"]["files"]["model.safetensors"] = file_pin(path)
        put_json(plan, value)
        digest = file_pin(plan)["sha256"]
    with pytest.raises((BlockError, ValueError)):
        build(plan, expected_sha256=digest, output=tmp_path / "out")


@pytest.mark.parametrize("case", ["sha", "index", "offset", "extra", "kv", "ngram", "router"])
def test_verify_blocks_even_rehashed(tmp_path: Path, case: str) -> None:
    """manifest再hashだけでは意味契約の改変を通さない。"""
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out)
    names = {"sha": "config.json", "index": "model.safetensors.index.json", "offset": "routed/expert-offsets.json",
             "extra": "unexpected", "kv": "kv/k-calibration.json", "ngram": "ngram/ngram-manifest.json",
             "router": "prouter/P1s/config.json"}
    name = names[case]
    path = out / name
    if case == "extra":
        path.write_bytes(b"extra")
    elif case == "sha":
        path.write_bytes(path.read_bytes()+b" ")
    else:
        data = read_json(path)
        if case == "index":
            data["weight_map"].pop(next(iter(data["weight_map"])))
        elif case == "offset":
            data["experts"][0]["offset"] += 1
        elif case == "kv":
            data["layers"][0]["k_scale"] = 1.0
        elif case == "ngram":
            data["rows"] += 1
        elif case == "router":
            data["experts"] = 3
        put_json(path, data)
        manifest = read_json(out / "vtrino-manifest.json")
        manifest["files"][name] = file_pin(path)
        put_json(out / "vtrino-manifest.json", manifest)
    with pytest.raises((BlockError, ValueError)):
        verify(out, manifest_sha256=file_pin(out / "vtrino-manifest.json")["sha256"])

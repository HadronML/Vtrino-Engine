"""ローカルのrevision/SHA固定材料から、再開可能な配布物を作り検証する。"""
from __future__ import annotations

import concurrent.futures
import os
import re
import struct
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from vtrino_engine.dist.assets import check_chat_template
from vtrino_engine.dist.calibration import validate_calibration
from vtrino_engine.dist.contract import (
    DENSE_FP8_COMPONENTS,
    TensorSpec,
    ngram_geometry,
    ngram_heads,
    normalize_components,
    output_specs,
    precision_changes,
    recovery_specs,
    require_runtime,
    routed_specs,
    runtime_config,
    source_specs,
    text,
)
from vtrino_engine.dist.io import (
    CHUNK,
    Tensor,
    concatenate,
    file_pin,
    json_bytes,
    read_json,
    read_tensors,
    safe_path,
    tensor_header,
    widen_bf16,
    write_tensors,
)
from vtrino_engine.dist.precision import scale_bits_exact
from vtrino_engine.errors import BlockError
from vtrino_engine.ngram import MmapTable
from vtrino_engine.p2t import load_hf_d1, load_hf_p1s

ASSETS = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
          "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "README.md"}  # 材料（assets）の file の集合（元 plan の pin と同じ）
# E-H19: 配布に写すのはこの部分だけ。NOTICE とライセンスは engine 同梱（`assets.RELEASE_FILES`）、README（model card）と
# THIRD_PARTY_NOTICES（engine のコードの通知）は配布の manifest に入れない。
EMITTED_ASSETS = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"}
ROLES = {"source", "recovery", "routed", "router", "decode_router", "calibration", "assets"}
# 最終リリースの Recovery（step 155 のマージ・dense FP8・262144 serving 封印）。2026-11-13 upload・全 file readback 済み。
# 旧 identity 世代（4f2c963e…）は最終ではないため使わない。
FINAL_RECOVERY_REVISION: str | None = "9de7705bb3046b366944de2d3e327652302a9a5e"
PINS: dict[str, tuple[str, str | None]] = {
    "source": ("Qwen/Qwen3.8-Flash-Next-FP8", "970c569adaca6b35532111fd6b27351b2baefe50"),
    "routed": ("brulee-1/Qwen3.8-Flash-Next-self-mse-nvfp4-cache-v1", "8eb273f44ed1e35d025e5a3e60649acb23cd7026"),
    "recovery": ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION),
    "router": ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION),
    # decode の PromptRouter-D1 export。hf-prouter/pins.json と同じ固定revision。
    "decode_router": ("HadronML/PromptRouter-D1", "da254c3236bad0f07ce866db59ce283c92c3f9ce"),
    # E-H15-4 判断 8: K 校正と配布の assets は元 plan（s4a/dist-plan.json）と同じ Recovery repo の同じ revision。
    "calibration": ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION),
    "assets": ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION),
}
FORMAT = "vtrino.dist.v2"


def pinned_drafter_identity() -> tuple[str, str]:
    """既存学習済みdrafterの固定来歴。Engine形式への実再梱包・実機資格とは分離する。"""
    if DRAFTER_PIN is None:
        raise BlockError("BLOCK pinned DFlash2 drafter revision not fixed (production distribution cannot be verified)")
    return DRAFTER_PIN


DRAFTER_PIN: tuple[str, str] | None = ("HadronML/Vtrino-V1-Flash-Recovery-Checkpoints", "711b499284f9ba64b940945db99aed18021a5bc3")


def pinned_identity(role: str) -> tuple[str, str]:
    """production の固定来歴を返す。revision が未確定の role は BLOCK（黙って古い値を使わない）。"""
    repo, revision = PINS[role]
    if revision is None:
        raise BlockError(f"BLOCK pinned material revision not fixed: {role}")
    return repo, revision


class StrictModel(BaseModel):
    """公開I/Oの未知key・暗黙型変換を拒否する。"""

    model_config = ConfigDict(extra="forbid", strict=True)


class Pin(StrictModel):
    """実fileのsize/SHA。"""

    size: int = Field(ge=0)
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class Material(StrictModel):
    """認証なしのローカル材料。repo_id/revisionは来歴でありdownloadしない。"""

    root: str
    repo_id: str = Field(min_length=1)
    revision: str = Field(pattern="^[0-9a-f]{40}$")
    files: dict[str, Pin]
    _identities: dict[str, tuple[int, int, int, int, int]] = PrivateAttr(default_factory=dict)


class BuildPlan(StrictModel):
    """外部SHAに束縛する明示的材料allowlist。

    `dense_fp8_components` は配布の dense FP8 変種の成分（空は変種なし）。必須（旧 plan を黙って既定値で通さない）。
    """

    schema_version: Literal[1]
    origin: Literal["production", "toy"]
    budget: int = Field(gt=0)
    dense_fp8_components: list[str]
    materials: dict[str, Material]
    drafter: dict[str, Any] | None = None

    def components(self) -> tuple[str, ...]:
        """検査済みの成分集合（昇順）。"""
        return normalize_components(self.dense_fp8_components)


def _plan(path: Path, expected_sha256: str) -> BuildPlan:
    """plan自身を外部SHAへ束縛し、productionの固定来歴と全成分の要求も検査する。"""
    if re.fullmatch("[0-9a-f]{64}", expected_sha256) is None or file_pin(path)["sha256"] != expected_sha256:
        raise BlockError("external plan SHA mismatch")
    plan = BuildPlan.model_validate(read_json(path))
    plan.components()
    expected_roles = ROLES | ({"drafter"} if plan.drafter is not None else set())
    if set(plan.materials) != expected_roles:
        raise BlockError("missing or extra material roles")
    if plan.drafter is not None:
        from vtrino_engine.dist.drafter_manifest import normalize_drafter_item

        item = normalize_drafter_item(plan.drafter)
        material = plan.materials["drafter"]
        if (material.repo_id, material.revision) != (item["repo_id"], item["revision"]):
            raise BlockError("BLOCK drafter material identity mismatch")
        if plan.origin == "production" and (material.repo_id, material.revision) != pinned_drafter_identity():
            raise BlockError("BLOCK production drafter material identity mismatch")
    if plan.origin == "production":
        if set(plan.dense_fp8_components) != set(DENSE_FP8_COMPONENTS):
            raise BlockError("production dense FP8 requires all three components (lm_head, in_proj_z, hc_low_rank)")
        for role in PINS:
            repo, revision = pinned_identity(role)
            m = plan.materials[role]
            if (m.repo_id, m.revision) != (repo, revision):
                raise BlockError(f"pinned material revision mismatch: {role}")
    for m in plan.materials.values():
        if not m.files or len(m.files) > 4096:
            raise BlockError("material file allowlist limit exceeded or file missing")
        for name in m.files:
            safe_path(Path(m.root), name)
    return plan



def _stamp(value: os.stat_result) -> tuple[int, int, int, int, int]:
    """公開材料のinode/変更世代を固定する。"""
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _verify_inputs(plan: BuildPlan) -> None:
    """構造gate後に全材料をhashする。GDN既知BLOCKのために巨大payloadを読まない。"""
    for role, material in plan.materials.items():
        for name, pin in material.files.items():
            path = safe_path(Path(material.root), name)
            before = path.stat()
            if file_pin(path) != pin.model_dump():
                raise BlockError(f"material SHA/size mismatch: {role}/{name}")
            after = path.stat()
            if _stamp(before) != _stamp(after):
                raise BlockError("material file changed during SHA check")
            material._identities[name] = _stamp(after)


def _path(plan: BuildPlan, role: str, name: str) -> Path:
    """allowlistに存在する公開fileだけを参照する。"""
    m = plan.materials[role]
    if name not in m.files:
        raise BlockError(f"material file missing: {role}/{name}")
    path = safe_path(Path(m.root), name)
    if name in m._identities and _stamp(path.stat()) != m._identities[name]:
        raise BlockError("material file changed after SHA check")
    return path


def _read_set(plan: BuildPlan, role: str, expected: dict[str, TensorSpec], *, subset: bool = False) -> dict[str, Tensor]:
    """index/headerの完全集合とgeometryを検査する。sourceだけ必要shardのsubsetを許す。"""
    m = plan.materials[role]
    index_names = [n for n in m.files if n.endswith("safetensors.index.json")]
    if len(index_names) != 1:
        raise BlockError(f"exactly one material index is required: {role}")
    index = read_json(_path(plan, role, index_names[0]))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or any(not isinstance(v, str) for v in weight_map.values()):
        raise BlockError("invalid material index weight_map")
    out: dict[str, Tensor] = {}
    mapping: dict[str, str] = {}
    for name in sorted(n for n in m.files if n.endswith(".safetensors")):
        for key, tensor in read_tensors(_path(plan, role, name), expected_identity=m._identities[name]).items():
            if key in mapping or weight_map.get(key) != name:
                raise BlockError("duplicate material tensor or index mismatch")
            mapping[key] = name
            if key not in expected:
                # full source indexに明示されるscope外だけを許可。未知text tensorは不可。
                if subset and key.startswith(("mtp.", "model.visual.")):
                    continue
                raise BlockError(f"extra material parameter: {key}")
            if tensor.spec != expected[key]:
                raise BlockError(f"material parameter shape/dtype mismatch: {key}")
            out[key] = tensor
    wanted_map = {n:f for n,f in weight_map.items() if f in m.files and f.endswith(".safetensors")}
    if mapping != wanted_map:
        raise BlockError("material index and full-header coverage mismatch")
    if not subset and set(out) != set(expected):
        raise BlockError(f"missing or extra material parameters: {role}")
    if not subset and set(weight_map) != set(expected):
        raise BlockError(f"missing or extra material index parameters: {role}")
    if not subset and index.get("metadata", {}).get("total_size") != sum(s.size for s in expected.values()):
        raise BlockError("material index total_size mismatch")
    return out


def _check_specs(tensors: dict[str, Tensor], expected: dict[str, TensorSpec]) -> None:
    """入力/outputどちらも名前だけでなくshape/dtypeをexact照合する。"""
    if {n:t.spec for n,t in tensors.items()} != expected:
        raise BlockError("parameter set, shape, or dtype missing, extra, or mismatched")


def _gate_up(tensors: dict[str, Tensor]) -> None:
    """vLLMがgate globalを共用する前提を全expertで検査する。"""
    for name, t in tensors.items():
        if ".mlp.experts." in name and name.endswith(".gate_proj.weight_scale_2"):
            other = tensors[name.removesuffix("gate_proj.weight_scale_2") + "up_proj.weight_scale_2"]
            value = t.read(0, 4)
            if value != other.read(0, 4) or not np.isfinite(struct.unpack("<f", value)[0]) or struct.unpack("<f", value)[0] <= 0:
                raise BlockError("NVFP4 gate/up global scale mismatch, non-finite, or non-positive")
        elif ".mlp.experts." in name and name.endswith(".down_proj.weight_scale_2"):
            value = struct.unpack("<f", t.read(0, 4))[0]
            if not np.isfinite(value) or value <= 0:
                raise BlockError("NVFP4 down global scale non-finite or non-positive")


def _hash_arrays(tensors: dict[str, Tensor], config: dict[str, Any]) -> None:
    """PLEの行番地配列がconfig由来の素数列/prefix和と一致することを検査する。"""
    sizes, offsets = ngram_heads(config)
    key = ngram_geometry(config)[0].removesuffix("ngram_embedding.weight")
    for suffix, values in (("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", offsets)):
        t = tensors[key+suffix]
        if t.read(0, t.spec.size) != struct.pack("<" + "q"*len(values), *values):
            raise BlockError("PLE hash array values do not match the row addresses derived from config")


def layout(config: dict[str, Any], components: tuple[str, ...] = ()) -> dict[str, dict[str, TensorSpec]]:
    """non-routed層別、expert連続のrouted層別、N-gram1fileへ決定的に分ける。"""
    specs = output_specs(config, components)
    out: dict[str, dict[str, TensorSpec]] = {}
    key = ngram_geometry(config)[0]
    nk = {key, key.removesuffix("weight") + "weight_scale"}
    for name, spec in sorted(specs.items()):
        match = re.search(r"\.layers\.(\d+)\.", name)
        if name in nk:
            file = "ngram/ngram.safetensors"
        elif ".mlp.experts." in name:
            continue
        else:
            file = f"non-routed/layer-{int(match[1]):03d}.safetensors" if match else "non-routed/global.safetensors"
        out.setdefault(file, {})[name] = spec
    t = text(config)
    for layer in range(t["num_hidden_layers"]):
        file = f"routed/layer-{layer:03d}.safetensors"
        selected: dict[str, TensorSpec] = {}
        for expert in range(t["num_experts"]):
            for proj in ("gate", "up", "down"):
                for suffix in ("weight", "weight_scale", "weight_scale_2"):
                    name = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.{suffix}"
                    selected[name] = specs[name]
        out[file] = selected
    return out


def expert_offsets(config: dict[str, Any], tensors: dict[str, dict[str, Tensor]]) -> dict[str, Any]:
    """実headerから絶対byte offsetを再計算する（部品BのCPU/NVMe読出し契約）。"""
    records = []
    t = text(config)
    for layer in range(t["num_hidden_layers"]):
        file = f"routed/layer-{layer:03d}.safetensors"
        rows = tensors[file]
        for expert in range(t["num_experts"]):
            pre = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            selected = [(n,r) for n,r in rows.items() if n.startswith(pre)]
            if len(selected) != 9:
                raise BlockError("per-expert 9-tensor coverage mismatch")
            ordered = sorted(selected, key=lambda row: row[1].file_offset)
            begin = ordered[0][1].file_offset
            cursor = begin
            entries = []
            for name, tensor in ordered:
                if tensor.file_offset != cursor:
                    raise BlockError("expert tensors are not contiguous")
                entries.append({"name": name, "offset": cursor, "size": tensor.spec.size,
                                "dtype": tensor.spec.dtype, "shape": list(tensor.spec.shape)})
                cursor += tensor.spec.size
            records.append({"layer": layer, "expert": expert, "file": file, "offset": begin,
                            "size": cursor-begin, "tensors": entries})
    return {"schema_version": 1, "offset_origin": "file-start", "experts": records}


def _router_parts(plan: BuildPlan, config: dict[str, Any], *, max_router_bytes: int) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any]]:
    """prefill（P1s）は最終 combined router の prefix を外して取り、decode（D1）は PromptRouter-D1 export（decode_router）から取る。

    学習側 combined router の decode 部分（D1H）は配布に入れない。D1 は export の config・形・dtype・有限性・SHA を検査する。
    """
    rc = read_json(_path(plan, "router", "router_config.json"))
    if (rc.get("schema_version") != "vtrino.train.gb2-combined-router.v1"
            or rc.get("family", {}).get("prefill") != "P1s"
            or type(rc.get("budget")) is not int
            or (rc["budget"] != plan.budget and not (plan.origin == "production" and rc["budget"] == 6300 and plan.budget == 5500))):
        raise BlockError("final combined router prefill family/budget/schema mismatch")
    data = read_tensors(_path(plan, "router", "model.safetensors"),
                        expected_identity=plan.materials["router"]._identities["model.safetensors"])
    if sum(t.spec.size for t in data.values()) > max_router_bytes:
        raise BlockError("router load payload limit exceeded")
    out: dict[str, dict[str, Tensor]] = {}
    configs: dict[str, Any] = {}
    t = text(config)
    values = {n.removeprefix("prefill."): v for n, v in data.items() if n.startswith("prefill.")}
    if set(values) != {"trunk", "head", "bias", "base"}:
        raise BlockError("combined router prefill tensors missing or extra")
    cfg = rc.get("config", {}).get("prefill_config")
    if (not isinstance(cfg, dict) or cfg.get("router") != "PromptRouter-P1s"
            or cfg.get("layers") != t["num_hidden_layers"] or cfg.get("experts") != t["num_experts"]):
        raise BlockError("combined router prefill config does not match the model")
    configs["prouter/P1s/config.json"] = {**cfg, "budget": plan.budget}
    out["prouter/P1s/model.safetensors"] = values
    # 学習側 combined router の decode 部分（prefix "decode."）は捨てる。それ以外の tensor は許さない。
    extra = {n for n in data if not n.startswith(("prefill.", "decode."))}
    if extra:
        raise BlockError("extra combined router tensor outside prefill/decode")
    if plan.origin == "production":
        from vtrino_engine.dist.router_digest import check_combined_router

        check_combined_router(data, rc, layers=t["num_hidden_layers"], experts=t["num_experts"])
    return out, configs


def _decode_router_parts(plan: BuildPlan, config: dict[str, Any], *, max_router_bytes: int) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any]]:
    """decode の PromptRouter-D1 export を、config・形・dtype・有限性の検査付きで取り込む（prouter/D1 へ写す）。

    export の model.safetensors は prior（F64 [5,L,E]）と weights（F32 [L,E+5,E]）だけを持つこと、config は router 名・
    layers/experts・効果語彙が一致すること、plan の pin（size/SHA）と一致することを要求する。D1H の名前は受理しない。
    """
    cfg = read_json(_path(plan, "decode_router", "config.json"))
    t = text(config)
    if cfg.get("router") == "PromptRouter-D1H":
        raise BlockError("decode router is PromptRouter-D1H (legacy); the distribution accepts PromptRouter-D1 only")
    if (cfg.get("router") != "PromptRouter-D1" or cfg.get("layers") != t["num_hidden_layers"]
            or cfg.get("experts") != t["num_experts"] or cfg.get("effort_vocab") != ["low", "medium", "non-thinking", "xhigh"]):
        raise BlockError("PromptRouter-D1 config does not match the model (router/layers/experts/effort_vocab)")
    if cfg.get("budget") != 8154 or cfg.get("minimum_k") != 10:
        raise BlockError("PromptRouter-D1 training budget/minimum_k does not match the fixed values (8154/10)")
    data = read_tensors(_path(plan, "decode_router", "model.safetensors"),
                        expected_identity=plan.materials["decode_router"]._identities["model.safetensors"])
    if sum(v.spec.size for v in data.values()) > max_router_bytes:
        raise BlockError("decode router load payload limit exceeded")
    width = t["num_experts"] + len(cfg["effort_vocab"]) + 1
    expected = {"prior": TensorSpec("F64", (len(cfg["effort_vocab"]) + 1, t["num_hidden_layers"], t["num_experts"])),
                "weights": TensorSpec("F32", (t["num_hidden_layers"], width, t["num_experts"]))}
    if set(data) != set(expected) or any(data[k].spec != v for k, v in expected.items()):
        raise BlockError("PromptRouter-D1 tensor set, shape, or dtype does not match the expectation")
    for tensor in data.values():
        dtype = np.float64 if tensor.spec.dtype == "F64" else np.float32
        for offset in range(0, tensor.spec.size, CHUNK):
            if not np.isfinite(np.frombuffer(tensor.read(offset, min(CHUNK, tensor.spec.size - offset)), dtype=dtype)).all():
                raise BlockError("non-finite value in PromptRouter-D1")
    out = {"prouter/D1/model.safetensors": dict(data)}
    configs = {"prouter/D1/config.json": {**cfg, "budget": plan.budget}}
    return out, configs


def _prepare(plan: BuildPlan, config: dict[str, Any], *, max_router_bytes: int) -> tuple[dict[str, Tensor], dict[str, dict[str, Tensor]], dict[str, Any]]:
    """全材料検査後にだけ、copy/widen/連結readerを構築する。

    FP8 の code は評価 snapshot と同じ値（FP8 のまま）で保存する。scale は BF16 から F32 へ厳密拡張する（値は変えない）。
    """
    comps = plan.components()
    recovery = _read_set(plan, "recovery", recovery_specs(config, comps))
    routed = _read_set(plan, "routed", routed_specs(config))
    _gate_up(routed)
    source = _read_set(plan, "source", source_specs(config), subset=True)
    needed = {n for n in source_specs(config) if ".ngram" in n}
    if not needed <= source.keys():
        raise BlockError("source N-gram shard/hash array missing")
    _hash_arrays(source, config)
    tensors: dict[str, Tensor] = dict(routed)
    for name, tensor in recovery.items():
        if name.endswith(".weight_scale_inv"):
            a, b = tensor.spec.shape
            tensors[name.removesuffix("_inv")] = widen_bf16(tensor, (a, 1, b, 1))
        else:
            tensors[name] = tensor
    key, rows, width, parts = ngram_geometry(config)
    pre = key.removesuffix("weight")
    shards = [source[pre+f"shard_{i}.weight"] for i in range(parts)]
    tensors[key] = concatenate(shards, TensorSpec("F8_E4M3", (rows, width)))
    tensors[pre+"weight_scale"] = widen_bf16(source[pre+"weight_scale"], (1,))
    for name, tensor in source.items():
        if name.endswith(("ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            tensors[name] = tensor
    _check_specs(tensors, output_specs(config, comps))
    routers, router_configs = _router_parts(plan, config, max_router_bytes=max_router_bytes)
    d1_tensors, d1_configs = _decode_router_parts(plan, config, max_router_bytes=max_router_bytes)
    routers.update(d1_tensors)
    router_configs.update(d1_configs)
    return tensors, routers, router_configs



def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    """自分の小さいstateだけをatomic更新する。"""
    temp = safe_path(path.parent, path.name+".partial")
    if temp.exists():
        temp.unlink()
    with temp.open("xb") as f:
        f.write(json_bytes(data))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class Writer:
    """file単位のSHA完了印。出力treeとは別にstateを保存する。"""

    def __init__(self, output: Path, plan_sha256: str) -> None:
        self.output = output.absolute()
        self.state_path = safe_path(self.output.parent, self.output.name+".build-state.json")
        self.state: dict[str, Any] = {"schema_version": 1, "plan_sha256": plan_sha256, "files": {}}
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if (set(self.state) != {"schema_version", "plan_sha256", "files"} or self.state["schema_version"] != 1
                    or self.state["plan_sha256"] != plan_sha256 or not isinstance(self.state["files"], dict)):
                raise BlockError("resume state/plan binding mismatch")
            for name, pin in self.state["files"].items():
                if file_pin(safe_path(self.output, name)) != pin:
                    raise BlockError("completed file SHA mismatch; not overwritten")
        elif self.output.exists() and any(self.output.iterdir()):
            raise BlockError("do not write to a non-empty output without state")
        self.output.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.state_path, self.state)

    def emit(self, name: str, producer: Callable[[Path], None]) -> None:
        """完了fileを再利用し、未完了fileは安全なpartialから書く。"""
        path = safe_path(self.output, name)
        if name in self.state["files"]:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = safe_path(self.output, name+".partial")
        if temp.exists():
            temp.unlink()
        producer(temp)
        pin = file_pin(temp)
        if path.exists():
            # rename直後・完了印前のcrashでも、生成結果とexact一致なら採用可能。
            if file_pin(path) != pin:
                raise BlockError("existing unrecorded output file does not match the generated value")
            temp.unlink()
        else:
            os.replace(temp, path)
        self.state["files"][name] = pin
        _atomic_json(self.state_path, self.state)

    def document(self, name: str, data: dict[str, Any]) -> None:
        """決定的な小JSONを再開可能に保存する。"""
        def producer(path: Path) -> None:
            path.write_bytes(json_bytes(data))
        self.emit(name, producer)


def _copy(source: Path, target: Path, *, buffer_bytes: int) -> None:
    """文書/tokenizerも巨大な一括readをしない。"""
    from vtrino_engine.dist.io import _open
    with _open(source) as src, target.open("xb") as dst:
        while raw := src.read(buffer_bytes):
            dst.write(raw)
        dst.flush()
        os.fsync(dst.fileno())


def _read_memory(offset: int, count: int, *, raw: bytes) -> bytes:
    """小さいscalarだけを所有byteから読む。"""
    return raw[offset:offset+count]


def _produce_tensors(path: Path, *, tensors: dict[str, Tensor], chunk_bytes: int) -> None:
    """再開writer向けの型付き生成callback。"""
    write_tensors(path, tensors, chunk_bytes=chunk_bytes)


def check_generation_config(value: Any) -> None:
    """配布 generation_config.json の既定 sampling を engine の既定（Sampling()）と一致させる。食い違いは BLOCK。"""
    from vtrino_engine.backends.base import Sampling
    s = Sampling()
    wanted = {"temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k, "presence_penalty": s.presence}
    if not isinstance(value, dict) or any(value.get(k) != v for k, v in wanted.items()):
        raise BlockError("distribution generation_config default sampling does not match engine defaults")


def _produce_asset(path: Path, *, source: Path, buffer_bytes: int) -> None:
    """公開文書をストリームcopyするcallback。"""
    _copy(source, path, buffer_bytes=buffer_bytes)


def _produce_tokenizer_config(path: Path, *, source: Path, template: Path) -> None:
    """tokenizer_config.json の chat_template を配布の template に差し替えて書く callback（E-H19）。"""
    from vtrino_engine.dist.assets import tokenizer_config_with_template

    path.write_bytes(tokenizer_config_with_template(source, template=template))


def _vtrino_config(plan: BuildPlan) -> dict[str, Any]:
    """vLLM configから独立した配布metadataを返す。実行設定とは混同しない。"""
    from dataclasses import asdict

    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    policy_doc = asdict(DynamicPolicy())
    if policy_doc.get("layer_thresholds") is not None:
        policy_doc["layer_thresholds"] = list(policy_doc["layer_thresholds"])
    return {"schema_version": 2, "format": FORMAT, "origin": plan.origin, "budget": plan.budget,
            "routing_policy": policy_doc,
            "routed_offsets": "routed/expert-offsets.json", "ngram_manifest": "ngram/ngram-manifest.json",
            "p1s": "prouter/P1s", "d1": "prouter/D1", "kv_scales": "kv/k-scales.safetensors",
            "kv_policy": "kv/kv-policy.json", "routed_activation": "W4A16_NVFP4"}


def build(plan_path: Path, *, expected_sha256: str, output: Path, buffer_bytes: int = CHUNK,
          max_router_bytes: int = 256 * 2**20) -> dict[str, Any]:
    """全材料を検査し、上限付きbufferで変換して最終manifestまで検証する。"""
    if not 1 <= buffer_bytes <= 64*CHUNK or not 1 <= max_router_bytes <= 512*CHUNK:
        raise BlockError("invalid buffer/router payload limit")
    plan = _plan(plan_path, expected_sha256)
    config_path = _path(plan, "source", "config.json")
    if file_pin(config_path) != plan.materials["source"].files["config.json"].model_dump():
        raise BlockError("material config SHA/size mismatch")
    config = read_json(config_path)
    comps = plan.components()
    require_runtime(config, comps)  # 実RecoveryはここでBLOCK。巨大payloadをまだ読まない。
    for material in plan.materials.values():
        source_root = Path(material.root).absolute()
        destination = output.absolute()
        if destination == source_root or source_root in destination.parents or destination in source_root.parents:
            raise BlockError("input materials and output must be in separate trees")
    _verify_inputs(plan)
    if set(plan.materials["assets"].files) != ASSETS:
        raise BlockError("distribution assets missing or extra")
    if plan.origin == "production":
        check_generation_config(read_json(_path(plan, "assets", "generation_config.json")))
        check_chat_template(_path(plan, "assets", "chat_template.jinja"))
    t = text(config)
    minimum_k = max(10, t["num_experts_per_tok"]) if plan.origin == "production" else t["num_experts_per_tok"]
    if not t["num_hidden_layers"] * minimum_k <= plan.budget <= t["num_hidden_layers"] * t["num_experts"]:
        raise BlockError("distribution budget out of range")
    tensors, routers, router_configs = _prepare(plan, config, max_router_bytes=max_router_bytes)
    artifact = read_json(_path(plan, "calibration", "k-calibration.json"))
    kv_policy = validate_calibration(artifact, config, production=plan.origin == "production")
    writer = Writer(output, expected_sha256)
    groups = layout(config, comps)
    for name, specs in groups.items():
        values = {n:tensors[n] for n in specs}
        writer.emit(name, partial(_produce_tensors, tensors=values, chunk_bytes=buffer_bytes))
    for name, values in routers.items():
        writer.emit(name, partial(_produce_tensors, tensors=values, chunk_bytes=buffer_bytes))
    for name, cfg in router_configs.items():
        writer.document(name, cfg)
    index = {"metadata": {"total_size": sum(t.spec.size for t in tensors.values())},
             "weight_map": {n:f for f,specs in groups.items() for n in specs}}
    writer.document("model.safetensors.index.json", index)
    writer.document("config.json", runtime_config(config, comps))
    writer.document("vtrino_config.json", _vtrino_config(plan))
    # 検証で期待集合を独立再構築するため、元の固定configも保存する。
    writer.document("provenance/source-config.json", config)
    actual = {f:read_tensors(safe_path(output, f)) for f in groups}
    writer.document("routed/expert-offsets.json", expert_offsets(config, actual))
    key, rows, width, _ = ngram_geometry(config)
    writer.document("ngram/ngram-manifest.json", {"schema_version": 1, "file": "ngram.safetensors",
                    "sha256": writer.state["files"]["ngram/ngram.safetensors"]["sha256"], "weight_key": key, "rows": rows, "width": width})
    writer.document("kv/k-calibration.json", artifact)
    writer.document("kv/kv-policy.json", kv_policy)
    kv_values = {}
    for layer, value in kv_policy["scales"]:
        raw = struct.pack("<f", value)
        kv_values[f"layers.{layer}.k_scale"] = Tensor(TensorSpec("F32", (1,)), partial(_read_memory, raw=raw))
    writer.emit("kv/k-scales.safetensors", lambda p: write_tensors(p, kv_values, chunk_bytes=buffer_bytes))
    for name in sorted(EMITTED_ASSETS):
        source = _path(plan, "assets", name)
        if name == "tokenizer_config.json":  # E-H19: 中の chat_template を配布の template に揃える
            writer.emit(name, partial(_produce_tokenizer_config, source=source,
                                      template=_path(plan, "assets", "chat_template.jinja")))
            continue
        writer.emit(name, partial(_produce_asset, source=source, buffer_bytes=buffer_bytes))
    from vtrino_engine.dist.assets import RELEASE_FILES, check_release_file

    for name, (bundled, _sha) in sorted(RELEASE_FILES.items()):
        check_release_file(name, bundled)
        writer.emit(name, partial(_produce_asset, source=bundled, buffer_bytes=buffer_bytes))
    if plan.drafter is not None:
        from vtrino_engine.dist.drafter_manifest import validate_drafter_payload

        material = plan.materials["drafter"]
        if set(material.files) != {"config.json", "model.safetensors"}:
            raise BlockError("BLOCK drafter repack material files must be config.json and model.safetensors")
        validate_drafter_payload(Path(material.root), hidden=t["hidden_size"])
        for name in ("config.json", "model.safetensors"):
            writer.emit("drafter/" + name, partial(_produce_asset, source=_path(plan, "drafter", name), buffer_bytes=buffer_bytes))
    manifest = {"schema_version": 2, "format": FORMAT, "origin": plan.origin,
                "routing_policy": _vtrino_config(plan)["routing_policy"],
                "plan_sha256": expected_sha256, "budget": plan.budget, "dense_fp8_components": list(comps),
                "materials": {role:{"repo_id":m.repo_id, "revision":m.revision,
                                    "files":{n:p.model_dump() for n,p in m.files.items()}} for role,m in plan.materials.items()},
                "transformations": ["no NVFP4 requantization", "N-gram numeric shard-order concatenation", "exact F32 expansion of BF16 scale (value unchanged)",
                                    "dense scale ModelOpt naming / 4D reshape", "final combined router family split",
                                    "FP8 codes stored as-is (same as publication; bit-identical to the BF16 QDQ values of the evaluation snapshot)"],
                "precision_changes": precision_changes(config, comps),
                "files": {n:p for n,p in writer.state["files"].items() if n != "vtrino-manifest.json"}}
    rc = read_json(_path(plan, "router", "router_config.json"))
    manifest["router_provenance"] = {"source_budget": rc["budget"], "output_budget": plan.budget,
                                     "parameter_digest": rc.get("parameter_digest"),
                                     "source_config_pin": plan.materials["router"].files["router_config.json"].model_dump()}
    writer.emit("provenance/router-config.json", partial(_produce_asset, source=_path(plan, "router", "router_config.json"),
                                                        buffer_bytes=buffer_bytes))
    manifest["files"] = {n:p for n,p in writer.state["files"].items() if n != "vtrino-manifest.json"}
    if plan.drafter is not None:
        manifest["drafter"] = plan.drafter
    writer.document("vtrino-manifest.json", manifest)
    return verify(output, manifest_sha256=file_pin(safe_path(output, "vtrino-manifest.json"))["sha256"],
                  max_router_bytes=max_router_bytes)



def _file_names(root: Path) -> set[str]:
    """symlink/隠しfileを含む未知memberを黙って除外しない。"""
    from vtrino_engine.dist.assets import is_unpinned_hub_dir, is_unpinned_hub_file

    out = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if (is_unpinned_hub_file(name) and (path.is_file() and not path.is_symlink())) or (path.is_dir() and not path.is_symlink() and is_unpinned_hub_dir(name)):
            continue  # E-H19: Hub の model card・.gitattributes・huggingface_hub の metadata（manifest の外。通常の file だけ）
        safe_path(root, name)
        if path.is_file():
            out.add(name)
        elif not path.is_dir():
            raise BlockError("distribution tree contains special files")
    return out


def verify(root: Path, *, manifest_sha256: str, max_router_bytes: int = 256*2**20) -> dict[str, Any]:
    """同じ外部pin前段を通し、全SHA・独立期待集合・offset・A/C loader・K校正を検査する。"""
    from vtrino_engine.dist.preflight import preflight

    preflight(root, manifest_sha256=manifest_sha256)
    if not 1 <= max_router_bytes <= 512*CHUNK:
        raise BlockError("router load payload limit must be 1B to 512MiB")
    if re.fullmatch("[0-9a-f]{64}", manifest_sha256) is None:
        raise BlockError("external manifest SHA is required")
    if file_pin(safe_path(root, "vtrino-manifest.json"))["sha256"] != manifest_sha256:
        raise BlockError("external manifest SHA mismatch")
    manifest = read_json(safe_path(root, "vtrino-manifest.json"))
    from vtrino_engine.dist.preflight import BASE_KEYS, OPTIONAL_KEYS

    if (not BASE_KEYS <= set(manifest) or set(manifest) - BASE_KEYS - OPTIONAL_KEYS
            or manifest["schema_version"] not in (1, 2) or manifest["format"] != FORMAT
            or manifest["origin"] not in ("toy", "production")):
        raise BlockError("distribution manifest schema mismatch")
    comps = normalize_components(manifest["dense_fp8_components"])
    files = manifest["files"]
    from vtrino_engine.dist.assets import RELEASE_FILES, check_release_file

    present = _file_names(root)
    if not isinstance(files, dict) or present != set(files) | {"vtrino-manifest.json"}:
        raise BlockError("distribution tree has missing or extra files")
    for name in RELEASE_FILES:
        check_release_file(name, safe_path(root, name))
    from vtrino_engine.dist.assets import check_tokenizer_config_template

    check_tokenizer_config_template(safe_path(root, "tokenizer_config.json"), template=safe_path(root, "chat_template.jinja"))
    items = [(name, safe_path(root, name), Pin.model_validate(pin).model_dump()) for name, pin in files.items()]
    workers = min(16, max(1, os.cpu_count() or 1), max(1, len(items)))
    if workers > 1 and len(items) > 1:
        def _check_pin(entry: tuple[str, Path, dict[str, Any]]) -> str | None:
            fname, fpath, expected = entry
            return None if file_pin(fpath) == expected else fname

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for bad in pool.map(_check_pin, items):
                if bad is not None:
                    raise BlockError(f"distribution file SHA/size mismatch: {bad}")
    else:
        for name, fpath, expected in items:
            if file_pin(fpath) != expected:
                raise BlockError(f"distribution file SHA/size mismatch: {name}")
    config = read_json(safe_path(root, "provenance/source-config.json"))
    require_runtime(config, comps)
    if manifest["precision_changes"] != precision_changes(config, comps):
        raise BlockError("manifest precision-change record does not match the expected value")
    if read_json(safe_path(root, "config.json")) != runtime_config(config, comps):
        raise BlockError("standard vLLM config does not match the independently generated values")
    groups = layout(config, comps)
    wanted_files = (set(groups) | EMITTED_ASSETS | set(RELEASE_FILES) | {"prouter/P1s/model.safetensors", "prouter/P1s/config.json",
        "prouter/D1/model.safetensors", "prouter/D1/config.json", "model.safetensors.index.json", "config.json",
        "vtrino_config.json", "provenance/source-config.json", "routed/expert-offsets.json", "ngram/ngram-manifest.json",
        "kv/k-calibration.json", "kv/kv-policy.json", "kv/k-scales.safetensors"})
    if manifest["schema_version"] == 2:
        wanted_files.add("provenance/router-config.json")
    if "drafter" in manifest:
        wanted_files.update({"drafter/config.json", "drafter/model.safetensors"})
    nvfp4_overlay: dict[str, dict[str, TensorSpec]] = {}
    if any(name.startswith("non-routed-nvfp4/") for name in files):
        from vtrino_engine.dist.non_routed_nvfp4 import expected_non_routed_nvfp4_layout

        nvfp4_overlay = expected_non_routed_nvfp4_layout(groups)
        if not nvfp4_overlay:
            raise BlockError("distribution has non-routed-nvfp4 files without convertible FP8 layer weights")
        wanted_files.update(nvfp4_overlay)
    if set(files) != wanted_files:
        raise BlockError("distribution layout has missing or extra files")
    materials = manifest["materials"]
    expected_roles = ROLES | ({"drafter"} if "drafter" in manifest else set())
    if not isinstance(materials, dict) or set(materials) != expected_roles:
        raise BlockError("manifest material role mismatch")
    for role, m in materials.items():
        Material.model_validate({**m, "root": "/not-used"})
        if manifest["origin"] == "production" and role in PINS and (m["repo_id"], m["revision"]) != pinned_identity(role):
            raise BlockError("distribution material revision mismatch")
    # 保存configのhashはsourceそのものではなくcanonical化済み。canonical値をsource pinに偽装しない。
    index = read_json(safe_path(root, "model.safetensors.index.json"))
    expected_index = {"metadata": {"total_size": sum(s.size for specs in groups.values() for s in specs.values())},
                      "weight_map": {n:f for f,specs in groups.items() for n in specs}}
    if index != expected_index:
        raise BlockError("index does not match the full parameter set derived from vLLM/config")
    tensors = {}
    combined = {}
    for name, specs in groups.items():
        rows = read_tensors(safe_path(root, name))
        _check_specs(rows, specs)
        tensors[name] = rows
        combined.update(rows)
    _gate_up(combined)
    _hash_arrays(combined, config)
    # FP8 weight の ModelOpt 形 scale（F32 の [a,1,b,1]）は BF16 で厳密に表せること（低位16bitが立つ改変を拒否する）。
    for name, tensor in combined.items():
        if name.endswith(".weight_scale") and name.removesuffix(".weight_scale") + ".weight" in combined \
                and combined[name.removesuffix(".weight_scale") + ".weight"].spec.dtype == "F8_E4M3" \
                and len(tensor.spec.shape) == 4:
            scale_bits_exact(tensor)
    if read_json(safe_path(root, "routed/expert-offsets.json")) != expert_offsets(config, tensors):
        raise BlockError("expert offset table does not match the actual header")
    key, ngram_rows, width, _ = ngram_geometry(config)
    ngram_manifest = read_json(safe_path(root, "ngram/ngram-manifest.json"))
    if (ngram_manifest.get("weight_key"), ngram_manifest.get("rows"), ngram_manifest.get("width")) != (key, ngram_rows, width):
        raise BlockError("N-gram geometry/config mismatch")
    with MmapTable(safe_path(root, "ngram/ngram-manifest.json"), cache_bytes=0, max_lookup_rows=1):
        pass
    for family, loader in (("P1s", load_hf_p1s), ("D1", load_hf_d1)):
        router = safe_path(root, f"prouter/{family}/model.safetensors")
        spec = read_tensors(router)
        if sum(t.spec.size for t in spec.values()) > max_router_bytes:
            raise BlockError("router load payload limit exceeded")
        dims = {"expected_layers": text(config)["num_hidden_layers"], "expected_experts": text(config)["num_experts"]}
        if family == "P1s" and manifest["origin"] != "production":
            # toy は読込形の検査だけ（推論の hash 固定値 16384 は production で必ず要求する）。
            dims["expected_buckets"] = int(read_json(safe_path(root, "prouter/P1s/config.json"))["hash_buckets"])
        loader(router.parent, **dims)
        for tensor in spec.values():
            # A loaderはshape/dtype検査。値の非有限も小分けで検査する。
            for offset in range(0, tensor.spec.size, CHUNK):
                values = np.frombuffer(tensor.read(offset, min(CHUNK, tensor.spec.size-offset)),
                                       dtype="<f4" if tensor.spec.dtype == "F32" else "<f8")
                if not np.isfinite(values).all():
                    raise BlockError("non-finite value in router")
    artifact = read_json(safe_path(root, "kv/k-calibration.json"))
    policy = validate_calibration(artifact, config, production=manifest["origin"] == "production")
    if read_json(safe_path(root, "kv/kv-policy.json")) != policy:
        raise BlockError("KV policy mismatch")
    kv = read_tensors(safe_path(root, "kv/k-scales.safetensors"))
    if set(kv) != {f"layers.{layer}.k_scale" for layer, _ in policy["scales"]}:
        raise BlockError("KV scale coverage across all layers mismatch")
    for layer, value in policy["scales"]:
        scale = kv[f"layers.{layer}.k_scale"]
        if scale.spec != TensorSpec("F32", (1,)) or scale.read(0, 4) != struct.pack("<f", value):
            raise BlockError("KV scale byte mismatch")
    vc = read_json(safe_path(root, "vtrino_config.json"))
    if vc.get("origin") != manifest["origin"] or vc.get("budget") != manifest["budget"]:
        raise BlockError("Vtrino distribution config mismatch")
    if manifest["schema_version"] == 2:
        from vtrino_engine.config.resolved import policy_from_document

        policy_from_document(manifest["routing_policy"])
        if vc.get("routing_policy") != manifest["routing_policy"]:
            raise BlockError("BLOCK distribution policy/config mismatch")
        rcpath = safe_path(root, "provenance/router-config.json")
        rc = read_json(rcpath)
        if rc["budget"] != manifest["budget"] and not (
                manifest["origin"] == "production" and rc["budget"] == 6300 and manifest["budget"] == 5500):
            raise BlockError("BLOCK router source/output budget mapping is not approved")
        provenance = {"source_budget": rc["budget"], "output_budget": manifest["budget"],
                      "parameter_digest": rc.get("parameter_digest"), "source_config_pin": file_pin(rcpath)}
        if (manifest.get("router_provenance") != provenance
                or provenance["source_config_pin"] != materials["router"]["files"]["router_config.json"]):
            raise BlockError("BLOCK source/output router budget provenance mismatch")
        if manifest["origin"] == "production" and (not isinstance(rc.get("parameter_digest"), str)
                                                   or re.fullmatch("[0-9a-f]{64}", rc["parameter_digest"]) is None):
            raise BlockError("BLOCK source router digest provenance missing")
    if "drafter" in manifest:
        from vtrino_engine.dist.drafter_manifest import check_drafter_item, validate_drafter_payload

        checked = check_drafter_item(root, manifest, files)
        assert checked is not None
        if (materials["drafter"]["repo_id"], materials["drafter"]["revision"]) != (checked["repo_id"], checked["revision"]):
            raise BlockError("BLOCK drafter material provenance mismatch")
        for name in ("config.json", "model.safetensors"):
            if files["drafter/" + name] != materials["drafter"]["files"].get(name):
                raise BlockError("BLOCK drafter repack material/output pin mismatch")
        validate_drafter_payload(safe_path(root, "drafter"), hidden=text(config)["hidden_size"])
    if nvfp4_overlay:
        from vtrino_engine.dist.non_routed_nvfp4 import validate_non_routed_nvfp4_payload

        validate_non_routed_nvfp4_payload(root, nvfp4_overlay)
    return {"status": "toy-verified" if manifest["origin"] == "toy" else "verified-files-runtime-pending",
            "origin": manifest["origin"], "files": len(files)+1, "parameters": len(combined),
            "manifest_sha256": manifest_sha256, "gpu_verified": False}


def estimate(config: dict[str, Any], components: tuple[str, ...] = DENSE_FP8_COMPONENTS) -> dict[str, Any]:
    """payloadなしで候補layoutのfile別サイズとruntime BLOCKを計算する（既定は最終の全3成分）。"""
    blockers = []
    try:
        require_runtime(config, components)
    except BlockError as exc:
        blockers.append(str(exc))
    groups = layout(config, components)
    files = {f:len(tensor_header(s)) + sum(t.size for t in s.values()) for f,s in groups.items()}
    return {"status": "BLOCK" if blockers else "metadata-estimate", "runtime_blockers": blockers,
            "dense_fp8_components": list(components),
            "files": files, "checkpoint_bytes": sum(files.values()),
            "excluded_from_total": ["router", "KV", "tokenizer/template", "index/manifest/config", "LICENSE/NOTICE/README"],
            "real_conversion_executed": False}

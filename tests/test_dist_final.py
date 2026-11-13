"""最終リリースの配布形式（step 155＋dense FP8 変種）の端から端の検査（toy・CPU のみ）。

精度表 → build → verify → 評価 snapshot との照合（parity）を、実重みを使わず決定的な toy で確かめる。
期待値は配布 contract の独立導出（`output_specs`）と、正本 `exact_bf16` と同じ式（`qdq_bf16_bits`）から作る。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_dist import materials
from test_dist_gdn import gdn_toy_config

from vtrino_engine.backends.base import Sampling
from vtrino_engine.dist import build, verify
from vtrino_engine.dist import parity as parity_mod
from vtrino_engine.dist.assets import check_chat_template, derive_generation_config
from vtrino_engine.dist.contract import (
    DENSE_FP8_COMPONENTS,
    TensorSpec,
    dense_component,
    normalize_components,
    output_specs,
    precision_changes,
    recovery_specs,
    require_runtime,
)
from vtrino_engine.dist.io import Tensor, file_pin, json_bytes, read_json, read_tensors, write_tensors
from vtrino_engine.dist.precision import qdq_bf16_bits, scale_bits_exact
from vtrino_engine.errors import BlockError

LM_HEAD = "lm_head.weight"
Z = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
HC_TOP_DOWN = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
HC_LAYER_UP = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"
EMBED = "model.language_model.embed_tokens.weight"


def fp8_raw(config: dict, components: tuple[str, ...]) -> dict[str, bytes]:
    """配布 contract の FP8 行列（入力 Recovery）の code と BF16 scale を、任意 shape の決定的生成式で作る。

    golden（300x260）の範囲を超える shape でも足りるよう、正本と同じ式（code の mod・2冪 scale）を shape に合わせて作る。
    """
    out: dict[str, bytes] = {}
    for name, spec in recovery_specs(config, components).items():
        if spec.dtype != "F8_E4M3":
            continue
        rows, cols = spec.shape
        i = np.arange(rows, dtype=np.int64)[:, None]
        j = np.arange(cols, dtype=np.int64)[None, :]
        codes = ((i * 131 + j * 37 + i * j) % 256).astype(np.uint8)
        codes[(codes & 127) == 127] = 0x7E
        bands, blocks = (rows + 127) // 128, (cols + 127) // 128
        bb = np.arange(bands)[:, None]
        bc = np.arange(blocks)[None, :]
        scale_bits = (((bb * 5 + bc * 3) % 16 - 12 + 127) << 7).astype("<u2")
        out[name] = codes.tobytes()
        out[name.removesuffix(".weight") + ".weight_scale_inv"] = scale_bits.tobytes()
    return out


def build_final(tmp: Path, config: dict, components: tuple[str, ...]) -> tuple[Path, Path, str]:
    """変種入り材料から toy の配布物を作り、(配布先, plan, 外部 manifest SHA) を返す。"""
    plan, digest = materials(tmp / "inputs", config=config, components=components, recovery_raw=fp8_raw(config, components))
    out = tmp / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    return out, plan, file_pin(out / "vtrino-manifest.json")["sha256"]


def full_gdn_config() -> dict:
    """1層目 GDN・全成分（lm_head・in_proj_z・HC）を含む toy。hidden 256 で 128 整列を満たす。"""
    return gdn_toy_config()


# --- 精度表と配布形式 -----------------------------------------------------------------

def test_components_are_the_three_dense_components() -> None:
    """最終の変種は lm_head・in_proj_z・hc_low_rank の3成分。未知・重複・空の集合は BLOCK。"""
    assert set(DENSE_FP8_COMPONENTS) == {"lm_head", "in_proj_z", "hc_low_rank"}
    assert normalize_components(["lm_head", "in_proj_z"]) == ("in_proj_z", "lm_head")
    assert normalize_components([]) == ()
    for bad in (["lm_head", "lm_head"], ["embed"], [1]):
        with pytest.raises(BlockError):
            normalize_components(bad)


def test_final_formats_are_fp8_and_embedding_stays_bf16() -> None:
    """変種3成分と GDN QKV（評価の policy と同じ FP8）は FP8、embedding・hc_norm は BF16 のまま。"""
    config = full_gdn_config()
    out = output_specs(config, DENSE_FP8_COMPONENTS)
    for name in (LM_HEAD, Z, QKV, HC_TOP_DOWN, HC_LAYER_UP):
        assert out[name].dtype == "F8_E4M3", name
        assert out[name.removesuffix(".weight") + ".weight_scale"].dtype == "F32"
    assert out[EMBED].dtype == "BF16"
    assert out["model.language_model.hyper_connection_mixer.hc_norm.weight"].dtype == "BF16"
    assert not any(n.endswith("in_proj_qkv.weight_scale_inv") for n in out)
    require_runtime(config, DENSE_FP8_COMPONENTS)


def test_hc_low_rank_is_exempt_from_block128_but_others_are_not() -> None:
    """HC mixer（engine 専用 FP8）だけは 128 非整列でも通る。他の FP8 行の非整列は依然 BLOCK する。

    検査は各 FP8 tensor の入力幅（shape[1]）が 128 の倍数かを見る。HC の低ランク（hc_lowrank）だけを非整列にすると、
    他の FP8 行は整列のまま HC だけが免除される。逆に hidden を非整列にすると shared expert 等が BLOCK する。
    """
    config = full_gdn_config()
    config["text_config"]["hc_lowrank"] = 100  # HC の低ランクだけが 128 非整列
    require_runtime(config, ("hc_low_rank", "in_proj_z"))  # HC mixer は免除（通る）
    bad = full_gdn_config()
    bad["text_config"]["hidden_size"] = 208  # 16 の倍数（NVFP4 は通す）・128 非整列（shared expert 等の FP8 が BLOCK）
    with pytest.raises(BlockError, match="not aligned to 128"):
        require_runtime(bad, ("hc_low_rank", "in_proj_z"))


def test_precision_changes_record_is_exact_scale_widening() -> None:
    """値は変えない。変わるのは scale の表現（BF16→F32）だけで、増分は FP8 block 数の2倍 byte と一致する。"""
    config = full_gdn_config()
    change = precision_changes(config, DENSE_FP8_COMPONENTS)
    assert change["dense_fp8_components"] == list(DENSE_FP8_COMPONENTS)
    assert QKV in change["fp8_tensors"] and LM_HEAD in change["fp8_tensors"]
    rec = recovery_specs(config, DENSE_FP8_COMPONENTS)
    # BF16 scale（2 byte/block）を F32（4 byte/block）へ広げる増分だけ。
    blocks = sum(2 * ((s.shape[0] + 127) // 128) * ((s.shape[1] + 127) // 128) for s in rec.values() if s.dtype == "F8_E4M3")
    assert change["delta_bytes"] == blocks
    assert change["input_bytes"] - change["output_bytes"] == -change["delta_bytes"]


# --- build → verify（toy の端から端） -------------------------------------------------

def test_build_verify_final_restores_exact_evaluation_values(tmp_path: Path) -> None:
    """変種入り build の出力 FP8 code と F32 scale から復元した BF16 が、正本 QDQ の値とビット一致する。"""
    config = full_gdn_config()
    out, _plan, sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    assert verify(out, manifest_sha256=sha)["origin"] == "toy"
    manifest = read_json(out / "vtrino-manifest.json")
    assert manifest["dense_fp8_components"] == sorted(DENSE_FP8_COMPONENTS)
    raw = fp8_raw(config, DENSE_FP8_COMPONENTS)
    index = read_json(out / "model.safetensors.index.json")["weight_map"]
    for name in (LM_HEAD, Z, QKV):
        tensors = read_tensors(out / index[name])
        codes = np.frombuffer(tensors[name].read(0, tensors[name].spec.size), np.uint8).reshape(tensors[name].spec.shape)
        scale_name = name.removesuffix(".weight") + ".weight_scale"
        scale_f32 = np.frombuffer(tensors[scale_name].read(0, tensors[scale_name].spec.size), "<f4")
        scale_bits = (scale_f32.view("<u4") >> np.uint32(16)).astype("<u2").reshape(tensors[scale_name].spec.shape[0], -1)
        restored = qdq_bf16_bits(codes, scale_bits)
        expected = qdq_bf16_bits(np.frombuffer(raw[name], np.uint8).reshape(codes.shape),
                                 np.frombuffer(raw[name.removesuffix(".weight") + ".weight_scale_inv"], "<u2")
                                 .reshape(scale_bits.shape))
        assert np.array_equal(restored, expected), name


def test_verify_blocks_scale_that_is_not_bf16_exact(tmp_path: Path) -> None:
    """FP8 の scale が BF16 で表せない（低位 bit が立つ）配布は、再hashしても verify が BLOCK する。"""
    from vtrino_engine.dist.io import json_bytes as jb
    config = full_gdn_config()
    out, _plan, _sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    index = read_json(out / "model.safetensors.index.json")["weight_map"]
    shard = out / index[LM_HEAD]
    data = bytearray(shard.read_bytes())
    header_len = int.from_bytes(data[:8], "little")
    header = json.loads(bytes(data[8:8 + header_len]).decode())
    scale = header[LM_HEAD.removesuffix(".weight") + ".weight_scale"]
    start = 8 + header_len + scale["data_offsets"][0]
    data[start] ^= 0x01  # F32 scale の最下位 bit（BF16 で丸めが入る）
    shard.write_bytes(bytes(data))
    manifest = read_json(out / "vtrino-manifest.json")
    manifest["files"][index[LM_HEAD]] = file_pin(shard)
    (out / "vtrino-manifest.json").write_bytes(jb(manifest))
    pinned = file_pin(out / "vtrino-manifest.json")["sha256"]
    with pytest.raises(BlockError):
        verify(out, manifest_sha256=pinned)


def test_production_plan_requires_full_components(tmp_path: Path) -> None:
    """production は dense FP8 の全3成分を要求する。部分集合は BLOCK（最終リリースは全3成分）。"""
    plan, _digest = materials(tmp_path / "inputs", config=full_gdn_config(), components=("lm_head",))
    value = read_json(plan)
    value["origin"] = "production"
    plan.write_bytes(json_bytes(value))
    from vtrino_engine.dist import _plan
    with pytest.raises(BlockError, match="all three components"):
        _plan(plan, expected_sha256=file_pin(plan)["sha256"])


def test_production_recovery_revision_is_fixed_to_final_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """最終 Recovery（step155、2026-11-13 upload）の revision に固定。旧 identity revision（4f2c963e…）は使わない。
    未固定（None）に戻した場合は recovery・router を BLOCK する。"""
    from vtrino_engine import dist
    from vtrino_engine.dist import FINAL_RECOVERY_REVISION, pinned_identity
    assert FINAL_RECOVERY_REVISION == "9de7705bb3046b366944de2d3e327652302a9a5e"
    assert pinned_identity("recovery") == ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION)
    assert pinned_identity("router") == ("HadronML/Vtrino-V1-Flash-Recovery", FINAL_RECOVERY_REVISION)
    assert not FINAL_RECOVERY_REVISION.startswith("4f2c963e")
    monkeypatch.setitem(dist.PINS, "recovery", ("HadronML/Vtrino-V1-Flash-Recovery", None))
    monkeypatch.setitem(dist.PINS, "router", ("HadronML/Vtrino-V1-Flash-Recovery", None))
    with pytest.raises(BlockError, match="not fixed"):
        pinned_identity("recovery")
    with pytest.raises(BlockError, match="not fixed"):
        pinned_identity("router")
    assert pinned_identity("source")[0] == "Qwen/Qwen3.8-Flash-Next-FP8"


# --- 評価 snapshot との照合（parity） ------------------------------------------------

def write_eval(dist: Path, out: Path, *, flip: str | None = None, drop: str | None = None, extra: bool = False) -> str:
    """評価 snapshot を toy で作る（評価式: FP8 は qdq BF16、他は copy）。改変指定で意図的に食い違わせる。

    manifest の pin は作成後に計算するため、改変は値の不一致としてだけ現れる（pin では検出されない）。
    """
    index = read_json(dist / "model.safetensors.index.json")["weight_map"]
    eval_tensors: dict[str, Tensor] = {}
    for shard in sorted(set(index.values())):
        dist_tensors = read_tensors(dist / shard)
        for name, tensor in dist_tensors.items():
            if parity_mod.outside_evaluation(name) or name.endswith(".weight_scale") and name.removesuffix(".weight_scale") + ".weight" in dist_tensors:
                continue
            if name == drop:
                continue
            if tensor.spec.dtype == "F8_E4M3":
                scale = dist_tensors[name.removesuffix(".weight") + ".weight_scale"]
                rows, cols = tensor.spec.shape
                scale_bits = scale_bits_exact(scale)
                codes = np.frombuffer(tensor.read(0, tensor.spec.size), np.uint8).reshape(rows, cols)
                value = qdq_bf16_bits(codes, scale_bits)
                if name == flip:
                    value = value.copy()
                    value.flat[0] ^= np.uint16(0x0001)
                raw = value.astype("<u2").tobytes()
                spec = TensorSpec("BF16", (rows, cols))
            else:
                raw = tensor.read(0, tensor.spec.size)
                spec = tensor.spec
            eval_tensors[name] = Tensor(spec, lambda o, n, r=raw: r[o:o + n])
    if extra:
        eval_tensors["model.language_model.unexpected.weight"] = Tensor(TensorSpec("BF16", (1,)), lambda o, n: b"\x00\x00"[o:o + n])
    out.mkdir(parents=True, exist_ok=True)
    write_tensors(out / "eval-model.safetensors", eval_tensors, chunk_bytes=64)
    (out / "model.safetensors.index.json").write_bytes(json_bytes({"metadata": {"total_size": 0},
                                                                   "weight_map": {n: "eval-model.safetensors" for n in eval_tensors}}))
    manifest = {"schema": "vtrino.toy.eval", "files": {
        "eval-model.safetensors": file_pin(out / "eval-model.safetensors"),
        "model.safetensors.index.json": file_pin(out / "model.safetensors.index.json")}}
    (out / "eval-manifest.json").write_bytes(json_bytes(manifest))
    return file_pin(out / "eval-manifest.json")["sha256"]


def test_parity_passes_and_reports_peak_rss(tmp_path: Path) -> None:
    """配布物と評価 snapshot の non-routed を全 tensor ビット一致で照合し、FP8 の復元数とピーク RSS を返す。"""
    config = full_gdn_config()
    out, _plan, sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    eval_sha = write_eval(out, tmp_path / "eval")
    result = parity_mod.compare(out, dist_manifest_sha256=sha, evaluation=tmp_path / "eval", eval_manifest_sha256=eval_sha)
    assert result["status"] == "PASS"
    fp8_count = sum(1 for s in recovery_specs(config, DENSE_FP8_COMPONENTS).values() if s.dtype == "F8_E4M3")
    assert result["fp8_restored"] == fp8_count
    assert result["raw_compared"] > 0
    assert 0 < result["peak_rss_bytes"] <= 4 * 2**30


def test_parity_blocks_one_bit_difference(tmp_path: Path) -> None:
    """評価値の1 bit だけの違い（lm_head）を BLOCK する（近似一致を許さない）。"""
    config = full_gdn_config()
    out, _plan, sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    eval_sha = write_eval(out, tmp_path / "eval", flip=LM_HEAD)
    with pytest.raises(BlockError, match="bit difference"):
        parity_mod.compare(out, dist_manifest_sha256=sha, evaluation=tmp_path / "eval", eval_manifest_sha256=eval_sha)


def test_parity_blocks_missing_and_extra_tensors(tmp_path: Path) -> None:
    """評価 snapshot の欠け・余り tensor は、名前集合が一致しないため BLOCK する。"""
    config = full_gdn_config()
    out, _plan, sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    eval_sha = write_eval(out, tmp_path / "missing", drop=Z)
    with pytest.raises(BlockError, match="tensor sets do not match"):
        parity_mod.compare(out, dist_manifest_sha256=sha, evaluation=tmp_path / "missing", eval_manifest_sha256=eval_sha)
    eval_sha = write_eval(out, tmp_path / "extra", extra=True)
    with pytest.raises(BlockError, match="tensor sets do not match"):
        parity_mod.compare(out, dist_manifest_sha256=sha, evaluation=tmp_path / "extra", eval_manifest_sha256=eval_sha)


def test_parity_blocks_wrong_external_sha(tmp_path: Path) -> None:
    """外部に保持した manifest SHA と一致しなければ、中身が正しくても照合しない。"""
    config = full_gdn_config()
    out, _plan, sha = build_final(tmp_path, config, DENSE_FP8_COMPONENTS)
    eval_sha = write_eval(out, tmp_path / "eval")
    with pytest.raises(BlockError):
        parity_mod.compare(out, dist_manifest_sha256="0" * 64, evaluation=tmp_path / "eval", eval_manifest_sha256=eval_sha)
    with pytest.raises(BlockError):
        parity_mod.compare(out, dist_manifest_sha256=sha, evaluation=tmp_path / "eval", eval_manifest_sha256="1" * 64)


# --- assets（generation_config・chat template） ----------------------------------------

def test_generation_config_adds_presence_only() -> None:
    """Qwen 元の generation_config に presence 0（engine 既定）だけを明示で足す。既存の値は変えない。既に別値なら BLOCK。"""
    source = {"bos_token_id": 248044, "temperature": 1.0, "top_k": 20, "top_p": 0.95}
    derived = derive_generation_config(source)
    assert derived == {**source, "presence_penalty": Sampling().presence}
    assert Sampling().presence == 0.0
    assert derive_generation_config({**source, "presence_penalty": 0.0})["presence_penalty"] == 0.0
    with pytest.raises(BlockError):
        derive_generation_config({**source, "presence_penalty": 1.5})


def test_chat_template_default_system_prompt_is_checked(tmp_path: Path) -> None:
    """配布 template は system 未指定時に既定 system prompt、指定時は指定値だけを入れる。bundled と byte 一致が必要。"""
    from vtrino_engine.dist.assets import BUNDLED_CHAT_TEMPLATE, verify_default_system
    check_chat_template(BUNDLED_CHAT_TEMPLATE, bundled=BUNDLED_CHAT_TEMPLATE)
    verify_default_system(BUNDLED_CHAT_TEMPLATE.read_text(encoding="utf-8"))
    altered = tmp_path / "chat_template.jinja"
    altered.write_text(BUNDLED_CHAT_TEMPLATE.read_text(encoding="utf-8").replace("HadronML", "Other"), encoding="utf-8")
    with pytest.raises(BlockError):
        check_chat_template(altered, bundled=BUNDLED_CHAT_TEMPLATE)
    with pytest.raises(BlockError):
        verify_default_system(altered.read_text(encoding="utf-8"))


def test_memory_non_routed_matches_final_contract(text_config: dict[str, Any]) -> None:
    """memory の non_routed は最終形式（変種＋QKV FP8）の配布出力の非routed・非N-gram と一致する（実寸法の config）。"""
    from vtrino_engine.config.memory import geometry_from_config
    from vtrino_engine.dist.contract import ngram_geometry, routed_specs

    config = {"model_type": "qwen4_exp", "tie_word_embeddings": False,
              "text_config": {**text_config["text_config"], "attention_bias": False, "output_gate_type": "sigmoid",
                              "tie_word_embeddings": False, "indexer_kv_heads": 1, "split_ngram_parts": 128,
                              "decoder_sparse_step": 1, "mlp_only_layers": []}}
    routed = set(routed_specs(config))  # 一度だけ作る（要素ごとに呼ぶと二次的に遅い）
    key = ngram_geometry(config)[0]
    ngram = {key, key.removesuffix("weight") + "weight_scale"}
    assert geometry_from_config(config).non_routed_bytes() == sum(
        s.size for n, s in output_specs(config, DENSE_FP8_COMPONENTS).items() if n not in routed and n not in ngram)


def test_dense_component_names_match_precision_source() -> None:
    """変種の成分判定は、Recovery の基準表（FP8/BF16 の行）と矛盾しない（成分は BF16 の行だけを上げる）。"""
    from vtrino_engine.dist.contract import _fp8
    assert dense_component(LM_HEAD) == "lm_head"
    assert dense_component(Z) == "in_proj_z"
    assert dense_component(HC_TOP_DOWN) == "hc_low_rank"
    assert dense_component(QKV) is None
    assert _fp8(QKV) and not _fp8(Z)

"""配布物（`vtrino_engine.dist` の build 出力）を CPU 参照 backend の重みへ読み込む（torch 依存はこの module だけ）。

- 配布 manifest（`vtrino-manifest.json`）の SHA を外部 pin で照合してから読む。全 file の内容照合は `dist.verify`
  （重い。起動のたびには呼ばない）。config から Geometry を作り、実行器の前提と違えば BLOCK する。
- non-routed: 配布名 → 実行器名へ写す。FP8 の scale（ModelOpt 形の F32 [a,1,b,1]）は BF16 [a,b] へ値を変えずに戻す
  （BF16 で厳密に表せなければ BLOCK）。conv1d は [C,1,K] → [C,K]。
- routed: `routed/expert-offsets.json` の位置（部品 B の `routed.source`）から読む。本番は P2T pool を RAM の共有 slot に
  常駐させ（`routed.resident.ResidentPool`、切替えは差分読込）、検証用には bytes 上限付き LRU で読む。
- N-gram 表（約 51GB）は memmap で開き、引く行だけが page-in される。
- KV の K scale・P2T の P1s/D1 も配布物から読む（decode の router は D1。D1H は配布に入れない）。
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry, geometry_from_hf
from vtrino_engine.backends.ngram_math import ngram_multipliers, ngram_sizes
from vtrino_engine.backends.reference.drafter import DrafterShape, DrafterWeights
from vtrino_engine.dist.contract import ngram_geometry
from vtrino_engine.dist.drafter_manifest import DRAFTER_BLOCKS as DRAFTER_BLOCKS_SHARED
from vtrino_engine.dist.drafter_manifest import check_drafter_item, drafter_shape_doc
from vtrino_engine.dist.io import Tensor as DistTensor
from vtrino_engine.dist.io import read_json, read_tensors, safe_path
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import P2TParams, load_hf_d1, load_hf_p1s
from vtrino_engine.routed.dynamic import DynamicResident, SourceDynamicResident
from vtrino_engine.routed.procedural import PROCEDURAL_SOURCE, ProceduralExpertSource
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertRecord, ExpertSource, parse_offsets, read_expert_array

DRAFTER_BLOCKS: tuple[int, ...] = DRAFTER_BLOCKS_SHARED  # drafter が対応する block（dist.drafter_manifest の正本）

PREFIX = "model.language_model."
TORCH_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.uint8, "U8": torch.uint8, "I64": torch.int64}
_HC = {"hc_norm.weight": "norm", "input_mix_weight_down.weight": "down", "input_mix_weight_up.weight": "up",
       "block_inject_weight.weight": "inject"}
_PLE = {"key_proj.weight": "key_proj", "value_proj.weight": "value_proj", "norm_key.weight": "norm_key",
        "norm_query.weight": "norm_query", "norm_conv.weight": "norm_conv", "conv1d.weight": "conv1d.weight"}
_PLE_CHECKED = ("ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets", "ple_embedding.ngram_heads_vocab_sizes")


@dataclass(frozen=True)
class DrafterSpec:
    """配布の DFlash2 drafter（manifest の drafter 項目と検査済みの形状・重み）。block は配布の値（コードに既定値を持たない）。"""

    repo_id: str
    revision: str
    block: int
    shape: DrafterShape
    weights: DrafterWeights
    supported_blocks: tuple[int, ...] = ()


@dataclass(frozen=True)
class LoadedModel:
    """実行器へ渡す一式（`Engine` の引数と同じ形）。

    resident は pool の置き場（RAM の `ResidentPool`、または factory が作った MLX の置き場）。切替えは `pool_loader` を使う。
    drafter は配布の DFlash2 drafter（無い配布は None。投機の既定は Engine が理由付き BLOCK する）。
    """

    cfg: Geometry
    weights: dict[str, Tensor]
    experts: dict[int, Any]
    kv_scale: dict[int, float]
    params: P2TParams
    manifest_sha256: str
    resident: Any = None
    drafter: DrafterSpec | None = None


# 常駐の置き場を作る factory（`(置き場の寸法, expert 読み) → 置き場`）。expert 読みは (層, expert) → 9 tensor の dict。
ResidentFactory = Callable[[SharedStore, Callable[[int, int], dict[str, Tensor]]], Any]
# 動的 cache の置き場の factory。1 expert の bytes（全 expert 同一寸法を検査した値）を 3 つ目に渡す（A11: MLX の読込み計上）。
DynamicFactory = Callable[[SharedStore, Callable[[int, int], Mapping[str, Any]], int], Any]


def executor_name(name: str) -> str | None:
    """配布の tensor 名 → 実行器の重み名。scale・PLE の表と検査用配列は呼出側で扱うので None。"""
    if name == PREFIX + "embed_tokens.weight":
        return "embed.weight"
    if name == "lm_head.weight":
        return "lm_head.weight"
    if name.startswith(PREFIX + "hyper_connection_mixer."):
        return "final_hc." + _HC[name.removeprefix(PREFIX + "hyper_connection_mixer.")]
    m = re.fullmatch(re.escape(PREFIX) + r"layers\.(\d+)\.(.+)", name)
    if m is None:
        raise BlockError(f"BLOCK unexpected distribution tensor name: {name}")
    layer, rest = int(m[1]), m[2]
    p = f"layers.{layer}."
    for kind, short in (("attn_hyper_connection.", "attn_hc."), ("mlp_hyper_connection.", "mlp_hc.")):
        if rest.startswith(kind):
            return p + short + _HC[rest.removeprefix(kind)]
    if rest.startswith("ple."):
        sub = rest.removeprefix("ple.")
        if sub in _PLE:
            return p + "ple." + _PLE[sub]
        return None
    if rest.startswith(("self_attn.", "linear_attn.", "mlp.gate.", "mlp.shared_expert")):
        return p + rest
    raise BlockError(f"BLOCK unexpected distribution tensor name: {name}")


def _torch(tensor: DistTensor) -> Tensor:
    """検証済み reader から torch tensor を作る（全体を1回読む）。"""
    dtype = TORCH_DTYPES.get(tensor.spec.dtype)
    if dtype is None:
        raise BlockError(f"BLOCK unsupported dtype: {tensor.spec.dtype}")
    raw = bytearray(tensor.read(0, tensor.spec.size))
    return torch.frombuffer(raw, dtype=dtype).reshape(tensor.spec.shape)


def _bf16_scale(value: Tensor, name: str) -> Tensor:
    """ModelOpt 形 F32 [a,1,b,1] の block scale を BF16 [a,b] へ戻す。BF16 で厳密に表せなければ BLOCK。"""
    if value.dtype != torch.float32 or value.ndim != 4 or value.shape[1] != 1 or value.shape[3] != 1:
        raise BlockError(f"BLOCK FP8 scale shape is not the ModelOpt form [a,1,b,1]: {name} {tuple(value.shape)}")
    grid = value.reshape(value.shape[0], value.shape[2])
    out = grid.to(torch.bfloat16)
    if not torch.equal(out.float(), grid):
        raise BlockError(f"BLOCK FP8 scale cannot be represented exactly in BF16: {name}")
    return out


class _ExpertCache:
    """全層で共有する expert の LRU（bytes 上限）。"""

    def __init__(self, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise BlockError("BLOCK expert cache limit must be an integer ≥ 0")
        self.max_bytes = max_bytes
        self.bytes = 0
        self.reads = 0
        self._items: OrderedDict[tuple[int, int], tuple[int, dict[str, Tensor]]] = OrderedDict()

    def get(self, key: tuple[int, int]) -> dict[str, Tensor] | None:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[1]

    def put(self, key: tuple[int, int], size: int, value: dict[str, Tensor]) -> None:
        if size > self.max_bytes:
            return
        self._items[key] = (size, value)
        self.bytes += size
        while self.bytes > self.max_bytes:
            _, (old, _) = self._items.popitem(last=False)
            self.bytes -= old


class RoutedExperts(Mapping[int, dict[str, Tensor]]):
    """1 層の routed expert（実行器の形: gate・gate.scale・gate.global・up・down の 9 tensor）。

    常駐 pool（`ResidentPool`）があれば置き場の1行をコピーせずに使う。pool 外の expert（P2T の許可集合の外。
    設計上は起きない）は file から読み、`misses` に数える。常駐 pool が無い時（検証用）は bytes 上限の LRU で読む。
    位置表と読みは部品 B の `routed.source`（`parse_offsets`・`ExpertSource`）を使い回す。
    """

    def __init__(self, layer: int, experts: int, source: ExpertSource, resident: ResidentPool | SourceDynamicResident | None,
                 cache: _ExpertCache) -> None:
        self._layer, self._experts, self._source, self._resident, self._cache = layer, experts, source, resident, cache

    @property
    def layer(self) -> int:
        """この expert 群が属する層（0 始まり）。hybrid の経路が常駐 pool の層を引くために使う（読取りのみ）。"""
        return self._layer

    def __len__(self) -> int:
        return self._experts

    def __iter__(self) -> Iterator[int]:
        return iter(range(self._experts))

    def __contains__(self, key: object) -> bool:
        return type(key) is int and 0 <= key < self._experts

    def __getitem__(self, expert: int) -> dict[str, Tensor]:
        if not self.__contains__(expert):
            raise KeyError(expert)
        record = self._source.record(self._layer, expert)
        if self._resident is not None:
            if isinstance(self._resident, SourceDynamicResident):
                # 動的 cache: 常駐に加え、検証 block 中の予備 slot の値も計算に使う（DynamicResident.get が BLOCK する）。
                raw = self._resident.get(self._layer, expert)
                return _split_expert(self._layer, expert, record, raw)
            raw = self._resident.raw(self._layer, expert)
            if raw is None:
                self._resident.misses += 1
                raw = read_expert_array(self._source, self._layer, expert)
            return _split_expert(self._layer, expert, record, raw)
        hit = self._cache.get((self._layer, expert))
        if hit is not None:
            return hit
        value = _split_expert(self._layer, expert, record, read_expert_array(self._source, self._layer, expert))
        self._cache.reads += 1
        self._cache.put((self._layer, expert), record.size, value)
        return value


@dataclass(frozen=True)
class ExpertPiece:
    """expert の連続 bytes の中の1 tensor（参照 loader と device 経路が共有する切出し規則）。"""

    key: str
    begin: int
    size: int
    dtype: str
    shape: tuple[int, ...]


_PIECE_NAME = re.compile(rf"{re.escape(PREFIX)}layers\.([0-9]+)\.mlp\.experts\.([0-9]+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2)")


def expert_pieces(layer: int, expert: int, record: ExpertRecord) -> list[ExpertPiece]:
    """expert の9 tensor の位置と key を返す（expert 先頭からの byte 位置）。名前・個数が違えば BLOCK する。

    E-H18 B: 名前の正規表現は 1 回だけ compile する（従来は expert ごとに層・expert 番号を埋めた式を組み立て、re の cache から溢れて
    1 個 約 0.43ms かかっていた）。層・expert の番号は 10 進の文字列として完全一致を求める（従来の式と同じ判定）。
    """
    out: list[ExpertPiece] = []
    want = (str(layer), str(expert))
    for t in record.tensors:
        m = _PIECE_NAME.fullmatch(t.name)
        if m is None or (m[1], m[2]) != want:
            raise BlockError(f"BLOCK unexpected routed tensor name: {t.name}")
        key = m[3] + {"weight": "", "weight_scale": ".scale", "weight_scale_2": ".global"}[m[4]]
        if t.dtype not in ("U8", "F8_E4M3", "F32"):
            raise BlockError(f"BLOCK unexpected routed tensor dtype: {t.name} {t.dtype}")
        out.append(ExpertPiece(key=key, begin=t.offset - record.offset, size=t.size, dtype=t.dtype, shape=t.shape))
    if len(out) != 9:
        raise BlockError(f"BLOCK routed expert does not have 9 tensors: layer {layer} expert {expert}")
    return out


def _detect_raw_blob_spec(source: Any, layers: int, experts: int) -> dict[str, Any] | None:
    """全 (layer, expert) が MLX 1-blob ゼロコピー pread 互換の同一オンディスク配置なら配置辞書を返す。"""
    if layers < 1 or experts < 1 or not callable(getattr(source, "read_into", None)):
        return None
    rec0 = source.record(0, 0)
    try:
        pieces0 = expert_pieces(0, 0, rec0)
    except BlockError:
        return None
    by_key = {p.key: p for p in pieces0}
    w_shapes: dict[str, tuple[int, int]] = {}
    s_shapes: dict[str, tuple[int, int]] = {}
    offs: dict[str, int] = {}
    for proj in ("gate", "up", "down"):
        pw = by_key.get(proj)
        ps = by_key.get(proj + ".scale")
        pg = by_key.get(proj + ".global")
        if pw is None or ps is None or pg is None:
            return None
        if pw.dtype != "U8" or len(pw.shape) != 2 or pw.shape[1] % 4 != 0:
            return None
        out_dim, half = int(pw.shape[0]), int(pw.shape[1])
        if ps.dtype != "F8_E4M3" or ps.shape != (out_dim, half * 2 // 16):
            return None
        if pg.dtype != "F32" or pg.size != 4:
            return None
        if pw.size != out_dim * half or ps.size != out_dim * (half * 2 // 16):
            return None
        w_shapes[proj] = (out_dim, half // 4)
        s_shapes[proj] = (out_dim, int(ps.shape[1]))
        offs[proj + "_w"] = pw.begin
        offs[proj + "_s"] = ps.begin
        offs[proj + "_g"] = pg.begin
    if (offs["gate_w"] % 8 != 0 or offs["up_w"] % 4 != 0 or offs["down_w"] % 8 != 0
            or offs["gate_g"] % 4 != 0 or offs["up_g"] % 4 != 0 or offs["down_g"] % 4 != 0):
        return None
    total_bytes = int(rec0.size)
    prefix0 = f"{PREFIX}layers.0.mlp.experts.0."
    if any(not t.name.startswith(prefix0) for t in rec0.tensors):
        return None
    expected_meta = tuple((t.offset - rec0.offset, t.size, t.dtype, t.shape) for t in rec0.tensors)
    expected_suffix = tuple(t.name.removeprefix(prefix0) for t in rec0.tensors)
    for layer in range(layers):
        for expert in range(experts):
            rec = source.record(layer, expert)
            if rec.size != total_bytes or len(rec.tensors) != 9:
                return None
            pre = f"{PREFIX}layers.{layer}.mlp.experts.{expert}."
            for t, (rel, sz, dt, sh), suf in zip(rec.tensors, expected_meta, expected_suffix, strict=True):
                if (t.offset - rec.offset) != rel or t.size != sz or t.dtype != dt or t.shape != sh or t.name != pre + suf:
                    return None
    return {
        "w_shapes": w_shapes,
        "s_shapes": s_shapes,
        "off_wg": offs["gate_w"],
        "off_sg": offs["gate_s"],
        "off_wu": offs["up_w"],
        "off_su": offs["up_s"],
        "off_wd": offs["down_w"],
        "off_sd": offs["down_s"],
        "off_gg": offs["gate_g"],
        "off_gu": offs["up_g"],
        "off_gd": offs["down_g"],
        "total_bytes": total_bytes,
    }


def _split_expert_numpy(layer: int, expert: int, record: ExpertRecord, raw: np.ndarray, *,
                        pieces: list[ExpertPiece] | tuple[ExpertPiece, ...] | None = None) -> dict[str, np.ndarray]:
    """expert の連続 bytes を 9 つの numpy 配列へ直接切り出す（MLX 用。PyTorch を経由せず thread 安全）。"""
    out: dict[str, np.ndarray] = {}
    for p in (pieces if pieces is not None else expert_pieces(layer, expert, record)):
        chunk = raw[p.begin:p.begin + p.size]
        if p.dtype in ("U8", "F8_E4M3"):
            out[p.key] = chunk.reshape(p.shape)
        else:
            out[p.key] = np.frombuffer(chunk.tobytes(), dtype="<f4").copy().reshape(p.shape)
    for proj in ("gate", "up", "down"):
        gl = out[proj + ".global"].reshape(-1)
        if gl.size != 1 or not np.isfinite(gl[0]) or float(gl[0]) <= 0.0:
            raise BlockError("BLOCK NVFP4 global must be a finite positive FP32 scalar")
    return out


def _split_expert(layer: int, expert: int, record: ExpertRecord, raw: np.ndarray) -> dict[str, Tensor]:
    """expert の連続 bytes を 9 tensor に分ける。packed code と block scale はコピーしない（置き場の view）。

    NVFP4 の global の正値検査は読込み時にここで 1 回だけ行う（計算の呼出しでは検査しない）。
    """
    from vtrino_engine.backends.reference.ops import nvfp4_global_checked

    out: dict[str, Tensor] = {}
    for p in expert_pieces(layer, expert, record):
        chunk = raw[p.begin:p.begin + p.size]
        if p.dtype in ("U8", "F8_E4M3"):
            out[p.key] = torch.from_numpy(chunk).reshape(p.shape)
        else:
            out[p.key] = torch.from_numpy(np.frombuffer(chunk.tobytes(), dtype="<f4").copy()).reshape(p.shape)
    for proj in ("gate", "up", "down"):
        nvfp4_global_checked(out[proj + ".global"])
    return out


def _readonly_tensor(array: np.ndarray) -> Tensor:
    """読取り専用の memmap（MAP_SHARED・PROT_READ）を torch の tensor として包む（値は書き換えない）。

    E-H18 実機（RTX 3060・RAM 31GiB、2026-12-05）: 写し書き（mode="c"、MAP_PRIVATE の書込み可）は、Linux の既定
    （vm.overcommit_memory=0）で写像全体が commit に数えられ、48GB の N-gram 表が RAM 31GiB の host で ENOMEM になった。
    読取り専用の写像は commit に数えられない。torch は書込み不可の配列に警告を出すので、その警告だけを抑える。
    """
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(array)


def _memmap_bf16(path: Path, tensor: DistTensor) -> Tensor:
    """検証済みの BF16 tensor を file の読取り専用の memmap として torch の BF16 で返す（E-H19）。"""
    if len(tensor.spec.shape) != 2:
        raise BlockError("BLOCK memmap of a BF16 table needs a 2-D tensor")
    rows, cols = tensor.spec.shape
    raw = np.memmap(path, dtype=np.int16, mode="r", offset=tensor.file_offset, shape=(rows, cols))
    return _readonly_tensor(raw).view(torch.bfloat16)


def _ngram_table(root: Path, name: str, spec_rows: int, spec_width: int) -> Tensor:
    """N-gram 表（E4M3 [rows,width]）を memmap の torch tensor として開く（引いた行だけが page-in される）。"""
    path = safe_path(root, "ngram/ngram.safetensors")
    tensors = read_tensors(path)
    tensor = tensors[name]
    if tensor.spec.dtype != "F8_E4M3" or tensor.spec.shape != (spec_rows, spec_width):
        raise BlockError("BLOCK N-gram table dtype/shape does not match config")
    table = np.memmap(path, dtype=np.uint8, mode="r", offset=tensor.file_offset, shape=(spec_rows, spec_width))
    return _readonly_tensor(table)


def load_distribution(root: Path, *, manifest_sha256: str, expert_cache_bytes: int = 2**30,
                      resident_slots: int | None = None,
                      resident_factory: ResidentFactory | None = None, dynamic: bool = False,
                      dynamic_factory: DynamicFactory | None = None, reserve_slots: int = 0,
                      procedural_routed: bool = False, allow_legacy_policy: bool = False,
                      verified: Any = None, load_drafter: bool = True,
                      non_routed_nvfp4: bool = False) -> LoadedModel:
    """配布物を読み、実行器の重み一式を返す。manifest の SHA を外部 pin で照合してから読む（不一致は BLOCK）。

    resident_slots を与えると pool を常駐させる置き場（slot 数＝P2T budget）を作る（`LoadedModel.resident`）。
    pool の切替えは呼出側が `resident.switch`／`resident.pool_loader` で行う。None は検証用の LRU 読み。

    resident_factory を与えると常駐の置き場は RAM の numpy（`ResidentPool`）ではなく factory が作る（MLX は
    置き場の MLX 配列だけを持つ）。その時 `ResidentPool` は作らず、expert の値は RAM に複製しない（LRU も無効）。
    factory の expert 読みは `(層, expert) → dict` の関数で、置き場の差分読込からだけ呼ばれる。
    """
    if dynamic and resident_slots is None:
        raise BlockError("BLOCK dynamic loading requires resident_slots")
    if dynamic and resident_factory is not None and dynamic_factory is None:
        raise BlockError("BLOCK dynamic loading does not accept a fixed resident factory (use dynamic_factory for MLX)")
    if dynamic_factory is not None and not dynamic:
        raise BlockError("BLOCK dynamic_factory requires dynamic=True")
    if resident_factory is not None and resident_slots is None:
        raise BlockError("BLOCK a resident factory requires resident_slots (the pool budget)")
    root = Path(root)
    from vtrino_engine.config.resolved import distribution_policy
    from vtrino_engine.dist.preflight import preflight

    verified = preflight(root, manifest_sha256=manifest_sha256) if verified is None else verified
    if verified.root != root or verified.manifest_sha256 != manifest_sha256:
        raise BlockError("BLOCK verified distribution root/pin mismatch")
    manifest = verified.manifest
    distribution_policy(manifest, allow_legacy=allow_legacy_policy)
    config = read_json(safe_path(root, "config.json"))
    cfg = geometry_from_hf(config)
    files: dict[str, Any] = manifest.get("files", {})
    weights: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    checked: dict[str, Tensor] = {}
    table_name, rows, width, _parts = ngram_geometry(config)
    nv4_entries: dict[str, tuple[DistTensor, DistTensor, DistTensor, str, tuple[int, int]]] = {}
    if non_routed_nvfp4:
        nv4_files = sorted(f for f in files if f.startswith("non-routed-nvfp4/") and f.endswith(".safetensors"))
        if not nv4_files:
            raise BlockError(
                "BLOCK distribution does not contain non-routed-nvfp4/ weights; "
                "generate them with `python -m vtrino_engine.dist.non_routed_nvfp4 <root> --update-manifest`",
            )
        for fname in nv4_files:
            nv_tensors = read_tensors(safe_path(root, fname))
            bases: set[str] = set()
            for tname in nv_tensors:
                if tname.endswith(".weight_scale_2"):
                    bases.add(tname.removesuffix("_scale_2"))
                elif tname.endswith(".weight_scale"):
                    bases.add(tname.removesuffix("_scale"))
                elif tname.endswith(".weight"):
                    bases.add(tname)
                else:
                    raise BlockError(f"BLOCK unexpected tensor in non-routed-nvfp4/: {tname}")
            for base in sorted(bases):
                if base not in nv_tensors or (base + "_scale") not in nv_tensors or (base + "_scale_2") not in nv_tensors:
                    raise BlockError(f"BLOCK incomplete NVFP4 triplet in {fname}: {base}")
                wt, st, gt = nv_tensors[base], nv_tensors[base + "_scale"], nv_tensors[base + "_scale_2"]
                if wt.spec.dtype != "U8" or len(wt.spec.shape) != 2:
                    raise BlockError(f"BLOCK invalid NVFP4 weight dtype/shape in {fname}: {base}")
                o_dim, k_half = wt.spec.shape
                k_dim = k_half * 2
                if k_dim % 16 != 0:
                    raise BlockError(f"BLOCK NVFP4 width must be divisible by 16 in {fname}: {base}")
                if st.spec.dtype != "F8_E4M3" or st.spec.shape != (o_dim, k_dim // 16):
                    raise BlockError(f"BLOCK invalid NVFP4 block scale in {fname}: {base}")
                if gt.spec.dtype != "F32" or gt.spec.shape != (1,):
                    raise BlockError(f"BLOCK invalid NVFP4 global scale in {fname}: {base}")
                target = executor_name(base)
                if target is None or base in nv4_entries:
                    raise BlockError(f"BLOCK invalid or duplicate NVFP4 overlay target: {base}")
                nv4_entries[base] = (wt, st, gt, target, (o_dim, k_dim))
    matched_nv4: set[str] = set()
    for name in sorted(f for f in files if f.startswith("non-routed/") and f.endswith(".safetensors")):
        path = safe_path(root, name)
        for tname, tensor in read_tensors(path).items():
            if tname in nv4_entries:
                exp_shape = nv4_entries[tname][4]
                if tensor.spec.dtype not in ("F8_E4M3", "U8") or tensor.spec.shape != exp_shape:
                    raise BlockError(f"BLOCK NVFP4 overlay target is not a matching FP8 matrix: {tname}")
                matched_nv4.add(tname)
                continue
            if tname.endswith(".weight_scale"):
                base_name = tname.removesuffix("_scale")
                if base_name in nv4_entries:
                    continue
                scales[base_name] = _torch(tensor)
                continue
            target = executor_name(tname)
            if target is None:
                if not tname.endswith(_PLE_CHECKED):
                    raise BlockError(f"BLOCK undefined handling for distribution tensor: {tname}")
                checked[tname] = _torch(tensor)
                continue
            # E-H19: embedding（BF16、実寸 約 1.27GB）は行だけ引く表なので、全体を RAM へ読まず file の memmap で持つ
            # （N-gram 表と同じ。引いた行だけが page-in され、page cache は OS が回収できる）。値は全体を読んだ場合と同じ。
            value = _memmap_bf16(path, tensor) if target == "embed.weight" and tensor.spec.dtype == "BF16" else _torch(tensor)
            if target.endswith("conv1d.weight"):
                if value.ndim != 3 or value.shape[1] != 1:
                    raise BlockError(f"BLOCK conv1d shape is not [C,1,K]: {tname}")
                value = value.reshape(value.shape[0], value.shape[2])
            if target in weights:
                raise BlockError(f"BLOCK duplicate executor weight name: {target}")
            weights[target] = value
    if matched_nv4 != set(nv4_entries):
        extra_nv4 = sorted(set(nv4_entries) - matched_nv4)
        raise BlockError(f"BLOCK NVFP4 overlay has targets not present in non-routed/: {extra_nv4[:3]}")
    for base, (wt, st, gt, target, _shape) in nv4_entries.items():
        if target in weights:
            raise BlockError(f"BLOCK duplicate executor weight name from NVFP4 overlay: {target}")
        g_t = _torch(gt).reshape(1)
        if not bool(torch.isfinite(g_t).all().item()) or float(g_t.item()) <= 0.0:
            raise BlockError(f"BLOCK non-finite or non-positive NVFP4 global scale: {base}")
        weights[target] = _torch(wt)
        weights[target + ".scale"] = _torch(st)
        weights[target + ".global"] = g_t
    for base, scale in scales.items():
        target = executor_name(base)
        if target is None or target not in weights or weights[target].dtype != torch.uint8:
            raise BlockError(f"BLOCK FP8 scale has no target, or the target is not FP8: {base}")
        weights[target + ".scale"] = _bf16_scale(scale, base)
    _ple(root, cfg, weights, checked, table_name, rows, width)
    table = parse_offsets(read_json(safe_path(root, "routed/expert-offsets.json")), layers=cfg.layers,
                          experts=cfg.experts, tensors_per_expert=9)
    source = _routed_source(root, table, manifest, procedural_routed=procedural_routed, cfg=cfg)
    if dynamic_factory is not None:
        # 動的 cache の置き場は factory（MLX）が持つ。RAM の SourceDynamicResident と RoutedExperts は作らない（二重持ちを作らない）。
        # MLX 動的読込は PyTorch を経由せず numpy 配列へ直接切り出し、worker thread から安全に並列 pread できるようにする。
        _pieces_cache: dict[tuple[int, int], tuple[ExpertPiece, ...]] = {}

        def _cached_pieces(layer: int, expert: int, record: ExpertRecord) -> tuple[ExpertPiece, ...]:
            key = (layer, expert)
            hit = _pieces_cache.get(key)
            if hit is not None:
                return hit
            built = tuple(expert_pieces(layer, expert, record))
            _pieces_cache[key] = built
            return built

        def get_dynamic_expert(layer: int, expert: int) -> dict[str, np.ndarray]:
            record = source.record(layer, expert)
            return _split_expert_numpy(layer, expert, record, read_expert_array(source, layer, expert),
                                       pieces=_cached_pieces(layer, expert, record))

        def _read_into_dict(layer: int, expert: int, buf: np.ndarray) -> dict[str, np.ndarray]:
            """呼出側が用意した再利用バッファへ直接 pread し 9 tensor view を返す（即座にコピーする pack_expert_blob 専用）。"""
            record = source.record(layer, expert)
            source.read_into(layer, expert, buf)
            return _split_expert_numpy(layer, expert, record, buf, pieces=_cached_pieces(layer, expert, record))

        def _record_key(layer: int, expert: int) -> tuple[str, int]:
            rec = source.record(layer, expert)
            return rec.file, rec.offset

        get_dynamic_expert.record_key = _record_key  # type: ignore[attr-defined]
        get_dynamic_expert.read_into_dict = _read_into_dict  # type: ignore[attr-defined]

        if resident_slots is None:  # 上で検査済み
            raise BlockError("BLOCK a dynamic factory requires resident_slots (the cache capacity)")
        # 1 expert の bytes は全 expert で同じ（既存の SourceDynamicResident と同じ検査）。MLX の置き場の読込み計上に使う（A11）。
        sizes = {source.record(layer, expert).size for layer in range(cfg.layers) for expert in range(cfg.experts)}
        if len(sizes) != 1:
            raise BlockError("BLOCK routed expert bytes differ per expert (do not fit the dynamic cache)")
        raw_blob_spec = _detect_raw_blob_spec(source, cfg.layers, cfg.experts)
        if raw_blob_spec is not None:
            get_dynamic_expert.raw_blob_spec = raw_blob_spec  # type: ignore[attr-defined]
            get_dynamic_expert.read_raw_into = source.read_into  # type: ignore[attr-defined]
        store_obj = dynamic_factory(SharedStore(slots=resident_slots, layers=cfg.layers, experts=cfg.experts, min_k=cfg.top_k, reserve=reserve_slots),
                                    get_dynamic_expert, sizes.pop())
        resident = store_obj.resident  # 動的置き場の LRU（DynamicResident）。値は factory の置き場が持つ。
        if not isinstance(resident, DynamicResident):
            raise BlockError("BLOCK dynamic factory must return a store whose resident is a DynamicResident")
        experts: dict[int, Any] = {layer: store_obj.layer(layer) for layer in range(cfg.layers)}
    elif resident_factory is not None:
        # 常駐の置き場は factory（MLX）が持つ。numpy の ResidentPool・expert の LRU は作らない（二重持ちを作らない）。
        def get_expert(layer: int, expert: int) -> dict[str, Tensor]:
            record = source.record(layer, expert)
            return _split_expert(layer, expert, record, read_expert_array(source, layer, expert))

        if resident_slots is None:  # 上で検査済み（factory には寸法が要る）
            raise BlockError("BLOCK a resident factory requires resident_slots (the pool budget)")
        store = SharedStore(slots=resident_slots, layers=cfg.layers, experts=cfg.experts, min_k=cfg.top_k)
        resident = resident_factory(store, get_expert)
        experts = {layer: resident.layer(layer) for layer in range(cfg.layers)}
    else:
        resident = None
        if resident_slots is not None:
            store = SharedStore(slots=resident_slots, layers=cfg.layers, experts=cfg.experts, min_k=cfg.top_k, reserve=reserve_slots if dynamic else 0)
            resident = SourceDynamicResident(source, store) if dynamic else ResidentPool(source, store)
        cache = _ExpertCache(0 if dynamic else expert_cache_bytes)
        experts = {layer: RoutedExperts(layer, cfg.experts, source, resident, cache) for layer in range(cfg.layers)}
    kv = {name: _torch(t) for name, t in read_tensors(safe_path(root, "kv/k-scales.safetensors")).items()}
    kv_scale: dict[int, float] = {}
    for layer in range(cfg.layers):
        if cfg.is_qsa(layer):
            k_scale = kv.get(f"layers.{layer}.k_scale")
            if k_scale is None or k_scale.numel() != 1:
                raise BlockError(f"BLOCK QSA layer {layer} has no K scale")
            kv_scale[layer] = float(k_scale.reshape(()))
    for family in ("P1s", "D1"):
        if not safe_path(root, f"prouter/{family}").is_dir():
            raise BlockError(f"BLOCK distribution has no PromptRouter-{family} (prouter/{family}); no fallback router is used")
    params = P2TParams(p1s=load_hf_p1s(safe_path(root, "prouter/P1s"), expected_layers=cfg.layers, expected_experts=cfg.experts),
                       d1=load_hf_d1(safe_path(root, "prouter/D1"), expected_layers=cfg.layers, expected_experts=cfg.experts))
    drafter = _load_drafter(root, manifest, files, cfg) if load_drafter else None
    return LoadedModel(cfg, weights, experts, kv_scale, params, manifest_sha256, resident, drafter)


def _load_drafter(root: Path, manifest: dict[str, Any], files: dict[str, Any], cfg: Geometry) -> DrafterSpec | None:
    """配布の DFlash2 drafter を検査して読む。drafter の file も manifest の drafter 項目も無ければ None（投機は Engine が決める）。

    manifest・file の検査は `dist.drafter_manifest`（MLX と共有）。形状（学習側 config の寸法）は配布の hidden・層数と一致し、
    重みは学習側の名前・形状・dtype（F32）の集合と一致すること。
    """
    checked = check_drafter_item(root, manifest, files)
    if checked is None:
        return None
    from vtrino_engine.dist.drafter_manifest import validate_drafter_payload

    validate_drafter_payload(safe_path(root, "drafter"), hidden=cfg.hidden)
    shape_doc = read_json(safe_path(root, "drafter/config.json"))
    shape = _drafter_shape(shape_doc)
    if shape.hidden != cfg.hidden or shape.layers != len(shape.layer_ids):
        raise BlockError(f"BLOCK drafter hidden/layers do not match the distribution (drafter hidden {shape.hidden}, model hidden {cfg.hidden})")
    tensors = {name: _drafter_tensor(t, name) for name, t in read_tensors(safe_path(root, "drafter/model.safetensors")).items()}
    try:
        weights = DrafterWeights.from_tensors(shape, tensors)
    except ValueError as exc:
        raise BlockError(str(exc)) from exc
    supported = tuple(int(b) for b in checked.get("supported_blocks", (checked["block"],)))
    return DrafterSpec(repo_id=checked["repo_id"], revision=checked["revision"], block=checked["block"],
                       shape=shape, weights=weights, supported_blocks=supported)


def _drafter_shape(doc: dict[str, Any]) -> DrafterShape:
    """drafter/config.json の形状を読む（キーの集合が一致しなければ BLOCK）。"""
    doc = drafter_shape_doc(doc)
    try:
        return DrafterShape(hidden=doc["hidden"], layers=doc["layers"], heads=doc["heads"], kv_heads=doc["kv_heads"],
                            head_dim=doc["head_dim"], intermediate=doc["intermediate"], layer_ids=doc["layer_ids"],
                            vocab=doc["vocab"], mask_id=doc["mask_id"], rank=doc["rank"], top_k=doc["top_k"],
                            group=doc["group"], taps=doc["taps"], window=doc["window"],
                            rope_theta=float(doc["rope_theta"]), eps=float(doc["eps"]))
    except (TypeError, ValueError) as exc:
        raise BlockError(f"BLOCK drafter shape is invalid: {exc}") from exc


_DRAFTER_SHAPE_KEYS = ("hidden", "layers", "heads", "kv_heads", "head_dim", "intermediate", "layer_ids", "vocab", "mask_id",
                       "rank", "top_k", "group", "taps", "window", "rope_theta", "eps")


def _drafter_tensor(tensor: DistTensor, name: str) -> Tensor:
    """drafter の tensor を配布の dtype（BF16・U8・F8_E4M3 の raw code・F32）として読む。形式の照合は DrafterWeights.from_tensors。

    それ以外の dtype は BLOCK（黙って変換しない）。
    """
    if tensor.spec.dtype not in ("BF16", "U8", "F8_E4M3", "F32"):
        raise BlockError(f"BLOCK drafter tensor dtype is not in the distribution form: {name} {tensor.spec.dtype}")
    return _torch(tensor)


def _routed_source(root: Path, table: dict[tuple[int, int], ExpertRecord], manifest: dict[str, Any], *,
                   procedural_routed: bool, cfg: Geometry) -> Any:
    """expert の読込み源を manifest の `routed_source` で決める（黙って切り替えない）。

    既定（未記載・本番の配布）は file の `ExpertSource`。`synthetic-procedural` の配布は、呼出し側の明示の opt-in
    （`procedural_routed=True`、検査用）の時だけ読む。opt-in なしの procedural、opt-in ありの本番配布、未知の値は BLOCK する。
    """
    declared = manifest.get("routed_source")
    if declared is None:
        if procedural_routed:
            raise BlockError("BLOCK procedural_routed opt-in given for a production distribution (no synthetic-procedural source)")
        return ExpertSource(root, table)
    if declared != PROCEDURAL_SOURCE:
        raise BlockError(f"BLOCK unknown routed_source in manifest: {declared!r}")
    if not procedural_routed:
        raise BlockError(f"BLOCK {PROCEDURAL_SOURCE} distribution is synthetic: pass procedural_routed=True for a check (never for production)")
    return ProceduralExpertSource(root, table, hidden=cfg.hidden, intermediate=cfg.intermediate)


def _ple(root: Path, cfg: Geometry, weights: dict[str, Tensor], checked: dict[str, Tensor], table_name: str,
         rows: int, width: int) -> None:
    """PLE の表（memmap）と global を入れ、head の語彙・offset が式と一致することを検査する。"""
    if len(cfg.ple_layers) != 1:
        raise BlockError("BLOCK only one PLE layer is supported")
    layer = cfg.ple_layers[0]
    pre = f"{PREFIX}layers.{layer}.ple.ple_embedding."
    if table_name != pre + "ngram_embedding.weight":
        raise BlockError("BLOCK N-gram table layer does not match config PLE layer")
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes = ngram_sizes(cfg.ngram_base, heads)
    offsets = [0]
    for s in sizes[:-1]:
        offsets.append(offsets[-1] + s)
    if (checked.get(pre + "ngram_heads_vocab_sizes") is None or checked[pre + "ngram_heads_vocab_sizes"].tolist() != list(sizes)
            or checked.get(pre + "ngram_heads_offsets") is None or checked[pre + "ngram_heads_offsets"].tolist() != offsets):
        raise BlockError("BLOCK N-gram head vocabulary/offset does not match the config formula")
    mults = checked.get(pre + "layer_multipliers")
    if mults is None or mults.tolist() != list(ngram_multipliers(cfg.ngram_seed, cfg.vocab, cfg.ngram_size)):
        raise BlockError("BLOCK N-gram layer_multipliers do not match the executor formula (seed 1234)")
    weights[f"layers.{layer}.ple.table"] = _ngram_table(root, table_name, rows, width)
    global_raw = read_tensors(safe_path(root, "ngram/ngram.safetensors"))[table_name.removesuffix("weight") + "weight_scale"]
    weights[f"layers.{layer}.ple.table.global"] = _torch(global_raw).reshape(())

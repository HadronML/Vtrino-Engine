"""referenceの会話boundary。KV/完成keyを持たず、長さと独立した小状態だけを保存する。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.state import RefState
from vtrino_engine.errors import BlockError

CPU_DEVICE = torch.device("cpu")


@dataclass(frozen=True, eq=False)
class ConversationBoundary:
    """登録された同一handleだけを受けるプロセス内の印。ownerはstateではなく不透明token。"""

    owner: object
    cfg: Geometry
    identity: str
    epoch: int
    position: int
    small: dict[str, object]
    tails: dict[int, tuple[Tensor, tuple[int, ...]]]
    scales: dict[int, float]
    kind: str = "conversation"
    version: int = 1


def _tensor(value: object, shape: tuple[int, ...], dtype: torch.dtype, name: str,
            device: torch.device = CPU_DEVICE) -> Tensor:
    """長さを含むschemaと指定deviceを検査する。大KVの値の全走査はしない。"""
    if not isinstance(value, Tensor) or tuple(value.shape) != shape or value.dtype != dtype or value.device != device:
        raise BlockError(f"BLOCK conversation state shape/dtype/device: {name}")
    return value


def _small_schema(g: Geometry) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """文脈長に依らない再帰・畳込み状態の正確な形。"""
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    channels = 2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim
    for layer in range(g.layers):
        if not g.is_qsa(layer):
            shapes[f"gdn.{layer}.ctx"] = ((channels, g.conv_width - 1), torch.bfloat16)
            shapes[f"gdn.{layer}.S"] = ((g.value_heads, g.key_dim, g.value_dim), torch.float32)
        if layer in g.ple_layers:
            shapes[f"ple.{layer}.conv"] = (((g.ple_conv - 1) * g.ngram_size, g.streams * g.hidden), torch.bfloat16)
    return shapes


def _check_small(data: dict[str, object], g: Geometry, device: torch.device = CPU_DEVICE) -> None:
    """小状態の欠落・未知key・履歴の語彙外を拒否する。"""
    schema = _small_schema(g)
    history_keys = {f"ngram.{layer}.history" for layer in g.ple_layers}
    if set(data) != set(schema) | history_keys:
        raise BlockError("BLOCK conversation small state keys (missing or unknown)")
    for key, (shape, dtype) in schema.items():
        t = _tensor(data[key], shape, dtype, key, device)
        if not bool(torch.isfinite(t).all()):
            raise BlockError(f"BLOCK conversation nonfinite small state: {key}")
    for key in history_keys:
        value = data[key]
        if (not isinstance(value, list) or len(value) != g.ngram_size - 1
                or any(type(t) is not int or not 0 <= t < g.vocab for t in value)):
            raise BlockError("BLOCK conversation ngram history schema")


def layout(st: RefState, position: int, device: torch.device = CPU_DEVICE, kv_device: torch.device | None = None) -> tuple[
    dict[str, object], dict[int, tuple[Tensor, tuple[int, ...]]], dict[int, float]
]:
    """forward完了位置で全層のschemaを照合し、小状態への一時参照だけを返す。

    kv_device（E-H19 7）: KV の code（`kv.{l}.k/v/vs/vg`）の置き場。None は device と同じ。kv_placement=ram_pinned では host。
    """
    kv_dev = device if kv_device is None else kv_device
    if st.frozen or type(position) is not int or not 0 <= position <= st.cfg.max_tokens:
        raise BlockError("BLOCK conversation live position/frozen state")
    if position == 0:
        if st.data:
            raise BlockError("BLOCK conversation nonempty initial state")
        return {}, {}, {}
    g = st.cfg
    small = {key: value for key, value in st.data.items() if key.startswith(("gdn.", "ple.", "ngram."))}
    _check_small(small, g, device)
    expected = set(small)
    tails: dict[int, tuple[Tensor, tuple[int, ...]]] = {}
    scales: dict[int, float] = {}
    for layer in range(g.layers):
        if not g.is_qsa(layer):
            continue
        prefix = f"kv.{layer}"
        shapes = {"k": (position, g.kv_heads, g.head_dim), "v": (position, g.kv_heads, g.head_dim // 2),
                  "vs": (position, g.kv_heads, g.head_dim // 16), "vg": (position, g.kv_heads, 1)}
        for suffix, shape in shapes.items():
            key = prefix + "." + suffix
            _tensor(st.data.get(key), shape, torch.float32 if suffix == "vg" else torch.uint8, key, kv_dev)
            expected.add(key)
        scale = st.data.get(prefix + ".scale")
        if type(scale) is not float or not math.isfinite(scale) or scale <= 0 or float(np.float32(scale)) != scale:
            raise BlockError("BLOCK conversation K scale schema")
        scales[layer] = scale
        expected.add(prefix + ".scale")
        key = f"idx.{layer}"
        idx = st.data.get(key)
        if not isinstance(idx, dict) or set(idx) != {"groups", "tail", "tail_pos"}:
            raise BlockError("BLOCK conversation indexer state keys")
        _tensor(idx["groups"], (position // 4, g.index_dim), torch.bfloat16, key + ".groups", device)
        tail = _tensor(idx["tail"], (position % 4, g.index_dim), torch.bfloat16, key + ".tail", device)
        tail_pos = tuple(range(position - position % 4, position))
        if (type(idx["tail_pos"]) is not tuple or idx["tail_pos"] != tail_pos
                or any(type(p) is not int for p in idx["tail_pos"]) or not bool(torch.isfinite(tail).all())):
            raise BlockError("BLOCK conversation indexer tail positions/values")
        tails[layer] = (tail, tail_pos)
        expected.add(key)
    if set(st.data) != expected:
        raise BlockError("BLOCK conversation state keys (missing or unknown)")
    return small, tails, scales


def capture(st: RefState, position: int, device: torch.device = CPU_DEVICE,
            kv_device: torch.device | None = None) -> ConversationBoundary:
    """長さ比例のtensorを複製/保持せず、boundaryを1個だけ登録する。"""
    small, tails, scales = layout(st, position, device, kv_device)
    copied: dict[str, object] = {k: v.detach().clone() if isinstance(v, Tensor) else list(cast(list[int], v)) for k, v in small.items()}
    mark = ConversationBoundary(st.owner, st.cfg, st.identity, st.conversation_epoch, position, copied,
                                {layer: (tail.detach().clone(), pos) for layer, (tail, pos) in tails.items()}, scales)
    st.conversation_marks["boundary"] = mark
    return mark


def validate(st: RefState, mark: object, live_position: int, device: torch.device = CPU_DEVICE,
             kv_device: torch.device | None = None) -> ConversationBoundary:
    """全検査を済ませるまでstateもLRUも変更しない。"""
    if (not isinstance(mark, ConversationBoundary) or st.conversation_marks.get("boundary") is not mark
            or mark.kind != "conversation" or mark.version != 1 or mark.owner is not st.owner
            or mark.cfg != st.cfg or mark.identity != st.identity or mark.epoch != st.conversation_epoch):
        raise BlockError("BLOCK conversation boundary retired or binding/schema mismatch")
    _, _, scales = layout(st, live_position, device, kv_device)
    if type(mark.position) is not int or not 0 <= mark.position <= live_position:
        raise BlockError("BLOCK conversation boundary has a future length")
    if mark.position:
        _check_small(mark.small, st.cfg, device)
        if scales != mark.scales or set(mark.tails) != set(scales):
            raise BlockError("BLOCK conversation saved scale/layers mismatch")
        for layer, (tail, pos) in mark.tails.items():
            _tensor(tail, (mark.position % 4, st.cfg.index_dim), torch.bfloat16, f"saved tail {layer}", device)
            if (pos != tuple(range(mark.position - mark.position % 4, mark.position))
                    or any(type(p) is not int for p in pos) or not bool(torch.isfinite(tail).all())):
                raise BlockError("BLOCK conversation saved tail positions/values")
    elif mark.small or mark.tails or mark.scales:
        raise BlockError("BLOCK conversation initial boundary payload")
    return mark


def restore(st: RefState, mark: ConversationBoundary, live_position: int, device: torch.device = CPU_DEVICE,
            kv_device: torch.device | None = None) -> None:
    """live prefixをsliceし、小状態のみ独立に戻す（保存側のtensorはliveへ貸さない）。"""
    validate(st, mark, live_position, device, kv_device)
    data: dict[str, object] = {}
    if mark.position:
        for key, value in mark.small.items():
            data[key] = value.detach().clone() if isinstance(value, Tensor) else list(cast(list[int], value))
        for layer, scale in mark.scales.items():
            prefix = f"kv.{layer}"
            for suffix in ("k", "v", "vs", "vg"):
                key = prefix + "." + suffix
                data[key] = cast(Tensor, st.data[key])[:mark.position]
            data[prefix + ".scale"] = scale
            idx = cast(dict[str, object], st.data[f"idx.{layer}"])
            tail, pos = mark.tails[layer]
            data[f"idx.{layer}"] = {"groups": cast(Tensor, idx["groups"])[:mark.position // 4],
                                    "tail": tail.clone(), "tail_pos": pos}
    st.data = data
    st.conversation_writes += 1

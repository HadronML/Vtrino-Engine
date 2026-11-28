"""MLX の会話 boundary（E-H15-3b 段c）。長さの印と小状態だけを独立に持ち、KV は live の prefix を slice する。

reference の `backends/reference/conversation.py` と同じ規則:
- boundary は長さ・GDN/PLE/N-gram の小状態・indexer の未完 tail・K の scale だけを保存する（大配列を保存しない）。
- 小状態は `mx.positive` で独立コピーし `mx.eval` で親の配列から切り離す（MLX の配列は不変なので共有は安全だが、
  親の大きな storage を boundary が抱えないよう、コピーを材料化してから保持する）。
- terminal は live の照合用の印（位置・epoch・書込み世代）だけで、payload を持たない。
- 全 schema を検査してから状態を変える（検査失敗時は state を変えない）。

torch を読まない（MLX の依存だけ）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.mlx.state import MLXState
from vtrino_engine.errors import BlockError

F32 = mx.float32
BF16 = mx.bfloat16
U8 = mx.uint8


@dataclass(frozen=True, eq=False)
class MLXConversationBoundary:
    """登録された同一 handle だけを受けるプロセス内の印（長さ・小状態・tail・scale）。"""

    owner: object
    cfg: Geometry
    identity: str
    epoch: int
    position: int
    small: dict[str, Any]
    tails: dict[int, tuple[mx.array, tuple[int, ...]]]
    scales: dict[int, float]
    kind: str = "conversation"
    version: int = 1


def _small_schema(g: Geometry) -> dict[str, tuple[tuple[int, ...], Any]]:
    """文脈長に依らない再帰・畳込み状態の正確な形と dtype（reference と同じ）。"""
    shapes: dict[str, tuple[tuple[int, ...], Any]] = {}
    channels = 2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim
    for layer in range(g.layers):
        if not g.is_qsa(layer):
            shapes[f"gdn.{layer}.ctx"] = ((channels, g.conv_width - 1), BF16)
            shapes[f"gdn.{layer}.S"] = ((g.value_heads, g.key_dim, g.value_dim), F32)
        if layer in g.ple_layers:
            shapes[f"ple.{layer}.conv"] = (((g.ple_conv - 1) * g.ngram_size, g.streams * g.hidden), BF16)
    return shapes


def _tensor(value: object, shape: tuple[int, ...], dtype: Any, name: str) -> mx.array:
    """形・dtype を検査する（値の全走査はしない）。"""
    if not isinstance(value, mx.array) or tuple(value.shape) != shape or value.dtype != dtype:
        raise BlockError(f"BLOCK conversation state shape/dtype: {name}")
    return value


def _check_small(data: dict[str, object], g: Geometry) -> None:
    """小状態の欠落・未知 key・有限値・N-gram 履歴の語彙を拒否する。"""
    schema = _small_schema(g)
    history_keys = {f"ngram.{layer}.history" for layer in g.ple_layers}
    if set(data) != set(schema) | history_keys:
        raise BlockError("BLOCK conversation small state keys (missing or unknown)")
    for key, (shape, dtype) in schema.items():
        t = _tensor(data[key], shape, dtype, key)
        if not bool(mx.all(mx.isfinite(t.astype(F32))).item()):
            raise BlockError(f"BLOCK conversation nonfinite small state: {key}")
    for key in history_keys:
        value = data[key]
        if (not isinstance(value, list) or len(value) != g.ngram_size - 1
                or any(type(t) is not int or not 0 <= t < g.vocab for t in value)):
            raise BlockError("BLOCK conversation ngram history schema")


def layout(st: MLXState, position: int) -> tuple[dict[str, object], dict[int, tuple[mx.array, tuple[int, ...]]], dict[int, float]]:
    """forward 完了位置で全層の schema を照合し、小状態・tail・scale への参照だけを返す（コピーしない）。"""
    if st.frozen or type(position) is not int or not 0 <= position <= st.cfg.max_tokens:
        raise BlockError("BLOCK conversation live position/frozen state")
    if position == 0:
        if st.data:
            raise BlockError("BLOCK conversation nonempty initial state")
        return {}, {}, {}
    g = st.cfg
    small = {key: value for key, value in st.data.items() if key.startswith(("gdn.", "ple.", "ngram."))}
    _check_small(small, g)
    expected = set(small)
    tails: dict[int, tuple[mx.array, tuple[int, ...]]] = {}
    scales: dict[int, float] = {}
    for layer in range(g.layers):
        if not g.is_qsa(layer):
            continue
        prefix = f"kv.{layer}"
        shapes = {"k": (position, g.kv_heads, g.head_dim), "v": (position, g.kv_heads, g.head_dim // 2),
                  "vs": (position, g.kv_heads, g.head_dim // 16), "vg": (position, g.kv_heads, 1)}
        for suffix, shape in shapes.items():
            key = prefix + "." + suffix
            _tensor(st.data.get(key), shape, F32 if suffix == "vg" else U8, key)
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
        _tensor(idx["groups"], (position // 4, g.index_dim), BF16, key + ".groups")
        tail = _tensor(idx["tail"], (position % 4, g.index_dim), BF16, key + ".tail")
        tail_pos = tuple(range(position - position % 4, position))
        if type(idx["tail_pos"]) is not tuple or idx["tail_pos"] != tail_pos:
            raise BlockError("BLOCK conversation indexer tail positions")
        tails[layer] = (tail, tail_pos)
        expected.add(key)
    if set(st.data) != expected:
        raise BlockError("BLOCK conversation state keys (missing or unknown)")
    return small, tails, scales


def _copy(value: object) -> object:
    """小状態を親の配列から切り離した独立コピーにする（mx.positive＋eval で材料化する）。"""
    if isinstance(value, mx.array):
        copied = mx.positive(value)
        mx.eval(copied)
        return copied
    return list(cast(list[int], value))


def capture(st: MLXState, position: int) -> MLXConversationBoundary:
    """長さ比例の tensor を保存せず、小状態と tail だけを独立コピーして boundary を 1 個登録する。"""
    small, tails, scales = layout(st, position)
    copied = {k: _copy(v) for k, v in small.items()}
    tails_copy = {layer: (cast(mx.array, _copy(tail)), pos) for layer, (tail, pos) in tails.items()}
    mark = MLXConversationBoundary(st.owner, st.cfg, st.identity, st.conversation_epoch, position, copied, tails_copy, scales)
    st.conversation_marks["boundary"] = mark
    return mark


def validate(st: MLXState, mark: object, live_position: int) -> MLXConversationBoundary:
    """全検査を済ませるまで state を変更しない。"""
    if (not isinstance(mark, MLXConversationBoundary) or st.conversation_marks.get("boundary") is not mark
            or mark.kind != "conversation" or mark.version != 1 or mark.owner is not st.owner
            or mark.cfg != st.cfg or mark.identity != st.identity or mark.epoch != st.conversation_epoch):
        raise BlockError("BLOCK conversation boundary retired or binding/schema mismatch")
    _, _, scales = layout(st, live_position)
    if type(mark.position) is not int or not 0 <= mark.position <= live_position:
        raise BlockError("BLOCK conversation boundary has a future length")
    if mark.position:
        _check_small(mark.small, st.cfg)
        if scales != mark.scales or set(mark.tails) != set(scales):
            raise BlockError("BLOCK conversation saved scale/layers mismatch")
        for layer, (tail, pos) in mark.tails.items():
            _tensor(tail, (mark.position % 4, st.cfg.index_dim), BF16, f"saved tail {layer}")
            if pos != tuple(range(mark.position - mark.position % 4, mark.position)):
                raise BlockError("BLOCK conversation saved tail positions")
    elif mark.small or mark.tails or mark.scales:
        raise BlockError("BLOCK conversation initial boundary payload")
    return mark


def restore(st: MLXState, mark: MLXConversationBoundary, live_position: int) -> None:
    """live prefix を slice し、上書きされる小状態だけを独立に戻す（保存側の配列は貸さない）。"""
    validate(st, mark, live_position)
    data: dict[str, object] = {}
    if mark.position:
        for key, value in mark.small.items():
            data[key] = _copy(value)
        for layer, scale in mark.scales.items():
            prefix = f"kv.{layer}"
            for suffix in ("k", "v", "vs", "vg"):
                key = prefix + "." + suffix
                data[key] = cast(mx.array, st.data[key])[: mark.position]
            data[prefix + ".scale"] = scale
            idx = cast(dict[str, object], st.data[f"idx.{layer}"])
            tail, pos = mark.tails[layer]
            data[f"idx.{layer}"] = {"groups": cast(mx.array, idx["groups"])[: mark.position // 4],
                                    "tail": _copy(tail), "tail_pos": pos}
    st.data = data
    st.conversation_writes += 1

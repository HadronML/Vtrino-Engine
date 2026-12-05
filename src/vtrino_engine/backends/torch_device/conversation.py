"""resident QSAを参照形の一時viewへ投影し、段aのschema/小状態保存を再利用する。"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vtrino_engine.backends.reference import conversation as ref
from vtrino_engine.backends.reference.state import RefState
from vtrino_engine.backends.torch_device.qsa_resident import RING, QSABuffers, QSAConversationGuard, QSAView, ResidentQSA
from vtrino_engine.errors import BlockError


@dataclass(frozen=True, eq=False)
class ResidentConversationBoundary(ref.ConversationBoundary):
    """小状態に通知guardだけを足す。buffer/state/完成KVを強参照しない。"""

    guards: dict[int, QSAConversationGuard] = field(default_factory=dict)


def logical_state(st: RefState, qsa: ResidentQSA) -> RefState:
    """大配列はslice viewのみ、ringのtailだけ最大3行を抽出する。liveは変更しない。"""
    data = dict(st.data)
    for layer in range(st.cfg.layers):
        if not st.cfg.is_qsa(layer):
            continue
        key = f"qsa.{layer}"
        value = data.pop(key, None)
        if value is None:
            continue  # full復元後は既存の参照形（次forwardでadopt）
        if not isinstance(value, QSAView):
            raise BlockError("BLOCK conversation resident QSA view schema")
        qsa._check_owner(st, value)
        b = value.bufs
        if (qsa.bufs.get(layer) is not b or type(value.kv_len) is not int or type(value.idx_len) is not int
                or not 0 <= value.kv_len <= b.capacity or not 0 <= value.idx_len <= b.capacity
                or b.ring.shape != (RING, st.cfg.index_dim) or b.ring.dtype != torch.bfloat16 or b.ring.device != qsa.device):
            raise BlockError("BLOCK conversation resident capacity/length/ring schema")
        prefix = f"kv.{layer}"
        if any(k.startswith(prefix + ".") or k == f"idx.{layer}" for k in data):
            raise BlockError("BLOCK conversation resident/reference state mixed in one layer")
        if value.has_kv:
            for suffix in ("k", "v", "vs", "vg"):
                data[prefix + "." + suffix] = getattr(b, suffix)[:value.kv_len]
            data[prefix + ".scale"] = value.scale
        if value.has_idx:
            pos = tuple(range(value.idx_len - value.idx_len % 4, value.idx_len))
            tail_start = (value.idx_len - value.idx_len % 4) % RING
            # RINGは4の倍数なので、未完groupの最大3行はringの端を跨がない。
            tail = b.ring[tail_start:tail_start + len(pos)]
            data[f"idx.{layer}"] = {"groups": b.groups[:value.idx_len // 4], "tail": tail, "tail_pos": pos}
    return RefState(st.cfg, st.identity, st.owner, data, frozen=st.frozen,
                    conversation_epoch=st.conversation_epoch, conversation_writes=st.conversation_writes,
                    conversation_marks=st.conversation_marks)


def bind_pending(st: RefState, layer: int, bufs: QSABuffers) -> None:
    """full復元の参照形で捕捉された印を、同じprefixの既存adopt時に束縛する。"""
    mark = st.conversation_marks.get("boundary")
    if (isinstance(mark, ResidentConversationBoundary) and (guard := mark.guards.get(layer)) is not None
            and guard.buffer_id == 0 and guard.stale_reason is None):
        bufs.watch_conversation(guard)


def capture(st: RefState, position: int, qsa: ResidentQSA) -> ResidentConversationBoundary:
    """schemaを確認してから旧印を消費し、smallと通知だけを保存する。"""
    base = ref.capture(logical_state(st, qsa), position, qsa.device, qsa.kv_device)
    qsa.discard(st, release=False)
    guards = {layer: QSAConversationGuard(position) for layer in base.scales}
    mark = ResidentConversationBoundary(base.owner, base.cfg, base.identity, base.epoch, base.position,
                                        base.small, base.tails, base.scales, guards=guards)
    st.conversation_marks["boundary"] = mark
    for layer, guard in guards.items():
        value = st.data.get(f"qsa.{layer}")
        if isinstance(value, QSAView):
            value.bufs.watch_conversation(guard)
    return mark


def validate(st: RefState, mark: object, position: int, qsa: ResidentQSA) -> ResidentConversationBoundary:
    """通知の失効と論理prefixを検査する。bufferのlogを長期印の根拠には使わない。"""
    if not isinstance(mark, ResidentConversationBoundary):
        raise BlockError("BLOCK resident conversation handle kind mismatch")
    if set(mark.guards) != set(mark.scales):
        raise BlockError("BLOCK conversation resident guard layers missing")
    for layer, guard in mark.guards.items():
        if guard.stale_reason is not None:
            raise BlockError(f"BLOCK conversation stale: {guard.stale_reason}")
        if guard.position != mark.position:
            raise BlockError("BLOCK conversation resident guard length mismatch")
        value = st.data.get(f"qsa.{layer}")
        if guard.buffer_id:
            if (not isinstance(value, QSAView) or guard.buffer_id != id(value.bufs) or guard.epoch != value.bufs.epoch
                    or value.epoch != guard.epoch):
                raise BlockError("BLOCK conversation resident owner/epoch/representation changed")
        elif value is not None:
            raise BlockError("BLOCK conversation pending guard was not bound at adoption")
    ref.validate(logical_state(st, qsa), mark, position, qsa.device, qsa.kv_device)
    return mark


def restore(st: RefState, mark: ResidentConversationBoundary, position: int, qsa: ResidentQSA) -> None:
    """共通small復元を再利用し、residentの長さと独立保存tailだけを戻す。"""
    validate(st, mark, position, qsa)
    logical = logical_state(st, qsa)
    ref.restore(logical, mark, position, qsa.device, qsa.kv_device)
    if mark.position == 0:
        qsa.discard(st, release=True)
    else:
        for layer, guard in mark.guards.items():
            value = st.data.get(f"qsa.{layer}")
            if not isinstance(value, QSAView):
                continue  # pendingの参照形はslice状態のまま。次forwardが既存adoptを通す。
            b = value.bufs
            tail, pos = mark.tails[layer]
            for row, p in enumerate(pos):
                b.ring[p % RING].copy_(tail[row])
            if pos:
                b.record("idx", pos[0], mark.position, preserved=guard)
            for suffix in ("k", "v", "vs", "vg", "scale"):
                logical.data.pop(f"kv.{layer}.{suffix}")
            logical.data.pop(f"idx.{layer}")
            logical.data[f"qsa.{layer}"] = QSAView(b, value.epoch, mark.position, mark.position, mark.scales[layer], True, True)
    st.data = logical.data
    st.conversation_writes += 1


def revision(st: RefState, position: int, qsa: ResidentQSA) -> tuple[object, ...]:
    """terminalはliveのowner/epoch/seq/長さだけを照合し、保存tensorを作らない。"""
    ref.layout(logical_state(st, qsa), position, qsa.device, qsa.kv_device)
    versions = tuple((layer, id(value.bufs), value.epoch, value.bufs.seq, value.kv_len, value.idx_len)
                     for layer in range(st.cfg.layers) if isinstance(value := st.data.get(f"qsa.{layer}"), QSAView))
    return st.conversation_epoch, st.conversation_writes, st.owner, st.cfg, st.identity, versions

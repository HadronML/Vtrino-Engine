"""routed MoE の融合（E-H4）: expert ごとの block に並べ、NVFP4 の復元と積和を kernel 内で行う grouped GEMM。

構成（1 層・routed の 1 回の呼出し）:
1. 計画（plan_routed）: 全 (token, slot) の pair を expert ID で並べ、expert ごとに BM 行の block へ詰める。
   整数だけの計画で、host（CPU）で作る（expert ごとの Python ループを持たない kernel の入力）。
2. gate・up（run_blocks の前半）: block ごとに expert の gate・up を 1 回だけ復元して積和し、SwiGLU の中間を BF16 で得る。
3. down（run_blocks の後半）: 同じ block の中間に down を掛け、pair ごとの出力（BF16）を得る。
4. 合算（combine）: token ごとに、expert ID 昇順で route の重みを掛けた FP32 を加算し、BF16 へ丸める（参照と同じ順）。

丸めの位置は参照（ops.py の packed_linear・routed_moe）と同じ: 復元値（E2M1×E4M3×global）は BF16 で厳密に保存し、
積和は FP32、SwiGLU の中間は bf(bf(silu(gate))·up)、down の出力は BF16、合算は FP32 で BF16 へ丸める。

CPU の run_blocks は kernel と同じ block 単位の並べ方を torch で模倣する（Triton は Mac に無い）。
CUDA の kernel（`_fused_kernel`）は同じ計画・同じ layout を使う。どちらも数式の正本は ops.py の参照。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.cpu.native import ExpertLayout
from vtrino_engine.backends.reference.loader import ExpertPiece
from vtrino_engine.backends.reference.ops import BF, GROUP_FP4, bf, e2m1_decode, e4m3_decode, unpack_nibbles
from vtrino_engine.errors import BlockError

BM = 16  # block の行数（1 expert の token 行）。decode の M=1〜8 と検証 block は 1 block に収まる
TOP_K = 10  # routed の top-k（参照と同じ）
F32 = torch.float32


@dataclass(frozen=True)
class Plan:
    """token×slot の pair を expert 順の block に並べた計画（整数だけ）。"""

    blocks: int  # block の数
    block_expert: tuple[int, ...]  # block ごとの expert ID
    row_pair: tuple[int, ...]  # 行（blocks×BM）→ pair 番号（token×TOP_K + slot）。余りは -1
    pair_row: tuple[int, ...]  # pair 番号 → 行（row_pair の逆写像）
    experts: tuple[int, ...]  # 使う expert の昇順
    token_slots: tuple[tuple[int, ...], ...]  # token ごとの slot の並び（expert ID 昇順）
    folded_weights: tuple[tuple[float, ...], ...] = ()  # 畳んだ重み（[N][10]）。畳まない計画は空（呼出し側の重みを使う）

    def row_of_block(self) -> tuple[int, ...]:
        """block ごとの rows の行番号。規約: rows の行 = `experts` の位置（昇順）。expert ID から行へ写す。

        呼出し側は rows を `plan.experts` の順に積む（expert ID 順の全体配列ではない）。取り違えると別 expert の bytes を読む。
        """
        index = {e: i for i, e in enumerate(self.experts)}
        return tuple(index[e] for e in self.block_expert)


def _by_expert_key(row: list[int] | tuple[int, ...]) -> Callable[[int], int]:
    """slot 番号を、その slot の expert ID で並べるための key（token の 1 行に対して作る）。"""

    def key(slot: int) -> int:
        """slot の expert ID。"""
        return row[slot]

    return key


def plan_routed(ids: list[list[int]] | list[tuple[int, ...]], weights: list[list[float]] | None = None) -> Plan:
    """route の ids（[N][10]）から block の計画を作る。形・範囲が不正なら BLOCK する。

    weights を与えた時（動的 cache の route）は、同じ token の同じ expert の lane（重み 0 の filler を含む）を畳む:
    expert ごとに、先頭の lane だけを block に入れ、その lane の重みを lane 順の合計にする（参照の `(rw * mask).sum` と同じ式）。
    重み 0 の lane は計算に入れない（寄与が 0）。weights を省略した時は、token 内の expert が相異なることを要求する。
    """
    if not ids:
        raise BlockError("BLOCK routed plan needs at least one token")
    n = len(ids)
    if n >= 16 and weights is not None:
        return _plan_routed_numpy(ids, weights)
    for row in ids:
        if len(row) != TOP_K:
            raise BlockError("BLOCK routed plan needs exactly 10 experts per token")
        if any(type(v) is not int or v < 0 for v in row):
            raise BlockError("BLOCK routed plan expert IDs must be non-negative integers")
    if weights is None:
        for row in ids:
            if len(set(row)) != TOP_K:
                raise BlockError("BLOCK routed plan experts must be distinct per token (pass weights for a dynamic route)")
        folded_w: list[list[float]] | None = None  # 畳まない計画（weights 省略）は畳んだ重みを持たない
        live = [[True] * TOP_K for _ in ids]
    else:
        if len(weights) != len(ids) or any(len(r) != TOP_K for r in weights):
            raise BlockError("BLOCK routed plan weights must match the ids shape")
        folded_w, live = _fold_lanes(ids, weights)
    n = len(ids)
    # token ごとに slot を expert ID 昇順へ並べる（加算順は参照の logical ID 昇順と同じ）
    token_slots = tuple(tuple(sorted(range(TOP_K), key=_by_expert_key(row))) for row in ids)
    by_expert: dict[int, list[int]] = {}
    for t in range(n):
        for s in range(TOP_K):
            if live[t][s]:
                by_expert.setdefault(ids[t][s], []).append(t * TOP_K + s)
    row_pair: list[int] = []
    block_expert: list[int] = []
    for expert in sorted(by_expert):
        pairs = sorted(by_expert[expert])
        for start in range(0, len(pairs), BM):
            chunk = pairs[start : start + BM]
            row_pair.extend(chunk + [-1] * (BM - len(chunk)))
            block_expert.append(expert)
    pair_row = [0] * (n * TOP_K)
    for r, p in enumerate(row_pair):
        if p >= 0:
            pair_row[p] = r
    return Plan(
        blocks=len(block_expert),
        block_expert=tuple(block_expert),
        row_pair=tuple(row_pair),
        pair_row=tuple(pair_row),
        experts=tuple(sorted(by_expert)),
        token_slots=token_slots,
        folded_weights=tuple(tuple(r) for r in folded_w) if folded_w is not None else (),
    )


def _plan_routed_numpy(ids: Sequence[Sequence[int]], weights: Sequence[Sequence[float]]) -> Plan:
    """多 token（prefill 等、n>=16）向けの NumPy ベクトル化 `plan_routed`（戻り値の Plan は Python 版と完全一致）。"""
    import numpy as np

    ids_arr = np.asarray(ids, dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if ids_arr.ndim != 2 or ids_arr.shape[1] != TOP_K:
        raise BlockError("BLOCK routed plan needs exactly 10 experts per token")
    if int(ids_arr.min()) < 0:
        raise BlockError("BLOCK routed plan expert IDs must be non-negative integers")
    if w_arr.shape != ids_arr.shape:
        raise BlockError("BLOCK routed plan weights must match the ids shape")
    n = int(ids_arr.shape[0])
    # 重複 lane の畳み（_fold_lanes と同一）
    eq = ids_arr[:, :, None] == ids_arr[:, None, :]  # [n, 10, 10]
    live = ~np.tril(eq, k=-1).any(axis=2)  # [n, 10]
    sums = (eq * w_arr[:, None, :]).sum(axis=2)
    folded = np.where(live, sums, 0.0)
    token_slots = tuple(tuple(r) for r in np.argsort(ids_arr, axis=1, kind="stable").tolist())
    flat_ids = ids_arr.reshape(-1)
    live_pairs = np.nonzero(live.reshape(-1))[0]
    live_experts = flat_ids[live_pairs]
    order = np.argsort(live_experts, kind="stable")
    sorted_exp = live_experts[order]
    sorted_pairs = live_pairs[order].tolist()
    uniq, first, counts = np.unique(sorted_exp, return_index=True, return_counts=True)
    row_pair: list[int] = []
    block_expert: list[int] = []
    for e_val, f_idx, cnt in zip(uniq.tolist(), first.tolist(), counts.tolist(), strict=True):
        pairs = sorted_pairs[f_idx : f_idx + cnt]
        for start in range(0, cnt, BM):
            chunk = pairs[start : start + BM]
            row_pair.extend(chunk + [-1] * (BM - len(chunk)))
            block_expert.append(e_val)
    pair_row = [0] * (n * TOP_K)
    for r, p in enumerate(row_pair):
        if p >= 0:
            pair_row[p] = r
    return Plan(
        blocks=len(block_expert),
        block_expert=tuple(block_expert),
        row_pair=tuple(row_pair),
        pair_row=tuple(pair_row),
        experts=tuple(uniq.tolist()),
        token_slots=token_slots,
        folded_weights=tuple(tuple(r) for r in folded.tolist()),
    )


def _fold_lanes(ids: list[list[int]] | list[tuple[int, ...]], weights: list[list[float]]) -> tuple[list[list[float]], list[list[bool]]]:
    """重複 lane を畳む（動的 cache の route）。戻り値は（畳んだ重み[N][10]、計算に入れる lane[N][10]）。

    expert ごとに、先頭の lane（最小の slot）だけを計算に入れ、その lane の重みを同じ expert の lane の重みの合計にする。
    合計は lane 順の FP32 の逐次加算（参照の `(rw * mask).sum(dim=1)` の意味と同じ。順序は torch の sum の内部と一致させる）。
    重み 0 の lane も同じ規則で畳むが、先頭が 0 の expert は計算に入れる（寄与 0 でも行は作る）。
    """
    n = len(ids)
    folded = [[0.0] * TOP_K for _ in range(n)]
    live = [[False] * TOP_K for _ in range(n)]
    for t in range(n):
        first: dict[int, int] = {}
        for s in range(TOP_K):
            e = ids[t][s]
            if e not in first:
                first[e] = s
                live[t][s] = True
        for e, head in first.items():
            total = 0.0
            for s in range(TOP_K):
                if ids[t][s] == e:
                    total += float(weights[t][s])
            folded[t][head] = total
    return folded, live



@dataclass(frozen=True)
class Proj:
    """expert 内の 1 射影の位置（byte offset・寸法）。"""

    data: int  # packed code の offset（U8、[out, in/2]）
    scale: int  # block scale の offset（U8 の E4M3、[out, in/16]）
    glob: int  # global の offset（F32 の 1 値）
    out_dim: int
    in_dim: int


@dataclass(frozen=True)
class Layout:
    """1 expert の連続 bytes の中の gate・up・down の位置と寸法。"""

    hidden: int
    inter: int
    nbytes: int
    gate: Proj
    up: Proj
    down: Proj


def _proj(pieces: dict[str, ExpertPiece], name: str, out_dim: int, in_dim: int) -> Proj:
    """射影 name の 3 tensor を検査して位置を返す。寸法が違えば BLOCK する。

    code と scale は U8 か F8_E4M3（同じ 1 byte のビット列。参照の expert_pieces と同じ許容）。
    """
    data, scale, glob = pieces[name], pieces[name + ".scale"], pieces[name + ".global"]
    if data.dtype not in _BYTE_DTYPES or data.shape != (out_dim, in_dim // 2):
        raise BlockError(f"BLOCK {name} code must be U8[{out_dim},{in_dim // 2}]")
    if scale.dtype not in _BYTE_DTYPES or scale.shape != (out_dim, in_dim // GROUP_FP4):
        raise BlockError(f"BLOCK {name}.scale must be U8[{out_dim},{in_dim // GROUP_FP4}]")
    if glob.dtype != "F32" or glob.shape != (1,) or glob.size != 4:
        raise BlockError(f"BLOCK {name}.global must be one F32")
    return Proj(data=data.begin, scale=scale.begin, glob=glob.begin, out_dim=out_dim, in_dim=in_dim)


_BYTE_DTYPES: tuple[str, ...] = ("U8", "F8_E4M3")


def layout_from_pieces(pieces: list[ExpertPiece], *, nbytes: int) -> Layout:
    """expert の 9 tensor（ExpertPiece）から layout を作る。gate の寸法から hidden・inter を決め、全体の bytes を検査する。"""
    by_key = {p.key: p for p in pieces}
    if len(by_key) != 9 or len(pieces) != 9:
        raise BlockError("BLOCK routed expert layout needs exactly 9 tensors")
    gate = by_key.get("gate")
    if gate is None or gate.shape[1] % 2 != 0:
        raise BlockError("BLOCK gate code shape is not usable")
    inter, hidden = gate.shape[0], gate.shape[1] * 2
    layout = Layout(
        hidden=hidden,
        inter=inter,
        nbytes=nbytes,
        gate=_proj(by_key, "gate", inter, hidden),
        up=_proj(by_key, "up", inter, hidden),
        down=_proj(by_key, "down", hidden, inter),
    )
    end = max(p.begin + p.size for p in pieces)
    if end > nbytes:
        raise BlockError("BLOCK routed expert tensor exceeds the expert bytes")
    return layout


def layout_sequential(*, hidden: int, inter: int) -> Layout:
    """テスト用の連続配置（gate・gate.scale・gate.global・up…・down…）の layout。pack_expert_bytes と対。"""
    pieces: list[ExpertPiece] = []
    cursor = 0
    for proj, (o, i) in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        pieces.append(ExpertPiece(proj, cursor, o * i // 2, "U8", (o, i // 2)))
        cursor += o * i // 2
        pieces.append(ExpertPiece(proj + ".scale", cursor, o * i // GROUP_FP4, "U8", (o, i // GROUP_FP4)))
        cursor += o * i // GROUP_FP4
        pieces.append(ExpertPiece(proj + ".global", cursor, 4, "F32", (1,)))
        cursor += 4
    return layout_from_pieces(pieces, nbytes=cursor)


def pack_expert_bytes(expert: dict[str, Tensor], layout: Layout) -> Tensor:
    """expert の 9 tensor を layout の順に連続 bytes（U8）へ詰める（テストと staging の模倣用）。"""
    chunks: list[Tensor] = []
    for proj in ("gate", "up", "down"):
        chunks.append(expert[proj].reshape(-1).to(torch.uint8))
        chunks.append(expert[proj + ".scale"].reshape(-1).to(torch.uint8))
        chunks.append(expert[proj + ".global"].reshape(-1).float().view(torch.uint8))
    row = torch.cat(chunks)
    if row.numel() != layout.nbytes:
        raise BlockError("BLOCK packed expert size does not match the layout")
    return row


def dequant_matrix_torch(row: Tensor, proj: Proj, out_dim: int, in_dim: int) -> Tensor:
    """expert の bytes 行から、射影の復元値（BF16[out, in]）を作る。kernel の復元式と同じ（参照の nvfp4_decode と一致）。"""
    data = row[proj.data : proj.data + out_dim * in_dim // 2].reshape(out_dim, in_dim // 2)
    block = row[proj.scale : proj.scale + out_dim * in_dim // GROUP_FP4].reshape(out_dim, in_dim // GROUP_FP4)
    glob = row[proj.glob : proj.glob + 4].clone().view(F32).reshape(())
    values = e2m1_decode(unpack_nibbles(data)).reshape(out_dim, -1, GROUP_FP4)
    mult = e4m3_decode(block) * glob
    return bf((values * mult[..., None]).reshape(out_dim, in_dim))


def _linear_bf16(x: Tensor, w: Tensor) -> Tensor:
    """BF16 の活性 x[M, K] と復元の重み w[N, K] の積和（FP32）を BF16 へ丸める。参照の matmul_rows と同じ式（行ごとの内積）。"""
    return bf(torch.stack([torch.mv(w.float(), row) for row in x.float()])) if len(x) else torch.empty(0, w.shape[0], dtype=BF)


@dataclass
class FusedRouted:
    """計画と layout に従って、block ごとに gate・up・SwiGLU・down を計算する（CPU の模倣）。"""

    plan: Plan
    layout: Layout
    device: torch.device
    _mid: Tensor | None = None  # pair ごとの down の出力（BF16[pairs, hidden]）

    def run_blocks(self, x: Tensor, rows: Tensor, block_row: tuple[int, ...]) -> None:
        """block を順に計算し、pair ごとの down 出力を保持する。

        x は BF16[N, hidden]。rows は使う expert の bytes（行 = `plan.experts` の位置）。
        block_row は block ごとの rows の行番号（plan.block_row と同じ。expert ID から行へ写す）。
        """
        n = x.shape[0]
        out = torch.zeros((n * TOP_K, self.layout.hidden), dtype=BF, device=self.device)
        for b, row_index in enumerate(block_row):
            pairs = [p for p in self.plan.row_pair[b * BM : (b + 1) * BM] if p >= 0]
            if not pairs:
                continue
            row = rows[row_index]
            wg = dequant_matrix_torch(row, self.layout.gate, self.layout.inter, self.layout.hidden)
            wu = dequant_matrix_torch(row, self.layout.up, self.layout.inter, self.layout.hidden)
            wd = dequant_matrix_torch(row, self.layout.down, self.layout.hidden, self.layout.inter)
            tokens = torch.tensor([p // TOP_K for p in pairs], dtype=torch.int64, device=self.device)
            xa = x[tokens]
            gate = _linear_bf16(xa, wg)
            up = _linear_bf16(xa, wu)
            mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
            down = _linear_bf16(mixed, wd)
            out[torch.tensor(pairs, dtype=torch.int64, device=self.device)] = down
        self._mid = out

    def combine(self, weights: Tensor, *, slot_index: Tensor | None = None) -> Tensor:
        """pair の出力を token ごとに expert ID 昇順で route の重み（FP32）を掛けて加算し、BF16 へ丸める（参照と同じ順）。

        slot_index は token ごとの slot の並び（int64[n, 10]、expert ID 昇順）を device に置いたもの。
        省略時は plan から作る（CPU 模倣の既定。毎回の転送を避けたい時は呼出し側が一度だけ作って渡す）。
        """
        if self._mid is None:
            raise BlockError("BLOCK run_blocks must run before combine")
        return combine_pairs(self.plan, self._mid, weights, slot_index=slot_index)


def combine_pairs(plan: Plan, pairs: Tensor, weights: Tensor, *, slot_index: Tensor | None = None) -> Tensor:
    """1 つの加算器（CPU の模倣・E-H10）: pair 表（BF16[n*10, hidden]）を token ごとに expert ID 昇順で、FP32 の
    acc + v·w として足し、BF16 へ 1 回だけ丸める。参照の routed_moe・融合 kernel の combine と同じ式・同じ順。

    2 段 cache では、GPU 段と RAM 段の pair の down 出力を同じ pair 表に書いてからここへ渡す（段ごとの部分和は作らない）。
    重みは畳んだ計画なら畳んだ重み、そうでなければ呼出し側の重み（[n, 10] FP32）。
    """
    device = pairs.device
    n = len(plan.token_slots)
    if pairs.dtype != BF or pairs.dim() != 2 or pairs.shape[0] != n * TOP_K:
        raise BlockError("BLOCK pair table must be BF16 [tokens*10, hidden]")
    if plan.folded_weights:
        weights = torch.tensor(plan.folded_weights, dtype=F32, device=device)  # 畳んだ重み（動的 route）
    w = weights.reshape(n, TOP_K).float()
    if slot_index is None:
        slot_index = torch.tensor(plan.token_slots, dtype=torch.int64, device=device)
    rows = torch.arange(n, device=device)
    mid = pairs.reshape(n, TOP_K, pairs.shape[1])
    acc = torch.zeros((n, pairs.shape[1]), dtype=F32, device=device)
    for slot_rank in range(TOP_K):
        slots = slot_index[:, slot_rank]
        acc = acc + mid[rows, slots].float() * w[rows, slots][:, None]
    return bf(acc)


def subset_plan(plan: Plan, keep: Collection[int]) -> Plan:
    """計画を expert の部分集合（2 段 cache の一方の段）に絞る（E-H10）。

    残した expert の block だけを持つ。pair 番号（token×10＋slot）・token の slot の並び・畳んだ重みは元の計画のまま
    （combine は元の計画の並びで全 pair を足す）。experts（rows の行の並び）は残した expert の昇順。
    計画に無い expert を keep に含めても無視する。空の keep は block 0 の計画を返す。
    """
    chosen = {int(e) for e in keep}
    row_pair: list[int] = []
    block_expert: list[int] = []
    for b, expert in enumerate(plan.block_expert):
        if expert in chosen:
            row_pair.extend(plan.row_pair[b * BM:(b + 1) * BM])
            block_expert.append(expert)
    pair_row = [0] * len(plan.pair_row)
    for r, p in enumerate(row_pair):
        if p >= 0:
            pair_row[p] = r
    return Plan(blocks=len(block_expert), block_expert=tuple(block_expert), row_pair=tuple(row_pair), pair_row=tuple(pair_row),
                experts=tuple(sorted(set(block_expert))), token_slots=plan.token_slots, folded_weights=plan.folded_weights)


def assignments_of(plan: Plan, experts: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C kernel（`routed_pairs_raw`）の割当て（E-H10、RAM 段）: experts（昇順）ごとに、計画で計算に入る lane の pair を連続に並べる。

    戻りは (start int32[k+1], tok int32[a], pair int32[a])。tok は pair // 10。畳んだ重複 lane は計画に無いので入らない。
    experts が昇順でない・計画に無い expert を含むなら BLOCK（加算順の前提を崩さない）。
    """
    order = [int(e) for e in experts]
    if order != sorted(set(order)):
        raise BlockError("BLOCK RAM-tier experts must be distinct and in ascending ID order")
    by_expert: dict[int, list[int]] = {}
    for b, expert in enumerate(plan.block_expert):
        by_expert.setdefault(expert, []).extend(p for p in plan.row_pair[b * BM:(b + 1) * BM] if p >= 0)
    start = [0]
    pairs: list[int] = []
    for e in order:
        lanes = by_expert.get(e)
        if lanes is None:
            raise BlockError(f"BLOCK expert {e} is not in the routed plan")
        pairs.extend(sorted(lanes))
        start.append(len(pairs))
    pair = np.asarray(pairs, dtype=np.int32)
    return np.asarray(start, dtype=np.int32), (pair // TOP_K).astype(np.int32), pair


def emulate_pairs(x: Tensor, plan: Plan, layout: Layout, rows: Tensor, device: torch.device) -> Tensor:
    """融合 kernel の pair 出力（gate・up・SwiGLU・down、combine の前）の CPU 模倣（E-H10）。

    rows は plan.experts の順の bytes 行。戻りは BF16[n*10, hidden]（計画に無い pair の行は 0）。
    """
    work = FusedRouted(plan, layout, device)
    work.run_blocks(x, rows, plan.row_of_block())
    assert work._mid is not None
    return work._mid


def native_layout(layout: Layout) -> ExpertLayout:
    """融合の layout（9 tensor の byte 位置）を C kernel の `ExpertLayout` に写す（同じ bytes を両段で読む）。"""
    offsets = {}
    for name in ("gate", "up", "down"):
        proj: Proj = getattr(layout, name)
        offsets[name], offsets[name + ".scale"], offsets[name + ".global"] = proj.data, proj.scale, proj.glob
    try:
        return ExpertLayout.from_offsets(offsets, hidden=layout.hidden, inter=layout.inter)
    except ValueError as exc:
        raise BlockError(f"BLOCK routed layout does not fit the CPU kernel: {exc}") from exc


__all__ = [
    "BM",
    "TOP_K",
    "FusedRouted",
    "Layout",
    "Plan",
    "Proj",
    "assignments_of",
    "combine_pairs",
    "dequant_matrix_torch",
    "emulate_pairs",
    "layout_from_pieces",
    "layout_sequential",
    "native_layout",
    "pack_expert_bytes",
    "plan_routed",
    "subset_plan",
]

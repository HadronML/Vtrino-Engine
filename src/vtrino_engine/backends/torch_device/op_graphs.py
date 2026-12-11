"""E-H9 段 3: decode・検証 block（token 数 ≤ 8）の演算を CUDA graph で再生する（演算ごとの graph）。

- 対象は、host との同期を含まない純粋な演算だけ（HC の mix、FLA の GDN、shared expert、router の gate の線形）。key は
  呼出し点（prefix・層）と入力の形（token 数 B）で、B=1（decode）と B=4・8（検証 block）は別の graph になる。
- graph の外に残すもの（host との同期・host 側の計画を含む）: P2T の routing（層ごとの mask 前 logits の host への取出しと
  block_route）、動的 cache の読込みの発行と待ち（DeviceSlotMirror）、融合 routed の計画（plan_routed は host の整数）、
  QSA（indexer の top-k の取出し、選択 ID の検査、KV の伸長）、embedding・PLE（host 常駐の表）、observe の取出し、sampling。
- 1 回目の呼出しは eager（Triton の compile・FLA の autotune を graph の外で済ませ、出力の形を覚える）、2 回目で capture し、
  以後は再生する。再生は static な入力 buffer へ copy してから行い、出力は static な buffer（同じ key の次の再生で上書きされる）を
  返す。同じ key を 1 回の forward で何度も再生するのは add（呼出し点を区別しない）だけで、その出力は直後の hc_combine で使い終わる。
- static な入力・出力は graph の外（通常の allocator）に確保し、共有 pool には中間だけを置く（pool の出力は、先に capture した
  graph の中間と同じ領域になりうり、その graph の再生で壊れる。E-H9 で実測）。
- 有限検査（FiniteGuard）は capture 中に積んだ検査を graph の中で slot の印へ OR する形にし、再生のたびに forward 末の
  flush で判定する（graph の中で同期しない）。
- capture 中に同期が起きる演算は CUDA の規則で失敗する。その時は key 名を付けて BLOCK する（eager へ黙って戻さない）。
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

from vtrino_engine.backends.reference.state import FiniteGuard
from vtrino_engine.errors import BlockError

GRAPH_MAX_TOKENS = 8  # decode（1）と検証 block（最大 8）。prefill の chunk は eager


class Graph(Protocol):
    """capture と再生の口（CUDA は torch.cuda.CUDAGraph、検査は CPU の代用）。"""

    def capture(self, fn: Callable[..., Any], static: tuple[Tensor, ...]) -> Any:
        """fn(*static) を記録し、static な出力を返す。"""
        ...

    def replay(self) -> None:
        """記録した演算を、static な入力の今の値で再生する（出力 buffer へ書く）。"""
        ...


class CudaGraph:
    """torch.cuda.CUDAGraph（共有の memory pool）。"""

    def __init__(self, pool: Any) -> None:
        """pool は同じ backend の graph で共有する（中間の領域を使い回す。出力は参照を持つので再利用されない）。"""
        self._graph = torch.cuda.CUDAGraph()
        self._pool = pool

    def capture(self, fn: Callable[..., Any], static: tuple[Tensor, ...]) -> Any:
        with torch.cuda.graph(self._graph, pool=self._pool):
            return fn(*static)

    def replay(self) -> None:
        self._graph.replay()


@dataclass
class _Entry:
    graph: Graph
    inputs: tuple[Tensor, ...]
    outputs: Any


def _same_layout(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device


class OpGraphs:
    """演算ごとの graph の表。`run(key, fn, inputs)` は 1 回目 eager、2 回目 capture、以後は再生。"""

    def __init__(self, device: torch.device, guard: FiniteGuard | None, *, max_tokens: int = GRAPH_MAX_TOKENS,
                 factory: Callable[[Any], Graph] | None = None) -> None:
        """device・遅延の有限検査（None なら検査は fn の中で即時）・token 数の上限・graph の作り方（既定は CUDA）。"""
        if factory is None and device.type != "cuda":
            raise BlockError("BLOCK CUDA graphs need a CUDA device")
        self.device = device
        self.guard = guard
        self.max_tokens = max_tokens
        self._factory = factory
        self._pool: Any = None
        self._entries: dict[Hashable, _Entry] = {}
        self._warm: dict[Hashable, Any] = {}  # 1 回目（eager）の出力の形（capture の前に出力 buffer を確保する）
        self._capturing = False
        self.suspended = False  # E-H38a: prefill 中（末尾 2 token の境界 chunk 等）は graph capture を抑止する
        # E-H23: share key → (入力の static な buffer、出力の形 → 出力の buffer)。同じ share の graph（同時に 1 つしか使わない）で共有する
        self._shared: dict[Hashable, tuple[dict[tuple[int, Any], Tensor], dict[Any, Any]]] = {}
        self.stats: dict[str, int] = {"eager": 0, "captures": 0, "replays": 0, "too_large": 0}

    def _new_graph(self) -> Graph:
        if self._factory is not None:
            return self._factory(None)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        return CudaGraph(self._pool)

    def run(self, key: Hashable, fn: Callable[..., Any], inputs: tuple[Tensor, ...], *, alias: tuple[int, ...] = (),
            share: Hashable | None = None) -> Any:
        """fn(*inputs) を key の graph で実行する（token 数が上限を超える・capture 中の入れ子は eager）。

        alias（E-H22）に入れた番号の入力は、capture の時の tensor そのものを static な入力にする（写しを作らない）。呼出し側は、
        その tensor を他の誰も後で読まないこと（前の区間の出力・自分の常駐 buffer・使い終わった一時の値）、後の回に別の tensor を
        渡した時はその buffer へ上書きしてよいことを約束する（前の区間の出力をそのまま次の区間の入力にして、区間の間の copy をなくす）。
        share（E-H23）が同じ graph は、alias でない static な入力（番号と形が同じもの）と出力（形が同じ木）の buffer を共有する。
        呼出し側は、同じ share の graph の出力を、次にどれかを再生する前に読み終えることを約束する（位相ごとの検証の graph）。
        """
        if self._capturing or self.suspended:
            return fn(*inputs)
        if not inputs or int(inputs[0].shape[0]) > self.max_tokens:
            self.stats["too_large"] += 1
            return fn(*inputs)
        full = (key, tuple((tuple(x.shape), x.dtype) for x in inputs))
        entry = self._entries.get(full)
        fresh = False
        if entry is None:
            if full not in self._warm:
                result = fn(*inputs)
                self._warm[full] = _spec_tree(result)
                self.stats["eager"] += 1
                return result
            entry = self._capture(full, fn, inputs, self._warm[full], alias=alias, share=share)
            fresh = True
        for static, x in zip(entry.inputs, inputs, strict=True):
            if static is not x:
                if not _same_layout(static, x):
                    raise BlockError(f"BLOCK graph input layout changed for {key}")
                static.copy_(x)
        if not (fresh and getattr(entry.graph, "executes_on_capture", False)):
            entry.graph.replay()  # 実 graph の capture は計算しないので、capture の直後も再生する
        self.stats["replays"] += 1
        if self.guard is not None:
            self.guard.mark_slots()
        return entry.outputs

    def captured(self, key: Hashable, inputs: tuple[Tensor, ...]) -> bool:
        """key と入力の形の graph が capture 済みか（次の `run` が再生だけになるか）。"""
        return (key, tuple((tuple(x.shape), x.dtype) for x in inputs)) in self._entries

    def entries(self) -> int:
        """capture 済みの graph の数。"""
        return len(self._entries)

    def drop(self, match: Callable[[Hashable], bool]) -> int:
        """match(key) が真の graph（と 1 回目の控え）を捨てる。焼き込んだ address が無効になった時に呼ぶ（戻りは捨てた数）。"""
        stale = [full for full in self._entries if match(full[0])]  # type: ignore[index]
        for full in stale:
            del self._entries[full]
        for full in [full for full in self._warm if match(full[0])]:  # type: ignore[index]
            del self._warm[full]
        return len(stale)

    def _capture(self, full: Hashable, fn: Callable[..., Any], inputs: tuple[Tensor, ...], spec: Any, *,
                 alias: tuple[int, ...] = (), share: Hashable | None = None) -> _Entry:
        """static な入力・出力を graph の外で確保し、fn を capture する。有限検査は graph の中の slot の印へ。失敗は key 名つきで BLOCK。

        出力は graph の外（通常の allocator）に確保した buffer へ graph の中で写す。共有 pool の中の出力は、先に capture した
        graph の中間（capture の終わりに pool へ返る）と同じ領域になりうり、その graph の再生で上書きされる（E-H9 で実測:
        add の再生が hc_mix の injection を壊した）。pool に置くのは中間だけにし、中間はどの graph でも再生の中で使い終わる。
        """
        if share is None:
            static = tuple(x if i in alias else x.detach().clone() for i, x in enumerate(inputs))
            outputs = _alloc_tree(spec, self.device)
        else:
            ins, outs = self._shared.setdefault(share, ({}, {}))
            picked: list[Tensor] = []
            for i, x in enumerate(inputs):
                if i in alias:
                    picked.append(x)
                    continue
                slot = (i, (tuple(x.shape), x.dtype))
                buf = ins.get(slot)
                if buf is None:
                    buf = x.detach().clone()
                    ins[slot] = buf
                else:
                    buf.copy_(x)
                picked.append(buf)
            static = tuple(picked)
            outputs = outs.get(spec)
            if outputs is None:
                outputs = _alloc_tree(spec, self.device)
                outs[spec] = outputs
        guard = self.guard
        if guard is not None:
            guard.slot_buffer(self.device)  # capture の外で確保する
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        label = str(full[0]) if isinstance(full, tuple) else str(full)

        def body(*xs: Tensor) -> Any:
            if guard is not None:
                guard.begin_capture()
            try:
                out = fn(*xs)
                if _spec_tree(out) != spec:
                    raise BlockError(f"BLOCK graph output shape/dtype changed for {label}")
                _copy_tree(outputs, out)
            except BaseException:
                if guard is not None:
                    guard.abort_capture()
                raise
            if guard is not None:
                guard.end_capture(label)
            return outputs

        graph = self._new_graph()
        self._capturing = True
        try:
            graph.capture(body, static)
        except BlockError:
            raise
        except Exception as exc:  # capture 中の同期など（CUDA の規則）。eager へ黙って戻さない
            raise BlockError(f"BLOCK CUDA graph capture failed for {label}: {exc}") from exc
        finally:
            self._capturing = False
        entry = _Entry(graph, static, outputs)
        self._entries[full] = entry
        self.stats["captures"] += 1
        return entry


class ReplayGraph:
    """CPU の検査用の graph の代用。capture で fn と static を覚えて 1 回計算し（その回は再生しない）、再生で fn を static に
    対して実行して出力 buffer へ写す。

    実 graph と同じく、出力は同じ tensor（static な buffer）で、入力は static な buffer の今の値が使われる。実 graph の capture は
    計算しないが、代用は capture で計算するため `executes_on_capture` を立て、`OpGraphs.run` は capture の直後の再生を省く。
    """

    executes_on_capture = True

    def __init__(self, _pool: Any = None) -> None:
        self._fn: Callable[..., Any] | None = None
        self._static: tuple[Tensor, ...] = ()
        self._out: Any = None

    def capture(self, fn: Callable[..., Any], static: tuple[Tensor, ...]) -> Any:
        self._fn, self._static = fn, static
        self._out = fn(*static)
        return self._out

    def replay(self) -> None:
        assert self._fn is not None
        new = self._fn(*self._static)
        _copy_tree(self._out, new)


def _spec_tree(value: Any) -> Any:
    """出力の木（tensor・tuple・None）の形と dtype（capture の前に出力 buffer を確保するため）。"""
    if isinstance(value, Tensor):
        return ("t", tuple(value.shape), value.dtype)
    if isinstance(value, tuple):
        return tuple(_spec_tree(v) for v in value)
    if value is None:
        return None
    raise BlockError(f"BLOCK graph output must be tensors/tuples/None: {type(value).__name__}")


def _alloc_tree(spec: Any, device: torch.device) -> Any:
    """`_spec_tree` の形の buffer を通常の allocator で確保する（graph の pool の外）。"""
    if spec is None:
        return None
    if isinstance(spec, tuple) and spec and spec[0] == "t":
        return torch.empty(spec[1], dtype=spec[2], device=device)
    return tuple(_alloc_tree(s, device) for s in spec)


def _copy_tree(dst: Any, src: Any) -> None:
    """出力の木（tensor・tuple・None）の値を dst の buffer へ写す。"""
    if isinstance(dst, Tensor):
        dst.copy_(src)
    elif isinstance(dst, tuple):
        for d, s in zip(dst, src, strict=True):
            _copy_tree(d, s)
    elif dst is not None or src is not None:
        raise BlockError("BLOCK graph output tree mismatch")


__all__ = ["GRAPH_MAX_TOKENS", "CudaGraph", "Graph", "OpGraphs", "ReplayGraph"]

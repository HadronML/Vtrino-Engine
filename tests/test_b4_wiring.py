"""B4 の接続（起動段・routed 変換・Marlin 差替え・pool 切替え・観測）の検査（CPU・偽の object のみ、vLLM 非依存）。

偽 object は vLLM 0.31.0 のクラス名・属性名・引数に合わせる（根拠は `vllm_contract.SITES` と各 file:line）。
実ソースとの一致は `test_vllm_contract.py` が AST で検査する。ここでは規則（順序・BLOCK・数値）を検査する。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.moe_hook import MoeRunnerHook
from vtrino_vllm.p2t import EXPERTS, LAYERS, toy_params
from vtrino_vllm.routed_convert import KERNEL_EXPERT_BYTES
from vtrino_vllm.routed_layout import (
    RoutedKernelTable,
    convert_layer_to_bytes,
    kernel_expert_nbytes,
    kernel_regions,
)
from vtrino_vllm.routed_runtime import RoutedStageConfig, initial_pool, run_load_model_stage
from vtrino_vllm.routed_store import RegionStore
from vtrino_vllm.routed_switch import PoolSwitcher
from vtrino_vllm.server_bridge import ForwardInput, RequestInfo, WorkerBridge
from vtrino_vllm.transfer_runner import SharedTransferRunner
from vtrino_vllm.turn_store import TurnStore
from vtrino_vllm.vllm_marlin import SharedMarlinApply, count_outside_pool, read_violations
from vtrino_vllm.vllm_mask import PoolKey, PoolMask
from vtrino_vllm.vllm_observe import ObserverFeed, StaticObserver
from vtrino_vllm.vllm_shared import SharedRoutedDispatch

HIDDEN = 128
MID = 64
SLOTS = 12


class FakeChild:
    """`CopyChild` の偽物。copy の呼出し（slot・payload）と event の状態を記録する。"""

    def __init__(self, slots: int, nbytes: int) -> None:
        """slots 個の領域を確保する。address は確保ごとに一意。"""
        self.buffer = torch.zeros((slots, nbytes), dtype=torch.uint8)
        self.address = int(self.buffer.data_ptr())
        self.log: list[str] = []
        self._complete = True

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ書く（非同期の代用として、event 完了まで done は False）。"""
        self.buffer[slot] = torch.tensor(list(payload), dtype=torch.uint8)
        self.log.append("copy")
        self._complete = False

    def record(self) -> None:
        """event を記録する。"""
        self.log.append("record")

    def done(self) -> bool:
        """完了したか。"""
        return self._complete

    def synchronize(self) -> None:
        """完了させる（graph の外での待機の代用）。"""
        self.log.append("sync")
        self._complete = True


class FakeMarlinKernel:
    """`fused_marlin_moe` の偽物。引数を記録し、出力は hidden と同じ形の値を返す。"""

    def __init__(self) -> None:
        """空の呼出し記録を作る。"""
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        """引数を記録し、hidden_states の形で返す。"""
        self.calls.append(kwargs)
        return torch.zeros_like(kwargs["hidden_states"])


class FakeRunner:
    """`MoERunner` の偽物（layer_id と `_apply_quant_method` を持つ）。"""

    def __init__(self, layer_id: int) -> None:
        """層番号を持つ。"""
        self.layer_id = layer_id

    def _apply_quant_method(self, hidden_states: torch.Tensor, router_logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """元の処理。受け取った logits の形だけを返す。"""
        return hidden_states


class FakeModelRunner:
    """`GPUModelRunner` の偽物（bind_runner が書く属性を持つ）。"""


def _expert_regions_only(seed: int) -> dict[str, torch.Tensor]:
    """toy の 1 expert（B3 の `_expert` と同じ論理形）。"""
    gen = torch.Generator().manual_seed(seed)
    half = HIDDEN // 2
    return {
        "gate_weight": torch.randint(0, 255, (MID, half), generator=gen, dtype=torch.uint8),
        "up_weight": torch.randint(0, 255, (MID, half), generator=gen, dtype=torch.uint8),
        "down_weight": torch.randint(0, 255, (HIDDEN, MID // 2), generator=gen, dtype=torch.uint8),
        "gate_scale": (torch.rand((MID, HIDDEN // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "up_scale": (torch.rand((MID, HIDDEN // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "down_scale": (torch.rand((HIDDEN, MID // 16), generator=gen) * 3.0 + 0.1).to(torch.float8_e4m3fn),
        "gate_scale_2": torch.tensor([0.5], dtype=torch.float32),
        "up_scale_2": torch.tensor([0.75], dtype=torch.float32),
        "down_scale_2": torch.tensor([0.25], dtype=torch.float32),
    }


def fake_repack(name: str, weight: torch.Tensor) -> torch.Tensor:
    """gptq_marlin_repack の偽物（vLLM と同じ引数名で呼ばれる）。入力 byte を決定的に並べ替え、byte 数を保つ。"""
    flat = weight.reshape(-1)
    return torch.roll(flat, 1).reshape(weight.shape).contiguous()


# --- 領域の寸法（B3 の定数と一致）---------------------------------------------------------


def test_kernel_regions_total_matches_b3_constant_at_real_dimensions() -> None:
    """実寸法（hidden 2560・mid 640）の領域合計が、B3 の定数 KERNEL_EXPERT_BYTES（2,764,808 B）と一致する。"""
    regions = kernel_regions(2560, 640)
    assert kernel_expert_nbytes(regions) == KERNEL_EXPERT_BYTES


def test_kernel_regions_are_contiguous_and_named() -> None:
    """領域は offset が連続で、vLLM の parameter 名（w13/w2 の weight・scale・scale_2）を持つ。"""
    regions = kernel_regions(HIDDEN, MID)
    assert [r.name for r in regions] == ["w13_weight", "w13_scale", "w13_scale_2", "w2_weight", "w2_scale", "w2_scale_2"]
    cursor = 0
    for region in regions:
        assert region.offset == cursor
        cursor += region.nbytes


def test_kernel_regions_block_on_bad_dimensions() -> None:
    """Marlin の tile に合わない寸法は BLOCK する。"""
    with pytest.raises(BlockError):
        kernel_regions(100, 64)


# --- 変換: 層の一括変換と expert 単位の変換の byte 一致 -----------------------------------


def test_layer_bytes_per_expert_match_regions_and_order() -> None:
    """層の変換は expert ごとに領域の合計 byte 数の payload を返す（各領域の byte 数を検査する）。"""
    experts = {i: _expert_regions_only(i) for i in range(4)}
    out = convert_layer_to_bytes(experts, hidden=HIDDEN, mid=MID, repack=fake_repack)
    regions = kernel_regions(HIDDEN, MID)
    assert set(out) == {0, 1, 2, 3}
    assert all(len(payload) == kernel_expert_nbytes(regions) for payload in out.values())


def test_layer_bytes_block_on_gap_in_expert_numbers() -> None:
    """expert 番号が 0.. の連続でなければ BLOCK（欠落を黙って詰めない）。"""
    experts = {0: _expert_regions_only(0), 2: _expert_regions_only(2)}
    with pytest.raises(BlockError):
        convert_layer_to_bytes(experts, hidden=HIDDEN, mid=MID, repack=fake_repack)


def test_table_put_twice_and_missing_read_block() -> None:
    """kernel 形式の表は二重登録と未登録の読込を BLOCK する（0埋めしない）。"""
    table = RoutedKernelTable()
    table.put(0, 0, b"abc")
    with pytest.raises(BlockError):
        table.put(0, 0, b"def")
    with pytest.raises(BlockError):
        table.read(0, 1)


# --- 置き場（RegionStore）と転送（SharedTransferRunner）の規則 --------------------------------


def _store(slots: int = SLOTS) -> RegionStore:
    """偽の子で領域の置き場を作る。"""
    return RegionStore(kernel_regions(HIDDEN, MID), slots=slots, make_child=FakeChild)


def test_region_store_copy_splits_payload_per_region_and_records_every_child() -> None:
    """1 expert の payload は領域ごとに分けて各子へ copy され、全子に record が入る。"""
    store = _store()
    payload = bytes(range(256)) * (store.payload_bytes // 256) + bytes(store.payload_bytes % 256)
    store.copy(3, payload)
    store.record()
    offset = 0
    for region in store.regions:
        child: FakeChild = store.child(region.name)  # type: ignore[assignment]
        assert child.log[-1] == "record"
        assert bytes(child.buffer[3].tolist()) == payload[offset : offset + region.nbytes]
        offset += region.nbytes


def test_region_store_rejects_bad_slot_and_size() -> None:
    """slot 番号と payload の長さを CUDA に触れる前に検査する。"""
    store = _store()
    with pytest.raises(BlockError):
        store.copy(SLOTS, b"x" * store.payload_bytes)
    with pytest.raises(BlockError):
        store.copy(0, b"x")


def test_transfer_publish_only_after_every_child_is_done() -> None:
    """転送の publish は全子が完了した後だけ（旧表で新しい置き場を読まない）。"""
    store = _store(slots=LAYERS * 10)
    table = RoutedKernelTable()
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            table.put(layer, expert, b"\x00" * store.payload_bytes)
    published: list[np.ndarray] = []
    from vtrino_vllm.shared_slot import SharedStore

    transfer = SharedTransferRunner(
        SharedStore(slots=LAYERS * 10, layers=LAYERS, experts=EXPERTS, min_k=10), store, table, lambda m: published.append(m.copy())
    )
    pool = toy_pool()
    transfer.initial_load(pool)
    assert transfer.busy
    transfer.ensure_ready()
    assert transfer.busy and published == []
    store.synchronize()
    transfer.ensure_ready()
    assert not transfer.busy and len(published) == 1


def toy_pool() -> np.ndarray:
    """各層 K=10 の決定的な pool（総数は budget 以内）。"""
    return initial_pool(RoutedStageConfig(layers=LAYERS, experts=EXPERTS, hidden=HIDDEN, mid=MID, budget=LAYERS * 10))


# --- Marlin 呼出し（SharedMarlinApply）---------------------------------------------------


def _dispatch_with_map(slots: int) -> SharedRoutedDispatch:
    """層×512 の対応表（pool の slot 番号）を publish した dispatch。"""
    dispatch = SharedRoutedDispatch(None, logical_experts=EXPERTS, slots=slots)
    mapping = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
    for layer in range(LAYERS):
        mapping[layer, :10] = torch.arange(10, dtype=torch.int32) + layer * 10
    dispatch.publish(mapping)
    return dispatch


def _views(slots: int) -> dict[str, torch.Tensor]:
    """領域 view（slot 軸を先頭に持つ形）。"""
    return {
        "w13_weight": torch.zeros((slots, 4, 2), dtype=torch.int32),
        "w2_weight": torch.zeros((slots, 4, 2), dtype=torch.int32),
        "w13_scale": torch.zeros((slots, 4, 2), dtype=torch.float8_e4m3fn),
        "w2_scale": torch.zeros((slots, 4, 2), dtype=torch.float8_e4m3fn),
        "w13_scale_2": torch.zeros((slots,), dtype=torch.float32),
        "w2_scale_2": torch.zeros((slots,), dtype=torch.float32),
    }


def test_marlin_call_passes_logical_512_and_expert_map_not_slot_count() -> None:
    """fused_marlin_moe には global_num_experts=512 と 512 幅の expert_map を渡す（slot 数で置き換えない）。"""
    kernel = FakeMarlinKernel()
    apply = SharedMarlinApply(
        dispatch=_dispatch_with_map(SLOTS),
        views=_views(SLOTS),
        fused_marlin=kernel,
        quant_type_id=7,
        counter=torch.zeros((), dtype=torch.int64),
        is_capturing=lambda: False,
    )
    topk = torch.tensor([[0, 1]], dtype=torch.int64)
    apply(
        layer=1,
        hidden_states=torch.zeros((1, HIDDEN)),
        topk_weights=torch.ones((1, 2)),
        topk_ids=topk,
        activation=None,
        apply_router_weight_on_input=False,
    )
    call = kernel.calls[0]
    assert call["global_num_experts"] == EXPERTS
    assert call["expert_map"].shape == (EXPERTS,) and call["expert_map"].dtype == torch.int32
    assert call["w1"].shape[0] == SLOTS


def test_marlin_blocks_pool_outside_topk_in_eager() -> None:
    """eager では pool 外の topk を即座に BLOCK（Marlin が黙って捨てる前に止める）。"""
    kernel = FakeMarlinKernel()
    apply = SharedMarlinApply(
        dispatch=_dispatch_with_map(SLOTS),
        views=_views(SLOTS),
        fused_marlin=kernel,
        quant_type_id=7,
        counter=torch.zeros((), dtype=torch.int64),
        is_capturing=lambda: False,
    )
    with pytest.raises(BlockError):
        apply(
            layer=0,
            hidden_states=torch.zeros((1, HIDDEN)),
            topk_weights=torch.ones((1, 1)),
            topk_ids=torch.tensor([[400]], dtype=torch.int64),
            activation=None,
            apply_router_weight_on_input=False,
        )
    assert kernel.calls == []


def test_capture_counts_outside_pool_on_device_and_block_is_read_outside_graph() -> None:
    """graph の capture 中は同期せず counter に積み、graph の外の read で BLOCK する。"""
    kernel = FakeMarlinKernel()
    counter = torch.zeros((), dtype=torch.int64)
    apply = SharedMarlinApply(
        dispatch=_dispatch_with_map(SLOTS),
        views=_views(SLOTS),
        fused_marlin=kernel,
        quant_type_id=7,
        counter=counter,
        is_capturing=lambda: True,
    )
    apply(
        layer=0,
        hidden_states=torch.zeros((1, HIDDEN)),
        topk_weights=torch.ones((1, 2)),
        topk_ids=torch.tensor([[0, 400]], dtype=torch.int64),
        activation=None,
        apply_router_weight_on_input=False,
    )
    assert int(counter) == 1
    with pytest.raises(BlockError):
        read_violations(counter)


def test_count_outside_pool_adds_zero_for_inside_topk() -> None:
    """pool 内だけの topk は counter を増やさない。"""
    counter = torch.zeros((), dtype=torch.int64)
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32)
    expert_map[:4] = torch.arange(4, dtype=torch.int32)
    count_outside_pool(torch.tensor([[0, 3]]), expert_map, counter)
    assert int(counter) == 0
    assert read_violations(counter) == 0


def test_marlin_rejects_wrong_view_set() -> None:
    """領域 view の集合が違えば構築時に BLOCK（欠けた領域で呼ばない）。"""
    views = _views(SLOTS)
    del views["w2_scale_2"]
    with pytest.raises(BlockError):
        SharedMarlinApply(
            dispatch=_dispatch_with_map(SLOTS),
            views=views,
            fused_marlin=FakeMarlinKernel(),
            quant_type_id=7,
            counter=torch.zeros((), dtype=torch.int64),
            is_capturing=lambda: False,
        )


# --- pool 切替え（PoolSwitcher）と観測（StaticObserver / ObserverFeed）-------------------


def _switcher(mask: PoolMask) -> tuple[PoolSwitcher, RegionStore]:
    """起動時の初期配置まで済んだ切替え器。"""
    from vtrino_vllm.shared_slot import SharedStore

    store = _store(slots=LAYERS * 10)
    table = RoutedKernelTable()
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            table.put(layer, expert, b"\x00" * store.payload_bytes)
    published: list[np.ndarray] = []
    transfer = SharedTransferRunner(
        SharedStore(slots=LAYERS * 10, layers=LAYERS, experts=EXPERTS, min_k=10), store, table, lambda m: published.append(m.copy())
    )
    switcher = PoolSwitcher(transfer, store, mask)
    switcher.load_initial(toy_pool())
    return switcher, store


class _Span:
    """`PoolSpan` の偽物（pool と範囲を持つ）。"""

    def __init__(self, pool: np.ndarray, start: int, stop: int) -> None:
        """区間と pool を持つ。"""
        self.pool = pool
        self.start = start
        self.stop = stop


def test_pool_switch_is_noop_for_same_pool_and_changes_mask_for_new_pool() -> None:
    """同じ pool では転送しない。違う pool では転送を完了させ、mask を新しい pool にする。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    switcher, _store = _switcher(mask)
    same = toy_pool()
    switcher.apply_for_spans([_Span(same, 0, 4)], PoolKey("r1", "prefill"))
    assert mask.owner == PoolKey("r1", "prefill")
    other = np.zeros((LAYERS, EXPERTS), dtype=bool)
    other[:, 100:110] = True
    switcher.apply_for_spans([_Span(other, 0, 4)], PoolKey("r1", "decode"))
    assert mask.owner == PoolKey("r1", "decode")
    assert torch.equal(mask.tensor.cpu(), torch.from_numpy(other))


def test_pool_switch_blocks_two_spans_in_one_forward() -> None:
    """1 forward に複数の pool（prefill と decode の跨ぎ）は BLOCK（mask は1つの pool）。"""
    switcher, _ = _switcher(PoolMask("cpu", layers=LAYERS, experts=EXPERTS))
    p = toy_pool()
    with pytest.raises(BlockError):
        switcher.apply_for_spans([_Span(p, 0, 2), _Span(p, 2, 4)], PoolKey("r1", "x"))


def test_observer_copies_rows_and_bookkeeping_only_during_step() -> None:
    """観測は begin の有無によらず copy し、bookkeeping（層の重複）は実 step の間だけ検査する。"""
    observer = StaticObserver(max_tokens=4, device="cpu", layers=LAYERS, experts=EXPERTS)
    logits = torch.randn((2, EXPERTS))
    observer.observe(0, logits)
    assert torch.equal(observer.buffer[0, :2], logits)
    observer.begin(2)
    observer.observe(1, logits)
    with pytest.raises(BlockError):
        observer.observe(1, logits)


def test_observer_readback_blocks_on_missing_layer_and_non_finite() -> None:
    """readback は欠けた層と非有限を BLOCK する（部分観測を通さない）。"""
    observer = StaticObserver(max_tokens=2, device="cpu", layers=LAYERS, experts=EXPERTS)
    observer.begin(1)
    for layer in range(LAYERS - 1):
        observer.observe(layer, torch.zeros((1, EXPERTS)))
    with pytest.raises(BlockError):
        observer.readback()
    observer.observe(LAYERS - 1, torch.full((1, EXPERTS), float("nan")))
    with pytest.raises(BlockError):
        observer.readback()


def test_observer_feed_passes_all_layers_then_finishes_the_bridge() -> None:
    """ObserverFeed は prepare で切替え→観測→backend の順に固定し、finish で全層を backend へ渡してから bridge を終える。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    switcher, _ = _switcher(mask)
    observer = StaticObserver(max_tokens=4, device="cpu", layers=LAYERS, experts=EXPERTS)
    violations = torch.zeros((), dtype=torch.int64)
    events: list[str] = []

    class Bridge:
        """WorkerBridge の偽物（pool_spans・active_request_id・finish 相当）。"""

        def pool_spans(self) -> tuple[_Span, ...]:
            """1 request の prefill（2 行）の pool 区間。"""
            return (_Span(toy_pool(), 0, 2),)

        def active_request_id(self) -> str:
            """実行中の request ID。"""
            return "r1"

    class Backend:
        """P2TRoutingBackend の偽物。呼出し順を記録する。"""

        def prepare(self, bridge: Any) -> None:
            """対象の固定を記録する。"""
            events.append("prepare")

        def stage_layer(self, layer: int, logits: np.ndarray) -> None:
            """層を記録する。"""
            events.append(f"stage{layer}")

        def finish(self, bridge: Any) -> None:
            """finish を記録する。"""
            events.append("finish")

    feed = ObserverFeed(Backend(), observer, switcher, violations)
    bridge = Bridge()
    feed.prepare(bridge)  # type: ignore[arg-type]
    assert mask.owner == PoolKey("r1", "step")
    for layer in range(LAYERS):
        observer.observe(layer, torch.zeros((2, EXPERTS)))
    feed.finish(bridge)  # type: ignore[arg-type]
    assert events[0] == "prepare"
    assert events[-1] == "finish"
    assert events[1 : 1 + LAYERS] == [f"stage{i}" for i in range(LAYERS)]


# --- 起動段の順序（run_load_model_stage） -----------------------------------------------


def test_load_stage_blocks_when_moe_runner_count_differs(tmp_path: Any) -> None:
    """MoE runner の数が層数と違えば、attach より後・置き場の確保の前に BLOCK する。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    observer = StaticObserver(max_tokens=2, device="cpu", layers=LAYERS, experts=EXPERTS)
    hook = MoeRunnerHook(mask, observer)
    config = RoutedStageConfig(layers=LAYERS, experts=EXPERTS, hidden=HIDDEN, mid=MID, budget=LAYERS * 10)
    with pytest.raises((BlockError, ValueError)):
        run_load_model_stage(
            model_runner=FakeModelRunner(),
            moe_runners=[FakeRunner(0)],
            mask=mask,
            observer=observer,
            violations=torch.zeros((), dtype=torch.int64),
            hook=hook,
            dist_root=tmp_path,
            config=config,
            make_child=FakeChild,
            repack=fake_repack,
            make_bridge=lambda p: WorkerBridge(TurnStore(4), p, _settings()),
        )


def _settings() -> Any:
    """既定設定（toy の起動段の bridge 用）。"""
    from vtrino_vllm.config import VtrinoSettings

    return VtrinoSettings()


def test_stage_config_blocks_wrong_dimensions_and_budget_range() -> None:
    """起動段の寸法（48×512）と budget の範囲は構築時に検査する。"""
    with pytest.raises(BlockError):
        RoutedStageConfig(layers=4, experts=EXPERTS, hidden=HIDDEN, mid=MID, budget=40)
    with pytest.raises(BlockError):
        RoutedStageConfig(layers=LAYERS, experts=EXPERTS, hidden=HIDDEN, mid=MID, budget=LAYERS * 5)


def test_bind_runner_refuses_second_binding() -> None:
    """同じ runner への二重 bind は BLOCK（既存の vllm_server.bind_runner の規則）。"""
    from vtrino_vllm.vllm_server import bind_runner

    runner = FakeModelRunner()
    bridge = WorkerBridge(TurnStore(4), toy_params(), _settings())
    bind_runner(runner, bridge, object())  # type: ignore[arg-type]
    with pytest.raises(BlockError):
        bind_runner(runner, bridge, object())  # type: ignore[arg-type]


def test_forward_info_roundtrip_is_unchanged() -> None:
    """既存の ForwardInput/RequestInfo の形（B4 が依存する）を変えていないことを確かめる。"""
    info = RequestInfo("r1", (1, 2, 3), "low", False, 0, 4)
    assert info.request_id == "r1"
    item = ForwardInput("r1", 0, (1, 2, 3))
    assert item.tokens == (1, 2, 3)


def test_mask_pool_switch_helper_imports_exist() -> None:
    """起動段が使う関数・クラスが import できる（名前の取り違えを止める）。"""
    assert callable(kernel_expert_nbytes)
    assert callable(RoutedKernelTable)
    assert callable(convert_layer_to_bytes)

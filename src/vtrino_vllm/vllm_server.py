"""vLLM標準サーバとV1 engine/Model Runner V2へのSHA固定接続。importは登録時だけ。"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Protocol

from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PatchTarget, verify_patch_targets
from vtrino_vllm.server_bridge import (
    EFFORT_KEY,
    PAST_KEY,
    Completion,
    ForwardInput,
    RequestInfo,
    WorkerBridge,
    attach_sampling_metadata,
    output_limit,
    validate_server_config,
)

TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("entrypoints/openai/chat_completion/protocol.py", "4bdc71f668e4820d8ae5bae2a153fed0296b430cd6353ace8c0c27cfb982ebc1"),
    PatchTarget("entrypoints/openai/chat_completion/serving.py", "532dadea845c77a5a79011027b9989987c3e32467614e993f439f29c924de002"),
    PatchTarget("config/vllm.py", "057b0a7f80db28522ee46b41f9ae5bd7a0c1998a08e111c5a6ddcb8c08f07f8d"),
    PatchTarget("v1/core/sched/scheduler.py", "f820bee4f42b878b262a30f3728a97d7413477b2a277748e20f2528ac2ec2f2a"),
    PatchTarget("v1/worker/gpu/model_runner.py", "725c47114e148ade3a26b4cc9c5f7295588fdd387afc3cb5fdb2d16513a1bb5c"),
    PatchTarget("v1/worker/gpu/warmup.py", "423ac32d58fe008c228cfa223e4fcebfcf87e3463a9dbdf80a083c0578d73723"),
)
_INSTALLED: VtrinoSettings | None = None


class RoutingBackend(Protocol):
    """部品Bのdevice mask/集約との境界。toyはnumpy観測を直接渡せる。"""

    def prepare(self, bridge: WorkerBridge) -> None:
        """graph外でpool_spansを配置し、mask前観測の対象を固定する。"""
        ...

    def finish(self, bridge: WorkerBridge) -> None:
        """全層のmask前観測をbridge.observe_layerへ渡し終える。"""
        ...


def bind_runner(runner: Any, bridge: WorkerBridge, backend: RoutingBackend) -> None:
    """部品Bのモデル構築後に1度接続する。未接続の実requestは明示的にBLOCKする。"""
    if hasattr(runner, "_vtrino_binding"):
        raise BlockError("BLOCK 同じrunnerへのP2T二重接続")
    runner._vtrino_binding = (bridge, backend)


@dataclass(frozen=True)
class StepPacket:
    """既存SchedulerOutputに添えるpickle可能な状態。HTTP/APIを置き換えない。"""

    new_requests: tuple[RequestInfo, ...]
    forwards: tuple[ForwardInput, ...]
    completions: tuple[Completion, ...]
    preempted: tuple[str, ...]


def packet_from_scheduler(scheduler: Any, output: Any) -> StepPacket:
    """schedulerの確定tokenと位置をsnapshotする。workerへ全生成列を毎stepコピーしない。"""
    infos: list[RequestInfo] = []
    starts = dict(zip(output.scheduled_cached_reqs.req_ids, output.scheduled_cached_reqs.num_computed_tokens, strict=True))
    for new in output.scheduled_new_reqs:
        sampling = new.sampling_params
        if sampling is None or new.prompt_token_ids is None:
            raise BlockError("BLOCK 部品Eはtoken IDのchat生成のみ対応")
        extra = sampling.extra_args or {}
        if EFFORT_KEY not in extra or extra.get(PAST_KEY) not in (0, 1):
            raise BlockError("BLOCK chatからのP2T metadataがworker経路に無い")
        infos.append(
            RequestInfo(
                new.req_id,
                tuple(new.prompt_token_ids),
                extra[EFFORT_KEY],
                bool(extra[PAST_KEY]),
                new.num_computed_tokens,
                sampling.max_tokens,
            )
        )
        starts[new.req_id] = new.num_computed_tokens
    forwards: list[ForwardInput] = []
    for request_id, n in output.num_scheduled_tokens.items():
        start = starts[request_id]
        tokens = tuple(scheduler.requests[request_id]._all_token_ids[start : start + n])
        if len(tokens) != n:
            raise BlockError("BLOCK schedulerの実tokenとforward行数が不一致")
        forwards.append(ForwardInput(request_id, start, tokens))
    pending = getattr(scheduler, "_vtrino_completions", {})
    events = tuple(pending.pop(key) for key in sorted(output.finished_req_ids) if key in pending)
    if {event.request_id for event in events} != set(output.finished_req_ids):
        raise BlockError("BLOCK 終了理由の無いrequest完了通知")
    return StepPacket(tuple(infos), tuple(forwards), events, tuple(sorted(output.preempted_req_ids or ())))


def install_server(settings: VtrinoSettings, root: Path | None = None) -> None:
    """全対象SHAを検査してから最小wrapperを登録する。ディスク上のvLLMは変更しない。"""
    global _INSTALLED
    if _INSTALLED is not None:
        if _INSTALLED != settings:
            raise BlockError("同processの部品E設定を変更できない")
        return
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise BlockError("vLLM rootを特定できない")
    actual_root = Path(next(iter(spec.submodule_search_locations)))
    if root is not None and root.resolve() != actual_root.resolve():
        raise BlockError("SHA検査rootとimportするvLLM rootが不一致")
    verify_patch_targets(actual_root, TARGETS)
    protocol = importlib.import_module("vllm.entrypoints.openai.chat_completion.protocol").ChatCompletionRequest
    serving = importlib.import_module("vllm.entrypoints.openai.chat_completion.serving").OpenAIServingChat
    validation_error = importlib.import_module("vllm.exceptions").VLLMValidationError
    config_cls = importlib.import_module("vllm.config.vllm").VllmConfig
    scheduler_cls = importlib.import_module("vllm.v1.core.sched.scheduler").Scheduler
    runner_cls = importlib.import_module("vllm.v1.worker.gpu.model_runner").GPUModelRunner
    warmup_module: Any = importlib.import_module("vllm.v1.worker.gpu.warmup")
    original_warmup = warmup_module._warmup_kernels
    original_sampling = protocol.to_sampling_params
    original_effective = serving._effective_chat_template_kwargs
    original_config = config_cls._resolve_and_verify_engram_config
    original_free = scheduler_cls._free_request
    original_schedule = scheduler_cls.schedule
    original_prepare = runner_cls.prepare_inputs
    original_execute = runner_cls.execute_model

    @wraps(original_effective)
    def effective(server: Any, request: Any) -> Any:
        """parser/templateと同じ解決済みkwargsを変換時まで保持する。"""
        if request.n not in (None, 1) or request.use_beam_search:
            raise validation_error("BLOCK 部品E初回はn=1・beam search無効のみ対応", parameter="n/use_beam_search")
        result = original_effective(server, request)
        object.__setattr__(request, "_vtrino_effective_kwargs", dict(result))
        return result

    @wraps(original_sampling)
    def sampling(request: Any, max_tokens: int, default_sampling_params: Any) -> Any:
        """標準のsampling値を保持してP2T metadataと出力上限だけを足す。"""
        try:
            limit = output_limit(request, max_tokens, settings)
            result = original_sampling(request, limit, default_sampling_params)
            attach_sampling_metadata(request, result)
            return result
        except BlockError as exc:
            raise validation_error(str(exc), parameter="vtrino_p2t") from exc

    @wraps(original_config)
    def resolve(config: Any) -> Any:
        """容量式と実際のserver長を一致させ、暗黙のrunner変更も拒否する。"""
        validate_server_config(config, settings)
        return original_config(config)

    @wraps(original_free)
    def free(scheduler: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        """破棄前の確定終了理由と生成tokenをworker通知まで保持する。"""
        event = Completion(request.request_id, request.status.name, tuple(request.output_token_ids))
        result = original_free(scheduler, request, *args, **kwargs)
        if not hasattr(scheduler, "_vtrino_completions"):
            scheduler._vtrino_completions = {}
        scheduler._vtrino_completions[event.request_id] = event
        return result

    @wraps(original_schedule)
    def schedule(scheduler: Any, *args: Any, **kwargs: Any) -> Any:
        """既存executorのSchedulerOutput転送をそのまま使う。"""
        result = original_schedule(scheduler, *args, **kwargs)
        result._vtrino_packet = packet_from_scheduler(scheduler, result)
        return result

    @wraps(original_prepare)
    def prepare(runner: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
        """標準prepare後・model呼出し前に実行行を照合し、poolと新規観測位置を渡す。"""
        result = original_prepare(runner, output, *args, **kwargs)
        packet = getattr(runner, "_vtrino_step", None)
        if packet is not None:
            bridge, routing = runner._vtrino_binding
            if len(packet.forwards) != 1 or tuple(result.req_ids) != (packet.forwards[0].request_id,):
                raise BlockError("BLOCK P2Tの入力行/request対応が不一致")
            bridge.begin(packet.forwards[0])
            routing.prepare(bridge)
        return result

    @wraps(original_execute)
    def execute(runner: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
        """新規・完了・preemptを処理し、実forward成功後だけ観測を確定する。"""
        dummy_run = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        if dummy_run or getattr(runner, "_vtrino_warmup", False):
            return original_execute(runner, output, *args, **kwargs)
        packet = getattr(output, "_vtrino_packet", None)
        if not isinstance(packet, StepPacket):
            raise BlockError("BLOCK schedulerのP2T接続metadataが無い")
        binding = getattr(runner, "_vtrino_binding", None)
        if binding is None:
            raise BlockError("BLOCK 部品BのP2T mask/観測backend未接続（bind_runnerが必要）")
        bridge, routing = binding
        try:
            for event in packet.completions:
                bridge.finish(event)
            for request_id in packet.preempted:
                bridge.preempt(request_id)
            for info in packet.new_requests:
                bridge.accept(info)
            runner._vtrino_step = packet
            result = original_execute(runner, output, *args, **kwargs)
            if packet.forwards:
                routing.finish(bridge)
                bridge.end()
            return result
        except BaseException:
            bridge.fail_all("runner実行失敗")
            raise
        finally:
            runner._vtrino_step = None

    @wraps(original_warmup)
    def warmup(runner: Any, *args: Any, **kwargs: Any) -> Any:
        """標準JIT warmupの内部requestだけを観測寿命から分離する。外部metadata欠落は許さない。"""
        if getattr(runner, "_vtrino_step", None) is not None:
            raise BlockError("BLOCK 実request実行中のwarmup")
        runner._vtrino_warmup = True
        try:
            return original_warmup(runner, *args, **kwargs)
        finally:
            runner._vtrino_warmup = False

    protocol.to_sampling_params = sampling
    serving._effective_chat_template_kwargs = effective
    config_cls._resolve_and_verify_engram_config = resolve
    scheduler_cls._free_request = free
    scheduler_cls.schedule = schedule
    runner_cls.prepare_inputs = prepare
    runner_cls.execute_model = execute
    warmup_module._warmup_kernels = warmup
    _INSTALLED = settings

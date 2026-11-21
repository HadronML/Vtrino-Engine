"""`vtrino serve --toy` の起動経路。検査用の合成モデル（48層・512 expert）と合成 byte tokenizer で engine を作り、HTTP を開く。

実重み・実 tokenizer は範囲外（配布の tokenizer.json は読込口だけ契約として置く）。よって起動時に
「合成 tokenizer を使う」ことを標準エラーへ明示し、黙って本番経路を装わない。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer, build_byte_tokenizer
from vtrino_engine.engine import Engine, EngineConfig, routing_log_line
from vtrino_engine.errors import BlockError
from vtrino_engine.server.app import ServerConfig, make_server

CHAT_TEMPLATE = Path(__file__).parent / "chat" / "assets" / "chat_template.jinja"


def run_toy_server(*, host: str, port: int, max_queue: int, request_timeout: float, history_pool: str = "c",
                   p2t_mode: str = "dynamic", speculative: Any = None) -> int:
    """合成モデルで engine を作り、serve_forever を回す。Ctrl-C で終了する。

    toy の既定の投機は、検査用の drafter（DFlash2 の toy 配布）が無いため `--speculative off` だけを受ける（既定の auto は理由付き BLOCK）。
    """
    print(
        "vtrino serve --toy: starts with a synthetic tokenizer (byte-level, for checks only) and synthetic weights."
        "Responses are not from a real model.",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory(prefix="vtrino-toy-") as tmp:
        tok_path = Path(tmp) / "tokenizer.json"
        build_byte_tokenizer(tok_path)
        tokenizer = ChatTokenizer(tok_path)
        template = ChatTemplate(CHAT_TEMPLATE.read_text(encoding="utf-8"))
        try:
            engine = Engine.toy(tokenizer=tokenizer, template=template,
                                config=EngineConfig(max_output_tokens=512, history_pool=history_pool, p2t_mode=p2t_mode, speculative=speculative))
        except BlockError as exc:
            print(f"{exc}", file=sys.stderr)
            return 2
        print(f"vtrino serve --toy: {routing_log_line(engine.routing_receipt)}", file=sys.stderr)  # E-H12d
        server = make_server(engine, ServerConfig(host=host, port=port, max_queue=max_queue, request_timeout=request_timeout))
        print(f"listening on http://{host}:{server.server_address[1]}", file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


def _mlx_backend() -> object:
    """MLX backend を作る。mlx が無い・Metal GPU で無い環境は理由付きで BLOCK（CPU へ黙って落とさない）。"""
    import importlib.util

    from vtrino_engine.errors import BlockError

    if importlib.util.find_spec("mlx") is None:
        raise BlockError("BLOCK backend=mlx requires mlx (uv sync --extra mlx). Does not silently switch to CPU")
    from vtrino_engine.backends.mlx.backend import MLXBackend

    return MLXBackend()


def mlx_capacity_gate(root: Path, *, manifest_sha256: str, detect: Any = None) -> Any:
    """MLX の起動前容量判定（方針 A: pool を全部常駐）。配布 config の寸法と実機の Metal 上限で計算し、足りなければ BLOCK。

    manifest の SHA を外部 pin と照合してから config を読む（loader と同じ順序。pin 前に配布物を読まない）。
    BLOCK の文面に、上限を上げる `sudo sysctl iogpu.wired_limit_mb=<値>` を示す（engine は自動で変えない）。
    """
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.hardware import detect_hardware
    from vtrino_engine.config.memory import compute_plan, geometry_from_config, require_fits
    from vtrino_engine.dist.io import file_pin, read_json, safe_path
    from vtrino_engine.errors import BlockError

    if file_pin(safe_path(Path(root), "vtrino-manifest.json"))["sha256"] != manifest_sha256:
        raise BlockError("BLOCK distribution manifest SHA does not match external pin")
    settings = load_settings(None, {"backend": "mlx", "pool_resident_all": True})
    geometry = geometry_from_config(read_json(safe_path(Path(root), "config.json")))
    hw = (detect or detect_hardware)(backend="mlx")
    plan = compute_plan(settings, geometry, hw)
    require_fits(plan)
    return plan


def run_distribution_server(*, root: str, manifest_sha256: str, host: str, port: int, max_queue: int,
                            request_timeout: float, history_pool: str = "c", expert_cache_bytes: int = 2**30,
                            backend: str = "reference", device: str | None = None, p2t_mode: str = "dynamic",
                            speculative: Any = None, gpu_slots: int | None = None) -> int:
    """配布物を読み、serve_forever を回す。backend=reference は CPU 参照、backend=torch は指定 device（既定なし）。

    speculative は既定の auto（配布の drafter で解決。drafter が無い配布は理由付き BLOCK）・None（`--speculative off`）・明示の block。
    gpu_slots（E-H10）は backend=torch の 2 段 cache の GPU 段の容量（None は従来の全 slot を device）。
    読込の失敗（pin・template・寸法・device・drafter の BLOCK）は起動しない。
    """
    from vtrino_engine.errors import BlockError

    try:
        chosen: Any = None
        if gpu_slots is not None and backend != "torch":
            raise BlockError("BLOCK gpu_slots (two-tier cache) is only for backend=torch")
        if backend == "torch":
            from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

            if device is None:
                raise BlockError("BLOCK backend=torch requires device")
            chosen = TorchDeviceBackend(device, gpu_slots=gpu_slots)
        elif backend == "mlx":
            if p2t_mode == "dynamic":
                raise BlockError("BLOCK dynamic P2T routing is not supported by MLX; specify --p2t-mode fixed for comparison")
            chosen = _mlx_backend()
            plan = mlx_capacity_gate(Path(root), manifest_sha256=manifest_sha256)
            print(f"vtrino serve: MLX capacity OK (pool {plan.resident_pool_slots} experts all resident, {plan.hardware.device_name})",
                  file=sys.stderr)
        engine = Engine.from_distribution(Path(root), manifest_sha256=manifest_sha256,
                                          config=EngineConfig(history_pool=history_pool, p2t_mode=p2t_mode, speculative=speculative),
                                          expert_cache_bytes=expert_cache_bytes, backend=chosen)
    except BlockError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2
    label = {"reference": "CPU reference backend (slow; numerical reference for verification)", "mlx": "MLX backend (Metal; correctness version)"}.get(
        backend, f"torch backend (device={device})")
    print(f"vtrino serve: {label}: loaded the distribution.", file=sys.stderr)
    print(f"vtrino serve: {routing_log_line(engine.routing_receipt)}", file=sys.stderr)  # E-H12d: 選ばれた routing の経路
    server = make_server(engine, ServerConfig(host=host, port=port, max_queue=max_queue, request_timeout=request_timeout))
    print(f"listening on http://{host}:{server.server_address[1]}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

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
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.server.app import ServerConfig, make_server

CHAT_TEMPLATE = Path(__file__).parent / "chat" / "assets" / "chat_template.jinja"


def run_toy_server(*, host: str, port: int, max_queue: int, request_timeout: float, history_pool: str = "c") -> int:
    """合成モデルで engine を作り、serve_forever を回す。Ctrl-C で終了する。"""
    print(
        "vtrino serve --toy: 合成 tokenizer（byte 単位・検査専用）と合成重みで起動する。"
        "実モデルの応答ではない。",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory(prefix="vtrino-toy-") as tmp:
        tok_path = Path(tmp) / "tokenizer.json"
        build_byte_tokenizer(tok_path)
        tokenizer = ChatTokenizer(tok_path)
        template = ChatTemplate(CHAT_TEMPLATE.read_text(encoding="utf-8"))
        engine = Engine.toy(tokenizer=tokenizer, template=template, config=EngineConfig(max_output_tokens=512, history_pool=history_pool))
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
        raise BlockError("BLOCK backend=mlx には mlx が必要（uv sync --extra mlx）。CPU へ黙って切り替えない")
    from vtrino_engine.backends.mlx.backend import MLXBackend

    return MLXBackend()


def run_distribution_server(*, root: str, manifest_sha256: str, host: str, port: int, max_queue: int,
                            request_timeout: float, history_pool: str = "c", expert_cache_bytes: int = 2**30,
                            backend: str = "reference", device: str | None = None) -> int:
    """配布物を読み、serve_forever を回す。backend=reference は CPU 参照、backend=torch は指定 device（既定なし）。

    読込の失敗（pin・template・寸法・device の BLOCK）は起動しない。
    """
    from vtrino_engine.errors import BlockError

    try:
        chosen: Any = None
        if backend == "torch":
            from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

            if device is None:
                raise BlockError("BLOCK backend=torch には device が必要")
            chosen = TorchDeviceBackend(device)
        elif backend == "mlx":
            chosen = _mlx_backend()
        engine = Engine.from_distribution(Path(root), manifest_sha256=manifest_sha256,
                                          config=EngineConfig(history_pool=history_pool),
                                          expert_cache_bytes=expert_cache_bytes, backend=chosen)
    except BlockError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2
    label = {"reference": "CPU 参照 backend（遅い。数値の正本・検証用）", "mlx": "MLX backend（Metal・正しさの版）"}.get(
        backend, f"torch backend（device={device}）")
    print(f"vtrino serve: {label}で配布物を読み込んだ。", file=sys.stderr)
    server = make_server(engine, ServerConfig(host=host, port=port, max_queue=max_queue, request_timeout=request_timeout))
    print(f"listening on http://{host}:{server.server_address[1]}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

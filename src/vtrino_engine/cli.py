"""専用engineのCLI。`check`（理論容量の検査）と `serve`（OpenAI 互換 API・検査用の toy 合成モデル）。

`serve --root` は配布物を CPU 参照 backend で読む（manifest の外部 SHA pin が必須）。`--toy` は検査用の
合成モデルで起動する明示の指定である。両方・どちらも無い指定は拒否する（黙って片方へ切り替えない）。
"""
from __future__ import annotations

import argparse
import sys

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def main(argv: list[str] | None = None) -> int:
    """サブコマンドを振り分ける。未対応は非 0 で終わり、成功を装わない。"""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "check":
        from vtrino_engine.check import main as check_main
        return check_main(arguments[1:])
    if arguments and arguments[0] == "serve":
        return _serve(arguments[1:])
    parser = argparse.ArgumentParser(prog="vtrino", description="Vtrino-V1-Flash専用engine（開発中）")
    parser.add_argument("command", choices=["check", "serve"], help="check: 設定・理論容量を検査 / serve: OpenAI 互換 API")
    parser.parse_args(arguments)
    return 0


def _serve(arguments: list[str]) -> int:
    """serve の引数を検査して起動する（--root は配布物、--toy は検査用の合成モデル）。"""
    parser = argparse.ArgumentParser(prog="vtrino serve", description="OpenAI 互換 API を起動する（loopback 既定）")
    parser.add_argument("--root", help="配布 root（vtrino-engine の配布物。--manifest-sha256 の外部 pin が必須）")
    parser.add_argument("--manifest-sha256", help="配布 vtrino-manifest.json の SHA-256（外部 pin、不一致は起動しない）")
    parser.add_argument("--expert-cache-bytes", type=int, default=2**30, help="routed expert の CPU cache 上限（bytes）")
    parser.add_argument("--backend", choices=["reference", "torch", "mlx"], help="計算 backend（reference: CPU 参照、torch: device 汎用 torch、mlx: Apple Metal の MLX）")
    parser.add_argument("--device", help="backend=torch の計算 device（cpu か cuda:N）。torch 以外では指定できない")
    parser.add_argument("--toy", action="store_true", help="検査用の合成モデル（48層・512 expert・幅は縮小）で起動する")
    parser.add_argument("--host", default="127.0.0.1", help="待受 host（既定 loopback）")
    parser.add_argument("--port", type=int, default=18085, help="待受 port")
    parser.add_argument("--allow-remote", action="store_true", help="loopback 以外の bind を明示的に許可する")
    parser.add_argument("--max-queue", type=int, default=4, help="待ち行列の上限（超えたら 429）")
    parser.add_argument("--request-timeout", type=float, default=600.0, help="1 request の制限時間（秒）")
    parser.add_argument("--history-pool", choices=["a", "b", "c"], default="c",
                        help="KV の無い会話の prefill の pool（a: 自前会話の再現・b: 全体1 pool・c: turn ごとの P pool、既定 c）")
    args = parser.parse_args(arguments)
    if args.root is not None and args.toy:
        print("BLOCK --root と --toy は同時に指定できない（どちらで起動したかを曖昧にしない）。", file=sys.stderr)
        return 2
    if args.root is None and not args.toy:
        print("BLOCK serve には --root（配布物）か --toy（検査用の合成モデル）が必要。", file=sys.stderr)
        return 2
    if args.root is not None and not args.manifest_sha256:
        print("BLOCK --root には --manifest-sha256（配布 manifest の外部 pin）が必要。", file=sys.stderr)
        return 2
    if args.backend is None:
        print("BLOCK --backend（reference・torch・mlx のどれか）を明示する（黙って既定の計算を選ばない）。", file=sys.stderr)
        return 2
    if args.backend == "torch" and args.device is None:
        print("BLOCK --backend torch には --device（cpu か cuda:N）が必要。", file=sys.stderr)
        return 2
    if args.backend == "mlx" and args.toy:
        print("BLOCK --backend mlx は --root（配布物）だけ対応する（--toy の合成モデルは CPU 参照で作る）。", file=sys.stderr)
        return 2
    if args.backend != "torch" and args.device is not None:
        print("BLOCK --device は --backend torch のときだけ指定できる。", file=sys.stderr)
        return 2
    if args.toy and args.backend != "reference":
        print("BLOCK --toy は --backend reference だけ対応する（検査用の合成モデルは CPU 参照で作る）。", file=sys.stderr)
        return 2
    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        print(f"BLOCK {args.host} は loopback 以外。外部待受けは --allow-remote の明示が必要。", file=sys.stderr)
        return 2
    if args.root is not None:
        from vtrino_engine.serve import run_distribution_server

        return run_distribution_server(root=args.root, manifest_sha256=args.manifest_sha256, host=args.host, port=args.port,
                                       max_queue=args.max_queue, request_timeout=args.request_timeout,
                                       history_pool=args.history_pool, expert_cache_bytes=args.expert_cache_bytes,
                                       backend=args.backend, device=args.device)
    from vtrino_engine.serve import run_toy_server

    return run_toy_server(host=args.host, port=args.port, max_queue=args.max_queue, request_timeout=args.request_timeout,
                          history_pool=args.history_pool)

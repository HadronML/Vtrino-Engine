"""専用engineのCLI。`check`（理論容量の検査）と `serve`（OpenAI 互換 API・検査用の toy 合成モデル）。

`serve` の実重み読込は範囲外のため未実装。配布 root の指定は読込口を持たないので理由付きで拒否する
（黙って toy に切り替えない）。`--toy` は検査用の合成モデルで起動する明示の指定である。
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
    """serve の引数を検査して起動する。実重みは読めないため --toy 以外は理由付きで拒否する。"""
    parser = argparse.ArgumentParser(prog="vtrino serve", description="OpenAI 互換 API を起動する（loopback 既定）")
    parser.add_argument("--root", help="配布 root（実重みの読込口。未実装のため指定は拒否する）")
    parser.add_argument("--backend", choices=["reference"], help="計算 backend（現段階は reference のみ）")
    parser.add_argument("--toy", action="store_true", help="検査用の合成モデル（48層・512 expert・幅は縮小）で起動する")
    parser.add_argument("--host", default="127.0.0.1", help="待受 host（既定 loopback）")
    parser.add_argument("--port", type=int, default=18085, help="待受 port")
    parser.add_argument("--allow-remote", action="store_true", help="loopback 以外の bind を明示的に許可する")
    parser.add_argument("--max-queue", type=int, default=4, help="待ち行列の上限（超えたら 429）")
    parser.add_argument("--request-timeout", type=float, default=600.0, help="1 request の制限時間（秒）")
    parser.add_argument("--history-pool", choices=["a", "b", "c"], default="c",
                        help="KV の無い会話の prefill の pool（a: 自前会話の再現・b: 全体1 pool・c: turn ごとの P pool、既定 c）")
    args = parser.parse_args(arguments)
    if args.root is not None:
        print("BLOCK 実重みの読込は未実装（配布 root は受け付けない）。検査には --toy を使う。", file=sys.stderr)
        return 2
    if not args.toy:
        print("BLOCK serve には --toy（検査用の合成モデル）が必要。実重みの読込は未実装。", file=sys.stderr)
        return 2
    if args.backend != "reference":
        print("BLOCK --backend reference を明示する（黙って既定の計算を選ばない）。", file=sys.stderr)
        return 2
    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        print(f"BLOCK {args.host} は loopback 以外。外部待受けは --allow-remote の明示が必要。", file=sys.stderr)
        return 2
    from vtrino_engine.serve import run_toy_server

    return run_toy_server(host=args.host, port=args.port, max_queue=args.max_queue, request_timeout=args.request_timeout,
                          history_pool=args.history_pool)

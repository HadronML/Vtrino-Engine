"""専用engineのCPU検査用CLI。未実装コマンドを成功として返さない。"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """checkへ引数をそのまま渡す。serve等は後段で追加する。"""
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="vtrino", description="Vtrino-V1-Flash専用engine（開発中・CPU検査のみ）")
    parser.add_argument("command", choices=["check"], help="設定・理論容量を検査する")
    if arguments and arguments[0] == "check":
        from vtrino_engine.check import main as check_main
        return check_main(arguments[1:])
    parser.parse_args(arguments)
    return 0

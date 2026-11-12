"""device 汎用の torch backend（GPU backend 第1版）の部品。

現段階で公開しているのは device 指定の解析（`device`）・経路選択（`hybrid`）・CPU 経路の接続（`cpu_route`）だけ。
`TorchDeviceBackend`（device 上の全 forward）は未実装のため公開しない（存在しない型を import 可能に見せない）。
"""

from __future__ import annotations

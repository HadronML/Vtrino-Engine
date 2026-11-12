"""転送時間の式（部品B）。CPU・純粋関数。実際の H2D は runner 側が行い、ここは見積もりの式だけを持つ。"""

from __future__ import annotations

from vtrino_engine.errors import BlockError


def transfer_seconds(*, experts: int, bytes_per_expert: int, bandwidth_gbps: float) -> float:
    """差分 expert 数の転送時間（秒）= 件数 × 1 expert の bytes ÷（帯域 GB/s × 1e9）。

    帯域は実効値（PCIe の理論値ではなく、ピン留め・同期を含む見積もり）を渡す。
    件数・bytes は非負、帯域は正が必要で、外れたら BLOCK する（黙って 0 や無限大にしない）。
    """
    if experts < 0 or bytes_per_expert <= 0:
        raise BlockError("BLOCK transfer count must be ≥ 0; bytes per expert must be positive")
    if bandwidth_gbps <= 0:
        raise BlockError("BLOCK transfer bandwidth must be a positive value")
    return experts * bytes_per_expert / (bandwidth_gbps * 1e9)

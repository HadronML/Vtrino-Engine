"""Built-in zero-dependency Web UI served at `GET /` by `vtrino serve` and `vtrino run`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_ASSET = Path(__file__).parent / "assets" / "index.html"


@lru_cache(maxsize=1)
def webui_html_bytes() -> bytes:
    """Load the bundled single-file Web UI HTML as UTF-8 bytes."""
    return _ASSET.read_bytes()


__all__ = ["webui_html_bytes"]

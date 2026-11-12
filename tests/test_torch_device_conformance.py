"""CPU 不変の証拠: ReferenceBackend を device 引数付きに変えても、conformance の期待値（JSON・SHA）は変わらない。

基準 SHA は、device 化の変更前（commit 53b91e9 の ops.py・state.py）で `conformance.document()` を
JSON（sort_keys・区切り文字を固定）にしたもの。値を変えたら、CPU 参照の数値が変わったことを意味する。
"""

from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference import conformance

# 変更前（53b91e9）で採取した conformance.document() の JSON（sort_keys、区切り , :）の SHA-256。
BASELINE_SHA256 = "6a8a1351396f7b5ad34e1725dab97fde5c279c4c28a33e172e6a62d2b129a296"
BASELINE_BYTES = 18732


def test_conformance_document_is_bit_identical_to_the_pre_device_baseline() -> None:
    """device 引数化の後も、CPU 参照の fixture（期待値の全 bytes）は変更前と一致する（同じ JSON の SHA）。"""
    text = json.dumps(conformance.document(), sort_keys=True, separators=(",", ":"))
    assert len(text.encode("utf-8")) == BASELINE_BYTES
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == BASELINE_SHA256

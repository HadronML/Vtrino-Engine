"""K7の疎BF16 histogramを再検証して層別K scaleを配布する。"""
from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import Any

import numpy as np

from vtrino_engine.dist.contract import positive, text
from vtrino_engine.dist.io import json_bytes
from vtrino_engine.errors import BlockError

CALIBRATION_CANONICAL = "34ad7602bcec43c3ce9531a2bdfc14d7b91f14a9c9b540a11882ef897227822c"


def canonical_sha(data: dict[str, Any]) -> str:
    """学習側artifacts_io.json_bytesと同じcanonical表現へ束縛する。"""
    return hashlib.sha256(json_bytes(data)).hexdigest()


def validate_calibration(artifact: dict[str, Any], config: dict[str, Any], *, production: bool) -> dict[str, Any]:
    """全bin・分母・冗長統計・scale・校正世代を独立再計算する。"""
    required = {"schema", "model_identity", "input_sha256", "expected_rows", "kv_heads", "head_dim", "population", "rule", "layers", "sha256"}
    if (set(artifact) != required or artifact["schema"] != "vtrino.train.k-calibration.v1"
            or artifact["population"] != "student-post-rope-BF16-main-K;no-indexer;no-replay"
            or artifact["rule"] != "amax/448-FP32;all-zero=1"):
        raise BlockError("invalid K-calibration schema or target population")
    if production and canonical_sha(artifact) != CALIBRATION_CANONICAL:
        raise BlockError("fixed K-calibration canonical SHA mismatch (distinct from byte SHA and body SHA)")
    body = {k:v for k,v in artifact.items() if k != "sha256"}
    if canonical_sha(body) != artifact["sha256"]:
        raise BlockError("K-calibration body SHA mismatch")
    identity = artifact["model_identity"]
    if not isinstance(identity, dict) or set(identity) != {"checkpoint", "p2t", "weight"}:
        raise BlockError("invalid K-calibration model identity")
    if any(not isinstance(v, str) or re.fullmatch("[0-9a-f]{64}", v) is None for v in [*identity.values(), artifact["input_sha256"]]):
        raise BlockError("invalid K-calibration identity SHA")
    t = text(config)
    rows = positive(artifact, "expected_rows")
    if rows > 65536 or artifact["kv_heads"] != positive(t, "num_key_value_heads") or artifact["head_dim"] != positive(t, "head_dim"):
        raise BlockError("K-calibration row count or head geometry mismatch")
    expected_layers = [i for i, k in enumerate(t["layer_types"]) if k == "full_attention"]
    layers = artifact["layers"]
    if not isinstance(layers, list) or len(layers) != len(expected_layers):
        raise BlockError("K-calibration requires coverage of all QSA layers")
    denominator = rows * artifact["kv_heads"] * artifact["head_dim"]
    scales: list[list[int | float]] = []
    for layer, row in zip(expected_layers, layers, strict=True):
        if (not isinstance(row, dict) or set(row) != {"layer", "rows", "statistics", "k_scale"}
                or type(row["layer"]) is not int or row["layer"] != layer or row["rows"] != rows):
            raise BlockError("K-calibration layer or denominator mismatch")
        stats = row["statistics"]
        if not isinstance(stats, dict) or set(stats) != {"count", "amax", "p999", "p9999", "histogram"}:
            raise BlockError("invalid K-calibration statistics")
        histogram = stats["histogram"]
        if not isinstance(histogram, list) or not 0 < len(histogram) <= 32640:
            raise BlockError("K-calibration histogram limit exceeded or missing")
        previous, count = -1, 0
        values: list[tuple[float, int]] = []
        for entry in histogram:
            if (not isinstance(entry, list) or len(entry) != 2 or any(type(v) is not int for v in entry)
                    or not previous < entry[0] < 32640 or not 0 < entry[1] <= denominator):
                raise BlockError("invalid K-calibration bin order or values")
            previous = entry[0]
            count += entry[1]
            values.append((struct.unpack("<f", struct.pack("<I", entry[0]<<16))[0], entry[1]))
        if count != denominator or type(stats["count"]) is not int or stats["count"] != denominator:
            raise BlockError("K-calibration histogram denominator mismatch")
        for key, numerator, divisor in (("amax", 1, 1), ("p999", 999, 1000), ("p9999", 9999, 10000)):
            target = (count*numerator + divisor-1)//divisor
            cumulative = 0
            for value, n in values:
                cumulative += n
                if cumulative >= target:
                    if type(stats[key]) not in (int, float) or stats[key] != value:
                        raise BlockError("K-calibration redundant statistics mismatch")
                    break
        amax = values[-1][0]
        scale = 1.0 if amax == 0 else float(np.float32(amax / 448.0))
        if not math.isfinite(scale) or scale <= 0 or type(row["k_scale"]) is not float or row["k_scale"] != scale:
            raise BlockError("K-calibration scale does not match the FP32 rule")
        scales.append([layer, scale])
    return {"mode": "k_fp8_postdot_v_nvfp4", "calibration_sha256": artifact["sha256"],
            "artifact_canonical_sha256": canonical_sha(artifact), "scales": scales}

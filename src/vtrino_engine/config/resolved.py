"""実効policy・長さ・予備を共通化する。deviceの実装資格や実測peakは表さない。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy, parse_layer_thresholds

if TYPE_CHECKING:
    from vtrino_engine.config import VtrinoSettings

POLICY_KEYS = frozenset({"threshold", "token_cap", "layer_cap", "prefill_cap", "selection"})
OPTIONAL_POLICY_KEYS = frozenset({"layer_thresholds"})


def policy_from_document(value: Any) -> DynamicPolicy:
    """完全なpolicy文書だけを読む。欠落・未知項目を既定で補わない。"""
    if not isinstance(value, dict) or not (POLICY_KEYS <= set(value) <= (POLICY_KEYS | OPTIONAL_POLICY_KEYS)):
        raise BlockError("BLOCK routing policy schema mismatch")
    doc = dict(value)
    if "layer_thresholds" in doc:
        doc["layer_thresholds"] = parse_layer_thresholds(doc["layer_thresholds"])
    else:
        # 旧 5 項目 policy 文書は一律閾値として扱い、新既定の層別閾値へ黙って変換しない
        doc["layer_thresholds"] = None
    return DynamicPolicy(**doc)


def distribution_policy(manifest: dict[str, Any], *, allow_legacy: bool) -> DynamicPolicy:
    """旧配布は明示許可だけで読む。旧既定へ戻したことを実効planにも保持する。"""
    if "routing_policy" not in manifest:
        if not allow_legacy:
            raise BlockError("BLOCK legacy distribution has no routing policy; explicit allow_legacy_policy is required")
        return DynamicPolicy(threshold=.005, token_cap=16, layer_thresholds=None)
    policy = policy_from_document(manifest["routing_policy"])
    if policy != DynamicPolicy() and not allow_legacy:
        raise BlockError("BLOCK legacy routing policy requires explicit allow_legacy_policy")
    return policy


@dataclass(frozen=True)
class ResolvedExecutionPlan:
    """同じ値をEngine・容量・receiptへ渡す不変の解決結果。block=0は投機off。"""

    policy: DynamicPolicy = field(default_factory=DynamicPolicy)
    budget: int = 5500
    speculative_block: int = 4  # 暫定の既定（親の判断 4。最終は 2026-11-17 の事前登録判定）
    max_total_tokens: int = 262144
    max_output_tokens: int = 65536
    prefill_chunk_tokens: int = 2560
    d1_identity: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """曖昧な型や長さ・block・予算を拒否する。B2はschemaだけで実利用は別gate。"""
        if not isinstance(self.policy, DynamicPolicy):
            raise BlockError("BLOCK resolved policy must be DynamicPolicy")
        for name in ("budget", "max_total_tokens", "max_output_tokens", "prefill_chunk_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise BlockError(f"BLOCK resolved {name} must be a positive integer")
        if not 480 <= self.budget <= 24576 or self.max_output_tokens > self.max_total_tokens:
            raise BlockError("BLOCK resolved budget/length mismatch")
        if type(self.speculative_block) is not int or self.speculative_block not in (0, 1, 2, 4, 8):
            raise BlockError("BLOCK resolved speculative block schema")
        if self.speculative_block == 1:
            object.__setattr__(self, "speculative_block", 0)  # 公開の1=offを一意に正規化する

    @property
    def reserve_slots(self) -> int:
        """offでもdecodeの検証1が使う予備を確保する。"""
        return (self.policy.token_cap + 48) * max(1, self.speculative_block)

    @classmethod
    def from_settings(cls, settings: VtrinoSettings) -> ResolvedExecutionPlan:
        """検査済みsettingsから同じ実効値を取り出す。"""
        return cls(policy=settings.dynamic_policy, budget=settings.p2t_budget_slots,
                   speculative_block=settings.speculative_block, max_total_tokens=settings.max_total_tokens,
                   max_output_tokens=settings.max_output_tokens, prefill_chunk_tokens=settings.prefill_chunk_tokens)

    def document(self) -> dict[str, Any]:
        """観測用schema。実測値や実機資格を捏造しない。

        既定 block 4 は暫定（判断 4）。値が既定の時は provisional を出し、最終の判定（2026-11-17 の事前登録）まで仮と分かるようにする。
        """
        return {"schema_version": 1, "policy": asdict(self.policy), "budget": self.budget,
                "block": max(1, self.speculative_block), "speculative": self.speculative_block > 0,
                "reserve_slots": self.reserve_slots, "d1_identity": dict(self.d1_identity),
                "max_total_tokens": self.max_total_tokens, "max_output_tokens": self.max_output_tokens,
                "prefill_chunk_tokens": self.prefill_chunk_tokens,
                **({"provisional": {"speculative_block": 4, "reason": "The default speculative block 4 is provisional (final decision by the pre-registered check on 2026-11-17: compare B8 and B4 by the teacher KL of the DFlash2 state)"}}
                   if self.speculative_block == 4 else {})}

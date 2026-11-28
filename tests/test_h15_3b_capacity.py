"""E-H15-3b 段c: 会話 boundary 1 個分の容量式（設計 §5.2）と、旧式（2 個分・KV 5.11 GiB）の廃止の検査。"""

from __future__ import annotations

from vtrino_engine.config.memory import target_geometry

GiB = 2**30


def test_boundary_1_piece_terms_match_design_section_5_2() -> None:
    """実寸法の 1 印の各項が設計 §5.2 の値と一致する（G=115,458,048、P=184,320、I=9,216、T=52,428,800、M=393,216）。"""
    g = target_geometry()
    assert g.gdn_state_bytes_per_request() == 115_458_048
    small = g.conversation_boundary_gpu_bytes(speculative=False, window=2048)
    assert small == 115_458_048 + 184_320 + 9_216  # B1（投機 off、T なし）
    assert g.conversation_boundary_gpu_bytes(speculative=True, window=2048) == small + 52_428_800  # B4/B8
    assert g.conversation_boundary_cpu_bytes() == 393_216 + 2_097_152  # M＋A


def test_boundary_is_one_piece_not_two_lifetimes_of_live_kv() -> None:
    """旧式（2 × 全 KV の token 数 × (KV＋indexer)）は、実寸法で 5.109375 GiB。新式は KV を含まない（1 印の小状態のみ）。"""
    g = target_geometry()
    old = 2 * 262_144 * (g.kv_bytes_per_token(kv_mode="k_fp8_v_nvfp4") + g.indexer_bytes_per_token())
    assert old == 5_486_149_632  # 旧式（設計 §5.2 の old_conversation）
    new = g.conversation_boundary_gpu_bytes(speculative=True, window=2048) + g.conversation_boundary_cpu_bytes()
    assert new < old / 10  # 新式は KV の全長を含まないので桁が違う

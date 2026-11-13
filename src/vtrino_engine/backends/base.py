"""Vtrino 専用 backend の型付き契約（共通側は tensor を直接触らない）。

記号: N=token 数, H=hidden, C=HC stream（4）, E=logical expert, D=head_dim。
数値 policy v1（全 backend 共通の合格基準の土台）:
- 入出力・格納は BF16（A16）。積和は FP32、格納時に RNE で BF16 へ丸める。
- activation の FP8/INT8 化は禁止。重みは元の E4M3(block128) / E2M1(group16) を
  厳密に復元して使う。
- 決定的 top-k: 同点は ID 昇順。softmax/sigmoid は FP32。
- 参照 backend は FP64 を使わない（数学照合は別経路）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from vtrino_engine.backends.handles import StateHandle, TensorHandle


@dataclass(frozen=True)
class Geometry:
    """公開 config の寸法。既定値は実 Vtrino-V1-Flash 寸法。toy() だけが縮小する。

    層番号は 0 始まり。GDN/QSA の配置は layer % 4 == 3 が QSA（上流 layer_types と同じ）。
    """

    layers: int = 48
    hidden: int = 2560
    streams: int = 4
    lowrank: int = 320
    experts: int = 512
    top_k: int = 10
    intermediate: int = 640
    shared_intermediate: int = 640
    vocab: int = 248320
    key_heads: int = 16
    value_heads: int = 48
    key_dim: int = 128
    value_dim: int = 128
    query_heads: int = 24
    kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    index_heads: int = 4
    index_dim: int = 128
    block_budget: int = 512
    ple_layers: tuple[int, ...] = (1,)
    ple_dim: int = 2560
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_base: int = 20000000
    vocab_divisor: int = 128
    ngram_seed: int = 1234
    eos: int = 248044
    conv_width: int = 4
    ple_conv: int = 4
    eps: float = 1e-6
    theta: float = 10000000.0
    max_tokens: int = 262144

    def __post_init__(self) -> None:
        """不正寸法・未対応構造を縮めず拒否する。"""
        ints = (self.layers, self.hidden, self.streams, self.lowrank, self.experts, self.top_k, self.intermediate,
                self.shared_intermediate, self.vocab, self.key_heads, self.value_heads, self.key_dim,
                self.value_dim, self.query_heads, self.kv_heads, self.head_dim, self.rotary_dim,
                self.index_heads, self.index_dim, self.block_budget, self.ple_dim, self.ngram_size,
                self.heads_per_ngram, self.ngram_base, self.vocab_divisor, self.max_tokens, self.conv_width,
                self.ple_conv)
        if any(type(x) is not int or x < 1 for x in ints):
            raise ValueError("dimensions must be positive integers")
        if (self.layers % 4 or self.top_k != 10 or self.experts < self.top_k or self.hidden % 16
                or self.intermediate % 16 or self.head_dim % 16 or self.value_heads % self.key_heads
                or self.query_heads % self.kv_heads or self.streams != 4 or self.conv_width != 4
                or self.ple_conv != 4 or self.ngram_size < 2 or self.rotary_dim % 2
                or self.rotary_dim > min(self.index_dim, self.head_dim) or self.block_budget > 512
                or not 0 <= self.eos < self.vocab or self.ple_dim % ((self.ngram_size - 1) * self.heads_per_ngram)):
            raise ValueError("Vtrino geometry contract mismatch")
        if any(not 0 <= i < self.layers for i in self.ple_layers) or len(set(self.ple_layers)) != len(self.ple_layers):
            raise ValueError("invalid PLE layer specification")
        if self.eps <= 0 or self.theta <= 0:
            raise ValueError("epsilon/theta must be positive finite values")

    def is_qsa(self, layer: int) -> bool:
        """0 始まり層が全体注意（QSA）なら真。それ以外は GDN。"""
        if not 0 <= layer < self.layers:
            raise ValueError("layer number out of range")
        return layer % 4 == 3

    @classmethod
    def toy(cls) -> Geometry:
        """4 層・幅 16 の合成検証構成。top-10・HC4・GDN/QSA 配置・PLE 位置は縮めない。"""
        return cls(layers=4, hidden=16, lowrank=8, experts=12, intermediate=16, shared_intermediate=16,
                   vocab=32, key_heads=1, value_heads=2, key_dim=8, value_dim=8, query_heads=2, kv_heads=1,
                   head_dim=16, rotary_dim=4, index_heads=2, index_dim=8, block_budget=2, ple_dim=16,
                   heads_per_ngram=1, ngram_base=13, vocab_divisor=8, eos=31, max_tokens=4096)


def geometry_from_hf(config: Mapping[str, Any]) -> Geometry:
    """配布 config.json（qwen4_exp）から Geometry を作る。実行器が対応しない構造は丸めず BLOCK する。

    構造の検査は配布の契約（`dist.contract.text`）を使い回し、加えて実行器の前提（QSA は 4 層ごと・HC 4 stream・
    indexer の圧縮 4・PLE 1 層）を確かめる。ngram_seed は config に無い定数（Geometry の既定）を使う。
    """
    from vtrino_engine.dist.contract import text
    from vtrino_engine.errors import BlockError

    t = text(dict(config))
    layers = int(t["num_hidden_layers"])
    full = [i for i, kind in enumerate(t["layer_types"]) if kind == "full_attention"]
    if full != [i for i in range(layers) if i % 4 == 3] or t.get("full_attention_interval", 4) != 4:
        raise BlockError("BLOCK full attention (QSA) is supported only every 4 layers (layer % 4 == 3)")
    if t.get("hc_count") != 4 or t.get("indexer_compress_ratio", 4) != 4:
        raise BlockError("BLOCK only HC 4 streams and indexer compression 4 are supported")
    budget, ratio = int(t.get("indexer_budget", 2048)), int(t.get("indexer_compress_ratio", 4))
    if budget % ratio:
        raise BlockError("BLOCK indexer_budget is not divisible by the compression ratio")
    rope = t.get("rope_parameters") or {}
    factor = float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)))
    head_dim = int(t["head_dim"])
    rotary = head_dim * factor
    if rotary != int(rotary):
        raise BlockError("BLOCK partial_rotary_factor does not give an integer with head_dim")
    return Geometry(
        layers=layers, hidden=int(t["hidden_size"]), lowrank=int(t["hc_lowrank"]), experts=int(t["num_experts"]),
        top_k=int(t["num_experts_per_tok"]), intermediate=int(t["moe_intermediate_size"]),
        shared_intermediate=int(t["shared_expert_intermediate_size"]), vocab=int(t["vocab_size"]),
        key_heads=int(t["linear_num_key_heads"]), value_heads=int(t["linear_num_value_heads"]),
        key_dim=int(t["linear_key_head_dim"]), value_dim=int(t["linear_value_head_dim"]),
        query_heads=int(t["num_attention_heads"]), kv_heads=int(t["num_key_value_heads"]), head_dim=head_dim,
        rotary_dim=int(rotary), index_heads=int(t["indexer_n_heads"]), index_dim=int(t["indexer_head_dim"]),
        block_budget=budget // ratio, ple_layers=tuple(int(i) - 1 for i in t["ple_layer_ids"]),
        ple_dim=int(t["ple_embed_dim"]), ngram_size=int(t["ngram_size"]), heads_per_ngram=int(t["heads_per_ngram"]),
        ngram_base=int(t["ngram_vocab_size_base"]), vocab_divisor=int(t["make_ngram_vocab_size_divisible_by"]),
        eos=int(t["eos_token_id"]), conv_width=int(t["linear_conv_kernel_dim"]), ple_conv=int(t["ple_conv_kernel_size"]),
        eps=float(t["rms_norm_eps"]), theta=float(rope.get("rope_theta", t.get("rope_theta", 10000000.0))),
        max_tokens=int(t["max_position_embeddings"]))


def hf_config(g: Geometry, *, split_ngram_parts: int = 1) -> dict[str, Any]:
    """Geometry → 配布 config.json 全体（`model_type: qwen4_exp` と text_config）。toy 配布の作成・往復検査用。"""
    return {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForCausalLM"], "tie_word_embeddings": False,
            "text_config": hf_text_config(g, split_ngram_parts=split_ngram_parts)}


def hf_text_config(g: Geometry, *, split_ngram_parts: int = 1) -> dict[str, Any]:
    """Geometry → 配布 config の text_config（toy 配布の作成・往復検査用）。geometry_from_hf の逆。"""
    return {
        "model_type": "qwen4_exp_text", "num_hidden_layers": g.layers,
        "layer_types": ["full_attention" if g.is_qsa(i) else "linear_attention" for i in range(g.layers)],
        "full_attention_interval": 4, "hidden_size": g.hidden, "hc_count": g.streams, "hc_lowrank": g.lowrank,
        "num_experts": g.experts, "num_experts_per_tok": g.top_k, "moe_intermediate_size": g.intermediate,
        "shared_expert_intermediate_size": g.shared_intermediate, "vocab_size": g.vocab,
        "linear_num_key_heads": g.key_heads, "linear_num_value_heads": g.value_heads,
        "linear_key_head_dim": g.key_dim, "linear_value_head_dim": g.value_dim, "linear_conv_kernel_dim": g.conv_width,
        "num_attention_heads": g.query_heads, "num_key_value_heads": g.kv_heads, "head_dim": g.head_dim,
        "rope_parameters": {"partial_rotary_factor": g.rotary_dim / g.head_dim, "rope_theta": g.theta},
        "indexer_n_heads": g.index_heads, "indexer_head_dim": g.index_dim, "indexer_kv_heads": 1,
        "indexer_budget": g.block_budget * 4, "indexer_compress_ratio": 4,
        "ple_layer_ids": [i + 1 for i in g.ple_layers], "ple_embed_dim": g.ple_dim, "ngram_size": g.ngram_size,
        "heads_per_ngram": g.heads_per_ngram, "ngram_vocab_size_base": g.ngram_base,
        "make_ngram_vocab_size_divisible_by": g.vocab_divisor, "split_ngram_parts": split_ngram_parts,
        "ple_conv_kernel_size": g.ple_conv, "eos_token_id": g.eos, "rms_norm_eps": g.eps,
        "max_position_embeddings": g.max_tokens, "attention_bias": False, "output_gate_type": "sigmoid",
        "mlp_only_layers": [], "decoder_sparse_step": 1, "tie_word_embeddings": False,
    }


@dataclass(frozen=True)
class Capabilities:
    """backend の能力と数値 policy。性能・実機資格ではない。"""

    device: str
    formats: tuple[str, ...]
    compute: str
    max_tokens: int


@dataclass(frozen=True)
class Route:
    """許可集合内 top-10 の logical expert ID int64[N,10] と正規化 FP32[N,10]。"""

    ids: TensorHandle
    weights: TensorHandle


@dataclass(frozen=True)
class Sampling:
    """配布の既定: Qwen 推奨の思考あり（temp1.0/top_p0.95/top_k20/min_p0/presence 0）。既定を自動変更しない。

    presence 0 は 2026-11-13 のユーザー決定（最終重み step155 の S6/S7: loop は presence 0・1.5 とも 1/98）。
    2026-11-11 の presence 1.5（identity step20 の S7 に基づく）を戻した。
    """

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence: float = 0.0
    frequency: float = 0.0
    repetition: float = 1.0


@runtime_checkable
class Backend(Protocol):
    """共通 forward が呼ぶ全操作。handle は backend 所有の不透明値。

    各操作の shape・dtype・丸めは docstring に書く。CPU 参照（reference）の実装が正本で、
    他 backend は tests/fixtures/backend の基準に一致させる。
    """

    def capabilities(self) -> Capabilities:
        """能力と数値 policy。未対応形式への黙った fallback は禁止。"""
        ...

    def materialize(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> TensorHandle:
        """検査済み範囲の生 bytes を元 dtype/shape の handle にする。BF16/F32/U8/I64 のみ。"""
        ...

    def embedding(self, tokens: tuple[int, ...], weight: TensorHandle) -> TensorHandle:
        """token ID[N] と BF16[V,H] → BF16[N,H]。範囲外 ID は拒否。"""
        ...

    def linear(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> TensorHandle:
        """BF16[N,I] × weights[name]（BF16[O,I]、または E4M3[O,I] と weights[name+'.scale'] BF16[ceil(O/128),ceil(I/128)]）→BF16[N,O]。

        FP8 は 128×128 block scale を厳密 BF16 に復元してから FP32 積和する（A16）。
        """
        ...

    def hc_expand(self, x: TensorHandle, cfg: Geometry) -> TensorHandle:
        """BF16[N,H] → BF16[N,C*H]（stream 主順で同値を C 回）。"""
        ...

    def hc_mix(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
               *, final: bool = False) -> tuple[TensorHandle, TensorHandle | None]:
        """BF16[N,C*H] → (block BF16[N,H], injection logits BF16[N,C])。final は logits を返さない。

        weights: prefix+norm/down/up（final 以外は inject も）。
        """
        ...

    def hc_combine(self, stream: TensorHandle, sub: TensorHandle, injection: TensorHandle | None,
                   cfg: Geometry) -> TensorHandle:
        """stream[N,C*H] + sub[N,H] ⊗ injection[N,C] → BF16。injection は hc_mix が返す 2·sigmoid(logit/C)。None は係数 1。"""
        ...

    def hc_mean(self, stream: TensorHandle, cfg: Geometry) -> TensorHandle:
        """stream[N,C*H] の C 本の平均 → BF16[N,H]。投機的デコードの hidden 取出し口（読取りのみ）。"""
        ...

    def add(self, x: TensorHandle, y: TensorHandle) -> TensorHandle:
        """同 shape の BF16 和を FP32 で計算し BF16 で返す。"""
        ...

    def rows(self, x: TensorHandle, indices: tuple[int, ...]) -> TensorHandle:
        """指定行だけを取り出す（logits の最後の位置など）。範囲外は拒否。"""
        ...

    def gdn(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
            cfg: Geometry) -> TensorHandle:
        """GDN 層。BF16[N,H]→BF16[N,H]。conv4（context3）、L2、gate/beta、FP32 再帰 S、RMS・sigmoid(z) を行う。"""
        ...

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[TensorHandle, TensorHandle, TensorHandle, TensorHandle]:
        """QSA の Q/K/V/gate。返却は (q[N,QH,D], k[N,KVH,D], v[N,KVH,D], gate[N,QH,D])。q/k は Gemma RMS→NeoX partial RoPE。"""
        ...

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> TensorHandle:
        """indexer。int32[N, 4·budget+4] の packed ID（request 相対 token）と末尾 count。

        圧縮 key（raw 4 個の BF16 平均→norm→RoPE）だけ保持し、未完 tail は最大 3 個。
        score は head ごとの ReLU(未 scale dot) の FP32 和。score 降順・同点 group ID 昇順の top-k。
        未使用は -1。因果の範囲外は含めない。
        """
        ...

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                      layer: int, positions: tuple[int, ...], cfg: Geometry) -> TensorHandle:
        """選択 ID の KV だけを復元して attention。BF16[N,QH*D]。全長 mask や非選択 KV の復元は禁止。

        positions は各 query の絶対 token 位置。選択 ID が位置より後なら拒否する（因果性）。
        QK/√D と softmax は FP32、確率と出力 u は BF16、sigmoid(gate) 積の後 BF16。
        """
        ...

    def describe(self, value: TensorHandle) -> tuple[str, tuple[int, ...]]:
        """(dtype 名, shape) だけを返す metadata 操作。重みの名前・shape 検査に使う。"""
        ...

    def ple(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle],
            state: StateHandle, layer: int, cfg: Geometry) -> TensorHandle:
        """PLE 残差加算。BF16[N,C*H]→BF16[N,C*H]。N-gram 行は FP8 から必要行だけ復元する。

        conv の因果窓は ngram_size 倍の dilation（span 9）。token 履歴 2 個と conv context 9 行を state に持つ。
        """
        ...

    def observe(self, logits: TensorHandle) -> tuple[tuple[float, ...], ...]:
        """mask 前 logits[N,E] → token ごとの FP64 mass[E]。全 E の上位 10 だけの softmax（同点 ID 昇順）。"""
        ...

    def route(self, logits: TensorHandle, allowed: tuple[int, ...]) -> Route:
        """許可集合内のみで上位 10（同点 ID 昇順）→その 10 個の softmax（FP32）。K<10 は拒否。"""
        ...

    def routed_moe(self, x: TensorHandle, route: Route, experts: Mapping[int, Mapping[str, TensorHandle]],
                   expert_map: Mapping[int, int]) -> TensorHandle:
        """logical ID→slot 写像を全件検査し、NVFP4 W4A16（E2M1×E4M3×global→BF16）で計算。

        gate/up/down ごとの FP32 行列積は BF16 境界、重み付き和は logical ID 昇順の FP32、出力 BF16[N,H]。
        """
        ...

    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> TensorHandle:
        """shared SwiGLU（BF16/FP8 A16）と sigmoid(shared_gate) 倍。BF16[N,H]。"""
        ...

    def kv_append(self, state: StateHandle, layer: int, k: TensorHandle, v: TensorHandle, *, k_scale: float) -> None:
        """K を E4M3（clamp(K/scale,±448)、RNE）、V を E2M1 group16 と token/head global で格納し末尾へ append。"""
        ...

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[TensorHandle, TensorHandle]:
        """選択 token の K（code×scale）と V（E2M1×block×global）を BF16 で復元。"""
        ...

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """有効長を length まで縮める。伸長・負数は拒否。"""
        ...

    def new_state(self, cfg: Geometry, identity: str) -> StateHandle:
        """model/数値 policy identity に束縛した空の単一 sequence 状態。"""
        ...

    def snapshot(self, state: StateHandle) -> StateHandle:
        """不変 checkpoint。owner と identity を保持する。"""
        ...

    def restore(self, state: StateHandle, checkpoint: StateHandle) -> None:
        """同じ owner・identity・geometry の checkpoint だけを復元。"""
        ...

    def state_bytes(self, state: StateHandle) -> int:
        """状態に保持する tensor payload の byte 数（allocator・RSS は別計測）。"""
        ...

    def sample(self, logits: TensorHandle, policy: Sampling, history: tuple[int, ...], *, uniform: float) -> int:
        """repetition→presence/frequency→temperature→top-k→min-p→top-p→抽選。uniform は [0,1) の外部乱数。"""
        ...

    def synchronize(self) -> None:
        """全計算の完了を待つ。失敗は例外として伝播する。"""
        ...

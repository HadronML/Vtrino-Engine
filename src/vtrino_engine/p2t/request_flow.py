"""1 request の routing 観測の流れ（vLLM 非依存の状態機械・CPU）。

流れ: request 受付 → 会話 prefix で過去 turn を引く（`TurnStore.lookup`）→ P1s で prefill pool を決める（prompt 全体）
→ prefill（cache に無い token だけ forward。mask 前の mass を観測）→ 観測 mass で PromptRouter-D1 の decode pool
→ decode（mask 前の mass を観測）→ COMPLETE の後にだけ記録を登録（`complete`）。

規則（決定 2026-11-10「複数 turn の prefill」）:
- この request で cache に無い token は、この turn の P1s pool（prompt 全体の予測）で prefill する。
- decode は D1 pool（この request の prefill 観測だけから決める。D1 は過去 turn を入力に使わない）。
- 過去 turn の記録が欠ければ BLOCK せず has=False（`TurnStore` が件数化してログに出す）。

観測の定義は `routing_observe.accumulate_top10`（正本と同じ top-10 softmax）。一致記録の累積で cache 済み
部分を補い、絶対位置が記録の prefix 長未満の再計算 token は加算しない。decode 履歴・EMA は別管理する。
記録が無く cache 部分を補えなければ、件数化・警告し得られた部分だけで D1 を決める（D1 は履歴を使わないため、欠落は decode の入力に影響しない）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EFFORTS, EXPERTS, LAYERS, MIN_K, HistoryTurn, P2TParams, causal_history, decode_pool_d1, prefill_pool
from vtrino_engine.p2t.routing_observe import accumulate_top10, accumulate_top10_rows
from vtrino_engine.p2t.turn_store import LookupResult, TurnRecord, TurnStore, token_array


@dataclass(frozen=True)
class BoundaryObservation:
    """会話の境界（position token 目まで）で保存する prefill の観測（E-H16b）。

    mass は境界までの prefill の観測（mask 前の top-10 mass、FP64、48×512）。observed は境界までに観測した token 数。
    KV の再利用（prompt-prefix）で同じ位置から始める request は、この値から観測を始める（記録の照合に頼らない）。
    """

    position: int
    mass: np.ndarray
    observed: int


class RequestFlow:
    """1 request の観測寿命。prefill→decode の順にだけ進み、COMPLETE の時だけ記録を登録する。"""

    def __init__(
        self,
        request_id: str,
        store: TurnStore,
        params: P2TParams,
        *,
        prompt: object,
        effort: str,
        cached_tokens: int,
        expects_past: bool,
        budget: int,
        boundary: BoundaryObservation | None = None,
    ) -> None:
        """入力を検査し、P1s の prefill pool と過去 turn の照合を行う。

        cached_tokens は prefix cache で再利用する先頭 token 数（0 以上、prompt 長未満）。
        expects_past は会話に過去 turn があるはずのときだけ真（欠落の件数化に使う）。
        boundary を与えたら、その観測（位置は cached_tokens と一致）から始め、記録の照合による累積は使わない。
        """
        if not request_id or not isinstance(request_id, str):
            raise BlockError("BLOCK request_id must be a non-empty string")
        if effort not in EFFORTS:
            raise BlockError(f"BLOCK unknown effort: {effort!r}")
        if type(budget) is not int or not LAYERS * MIN_K <= budget <= LAYERS * EXPERTS:
            raise BlockError("BLOCK budget out of range: must be at least layers×K and at most all experts")
        if type(cached_tokens) is not int:
            raise BlockError("BLOCK cached_tokens must be an integer")
        tokens = token_array(prompt)
        if not 0 <= cached_tokens < len(tokens):
            raise BlockError("BLOCK cached_tokens must be ≥ 0 and less than the prompt length (at least 1 token must be forwarded)")
        if boundary is not None and (not isinstance(boundary, BoundaryObservation) or type(boundary.position) is not int
                                     or boundary.position != cached_tokens or type(boundary.observed) is not int
                                     or not 0 <= boundary.observed <= boundary.position
                                     or not isinstance(boundary.mass, np.ndarray) or boundary.mass.shape != (LAYERS, EXPERTS)
                                     or boundary.mass.dtype != np.float64 or not np.all(np.isfinite(boundary.mass))):
            raise BlockError("BLOCK boundary observation must be saved at the reused position (schema, shape, finite)")
        self.request_id = request_id
        self.effort = effort
        self.budget = budget
        self.prompt = tokens
        self.params = params
        self._store = store
        self._new_tokens = len(tokens) - cached_tokens
        self._cached_tokens = cached_tokens

        self.prefill_mass = np.zeros((LAYERS, EXPERTS), np.float64)
        self.lookup: LookupResult = store.lookup(tokens, expects_past=expects_past)
        self.has: bool = self.lookup.found
        if self.has:
            self.history, _ = causal_history(self.lookup.invocation_index, self.lookup.turns)
        else:
            self.history = np.zeros((LAYERS, EXPERTS), np.float64)

        # P1s の入力: 一致する前 turn の記録（prefix）があれば、その末尾より後の区間の token だけ（2 turn 目以降）。
        # 無ければ prompt 全体（1 turn 目・照合できない時）。どちらで作ったかを記録する（決定 2026-11-16）。
        matched = self.lookup.matched_record
        seg_start = 0
        if matched is not None and self.lookup.found:
            n = len(matched.prefix)
            # 区間が空になる（記録の prefix が prompt 全体と同じ。直前の生成が 1 token で forward 済みの生成が無く、同じ prompt を
            # 送り直した時）は、空の区間では P1s を作れないので prompt 全体を入力にする（p1s_source="full" と記録する）。
            if 0 < n < len(tokens) and np.array_equal(tokens[:n], matched.prefix):
                seg_start = n
        self.p1s_source: str = "segment" if seg_start > 0 else "full"
        self.p1s_input_tokens: int = len(tokens) - seg_start
        p1s_tokens = tuple(int(t) for t in tokens[seg_start:])
        self.prefill_pool: np.ndarray = prefill_pool(p1s_tokens, effort, params, budget=budget)
        self._record_prefix_tokens = 0
        observed = 0
        self.observation_source: str = "none"
        if boundary is not None:
            # 会話の境界の保存値から始める（E-H16b）。境界の位置までは保存値、その後は新しい区間の観測。記録の累積は使わない。
            self.prefill_mass[:] = boundary.mass
            observed = boundary.observed
            self.observation_source = "boundary"
        elif matched is not None and (
            # 履歴の鎖の完全性と、累積観測の完全性は独立に扱う。
            # 部分累積を再計算と混ぜると欠落位置が不明なため、prefix 再計算時は得られる分を取り直す。
            matched.cumulative_observed_tokens == matched.cumulative_tokens or cached_tokens >= matched.cumulative_tokens
        ):
            self.prefill_mass[:] = matched.cumulative_mass
            self._record_prefix_tokens = matched.cumulative_tokens
            observed = matched.cumulative_observed_tokens
            self.observation_source = "record"
        self._prefill_observed_tokens = observed + len(tokens) - max(cached_tokens, self._record_prefix_tokens)
        self._observed_at_start = observed
        missing = len(tokens) - self._prefill_observed_tokens
        if missing:
            store.count_incomplete_prefill(request_id, missing)
        self.decode_mass = np.zeros((LAYERS, EXPERTS), np.float64)
        self.decode_pool: np.ndarray | None = None
        self._prefill_seen = 0
        self._decode_fed: list[int] = []
        self._in_forward = False
        self._forward_n = 0
        self._forward_is_decode = False
        self._forward_is_verify = False
        self._forward_observe_start = 0
        self._seen_layers: set[int] = set()
        self._verify_fed: tuple[int, ...] = ()
        self._verify_mass: np.ndarray | None = None
        self._pending_verify: tuple[tuple[int, ...], np.ndarray] | None = None
        self._decode_positions = 0
        self._finished = False
        self.failure: str | None = None

    @property
    def prefill_done(self) -> bool:
        """cache に無い token を全て prefill で観測し終えたか。"""
        return self._prefill_seen == self._new_tokens

    def can_save_boundary(self, position: int) -> bool:
        """position で境界の P2T 観測を保存できるか。既存記録の累積（`_record_prefix_tokens`）が position を超えている場合は
        `prefill_mass` に position 以降の質量が混ざるため保存しない。"""
        return self._record_prefix_tokens <= position

    def boundary_observation(self, position: int) -> BoundaryObservation:
        """prefill が position（絶対位置・新しい区間の境界）まで終わった時点の観測を保存用に取る（E-H16b）。

        観測は prompt 全体の prefill のうち position までの分（`_prefill_observed_tokens` 相当の累積）。
        decode の観測と記録の累積（record）は含めない。position は cached_tokens 以上・prompt 長以下でなければ BLOCK。
        """
        self._check_open()
        if self._in_forward or not 0 < position <= len(self.prompt):
            raise BlockError("BLOCK boundary observation must be taken between forwards inside the prompt")
        covered = self._cached_tokens + self._prefill_seen
        if position != covered:
            raise BlockError(f"BLOCK boundary position {position} is not the end of the forwarded prefill ({covered})")
        return BoundaryObservation(position=position, mass=self.prefill_mass.copy(), observed=self._prefill_observed_before(position))

    def _prefill_observed_before(self, position: int) -> int:
        """position（絶対位置）までに観測した token 数。保存された基点（観測数）＋ position から基点の位置までの差分。

        基点は cached_tokens（境界の保存値の位置）と一致する時だけ正しい（境界の観測は B までの分）。
        """
        return self._observed_at_start + (position - max(self._cached_tokens, self._record_prefix_tokens))

    def pool_for_forward(self) -> np.ndarray:
        """次（または進行中）の forward に使う pool。prefill は P1s、decode は D1。decode の pool は prefill 完了後に決まる。"""
        if not self.prefill_done or self.decode_pool is None:
            return self.prefill_pool
        return self.decode_pool

    def begin_forward(self, n: int, token_ids: tuple[int, ...] | None = None, *, token_positions: tuple[int, ...] | None = None) -> None:
        """1 回の forward を始める。prefill は絶対位置の token_positions、decode は単一 token_ids が必須。

        prefill の位置は cached_tokens から連続・昇順で全 prompt 末尾まで受け付ける。

        失敗時は状態を変えない。
        """
        self._check_open()
        if self._in_forward:
            raise BlockError("BLOCK previous forward has not been closed with end_forward")
        if type(n) is not int or n < 1:
            raise BlockError("BLOCK forward token count must be a positive integer")
        if not self.prefill_done:
            if token_ids is not None:
                raise BlockError("BLOCK decode token specification is not allowed during prefill")
            if n > self._new_tokens - self._prefill_seen:
                raise BlockError("BLOCK prefill exceeds the remaining number of new tokens")
            start = self._cached_tokens + self._prefill_seen
            if (
                type(token_positions) is not tuple
                or len(token_positions) != n
                or any(type(p) is not int for p in token_positions)
                or token_positions != tuple(range(start, start + n))
            ):
                raise BlockError("BLOCK prefill token_positions must be the next consecutive absolute token positions")
            self._forward_observe_start = min(n, max(0, self._record_prefix_tokens - token_positions[0]))
            self._forward_is_decode = False
        else:
            if n != 1 or token_ids is None or len(token_ids) != 1 or token_positions is not None:
                raise BlockError("BLOCK decode must forward one token at a time, with token_ids")
            self._forward_is_decode = True
            self._decode_fed.append(int(token_ids[0]))
        self._in_forward = True
        self._forward_n = n
        self._seen_layers = set()

    def observe_layer(self, layer: int, logits: np.ndarray) -> None:
        """現在の forward の 1 層ぶんの mask 前 logit（token×512）を観測する。層の重複・shape 違いは BLOCK。"""
        if not self._in_forward:
            raise BlockError("BLOCK observed before begin_forward")
        if type(layer) is not int or not 0 <= layer < LAYERS or layer in self._seen_layers:
            raise BlockError(f"BLOCK layers out of range or duplicated: {layer}")
        x = np.asarray(logits)
        if x.shape != (self._forward_n, EXPERTS):
            raise BlockError(f"BLOCK logits shape ({self._forward_n}, {EXPERTS}) does not match: {x.shape}")
        # 除外する再計算分も不正値を黙って通さない。
        if not np.issubdtype(x.dtype, np.floating) or not np.all(np.isfinite(x)):
            raise BlockError("BLOCK logits must be finite floats")
        target = self.decode_mass if self._forward_is_decode else self.prefill_mass
        start = 0 if self._forward_is_decode else self._forward_observe_start
        if start < self._forward_n:
            accumulate_top10(target[layer], x[start:])
        self._seen_layers.add(layer)

    def end_forward(self) -> None:
        """forward を閉じる。全 48 層の観測が揃っていなければ BLOCK。prefill が終われば D1 の decode pool を決める。"""
        if not self._in_forward:
            raise BlockError("BLOCK tried to close a forward that is not open")
        if self._seen_layers != set(range(LAYERS)):
            raise BlockError(f"BLOCK layers without observation: {sorted(set(range(LAYERS)) - self._seen_layers)}")
        self._in_forward = False
        if not self._forward_is_decode:
            self._prefill_seen += self._forward_n
            if self.prefill_done:
                self.decode_pool = decode_pool_d1(self.prefill_mass, self.effort, self.params, budget=self.budget)

    def complete(self, *, generated: object) -> TurnRecord:
        """COMPLETE 時に記録を作って登録する。生成列は非空で、decode の入力は生成列の先頭（末尾を除く）と一致が必要。

        失敗時（BLOCK）は登録しない。
        """
        self._check_open()
        if self._in_forward or not self.prefill_done:
            raise BlockError("BLOCK completed before prefill finished or in the middle of a forward")
        gen = token_array(generated)
        expected_fed = [int(t) for t in gen[:-1]]
        if self._decode_fed != expected_fed:
            raise BlockError(f"BLOCK decode input does not match the generated sequence (fed {len(self._decode_fed)}, expected {len(expected_fed)})")
        index = self.lookup.invocation_index
        turn = HistoryTurn(
            invocation_index=index, decode_tokens=len(gen) - 1, token_ids=tuple(int(t) for t in gen), mass=self.decode_mass.copy()
        )
        record = TurnRecord(
            turn_id=self.request_id,
            prefix=np.concatenate([self.prompt, gen[:-1]]),
            cumulative_mass=self.prefill_mass + self.decode_mass,
            cumulative_tokens=len(self.prompt) + len(gen) - 1,
            cumulative_observed_tokens=self._prefill_observed_tokens + len(gen) - 1,
            past_ids=self.lookup.next_past_ids,
            turn=turn,
            chain_complete=self.lookup.next_chain_complete,
        )
        self._store.commit(record)
        self._finished = True
        return record

    def fail(self, reason: str) -> None:
        """失敗を記録して閉じる。記録は登録しない（COMPLETE の後だけ登録する）。"""
        self._finished = True
        self.failure = reason

    def begin_verify(self, n: int, token_ids: tuple[int, ...]) -> None:
        """検証 forward（多 token・decode 中だけ）を始める。token_ids は検証 block の入力（n 件、生成列の続き）。

        decode の pool が決まった後にだけ許す（prefill 中は BLOCK）。観測は位置ごとに別に積む（accept_verify で採用分だけ
        decode_mass へ数える。不採用の位置の観測を数えない）。
        """
        self._check_open()
        if self._in_forward:
            raise BlockError("BLOCK previous forward has not been closed with end_forward")
        if not self.prefill_done:
            raise BlockError("BLOCK verify forward is allowed only in decode (after prefill)")
        if self._pending_verify is not None:
            raise BlockError("BLOCK previous verify forward has not been accepted or discarded")
        if type(n) is not int or n < 1 or type(token_ids) is not tuple or len(token_ids) != n:
            raise BlockError("BLOCK verify forward needs n token IDs for n positions")
        if any(type(t) is not int for t in token_ids):
            raise BlockError("BLOCK verify token IDs must be integers")
        self._in_forward = True
        self._forward_n = n
        self._forward_is_decode = True
        self._forward_is_verify = True
        self._verify_fed = tuple(int(t) for t in token_ids)
        self._verify_mass = np.zeros((n, LAYERS, EXPERTS), np.float64)
        self._seen_layers = set()

    def observe_verify_layer(self, layer: int, logits: np.ndarray) -> None:
        """検証 forward の 1 層ぶんの観測（位置ごと）。decode_mass へは accept_verify まで数えない。"""
        if not self._in_forward or not self._forward_is_verify:
            raise BlockError("BLOCK observed before begin_verify")
        if type(layer) is not int or not 0 <= layer < LAYERS or layer in self._seen_layers:
            raise BlockError(f"BLOCK layers out of range or duplicated: {layer}")
        x = np.asarray(logits)
        if x.shape != (self._forward_n, EXPERTS):
            raise BlockError(f"BLOCK logits shape ({self._forward_n}, {EXPERTS}) does not match: {x.shape}")
        if not np.issubdtype(x.dtype, np.floating) or not np.all(np.isfinite(x)):
            raise BlockError("BLOCK logits must be finite floats")
        buf = self._verify_mass
        if buf is None:
            raise BlockError("BLOCK internal: verify forward has no observation buffer")
        accumulate_top10_rows(buf[:, layer], x)
        self._seen_layers.add(layer)

    def observe_verify_mass_all(self, mass_lne: np.ndarray) -> None:
        """E-H36b: GPU 側 `observe_mass` が計算済みの全 48 層 top-10 softmax mass `[L, N, E]` (FP64) を一括受領する。

        `logits` の重複 D2H 転送と 48 層分の CPU `np.argsort` 再計算（約 5.0 ms/step）を丸ごと省く（値は同定義）。
        """
        if not self._in_forward or not self._forward_is_verify:
            raise BlockError("BLOCK observed before begin_verify")
        if self._seen_layers:
            raise BlockError("BLOCK verify layers already partially observed")
        arr = np.asarray(mass_lne)
        if arr.shape != (LAYERS, self._forward_n, EXPERTS) or arr.dtype != np.float64 or not np.isfinite(arr).all():
            raise BlockError(f"BLOCK verify mass shape/dtype mismatch: {arr.shape} {arr.dtype}")
        buf = self._verify_mass
        if buf is None:
            raise BlockError("BLOCK internal: verify forward has no observation buffer")
        buf += np.swapaxes(arr, 0, 1)
        self._seen_layers.update(range(LAYERS))

    def observe_prefill_mass_all(self, mass_sum_l1e: np.ndarray) -> bool:
        """E-H38c: GPU の `observe_mass_sum` が集計済みの全 48 層 top-10 mass `[L, 1, E]` (FP64) を一括受領する。

        234 MB の `logits` D2H 転送と 48 層分の CPU `np.argsort` 再計算（約 1.88 s/chunk）を丸ごと省く。
        先頭除外区間があるチャンク（`_forward_observe_start > 0`）は False を返して従来の精密スライス経路を使う。
        """
        if not self._in_forward or self._forward_is_decode or self._forward_is_verify or self._forward_observe_start != 0:
            return False
        if self._seen_layers:
            raise BlockError("BLOCK prefill layers already partially observed")
        arr = np.asarray(mass_sum_l1e)
        if arr.shape != (LAYERS, 1, EXPERTS) or arr.dtype != np.float64 or not np.isfinite(arr).all():
            return False
        self.prefill_mass += arr[:, 0, :]
        self._seen_layers.update(range(LAYERS))
        return True

    def end_verify(self) -> None:
        """検証 forward を閉じる。全 48 層の観測が揃っていなければ BLOCK。採用は accept_verify で決める。"""
        if not self._in_forward or not self._forward_is_verify:
            raise BlockError("BLOCK tried to close a verify forward that is not open")
        if self._seen_layers != set(range(LAYERS)):
            raise BlockError(f"BLOCK layers without observation: {sorted(set(range(LAYERS)) - self._seen_layers)}")
        self._in_forward = False
        self._forward_is_verify = False
        if self._verify_mass is None:
            raise BlockError("BLOCK internal: verify forward has no observation buffer")
        self._pending_verify = (self._verify_fed, self._verify_mass)
        self._verify_mass = None

    def accept_verify(self, accepted: int) -> None:
        """検証 block の先頭 accepted 個（0 以上・件数以下）を採用する。採用分の入力 token と観測だけを decode に数える。

        不採用の位置の観測は数えない（F3 の採否はこの口の引数）。0 は全棄却（decode は進まない）。
        """
        pending = self._pending_verify
        if pending is None:
            raise BlockError("BLOCK no verify forward has been closed")
        fed, mass = pending
        if mass is None:
            raise BlockError("BLOCK internal: verify forward has no observation")
        if type(accepted) is not int or not 0 <= accepted <= len(fed):
            raise BlockError("BLOCK accepted tokens must be between 0 and the verify forward size")
        self._decode_fed.extend(fed[:accepted])
        self._decode_positions += accepted
        for j in range(accepted):
            self.decode_mass += mass[j]
        self._pending_verify = None

    def discard_verify(self) -> None:
        """検証 block を採用せずに捨てる（decode は進まない）。"""
        if self._pending_verify is None:
            raise BlockError("BLOCK no verify forward has been closed")
        self._pending_verify = None

    def _check_open(self) -> None:
        """完了・失敗後の操作を拒否する。"""
        if self._finished:
            raise BlockError("BLOCK a completed or failed request cannot be operated on")

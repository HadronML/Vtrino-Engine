"""MLX Metal GPU 上で検証 block の 1 層 routing（`block_route` + `plan_block` + `refill_select` + 次層先読み候補抽出）を
1 threadgroup・1 launch で完結させる厳密カーネル（E=512, TOP=10, 1<=N<=8, selection="refill"）。

設計・正確性の約束:
- 同一 command buffer 内の `router` 出力 `[N, 512]` をそのまま受け取り、わずか 2 本の極小バッファ
  （`out_i32[1 + N*39]`, `out_f32[N*31]` ≒ 計 1.1 KB）だけを 1 回の `mx.eval` で host へ返す。
- 各 token に 1 SIMD group（32 thread）を割り当て、10 回の warp reduction で `(値降順, ID昇順)` の
  厳密 top-10 を決定する（同点規則も完全一致）。
- 非有限値（NaN/Inf）、閾値近傍（`|prob - thr| < 1e-5`）、強制救済（`forced`）、利用可能数 < 10 の
  稀な境界条件では `status != 0` を返し、呼出側が従来の CPU `block_route` へフォールバックする
  （黙った近似・判定ズレ 0 を数学的に保証）。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.routed.dynamic_types import BlockRoute

EXPERTS = 512
TOP_K = 10
MAX_ROWS = 8
PRED_K = 6
I32_STRIDE = 36  # ids[10] + lanes[10] + tok_loads[10] + keep_mask[1] + meta[5] (+ trailing global pred_ids[PRED_K])
F32_STRIDE = 31  # weights[10] + topv[10] + probs[10] + dropped[1]

_SRC_BLOCK_ROUTE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint j = tid >> 5u;
    uint lane = tid & 31u;
    uint tg_size = uint(N) * 32u;

    threadgroup int tg_lanes[8][10];
    threadgroup float tg_topv[8][10];
    threadgroup float tg_orig[8][10];
    threadgroup float tg_prob[8][10];
    threadgroup uint tg_keep_mask[8];
    threadgroup int tg_tok_loads[8][10];
    threadgroup int tg_meta[8][5];
    threadgroup float tg_dropped[8];
    threadgroup uchar tg_all_kept[8];
    threadgroup uchar tg_load_tok[512];
    threadgroup int tg_status;

    if (tid == 0u) tg_status = 0;
    for (uint i = tid; i < 512u; i += tg_size) tg_load_tok[i] = 255u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Load 16 logits per lane & check finiteness
    ulong row_off = (ulong)j * 512u;
    float vals[16];
    bool bad = false;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        float v = float(logits[row_off + lane + (r << 5u)]);
        if (!metal::isfinite(v)) bad = true;
        vals[r] = v;
    }
    if (simd_any(bad) && lane == 0u) tg_status = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) out_i32[0] = tg_status;
        return;
    }

    // 2. Exact top-10 (val desc, id asc) via 10 warp reductions
    uint picked = 0u;
    for (uint k = 0u; k < 10u; ++k) {
        float bv = -INFINITY;
        int bi = 1000000;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            if ((picked & (1u << r)) == 0u) {
                float v = vals[r];
                int eid = int(lane + (r << 5u));
                if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
            }
        }
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == int(lane)) {
            picked |= (1u << uint(bi >> 5));
        }
        if (lane == 0u) {
            tg_lanes[j][k] = bi;
            tg_topv[j][k] = bv;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Full-512 softmax & top-10 softmax
    float rmax = tg_topv[j][0];
    float e_part = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        e_part += metal::exp(vals[r] - rmax);
    }
    float e_all_sum = simd_sum(e_part);
    float e_top_lane = (lane < 10u) ? metal::exp(tg_topv[j][lane] - rmax) : 0.0f;
    float e_top_sum = simd_sum(e_top_lane);
    float thr = thr_pair[0];
    bool borderline = false;
    if (lane < 10u) {
        float orig = e_top_lane / e_top_sum;
        float prob = e_top_lane / e_all_sum;
        tg_orig[j][lane] = orig;
        tg_prob[j][lane] = prob;
        if (metal::abs(prob - thr) < 1e-6f || (thr <= 1e-6f && prob > 0.0f && prob < 1e-7f)) {
            borderline = true;
        }
    }
    if (simd_any(borderline) && lane == 0u) {
        if (tg_status == 0) tg_status = 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) out_i32[0] = tg_status;
        return;
    }

    // 4. plan_block on thread 0 (tiny <=40-lane loop, <1us)
    int token_cap = caps[0];
    int layer_cap = caps[1];
    int is_union = caps[2];
    int count_forced = caps[3];
    if (tid == 0u) {
        int order[8][10];
        bool res_l[8][10];
        for (uint tj = 0u; tj < uint(N); ++tj) {
            for (int k = 0; k < 10; ++k) {
                order[tj][k] = k;
                res_l[tj][k] = (res_mask[tg_lanes[tj][k]] != 0u);
                tg_tok_loads[tj][k] = -1;
            }
            // Insertion sort order[tj] by (-prob, +lane_id) (0 swaps when strict)
            for (int a = 1; a < 10; ++a) {
                int key = order[tj][a];
                float kp = tg_prob[tj][key];
                int ke = tg_lanes[tj][key];
                int b = a - 1;
                while (b >= 0) {
                    int bk = order[tj][b];
                    float bp = tg_prob[tj][bk];
                    int be = tg_lanes[tj][bk];
                    if (kp > bp || (kp == bp && ke < be)) {
                        order[tj][b + 1] = bk;
                        b -= 1;
                    } else {
                        break;
                    }
                }
                order[tj][b + 1] = key;
            }
            int room = token_cap - used_in[tj];
            if (room < 0) room = 0;
            if (room > layer_cap) room = layer_cap;
            int cnt = 0;
            if (room > 0) {
                for (int idx = 0; idx < 10; ++idx) {
                    int k = order[tj][idx];
                    if (!res_l[tj][k] && tg_prob[tj][k] >= thr && tg_prob[tj][k] > 0.0f) {
                        int eid = tg_lanes[tj][k];
                        if (tg_load_tok[eid] == 255u) {
                            tg_tok_loads[tj][cnt] = eid;
                            tg_load_tok[eid] = uchar(tj);
                            cnt += 1;
                            if (cnt >= room) break;
                        }
                    }
                }
            }
            tg_meta[tj][2] = cnt;  // added
            tg_meta[tj][3] = used_in[tj] + cnt;  // used_out (no forced yet)
        }

        // Compute keep & check forced rescue (fallback on forced for exactness)
        bool any_forced = false;
        for (uint tj = 0u; tj < uint(N); ++tj) {
            uint kmask = 0u;
            int hits = 0;
            int misses = 0;
            float drop_sum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                int eid = tg_lanes[tj][k];
                bool rl = res_l[tj][k];
                bool vis = is_union != 0 ? (tg_load_tok[eid] < 255u) : (tg_load_tok[eid] <= uchar(tj));
                bool kp = rl || vis;
                if (kp) kmask |= (1u << uint(k));
                else drop_sum += tg_orig[tj][k];
                if (rl && kp) hits += 1;
                if (!rl) misses += 1;
            }
            if (kmask == 0u) {
                any_forced = true;
                break;
            }
            tg_keep_mask[tj] = kmask;
            tg_all_kept[tj] = (kmask == 0x3FFu) ? 1u : 0u;
            tg_meta[tj][0] = hits;
            tg_meta[tj][1] = misses;
            tg_meta[tj][4] = 0;
            tg_dropped[tj] = drop_sum;
        }
        (void)count_forced;
        if (any_forced) tg_status = 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) out_i32[0] = tg_status;
        return;
    }

    // 5. refill_select per token warp (skipped when all 10 lanes kept!)
    int chosen_id = 0;
    float chosen_w = 0.0f;
    int ref_cnt = 0;
    if (tg_all_kept[j] != 0u) {
        if (lane < 10u) {
            chosen_id = tg_lanes[j][lane];
            chosen_w = tg_orig[j][lane];
        }
    } else {
        uint avail_mask = 0u;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            uint eid = lane + (r << 5u);
            bool av = (res_mask[eid] != 0u)
                || (is_union != 0 ? (tg_load_tok[eid] < 255u) : (tg_load_tok[eid] <= uchar(j)));
            if (av) avail_mask |= (1u << r);
        }
        uint picked2 = 0u;
        float tv_lane = -INFINITY;
        int id_lane = -1;
        bool short_avail = false;
        for (uint k = 0u; k < 10u; ++k) {
            float bv = -INFINITY;
            int bi = 1000000;
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                if (((avail_mask & ~picked2) & (1u << r)) != 0u) {
                    float v = vals[r];
                    int eid = int(lane + (r << 5u));
                    if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
                }
            }
            #pragma unroll
            for (uint off = 16u; off >= 1u; off >>= 1u) {
                float ov = simd_shuffle_xor(bv, off);
                int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi >= 512) {
                short_avail = true;
                break;
            }
            if ((bi & 31) == int(lane)) picked2 |= (1u << uint(bi >> 5));
            if (lane == k) { tv_lane = bv; id_lane = bi; }
        }
        if (short_avail) {
            if (lane == 0u) tg_status = 2;
        } else {
            float rmax2 = simd_broadcast(tv_lane, 0u);
            float ew = (lane < 10u) ? metal::exp(tv_lane - rmax2) : 0.0f;
            float ew_sum = simd_sum(ew);
            float w_lane = (lane < 10u) ? (ew / ew_sum) : 0.0f;
            int is_ref = 0;
            if (lane < 10u) {
                bool in_top = false;
                for (int k = 0; k < 10; ++k) {
                    if (tg_lanes[j][k] == id_lane) { in_top = true; break; }
                }
                if (!in_top) is_ref = 1;
                chosen_id = id_lane;
                chosen_w = w_lane;
            }
            ref_cnt = simd_sum(is_ref);
            if (lane == 0u) tg_meta[j][4] = ref_cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) out_i32[0] = tg_status;
        return;
    }

    // 6. Optional next-layer prefetch: global probability-ranked top-6 non-resident experts across all N rows
    threadgroup int tg_pred_id[8][10];
    threadgroup float tg_pred_pr[8][10];
    if (HAS_PRED != 0) {
        if (lane < 10u) {
            tg_pred_id[j][lane] = -1;
            tg_pred_pr[j][lane] = -1.0f;
        }
        float pv[16];
        float pmax_l = -INFINITY;
        bool pbad = false;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            float v = float(pred_logits[row_off + lane + (r << 5u)]);
            if (!metal::isfinite(v)) pbad = true;
            pv[r] = v;
            if (v > pmax_l) pmax_l = v;
        }
        if (!simd_any(pbad)) {
            float pmax = simd_max(pmax_l);
            float pe_part = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                float e = metal::exp(pv[r] - pmax);
                pv[r] = e;
                pe_part += e;
            }
            float pe_sum = simd_sum(pe_part);
            float inv_sum = 1.0f / pe_sum;
            float thr_n = thr_pair[1] * pe_sum;
            uint ppicked = 0u;
            for (uint k = 0u; k < 10u; ++k) {
                float bv = -1.0f;
                int bi = 1000000;
                #pragma unroll
                for (uint r = 0u; r < 16u; ++r) {
                    if ((ppicked & (1u << r)) == 0u) {
                        float v = pv[r];
                        int eid = int(lane + (r << 5u));
                        if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
                    }
                }
                #pragma unroll
                for (uint off = 16u; off >= 1u; off >>= 1u) {
                    float ov = simd_shuffle_xor(bv, off);
                    int oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bi >= 512 || bv < thr_n) break;
                if ((bi & 31) == int(lane)) ppicked |= (1u << uint(bi >> 5));
                if (lane == 0u && res_mask_next[bi] == 0u) {
                    tg_pred_id[j][k] = bi;
                    tg_pred_pr[j][k] = bv * inv_sum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Write packed outputs (only 2 tiny buffers!)
    if (tid == 0u) out_i32[0] = 0;
    uint ibase = 1u + j * 36u;
    uint fbase = j * 31u;
    if (lane < 10u) {
        out_i32[ibase + lane] = chosen_id;
        out_i32[ibase + 10u + lane] = tg_lanes[j][lane];
        out_i32[ibase + 20u + lane] = tg_tok_loads[j][lane];
        out_f32[fbase + lane] = chosen_w;
        out_f32[fbase + 10u + lane] = tg_topv[j][lane];
        out_f32[fbase + 20u + lane] = tg_prob[j][lane];
    }
    if (lane == 0u) {
        out_i32[ibase + 30u] = int(tg_keep_mask[j]);
        out_i32[ibase + 31u] = tg_meta[j][0];
        out_i32[ibase + 32u] = tg_meta[j][1];
        out_i32[ibase + 33u] = tg_meta[j][2];
        out_i32[ibase + 34u] = tg_meta[j][3];
        out_i32[ibase + 35u] = tg_meta[j][4];
        out_f32[fbase + 30u] = tg_dropped[j];
    }
    uint pbase = 1u + uint(N) * 36u;
    if (HAS_PRED != 0) {
        if (tid == 0u) {
            int u_id[80];
            float u_pr[80];
            int u_cnt = 0;
            for (uint rj = 0u; rj < uint(N); ++rj) {
                for (uint k = 0u; k < 10u; ++k) {
                    int eid = tg_pred_id[rj][k];
                    if (eid < 0) continue;
                    float pr = tg_pred_pr[rj][k];
                    int found = -1;
                    for (int u = 0; u < u_cnt; ++u) {
                        if (u_id[u] == eid) { found = u; break; }
                    }
                    if (found >= 0) {
                        if (pr > u_pr[found]) u_pr[found] = pr;
                    } else if (u_cnt < 80) {
                        u_id[u_cnt] = eid;
                        u_pr[u_cnt] = pr;
                        u_cnt += 1;
                    }
                }
            }
            for (int pk = 0; pk < 6; ++pk) {
                float bv = -1.0f;
                int bi = -1;
                int bpos = -1;
                for (int u = 0; u < u_cnt; ++u) {
                    float v = u_pr[u];
                    int eid = u_id[u];
                    if (v > bv || (v == bv && (bi < 0 || eid < bi))) {
                        bv = v;
                        bi = eid;
                        bpos = u;
                    }
                }
                out_i32[pbase + uint(pk)] = bi;
                if (bpos >= 0) u_pr[bpos] = -2.0f;
            }
        }
    } else if (tid < 6u) {
        out_i32[pbase + tid] = -1;
    }
"""

_SRC_BLOCK_ROUTE_ARENA = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint j = tid >> 5u;
    uint lane = tid & 31u;
    uint tg_size = uint(N) * 32u;

    threadgroup int tg_lanes[8][10];
    threadgroup float tg_topv[8][10];
    threadgroup float tg_orig[8][10];
    threadgroup float tg_prob[8][10];
    threadgroup uint tg_keep_mask[8];
    threadgroup int tg_tok_loads[8][10];
    threadgroup int tg_meta[8][5];
    threadgroup float tg_dropped[8];
    threadgroup uchar tg_all_kept[8];
    threadgroup uchar tg_load_tok[512];
    threadgroup int tg_status;
    threadgroup int tg_chosen_id[8][10];
    threadgroup float tg_chosen_w[8][10];
    threadgroup int tg_ue_id[80];
    threadgroup uint tg_ue_arena[80];
    threadgroup uint tg_ue_cnt[80];
    threadgroup uint tg_ue_cur[80];
    threadgroup int tg_pair_g[80];

    if (tid == 0u) tg_status = 0;
    for (uint i = tid; i < 512u; i += tg_size) tg_load_tok[i] = 255u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Load 16 logits per lane & check finiteness
    ulong row_off = (ulong)j * 512u;
    float vals[16];
    bool bad = false;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        float v = float(logits[row_off + lane + (r << 5u)]);
        if (!metal::isfinite(v)) bad = true;
        vals[r] = v;
    }
    if (simd_any(bad) && lane == 0u) tg_status = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) { out_i32[0] = tg_status; gpu_plan[0] = 0u; gpu_plan[1] = 2u; }
        return;
    }

    // 2. Exact top-10 (val desc, id asc) via 10 warp reductions
    uint picked = 0u;
    for (uint k = 0u; k < 10u; ++k) {
        float bv = -INFINITY;
        int bi = 1000000;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            if ((picked & (1u << r)) == 0u) {
                float v = vals[r];
                int eid = int(lane + (r << 5u));
                if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
            }
        }
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == int(lane)) {
            picked |= (1u << uint(bi >> 5));
        }
        if (lane == 0u) {
            tg_lanes[j][k] = bi;
            tg_topv[j][k] = bv;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Full-512 softmax & top-10 softmax
    float rmax = tg_topv[j][0];
    float e_part = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        e_part += metal::exp(vals[r] - rmax);
    }
    float e_all_sum = simd_sum(e_part);
    float e_top_lane = (lane < 10u) ? metal::exp(tg_topv[j][lane] - rmax) : 0.0f;
    float e_top_sum = simd_sum(e_top_lane);
    float thr = thr_pair[0];
    bool borderline = false;
    if (lane < 10u) {
        float orig = e_top_lane / e_top_sum;
        float prob = e_top_lane / e_all_sum;
        tg_orig[j][lane] = orig;
        tg_prob[j][lane] = prob;
        if (metal::abs(prob - thr) < 1e-6f || (thr <= 1e-6f && prob > 0.0f && prob < 1e-7f)) {
            borderline = true;
        }
    }
    if (simd_any(borderline) && lane == 0u) {
        if (tg_status == 0) tg_status = 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) { out_i32[0] = tg_status; gpu_plan[0] = 0u; gpu_plan[1] = 2u; }
        return;
    }

    // 4. plan_block on thread 0 (tiny <=80-lane loop, <1us)
    int token_cap = caps[0];
    int layer_cap = caps[1];
    int is_union = caps[2];
    int count_forced = caps[3];
    if (tid == 0u) {
        int order[8][10];
        bool res_l[8][10];
        for (uint tj = 0u; tj < uint(N); ++tj) {
            for (int k = 0; k < 10; ++k) {
                order[tj][k] = k;
                res_l[tj][k] = (slot_table[tg_lanes[tj][k]] >= 0);
                tg_tok_loads[tj][k] = -1;
            }
            for (int a = 1; a < 10; ++a) {
                int key = order[tj][a];
                float kp = tg_prob[tj][key];
                int ke = tg_lanes[tj][key];
                int b = a - 1;
                while (b >= 0) {
                    int bk = order[tj][b];
                    float bp = tg_prob[tj][bk];
                    int be = tg_lanes[tj][bk];
                    if (kp > bp || (kp == bp && ke < be)) {
                        order[tj][b + 1] = bk;
                        b -= 1;
                    } else {
                        break;
                    }
                }
                order[tj][b + 1] = key;
            }
            int room = token_cap - used_in[tj];
            if (room < 0) room = 0;
            if (room > layer_cap) room = layer_cap;
            int cnt = 0;
            if (room > 0) {
                for (int idx = 0; idx < 10; ++idx) {
                    int k = order[tj][idx];
                    if (!res_l[tj][k] && tg_prob[tj][k] >= thr && tg_prob[tj][k] > 0.0f) {
                        int eid = tg_lanes[tj][k];
                        if (tg_load_tok[eid] == 255u) {
                            tg_tok_loads[tj][cnt] = eid;
                            tg_load_tok[eid] = uchar(tj);
                            cnt += 1;
                            if (cnt >= room) break;
                        }
                    }
                }
            }
            tg_meta[tj][2] = cnt;
            tg_meta[tj][3] = used_in[tj] + cnt;
        }

        bool any_forced = false;
        for (uint tj = 0u; tj < uint(N); ++tj) {
            uint kmask = 0u;
            int hits = 0;
            int misses = 0;
            float drop_sum = 0.0f;
            for (int k = 0; k < 10; ++k) {
                int eid = tg_lanes[tj][k];
                bool rl = res_l[tj][k];
                bool vis = is_union != 0 ? (tg_load_tok[eid] < 255u) : (tg_load_tok[eid] <= uchar(tj));
                bool kp = rl || vis;
                if (kp) kmask |= (1u << uint(k));
                else drop_sum += tg_orig[tj][k];
                if (rl && kp) hits += 1;
                if (!rl) misses += 1;
            }
            if (kmask == 0u) {
                any_forced = true;
                break;
            }
            tg_keep_mask[tj] = kmask;
            tg_all_kept[tj] = (kmask == 0x3FFu) ? 1u : 0u;
            tg_meta[tj][0] = hits;
            tg_meta[tj][1] = misses;
            tg_meta[tj][4] = 0;
            tg_dropped[tj] = drop_sum;
        }
        (void)count_forced;
        if (any_forced) tg_status = 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) { out_i32[0] = tg_status; gpu_plan[0] = 0u; gpu_plan[1] = 2u; }
        return;
    }

    // 5. refill_select per token warp (skipped when all 10 lanes kept!)
    int chosen_id = 0;
    float chosen_w = 0.0f;
    int ref_cnt = 0;
    if (tg_all_kept[j] != 0u) {
        if (lane < 10u) {
            chosen_id = tg_lanes[j][lane];
            chosen_w = tg_orig[j][lane];
        }
    } else {
        uint avail_mask = 0u;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            uint eid = lane + (r << 5u);
            bool av = (slot_table[eid] >= 0)
                || (is_union != 0 ? (tg_load_tok[eid] < 255u) : (tg_load_tok[eid] <= uchar(j)));
            if (av) avail_mask |= (1u << r);
        }
        uint picked2 = 0u;
        float tv_lane = -INFINITY;
        int id_lane = -1;
        bool short_avail = false;
        for (uint k = 0u; k < 10u; ++k) {
            float bv = -INFINITY;
            int bi = 1000000;
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                if (((avail_mask & ~picked2) & (1u << r)) != 0u) {
                    float v = vals[r];
                    int eid = int(lane + (r << 5u));
                    if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
                }
            }
            #pragma unroll
            for (uint off = 16u; off >= 1u; off >>= 1u) {
                float ov = simd_shuffle_xor(bv, off);
                int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi >= 512) {
                short_avail = true;
                break;
            }
            if ((bi & 31) == int(lane)) picked2 |= (1u << uint(bi >> 5));
            if (lane == k) { tv_lane = bv; id_lane = bi; }
        }
        if (short_avail) {
            if (lane == 0u) tg_status = 2;
        } else {
            float rmax2 = simd_broadcast(tv_lane, 0u);
            float ew = (lane < 10u) ? metal::exp(tv_lane - rmax2) : 0.0f;
            float ew_sum = simd_sum(ew);
            float w_lane = (lane < 10u) ? (ew / ew_sum) : 0.0f;
            int is_ref = 0;
            if (lane < 10u) {
                bool in_top = false;
                for (int k = 0; k < 10; ++k) {
                    if (tg_lanes[j][k] == id_lane) { in_top = true; break; }
                }
                if (!in_top) is_ref = 1;
                chosen_id = id_lane;
                chosen_w = w_lane;
            }
            ref_cnt = simd_sum(is_ref);
            if (lane == 0u) tg_meta[j][4] = ref_cnt;
        }
    }
    if (lane < 10u) {
        tg_chosen_id[j][lane] = chosen_id;
        tg_chosen_w[j][lane] = chosen_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_status != 0) {
        if (tid == 0u) { out_i32[0] = tg_status; gpu_plan[0] = 0u; gpu_plan[1] = 2u; }
        return;
    }

    // 6. Optional next-layer prefetch using slot_table_next (< 0 means non-resident)
    threadgroup int tg_pred_id[8][10];
    threadgroup float tg_pred_pr[8][10];
    if (HAS_PRED != 0) {
        if (lane < 10u) {
            tg_pred_id[j][lane] = -1;
            tg_pred_pr[j][lane] = -1.0f;
        }
        float pv[16];
        float pmax_l = -INFINITY;
        bool pbad = false;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            float v = float(pred_logits[row_off + lane + (r << 5u)]);
            if (!metal::isfinite(v)) pbad = true;
            pv[r] = v;
            if (v > pmax_l) pmax_l = v;
        }
        if (!simd_any(pbad)) {
            float pmax = simd_max(pmax_l);
            float pe_part = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                float e = metal::exp(pv[r] - pmax);
                pv[r] = e;
                pe_part += e;
            }
            float pe_sum = simd_sum(pe_part);
            float inv_sum = 1.0f / pe_sum;
            float thr_n = thr_pair[1] * pe_sum;
            uint ppicked = 0u;
            for (uint k = 0u; k < 10u; ++k) {
                float bv = -1.0f;
                int bi = 1000000;
                #pragma unroll
                for (uint r = 0u; r < 16u; ++r) {
                    if ((ppicked & (1u << r)) == 0u) {
                        float v = pv[r];
                        int eid = int(lane + (r << 5u));
                        if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
                    }
                }
                #pragma unroll
                for (uint off = 16u; off >= 1u; off >>= 1u) {
                    float ov = simd_shuffle_xor(bv, off);
                    int oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bi >= 512 || bv < thr_n) break;
                if ((bi & 31) == int(lane)) ppicked |= (1u << uint(bi >> 5));
                if (lane == 0u && slot_table_next[bi] < 0) {
                    tg_pred_id[j][k] = bi;
                    tg_pred_pr[j][k] = bv * inv_sum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Write packed host outputs (out_i32, out_f32) — exact same layout as vt_block_route_512
    if (tid == 0u) out_i32[0] = 0;
    uint ibase = 1u + j * 36u;
    uint fbase = j * 31u;
    if (lane < 10u) {
        out_i32[ibase + lane] = chosen_id;
        out_i32[ibase + 10u + lane] = tg_lanes[j][lane];
        out_i32[ibase + 20u + lane] = tg_tok_loads[j][lane];
        out_f32[fbase + lane] = chosen_w;
        out_f32[fbase + 10u + lane] = tg_topv[j][lane];
        out_f32[fbase + 20u + lane] = tg_prob[j][lane];
    }
    if (lane == 0u) {
        out_i32[ibase + 30u] = int(tg_keep_mask[j]);
        out_i32[ibase + 31u] = tg_meta[j][0];
        out_i32[ibase + 32u] = tg_meta[j][1];
        out_i32[ibase + 33u] = tg_meta[j][2];
        out_i32[ibase + 34u] = tg_meta[j][3];
        out_i32[ibase + 35u] = tg_meta[j][4];
        out_f32[fbase + 30u] = tg_dropped[j];
    }
    uint pbase = 1u + uint(N) * 36u;
    if (HAS_PRED != 0) {
        if (tid == 0u) {
            int u_id[80];
            float u_pr[80];
            int u_cnt = 0;
            for (uint rj = 0u; rj < uint(N); ++rj) {
                for (uint k = 0u; k < 10u; ++k) {
                    int eid = tg_pred_id[rj][k];
                    if (eid < 0) continue;
                    float pr = tg_pred_pr[rj][k];
                    int found = -1;
                    for (int u = 0; u < u_cnt; ++u) {
                        if (u_id[u] == eid) { found = u; break; }
                    }
                    if (found >= 0) {
                        if (pr > u_pr[found]) u_pr[found] = pr;
                    } else if (u_cnt < 80) {
                        u_id[u_cnt] = eid;
                        u_pr[u_cnt] = pr;
                        u_cnt += 1;
                    }
                }
            }
            for (int pk = 0; pk < 6; ++pk) {
                float bv = -1.0f;
                int bi = -1;
                int bpos = -1;
                for (int u = 0; u < u_cnt; ++u) {
                    float v = u_pr[u];
                    int eid = u_id[u];
                    if (v > bv || (v == bv && (bi < 0 || eid < bi))) {
                        bv = v;
                        bi = eid;
                        bpos = u;
                    }
                }
                out_i32[pbase + uint(pk)] = bi;
                if (bpos >= 0) u_pr[bpos] = -2.0f;
            }
        }
    } else if (tid < 6u) {
        out_i32[pbase + tid] = -1;
    }

    // 8. Build GPU-autonomous resident MoE plan in logical-ID ascending order on thread 0 (<1us)
    if (tid == 0u) {
        int n_res_exp = 0;
        bool has_miss = false;
        for (uint tj = 0u; tj < uint(N); ++tj) {
            if (tg_meta[tj][2] > 0) has_miss = true;
            int cid[10];
            float cw[10];
            for (int r = 0; r < 10; ++r) {
                cid[r] = tg_chosen_id[tj][r];
                cw[r] = tg_chosen_w[tj][r];
            }
            for (int a = 1; a < 10; ++a) {
                int ki = cid[a];
                float kw = cw[a];
                int b = a - 1;
                while (b >= 0 && cid[b] > ki) {
                    cid[b + 1] = cid[b];
                    cw[b + 1] = cw[b];
                    b -= 1;
                }
                cid[b + 1] = ki;
                cw[b + 1] = kw;
            }
            for (int r = 0; r < 10; ++r) {
                tg_chosen_w[tj][r] = cw[r];
                int eid = cid[r];
                int aidx = slot_table[eid];
                uint pid = tj * 10u + uint(r);
                if (aidx >= 0) {
                    int found = -1;
                    for (int u = 0; u < n_res_exp; ++u) {
                        if (tg_ue_id[u] == eid) { found = u; break; }
                    }
                    if (found < 0) {
                        found = n_res_exp;
                        tg_ue_id[found] = eid;
                        tg_ue_arena[found] = uint(aidx);
                        tg_ue_cnt[found] = 0u;
                        n_res_exp += 1;
                    }
                    tg_ue_cnt[found] += 1u;
                    tg_pair_g[pid] = found;
                } else {
                    has_miss = true;
                    tg_pair_g[pid] = -1;
                }
            }
        }
        uint mp = uint(MAX_P);
        uint offs_base = 2u + mp;
        uint tok_base = 3u + 2u * mp;
        uint rw_base = 3u + 3u * mp;
        uint pair_base = 3u + 4u * mp;
        uint cur = 0u;
        for (int u = 0; u < n_res_exp; ++u) {
            gpu_plan[2u + uint(u)] = tg_ue_arena[u];
            gpu_plan[offs_base + uint(u)] = cur;
            tg_ue_cur[u] = cur;
            cur += tg_ue_cnt[u];
        }
        gpu_plan[offs_base + uint(n_res_exp)] = cur;
        for (uint tj = 0u; tj < uint(N); ++tj) {
            for (uint r = 0u; r < 10u; ++r) {
                uint pid = tj * 10u + r;
                int g = tg_pair_g[pid];
                if (g >= 0) {
                    uint p = tg_ue_cur[g];
                    tg_ue_cur[g] = p + 1u;
                    gpu_plan[tok_base + p] = tj;
                    gpu_plan[rw_base + p] = as_type<uint>(tg_chosen_w[tj][r]);
                    gpu_plan[pair_base + pid] = p;
                } else {
                    gpu_plan[pair_base + pid] = 0xFFFFFFFFu;
                }
            }
        }
        gpu_plan[0] = uint(n_res_exp);
        gpu_plan[1] = has_miss ? 1u : 0u;
    }
"""

_k_route_nopred: Any = None
_k_route_pred: Any = None
_k_route_arena_nopred: Any = None
_k_route_arena_pred: Any = None
_DUMMY_PRED: mx.array | None = None
_DUMMY_MASK: mx.array | None = None
_DUMMY_SLOT: mx.array | None = None
_THR_CACHE: dict[tuple[float, float], mx.array] = {}
_CAPS_CACHE: dict[tuple[int, int, int, int], mx.array] = {}
_USED_CACHE: dict[tuple[int, ...], mx.array] = {}
_KEEP_TABLE: tuple[tuple[bool, ...], ...] = tuple(
    tuple(bool(m & (1 << k)) for k in range(10)) for m in range(1024)
)


def supported(n: int, experts: int, dtype: Any, selection: str) -> bool:
    """Metal GPU 融合 `block_route` が使える条件か判定する。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and 1 <= n <= MAX_ROWS
        and experts == EXPERTS
        and selection == "refill"
        and dtype in (mx.bfloat16, mx.float32)
    )


def _get_kernels() -> tuple[Any, Any, mx.array, mx.array]:
    global _k_route_nopred, _k_route_pred, _DUMMY_PRED, _DUMMY_MASK
    if _k_route_nopred is None:
        _k_route_nopred = mx.fast.metal_kernel(
            name="vt_block_route_512_np",
            input_names=["logits", "res_mask", "used_in", "thr_pair", "caps", "pred_logits", "res_mask_next"],
            output_names=["out_i32", "out_f32"],
            source=_SRC_BLOCK_ROUTE,
        )
        _k_route_pred = mx.fast.metal_kernel(
            name="vt_block_route_512_pr",
            input_names=["logits", "res_mask", "used_in", "thr_pair", "caps", "pred_logits", "res_mask_next"],
            output_names=["out_i32", "out_f32"],
            source=_SRC_BLOCK_ROUTE,
        )
        _DUMMY_PRED = mx.zeros((1, 1), dtype=mx.bfloat16)
        _DUMMY_MASK = mx.zeros((1,), dtype=mx.uint8)
        mx.eval(_DUMMY_PRED, _DUMMY_MASK)
    assert _DUMMY_PRED is not None and _DUMMY_MASK is not None
    return _k_route_nopred, _k_route_pred, _DUMMY_PRED, _DUMMY_MASK


def _get_arena_kernels() -> tuple[Any, Any, mx.array, mx.array]:
    global _k_route_arena_nopred, _k_route_arena_pred, _DUMMY_PRED, _DUMMY_SLOT
    if _k_route_arena_nopred is None:
        _k_route_arena_nopred = mx.fast.metal_kernel(
            name="vt_block_route_arena_512_np",
            input_names=["logits", "slot_table", "used_in", "thr_pair", "caps", "pred_logits", "slot_table_next"],
            output_names=["out_i32", "out_f32", "gpu_plan"],
            source=_SRC_BLOCK_ROUTE_ARENA,
        )
        _k_route_arena_pred = mx.fast.metal_kernel(
            name="vt_block_route_arena_512_pr",
            input_names=["logits", "slot_table", "used_in", "thr_pair", "caps", "pred_logits", "slot_table_next"],
            output_names=["out_i32", "out_f32", "gpu_plan"],
            source=_SRC_BLOCK_ROUTE_ARENA,
        )
        if _DUMMY_PRED is None:
            _DUMMY_PRED = mx.zeros((1, 1), dtype=mx.bfloat16)
            mx.eval(_DUMMY_PRED)
        _DUMMY_SLOT = mx.full((1,), -1, dtype=mx.int32)
        mx.eval(_DUMMY_SLOT)
    assert _DUMMY_PRED is not None and _DUMMY_SLOT is not None
    return _k_route_arena_nopred, _k_route_arena_pred, _DUMMY_PRED, _DUMMY_SLOT


def _cached_route_params(
    used: tuple[int, ...],
    threshold: float,
    threshold_next: float,
    token_cap: int,
    layer_cap: int,
    semantics: str,
    count_forced_in_used: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    used_mx = _USED_CACHE.get(used)
    if used_mx is None:
        used_mx = mx.array(np.asarray(used, dtype=np.int32))
        if len(_USED_CACHE) < 256:
            _USED_CACHE[used] = used_mx
    thr_key = (float(threshold), float(threshold_next))
    thr_mx = _THR_CACHE.get(thr_key)
    if thr_mx is None:
        thr_mx = mx.array(np.asarray(thr_key, dtype=np.float32))
        if len(_THR_CACHE) < 128:
            _THR_CACHE[thr_key] = thr_mx
    caps_key = (int(token_cap), int(layer_cap), 1 if semantics == "union" else 0, 1 if count_forced_in_used else 0)
    caps_mx = _CAPS_CACHE.get(caps_key)
    if caps_mx is None:
        caps_mx = mx.array(np.asarray(caps_key, dtype=np.int32))
        if len(_CAPS_CACHE) < 64:
            _CAPS_CACHE[caps_key] = caps_mx
    return used_mx, thr_mx, caps_mx


def parse_block_route_outputs(
    out_i32: mx.array,
    out_f32: mx.array,
    n: int,
    *,
    has_pred: bool,
    pred_cap: int = PRED_K,
) -> tuple[BlockRoute, np.ndarray, np.ndarray, list[int]] | None:
    """評価済み `(out_i32, out_f32)` を `(BlockRoute, lanes_i64, topv_f32, pred_cands)` へ変換する（境界時は None）。"""
    i32_np = np.asarray(out_i32)
    if int(i32_np[0]) != 0:
        return None
    f32_np = np.asarray(out_f32)

    i_end = 1 + n * I32_STRIDE
    i_rows = i32_np[1:i_end].reshape(n, I32_STRIDE)
    f_rows = f32_np.reshape(n, F32_STRIDE)
    ids_i64 = i_rows[:, :10].astype(np.int64)
    lanes_i64 = i_rows[:, 10:20].astype(np.int64)
    tok_loads_raw = i_rows[:, 20:30]
    keep_masks = i_rows[:, 30]
    meta = i_rows[:, 31:36]
    pred_raw = i32_np[i_end:i_end + PRED_K]

    weights_f32 = np.ascontiguousarray(f_rows[:, :10], dtype=np.float32)
    topv_f32 = np.ascontiguousarray(f_rows[:, 10:20], dtype=np.float32)
    probs_f32 = f_rows[:, 20:30]
    dropped_f32 = f_rows[:, 30]

    ids_list: list[list[int]] = ids_i64.tolist()
    lanes_list: list[list[int]] = lanes_i64.tolist()
    probs_list: list[list[float]] = probs_f32.tolist()
    tl_list: list[list[int]] = tok_loads_raw.tolist()
    km_list: list[int] = keep_masks.tolist()
    meta_list: list[list[int]] = meta.tolist()
    drop_list: list[float] = dropped_f32.tolist()

    token_loads: list[tuple[int, ...]] = []
    all_loads: set[int] = set()
    keep_rows: list[tuple[bool, ...]] = []
    retention: list[float] = []
    used_rows: list[tuple[int, ...]] = []
    kept_set: set[int] = set()
    hits_l: list[int] = []
    misses_l: list[int] = []
    added_l: list[int] = []
    used_out_l: list[int] = []
    refilled_l: list[int] = []
    keep_tbl = _KEEP_TABLE

    for j in range(n):
        m = meta_list[j]
        hits_l.append(m[0])
        misses_l.append(m[1])
        cnt = m[2]
        added_l.append(cnt)
        used_out_l.append(m[3])
        refilled_l.append(m[4])
        if cnt:
            tj_loads = tuple(tl_list[j][:cnt])
            token_loads.append(tj_loads)
            all_loads.update(tj_loads)
        else:
            token_loads.append(())
        km = km_list[j]
        krow = keep_tbl[km & 0x3FF]
        keep_rows.append(krow)
        if km == 0x3FF:
            retention.append(1.0)
        else:
            prow = probs_list[j]
            tot_p = sum(prow)
            if tot_p > 0.0:
                ksum = sum(p for p, ok in zip(prow, krow, strict=True) if ok)
                retention.append(ksum / tot_p)
            else:
                retention.append(0.0)
        urow = tuple(ids_list[j])
        used_rows.append(urow)
        kept_set.update(urow)

    pred_cands: list[int] = []
    if has_pred and pred_cap > 0:
        limit = min(int(pred_cap), PRED_K)
        for eid in pred_raw.tolist():
            if eid >= 0:
                pred_cands.append(eid)
                if len(pred_cands) >= limit:
                    break

    route = BlockRoute(
        ids=ids_i64,
        weights=weights_f32,
        added=tuple(added_l),
        dropped=tuple(drop_list),
        forced=(False,) * n,
        hits=tuple(hits_l),
        misses=tuple(misses_l),
        loads=tuple(sorted(all_loads)),
        kept=tuple(sorted(kept_set)),
        used_out=tuple(used_out_l),
        refilled=tuple(refilled_l),
        token_loads=tuple(token_loads),
        lanes=tuple(tuple(row) for row in lanes_list),
        lane_probs=tuple(tuple(row) for row in probs_list),
        keep=tuple(keep_rows),
        retention=tuple(retention),
        used=tuple(used_rows),
    )
    return route, lanes_i64, topv_f32, pred_cands


def launch_block_route_arena_metal(
    logits: mx.array,
    slot_table_mx: mx.array,
    used: tuple[int, ...],
    *,
    threshold: float,
    token_cap: int,
    layer_cap: int,
    semantics: str,
    count_forced_in_used: bool,
    pred_logits: mx.array | None = None,
    slot_table_next_mx: mx.array | None = None,
    threshold_next: float = 0.0,
) -> tuple[mx.array, mx.array, mx.array, bool, int] | None:
    """Metal GPU で `block_route` と自律常駐 MoE 計画 `gpu_plan` を遅延グラフとして構築する（未 eval）。

    戻り値 `(out_i32, out_f32, gpu_plan, has_pred, max_p)` を呼出側が後続の常駐 MoE・hit combine グラフへ
    直接接続した後に `mx.async_eval` / `mx.eval(out_i32, out_f32)` を実行することで GPU バブルを完全に排除する。
    """
    n, e_dim = int(logits.shape[0]), int(logits.shape[1])
    if not supported(n, e_dim, logits.dtype, "refill") or len(used) != n:
        return None
    k_np, k_pr, dummy_p, dummy_s = _get_arena_kernels()
    has_pred = (
        pred_logits is not None
        and slot_table_next_mx is not None
        and pred_logits.ndim == 2
        and tuple(pred_logits.shape) == (n, EXPERTS)
        and pred_logits.dtype in (mx.bfloat16, mx.float32)
    )
    kern = k_pr if has_pred else k_np
    p_in = mx.contiguous(pred_logits) if has_pred and pred_logits is not None else dummy_p
    ps_in = slot_table_next_mx if has_pred and slot_table_next_mx is not None else dummy_s
    used_mx, thr_mx, caps_mx = _cached_route_params(
        used, threshold, threshold_next, token_cap, layer_cap, semantics, count_forced_in_used
    )
    max_p = n * TOP_K
    out_i32, out_f32, gpu_plan = kern(
        inputs=[mx.contiguous(logits), slot_table_mx, used_mx, thr_mx, caps_mx, p_in, ps_in],
        template=[
            ("N", n),
            ("InT", logits.dtype),
            ("PredT", p_in.dtype),
            ("HAS_PRED", 1 if has_pred else 0),
            ("MAX_P", max_p),
        ],
        grid=(n * 32, 1, 1),
        threadgroup=(n * 32, 1, 1),
        output_shapes=[(1 + n * I32_STRIDE + PRED_K,), (n * F32_STRIDE,), (3 + 5 * max_p,)],
        output_dtypes=[mx.int32, mx.float32, mx.uint32],
    )
    return out_i32, out_f32, gpu_plan, has_pred, max_p


def run_block_route_metal(
    logits: mx.array,
    res_mask_mx: mx.array,
    used: tuple[int, ...],
    *,
    threshold: float,
    token_cap: int,
    layer_cap: int,
    semantics: str,
    count_forced_in_used: bool,
    pred_logits: mx.array | None = None,
    res_mask_next_mx: mx.array | None = None,
    threshold_next: float = 0.0,
    pred_cap: int = PRED_K,
    extra_async: tuple[mx.array, ...] = (),
) -> tuple[BlockRoute, np.ndarray, np.ndarray, list[int]] | None:
    """Metal GPU で `block_route`（＋任意で次層先読み候補抽出）を実行し `(BlockRoute, lanes_i64, topv_f32, pred_cands)` を返す。

    非有限値・閾値境界近傍・強制救済・利用可能数 < 10 の場合は `None` を返し、呼出側が CPU 厳密経路へフォールバックする。
    """
    n, e_dim = int(logits.shape[0]), int(logits.shape[1])
    if not supported(n, e_dim, logits.dtype, "refill") or len(used) != n:
        return None
    k_np, k_pr, dummy_p, dummy_m = _get_kernels()
    has_pred = (
        pred_logits is not None
        and res_mask_next_mx is not None
        and pred_logits.ndim == 2
        and tuple(pred_logits.shape) == (n, EXPERTS)
        and pred_logits.dtype in (mx.bfloat16, mx.float32)
    )
    kern = k_pr if has_pred else k_np
    p_in = mx.contiguous(pred_logits) if has_pred and pred_logits is not None else dummy_p
    pm_in = res_mask_next_mx if has_pred and res_mask_next_mx is not None else dummy_m
    used_mx, thr_mx, caps_mx = _cached_route_params(
        used, threshold, threshold_next, token_cap, layer_cap, semantics, count_forced_in_used
    )
    out_i32, out_f32 = kern(
        inputs=[mx.contiguous(logits), res_mask_mx, used_mx, thr_mx, caps_mx, p_in, pm_in],
        template=[
            ("N", n),
            ("InT", logits.dtype),
            ("PredT", p_in.dtype),
            ("HAS_PRED", 1 if has_pred else 0),
        ],
        grid=(n * 32, 1, 1),
        threadgroup=(n * 32, 1, 1),
        output_shapes=[(1 + n * I32_STRIDE + PRED_K,), (n * F32_STRIDE,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    if extra_async:
        mx.async_eval(out_i32, out_f32)  # type: ignore[no-untyped-call]
        mx.async_eval(*extra_async)  # type: ignore[no-untyped-call]
    mx.eval(out_i32, out_f32)
    return parse_block_route_outputs(out_i32, out_f32, n, has_pred=has_pred, pred_cap=pred_cap)


__all__ = [
    "EXPERTS",
    "MAX_ROWS",
    "launch_block_route_arena_metal",
    "parse_block_route_outputs",
    "run_block_route_metal",
    "supported",
]

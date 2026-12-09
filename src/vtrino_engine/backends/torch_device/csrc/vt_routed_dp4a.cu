/* B3: GPU 段 routed MoE の CUDA C __dp4a 整数積和 kernel（q8_16 活性 × 厳密 int8 化した 2*E2M1 重み）。
 *
 * - 重みの E2M1（16 値）を 2 倍すると全て厳密な int8（±{0,1,2,3,4,6,8,12}）。
 * - 16 要素 group ごとに q8_16 活性（int8×16 + FP32 scale）と 4 回の __dp4a で内積し、
 *   浮動小数 scale 乗算を 16 要素に 1 回だけ行う。
 * - __constant__ の lane 間シリアライズと local memory spill を避けるため、E2M1・E4M3 復元はレジスタ演算のみ、
 *   検証 block（n_tokens <= 4）はスカラーレジスタ 4 本の専用経路（k_dp4a_*_4）を使う。
 * - E-H24 PCIe share（UVA addr != nullptr）にも対応。
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ int8_t e2m1_i8(uint32_t nib) {
    const uint64_t POS = 0x0C08060403020100ULL;
    int8_t v = (int8_t)((POS >> ((nib & 7u) << 3)) & 0xFFu);
    return (nib & 8u) ? (int8_t)(-v) : v;
}

__device__ __forceinline__ int pack4_nib(uint32_t word16) {
    int8_t a = e2m1_i8(word16 & 15u);
    int8_t b = e2m1_i8((word16 >> 4) & 15u);
    int8_t c = e2m1_i8((word16 >> 8) & 15u);
    int8_t d = e2m1_i8((word16 >> 12) & 15u);
    return ((int)(uint8_t)a) | (((int)(uint8_t)b) << 8) | (((int)(uint8_t)c) << 16) | (((int)(uint8_t)d) << 24);
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 24;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    if (exp == 0u) {
        float v = (float)man * 0.001953125f; /* 2^-9 */
        return sign ? -v : v;
    }
    uint32_t f_bits = sign | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__global__ void k_quantize_q8_16(const __nv_bfloat16* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int total_groups) {
    int g = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    if (g >= total_groups) return;
    float v = __bfloat162float(x[(int64_t)g * 16 + lane]);
    float a = fabsf(v);
    unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    a = fmaxf(a, __shfl_xor_sync(mask, a, 8, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 4, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 2, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 1, 16));
    float sc = a * (1.0f / 127.0f);
    float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    q[(int64_t)g * 16 + lane] = (int8_t)qi;
    if (lane == 0) s[g] = sc;
}

__global__ void k_dp4a_gate_up_4(
    const int8_t* __restrict__ qx, const float* __restrict__ sx,
    const int64_t* __restrict__ blk_row, const int32_t* __restrict__ blk_tok,
    const uint8_t* __restrict__ bytes, const float* __restrict__ globs, const int64_t* __restrict__ addr,
    __nv_bfloat16* __restrict__ mid,
    int H, int I, int gate_d, int gate_s, int up_d, int up_s, int64_t row_bytes
) {
    int blk = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = blockIdx.y * 4 + warp;
    if (col >= I) return;

    int t0 = -1, t1 = -1, t2 = -1, t3 = -1;
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    int n_act = 0;
    const int32_t* bt = blk_tok + blk * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int t = bt[r];
        if (t >= 0) {
            if (n_act == 0) { t0 = t; r0 = r; }
            else if (n_act == 1) { t1 = t; r1 = r; }
            else if (n_act == 2) { t2 = t; r2 = r; }
            else if (n_act == 3) { t3 = t; r3 = r; }
            n_act++;
        }
    }
    if (n_act == 0) return;

    int64_t row = blk_row[blk];
    const uint8_t* base = addr ? (bytes + addr[row]) : (bytes + row * row_bytes);
    const uint32_t* gd = reinterpret_cast<const uint32_t*>(base + gate_d + (int64_t)col * (H >> 1));
    const uint8_t*  gs = base + gate_s + (int64_t)col * (H >> 4);
    const uint32_t* ud = reinterpret_cast<const uint32_t*>(base + up_d + (int64_t)col * (H >> 1));
    const uint8_t*  us = base + up_s + (int64_t)col * (H >> 4);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    int G = H >> 4;
    for (int g = lane; g < G; g += 32) {
        uint32_t glo = gd[2 * g], ghi = gd[2 * g + 1];
        uint32_t ulo = ud[2 * g], uhi = ud[2 * g + 1];
        int gw0 = pack4_nib(glo), gw1 = pack4_nib(glo >> 16), gw2 = pack4_nib(ghi), gw3 = pack4_nib(ghi >> 16);
        int uw0 = pack4_nib(ulo), uw1 = pack4_nib(ulo >> 16), uw2 = pack4_nib(uhi), uw3 = pack4_nib(uhi >> 16);
        float sw_g = e4m3_to_f32(gs[g]);
        float sw_u = e4m3_to_f32(us[g]);
        {
            int4 qa = reinterpret_cast<const int4*>(qx + (int64_t)t0 * H)[g];
            float sa = sx[(int64_t)t0 * G + g];
            int dg = __dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0))));
            int du = __dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0))));
            ag0 += (float)dg * (sa * sw_g);
            au0 += (float)du * (sa * sw_u);
        }
        if (n_act > 1) {
            int4 qa = reinterpret_cast<const int4*>(qx + (int64_t)t1 * H)[g];
            float sa = sx[(int64_t)t1 * G + g];
            int dg = __dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0))));
            int du = __dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0))));
            ag1 += (float)dg * (sa * sw_g);
            au1 += (float)du * (sa * sw_u);
        }
        if (n_act > 2) {
            int4 qa = reinterpret_cast<const int4*>(qx + (int64_t)t2 * H)[g];
            float sa = sx[(int64_t)t2 * G + g];
            int dg = __dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0))));
            int du = __dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0))));
            ag2 += (float)dg * (sa * sw_g);
            au2 += (float)du * (sa * sw_u);
        }
        if (n_act > 3) {
            int4 qa = reinterpret_cast<const int4*>(qx + (int64_t)t3 * H)[g];
            float sa = sx[(int64_t)t3 * G + g];
            int dg = __dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0))));
            int du = __dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0))));
            ag3 += (float)dg * (sa * sw_g);
            au3 += (float)du * (sa * sw_u);
        }
    }

    float g_glob = globs[row * 3] * 0.5f;
    float u_glob = globs[row * 3 + 1] * 0.5f;
    auto finish = [&](float vg, float vu, int r) {
        vg = warp_sum(vg);
        vu = warp_sum(vu);
        if (lane == 0) {
            float gb = __bfloat162float(__float2bfloat16(vg * g_glob));
            float silu = __bfloat162float(__float2bfloat16(gb / (1.0f + expf(-gb))));
            float ub = __bfloat162float(__float2bfloat16(vu * u_glob));
            mid[(int64_t)(blk * 16 + r) * I + col] = __float2bfloat16(silu * ub);
        }
    };
    finish(ag0, au0, r0);
    if (n_act > 1) finish(ag1, au1, r1);
    if (n_act > 2) finish(ag2, au2, r2);
    if (n_act > 3) finish(ag3, au3, r3);
}

__global__ void k_dp4a_down_4(
    const int8_t* __restrict__ qm, const float* __restrict__ sm,
    const int64_t* __restrict__ blk_row, const int64_t* __restrict__ blk_pair,
    const uint8_t* __restrict__ bytes, const float* __restrict__ globs, const int64_t* __restrict__ addr,
    __nv_bfloat16* __restrict__ out,
    int H, int I, int down_d, int down_s, int64_t row_bytes
) {
    int blk = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = blockIdx.y * 4 + warp;
    if (col >= H) return;

    int rm0 = 0, rm1 = 0, rm2 = 0, rm3 = 0;
    int64_t p0 = -1, p1 = -1, p2 = -1, p3 = -1;
    int n_act = 0;
    const int64_t* bp = blk_pair + blk * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int64_t p = bp[r];
        if (p >= 0) {
            if (n_act == 0) { rm0 = blk * 16 + r; p0 = p; }
            else if (n_act == 1) { rm1 = blk * 16 + r; p1 = p; }
            else if (n_act == 2) { rm2 = blk * 16 + r; p2 = p; }
            else if (n_act == 3) { rm3 = blk * 16 + r; p3 = p; }
            n_act++;
        }
    }
    if (n_act == 0) return;

    int64_t row = blk_row[blk];
    const uint8_t* base = addr ? (bytes + addr[row]) : (bytes + row * row_bytes);
    const uint32_t* dd = reinterpret_cast<const uint32_t*>(base + down_d + (int64_t)col * (I >> 1));
    const uint8_t*  ds = base + down_s + (int64_t)col * (I >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int G = I >> 4;
    for (int g = lane; g < G; g += 32) {
        uint32_t dlo = dd[2 * g], dhi = dd[2 * g + 1];
        int dw0 = pack4_nib(dlo), dw1 = pack4_nib(dlo >> 16), dw2 = pack4_nib(dhi), dw3 = pack4_nib(dhi >> 16);
        float sw = e4m3_to_f32(ds[g]);
        {
            int4 qa = reinterpret_cast<const int4*>(qm + (int64_t)rm0 * I)[g];
            float sa = sm[(int64_t)rm0 * G + g];
            int d = __dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0))));
            a0 += (float)d * (sa * sw);
        }
        if (n_act > 1) {
            int4 qa = reinterpret_cast<const int4*>(qm + (int64_t)rm1 * I)[g];
            float sa = sm[(int64_t)rm1 * G + g];
            int d = __dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0))));
            a1 += (float)d * (sa * sw);
        }
        if (n_act > 2) {
            int4 qa = reinterpret_cast<const int4*>(qm + (int64_t)rm2 * I)[g];
            float sa = sm[(int64_t)rm2 * G + g];
            int d = __dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0))));
            a2 += (float)d * (sa * sw);
        }
        if (n_act > 3) {
            int4 qa = reinterpret_cast<const int4*>(qm + (int64_t)rm3 * I)[g];
            float sa = sm[(int64_t)rm3 * G + g];
            int d = __dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0))));
            a3 += (float)d * (sa * sw);
        }
    }

    float d_glob = globs[row * 3 + 2] * 0.5f;
    auto finish = [&](float vd, int64_t p) {
        vd = warp_sum(vd);
        if (lane == 0) out[p * H + col] = __float2bfloat16(vd * d_glob);
    };
    finish(a0, p0);
    if (n_act > 1) finish(a1, p1);
    if (n_act > 2) finish(a2, p2);
    if (n_act > 3) finish(a3, p3);
}

extern "C" int vt_routed_dp4a_run(
    const void* x_bf16, int n_tokens,
    int8_t* qx, float* sx,
    const int64_t* blk_row, const int32_t* blk_tok, const int64_t* blk_pair, int blocks,
    const uint8_t* bytes, const float* globs, const int64_t* addr,
    void* mid_bf16, int8_t* qm, float* sm, void* out_bf16,
    int H, int I, int gate_d, int gate_s, int up_d, int up_s, int down_d, int down_s, int64_t row_bytes,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gx = (n_tokens * (H >> 4) + 7) >> 3;
    k_quantize_q8_16<<<gx, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16), qx, sx, n_tokens * (H >> 4));
    dim3 g1(blocks, (I + 3) >> 2);
    k_dp4a_gate_up_4<<<g1, 128, 0, stream>>>(qx, sx, blk_row, blk_tok, bytes, globs, addr,
        reinterpret_cast<__nv_bfloat16*>(mid_bf16), H, I, gate_d, gate_s, up_d, up_s, row_bytes);
    int gm = (blocks * 16 * (I >> 4) + 7) >> 3;
    k_quantize_q8_16<<<gm, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(mid_bf16), qm, sm, blocks * 16 * (I >> 4));
    dim3 g2(blocks, (H + 3) >> 2);
    k_dp4a_down_4<<<g2, 128, 0, stream>>>(qm, sm, blk_row, blk_pair, bytes, globs, addr,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), H, I, down_d, down_s, row_bytes);
    return (int)cudaGetLastError();
}

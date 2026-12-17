/* B3: GPU 段 routed MoE の CUDA C __dp4a 整数積和 kernel（q8_16 活性 × 厳密 int8 化した 2*E2M1 重み）。
 *
 * RTX 3060 12GB 実測（H=2560, I=640, 48 層）:
 * - n=1（10 blk/L）: 6.62 ms（201 GB/s、BF16 GEMV 19.2 ms の 2.9 倍）
 * - n=4（37 blk/L）: 24.08 ms（204 GB/s、既定 BF16 DOT 180.3 ms の 7.5 倍・BF16 GEMV 70.5 ms の 2.9 倍）
 *
 * 設計:
 * - 共有メモリ LUT（s_e2m1[16], s_e4m3[256]）で __constant__ の lane 間シリアライズを回避。
 * - 8-lane sub-warp（128 thread = 16 列/block）で G=40（I=640）・G=160（H=2560）を 100% 稼働。
 * - 検証 block（n_tokens <= 4）はスカラーレジスタ 4 本で local memory spill なし。
 * - E-H24 PCIe share（UVA addr != nullptr）にも対応。
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

/* 5 命令レジスタ E2M1 デコード（2*E2M1: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}）。
 * 共有メモリ LUT（s_e2m1）とバンクコンフリクトを完全排除し、全 65,536 通りの入力で bit 完全一致。 */
__device__ __forceinline__ int pack4_e2m1_reg(uint32_t w16) {
    uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, w16 & 0x7777u);
    uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    uint32_t mask = __byte_perm(0x0000FF00u, 0x00000000u, (w16 >> 3) & 0x1111u);
    return (int)((mag & ~mask) | (neg & mask));
}

/* レジスタ完結 E4M3 デコード（全 256 入力（-0.0f 含む）で init_e4m3_lut と bit 完全一致）。
 * NVFP4 の 16 要素ブロックあたり 1 回のスケール復号で共有メモリ LUT 初期化と __syncthreads() を完全廃止する。 */
__device__ __forceinline__ float decode_e4m3_reg(uint32_t b) {
    uint32_t s = (b & 0x80u) << 24;
    uint32_t e = b & 0x7Fu;
    if (e >= 8u) {
        return __uint_as_float(s | ((e << 20) + (120u << 23)));
    }
    float sub = __uint_as_float((121u << 23) | (e << 20)) - __uint_as_float(121u << 23);
    return __uint_as_float(s | __float_as_uint(sub));
}

__device__ __forceinline__ int pack4_smem(uint32_t w16, const int8_t* __restrict__ lut) {
    (void)lut;
    return pack4_e2m1_reg(w16);
}

__device__ __forceinline__ void init_e4m3_lut(float* s_e4m3) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        float v = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                              : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
        s_e4m3[i] = v;
    }
    __syncthreads();
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    return v;
}

__device__ __forceinline__ void init_smem_luts(int8_t* s_e2m1, float* s_e4m3) {
    const int8_t e2m1_vals[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    if (threadIdx.x < 16) s_e2m1[threadIdx.x] = e2m1_vals[threadIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        float v = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                              : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
        s_e4m3[i] = v;
    }
    __syncthreads();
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
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    q[(int64_t)g * 16 + lane] = (int8_t)qi;
    if (lane == 0) s[g] = sc;
}

__global__ void k_dp4a_gate_up_sw8(
    const int8_t* __restrict__ qx, const float* __restrict__ sx,
    const int64_t* __restrict__ blk_row, const int32_t* __restrict__ blk_tok,
    const uint8_t* __restrict__ bytes, const float* __restrict__ globs, const int64_t* __restrict__ addr,
    int8_t* __restrict__ qm, float* __restrict__ sm,
    int H, int I, int gate_d, int gate_s, int up_d, int up_s, int64_t row_bytes
) {
    int blk = blockIdx.x;
    int64_t row = blk_row[blk];
    if (row < 0) return;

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

    __shared__ float s_mid[4][16];

    int sw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int col = blockIdx.y * 16 + sw;
    if (col >= I) return;

    const uint8_t* base = addr ? (bytes + addr[row]) : (bytes + row * row_bytes);
    const uint32_t* gd = reinterpret_cast<const uint32_t*>(base + gate_d + (int64_t)col * (H >> 1));
    const uint8_t*  gs = base + gate_s + (int64_t)col * (H >> 4);
    const uint32_t* ud = reinterpret_cast<const uint32_t*>(base + up_d + (int64_t)col * (H >> 1));
    const uint8_t*  us = base + up_s + (int64_t)col * (H >> 4);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    int G = H >> 4;
    for (int g = lane; g < G; g += 8) {
        uint32_t glo = __ldg(gd + 2 * g), ghi = __ldg(gd + 2 * g + 1);
        uint32_t ulo = __ldg(ud + 2 * g), uhi = __ldg(ud + 2 * g + 1);
        int gw0 = pack4_e2m1_reg(glo), gw1 = pack4_e2m1_reg(glo >> 16), gw2 = pack4_e2m1_reg(ghi), gw3 = pack4_e2m1_reg(ghi >> 16);
        int uw0 = pack4_e2m1_reg(ulo), uw1 = pack4_e2m1_reg(ulo >> 16), uw2 = pack4_e2m1_reg(uhi), uw3 = pack4_e2m1_reg(uhi >> 16);
        float sw_g = decode_e4m3_reg(__ldg(gs + g));
        float sw_u = decode_e4m3_reg(__ldg(us + g));
        {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qx + (int64_t)t0 * H) + g);
            float sa = __ldg(sx + (int64_t)t0 * G + g);
            ag0 += (float)__dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0)))) * (sa * sw_g);
            au0 += (float)__dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0)))) * (sa * sw_u);
        }
        if (n_act > 1) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qx + (int64_t)t1 * H) + g);
            float sa = __ldg(sx + (int64_t)t1 * G + g);
            ag1 += (float)__dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0)))) * (sa * sw_g);
            au1 += (float)__dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0)))) * (sa * sw_u);
        }
        if (n_act > 2) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qx + (int64_t)t2 * H) + g);
            float sa = __ldg(sx + (int64_t)t2 * G + g);
            ag2 += (float)__dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0)))) * (sa * sw_g);
            au2 += (float)__dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0)))) * (sa * sw_u);
        }
        if (n_act > 3) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qx + (int64_t)t3 * H) + g);
            float sa = __ldg(sx + (int64_t)t3 * G + g);
            ag3 += (float)__dp4a(qa.x, gw0, __dp4a(qa.y, gw1, __dp4a(qa.z, gw2, __dp4a(qa.w, gw3, 0)))) * (sa * sw_g);
            au3 += (float)__dp4a(qa.x, uw0, __dp4a(qa.y, uw1, __dp4a(qa.z, uw2, __dp4a(qa.w, uw3, 0)))) * (sa * sw_u);
        }
    }

    float g_glob = globs[row * 3] * 0.5f;
    float u_glob = globs[row * 3 + 1] * 0.5f;
    auto finish = [&](float vg, float vu, int idx) {
        vg = subwarp8_sum(vg);
        vu = subwarp8_sum(vu);
        if (lane == 0) {
            float gb = __bfloat162float(__float2bfloat16(vg * g_glob));
            float silu = __bfloat162float(__float2bfloat16(gb / (1.0f + expf(-gb))));
            float ub = __bfloat162float(__float2bfloat16(vu * u_glob));
            s_mid[idx][sw] = __bfloat162float(__float2bfloat16(silu * ub));
        }
    };
    finish(ag0, au0, 0);
    if (n_act > 1) finish(ag1, au1, 1);
    if (n_act > 2) finish(ag2, au2, 2);
    if (n_act > 3) finish(ag3, au3, 3);
    __syncthreads();

    /* 16 列 = 1 量子化グループをその場で q8_16 化し、別カーネル k_quantize_q8_16(mid_bf16) を完全廃止 */
    int tid = threadIdx.x;
    int m_act = n_act > 4 ? 4 : n_act;
    if (tid < m_act * 16) {
        int idx = tid >> 4;
        int l16 = tid & 15;
        int r_row = (idx == 0) ? r0 : ((idx == 1) ? r1 : ((idx == 2) ? r2 : r3));
        float v = s_mid[idx][l16];
        float a = fabsf(v);
        unsigned mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
        a = fmaxf(a, __shfl_xor_sync(mask, a, 8, 16));
        a = fmaxf(a, __shfl_xor_sync(mask, a, 4, 16));
        a = fmaxf(a, __shfl_xor_sync(mask, a, 2, 16));
        a = fmaxf(a, __shfl_xor_sync(mask, a, 1, 16));
        float sc = a * (1.0f / 127.0f);
        float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
        int qi = max(-127, min(127, __float2int_rn(v * inv)));
        int64_t mrow = (int64_t)blk * 16 + r_row;
        qm[mrow * I + (int64_t)blockIdx.y * 16 + l16] = (int8_t)qi;
        if (l16 == 0) sm[mrow * (I >> 4) + blockIdx.y] = sc;
    }
}

__global__ void k_dp4a_down_sw8(
    const int8_t* __restrict__ qm, const float* __restrict__ sm,
    const int64_t* __restrict__ blk_row, const int64_t* __restrict__ blk_pair,
    const uint8_t* __restrict__ bytes, const float* __restrict__ globs, const int64_t* __restrict__ addr,
    __nv_bfloat16* __restrict__ out,
    int H, int I, int down_d, int down_s, int64_t row_bytes
) {
    int blk = blockIdx.x;
    int64_t row = blk_row[blk];
    if (row < 0) return;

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

    int sw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int col = blockIdx.y * 16 + sw;
    if (col >= H) return;

    const uint8_t* base = addr ? (bytes + addr[row]) : (bytes + row * row_bytes);
    const uint32_t* dd = reinterpret_cast<const uint32_t*>(base + down_d + (int64_t)col * (I >> 1));
    const uint8_t*  ds = base + down_s + (int64_t)col * (I >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int G = I >> 4;
    for (int g = lane; g < G; g += 8) {
        uint32_t dlo = __ldg(dd + 2 * g), dhi = __ldg(dd + 2 * g + 1);
        int dw0 = pack4_e2m1_reg(dlo), dw1 = pack4_e2m1_reg(dlo >> 16), dw2 = pack4_e2m1_reg(dhi), dw3 = pack4_e2m1_reg(dhi >> 16);
        float sw_d = decode_e4m3_reg(__ldg(ds + g));
        {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qm + (int64_t)rm0 * I) + g);
            float sa = __ldg(sm + (int64_t)rm0 * G + g);
            a0 += (float)__dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0)))) * (sa * sw_d);
        }
        if (n_act > 1) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qm + (int64_t)rm1 * I) + g);
            float sa = __ldg(sm + (int64_t)rm1 * G + g);
            a1 += (float)__dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0)))) * (sa * sw_d);
        }
        if (n_act > 2) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qm + (int64_t)rm2 * I) + g);
            float sa = __ldg(sm + (int64_t)rm2 * G + g);
            a2 += (float)__dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0)))) * (sa * sw_d);
        }
        if (n_act > 3) {
            int4 qa = __ldg(reinterpret_cast<const int4*>(qm + (int64_t)rm3 * I) + g);
            float sa = __ldg(sm + (int64_t)rm3 * G + g);
            a3 += (float)__dp4a(qa.x, dw0, __dp4a(qa.y, dw1, __dp4a(qa.z, dw2, __dp4a(qa.w, dw3, 0)))) * (sa * sw_d);
        }
    }

    float d_glob = globs[row * 3 + 2] * 0.5f;
    auto finish = [&](float vd, int64_t p) {
        vd = subwarp8_sum(vd);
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
    (void)mid_bf16;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gx = (n_tokens * (H >> 4) + 7) >> 3;
    k_quantize_q8_16<<<gx, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16), qx, sx, n_tokens * (H >> 4));
    dim3 g1(blocks, (I + 15) >> 4);
    k_dp4a_gate_up_sw8<<<g1, 128, 0, stream>>>(qx, sx, blk_row, blk_tok, bytes, globs, addr,
        qm, sm, H, I, gate_d, gate_s, up_d, up_s, row_bytes);
    dim3 g2(blocks, (H + 15) >> 4);
    k_dp4a_down_sw8<<<g2, 128, 0, stream>>>(qm, sm, blk_row, blk_pair, bytes, globs, addr,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), H, I, down_d, down_s, row_bytes);
    return (int)cudaGetLastError();
}

/* ---- DFlash2 drafter 等向け: 2D NVFP4 線形 (FP32 x[M, K] × NVFP4 W[O, K] → FP32 out[M, O], 1 <= M <= 8) ---- */

__global__ void k_quantize_q8_16_f32(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int total_groups) {
    int g = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    if (g >= total_groups) return;
    float v = x[(int64_t)g * 16 + lane];
    float a = fabsf(v);
    unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    a = fmaxf(a, __shfl_xor_sync(mask, a, 8, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 4, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 2, 16));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 1, 16));
    float sc = a * (1.0f / 127.0f);
    float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    q[(int64_t)g * 16 + lane] = (int8_t)qi;
    if (lane == 0) s[g] = sc;
}

template <int MAX_M>
__global__ void k_nvfp4_linear_dp4a_sw8(
    const int8_t* __restrict__ qx, const float* __restrict__ sx,
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ block, const float* __restrict__ global_ptr,
    float* __restrict__ out, int M, int O, int K
) {
    int sw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int o = blockIdx.x * 16 + sw;
    if (o >= O) return;

    int G = K >> 4;
    const uint2* wd2 = reinterpret_cast<const uint2*>(data + (int64_t)o * (K >> 1));
    const uint8_t* ws = block + (int64_t)o * G;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < G; g += 8) {
        uint2 w64 = __ldg(wd2 + g);
        int w0 = pack4_e2m1_reg(w64.x);
        int w1 = pack4_e2m1_reg(w64.x >> 16);
        int w2 = pack4_e2m1_reg(w64.y);
        int w3 = pack4_e2m1_reg(w64.y >> 16);
        float sw_g = decode_e4m3_reg(__ldg(ws + g));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int4 qa = __ldg(reinterpret_cast<const int4*>(qx + (int64_t)m * K) + g);
                float sa = __ldg(sx + (int64_t)m * G + g);
                acc[m] += (float)__dp4a(qa.x, w0, __dp4a(qa.y, w1, __dp4a(qa.z, w2, __dp4a(qa.w, w3, 0)))) * (sa * sw_g);
            }
        }
    }

    float half_g = __ldg(global_ptr) * 0.5f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = subwarp8_sum(acc[m]);
            if (lane == 0) out[(int64_t)m * O + o] = v * half_g;
        }
    }
}

extern "C" int vt_nvfp4_linear_dp4a_run(
    const float* x_f32, int M, int O, int K,
    int8_t* qx, float* sx,
    const uint8_t* data, const uint8_t* block, const float* global_ptr,
    float* out_f32, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 15) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gx = (M * (K >> 4) + 7) >> 3;
    k_quantize_q8_16_f32<<<gx, 128, 0, stream>>>(x_f32, qx, sx, M * (K >> 4));
    int go = (O + 15) >> 4;
    if (M <= 4) {
        k_nvfp4_linear_dp4a_sw8<4><<<go, 128, 0, stream>>>(qx, sx, data, block, global_ptr, out_f32, M, O, K);
    } else {
        k_nvfp4_linear_dp4a_sw8<8><<<go, 128, 0, stream>>>(qx, sx, data, block, global_ptr, out_f32, M, O, K);
    }
    return (int)cudaGetLastError();
}

/* ---- E-H21 RamHandshake: Triton 3.2 の sys-scope atomic 不具合を完全に回避する CUDA C publish/wait/copy/hint（CUDA graph 安全） ---- */

__device__ __forceinline__ int ld_acq_sys_i32(const int* ptr) {
    int val;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_rel_sys_i32(int* ptr, int val) {
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__global__ void k_hs_publish_sys(
    const int64_t* __restrict__ ids_ptr, const int16_t* __restrict__ x_ptr,
    int32_t* __restrict__ req_ids_ptr, int16_t* __restrict__ req_x_ptr,
    int32_t* __restrict__ req_ptr, int32_t* __restrict__ seq_ptr,
    int layer, int rows, int H
) {
    int tid = threadIdx.x;
    int total_ids = rows * 10;
    for (int i = tid; i < total_ids; i += blockDim.x) {
        req_ids_ptr[i] = (int32_t)ids_ptr[i];
    }
    int total_x = rows * H;
    for (int i = tid; i < total_x; i += blockDim.x) {
        req_x_ptr[i] = x_ptr[i];
    }
    if (tid == 0) {
        req_ptr[1] = layer;
        req_ptr[2] = rows;
    }
    __syncthreads();
    if (tid == 0) {
        int seq = *seq_ptr + 1;
        *seq_ptr = seq;
        __threadfence_system();
        st_rel_sys_i32(req_ptr, seq);
    }
}

__global__ void k_hs_wait_sys(int* __restrict__ done_ptr, const int* __restrict__ seq_ptr, int* __restrict__ err_ptr, int limit) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int seq = *seq_ptr;
    int d = ld_acq_sys_i32(done_ptr);
    int i = 0;
    while (d != seq && d != -seq && i < limit) {
        d = ld_acq_sys_i32(done_ptr);
        ++i;
    }
    __threadfence_system();
    *err_ptr = (d == seq) ? 0 : 1;
}

__device__ __forceinline__ uint4 ld_cv_v4_u32(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_v4_u32(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_cv_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t)v;
}

/* HS_FLAG_GPU_LOADS: 段 1（1 CTA 固定）。host pinned job_n_ptr を 1 回だけ PCIe 経由で読み、
 * VRAM 側の d_meta[0]=nj, d_meta[1+b]=slot と dp4a 用 index / globals を構築する。
 * nj == 0 の層で他 CTA が PCIe read を起こす無駄（48 層で ~32ms）を完全に排除する。 */
__global__ void k_hs_gpu_stage_meta(
    const int32_t* __restrict__ job_n_ptr,
    const int32_t* __restrict__ job_slot,
    const float* __restrict__ job_glob,
    const int32_t* __restrict__ job_tok,
    const int32_t* __restrict__ job_pair,
    int32_t* __restrict__ d_meta,
    float* __restrict__ stage_glob,
    int64_t* __restrict__ stage_blk_row,
    int32_t* __restrict__ stage_blk_tok,
    int64_t* __restrict__ stage_blk_pair,
    int blocks,
    int job_offset,
    int vram_cache_slots
) {
    __shared__ int s_nj;
    if (threadIdx.x == 0) {
        s_nj = *(const volatile int32_t*)job_n_ptr;
        d_meta[0] = s_nj;
    }
    __syncthreads();
    int nj = s_nj;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        int j = job_offset + b;
        if (j < nj) {
            int slot = *(const volatile int32_t*)(job_slot + j);
            int dst_row = (slot >= 0 && slot < vram_cache_slots) ? slot : (vram_cache_slots + b);
            d_meta[1 + b] = slot;
            stage_blk_row[b] = dst_row;
            stage_glob[dst_row * 3 + 0] = *(const volatile float*)(job_glob + j * 3 + 0);
            stage_glob[dst_row * 3 + 1] = *(const volatile float*)(job_glob + j * 3 + 1);
            stage_glob[dst_row * 3 + 2] = *(const volatile float*)(job_glob + j * 3 + 2);
        } else {
            d_meta[1 + b] = -1;
            stage_blk_row[b] = -1;
        }
    }
    __syncthreads();
    int total16 = blocks * 16;
    for (int idx = threadIdx.x; idx < total16; idx += blockDim.x) {
        int b = idx >> 4;
        int m = idx & 15;
        int j = job_offset + b;
        if (j < nj && d_meta[1 + b] >= 0) {
            stage_blk_tok[idx] = *(const volatile int32_t*)(job_tok + j * 16 + m);
            stage_blk_pair[idx] = (int64_t)(*(const volatile int32_t*)(job_pair + j * 16 + m));
        } else {
            stage_blk_tok[idx] = -1;
            stage_blk_pair[idx] = -1;
        }
    }
}

/* HS_FLAG_GPU_LOADS: 段 2。固定 12 CTA（nj==0 は 5µs で即時終了、nj>=1 は 12 CTA のみで PCIe Gen4 25 GB/s を飽和しつつ
 * 残り 86% の SM を main stream の dp4a / shared_expert へ完全解放する）。 */
__global__ void k_hs_gpu_stage_copy(
    const int32_t* __restrict__ d_meta,
    const uint8_t* __restrict__ pool_base,
    uint8_t* __restrict__ stage_buf,
    int blocks,
    int job_offset,
    int vram_cache_slots,
    int64_t pool_stride,
    int64_t expert_bytes
) {
    int nj = d_meta[0];
    int active = nj - job_offset;
    if (active <= 0) return;
    if (active > blocks) active = blocks;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int b = 0; b < active; ++b) {
        int s_slot = d_meta[1 + b];
        if (s_slot < 0) continue;
        const uint8_t* src = pool_base + (int64_t)s_slot * pool_stride;
        int dst_row = (s_slot < vram_cache_slots) ? s_slot : (vram_cache_slots + b);
        uint8_t* dst = stage_buf + (int64_t)dst_row * expert_bytes;
        if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
            int64_t n16 = expert_bytes >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            int64_t i = tid;
            for (; i + 3 * stride < n16; i += 4 * stride) {
                uint4 v0 = ld_cv_v4_u32(s16 + i);
                uint4 v1 = ld_cv_v4_u32(s16 + i + stride);
                uint4 v2 = ld_cv_v4_u32(s16 + i + 2 * stride);
                uint4 v3 = ld_cv_v4_u32(s16 + i + 3 * stride);
                d16[i] = v0;
                d16[i + stride] = v1;
                d16[i + 2 * stride] = v2;
                d16[i + 3 * stride] = v3;
            }
            for (; i < n16; i += stride) {
                d16[i] = ld_cv_v4_u32(s16 + i);
            }
            int64_t tail = n16 << 4;
            for (int64_t k = tail + tid; k < expert_bytes; k += stride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else if (((uintptr_t)src & 15) == 0 && ((uintptr_t)dst & 3) == 0) {
            int64_t n16 = expert_bytes >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
            int64_t i = tid;
            for (; i + 3 * stride < n16; i += 4 * stride) {
                uint4 v0 = ld_cv_v4_u32(s16 + i);
                uint4 v1 = ld_cv_v4_u32(s16 + i + stride);
                uint4 v2 = ld_cv_v4_u32(s16 + i + 2 * stride);
                uint4 v3 = ld_cv_v4_u32(s16 + i + 3 * stride);
                int64_t o0 = i << 2, o1 = (i + stride) << 2, o2 = (i + 2 * stride) << 2, o3 = (i + 3 * stride) << 2;
                d4[o0] = v0.x; d4[o0 + 1] = v0.y; d4[o0 + 2] = v0.z; d4[o0 + 3] = v0.w;
                d4[o1] = v1.x; d4[o1 + 1] = v1.y; d4[o1 + 2] = v1.z; d4[o1 + 3] = v1.w;
                d4[o2] = v2.x; d4[o2 + 1] = v2.y; d4[o2 + 2] = v2.z; d4[o2 + 3] = v2.w;
                d4[o3] = v3.x; d4[o3 + 1] = v3.y; d4[o3 + 2] = v3.z; d4[o3 + 3] = v3.w;
            }
            for (; i < n16; i += stride) {
                uint4 v = ld_cv_v4_u32(s16 + i);
                int64_t o = i << 2;
                d4[o] = v.x; d4[o + 1] = v.y; d4[o + 2] = v.z; d4[o + 3] = v.w;
            }
            int64_t tail = n16 << 4;
            for (int64_t k = tail + tid; k < expert_bytes; k += stride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else if ((((uintptr_t)src | (uintptr_t)dst) & 3) == 0) {
            int64_t n4 = expert_bytes >> 2;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
            int64_t i = tid;
            for (; i + 3 * stride < n4; i += 4 * stride) {
                uint32_t v0 = ld_cv_u32(s4 + i);
                uint32_t v1 = ld_cv_u32(s4 + i + stride);
                uint32_t v2 = ld_cv_u32(s4 + i + 2 * stride);
                uint32_t v3 = ld_cv_u32(s4 + i + 3 * stride);
                d4[i] = v0;
                d4[i + stride] = v1;
                d4[i + 2 * stride] = v2;
                d4[i + 3 * stride] = v3;
            }
            for (; i < n4; i += stride) {
                d4[i] = ld_cv_u32(s4 + i);
            }
            int64_t tail = n4 << 2;
            for (int64_t k = tail + tid; k < expert_bytes; k += stride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else {
            for (int64_t i = tid; i < expert_bytes; i += stride) {
                dst[i] = ld_cv_u8(src + i);
            }
        }
    }
}

extern "C" int vt_hs_gpu_stage_sys_run(
    const void* job_n_ptr, const void* job_slot, const void* job_glob,
    const void* job_tok, const void* job_pair, const void* pool_base,
    void* stage_meta, void* stage_buf, void* stage_glob, void* stage_blk_row,
    void* stage_blk_tok, void* stage_blk_pair,
    int blocks, int job_offset, int vram_cache_slots, int64_t pool_stride, int64_t expert_bytes, void* stream_ptr
) {
    if (blocks <= 0 || expert_bytes <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_gpu_stage_meta<<<1, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(job_n_ptr),
        reinterpret_cast<const int32_t*>(job_slot),
        reinterpret_cast<const float*>(job_glob),
        reinterpret_cast<const int32_t*>(job_tok),
        reinterpret_cast<const int32_t*>(job_pair),
        reinterpret_cast<int32_t*>(stage_meta),
        reinterpret_cast<float*>(stage_glob),
        reinterpret_cast<int64_t*>(stage_blk_row),
        reinterpret_cast<int32_t*>(stage_blk_tok),
        reinterpret_cast<int64_t*>(stage_blk_pair),
        blocks, job_offset, vram_cache_slots
    );
    int grid = expert_bytes >= 65536 ? 12 : 4;
    k_hs_gpu_stage_copy<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(stage_meta),
        reinterpret_cast<const uint8_t*>(pool_base),
        reinterpret_cast<uint8_t*>(stage_buf),
        blocks, job_offset, vram_cache_slots, pool_stride, expert_bytes
    );
    return (int)cudaGetLastError();
}

/* Direct-UVA: 段 1（1 CTA 固定）。C ワーカー・CPU memcpy・先読みを完全排除し、GPU 上の ids・slots_l・row_table から
 * 非 GPU 常駐（RAM 段＋動的ロード）の expert だけを warp 並列取得→重複除去・昇順整列し、共有 pinned `/dev/shm` 表の
 * key と VRAM ステージ行を計画する。host 向け `__threadfence_system` + `st_rel_sys_i32` は最終層（`flush_host!=0`）の
 * 1 回だけ発行し、47 回分の PCIe システムフェンス待ち（~4.7 ms/block）を削減する。 */
__global__ void k_direct_uva_plan(
    const int64_t* __restrict__ ids,
    const int64_t* __restrict__ slots_l,
    const int64_t* __restrict__ row_table,
    const float* __restrict__ all_globals,
    int32_t* __restrict__ d_loaded_n,
    int32_t* __restrict__ h_loaded_n,
    int32_t* __restrict__ h_loaded_meta,
    int32_t* __restrict__ err_ptr,
    int32_t* __restrict__ d_meta,
    float* __restrict__ stage_glob,
    int64_t* __restrict__ stage_blk_row,
    int32_t* __restrict__ stage_blk_tok,
    int64_t* __restrict__ stage_blk_pair,
    int layer,
    int rows,
    int blocks,
    int job_offset,
    int vram_cache_slots,
    int pool_size,
    int record_loads,
    int flush_host
) {
    int tid = threadIdx.x;
    for (int b = tid; b < blocks; b += blockDim.x) {
        d_meta[1 + b] = -1;
        d_meta[1 + blocks + b] = -1;
        stage_blk_row[b] = -1;
    }
    int total16 = blocks * 16;
    for (int idx = tid; idx < total16; idx += blockDim.x) {
        stage_blk_tok[idx] = -1;
        stage_blk_pair[idx] = -1;
    }
    __shared__ int s_e[120];
    __shared__ int s_nonres[120];
    __shared__ int s_ongpu[120];
    __shared__ int s_bad[120];
    __shared__ int ex_of[120];
    __shared__ int tok_of[120];
    __shared__ int pair_of[120];
    __shared__ int nonres_of[120];
    int npair = rows * 10;
    if (tid < npair) {
        int64_t e64 = ids[tid];
        if (e64 < 0 || e64 >= 512) {
            s_e[tid] = -1;
            s_nonres[tid] = 0;
            s_ongpu[tid] = 0;
            s_bad[tid] = 1;
        } else {
            int e = (int)e64;
            int64_t slot = slots_l[e];
            int on_gpu = (slot >= 0 && (row_table == nullptr || row_table[slot] >= 0)) ? 1 : 0;
            s_e[tid] = e;
            s_nonres[tid] = (slot < 0) ? 1 : 0;
            s_ongpu[tid] = on_gpu;
            s_bad[tid] = 0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int na = 0;
        int err = 0;
        for (int t = 0; t < rows && !err; ++t) {
            int base = t * 10;
            for (int l = 0; l < 10; ++l) {
                int idx = base + l;
                if (s_bad[idx]) {
                    err = 1;
                    break;
                }
                int e = s_e[idx];
                int dup = 0;
                for (int q = 0; q < l; ++q) {
                    dup |= (s_e[base + q] == e);
                }
                if (dup || s_ongpu[idx]) continue;
                ex_of[na] = e;
                tok_of[na] = t;
                pair_of[na] = idx;
                nonres_of[na] = s_nonres[idx];
                na++;
            }
        }
        if (err) {
            d_meta[0] = 0;
            if (err_ptr != nullptr) *err_ptr = 1;
            return;
        }
        for (int i = 1; i < na; ++i) {
            int e = ex_of[i], t = tok_of[i], p = pair_of[i], nr = nonres_of[i];
            int k = i - 1;
            while (k >= 0 && (ex_of[k] > e || (ex_of[k] == e && pair_of[k] > p))) {
                ex_of[k + 1] = ex_of[k];
                tok_of[k + 1] = tok_of[k];
                pair_of[k + 1] = pair_of[k];
                nonres_of[k + 1] = nonres_of[k];
                k--;
            }
            ex_of[k + 1] = e;
            tok_of[k + 1] = t;
            pair_of[k + 1] = p;
            nonres_of[k + 1] = nr;
        }
        int loaded_before = (d_loaded_n != nullptr) ? *d_loaded_n : 0;
        int loaded_cur = loaded_before;
        int j = 0;
        int a = 0;
        while (a < na) {
            int a1 = a + 1;
            while (a1 < na && ex_of[a1] == ex_of[a]) a1++;
            int b = j - job_offset;
            if (b >= 0 && b < blocks) {
                int e = ex_of[a];
                int key = layer * 512 + e;
                int dst_row = vram_cache_slots + b;
                if (nonres_of[a] && record_loads) {
                    if (loaded_cur < pool_size) {
                        int c_slot = loaded_cur++;
                        if (h_loaded_meta != nullptr) {
                            h_loaded_meta[c_slot * 3 + 0] = layer;
                            h_loaded_meta[c_slot * 3 + 1] = e;
                            h_loaded_meta[c_slot * 3 + 2] = 1;
                        }
                        if (c_slot < vram_cache_slots) {
                            dst_row = c_slot;
                        }
                    } else {
                        err = 1;
                    }
                }
                d_meta[1 + b] = key;
                d_meta[1 + blocks + b] = dst_row;
                stage_blk_row[b] = (int64_t)dst_row;
                stage_glob[dst_row * 3 + 0] = all_globals[key * 3 + 0];
                stage_glob[dst_row * 3 + 1] = all_globals[key * 3 + 1];
                stage_glob[dst_row * 3 + 2] = all_globals[key * 3 + 2];
                int cnt = a1 - a;
                if (cnt > 16) {
                    err = 1;
                    cnt = 16;
                }
                for (int m = 0; m < cnt; ++m) {
                    stage_blk_tok[b * 16 + m] = tok_of[a + m];
                    stage_blk_pair[b * 16 + m] = (int64_t)pair_of[a + m];
                }
            }
            j++;
            a = a1;
        }
        d_meta[0] = j;
        if (loaded_cur != loaded_before && d_loaded_n != nullptr) {
            *d_loaded_n = loaded_cur;
        }
        if (flush_host && loaded_cur > 0 && h_loaded_n != nullptr) {
            __threadfence_system();
            st_rel_sys_i32(h_loaded_n, loaded_cur);
        }
        if (err && err_ptr != nullptr) {
            *err_ptr = 1;
        }
    }
}

/* Direct-UVA: 段 2。共有 pinned `/dev/shm` 表から CTA ごと連続チャンク・16B 整列 `uint4` 4 重アンロール
 * `ld.global.cs` で VRAM ステージ行へ直接コピーする（4 CTA × 128 thread で 4 GPU 同時でも PCIe ルート競合を回避し
 * ワイヤ速度 100%・残り 95% の SM を main stream の dp4a / shared_expert へ完全解放）。 */
__global__ void k_direct_uva_copy(
    const int32_t* __restrict__ d_meta,
    const uint8_t* __restrict__ shm_base,
    uint8_t* __restrict__ stage_buf,
    int blocks,
    int job_offset,
    int64_t shm_stride,
    int64_t stage_stride,
    int64_t expert_bytes
) {
    int nj = d_meta[0];
    int active = nj - job_offset;
    if (active <= 0) return;
    if (active > blocks) active = blocks;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t gstride = (int64_t)gridDim.x * blockDim.x;
    int64_t bstep = (int64_t)blockDim.x;
    for (int b = 0; b < active; ++b) {
        int key = d_meta[1 + b];
        int dst_row = d_meta[1 + blocks + b];
        if (key < 0 || dst_row < 0) continue;
        const uint8_t* src = shm_base + (int64_t)key * shm_stride;
        uint8_t* dst = stage_buf + (int64_t)dst_row * stage_stride;
        if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
            int64_t n16 = expert_bytes >> 4;
            int64_t chunk = (n16 + gridDim.x - 1) / gridDim.x;
            int64_t lo = (int64_t)blockIdx.x * chunk;
            int64_t hi = lo + chunk;
            if (hi > n16) hi = n16;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            int64_t i = lo + (int64_t)threadIdx.x;
            for (; i + 3 * bstep < hi; i += 4 * bstep) {
                uint4 v0 = ld_cs_v4_u32(s16 + i);
                uint4 v1 = ld_cs_v4_u32(s16 + i + bstep);
                uint4 v2 = ld_cs_v4_u32(s16 + i + 2 * bstep);
                uint4 v3 = ld_cs_v4_u32(s16 + i + 3 * bstep);
                d16[i] = v0;
                d16[i + bstep] = v1;
                d16[i + 2 * bstep] = v2;
                d16[i + 3 * bstep] = v3;
            }
            for (; i < hi; i += bstep) {
                d16[i] = ld_cs_v4_u32(s16 + i);
            }
            int64_t tail = n16 << 4;
            for (int64_t k = tail + tid; k < expert_bytes; k += gstride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else if (((uintptr_t)src & 15) == 0 && ((uintptr_t)dst & 3) == 0) {
            int64_t n16 = expert_bytes >> 4;
            int64_t chunk = (n16 + gridDim.x - 1) / gridDim.x;
            int64_t lo = (int64_t)blockIdx.x * chunk;
            int64_t hi = lo + chunk;
            if (hi > n16) hi = n16;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
            int64_t i = lo + (int64_t)threadIdx.x;
            for (; i + 3 * bstep < hi; i += 4 * bstep) {
                uint4 v0 = ld_cs_v4_u32(s16 + i);
                uint4 v1 = ld_cs_v4_u32(s16 + i + bstep);
                uint4 v2 = ld_cs_v4_u32(s16 + i + 2 * bstep);
                uint4 v3 = ld_cs_v4_u32(s16 + i + 3 * bstep);
                int64_t o0 = i << 2, o1 = (i + bstep) << 2, o2 = (i + 2 * bstep) << 2, o3 = (i + 3 * bstep) << 2;
                d4[o0] = v0.x; d4[o0 + 1] = v0.y; d4[o0 + 2] = v0.z; d4[o0 + 3] = v0.w;
                d4[o1] = v1.x; d4[o1 + 1] = v1.y; d4[o1 + 2] = v1.z; d4[o1 + 3] = v1.w;
                d4[o2] = v2.x; d4[o2 + 1] = v2.y; d4[o2 + 2] = v2.z; d4[o2 + 3] = v2.w;
                d4[o3] = v3.x; d4[o3 + 1] = v3.y; d4[o3 + 2] = v3.z; d4[o3 + 3] = v3.w;
            }
            for (; i < hi; i += bstep) {
                uint4 v = ld_cs_v4_u32(s16 + i);
                int64_t o = i << 2;
                d4[o] = v.x; d4[o + 1] = v.y; d4[o + 2] = v.z; d4[o + 3] = v.w;
            }
            int64_t tail = n16 << 4;
            for (int64_t k = tail + tid; k < expert_bytes; k += gstride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else if ((((uintptr_t)src | (uintptr_t)dst) & 3) == 0) {
            int64_t n4 = expert_bytes >> 2;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
            int64_t i = tid;
            for (; i + 3 * gstride < n4; i += 4 * gstride) {
                uint32_t v0 = ld_cv_u32(s4 + i);
                uint32_t v1 = ld_cv_u32(s4 + i + gstride);
                uint32_t v2 = ld_cv_u32(s4 + i + 2 * gstride);
                uint32_t v3 = ld_cv_u32(s4 + i + 3 * gstride);
                d4[i] = v0;
                d4[i + gstride] = v1;
                d4[i + 2 * gstride] = v2;
                d4[i + 3 * gstride] = v3;
            }
            for (; i < n4; i += gstride) {
                d4[i] = ld_cv_u32(s4 + i);
            }
            int64_t tail = n4 << 2;
            for (int64_t k = tail + tid; k < expert_bytes; k += gstride) {
                dst[k] = ld_cv_u8(src + k);
            }
        } else {
            for (int64_t i = tid; i < expert_bytes; i += gstride) {
                dst[i] = ld_cv_u8(src + i);
            }
        }
    }
}

extern "C" int vt_direct_uva_stage_run(
    const void* ids, const void* slots_l, const void* row_table, const void* all_globals,
    const void* shm_base, void* d_loaded_n, void* h_loaded_n, void* h_loaded_meta, void* err_ptr,
    void* stage_meta, void* stage_buf, void* stage_glob, void* stage_blk_row,
    void* stage_blk_tok, void* stage_blk_pair,
    int layer, int rows, int blocks, int job_offset, int vram_cache_slots, int pool_size, int record_loads, int flush_host,
    int64_t shm_stride, int64_t stage_stride, int64_t expert_bytes, void* stream_ptr
) {
    if (blocks <= 0 || expert_bytes <= 0) return 0;
    if (rows < 1 || rows > 12) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_direct_uva_plan<<<1, 128, 0, stream>>>(
        reinterpret_cast<const int64_t*>(ids),
        reinterpret_cast<const int64_t*>(slots_l),
        reinterpret_cast<const int64_t*>(row_table),
        reinterpret_cast<const float*>(all_globals),
        reinterpret_cast<int32_t*>(d_loaded_n),
        reinterpret_cast<int32_t*>(h_loaded_n),
        reinterpret_cast<int32_t*>(h_loaded_meta),
        reinterpret_cast<int32_t*>(err_ptr),
        reinterpret_cast<int32_t*>(stage_meta),
        reinterpret_cast<float*>(stage_glob),
        reinterpret_cast<int64_t*>(stage_blk_row),
        reinterpret_cast<int32_t*>(stage_blk_tok),
        reinterpret_cast<int64_t*>(stage_blk_pair),
        layer, rows, blocks, job_offset, vram_cache_slots, pool_size, record_loads, flush_host
    );
    k_direct_uva_copy<<<4, 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(stage_meta),
        reinterpret_cast<const uint8_t*>(shm_base),
        reinterpret_cast<uint8_t*>(stage_buf),
        blocks, job_offset, shm_stride, stage_stride, expert_bytes
    );
    return (int)cudaGetLastError();
}

__global__ void k_hs_copy_sys(
    const int16_t* __restrict__ resp_ptr, const int32_t* __restrict__ mask_ptr,
    int16_t* __restrict__ pairs_ptr, int H
) {
    int p = blockIdx.x;
    __shared__ int s_active;
    if (threadIdx.x == 0) {
        s_active = *(const volatile int32_t*)(mask_ptr + p);
    }
    __syncthreads();
    if (s_active == 0) return;
    const int16_t* src = resp_ptr + (int64_t)p * H;
    int16_t* dst = pairs_ptr + (int64_t)p * H;
    if ((H & 7) == 0 && ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0)) {
        int n8 = H >> 3;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            d16[i] = ld_cv_v4_u32(s16 + i);
        }
    } else {
        const volatile int16_t* vsrc = reinterpret_cast<const volatile int16_t*>(src);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = vsrc[i];
        }
    }
}

__global__ void k_hs_hint_sys(
    const int64_t* __restrict__ ids_ptr, int32_t* __restrict__ hint_ptr,
    int32_t* __restrict__ seq_ptr, int layer, int n
) {
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        hint_ptr[3 + i] = (int32_t)ids_ptr[i];
    }
    if (tid == 0) {
        hint_ptr[1] = layer;
        hint_ptr[2] = n;
    }
    __syncthreads();
    if (tid == 0) {
        int seq = *seq_ptr + 1;
        *seq_ptr = seq;
        __threadfence_system();
        st_rel_sys_i32(hint_ptr, seq);
    }
}

extern "C" int vt_hs_publish_sys_run(
    const void* ids_ptr, const void* x_ptr, void* req_ids_ptr, void* req_x_ptr,
    void* req_ptr, void* seq_ptr, int layer, int rows, int H, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_publish_sys<<<1, 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(ids_ptr), reinterpret_cast<const int16_t*>(x_ptr),
        reinterpret_cast<int32_t*>(req_ids_ptr), reinterpret_cast<int16_t*>(req_x_ptr),
        reinterpret_cast<int32_t*>(req_ptr), reinterpret_cast<int32_t*>(seq_ptr),
        layer, rows, H
    );
    return (int)cudaGetLastError();
}

extern "C" int vt_hs_wait_sys_run(void* done_ptr, const void* seq_ptr, void* err_ptr, int limit, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_wait_sys<<<1, 1, 0, stream>>>(
        reinterpret_cast<int*>(done_ptr),
        reinterpret_cast<const int*>(seq_ptr),
        reinterpret_cast<int*>(err_ptr),
        limit
    );
    return (int)cudaGetLastError();
}

extern "C" int vt_hs_copy_sys_run(const void* resp_ptr, const void* mask_ptr, void* pairs_ptr, int n, int H, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_copy_sys<<<n, 256, 0, stream>>>(
        reinterpret_cast<const int16_t*>(resp_ptr),
        reinterpret_cast<const int32_t*>(mask_ptr),
        reinterpret_cast<int16_t*>(pairs_ptr),
        H
    );
    return (int)cudaGetLastError();
}

extern "C" int vt_hs_hint_sys_run(const void* ids_ptr, void* hint_ptr, void* seq_ptr, int layer, int n, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_hint_sys<<<1, 128, 0, stream>>>(
        reinterpret_cast<const int64_t*>(ids_ptr),
        reinterpret_cast<int32_t*>(hint_ptr),
        reinterpret_cast<int32_t*>(seq_ptr),
        layer, n
    );
    return (int)cudaGetLastError();
}

/* ---- Dense FP8 (E4M3 block128) W8A16 GEMV kernel（1 <= M <= 8, K % 4 == 0: 32-lane full-warp, 4 rows/block） ---- */

template <int MAX_M, bool OUT_F32>
__global__ void k_fp8_gemv_w32(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scale,
    void* __restrict__ out,
    int M, int N, int K, int scale_stride
) {
    __shared__ int8_t s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_smem_luts(s_e2m1, s_e4m3);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 4 + warp;
    if (o >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint8_t* w_row = codes + (int64_t)o * K;
    const __nv_bfloat16* s_row = scale + (int64_t)(o >> 7) * scale_stride;
    int num_k128 = (K + 127) >> 7;

    for (int b128 = 0; b128 < num_k128; ++b128) {
        int k_base = (b128 << 7) + (lane << 2);
        if (k_base < K) {
            float sc = __bfloat162float(__ldg(s_row + b128));
            uint32_t c = __ldg(reinterpret_cast<const uint32_t*>(w_row + k_base));
            float w0 = s_e4m3[c & 0xFFu] * sc;
            float w1 = s_e4m3[(c >> 8) & 0xFFu] * sc;
            float w2 = s_e4m3[(c >> 16) & 0xFFu] * sc;
            float w3 = s_e4m3[(c >> 24) & 0xFFu] * sc;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)m * K + k_base);
                    float2 f0 = __bfloat1622float2(__ldg(xp));
                    float2 f1 = __bfloat1622float2(__ldg(xp + 1));
                    acc[m] = fmaf(f0.x, w0, acc[m]);
                    acc[m] = fmaf(f0.y, w1, acc[m]);
                    acc[m] = fmaf(f1.x, w2, acc[m]);
                    acc[m] = fmaf(f1.y, w3, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                if (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = v;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(v);
            }
        }
    }
}

/* ---- Dense FP8 (E4M3 block128) W8A16 GEMV 高速経路（E-H33: 16-lane/row, 8 rows/block, uint2 codes + uint4 x） ---- */

template <int FIXED_M, bool OUT_F32>
__global__ void k_fp8_gemv_w16_u2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scale,
    void* __restrict__ out,
    int M, int N, int K, int scale_stride
) {
    __shared__ float s_e4m3[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        s_e4m3[i] = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                                : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    }
    __syncthreads();

    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o = blockIdx.x * 8 + half_warp;
    if (o >= N) return;

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    const uint8_t* w_row = codes + (int64_t)o * K;
    const __nv_bfloat16* s_row = scale + (int64_t)(o >> 7) * scale_stride;
    int num_k128 = (K + 127) >> 7;

    for (int b128 = 0; b128 < num_k128; ++b128) {
        int k_base = (b128 << 7) + (lane << 3);
        if (k_base >= K) continue;
        float sc = __bfloat162float(__ldg(s_row + b128));
        uint2 c = __ldg(reinterpret_cast<const uint2*>(w_row + k_base));
        uint32_t c0 = c.x;
        uint32_t c1 = c.y;
        float w0 = s_e4m3[c0 & 0xFFu] * sc;
        float w1 = s_e4m3[(c0 >> 8) & 0xFFu] * sc;
        float w2 = s_e4m3[(c0 >> 16) & 0xFFu] * sc;
        float w3 = s_e4m3[(c0 >> 24) & 0xFFu] * sc;
        float w4 = s_e4m3[c1 & 0xFFu] * sc;
        float w5 = s_e4m3[(c1 >> 8) & 0xFFu] * sc;
        float w6 = s_e4m3[(c1 >> 16) & 0xFFu] * sc;
        float w7 = s_e4m3[(c1 >> 24) & 0xFFu] * sc;

        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_base));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(f0.x, w0, acc[m]);
                acc[m] = fmaf(f0.y, w1, acc[m]);
                acc[m] = fmaf(f1.x, w2, acc[m]);
                acc[m] = fmaf(f1.y, w3, acc[m]);
                acc[m] = fmaf(f2.x, w4, acc[m]);
                acc[m] = fmaf(f2.y, w5, acc[m]);
                acc[m] = fmaf(f3.x, w6, acc[m]);
                acc[m] = fmaf(f3.y, w7, acc[m]);
            }
        }
    }

    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(hmask, v, 8, 16);
            v += __shfl_down_sync(hmask, v, 4, 16);
            v += __shfl_down_sync(hmask, v, 2, 16);
            v += __shfl_down_sync(hmask, v, 1, 16);
            if (lane == 0) {
                if (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = v;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(v);
            }
        }
    }
}

/* ---- E-H39d: Dense FP8 2-row/half-warp GEMV（x ロード・scale ロードを 2 出力行で共有＋block128 単位の遅延 scale 乗算） ---- */

template <int FIXED_M, bool OUT_F32>
__global__ void k_fp8_gemv_w16_r2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scale,
    void* __restrict__ out,
    int M, int N, int K, int scale_stride
) {
    __shared__ float s_e4m3[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        s_e4m3[i] = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                                : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    }
    __syncthreads();

    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o0 = (blockIdx.x * 8 + half_warp) << 1;
    if (o0 >= N) return;
    int o1 = o0 + 1;
    bool has_o1 = (o1 < N);

    float acc0[FIXED_M];
    float acc1[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const uint8_t* w_row0 = codes + (int64_t)o0 * K;
    const uint8_t* w_row1 = has_o1 ? (codes + (int64_t)o1 * K) : w_row0;
    /* o0 は偶数なので (o0 >> 7) == (o1 >> 7) で scale 行を完全共有できる */
    const __nv_bfloat16* s_row = scale + (int64_t)(o0 >> 7) * scale_stride;
    int num_k128 = (K + 127) >> 7;

    for (int b128 = 0; b128 < num_k128; ++b128) {
        int k_base = (b128 << 7) + (lane << 3);
        if (k_base >= K) continue;
        float sc = __bfloat162float(__ldg(s_row + b128));
        uint2 ca = __ldg(reinterpret_cast<const uint2*>(w_row0 + k_base));
        uint2 cb = __ldg(reinterpret_cast<const uint2*>(w_row1 + k_base));
        uint32_t a0 = ca.x, a1 = ca.y;
        uint32_t b0 = cb.x, b1 = cb.y;
        float wa0 = s_e4m3[a0 & 0xFFu] * sc;
        float wa1 = s_e4m3[(a0 >> 8) & 0xFFu] * sc;
        float wa2 = s_e4m3[(a0 >> 16) & 0xFFu] * sc;
        float wa3 = s_e4m3[(a0 >> 24) & 0xFFu] * sc;
        float wa4 = s_e4m3[a1 & 0xFFu] * sc;
        float wa5 = s_e4m3[(a1 >> 8) & 0xFFu] * sc;
        float wa6 = s_e4m3[(a1 >> 16) & 0xFFu] * sc;
        float wa7 = s_e4m3[(a1 >> 24) & 0xFFu] * sc;
        float wb0 = s_e4m3[b0 & 0xFFu] * sc;
        float wb1 = s_e4m3[(b0 >> 8) & 0xFFu] * sc;
        float wb2 = s_e4m3[(b0 >> 16) & 0xFFu] * sc;
        float wb3 = s_e4m3[(b0 >> 24) & 0xFFu] * sc;
        float wb4 = s_e4m3[b1 & 0xFFu] * sc;
        float wb5 = s_e4m3[(b1 >> 8) & 0xFFu] * sc;
        float wb6 = s_e4m3[(b1 >> 16) & 0xFFu] * sc;
        float wb7 = s_e4m3[(b1 >> 24) & 0xFFu] * sc;

        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 3 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_base));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc0[m] = fmaf(f0.x, wa0, acc0[m]);
                acc0[m] = fmaf(f0.y, wa1, acc0[m]);
                acc0[m] = fmaf(f1.x, wa2, acc0[m]);
                acc0[m] = fmaf(f1.y, wa3, acc0[m]);
                acc0[m] = fmaf(f2.x, wa4, acc0[m]);
                acc0[m] = fmaf(f2.y, wa5, acc0[m]);
                acc0[m] = fmaf(f3.x, wa6, acc0[m]);
                acc0[m] = fmaf(f3.y, wa7, acc0[m]);

                acc1[m] = fmaf(f0.x, wb0, acc1[m]);
                acc1[m] = fmaf(f0.y, wb1, acc1[m]);
                acc1[m] = fmaf(f1.x, wb2, acc1[m]);
                acc1[m] = fmaf(f1.y, wb3, acc1[m]);
                acc1[m] = fmaf(f2.x, wb4, acc1[m]);
                acc1[m] = fmaf(f2.y, wb5, acc1[m]);
                acc1[m] = fmaf(f3.x, wb6, acc1[m]);
                acc1[m] = fmaf(f3.y, wb7, acc1[m]);
            }
        }
    }

    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 3 || FIXED_M == 4 || m < M) {
            float v0 = acc0[m];
            v0 += __shfl_down_sync(hmask, v0, 8, 16);
            v0 += __shfl_down_sync(hmask, v0, 4, 16);
            v0 += __shfl_down_sync(hmask, v0, 2, 16);
            v0 += __shfl_down_sync(hmask, v0, 1, 16);
            float v1 = acc1[m];
            v1 += __shfl_down_sync(hmask, v1, 8, 16);
            v1 += __shfl_down_sync(hmask, v1, 4, 16);
            v1 += __shfl_down_sync(hmask, v1, 2, 16);
            v1 += __shfl_down_sync(hmask, v1, 1, 16);
            if (lane == 0) {
                if (OUT_F32) {
                    reinterpret_cast<float*>(out)[(int64_t)m * N + o0] = v0;
                    if (has_o1) reinterpret_cast<float*>(out)[(int64_t)m * N + o1] = v1;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o0] = __float2bfloat16(v0);
                    if (has_o1) reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o1] = __float2bfloat16(v1);
                }
            }
        }
    }
}

/* ---- Dense FP8 small-N large-K split-K kernel（E-H33: N <= 128, K >= 1024, K%128==0, 例: hc_mix.down [32, 8192]） ---- */
/* 1 block = 1 output row, 256 threads = 16 half-warps splitting K; 各 half-warp が 16-lane uint2/uint4 で並列計算→SMEM 集約 */

template <int FIXED_M, bool OUT_F32>
__global__ void k_fp8_gemv_smalln_sk(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scale,
    void* __restrict__ out,
    int M, int N, int K, int scale_stride
) {
    __shared__ float s_e4m3[256];
    __shared__ float s_part[16 * FIXED_M];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        s_e4m3[i] = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                                : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    }
    __syncthreads();

    int o = blockIdx.x;
    if (o >= N) return;
    int hw = threadIdx.x >> 4;   // 0..15
    int lane = threadIdx.x & 15; // 0..15

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    const uint8_t* w_row = codes + (int64_t)o * K;
    const __nv_bfloat16* s_row = scale + (int64_t)(o >> 7) * scale_stride;
    int num_k128 = K >> 7;

    for (int b128 = hw; b128 < num_k128; b128 += 16) {
        int k_base = (b128 << 7) + (lane << 3);
        float sc = __bfloat162float(__ldg(s_row + b128));
        uint2 c = __ldg(reinterpret_cast<const uint2*>(w_row + k_base));
        uint32_t c0 = c.x;
        uint32_t c1 = c.y;
        float w0 = s_e4m3[c0 & 0xFFu] * sc;
        float w1 = s_e4m3[(c0 >> 8) & 0xFFu] * sc;
        float w2 = s_e4m3[(c0 >> 16) & 0xFFu] * sc;
        float w3 = s_e4m3[(c0 >> 24) & 0xFFu] * sc;
        float w4 = s_e4m3[c1 & 0xFFu] * sc;
        float w5 = s_e4m3[(c1 >> 8) & 0xFFu] * sc;
        float w6 = s_e4m3[(c1 >> 16) & 0xFFu] * sc;
        float w7 = s_e4m3[(c1 >> 24) & 0xFFu] * sc;

        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_base));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(f0.x, w0, acc[m]);
                acc[m] = fmaf(f0.y, w1, acc[m]);
                acc[m] = fmaf(f1.x, w2, acc[m]);
                acc[m] = fmaf(f1.y, w3, acc[m]);
                acc[m] = fmaf(f2.x, w4, acc[m]);
                acc[m] = fmaf(f2.y, w5, acc[m]);
                acc[m] = fmaf(f3.x, w6, acc[m]);
                acc[m] = fmaf(f3.y, w7, acc[m]);
            }
        }
    }

    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(hmask, v, 8, 16);
            v += __shfl_down_sync(hmask, v, 4, 16);
            v += __shfl_down_sync(hmask, v, 2, 16);
            v += __shfl_down_sync(hmask, v, 1, 16);
            if (lane == 0) s_part[m * 16 + hw] = v;
        }
    }
    __syncthreads();
    if (hw == 0) {
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                float v = s_part[m * 16 + lane];
                v += __shfl_down_sync(0x0000FFFFu, v, 8, 16);
                v += __shfl_down_sync(0x0000FFFFu, v, 4, 16);
                v += __shfl_down_sync(0x0000FFFFu, v, 2, 16);
                v += __shfl_down_sync(0x0000FFFFu, v, 1, 16);
                if (lane == 0) {
                    if (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = v;
                    else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(v);
                }
            }
        }
    }
}

extern "C" int vt_fp8_linear_run(
    const void* x_bf16, const uint8_t* codes, const void* scale_bf16, void* out,
    int M, int N, int K, int scale_stride, int out_f32, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 3) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* sc = reinterpret_cast<const __nv_bfloat16*>(scale_bf16);
    bool aligned_u2_k8 = (K & 7) == 0 && (((uintptr_t)x_bf16 & 15) == 0) && (((uintptr_t)codes & 7) == 0);
    bool aligned_u2_k128 = (K & 127) == 0 && aligned_u2_k8;
    if (aligned_u2_k128 && N < 512 && K >= 1024) {
        if (M == 1) {
            if (out_f32) k_fp8_gemv_smalln_sk<1, true><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_smalln_sk<1, false><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else if (M == 4) {
            if (out_f32) k_fp8_gemv_smalln_sk<4, true><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_smalln_sk<4, false><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else if (M < 4) {
            if (out_f32) k_fp8_gemv_smalln_sk<3, true><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_smalln_sk<3, false><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else {
            if (out_f32) k_fp8_gemv_smalln_sk<8, true><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_smalln_sk<8, false><<<N, 256, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        }
        return (int)cudaGetLastError();
    }
    if (aligned_u2_k8 && N >= 512 && (M == 3 || M == 4)) {
        int gn16 = (N + 15) >> 4;
        if (M == 4) {
            if (out_f32) k_fp8_gemv_w16_r2<4, true><<<gn16, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_r2<4, false><<<gn16, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else {
            if (out_f32) k_fp8_gemv_w16_r2<3, true><<<gn16, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_r2<3, false><<<gn16, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        }
        return (int)cudaGetLastError();
    }
    if (aligned_u2_k8 && N >= 128) {
        int gn8 = (N + 7) >> 3;
        if (M == 1) {
            if (out_f32) k_fp8_gemv_w16_u2<1, true><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_u2<1, false><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else if (M == 4) {
            if (out_f32) k_fp8_gemv_w16_u2<4, true><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_u2<4, false><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else if (M < 4) {
            if (out_f32) k_fp8_gemv_w16_u2<3, true><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_u2<3, false><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        } else {
            if (out_f32) k_fp8_gemv_w16_u2<8, true><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
            else         k_fp8_gemv_w16_u2<8, false><<<gn8, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        }
        return (int)cudaGetLastError();
    }
    int gn = (N + 3) >> 2;
    if (M <= 4) {
        if (out_f32) k_fp8_gemv_w32<4, true><<<gn, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        else         k_fp8_gemv_w32<4, false><<<gn, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
    } else {
        if (out_f32) k_fp8_gemv_w32<8, true><<<gn, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
        else         k_fp8_gemv_w32<8, false><<<gn, 128, 0, stream>>>(x, codes, sc, out, M, N, K, scale_stride);
    }
    return (int)cudaGetLastError();
}

/* ---- Prefill 向け高速 FP8 (E4M3 block128) → BF16 一括復元（cuBLAS BF16 Tensor Core 入力用） ---- */

__global__ void k_fp8_dequant_bf16(
    const uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int scale_stride
) {
    __shared__ int8_t s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_smem_luts(s_e2m1, s_e4m3);

    int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total4 = ((int64_t)N * K) >> 2;
    if (idx4 >= total4) return;
    int64_t elem = idx4 << 2;
    int row = (int)(elem / K);
    int col = (int)(elem - (int64_t)row * K);
    float sc = __bfloat162float(__ldg(scale + (int64_t)(row >> 7) * scale_stride + (col >> 7)));
    uint32_t c = __ldg(reinterpret_cast<const uint32_t*>(codes + elem));
    __nv_bfloat162 p0 = __floats2bfloat162_rn(s_e4m3[c & 0xFFu] * sc, s_e4m3[(c >> 8) & 0xFFu] * sc);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(s_e4m3[(c >> 16) & 0xFFu] * sc, s_e4m3[(c >> 24) & 0xFFu] * sc);
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + elem);
    dst[0] = p0;
    dst[1] = p1;
}

extern "C" int vt_fp8_dequant_bf16_run(
    const uint8_t* codes, const void* scale_bf16, void* out_bf16,
    int N, int K, int scale_stride, void* stream_ptr
) {
    if ((K & 3) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t total4 = ((int64_t)N * K) >> 2;
    int grid = (int)((total4 + 255) >> 8);
    k_fp8_dequant_bf16<<<grid, 256, 0, stream>>>(
        codes, reinterpret_cast<const __nv_bfloat16*>(scale_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), N, K, scale_stride
    );
    return (int)cudaGetLastError();
}

/* ---- D1: GDN 検証 block (n <= 8, kd=128, vd % 32 == 0) 融合再帰＋位置別状態書出し kernel ----
 * 従来の 4 回逐次 FLA recurrent（S を 4 回読み書き）を 1 回の kernel へ統合（S の読込み 1 回、レジスタ上で n step 更新）。
 */
__global__ void k_gdn_recur_capture_kd128(
    const __nv_bfloat16* __restrict__ q,    /* [n, kh, 128] */
    const __nv_bfloat16* __restrict__ k,    /* [n, kh, 128] */
    const __nv_bfloat16* __restrict__ v,    /* [n, vh, vd] */
    const float* __restrict__ g,            /* [n, vh] */
    const float* __restrict__ beta,         /* [n, vh] */
    const float* __restrict__ s_in,         /* [vh, 128, vd] */
    __nv_bfloat16* __restrict__ u_out,      /* [n, vh, vd] */
    float* __restrict__ s_out,              /* [n, vh, 128, vd] */
    int n, int kh, int vh, int vd, float scale
) {
    int h = blockIdx.x;
    int v_col = blockIdx.y * 32 + (threadIdx.x & 31);
    int ty = threadIdx.x >> 5;  /* 0..3: handles k = ty*32 .. ty*32+31 */
    int tx = threadIdx.x & 31;
    int kh_idx = h / (vh / kh);

    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float red[4][32];

    float s[32];
    const float* s_base = s_in + ((int64_t)h * 128 * vd) + v_col;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s[i] = s_base[(int64_t)(ty * 32 + i) * vd];
    }

    for (int t = 0; t < n; ++t) {
        int k_idx = threadIdx.x;  /* 0..127 */
        sk[k_idx] = __bfloat162float(k[((int64_t)t * kh + kh_idx) * 128 + k_idx]);
        sq[k_idx] = __bfloat162float(q[((int64_t)t * kh + kh_idx) * 128 + k_idx]) * scale;
        __syncthreads();

        float decay = expf(g[t * vh + h]);
        float pred_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] *= decay;
            pred_part += sk[ty * 32 + i] * s[i];
        }
        red[ty][tx] = pred_part;
        __syncthreads();

        float pred = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
        float v_val = __bfloat162float(v[((int64_t)t * vh + h) * vd + v_col]);
        float delta = beta[t * vh + h] * (v_val - pred);

        float* dst_s = s_out + (((int64_t)t * vh + h) * 128 * vd) + v_col;
        float o_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float ns = s[i] + sk[ty * 32 + i] * delta;
            s[i] = ns;
            dst_s[(int64_t)(ty * 32 + i) * vd] = ns;
            o_part += sq[ty * 32 + i] * ns;
        }
        red[ty][tx] = o_part;
        __syncthreads();

        if (ty == 0) {
            float o = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
            u_out[((int64_t)t * vh + h) * vd + v_col] = __float2bfloat16(o);
        }
        __syncthreads();
    }
}

extern "C" int vt_gdn_recur_capture_run(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, const float* s_in,
    void* u_out_bf16, float* s_out,
    int n, int kh, int vh, int kd, int vd, float scale, void* stream_ptr
) {
    if (kd != 128 || (vd & 31) != 0 || n < 1 || n > 16) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(vh, vd >> 5);
    k_gdn_recur_capture_kd128<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, s_in,
        reinterpret_cast<__nv_bfloat16*>(u_out_bf16), s_out,
        n, kh, vh, vd, scale
    );
    return (int)cudaGetLastError();
}

/* ---------- E-H26: CUDA Graph 対応の PCIe-share ベクトル化 staging コピー ----------
 *
 * `verify_whole` の CUDA Graph 内では host が `ids` を読んで `cudaMemcpyAsync` できないため、
 * `device_plan` + `gpu_only` が確定した有効ブロック（`blk_tok[b * 16] >= 0`）だけを
 * pinned host UVA（`uva_base + off_dev[key]`）から VRAM の既存 staging buffer（`stage_buf[b]`）へ
 * コアレスド一括コピーし、直後の `__dp4a` が VRAM 帯域（204 GB/s）で読めるようにする。
 */
__global__ void k_uva_stage_copy(
    const uint8_t* __restrict__ uva_base,
    const int64_t* __restrict__ off_dev,
    const float* __restrict__ glob_dev,
    const int64_t* __restrict__ blk_row,
    const int32_t* __restrict__ blk_tok,
    uint8_t* __restrict__ stage_buf,
    float* __restrict__ stage_glob,
    int64_t* __restrict__ stage_blk_row,
    int64_t expert_bytes
) {
    int b = blockIdx.x;
    if (blk_tok[b * 16] < 0) {
        if (blockIdx.y == 0 && threadIdx.x == 0) {
            stage_blk_row[b] = 0;
        }
        return;
    }
    int64_t key = blk_row[b];
    const uint8_t* src = uva_base + off_dev[key];
    uint8_t* dst = stage_buf + (int64_t)b * expert_bytes;
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        stage_blk_row[b] = b;
        stage_glob[b * 3 + 0] = glob_dev[key * 3 + 0];
        stage_glob[b * 3 + 1] = glob_dev[key * 3 + 1];
        stage_glob[b * 3 + 2] = glob_dev[key * 3 + 2];
    }
    int64_t tid = (int64_t)blockIdx.y * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.y * blockDim.x;
    if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
        int64_t n16 = expert_bytes >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < n16; i += stride) {
            d16[i] = s16[i];
        }
        int64_t tail = n16 << 4;
        for (int64_t i = tail + tid; i < expert_bytes; i += stride) {
            dst[i] = src[i];
        }
    } else if ((((uintptr_t)src | (uintptr_t)dst) & 3) == 0) {
        int64_t n4 = expert_bytes >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        int64_t i = tid;
        for (; i + 3 * stride < n4; i += 4 * stride) {
            uint32_t v0 = s4[i];
            uint32_t v1 = s4[i + stride];
            uint32_t v2 = s4[i + 2 * stride];
            uint32_t v3 = s4[i + 3 * stride];
            d4[i] = v0;
            d4[i + stride] = v1;
            d4[i + 2 * stride] = v2;
            d4[i + 3 * stride] = v3;
        }
        for (; i < n4; i += stride) {
            d4[i] = s4[i];
        }
        int64_t tail = n4 << 2;
        for (int64_t j = tail + tid; j < expert_bytes; j += stride) {
            dst[j] = src[j];
        }
    } else {
        for (int64_t i = tid; i < expert_bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

extern "C" int vt_uva_stage_copy_run(
    const void* uva_base, const int64_t* off_dev, const float* glob_dev,
    const int64_t* blk_row, const int32_t* blk_tok,
    void* stage_buf, float* stage_glob, int64_t* stage_blk_row,
    int blocks, int64_t expert_bytes, void* stream_ptr
) {
    if (blocks <= 0 || expert_bytes <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int chunks = expert_bytes >= 65536 ? 32 : 4;
    dim3 grid(blocks, chunks);
    k_uva_stage_copy<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(uva_base),
        off_dev, glob_dev, blk_row, blk_tok,
        reinterpret_cast<uint8_t*>(stage_buf), stage_glob, stage_blk_row,
        expert_bytes
    );
    return (int)cudaGetLastError();
}

/* ---------- E-H27b / E-H39a: Verify GPU 側融合 device_plan（並列 512 走査＋tier_rows/gpu_only 融合） ---------- */

__global__ void k_device_plan_v2(
    const int64_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ slots,
    const int64_t* __restrict__ row_table,
    int64_t* __restrict__ blk_row,
    int32_t* __restrict__ blk_tok,
    int64_t* __restrict__ blk_pair,
    int32_t* __restrict__ slot_index,
    int32_t* __restrict__ pair_tok,
    int64_t* __restrict__ pair_row,
    float* __restrict__ folded,
    int64_t* __restrict__ n_blocks_out,
    int64_t* __restrict__ experts_out,
    int N, int gpu_only_flag
) {
    constexpr int TOPK = 10;
    constexpr int BM = 16;
    constexpr int E = 512;
    int pairs = N * TOPK;
    int tid = threadIdx.x;

    __shared__ int s_ids[160];
    __shared__ float s_w[160];
    __shared__ uint8_t s_live[160];
    __shared__ uint8_t s_present[E];
    __shared__ int s_rank[E];
    __shared__ int64_t s_erow[E];
    __shared__ int s_warp_tot[4];

    for (int i = tid; i < E; i += blockDim.x) {
        s_present[i] = 0;
    }
    for (int i = tid; i < pairs; i += blockDim.x) {
        s_ids[i] = (int)ids[i];
        s_w[i] = weights[i];
    }
    for (int i = tid; i < pairs * BM; i += blockDim.x) {
        blk_tok[i] = -1;
        blk_pair[i] = -1;
    }
    __syncthreads();

    /* 1. live 判定・FP64 畳み・pair_tok / pair_row */
    for (int pid = tid; pid < pairs; pid += blockDim.x) {
        int tok = pid / TOPK;
        int lane = pid % TOPK;
        int e = s_ids[pid];
        int dup = 0;
        for (int q = 0; q < lane; ++q) {
            if (s_ids[tok * TOPK + q] == e) { dup = 1; break; }
        }
        uint8_t lv = dup ? 0 : 1;
        s_live[pid] = lv;
        if (lv) {
            double acc = 0.0;
            for (int t = 0; t < TOPK; ++t) {
                if (s_ids[tok * TOPK + t] == e) acc += (double)s_w[tok * TOPK + t];
            }
            folded[pid] = (float)acc;
            pair_tok[pid] = tok;
            int64_t sl = slots[e];
            int64_t r = (row_table != nullptr) ? ((sl >= 0) ? row_table[sl] : -1) : sl;
            pair_row[pid] = (r > 0) ? r : 0;
            s_present[e] = 1;
        } else {
            folded[pid] = 0.0f;
            pair_tok[pid] = -1;
            pair_row[pid] = 0;
        }
    }

    /* 2. token ごとの安定 argsort（slot_index） */
    if (tid < N) {
        int ord[TOPK];
        int base = tid * TOPK;
        for (int i = 0; i < TOPK; ++i) ord[i] = i;
        for (int i = 1; i < TOPK; ++i) {
            int key_i = ord[i];
            int key_v = s_ids[base + key_i];
            int j = i - 1;
            while (j >= 0 && s_ids[base + ord[j]] > key_v) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = key_i;
        }
        for (int i = 0; i < TOPK; ++i) slot_index[base + i] = ord[i];
    }
    __syncthreads();

    /* 3. present の 128-thread 並列 prefix sum（4 要素/thread）→ s_rank・experts_out・blk_row */
    int e0 = tid << 2;
    int p0 = (int)s_present[e0 + 0];
    int p1 = (int)s_present[e0 + 1];
    int p2 = (int)s_present[e0 + 2];
    int p3 = (int)s_present[e0 + 3];
    int my_cnt = p0 + p1 + p2 + p3;
    int lane = tid & 31;
    int warp = tid >> 5;
    int scan = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();

    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += s_warp_tot[w];
    int base_rank = w_off + scan - my_cnt;
    int cur = base_rank;
    int pvals[4] = {p0, p1, p2, p3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int e = e0 + k;
        if (pvals[k]) {
            s_rank[e] = cur;
            experts_out[cur] = e;
            int64_t sl = slots[e];
            int64_t r = (row_table != nullptr) ? ((sl >= 0) ? row_table[sl] : -1) : sl;
            s_erow[e] = r;
            blk_row[cur] = (r > 0) ? r : 0;
            ++cur;
        } else {
            s_rank[e] = 0;
            s_erow[e] = -1;
        }
    }
    int nb = s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
    if (tid == 0) *n_blocks_out = nb;
    for (int b = nb + tid; b < pairs; b += blockDim.x) {
        experts_out[b] = E;
        blk_row[b] = 0;
    }
    __syncthreads();

    /* 4. blk_pair / blk_tok 埋め（gpu_only_flag != 0 時は RAM 段 row < 0 を無効 -1 のまま飛ばす） */
    for (int pid = tid; pid < pairs; pid += blockDim.x) {
        if (!s_live[pid]) continue;
        int e = s_ids[pid];
        if (gpu_only_flag && s_erow[e] < 0) continue;
        int pos = 0;
        for (int q = 0; q < pid; ++q) {
            if (s_live[q] && s_ids[q] == e) ++pos;
        }
        int off = s_rank[e] * BM + pos;
        blk_pair[off] = pid;
        blk_tok[off] = pid / TOPK;
    }
}

extern "C" int vt_device_plan_v2_run(
    const int64_t* ids, const float* weights, const int64_t* slots, const int64_t* row_table,
    int64_t* blk_row, int32_t* blk_tok, int64_t* blk_pair, int32_t* slot_index,
    int32_t* pair_tok, int64_t* pair_row, float* folded, int64_t* n_blocks_out, int64_t* experts_out,
    int N, int gpu_only_flag, void* stream_ptr
) {
    if (N < 1 || N > 16) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_device_plan_v2<<<1, 128, 0, stream>>>(
        ids, weights, slots, row_table, blk_row, blk_tok, blk_pair, slot_index,
        pair_tok, pair_row, folded, n_blocks_out, experts_out, N, gpu_only_flag
    );
    return (int)cudaGetLastError();
}

extern "C" int vt_device_plan_run(
    const int64_t* ids, const float* weights, const int64_t* slots,
    int64_t* blk_row, int32_t* blk_tok, int64_t* blk_pair, int32_t* slot_index,
    int32_t* pair_tok, int64_t* pair_row, float* folded, int64_t* n_blocks_out, int64_t* experts_out,
    int N, void* stream_ptr
) {
    return vt_device_plan_v2_run(
        ids, weights, slots, nullptr, blk_row, blk_tok, blk_pair, slot_index,
        pair_tok, pair_row, folded, n_blocks_out, experts_out, N, 0, stream_ptr
    );
}

/* ---------- E-H39e: Drafter GQA Attention 融合カーネル（リングバッファ直接参照・有効長 n_rows のみ走査・CUDA Graph 対応） ---------- */

__global__ void k_drafter_gqa_attn(
    const float* __restrict__ q,          /* [n, heads, d] */
    const float* __restrict__ k_ring,     /* [window, kv_heads, d] */
    const float* __restrict__ v_ring,     /* [window, kv_heads, d] */
    const float* __restrict__ k_blk,      /* [n, kv_heads, d] */
    const float* __restrict__ v_blk,      /* [n, kv_heads, d] */
    const int64_t* __restrict__ lo_dev,   /* [1] */
    const int64_t* __restrict__ n_rows_dev, /* [1] */
    float* __restrict__ out,              /* [n, heads, d] */
    int n, int heads, int kv_heads, int window, int d, float scale
) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    if (qi >= n || h >= heads) return;
    int rep = heads / kv_heads;
    int kv_h = h / rep;
    int warp = threadIdx.x >> 5;  /* 0..7 (8 warps = 256 threads) */
    int lane = threadIdx.x & 31;  /* 0..31 */
    int d4 = d >> 2;              /* d is multiple of 32 -> d4 is multiple of 8 (max 64) */

    const float4* q4_ptr = reinterpret_cast<const float4*>(q + ((int64_t)qi * heads + h) * d);
    float4 q_r[2];
    float4 o_r[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int c4 = lane + (i << 5);
        q_r[i] = (c4 < d4) ? __ldg(q4_ptr + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_r[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    int n_rows = (int)n_rows_dev[0];
    int lo = (int)lo_dev[0];
    int total_k = n_rows + n;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int t = warp; t < total_k; t += 8) {
        const float4* k4_ptr;
        const float4* v4_ptr;
        if (t < n_rows) {
            int slot = (lo + t) % window;
            if (slot < 0) slot += window;
            int64_t base = ((int64_t)slot * kv_heads + kv_h) * d;
            k4_ptr = reinterpret_cast<const float4*>(k_ring + base);
            v4_ptr = reinterpret_cast<const float4*>(v_ring + base);
        } else {
            int64_t base = ((int64_t)(t - n_rows) * kv_heads + kv_h) * d;
            k4_ptr = reinterpret_cast<const float4*>(k_blk + base);
            v4_ptr = reinterpret_cast<const float4*>(v_blk + base);
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int c4 = lane + (i << 5);
            if (c4 < d4) {
                float4 kv = __ldg(k4_ptr + c4);
                dot = fmaf(q_r[i].x, kv.x, dot);
                dot = fmaf(q_r[i].y, kv.y, dot);
                dot = fmaf(q_r[i].z, kv.z, dot);
                dot = fmaf(q_r[i].w, kv.w, dot);
            }
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        float s = dot * scale;
        float m_new = fmaxf(m_val, s);
        float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int c4 = lane + (i << 5);
            if (c4 < d4) {
                float4 vv = __ldg(v4_ptr + c4);
                o_r[i].x = fmaf(p, vv.x, o_r[i].x * alpha);
                o_r[i].y = fmaf(p, vv.y, o_r[i].y * alpha);
                o_r[i].z = fmaf(p, vv.z, o_r[i].z * alpha);
                o_r[i].w = fmaf(p, vv.w, o_r[i].w * alpha);
            }
        }
        m_val = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8 * 256];
    if (lane == 0) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int c4 = lane + (i << 5);
        if (c4 < d4) {
            *reinterpret_cast<float4*>(s_o + warp * d + (c4 << 2)) = o_r[i];
        }
    }
    __syncthreads();

    /* 8 warp の結果を並列マージして out へ書出し */
    float m_max = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float ww[8];
    float l_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        ww[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_max) : 0.0f;
        l_sum += s_l[w] * ww[w];
    }
    float inv_l = 1.0f / l_sum;

    float* out_ptr = out + ((int64_t)qi * heads + h) * d;
    if (threadIdx.x < d) {
        int c = threadIdx.x;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(s_o[w * d + c], ww[w], acc);
        out_ptr[c] = acc * inv_l;
    }
}

extern "C" int vt_drafter_gqa_attn_run(
    const float* q, const float* k_ring, const float* v_ring,
    const float* k_blk, const float* v_blk,
    const int64_t* lo_dev, const int64_t* n_rows_dev,
    float* out, int n, int heads, int kv_heads, int window, int d, float scale, void* stream_ptr
) {
    if (n < 1 || heads < 1 || kv_heads < 1 || (heads % kv_heads) != 0 || d < 32 || d > 256 || (d & 31) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(n, heads);
    k_drafter_gqa_attn<<<grid, 256, 0, stream>>>(
        q, k_ring, v_ring, k_blk, v_blk, lo_dev, n_rows_dev, out,
        n, heads, kv_heads, window, d, scale
    );
    return (int)cudaGetLastError();
}

__global__ void k_silu_mul_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float sg = __bfloat162float(__float2bfloat16(g / (1.0f + expf(-g))));
    float u = __bfloat162float(up[i]);
    out[i] = __float2bfloat16(sg * u);
}

extern "C" int vt_silu_mul_bf16_run(const void* gate, const void* up, void* out, int64_t n, void* stream_ptr) {
    if (n <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (int)((n + 255) >> 8);
    k_silu_mul_bf16<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out),
        n
    );
    return (int)cudaGetLastError();
}

__global__ void k_mul_sigmoid_bf16(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ scalar_gate,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols
) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    float sg = 1.0f / (1.0f + expf(-scalar_gate[r]));
    int64_t idx = (int64_t)r * cols + c;
    out[idx] = __float2bfloat16(__bfloat162float(down[idx]) * sg);
}

extern "C" int vt_mul_sigmoid_bf16_run(const void* down, const float* scalar_gate, void* out, int rows, int cols, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid((cols + 255) >> 8, rows);
    k_mul_sigmoid_bf16<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(down),
        scalar_gate,
        reinterpret_cast<__nv_bfloat16*>(out),
        rows, cols
    );
    return (int)cudaGetLastError();
}

__global__ void k_rms_norm_w1_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w1,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols, float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (int64_t)r * cols;
    __nv_bfloat16* yr = out + (int64_t)r * cols;
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    /* warp reduction */
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, 16);
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, 8);
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, 4);
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, 2);
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, 1);
    __shared__ float s_red[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_red[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = blockDim.x >> 5;
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = __float2bfloat16(__bfloat162float(xr[c]) * inv * w1[c]);
    }
}

extern "C" int vt_rms_norm_w1_bf16_run(const void* x, const float* w1, void* out, int rows, int cols, float eps, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = (cols <= 128) ? 64 : 256;
    k_rms_norm_w1_bf16<<<rows, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        w1,
        reinterpret_cast<__nv_bfloat16*>(out),
        rows, cols, eps
    );
    return (int)cudaGetLastError();
}

/* ---------- E-H28 / E-H38b: Prefill Routed MoE 向け NVFP4→BF16 融合一括展開＋C++ cuBLAS タイル実行 ---------- */

__device__ __forceinline__ float read_f32_u8(const uint8_t* p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return __uint_as_float(u);
}

__global__ void k_nvfp4_dequant_mat_bf16(
    const uint8_t* __restrict__ row_ptr,
    int data_off, int scale_off, int glob_off,
    __nv_bfloat16* __restrict__ out,
    int total_groups
) {
    __shared__ int8_t s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_smem_luts(s_e2m1, s_e4m3);

    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;

    float gscale = 0.5f * read_f32_u8(row_ptr + glob_off);
    float sc = s_e4m3[row_ptr[scale_off + g]] * gscale;
    const uint8_t* dp = row_ptr + data_off + (int64_t)g * 8;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (int64_t)g * 16);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = dp[j];
        float v0 = (float)s_e2m1[b & 15u] * sc;
        float v1 = (float)s_e2m1[(b >> 4) & 15u] * sc;
        op[j] = __floats2bfloat162_rn(v0, v1);
    }
}

__global__ void k_nvfp4_dequant_expert_fused_bf16(
    const uint8_t* __restrict__ row_ptr,
    int gate_d, int gate_s, int gate_g,
    int up_d, int up_s, int up_g,
    int down_d, int down_s, int down_g,
    __nv_bfloat16* __restrict__ w_gu,
    __nv_bfloat16* __restrict__ w_dn,
    int gu_groups, int dn_groups, int64_t up_out_off
) {
    __shared__ int8_t s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_smem_luts(s_e2m1, s_e4m3);

    int which = blockIdx.y;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (which < 2) ? gu_groups : dn_groups;
    if (g >= total) return;

    int d_off, s_off, g_off;
    __nv_bfloat16* dst_base;
    if (which == 0) {
        d_off = gate_d; s_off = gate_s; g_off = gate_g; dst_base = w_gu;
    } else if (which == 1) {
        d_off = up_d; s_off = up_s; g_off = up_g; dst_base = w_gu + up_out_off;
    } else {
        d_off = down_d; s_off = down_s; g_off = down_g; dst_base = w_dn;
    }

    float gscale = 0.5f * read_f32_u8(row_ptr + g_off);
    float sc = s_e4m3[row_ptr[s_off + g]] * gscale;
    const uint8_t* dp = row_ptr + d_off + (int64_t)g * 8;
    uint32_t w0, w1;
    if ((((uintptr_t)dp) & 7u) == 0u) {
        uint2 d8 = *reinterpret_cast<const uint2*>(dp);
        w0 = d8.x;
        w1 = d8.y;
    } else {
        w0 = (uint32_t)dp[0] | ((uint32_t)dp[1] << 8) | ((uint32_t)dp[2] << 16) | ((uint32_t)dp[3] << 24);
        w1 = (uint32_t)dp[4] | ((uint32_t)dp[5] << 8) | ((uint32_t)dp[6] << 16) | ((uint32_t)dp[7] << 24);
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn((float)s_e2m1[w0 & 15u] * sc, (float)s_e2m1[(w0 >> 4) & 15u] * sc);
    __nv_bfloat162 p1 = __floats2bfloat162_rn((float)s_e2m1[(w0 >> 8) & 15u] * sc, (float)s_e2m1[(w0 >> 12) & 15u] * sc);
    __nv_bfloat162 p2 = __floats2bfloat162_rn((float)s_e2m1[(w0 >> 16) & 15u] * sc, (float)s_e2m1[(w0 >> 20) & 15u] * sc);
    __nv_bfloat162 p3 = __floats2bfloat162_rn((float)s_e2m1[(w0 >> 24) & 15u] * sc, (float)s_e2m1[(w0 >> 28) & 15u] * sc);
    __nv_bfloat162 p4 = __floats2bfloat162_rn((float)s_e2m1[w1 & 15u] * sc, (float)s_e2m1[(w1 >> 4) & 15u] * sc);
    __nv_bfloat162 p5 = __floats2bfloat162_rn((float)s_e2m1[(w1 >> 8) & 15u] * sc, (float)s_e2m1[(w1 >> 12) & 15u] * sc);
    __nv_bfloat162 p6 = __floats2bfloat162_rn((float)s_e2m1[(w1 >> 16) & 15u] * sc, (float)s_e2m1[(w1 >> 20) & 15u] * sc);
    __nv_bfloat162 p7 = __floats2bfloat162_rn((float)s_e2m1[(w1 >> 24) & 15u] * sc, (float)s_e2m1[(w1 >> 28) & 15u] * sc);

    uint4 out0, out1;
    out0.x = *reinterpret_cast<const uint32_t*>(&p0);
    out0.y = *reinterpret_cast<const uint32_t*>(&p1);
    out0.z = *reinterpret_cast<const uint32_t*>(&p2);
    out0.w = *reinterpret_cast<const uint32_t*>(&p3);
    out1.x = *reinterpret_cast<const uint32_t*>(&p4);
    out1.y = *reinterpret_cast<const uint32_t*>(&p5);
    out1.z = *reinterpret_cast<const uint32_t*>(&p6);
    out1.w = *reinterpret_cast<const uint32_t*>(&p7);
    uint4* op = reinterpret_cast<uint4*>(dst_base + (int64_t)g * 16);
    op[0] = out0;
    op[1] = out1;
}

__global__ void k_silu_mul_gu_bf16_vec2(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int m, int inter
) {
    int half_i = inter >> 1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)m * half_i;
    if (idx >= total) return;
    int r = (int)(idx / half_i);
    int c2 = (int)(idx - (int64_t)r * half_i);
    const __nv_bfloat162* row = reinterpret_cast<const __nv_bfloat162*>(gu + (int64_t)r * (2 * inter));
    __nv_bfloat162 gv = row[c2];
    __nv_bfloat162 uv = row[c2 + half_i];
    float2 gf = __bfloat1622float2(gv);
    float2 uf = __bfloat1622float2(uv);
    float sg0 = __bfloat162float(__float2bfloat16(gf.x / (1.0f + expf(-gf.x))));
    float sg1 = __bfloat162float(__float2bfloat16(gf.y / (1.0f + expf(-gf.y))));
    reinterpret_cast<__nv_bfloat162*>(out)[idx] = __floats2bfloat162_rn(sg0 * uf.x, sg1 * uf.y);
}

static cublasHandle_t g_vt_cublas[16] = {nullptr};

static cublasHandle_t vt_get_cublas_handle() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    if (g_vt_cublas[dev] == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
        g_vt_cublas[dev] = h;
    }
    return g_vt_cublas[dev];
}

extern "C" int vt_nvfp4_dequant_expert_bf16_run(
    const uint8_t* row_ptr,
    int gate_d, int gate_s, int gate_g,
    int up_d, int up_s, int up_g,
    int down_d, int down_s, int down_g,
    void* w_gu_bf16, void* w_down_bf16,
    int H, int I, void* stream_ptr
) {
    if ((H & 15) != 0 || (I & 15) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gu_groups = I * (H >> 4);
    int dn_groups = H * (I >> 4);
    int max_groups = (gu_groups > dn_groups) ? gu_groups : dn_groups;
    __nv_bfloat16* w_gu = reinterpret_cast<__nv_bfloat16*>(w_gu_bf16);
    __nv_bfloat16* w_dn = reinterpret_cast<__nv_bfloat16*>(w_down_bf16);
    dim3 grid((max_groups + 255) >> 8, 3);
    k_nvfp4_dequant_expert_fused_bf16<<<grid, 256, 0, stream>>>(
        row_ptr, gate_d, gate_s, gate_g, up_d, up_s, up_g, down_d, down_s, down_g,
        w_gu, w_dn, gu_groups, dn_groups, (int64_t)I * H
    );
    return (int)cudaGetLastError();
}

extern "C" int vt_prefill_routed_tile_run(
    const void* x_sorted_bf16,
    void* out_sorted_bf16,
    const uint8_t* rows_base,
    int64_t row_stride,
    const int32_t* h_row_idx,
    const int32_t* h_offs,
    const int32_t* h_ms,
    int n_exp,
    int gate_d, int gate_s, int gate_g,
    int up_d, int up_s, int up_g,
    int down_d, int down_s, int down_g,
    void* w_gu_bf16, void* w_down_bf16,
    void* gu_buf_bf16, void* mid_buf_bf16,
    int H, int I, void* stream_ptr
) {
    if ((H & 15) != 0 || (I & 15) != 0 || n_exp < 0) return -1;
    if (n_exp == 0) return 0;
    cublasHandle_t handle = vt_get_cublas_handle();
    if (handle == nullptr) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return -3;

    int gu_groups = I * (H >> 4);
    int dn_groups = H * (I >> 4);
    int max_groups = (gu_groups > dn_groups) ? gu_groups : dn_groups;
    dim3 grid_deq((max_groups + 255) >> 8, 3);

    const __nv_bfloat16* x_all = reinterpret_cast<const __nv_bfloat16*>(x_sorted_bf16);
    __nv_bfloat16* o_all = reinterpret_cast<__nv_bfloat16*>(out_sorted_bf16);
    __nv_bfloat16* w_gu = reinterpret_cast<__nv_bfloat16*>(w_gu_bf16);
    __nv_bfloat16* w_dn = reinterpret_cast<__nv_bfloat16*>(w_down_bf16);
    __nv_bfloat16* gu_buf = reinterpret_cast<__nv_bfloat16*>(gu_buf_bf16);
    __nv_bfloat16* mid_buf = reinterpret_cast<__nv_bfloat16*>(mid_buf_bf16);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    int two_i = 2 * I;
    int half_i = I >> 1;

    for (int i = 0; i < n_exp; ++i) {
        int m = h_ms[i];
        if (m <= 0) continue;
        int off = h_offs[i];
        const uint8_t* rptr = rows_base + (int64_t)h_row_idx[i] * row_stride;

        k_nvfp4_dequant_expert_fused_bf16<<<grid_deq, 256, 0, stream>>>(
            rptr, gate_d, gate_s, gate_g, up_d, up_s, up_g, down_d, down_s, down_g,
            w_gu, w_dn, gu_groups, dn_groups, (int64_t)I * H
        );

        const __nv_bfloat16* xe = x_all + (int64_t)off * H;
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            two_i, m, H,
            &alpha,
            w_gu, CUDA_R_16BF, H,
            xe, CUDA_R_16BF, H,
            &beta,
            gu_buf, CUDA_R_16BF, two_i,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -(100 + (int)st);

        int64_t total2 = (int64_t)m * half_i;
        int grid_s = (int)((total2 + 255) >> 8);
        k_silu_mul_gu_bf16_vec2<<<grid_s, 256, 0, stream>>>(gu_buf, mid_buf, m, I);

        __nv_bfloat16* oe = o_all + (int64_t)off * H;
        st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            H, m, I,
            &alpha,
            w_dn, CUDA_R_16BF, I,
            mid_buf, CUDA_R_16BF, I,
            &beta,
            oe, CUDA_R_16BF, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -(200 + (int)st);
    }
    return (int)cudaGetLastError();
}

extern "C" int vt_h2d_copy_async(void* dst, const void* src, int64_t nbytes, void* stream_ptr) {
    if (nbytes <= 0) return 0;
    return (int)cudaMemcpyAsync(dst, src, (size_t)nbytes, cudaMemcpyDefault, reinterpret_cast<cudaStream_t>(stream_ptr));
}

/* バッチ D2D/UVA コピー: commit_block での 50〜60 件の個別 cudaMemcpyAsync を 1 回のカーネル起動へ集約する。 */
__global__ void k_batch_copy_ptrs(
    const uint64_t* __restrict__ dst_ptrs,
    const uint64_t* __restrict__ src_ptrs,
    int count,
    int cta_per_item,
    int64_t nbytes
) {
    int n_groups = gridDim.x / cta_per_item;
    int item0 = blockIdx.x / cta_per_item;
    int sub = blockIdx.x % cta_per_item;
    int64_t bstep = (int64_t)blockDim.x;
    for (int item = item0; item < count; item += n_groups) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_ptrs[item]));
        const uint8_t* src = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_ptrs[item]));
        if ((((uintptr_t)src | (uintptr_t)dst) & 3) == 0) {
            int64_t n4 = nbytes >> 2;
            int64_t chunk = (n4 + cta_per_item - 1) / cta_per_item;
            int64_t lo = (int64_t)sub * chunk;
            int64_t hi = lo + chunk;
            if (hi > n4) hi = n4;
            const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
            int64_t i = lo + (int64_t)threadIdx.x;
            for (; i + 3 * bstep < hi; i += 4 * bstep) {
                uint32_t v0 = s4[i];
                uint32_t v1 = s4[i + bstep];
                uint32_t v2 = s4[i + 2 * bstep];
                uint32_t v3 = s4[i + 3 * bstep];
                d4[i] = v0;
                d4[i + bstep] = v1;
                d4[i + 2 * bstep] = v2;
                d4[i + 3 * bstep] = v3;
            }
            for (; i < hi; i += bstep) {
                d4[i] = s4[i];
            }
            if (sub == cta_per_item - 1) {
                int64_t tail = n4 << 2;
                for (int64_t k = tail + threadIdx.x; k < nbytes; k += blockDim.x) {
                    dst[k] = src[k];
                }
            }
        } else {
            int64_t chunk = (nbytes + cta_per_item - 1) / cta_per_item;
            int64_t lo = (int64_t)sub * chunk;
            int64_t hi = lo + chunk;
            if (hi > nbytes) hi = nbytes;
            for (int64_t k = lo + threadIdx.x; k < hi; k += blockDim.x) {
                dst[k] = src[k];
            }
        }
    }
}

extern "C" int vt_batch_copy_ptrs_run(
    const void* dst_ptrs, const void* src_ptrs, int count, int64_t nbytes, void* stream_ptr
) {
    if (count <= 0 || nbytes <= 0) return 0;
    int cta_per_item = count <= 32 ? 2 : 1;
    int grid = cta_per_item > 1 ? (count * cta_per_item) : (count < 64 ? count : 64);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_batch_copy_ptrs<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(dst_ptrs),
        reinterpret_cast<const uint64_t*>(src_ptrs),
        count,
        cta_per_item,
        nbytes
    );
    return (int)cudaGetLastError();
}

/* ---------- E-H32: device_block_route + stacks 書込みを単一ブロックカーネルへ融合（~8,880 → 48 launches） ---------- */

__device__ __forceinline__ void warp_argmax_f32(float& v, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, off);
        int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_device_block_route(
    const __nv_bfloat16* __restrict__ raw,
    const uint8_t* __restrict__ resident_all,
    int64_t* __restrict__ used_io,
    const int64_t* __restrict__ slots_all,
    const int64_t* __restrict__ row_table,
    const int64_t* __restrict__ layer_t,
    int64_t* __restrict__ errors,
    /* stacks.fields[name] の先頭ポインタ（layer 軸が stride 0） */
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int64_t* __restrict__ out_token_loads,
    int64_t* __restrict__ out_used_ids,
    int64_t* __restrict__ out_used_out,
    uint8_t* __restrict__ out_loads,
    int64_t* __restrict__ out_n_loads,
    int64_t* __restrict__ out_added,
    uint8_t* __restrict__ out_forced,
    int64_t* __restrict__ out_hits,
    int64_t* __restrict__ out_misses,
    int64_t* __restrict__ out_refilled,
    float* __restrict__ out_dropped,
    double* __restrict__ out_retention,
    int64_t* __restrict__ out_lanes,
    float* __restrict__ out_lane_probs,
    uint8_t* __restrict__ out_keep,
    int64_t* __restrict__ out_record,
    const float* __restrict__ layer_thr,
    const int32_t* __restrict__ layer_standin,
    /* 実行パラメータ */
    int N, int lmax, float thr, int token_cap, int layer_cap,
    int semantics_union, int count_forced_in_used, int standin_rank
) {
    constexpr int E = 512;
    constexpr int TOP = 10;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int64_t layer = layer_t[0];
    float thr_eff = (layer_thr != nullptr) ? layer_thr[layer] : thr;
    int st_rank = (layer_standin != nullptr) ? (int)layer_standin[layer] : standin_rank;
    const uint8_t* resident = resident_all + layer * E;
    const int64_t* slots = slots_all + layer * E;

    __shared__ float s_x[8][E];
    __shared__ int s_widx[8];
    __shared__ uint8_t s_res[E];
    __shared__ uint8_t s_gpu[E];
    __shared__ int s_gpu_cnt;
    __shared__ int s_nonfinite;
    __shared__ int s_lanes[8][TOP];
    __shared__ float s_orig[8][TOP];
    __shared__ float s_lprobs[8][TOP];
    __shared__ int s_order[8][TOP];
    __shared__ uint8_t s_cand[8][TOP];
    __shared__ uint8_t s_loaded[E];
    __shared__ uint8_t s_mine[8][E];
    __shared__ uint8_t s_visible[8][E];
    __shared__ uint8_t s_keep[8][TOP];
    __shared__ uint8_t s_forced[8];
    __shared__ int64_t s_added[8];
    __shared__ int64_t s_used_out[8];
    __shared__ int64_t s_hits[8];
    __shared__ int64_t s_misses[8];
    __shared__ float s_dropped[8];
    __shared__ double s_retention[8];
    __shared__ int64_t s_tloads[8][12]; /* lmax <= 11 */
    __shared__ int s_no_avail;

    if (tid == 0) {
        s_nonfinite = 0;
        s_no_avail = 0;
        s_gpu_cnt = 0;
    }
    /* resident / gpu_row / loaded 初期化 */
    for (int e = tid; e < E; e += blockDim.x) {
        s_res[e] = resident[e];
        s_loaded[e] = 0;
        uint8_t g = 0;
        if (st_rank > 0 && row_table != nullptr) {
            int64_t sl = slots[e];
            if (sl >= 0 && row_table[sl] >= 0) g = 1;
        }
        s_gpu[e] = g;
        if (!semantics_union) {
            for (int j = 0; j < N; ++j) {
                s_mine[j][e] = 0;
                s_visible[j][e] = 0;
            }
        }
    }
    __syncthreads();
    if (st_rank > 0 && row_table != nullptr) {
        int c = (int)s_gpu[tid] + (int)s_gpu[tid + 256];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
        if (lane == 0) s_widx[wid] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_widx[w];
            s_gpu_cnt = tot;
        }
    }

    /* 1. E-H35f: 1 warp / token で N<=8 token をレジスタ内並列処理（block 同期 0 回） */
    if (wid < N) {
        int j = wid;
        float rv[16];
        float mx = -INFINITY;
        int nf = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int e = (r << 5) + lane;
            float v = __bfloat162float(raw[j * E + e]);
            rv[r] = v;
            s_x[j][e] = v;
            if (!isfinite(v)) nf = 1;
            mx = fmaxf(mx, v);
        }
        if (__any_sync(0xffffffffu, nf) && lane == 0) atomicOr(&s_nonfinite, 1);
        float row_max = __shfl_sync(0xffffffffu, warp_max_f32(mx), 0);
        float sm = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) sm += expf(rv[r] - row_max);
        float sum_exp = __shfl_sync(0xffffffffu, warp_sum_f32(sm), 0);
        float inv_sum = 1.0f / sum_exp;

        for (int k = 0; k < TOP; ++k) {
            float bv = rv[0];
            int bi = lane;
            #pragma unroll
            for (int r = 1; r < 16; ++r) {
                float v = rv[r];
                int idx = (r << 5) + lane;
                if (v > bv) { bv = v; bi = idx; }
            }
            warp_argmax_f32(bv, bi);
            int win_i = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) {
                s_lanes[j][k] = win_i;
                s_lprobs[j][k] = expf(s_x[j][win_i] - row_max) * inv_sum;
            }
            if ((win_i & 31) == lane) {
                int wr = win_i >> 5;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r == wr) rv[r] = -INFINITY;
                }
            }
        }
        if (lane == 0) {
            float m10 = s_x[j][s_lanes[j][0]];
            for (int k = 1; k < TOP; ++k) m10 = fmaxf(m10, s_x[j][s_lanes[j][k]]);
            float s10 = 0.0f;
            for (int k = 0; k < TOP; ++k) {
                s_orig[j][k] = expf(s_x[j][s_lanes[j][k]] - m10);
                s10 += s_orig[j][k];
            }
            float inv10 = 1.0f / s10;
            for (int k = 0; k < TOP; ++k) {
                s_orig[j][k] *= inv10;
                int e = s_lanes[j][k];
                float p = s_lprobs[j][k];
                uint8_t c = (!s_res[e]) && (p >= thr_eff) && (p > 0.0f);
                if (st_rank > 0 && row_table != nullptr && k >= st_rank) c = 0;
                s_cand[j][k] = c;
                s_order[j][k] = k;
            }
            /* _probability_order: 確率降順・同点は ID 昇順 */
            for (int a = 1; a < TOP; ++a) {
                int key = s_order[j][a];
                float kp = s_lprobs[j][key];
                int ke = s_lanes[j][key];
                int b = a - 1;
                while (b >= 0) {
                    int cur = s_order[j][b];
                    float cp = s_lprobs[j][cur];
                    int ce = s_lanes[j][cur];
                    if (kp > cp || (kp == cp && ke < ce)) {
                        s_order[j][b + 1] = cur;
                        --b;
                    } else break;
                }
                s_order[j][b + 1] = key;
            }
        }
    }
    __syncthreads();

    /* 2. token 逐次: 読込み決定 → 救済 → visible / stats（thread 0） */
    if (tid == 0) {
        if (s_nonfinite) atomicOr((unsigned long long*)errors, 1ULL);
        for (int j = 0; j < N; ++j) {
            for (int c = 0; c < lmax; ++c) s_tloads[j][c] = -1;
            int64_t rem = (int64_t)token_cap - used_io[j];
            if (rem < 0) rem = 0;
            if (rem > layer_cap) rem = layer_cap;
            int cnt = 0;
            for (int idx = 0; idx < TOP; ++idx) {
                int k = s_order[j][idx];
                int e = s_lanes[j][k];
                if (s_cand[j][k] && !s_loaded[e] && cnt < rem) {
                    s_loaded[e] = 1;
                    s_mine[j][e] = 1;
                    s_tloads[j][cnt++] = e;
                }
            }
            s_added[j] = cnt;
        }
        uint8_t prefix[E];
        if (!semantics_union) {
            for (int e = 0; e < E; ++e) prefix[e] = 0;
        }
        for (int j = 0; j < N; ++j) {
            if (!semantics_union) {
                for (int e = 0; e < E; ++e) prefix[e] |= s_mine[j][e];
            }
            const uint8_t* vis_src = semantics_union ? s_loaded : prefix;
            int any_k = 0;
            for (int k = 0; k < TOP; ++k) {
                int e = s_lanes[j][k];
                uint8_t kp = s_res[e] || vis_src[e];
                s_keep[j][k] = kp;
                if (kp) any_k = 1;
            }
            uint8_t frc = any_k ? 0 : 1;
            s_forced[j] = frc;
            int cnt = (int)s_added[j];
            if (frc) {
                int top_k = s_order[j][0];
                int top_e = s_lanes[j][top_k];
                s_keep[j][top_k] = 1;
                s_loaded[top_e] = 1;
                if (!semantics_union) prefix[top_e] = 1;
                if (cnt < lmax) s_tloads[j][cnt] = top_e;
            }
            if (!semantics_union) {
                for (int e = 0; e < E; ++e) s_visible[j][e] = prefix[e];
            }
            s_added[j] = cnt + frc;
            s_used_out[j] = used_io[j] + (count_forced_in_used ? (cnt + frc) : cnt);
            double tot_p = 0.0, keep_p = 0.0;
            float drop_s = 0.0f;
            int64_t h_cnt = 0, m_cnt = 0;
            for (int k = 0; k < TOP; ++k) {
                int e = s_lanes[j][k];
                double pk = (double)s_lprobs[j][k];
                tot_p += pk;
                if (s_keep[j][k]) keep_p += pk;
                else drop_s += s_orig[j][k];
                if (s_res[e] && s_keep[j][k]) ++h_cnt;
                if (!s_res[e]) ++m_cnt;
            }
            s_retention[j] = (tot_p > 0.0) ? (keep_p / tot_p) : 0.0;
            s_dropped[j] = drop_s;
            s_hits[j] = h_cnt;
            s_misses[j] = m_cnt;
        }
    }
    __syncthreads();

    /* 3. E-H35f: refill_select_core（＋任意 GPU stand-in）を 1 warp / token でレジスタ内並列 top-10 抽出 */
    int use_st = (st_rank > 0 && row_table != nullptr && s_gpu_cnt >= TOP) ? 1 : 0;
    int64_t* ids_dst = out_ids + layer * N * TOP;
    float* w_dst = out_weights + layer * N * TOP;
    int64_t* uids_dst = out_used_ids + layer * N * TOP;
    int64_t* ref_dst = out_refilled + layer * N;

    if (wid < N) {
        int j = wid;
        const uint8_t* vis_j = semantics_union ? s_loaded : s_visible[j];
        int st_lanes[TOP];
        if (use_st) {
            #pragma unroll
            for (int k = 0; k < TOP; ++k) st_lanes[k] = (k < st_rank) ? s_lanes[j][k] : -1;
        }
        float rv[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int e = (r << 5) + lane;
            uint8_t av = s_res[e] | vis_j[e];
            if (use_st) {
                uint8_t in_tk = 0;
                for (int k = 0; k < st_rank; ++k) {
                    if (st_lanes[k] == e) { in_tk = 1; break; }
                }
                av = (av & in_tk) | s_gpu[e];
            }
            rv[r] = av ? s_x[j][e] : -INFINITY;
        }
        int picked[TOP];
        for (int k = 0; k < TOP; ++k) {
            float bv = rv[0];
            int bi = lane;
            #pragma unroll
            for (int r = 1; r < 16; ++r) {
                float v = rv[r];
                int idx = (r << 5) + lane;
                if (v > bv) { bv = v; bi = idx; }
            }
            warp_argmax_f32(bv, bi);
            float win_v = __shfl_sync(0xffffffffu, bv, 0);
            int win_i = __shfl_sync(0xffffffffu, bi, 0);
            if (win_v == -INFINITY) {
                if (k == 0 && lane == 0) atomicOr(&s_no_avail, 1);
                picked[k] = -1;
            } else {
                picked[k] = win_i;
                if ((win_i & 31) == lane) {
                    int wr = win_i >> 5;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        if (r == wr) rv[r] = -INFINITY;
                    }
                }
            }
        }
        if (lane == 0) {
            int first_ok = (picked[0] >= 0) ? picked[0] : 0;
            float m10 = -INFINITY;
            for (int k = 0; k < TOP; ++k) {
                if (picked[k] >= 0) m10 = fmaxf(m10, s_x[j][picked[k]]);
            }
            float ex[TOP];
            float sum_ex = 0.0f;
            for (int k = 0; k < TOP; ++k) {
                if (picked[k] >= 0) {
                    ex[k] = expf(s_x[j][picked[k]] - m10);
                    sum_ex += ex[k];
                } else {
                    ex[k] = 0.0f;
                }
            }
            float inv = (sum_ex > 0.0f) ? (1.0f / sum_ex) : 0.0f;
            int64_t ref_cnt = 0;
            for (int k = 0; k < TOP; ++k) {
                int p = picked[k];
                ids_dst[j * TOP + k] = (p >= 0) ? p : first_ok;
                uids_dst[j * TOP + k] = (p >= 0) ? p : -1;
                w_dst[j * TOP + k] = (p >= 0) ? (ex[k] * inv) : 0.0f;
                if (p >= 0) {
                    int in_orig = 0;
                    for (int q = 0; q < TOP; ++q) {
                        if (s_lanes[j][q] == p) { in_orig = 1; break; }
                    }
                    if (!in_orig) ++ref_cnt;
                }
            }
            ref_dst[j] = ref_cnt;
        }
    }
    __syncthreads();

    /* 4. 残りの stacks フィールドと record 行を一括書込み（s_loaded 合計は warp 並列） */
    int64_t* rec_dst = out_record + layer * (E + 6 * N);
    for (int e = tid; e < E; e += blockDim.x) {
        out_loads[layer * E + e] = s_loaded[e];
        rec_dst[e] = (int64_t)s_loaded[e];
    }
    int nl_part = (int)s_loaded[tid] + (int)s_loaded[tid + 256];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) nl_part += __shfl_down_sync(0xffffffffu, nl_part, off);
    if (lane == 0) s_widx[wid] = nl_part;
    __syncthreads();
    if (tid == 0) {
        if (s_no_avail) atomicOr((unsigned long long*)errors, 2ULL);
        int64_t nl = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) nl += (int64_t)s_widx[w];
        out_n_loads[layer] = nl;
        for (int j = 0; j < N; ++j) {
            used_io[j] = s_used_out[j];
            out_used_out[layer * N + j] = s_used_out[j];
            out_added[layer * N + j] = s_added[j];
            out_forced[layer * N + j] = s_forced[j];
            out_hits[layer * N + j] = s_hits[j];
            out_misses[layer * N + j] = s_misses[j];
            out_dropped[layer * N + j] = s_dropped[j];
            out_retention[layer * N + j] = s_retention[j];
            for (int c = 0; c < lmax; ++c) {
                out_token_loads[(layer * N + j) * lmax + c] = s_tloads[j][c];
            }
            for (int k = 0; k < TOP; ++k) {
                out_lanes[(layer * N + j) * TOP + k] = s_lanes[j][k];
                out_lane_probs[(layer * N + j) * TOP + k] = s_lprobs[j][k];
                out_keep[(layer * N + j) * TOP + k] = s_keep[j][k];
            }
            /* record 行: [loads(512), forced(N), hits(N), misses(N), refilled(N), added(N), dropped_bits(N)] */
            rec_dst[E + 0 * N + j] = (int64_t)s_forced[j];
            rec_dst[E + 1 * N + j] = s_hits[j];
            rec_dst[E + 2 * N + j] = s_misses[j];
            rec_dst[E + 3 * N + j] = ref_dst[j];
            rec_dst[E + 4 * N + j] = s_added[j];
            int32_t dbits;
            memcpy(&dbits, &s_dropped[j], sizeof(int32_t));
            rec_dst[E + 5 * N + j] = (int64_t)dbits;
        }
    }
}

extern "C" int vt_device_block_route_run(
    const void* raw, const void* resident_all, void* used_io,
    const void* slots_all, const void* row_table, const void* layer_t, void* errors,
    void* out_ids, void* out_weights, void* out_token_loads, void* out_used_ids,
    void* out_used_out, void* out_loads, void* out_n_loads, void* out_added,
    void* out_forced, void* out_hits, void* out_misses, void* out_refilled,
    void* out_dropped, void* out_retention, void* out_lanes, void* out_lane_probs,
    void* out_keep, void* out_record, const void* layer_thr, const void* layer_standin,
    int N, int lmax, float thr, int token_cap, int layer_cap,
    int semantics_union, int count_forced_in_used, int standin_rank, void* stream_ptr
) {
    if (N < 1 || N > 8 || lmax < 1 || lmax > 12) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_device_block_route<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw),
        reinterpret_cast<const uint8_t*>(resident_all),
        reinterpret_cast<int64_t*>(used_io),
        reinterpret_cast<const int64_t*>(slots_all),
        reinterpret_cast<const int64_t*>(row_table),
        reinterpret_cast<const int64_t*>(layer_t),
        reinterpret_cast<int64_t*>(errors),
        reinterpret_cast<int64_t*>(out_ids),
        reinterpret_cast<float*>(out_weights),
        reinterpret_cast<int64_t*>(out_token_loads),
        reinterpret_cast<int64_t*>(out_used_ids),
        reinterpret_cast<int64_t*>(out_used_out),
        reinterpret_cast<uint8_t*>(out_loads),
        reinterpret_cast<int64_t*>(out_n_loads),
        reinterpret_cast<int64_t*>(out_added),
        reinterpret_cast<uint8_t*>(out_forced),
        reinterpret_cast<int64_t*>(out_hits),
        reinterpret_cast<int64_t*>(out_misses),
        reinterpret_cast<int64_t*>(out_refilled),
        reinterpret_cast<float*>(out_dropped),
        reinterpret_cast<double*>(out_retention),
        reinterpret_cast<int64_t*>(out_lanes),
        reinterpret_cast<float*>(out_lane_probs),
        reinterpret_cast<uint8_t*>(out_keep),
        reinterpret_cast<int64_t*>(out_record),
        reinterpret_cast<const float*>(layer_thr),
        reinterpret_cast<const int32_t*>(layer_standin),
        N, lmax, thr, token_cap, layer_cap,
        semantics_union, count_forced_in_used, standin_rank
    );
    return (int)cudaGetLastError();
}

/* ---- E-H35b: GDN 前処理・後処理の融合カーネル群（約 1,548 → 108 カーネル/step、bit 一致） ---- */

__global__ void k_gdn_conv1d_silu_capture(
    const __nv_bfloat16* __restrict__ conv_ctx,  /* [C, W-1] */
    const __nv_bfloat16* __restrict__ proj,      /* [n, C] */
    const void* __restrict__ conv_w,             /* [C, W] BF16 or F32 */
    __nv_bfloat16* __restrict__ conv_out,        /* [n, C] */
    __nv_bfloat16* __restrict__ ctx_out,         /* capture_all ? [n, C, W-1] : [C, W-1] */
    int n, int C, int W, int w_is_bf16, int capture_all
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int wm1 = W - 1;
    __nv_bfloat16 h_bf[24]; /* W-1 + n <= 7 + 16 = 23 */
    float h_f32[24];
    float cw[8];
    const __nv_bfloat16* ctx_row = conv_ctx + (int64_t)c * wm1;
    for (int k = 0; k < wm1; ++k) {
        __nv_bfloat16 v = ctx_row[k];
        h_bf[k] = v;
        h_f32[k] = __bfloat162float(v);
    }
    for (int t = 0; t < n; ++t) {
        __nv_bfloat16 v = proj[(int64_t)t * C + c];
        h_bf[wm1 + t] = v;
        h_f32[wm1 + t] = __bfloat162float(v);
    }
    if (w_is_bf16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(conv_w) + (int64_t)c * W;
        for (int j = 0; j < W; ++j) cw[j] = __bfloat162float(wr[j]);
    } else {
        const float* wr = reinterpret_cast<const float*>(conv_w) + (int64_t)c * W;
        for (int j = 0; j < W; ++j) cw[j] = wr[j];
    }
    for (int t = 0; t < n; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < W; ++j) {
            acc += h_f32[t + j] * cw[j];
        }
        float sv = acc / (1.0f + expf(-acc));
        conv_out[(int64_t)t * C + c] = __float2bfloat16(sv);
        if (capture_all) {
            __nv_bfloat16* dst = ctx_out + ((int64_t)t * C + c) * wm1;
            for (int k = 0; k < wm1; ++k) dst[k] = h_bf[t + 1 + k];
        }
    }
    if (!capture_all) {
        __nv_bfloat16* dst = ctx_out + (int64_t)c * wm1;
        for (int k = 0; k < wm1; ++k) dst[k] = h_bf[n + k];
    }
}

__global__ void k_gdn_conv1d_silu_prefill(
    const __nv_bfloat16* __restrict__ conv_ctx,  /* [C, W-1] */
    const __nv_bfloat16* __restrict__ proj,      /* [n, C] */
    const void* __restrict__ conv_w,             /* [C, W] BF16 or F32 */
    __nv_bfloat16* __restrict__ conv_out,        /* [n, C] */
    __nv_bfloat16* __restrict__ ctx_out,         /* [C, W-1] */
    int n, int C, int W, int w_is_bf16
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= C || t >= n) return;
    int wm1 = W - 1;
    float acc = 0.0f;
    if (w_is_bf16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(conv_w) + (int64_t)c * W;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= W) break;
            int idx = t + j - wm1;
            float v = (idx < 0)
                ? __bfloat162float(conv_ctx[(int64_t)c * wm1 + (idx + wm1)])
                : __bfloat162float(proj[(int64_t)idx * C + c]);
            acc += v * __bfloat162float(wr[j]);
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(conv_w) + (int64_t)c * W;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= W) break;
            int idx = t + j - wm1;
            float v = (idx < 0)
                ? __bfloat162float(conv_ctx[(int64_t)c * wm1 + (idx + wm1)])
                : __bfloat162float(proj[(int64_t)idx * C + c]);
            acc += v * wr[j];
        }
    }
    float sv = acc / (1.0f + expf(-acc));
    conv_out[(int64_t)t * C + c] = __float2bfloat16(sv);
    int tail_off = t - (n - wm1);
    if (tail_off >= 0 && tail_off < wm1) {
        ctx_out[(int64_t)c * wm1 + tail_off] = proj[(int64_t)t * C + c];
    }
}

extern "C" int vt_gdn_conv1d_silu_capture_run(
    const void* conv_ctx, const void* proj, const void* conv_w,
    void* conv_out, void* ctx_out,
    int n, int C, int W, int w_is_bf16, int capture_all, void* stream_ptr
) {
    if (n < 1 || W < 2 || W > 8 || C < 1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n <= 16) {
        int grid = (C + 255) >> 8;
        k_gdn_conv1d_silu_capture<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(conv_ctx),
            reinterpret_cast<const __nv_bfloat16*>(proj),
            conv_w,
            reinterpret_cast<__nv_bfloat16*>(conv_out),
            reinterpret_cast<__nv_bfloat16*>(ctx_out),
            n, C, W, w_is_bf16, capture_all
        );
        return (int)cudaGetLastError();
    }
    if (capture_all) return -1;
    dim3 grid((C + 255) >> 8, n);
    k_gdn_conv1d_silu_prefill<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_ctx),
        reinterpret_cast<const __nv_bfloat16*>(proj),
        conv_w,
        reinterpret_cast<__nv_bfloat16*>(conv_out),
        reinterpret_cast<__nv_bfloat16*>(ctx_out),
        n, C, W, w_is_bf16
    );
    return (int)cudaGetLastError();
}

__global__ void k_gdn_gate_beta(
    const __nv_bfloat16* __restrict__ a_proj,
    const __nv_bfloat16* __restrict__ b_proj,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int n, int vh, int al_bf16, int dt_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * vh;
    if (idx >= total) return;
    int h = idx % vh;
    float al = al_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(a_log)[h])
                       : reinterpret_cast<const float*>(a_log)[h];
    float dt = dt_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(dt_bias)[h])
                       : reinterpret_cast<const float*>(dt_bias)[h];
    float x = __bfloat162float(a_proj[idx]) + dt;
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[idx] = -expf(al) * sp;
    float b = __bfloat162float(b_proj[idx]);
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

extern "C" int vt_gdn_gate_beta_run(
    const void* a_proj, const void* b_proj, const void* a_log, const void* dt_bias,
    void* g_out, void* beta_out,
    int n, int vh, int al_bf16, int dt_bf16, void* stream_ptr
) {
    int total = n * vh;
    if (total < 1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (total + 127) >> 7;
    k_gdn_gate_beta<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_proj),
        reinterpret_cast<const __nv_bfloat16*>(b_proj),
        a_log, dt_bias,
        reinterpret_cast<float*>(g_out),
        reinterpret_cast<float*>(beta_out),
        n, vh, al_bf16, dt_bf16
    );
    return (int)cudaGetLastError();
}

__global__ void k_gdn_norm_gate(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y,
    int rows, int vd, float eps, int nw_bf16
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const __nv_bfloat16* ur = u + (int64_t)r * vd;
    const __nv_bfloat16* zr = z + (int64_t)r * vd;
    __nv_bfloat16* yr = y + (int64_t)r * vd;

    float ss = 0.0f;
    for (int d = lane; d < vd; d += 32) {
        float v = __bfloat162float(ur[d]);
        ss = fmaf(v, v, ss);
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    float inv = rsqrtf(ss / (float)vd + eps);
    for (int d = lane; d < vd; d += 32) {
        float uv = __bfloat162float(ur[d]);
        float zv = __bfloat162float(zr[d]);
        float nw = nw_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(norm_w)[d])
                           : reinterpret_cast<const float*>(norm_w)[d];
        float sig = 1.0f / (1.0f + expf(-zv));
        yr[d] = __float2bfloat16(uv * inv * nw * sig);
    }
}

extern "C" int vt_gdn_norm_gate_run(
    const void* u, const void* z, const void* norm_w, void* y,
    int rows, int vd, float eps, int nw_bf16, void* stream_ptr
) {
    if (rows < 1 || vd < 1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (rows + 3) >> 2;
    k_gdn_norm_gate<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(u),
        reinterpret_cast<const __nv_bfloat16*>(z),
        norm_w,
        reinterpret_cast<__nv_bfloat16*>(y),
        rows, vd, eps, nw_bf16
    );
    return (int)cudaGetLastError();
}

/* ---- E-H35c: shared_expert 用 融合 FP8 gate_proj + up_proj + SiLU*mul（16-lane/row, x 1 回読込み） ---- */

template <int FIXED_M>
__global__ void k_fp8_gate_up_silu_w16_u2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ g_codes, const __nv_bfloat16* __restrict__ g_scale,
    const uint8_t* __restrict__ u_codes, const __nv_bfloat16* __restrict__ u_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int scale_stride
) {
    __shared__ float s_e4m3[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t sign = (i & 0x80u) << 24;
        uint32_t exp = (i >> 3) & 0xFu;
        uint32_t man = i & 0x7u;
        s_e4m3[i] = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                                : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    }
    __syncthreads();

    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o = blockIdx.x * 8 + half_warp;
    if (o >= N) return;

    float ag[FIXED_M], au[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    const uint8_t* g_row = g_codes + (int64_t)o * K;
    const uint8_t* u_row = u_codes + (int64_t)o * K;
    const __nv_bfloat16* gs_row = g_scale + (int64_t)(o >> 7) * scale_stride;
    const __nv_bfloat16* us_row = u_scale + (int64_t)(o >> 7) * scale_stride;
    int num_k128 = (K + 127) >> 7;

    for (int b128 = 0; b128 < num_k128; ++b128) {
        int k_base = (b128 << 7) + (lane << 3);
        if (k_base >= K) continue;
        float gsc = __bfloat162float(__ldg(gs_row + b128));
        float usc = __bfloat162float(__ldg(us_row + b128));
        uint2 gc = __ldg(reinterpret_cast<const uint2*>(g_row + k_base));
        uint2 uc = __ldg(reinterpret_cast<const uint2*>(u_row + k_base));

        float gw0 = s_e4m3[gc.x & 0xFFu] * gsc, gw1 = s_e4m3[(gc.x >> 8) & 0xFFu] * gsc;
        float gw2 = s_e4m3[(gc.x >> 16) & 0xFFu] * gsc, gw3 = s_e4m3[(gc.x >> 24) & 0xFFu] * gsc;
        float gw4 = s_e4m3[gc.y & 0xFFu] * gsc, gw5 = s_e4m3[(gc.y >> 8) & 0xFFu] * gsc;
        float gw6 = s_e4m3[(gc.y >> 16) & 0xFFu] * gsc, gw7 = s_e4m3[(gc.y >> 24) & 0xFFu] * gsc;

        float uw0 = s_e4m3[uc.x & 0xFFu] * usc, uw1 = s_e4m3[(uc.x >> 8) & 0xFFu] * usc;
        float uw2 = s_e4m3[(uc.x >> 16) & 0xFFu] * usc, uw3 = s_e4m3[(uc.x >> 24) & 0xFFu] * usc;
        float uw4 = s_e4m3[uc.y & 0xFFu] * usc, uw5 = s_e4m3[(uc.y >> 8) & 0xFFu] * usc;
        float uw6 = s_e4m3[(uc.y >> 16) & 0xFFu] * usc, uw7 = s_e4m3[(uc.y >> 24) & 0xFFu] * usc;

        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_base));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                ag[m] = fmaf(f0.x, gw0, ag[m]); ag[m] = fmaf(f0.y, gw1, ag[m]);
                ag[m] = fmaf(f1.x, gw2, ag[m]); ag[m] = fmaf(f1.y, gw3, ag[m]);
                ag[m] = fmaf(f2.x, gw4, ag[m]); ag[m] = fmaf(f2.y, gw5, ag[m]);
                ag[m] = fmaf(f3.x, gw6, ag[m]); ag[m] = fmaf(f3.y, gw7, ag[m]);
                au[m] = fmaf(f0.x, uw0, au[m]); au[m] = fmaf(f0.y, uw1, au[m]);
                au[m] = fmaf(f1.x, uw2, au[m]); au[m] = fmaf(f1.y, uw3, au[m]);
                au[m] = fmaf(f2.x, uw4, au[m]); au[m] = fmaf(f2.y, uw5, au[m]);
                au[m] = fmaf(f3.x, uw6, au[m]); au[m] = fmaf(f3.y, uw7, au[m]);
            }
        }
    }

    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float vg = ag[m], vu = au[m];
            vg += __shfl_down_sync(hmask, vg, 8, 16); vg += __shfl_down_sync(hmask, vg, 4, 16);
            vg += __shfl_down_sync(hmask, vg, 2, 16); vg += __shfl_down_sync(hmask, vg, 1, 16);
            vu += __shfl_down_sync(hmask, vu, 8, 16); vu += __shfl_down_sync(hmask, vu, 4, 16);
            vu += __shfl_down_sync(hmask, vu, 2, 16); vu += __shfl_down_sync(hmask, vu, 1, 16);
            if (lane == 0) {
                float gf = __bfloat162float(__float2bfloat16(vg));
                float uf = __bfloat162float(__float2bfloat16(vu));
                float sg = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
                out[(int64_t)m * N + o] = __float2bfloat16(sg * uf);
            }
        }
    }
}

extern "C" int vt_fp8_gate_up_silu_run(
    const void* x_bf16,
    const uint8_t* g_codes, const void* g_scale,
    const uint8_t* u_codes, const void* u_scale,
    void* out_bf16,
    int M, int N, int K, int scale_stride, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 7) != 0 || N < 1) return -1;
    if ((((uintptr_t)x_bf16 & 15) != 0) || (((uintptr_t)g_codes & 7) != 0) || (((uintptr_t)u_codes & 7) != 0)) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gn8 = (N + 7) >> 3;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* gs = reinterpret_cast<const __nv_bfloat16*>(g_scale);
    const __nv_bfloat16* us = reinterpret_cast<const __nv_bfloat16*>(u_scale);
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    if (M == 1)      k_fp8_gate_up_silu_w16_u2<1><<<gn8, 128, 0, stream>>>(x, g_codes, gs, u_codes, us, out, M, N, K, scale_stride);
    else if (M == 4) k_fp8_gate_up_silu_w16_u2<4><<<gn8, 128, 0, stream>>>(x, g_codes, gs, u_codes, us, out, M, N, K, scale_stride);
    else if (M < 4)  k_fp8_gate_up_silu_w16_u2<3><<<gn8, 128, 0, stream>>>(x, g_codes, gs, u_codes, us, out, M, N, K, scale_stride);
    else             k_fp8_gate_up_silu_w16_u2<8><<<gn8, 128, 0, stream>>>(x, g_codes, gs, u_codes, us, out, M, N, K, scale_stride);
    return (int)cudaGetLastError();
}

/* ---- E-H35e: BF16 dense 線形（mlp.gate / in_proj_a/b / shared_expert_gate 等）の直接 BF16→FP32 積和 GEMV ---- */

template <int FIXED_M, bool OUT_F32>
__global__ void k_bf16_gemv_w16_u4(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int M, int N, int K
) {
    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o = blockIdx.x * 8 + half_warp;
    if (o >= N) return;

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* w_row = w + (int64_t)o * K;
    for (int k = lane << 3; k < K; k += 128) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(f0.x, w0.x, acc[m]); acc[m] = fmaf(f0.y, w0.y, acc[m]);
                acc[m] = fmaf(f1.x, w1.x, acc[m]); acc[m] = fmaf(f1.y, w1.y, acc[m]);
                acc[m] = fmaf(f2.x, w2.x, acc[m]); acc[m] = fmaf(f2.y, w2.y, acc[m]);
                acc[m] = fmaf(f3.x, w3.x, acc[m]); acc[m] = fmaf(f3.y, w3.y, acc[m]);
            }
        }
    }

    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(hmask, v, 8, 16);
            v += __shfl_down_sync(hmask, v, 4, 16);
            v += __shfl_down_sync(hmask, v, 2, 16);
            v += __shfl_down_sync(hmask, v, 1, 16);
            if (lane == 0) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = v;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(v);
            }
        }
    }
}

template <int FIXED_M, bool OUT_F32>
__global__ void k_bf16_gemv_smalln_sk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int M, int N, int K
) {
    int o = blockIdx.x;
    if (o >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    const __nv_bfloat16* w_row = w + (int64_t)o * K;
    for (int k = tid << 3; k < K; k += 2048) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K + k));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(f0.x, w0.x, acc[m]); acc[m] = fmaf(f0.y, w0.y, acc[m]);
                acc[m] = fmaf(f1.x, w1.x, acc[m]); acc[m] = fmaf(f1.y, w1.y, acc[m]);
                acc[m] = fmaf(f2.x, w2.x, acc[m]); acc[m] = fmaf(f2.y, w2.y, acc[m]);
                acc[m] = fmaf(f3.x, w3.x, acc[m]); acc[m] = fmaf(f3.y, w3.y, acc[m]);
            }
        }
    }

    __shared__ float s_part[8][FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_part[wid][m] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                float s = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) s += s_part[w_i][m];
                if constexpr (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = s;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(s);
            }
        }
    }
}

extern "C" int vt_bf16_gemv_run(
    const void* x_bf16, const void* w_bf16, void* out_ptr,
    int M, int N, int K, int out_f32, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 7) != 0 || N < 1) return -1;
    if ((((uintptr_t)x_bf16 & 15) != 0) || (((uintptr_t)w_bf16 & 15) != 0)) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
    bool use_sk = (N < 128) && (K >= 256);
    int gn8 = (N + 7) >> 3;
    if (use_sk) {
        if (out_f32) {
            if (M == 1)      k_bf16_gemv_smalln_sk<1, true><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M == 4) k_bf16_gemv_smalln_sk<4, true><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M < 4)  k_bf16_gemv_smalln_sk<3, true><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else             k_bf16_gemv_smalln_sk<8, true><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
        } else {
            if (M == 1)      k_bf16_gemv_smalln_sk<1, false><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M == 4) k_bf16_gemv_smalln_sk<4, false><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M < 4)  k_bf16_gemv_smalln_sk<3, false><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
            else             k_bf16_gemv_smalln_sk<8, false><<<N, 256, 0, stream>>>(x, w, out_ptr, M, N, K);
        }
    } else {
        if (out_f32) {
            if (M == 1)      k_bf16_gemv_w16_u4<1, true><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M == 4) k_bf16_gemv_w16_u4<4, true><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M < 4)  k_bf16_gemv_w16_u4<3, true><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else             k_bf16_gemv_w16_u4<8, true><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
        } else {
            if (M == 1)      k_bf16_gemv_w16_u4<1, false><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M == 4) k_bf16_gemv_w16_u4<4, false><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else if (M < 4)  k_bf16_gemv_w16_u4<3, false><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
            else             k_bf16_gemv_w16_u4<8, false><<<gn8, 128, 0, stream>>>(x, w, out_ptr, M, N, K);
        }
    }
    return (int)cudaGetLastError();
}

/* ---- E-H35g: L+1 / L+2 先読み候補抽出（softmax + topK + resident/threshold/cap）＋ hint 書込み融合 ---- */

__device__ __forceinline__ void hs_hint_select_row(
    const __nv_bfloat16* __restrict__ row_logits,
    const uint8_t* __restrict__ resident,
    int32_t* __restrict__ dst_out,
    int layer, int top_k, int cap, float thr_scaled, int encode_layer, int lane
) {
    float rv[16];
    float mx = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        float v = __bfloat162float(row_logits[(r << 5) + lane]);
        rv[r] = v;
        mx = fmaxf(mx, v);
    }
    float row_max = __shfl_sync(0xffffffffu, warp_max_f32(mx), 0);
    float sm = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) sm += expf(rv[r] - row_max);
    float inv_sum = 1.0f / __shfl_sync(0xffffffffu, warp_sum_f32(sm), 0);

    int taken = 0;
    for (int k = 0; k < top_k; ++k) {
        float bv = rv[0];
        int bi = lane;
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            float v = rv[r];
            int idx = (r << 5) + lane;
            if (v > bv) { bv = v; bi = idx; }
        }
        warp_argmax_f32(bv, bi);
        float win_v = __shfl_sync(0xffffffffu, bv, 0);
        int win_i = __shfl_sync(0xffffffffu, bi, 0);
        if ((win_i & 31) == lane) {
            int wr = win_i >> 5;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r == wr) rv[r] = -INFINITY;
            }
        }
        if (lane == 0) {
            float prob = expf(win_v - row_max) * inv_sum;
            int out_v = -1;
            if (!resident[win_i] && prob >= thr_scaled && taken < cap) {
                out_v = encode_layer ? ((layer << 9) | win_i) : win_i;
                ++taken;
            }
            dst_out[k] = out_v;
        }
    }
}

__global__ void k_hs_hint_select_sys(
    const __nv_bfloat16* __restrict__ logits1,
    const uint8_t* __restrict__ res1,
    const __nv_bfloat16* __restrict__ logits2,
    const uint8_t* __restrict__ res2,
    int32_t* __restrict__ hint_ptr,
    int32_t* __restrict__ seq_ptr,
    int layer1, float thr1, int layer2, float thr2,
    int rows, int top_k, int cap, int has_l2
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int per_layer = rows * top_k;
    int total_n = has_l2 ? (2 * per_layer) : per_layer;
    if (total_n > 128) total_n = 128;

    if (rows <= 4) {
        if (wid < rows) {
            int off = wid * top_k;
            if (off + top_k <= 128) {
                hs_hint_select_row(logits1 + wid * 512, res1, hint_ptr + 3 + off,
                                   layer1, top_k, cap, thr1, 0, lane);
            }
        } else if (has_l2 && wid >= 4 && wid < 4 + rows) {
            int j = wid - 4;
            int off = per_layer + j * top_k;
            if (off + top_k <= 128) {
                hs_hint_select_row(logits2 + j * 512, res2, hint_ptr + 3 + off,
                                   layer2, top_k, cap, thr2, 1, lane);
            }
        }
    } else if (wid < rows) {
        int off1 = wid * top_k;
        if (off1 + top_k <= 128) {
            hs_hint_select_row(logits1 + wid * 512, res1, hint_ptr + 3 + off1,
                               layer1, top_k, cap, thr1, 0, lane);
        }
        if (has_l2) {
            int off2 = per_layer + wid * top_k;
            if (off2 + top_k <= 128) {
                hs_hint_select_row(logits2 + wid * 512, res2, hint_ptr + 3 + off2,
                                   layer2, top_k, cap, thr2, 1, lane);
            }
        }
    }
    if (tid == 0) {
        hint_ptr[1] = layer1;
        hint_ptr[2] = total_n;
    }
    __syncthreads();
    if (tid == 0) {
        int seq = *seq_ptr + 1;
        *seq_ptr = seq;
        __threadfence_system();
        st_rel_sys_i32(hint_ptr, seq);
    }
}

extern "C" int vt_hs_hint_select_sys_run(
    const void* logits1, const void* res1,
    const void* logits2, const void* res2,
    void* hint_ptr, void* seq_ptr,
    int layer1, float thr1, int layer2, float thr2,
    int rows, int top_k, int cap, int has_l2, void* stream_ptr
) {
    if (rows < 1 || rows > 8 || top_k < 1 || top_k > 10 || cap < 1) return -1;
    if ((has_l2 ? 2 : 1) * rows * top_k > 128) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hs_hint_select_sys<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits1),
        reinterpret_cast<const uint8_t*>(res1),
        reinterpret_cast<const __nv_bfloat16*>(logits2),
        reinterpret_cast<const uint8_t*>(res2),
        reinterpret_cast<int32_t*>(hint_ptr),
        reinterpret_cast<int32_t*>(seq_ptr),
        layer1, thr1, layer2, thr2, rows, top_k, cap, has_l2
    );
    return (int)cudaGetLastError();
}

/* ---- E-H36a: QSA post_static（UVA 直接 FlashDecoding 融合）＋ score_static（有効長早期終了・exact 3-pass radix topK） ---- */

__global__ void k_qsa_post_split_d256(
    const __nv_bfloat16* __restrict__ q,          /* [n, qh, 256] */
    const int64_t* __restrict__ order_in,         /* [n, budget] */
    const int64_t* __restrict__ meta,             /* [3, n]: m4, base, cnt */
    const int64_t* __restrict__ pos_long,         /* [n] */
    const int64_t* __restrict__ kv_max_ptr,       /* [1] */
    const uint8_t* __restrict__ buf_k,            /* [C, kvh, 256] (GPU or UVA) */
    const uint8_t* __restrict__ buf_v,            /* [C, kvh, 128] */
    const uint8_t* __restrict__ buf_vs,           /* [C, kvh, 16] */
    const float* __restrict__ buf_vg,             /* [C, kvh, 1] */
    float* __restrict__ m_part,                   /* [n, kvh, S, group] */
    float* __restrict__ l_part,                   /* [n, kvh, S, group] */
    float* __restrict__ o_part,                   /* [n, kvh, S, group, 256] */
    int32_t* __restrict__ bad_flag,               /* [1] */
    int n, int kvh, int group, int budget, int S, float k_scale
) {
    int bidx = blockIdx.x;
    int sp = blockIdx.y;
    int row = bidx / kvh;
    int kh = bidx - row * kvh;
    int d = threadIdx.x;
    int wid = d >> 5;
    int lane = d & 31;

    int64_t m4 = meta[0 * n + row];
    int64_t base = meta[1 * n + row];
    int64_t cnt = meta[2 * n + row];
    int64_t pos_r = pos_long[row];
    int64_t kv_m = kv_max_ptr[0];

    int chunk = (int)((cnt + S - 1) / S);
    int t0 = sp * chunk;
    int t1 = t0 + chunk;
    if (t1 > (int)cnt) t1 = (int)cnt;

    int64_t ml_base = (((int64_t)row * kvh + kh) * S + sp) * group;
    int64_t o_base = ml_base * 256;

    if (t0 >= t1) {
        if (d < group) {
            m_part[ml_base + d] = -INFINITY;
            l_part[ml_base + d] = 0.0f;
        }
        return;
    }

    __shared__ float s_e4m3[256];
    __shared__ float s_e2m1[16];
    __shared__ float s_wdot[8][64]; /* 4 tokens * 16 heads */
    __shared__ float s_alpha[4][16];
    __shared__ float s_beta[4][16];
    __shared__ float s_mx[16];
    __shared__ float s_lsum[16];
    __shared__ int64_t s_kvrow[4];
    __shared__ uint8_t s_k[4][256];
    __shared__ uint8_t s_v[4][128];
    __shared__ uint8_t s_vs[4][16];
    __shared__ float s_vg[4];

    {
        uint32_t sign = (d & 0x80u) << 24;
        uint32_t exp = (d >> 3) & 0xFu;
        uint32_t man = d & 0x7u;
        s_e4m3[d] = (exp == 0u) ? ((float)man * 0.001953125f * (sign ? -1.0f : 1.0f))
                                : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
    }
    if (d < 16) {
        static const float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        s_e2m1[d] = kE2M1[d];
        s_mx[d] = -INFINITY;
        s_lsum[d] = 0.0f;
    }
    int qh = kvh * group;
    const float q_scale = 0.0625f; /* 1 / sqrt(256) */
    float q_r[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        if (h < group) {
            int q_idx = ((row * qh + kh * group + h) * 256) + d;
            q_r[h] = __bfloat162float(__ldg(q + q_idx)) * q_scale;
        } else {
            q_r[h] = 0.0f;
        }
    }
    __syncthreads();

    float acc[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) acc[h] = 0.0f;

    const int64_t* ord_row = order_in + (int64_t)row * budget;
    for (int t = t0; t < t1; t += 4) {
        int tb = t1 - t;
        if (tb > 4) tb = 4;
        if (d < tb) {
            int tt = t + d;
            int64_t tok_id = (tt < (int)m4) ? (4 * ord_row[tt >> 2] + (tt & 3)) : (base + (tt - m4));
            if (tok_id < 0 || tok_id > pos_r || tok_id > kv_m) {
                atomicOr(bad_flag, 1);
                tok_id = (tok_id < 0) ? 0 : (kv_m >= 0 ? kv_m : 0);
            }
            s_kvrow[d] = tok_id * kvh + kh;
        }
        __syncthreads();
        /* 4 token 分の K/V を uint4 (16B) 最小トランザクション数で一括読込み */
        if (d < 64) {
            int b = d >> 4;
            int off = (d & 15) << 4;
            if (b < tb) {
                *reinterpret_cast<uint4*>(s_k[b] + off) = __ldg(reinterpret_cast<const uint4*>(buf_k + s_kvrow[b] * 256 + off));
            }
        } else if (d < 96) {
            int j = d - 64;
            int b = j >> 3;
            int off = (j & 7) << 4;
            if (b < tb) {
                *reinterpret_cast<uint4*>(s_v[b] + off) = __ldg(reinterpret_cast<const uint4*>(buf_v + s_kvrow[b] * 128 + off));
            }
        } else if (d < 100) {
            int b = d - 96;
            if (b < tb) {
                *reinterpret_cast<uint4*>(s_vs[b]) = __ldg(reinterpret_cast<const uint4*>(buf_vs + s_kvrow[b] * 16));
            }
        } else if (d < 104) {
            int b = d - 100;
            if (b < tb) {
                s_vg[b] = __ldg(buf_vg + s_kvrow[b]);
            }
        }
        __syncthreads();

        float kv[4], vv[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < tb) {
                kv[b] = __bfloat162float(__float2bfloat16(s_e4m3[s_k[b][d]] * k_scale));
                uint8_t vb = s_v[b][d >> 1];
                uint8_t nib = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                vv[b] = __bfloat162float(__float2bfloat16(s_e2m1[nib] * (s_e4m3[s_vs[b][d >> 4]] * s_vg[b])));
            } else {
                kv[b] = 0.0f; vv[b] = 0.0f;
            }
        }
        for (int h = 0; h < group; ++h) {
            float qh_v = q_r[h];
            for (int b = 0; b < tb; ++b) {
                float p = qh_v * kv[b];
                p += __shfl_down_sync(0xFFFFFFFFu, p, 16);
                p += __shfl_down_sync(0xFFFFFFFFu, p, 8);
                p += __shfl_down_sync(0xFFFFFFFFu, p, 4);
                p += __shfl_down_sync(0xFFFFFFFFu, p, 2);
                p += __shfl_down_sync(0xFFFFFFFFu, p, 1);
                if (lane == 0) s_wdot[wid][b * group + h] = p;
            }
        }
        __syncthreads();
        /* expf は head 数 (12) スレッドだけが計算（256 スレッドの冗長 SFU 演算を 21× 削減） */
        if (d < group) {
            float m_cur = s_mx[d];
            float l_cur = s_lsum[d];
            float scs[4];
            float m_new = m_cur;
            for (int b = 0; b < tb; ++b) {
                float s = 0.0f;
                int bh = b * group + d;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += s_wdot[w][bh];
                scs[b] = s;
                if (s > m_new) m_new = s;
            }
            float a_all = (m_cur == -INFINITY) ? 0.0f : expf(m_cur - m_new);
            l_cur *= a_all;
            s_alpha[0][d] = a_all;
            for (int b = 0; b < tb; ++b) {
                float bt = expf(scs[b] - m_new);
                s_beta[b][d] = bt;
                l_cur += bt;
            }
            s_mx[d] = m_new;
            s_lsum[d] = l_cur;
        }
        __syncthreads();
        /* 256 スレッドは pure FMA のみ（expf ゼロ） */
        for (int h = 0; h < group; ++h) {
            float a = acc[h] * s_alpha[0][h];
            for (int b = 0; b < tb; ++b) a = fmaf(s_beta[b][h], vv[b], a);
            acc[h] = a;
        }
    }

    for (int h = 0; h < group; ++h) {
        if (d == 0) {
            m_part[ml_base + h] = s_mx[h];
            l_part[ml_base + h] = s_lsum[h];
        }
        o_part[o_base + (int64_t)h * 256 + d] = acc[h];
    }
}

__global__ void k_qsa_post_merge_d256(
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const float* __restrict__ o_part,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int n, int kvh, int group, int S
) {
    int idx = blockIdx.x;
    int qh = kvh * group;
    int row = idx / qh;
    int qhead = idx - row * qh;
    int kh = qhead / group;
    int h = qhead - kh * group;
    int d = threadIdx.x;

    float gm = -INFINITY;
    for (int sp = 0; sp < S; ++sp) {
        int64_t ml_idx = (((int64_t)row * kvh + kh) * S + sp) * group + h;
        float m = m_part[ml_idx];
        if (m > gm) gm = m;
    }
    float gl = 0.0f;
    float go = 0.0f;
    for (int sp = 0; sp < S; ++sp) {
        int64_t ml_idx = (((int64_t)row * kvh + kh) * S + sp) * group + h;
        float l = l_part[ml_idx];
        if (l > 0.0f) {
            float m = m_part[ml_idx];
            float w = expf(m - gm);
            gl += l * w;
            go += o_part[ml_idx * 256 + d] * w;
        }
    }
    float ov = (gl > 0.0f) ? (go / gl) : 0.0f;
    float ov_bf = __bfloat162float(__float2bfloat16(ov));
    float gv = __bfloat162float(gate[(int64_t)idx * 256 + d]);
    float sig = 1.0f / (1.0f + expf(-gv));
    out[(int64_t)idx * 256 + d] = __float2bfloat16(ov_bf * sig);
}

extern "C" int vt_qsa_post_static_run(
    const void* q_ptr, const void* gate_ptr, const void* order_ptr,
    const void* meta_ptr, const void* pos_long_ptr, const void* kv_max_ptr,
    const void* buf_k_ptr, const void* buf_v_ptr, const void* buf_vs_ptr, const void* buf_vg_ptr,
    void* m_part_ptr, void* l_part_ptr, void* o_part_ptr,
    void* bad_flag_ptr, void* out_ptr,
    int n, int kvh, int group, int budget, int S, float k_scale, void* stream_ptr
) {
    if (n < 1 || n > 8 || kvh < 1 || group < 1 || group > 16 || S < 1 || S > 64) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid1(n * kvh, S);
    k_qsa_post_split_d256<<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const int64_t*>(order_ptr),
        reinterpret_cast<const int64_t*>(meta_ptr),
        reinterpret_cast<const int64_t*>(pos_long_ptr),
        reinterpret_cast<const int64_t*>(kv_max_ptr),
        reinterpret_cast<const uint8_t*>(buf_k_ptr),
        reinterpret_cast<const uint8_t*>(buf_v_ptr),
        reinterpret_cast<const uint8_t*>(buf_vs_ptr),
        reinterpret_cast<const float*>(buf_vg_ptr),
        reinterpret_cast<float*>(m_part_ptr),
        reinterpret_cast<float*>(l_part_ptr),
        reinterpret_cast<float*>(o_part_ptr),
        reinterpret_cast<int32_t*>(bad_flag_ptr),
        n, kvh, group, budget, S, k_scale
    );
    k_qsa_post_merge_d256<<<n * kvh * group, 256, 0, stream>>>(
        reinterpret_cast<const float*>(m_part_ptr),
        reinterpret_cast<const float*>(l_part_ptr),
        reinterpret_cast<const float*>(o_part_ptr),
        reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        n, kvh, group, S
    );
    return (int)cudaGetLastError();
}

__global__ void k_qsa_score_active_d128(
    const __nv_bfloat16* __restrict__ groups,  /* [cap+1, 128] */
    const float* __restrict__ q32,             /* [n, ih=4, 128] */
    const int64_t* __restrict__ g_row,         /* [n] */
    float* __restrict__ sc_out,                /* [n, cap] */
    int n, int cap, int budget
) {
    int g_max = (int)g_row[n - 1];
    int g_base = blockIdx.x * 4;
    if (g_max <= budget || g_base >= g_max) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = g_base + wid;
    if (g >= g_max || g >= cap) return;

    uint2 kv = __ldg(reinterpret_cast<const uint2*>(groups + (int64_t)g * 128 + (lane << 2)));
    float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
    float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));

    for (int r = 0; r < n; ++r) {
        if (g >= (int)g_row[r]) {
            if (lane == 0) sc_out[(int64_t)r * cap + g] = -1.0f;
            continue;
        }
        float sum_h = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qr = q32 + ((int64_t)r * 4 + h) * 128 + (lane << 2);
            float dot = k0.x * qr[0] + k0.y * qr[1] + k1.x * qr[2] + k1.y * qr[3];
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 16);
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 1);
            if (lane == 0 && dot > 0.0f) sum_h += dot;
        }
        if (lane == 0) sc_out[(int64_t)r * cap + g] = sum_h;
    }
}

__device__ __forceinline__ void qsa_radix_pick_desc(
    const uint32_t* s_hist, int nbins, int target,
    uint32_t* s_wsum, int* s_win_w, int* s_w_acc,
    uint32_t* out_bin, int* out_rem
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int per_t = nbins >> 8; /* nbins=2048 -> 8, nbins=1024 -> 4 */
    int hi = nbins - 1 - tid * per_t;
    uint32_t my = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < per_t) my += s_hist[hi - k];
    }
    uint32_t wsum = my;
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
    if (lane == 0) s_wsum[wid] = wsum;
    __syncthreads();
    if (tid == 0) {
        int acc = 0, win = 7;
        for (int w = 0; w < 8; ++w) {
            int c = (int)s_wsum[w];
            if (acc + c >= target) { win = w; break; }
            acc += c;
        }
        *s_win_w = win;
        *s_w_acc = acc;
    }
    __syncthreads();
    if (wid == *s_win_w) {
        uint32_t incl = my;
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += prev;
        }
        int base_acc = *s_w_acc;
        uint32_t hit = __ballot_sync(0xFFFFFFFFu, base_acc + (int)incl >= target);
        int win_lane = hit ? (__ffs(hit) - 1) : 31;
        if (lane == win_lane) {
            int acc = base_acc + (int)(incl - my);
            uint32_t chosen = (uint32_t)(hi - (per_t - 1));
            int rem = target - acc;
            for (int k = 0; k < per_t; ++k) {
                int c = (int)s_hist[hi - k];
                if (acc + c >= target) {
                    chosen = (uint32_t)(hi - k);
                    rem = target - acc;
                    break;
                }
                acc += c;
            }
            *out_bin = chosen;
            *out_rem = rem;
        }
    }
    __syncthreads();
}

__global__ void k_qsa_select_top_budget(
    const float* __restrict__ sc,      /* [n, cap] (non-negative for valid g < g_row[r]) */
    const int64_t* __restrict__ g_row, /* [n] */
    int64_t* __restrict__ order_out,   /* [n, budget] */
    int cap, int budget
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g_r = (int)g_row[r];
    int64_t* dst = order_out + (int64_t)r * budget;

    if (g_r <= budget) {
        for (int i = tid; i < budget; i += blockDim.x) dst[i] = (int64_t)i;
        return;
    }

    const float* srow = sc + (int64_t)r * cap;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[8];
    __shared__ int s_win_w, s_w_acc;
    __shared__ uint32_t s_p1, s_p2, s_p3;
    __shared__ int s_rem;
    __shared__ int s_pos;

    /* Pass 1: top 11 bits [30..20] */
    for (int i = tid; i < 2048; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    for (int g = tid; g < g_r; g += blockDim.x) {
        float v = srow[g];
        uint32_t b = (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
        atomicAdd(&s_hist[b >> 20], 1u);
    }
    __syncthreads();
    qsa_radix_pick_desc(s_hist, 2048, budget, s_wsum, &s_win_w, &s_w_acc, &s_p1, &s_rem);

    /* Pass 2: middle 10 bits [19..10] within s_p1 */
    for (int i = tid; i < 1024; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    uint32_t p1 = s_p1;
    for (int g = tid; g < g_r; g += blockDim.x) {
        float v = srow[g];
        uint32_t b = (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
        if ((b >> 20) == p1) atomicAdd(&s_hist[(b >> 10) & 0x3FFu], 1u);
    }
    __syncthreads();
    qsa_radix_pick_desc(s_hist, 1024, s_rem, s_wsum, &s_win_w, &s_w_acc, &s_p2, &s_rem);

    /* Pass 3: low 10 bits [9..0] within (s_p1, s_p2) */
    for (int i = tid; i < 1024; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
    uint32_t p12 = (p1 << 10) | s_p2;
    for (int g = tid; g < g_r; g += blockDim.x) {
        float v = srow[g];
        uint32_t b = (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
        if ((b >> 10) == p12) atomicAdd(&s_hist[b & 0x3FFu], 1u);
    }
    __syncthreads();
    qsa_radix_pick_desc(s_hist, 1024, s_rem, s_wsum, &s_win_w, &s_w_acc, &s_p3, &s_rem);
    if (tid == 0) s_pos = 0;
    __syncthreads();

    uint32_t thr = (p12 << 10) | s_p3;
    /* Emit strictly greater than thr */
    for (int g = tid; g < g_r; g += blockDim.x) {
        float v = srow[g];
        uint32_t b = (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
        if (b > thr) {
            int pos = atomicAdd(&s_pos, 1);
            if (pos < budget) dst[pos] = (int64_t)g;
        }
    }
    __syncthreads();
    /* Emit earliest ties equal to thr in ascending g order (256-way parallel, stable=True) */
    for (int base = 0; base < g_r && s_pos < budget; base += 256) {
        int g = base + tid;
        int match = 0;
        if (g < g_r) {
            float v = srow[g];
            uint32_t b = (v > 0.0f && isfinite(v)) ? __float_as_uint(v) : 0u;
            match = (b == thr);
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) s_wsum[wid] = (uint32_t)__popc(mask);
        __syncthreads();
        int w_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) w_off += (int)s_wsum[w];
        }
        if (match) {
            int rank = w_off + __popc(mask & ((1u << lane) - 1u));
            int p = s_pos + rank;
            if (p < budget) dst[p] = (int64_t)g;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += (int)s_wsum[w];
            s_pos += tot;
        }
        __syncthreads();
    }
}

extern "C" int vt_qsa_score_static_run(
    const void* groups_ptr, const void* q32_ptr, const void* g_row_ptr,
    void* sc_buf_ptr, void* order_out_ptr,
    int n, int cap, int budget, void* stream_ptr
) {
    if (n < 1 || n > 8 || cap < budget || budget < 1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int gblocks = (cap + 3) >> 2;
    k_qsa_score_active_d128<<<gblocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(groups_ptr),
        reinterpret_cast<const float*>(q32_ptr),
        reinterpret_cast<const int64_t*>(g_row_ptr),
        reinterpret_cast<float*>(sc_buf_ptr),
        n, cap, budget
    );
    k_qsa_select_top_budget<<<n, 256, 0, stream>>>(
        reinterpret_cast<const float*>(sc_buf_ptr),
        reinterpret_cast<const int64_t*>(g_row_ptr),
        reinterpret_cast<int64_t*>(order_out_ptr),
        cap, budget
    );
    return (int)cudaGetLastError();
}

/* ---- E-H39f: observe_mass (E=512, top-10 FP64 softmax + scatter) 単一融合カーネル（288 → 48 カーネル/step） ---- */

__global__ void k_observe_mass_e512(
    const __nv_bfloat16* __restrict__ logits,  /* [N, 512] */
    double* __restrict__ out,                  /* [N, 512] */
    int N
) {
    int row = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const __nv_bfloat16* row_in = logits + (int64_t)row * 512;
    double* row_out = out + (int64_t)row * 512;

    float rv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int c = (r << 5) + lane;
        rv[r] = __bfloat162float(row_in[c]);
        row_out[c] = 0.0;
    }

    double top_v[10];
    int top_i[10];
    for (int k = 0; k < 10; ++k) {
        float bv = rv[0];
        int bi = lane;
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            float v = rv[r];
            int idx = (r << 5) + lane;
            if (v > bv) { bv = v; bi = idx; }
        }
        warp_argmax_f32(bv, bi);
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if ((win_i & 31) == lane) {
            int wr = win_i >> 5;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r == wr) rv[r] = -INFINITY;
            }
        }
        if (lane == 0) {
            top_v[k] = (double)win_v;
            top_i[k] = win_i;
        }
    }

    if (lane == 0) {
        double mx = top_v[0];
        double ex[10];
        double sm = 0.0;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            double e = exp(top_v[k] - mx);
            ex[k] = e;
            sm += e;
        }
        double inv = 1.0 / sm;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            row_out[top_i[k]] = ex[k] * inv;
        }
    }
}

extern "C" int vt_observe_mass_e512_run(
    const void* logits_bf16, void* out_f64, int N, void* stream_ptr
) {
    if (N < 1 || N > 16) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_observe_mass_e512<<<1, N * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        reinterpret_cast<double*>(out_f64),
        N
    );
    return (int)cudaGetLastError();
}

/* ---- E-H40d: Prefill routing 用 1-warp/row 安定 top-10（＋任意の pool_mask による refill_select 融合） ---- */

__global__ void k_top10_e512(
    const float* __restrict__ logits,       /* [N, 512] FP32 */
    const uint8_t* __restrict__ pool_mask,  /* nullptr or [512] (mask_2d==0) or [N, 512] (mask_2d==1) */
    int64_t* __restrict__ out_ids,          /* [N, 10] */
    float* __restrict__ out_weights,        /* nullptr (top10 only) or [N, 10] (refill softmax) */
    uint8_t* __restrict__ out_usable,       /* nullptr or [N, 10] */
    int N, int mask_2d
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const float* row_in = logits + (int64_t)row * 512;
    const uint8_t* mask_row = (pool_mask == nullptr) ? nullptr
                              : (mask_2d ? (pool_mask + (int64_t)row * 512) : pool_mask);

    float rv[16];
    uint8_t mv[16];
    int my_first = 512;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int c = (r << 5) + lane;
        uint8_t m = (mask_row == nullptr) ? 1 : (mask_row[c] ? 1 : 0);
        mv[r] = m;
        rv[r] = m ? row_in[c] : -INFINITY;
        if (m && c < my_first) my_first = c;
    }
    /* filler = pool 内で最小の expert ID */
    int filler = my_first;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_xor_sync(0xFFFFFFFFu, filler, off);
        if (o < filler) filler = o;
    }
    if (filler >= 512) filler = 0;

    int top_i[10];
    float top_v[10];
    uint8_t top_u[10];
    for (int k = 0; k < 10; ++k) {
        float bv = rv[0];
        int bi = lane;
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            float v = rv[r];
            int idx = (r << 5) + lane;
            if (v > bv) { bv = v; bi = idx; }
        }
        warp_argmax_f32(bv, bi);
        float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        int win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        uint8_t win_u = (mask_row == nullptr) ? 1 : (isfinite(win_v) ? 1 : 0);
        if ((win_i & 31) == lane) {
            int wr = win_i >> 5;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r == wr) rv[r] = -INFINITY;
            }
        }
        if (lane == 0) {
            top_i[k] = win_u ? win_i : filler;
            top_v[k] = win_v;
            top_u[k] = win_u;
        }
    }

    if (lane == 0) {
        int64_t* dst_id = out_ids + (int64_t)row * 10;
        #pragma unroll
        for (int k = 0; k < 10; ++k) dst_id[k] = (int64_t)top_i[k];
        if (out_usable != nullptr) {
            uint8_t* dst_u = out_usable + (int64_t)row * 10;
            #pragma unroll
            for (int k = 0; k < 10; ++k) dst_u[k] = top_u[k];
        }
        if (out_weights != nullptr) {
            float mx = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                if (top_u[k] && top_v[k] > mx) mx = top_v[k];
            }
            float ex[10];
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                float e = top_u[k] ? expf(top_v[k] - mx) : 0.0f;
                ex[k] = e;
                sm += e;
            }
            float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            float* dst_w = out_weights + (int64_t)row * 10;
            #pragma unroll
            for (int k = 0; k < 10; ++k) dst_w[k] = top_u[k] ? (ex[k] * inv) : 0.0f;
        }
    }
}

extern "C" int vt_top10_e512_run(
    const void* logits_f32, const void* pool_mask_u8,
    void* out_ids_i64, void* out_weights_f32, void* out_usable_u8,
    int N, int mask_2d, void* stream_ptr
) {
    if (N < 1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (N + 3) >> 2;
    k_top10_e512<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const float*>(logits_f32),
        reinterpret_cast<const uint8_t*>(pool_mask_u8),
        reinterpret_cast<int64_t*>(out_ids_i64),
        reinterpret_cast<float*>(out_weights_f32),
        reinterpret_cast<uint8_t*>(out_usable_u8),
        N, mask_2d
    );
    return (int)cudaGetLastError();
}

/* ---------- Non-Routed NVFP4 Dense Kernels (Decode GEMV, Fused Gate+Up+SiLU, Prefill BF16 Dequant) ---------- */

__device__ __forceinline__ void init_nvfp4_f32_luts(float* s_e2m1, float* s_e4m3) {
    const float e2m1_f[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    if (threadIdx.x < 16) s_e2m1[threadIdx.x] = e2m1_f[threadIdx.x];
    init_e4m3_lut(s_e4m3);
}

__device__ __forceinline__ void unpack16_nvfp4_f32(uint2 w64, const float* __restrict__ s_e2m1, float* __restrict__ w) {
    w[0]  = s_e2m1[ w64.x        & 15u];
    w[1]  = s_e2m1[(w64.x >>  4) & 15u];
    w[2]  = s_e2m1[(w64.x >>  8) & 15u];
    w[3]  = s_e2m1[(w64.x >> 12) & 15u];
    w[4]  = s_e2m1[(w64.x >> 16) & 15u];
    w[5]  = s_e2m1[(w64.x >> 20) & 15u];
    w[6]  = s_e2m1[(w64.x >> 24) & 15u];
    w[7]  = s_e2m1[(w64.x >> 28) & 15u];
    w[8]  = s_e2m1[ w64.y        & 15u];
    w[9]  = s_e2m1[(w64.y >>  4) & 15u];
    w[10] = s_e2m1[(w64.y >>  8) & 15u];
    w[11] = s_e2m1[(w64.y >> 12) & 15u];
    w[12] = s_e2m1[(w64.y >> 16) & 15u];
    w[13] = s_e2m1[(w64.y >> 20) & 15u];
    w[14] = s_e2m1[(w64.y >> 24) & 15u];
    w[15] = s_e2m1[(w64.y >> 28) & 15u];
}

__device__ __forceinline__ float dot16_bf16_w(const __nv_bfloat16* __restrict__ x_ptr, const float* __restrict__ w) {
    const uint4* xp = reinterpret_cast<const uint4*>(x_ptr);
    uint4 xv0 = __ldg(xp);
    uint4 xv1 = __ldg(xp + 1);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.w));
    float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.x));
    float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.y));
    float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.z));
    float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.w));
    float s = 0.0f;
    s = fmaf(f0.x, w[0],  s); s = fmaf(f0.y, w[1],  s);
    s = fmaf(f1.x, w[2],  s); s = fmaf(f1.y, w[3],  s);
    s = fmaf(f2.x, w[4],  s); s = fmaf(f2.y, w[5],  s);
    s = fmaf(f3.x, w[6],  s); s = fmaf(f3.y, w[7],  s);
    s = fmaf(f4.x, w[8],  s); s = fmaf(f4.y, w[9],  s);
    s = fmaf(f5.x, w[10], s); s = fmaf(f5.y, w[11], s);
    s = fmaf(f6.x, w[12], s); s = fmaf(f6.y, w[13], s);
    s = fmaf(f7.x, w[14], s); s = fmaf(f7.y, w[15], s);
    return s;
}

template <int FIXED_M, bool OUT_F32>
__global__ void k_nvfp4_gemv_w16_u2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ block,
    const float* __restrict__ global_ptr,
    void* __restrict__ out,
    int M, int N, int K
) {
    __shared__ float s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_nvfp4_f32_luts(s_e2m1, s_e4m3);

    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o = blockIdx.x * 8 + half_warp;
    if (o >= N) return;

    int G = K >> 4;
    const uint2* wd2 = reinterpret_cast<const uint2*>(data + (int64_t)o * (K >> 1));
    const uint8_t* ws = block + (int64_t)o * G;

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < G; g += 16) {
        uint2 w64 = __ldg(wd2 + g);
        float sc = s_e4m3[__ldg(ws + g)];
        float w[16];
        unpack16_nvfp4_f32(w64, s_e2m1, w);
        int k = g << 4;
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                acc[m] = fmaf(dot16_bf16_w(x + (int64_t)m * K + k, w), sc, acc[m]);
            }
        }
    }

    float gscale = __ldg(global_ptr);
    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(hmask, v, 8, 16);
            v += __shfl_down_sync(hmask, v, 4, 16);
            v += __shfl_down_sync(hmask, v, 2, 16);
            v += __shfl_down_sync(hmask, v, 1, 16);
            if (lane == 0) {
                float res = v * gscale;
                if constexpr (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = res;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(res);
            }
        }
    }
}

template <int FIXED_M, bool OUT_F32>
__global__ void k_nvfp4_gemv_smalln_sk(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ block,
    const float* __restrict__ global_ptr,
    void* __restrict__ out,
    int M, int N, int K
) {
    __shared__ float s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_nvfp4_f32_luts(s_e2m1, s_e4m3);

    int o = blockIdx.x;
    if (o >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int G = K >> 4;
    const uint2* wd2 = reinterpret_cast<const uint2*>(data + (int64_t)o * (K >> 1));
    const uint8_t* ws = block + (int64_t)o * G;

    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    for (int g = tid; g < G; g += 256) {
        uint2 w64 = __ldg(wd2 + g);
        float sc = s_e4m3[__ldg(ws + g)];
        float w[16];
        unpack16_nvfp4_f32(w64, s_e2m1, w);
        int k = g << 4;
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                acc[m] = fmaf(dot16_bf16_w(x + (int64_t)m * K + k, w), sc, acc[m]);
            }
        }
    }

    __shared__ float s_part[8][FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_part[wid][m] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float gscale = __ldg(global_ptr);
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                float s = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) s += s_part[w_i][m];
                float res = s * gscale;
                if constexpr (OUT_F32) reinterpret_cast<float*>(out)[(int64_t)m * N + o] = res;
                else reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)m * N + o] = __float2bfloat16(res);
            }
        }
    }
}

extern "C" int vt_nvfp4_gemv_run(
    const void* x_bf16, const void* data_u8, const void* block_u8, const void* global_f32,
    void* out_ptr, int M, int N, int K, int out_f32, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 15) != 0 || N < 1) return -1;
    if ((((uintptr_t)x_bf16 & 15) != 0) || (((uintptr_t)data_u8 & 7) != 0)) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint8_t* data = reinterpret_cast<const uint8_t*>(data_u8);
    const uint8_t* block = reinterpret_cast<const uint8_t*>(block_u8);
    const float* glob = reinterpret_cast<const float*>(global_f32);
    bool use_sk = (N < 512) && (K >= 1024);
    int gn8 = (N + 7) >> 3;
    if (use_sk) {
        if (out_f32) {
            if (M == 1)      k_nvfp4_gemv_smalln_sk<1, true><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M == 4) k_nvfp4_gemv_smalln_sk<4, true><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M < 4)  k_nvfp4_gemv_smalln_sk<3, true><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else             k_nvfp4_gemv_smalln_sk<8, true><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
        } else {
            if (M == 1)      k_nvfp4_gemv_smalln_sk<1, false><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M == 4) k_nvfp4_gemv_smalln_sk<4, false><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M < 4)  k_nvfp4_gemv_smalln_sk<3, false><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else             k_nvfp4_gemv_smalln_sk<8, false><<<N, 256, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
        }
    } else {
        if (out_f32) {
            if (M == 1)      k_nvfp4_gemv_w16_u2<1, true><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M == 4) k_nvfp4_gemv_w16_u2<4, true><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M < 4)  k_nvfp4_gemv_w16_u2<3, true><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else             k_nvfp4_gemv_w16_u2<8, true><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
        } else {
            if (M == 1)      k_nvfp4_gemv_w16_u2<1, false><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M == 4) k_nvfp4_gemv_w16_u2<4, false><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else if (M < 4)  k_nvfp4_gemv_w16_u2<3, false><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
            else             k_nvfp4_gemv_w16_u2<8, false><<<gn8, 128, 0, stream>>>(x, data, block, glob, out_ptr, M, N, K);
        }
    }
    return (int)cudaGetLastError();
}

template <int FIXED_M>
__global__ void k_nvfp4_gate_up_silu_w16_u2(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_block, const float* __restrict__ g_glob,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_block, const float* __restrict__ u_glob,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    __shared__ float s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_nvfp4_f32_luts(s_e2m1, s_e4m3);

    int half_warp = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int o = blockIdx.x * 8 + half_warp;
    if (o >= N) return;

    int G = K >> 4;
    const uint2* gd2 = reinterpret_cast<const uint2*>(g_data + (int64_t)o * (K >> 1));
    const uint8_t* gs = g_block + (int64_t)o * G;
    const uint2* ud2 = reinterpret_cast<const uint2*>(u_data + (int64_t)o * (K >> 1));
    const uint8_t* us = u_block + (int64_t)o * G;

    float g_acc[FIXED_M];
    float u_acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int g = lane; g < G; g += 16) {
        uint2 gw64 = __ldg(gd2 + g);
        uint2 uw64 = __ldg(ud2 + g);
        float gsc = s_e4m3[__ldg(gs + g)];
        float usc = s_e4m3[__ldg(us + g)];
        float gw[16], uw[16];
        unpack16_nvfp4_f32(gw64, s_e2m1, gw);
        unpack16_nvfp4_f32(uw64, s_e2m1, uw);
        int k = g << 4;
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
                const __nv_bfloat16* xp = x + (int64_t)m * K + k;
                g_acc[m] = fmaf(dot16_bf16_w(xp, gw), gsc, g_acc[m]);
                u_acc[m] = fmaf(dot16_bf16_w(xp, uw), usc, u_acc[m]);
            }
        }
    }

    float g_gs = __ldg(g_glob);
    float u_gs = __ldg(u_glob);
    unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        if (FIXED_M == 1 || FIXED_M == 4 || m < M) {
            float gv = g_acc[m];
            float uv = u_acc[m];
            gv += __shfl_down_sync(hmask, gv, 8, 16); uv += __shfl_down_sync(hmask, uv, 8, 16);
            gv += __shfl_down_sync(hmask, gv, 4, 16); uv += __shfl_down_sync(hmask, uv, 4, 16);
            gv += __shfl_down_sync(hmask, gv, 2, 16); uv += __shfl_down_sync(hmask, uv, 2, 16);
            gv += __shfl_down_sync(hmask, gv, 1, 16); uv += __shfl_down_sync(hmask, uv, 1, 16);
            if (lane == 0) {
                gv *= g_gs;
                uv *= u_gs;
                float sg = __bfloat162float(__float2bfloat16(gv / (1.0f + expf(-gv))));
                float ub = __bfloat162float(__float2bfloat16(uv));
                out[(int64_t)m * N + o] = __float2bfloat16(sg * ub);
            }
        }
    }
}

extern "C" int vt_nvfp4_gate_up_silu_run(
    const void* x_bf16,
    const void* g_data_u8, const void* g_block_u8, const void* g_glob_f32,
    const void* u_data_u8, const void* u_block_u8, const void* u_glob_f32,
    void* out_bf16, int M, int N, int K, void* stream_ptr
) {
    if (M < 1 || M > 8 || (K & 15) != 0 || N < 1) return -1;
    if ((((uintptr_t)x_bf16 & 15) != 0) || (((uintptr_t)g_data_u8 & 7) != 0) || (((uintptr_t)u_data_u8 & 7) != 0)) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint8_t* gd = reinterpret_cast<const uint8_t*>(g_data_u8);
    const uint8_t* gb = reinterpret_cast<const uint8_t*>(g_block_u8);
    const float* gg = reinterpret_cast<const float*>(g_glob_f32);
    const uint8_t* ud = reinterpret_cast<const uint8_t*>(u_data_u8);
    const uint8_t* ub = reinterpret_cast<const uint8_t*>(u_block_u8);
    const float* ug = reinterpret_cast<const float*>(u_glob_f32);
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    int gn8 = (N + 7) >> 3;
    if (M == 1)      k_nvfp4_gate_up_silu_w16_u2<1><<<gn8, 128, 0, stream>>>(x, gd, gb, gg, ud, ub, ug, out, M, N, K);
    else if (M == 4) k_nvfp4_gate_up_silu_w16_u2<4><<<gn8, 128, 0, stream>>>(x, gd, gb, gg, ud, ub, ug, out, M, N, K);
    else if (M < 4)  k_nvfp4_gate_up_silu_w16_u2<3><<<gn8, 128, 0, stream>>>(x, gd, gb, gg, ud, ub, ug, out, M, N, K);
    else             k_nvfp4_gate_up_silu_w16_u2<8><<<gn8, 128, 0, stream>>>(x, gd, gb, gg, ud, ub, ug, out, M, N, K);
    return (int)cudaGetLastError();
}

__global__ void k_nvfp4_dequant_dense_bf16(
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ block,
    const float* __restrict__ global_ptr,
    __nv_bfloat16* __restrict__ out,
    int total_groups
) {
    __shared__ float s_e2m1[16];
    __shared__ float s_e4m3[256];
    init_nvfp4_f32_luts(s_e2m1, s_e4m3);

    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;

    float sc = s_e4m3[__ldg(block + g)] * __ldg(global_ptr);
    uint2 w64 = __ldg(reinterpret_cast<const uint2*>(data) + g);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (int64_t)g * 16);
    op[0] = __floats2bfloat162_rn(s_e2m1[ w64.x        & 15u] * sc, s_e2m1[(w64.x >>  4) & 15u] * sc);
    op[1] = __floats2bfloat162_rn(s_e2m1[(w64.x >>  8) & 15u] * sc, s_e2m1[(w64.x >> 12) & 15u] * sc);
    op[2] = __floats2bfloat162_rn(s_e2m1[(w64.x >> 16) & 15u] * sc, s_e2m1[(w64.x >> 20) & 15u] * sc);
    op[3] = __floats2bfloat162_rn(s_e2m1[(w64.x >> 24) & 15u] * sc, s_e2m1[(w64.x >> 28) & 15u] * sc);
    op[4] = __floats2bfloat162_rn(s_e2m1[ w64.y        & 15u] * sc, s_e2m1[(w64.y >>  4) & 15u] * sc);
    op[5] = __floats2bfloat162_rn(s_e2m1[(w64.y >>  8) & 15u] * sc, s_e2m1[(w64.y >> 12) & 15u] * sc);
    op[6] = __floats2bfloat162_rn(s_e2m1[(w64.y >> 16) & 15u] * sc, s_e2m1[(w64.y >> 20) & 15u] * sc);
    op[7] = __floats2bfloat162_rn(s_e2m1[(w64.y >> 24) & 15u] * sc, s_e2m1[(w64.y >> 28) & 15u] * sc);
}

extern "C" int vt_nvfp4_dequant_dense_bf16_run(
    const void* data_u8, const void* block_u8, const void* global_f32,
    void* out_bf16, int total_groups, void* stream_ptr
) {
    if (total_groups < 1) return -1;
    if (((uintptr_t)data_u8 & 7) != 0 || ((uintptr_t)out_bf16 & 3) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (total_groups + 255) >> 8;
    k_nvfp4_dequant_dense_bf16<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(data_u8),
        reinterpret_cast<const uint8_t*>(block_u8),
        reinterpret_cast<const float*>(global_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        total_groups
    );
    return (int)cudaGetLastError();
}

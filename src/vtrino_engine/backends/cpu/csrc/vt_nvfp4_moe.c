/*
 * Vtrino routed MoE の CPU kernel（NVFP4 W4A16）。Python から ctypes で読む素の共有ライブラリ（Python C API 非依存）。
 *
 * 数値の定義は参照 backend（backends/reference/ops.py の routed_moe・packed_linear・nvfp4_decode）と同じ:
 *   - 重み: BF16(E2M1 × (E4M3 block scale × FP32 global))。group16 ごとに m = E4M3×global（FP32）を作り、
 *     b1 = bf16(m)、b15 = bf16(1.5m) だけを丸める。E2M1 の大きさ {0,.5,1,1.5,2,3,4,6} は b1 か b15 の 2 冪倍
 *     （2 冪倍は丸めを変えない）なので、表 [0,.5b1,b1,b15,2b1,2b15,4b1,4b15] の値は参照の BF16 重みと全一致する。
 *   - gate・up の内積（FP32 積和）→ BF16、silu → BF16、×up → BF16（mixed）、down の内積 → BF16。
 *   - 出力は expert の logical ID 昇順に out = out + down×weight（FP32、fma にしない）。最後の BF16 化は呼出側。
 *   - 参照との差は内積の積和順（と BFDOT の中間丸め）だけ。
 * 経路: AVX2+FMA（x86-64）、NEON+BF16（aarch64 FEAT_BF16）、scalar（両方とも無い時・照合用）。
 * 高速化:
 *   - 重みの表は scale code（256 通り）ごとに行列単位で 1 回だけ作る（group ごとに作らない）。1 表 32 byte、行列 8 KiB。
 *   - SIMD 経路は x を group 内で「偶数要素 8 個→奇数要素 8 個」に並べ替えて持ち、nibble の並べ替えを省く。
 *     （byte j の下位 nibble が要素 2j、上位 nibble が要素 2j+1。）
 * 並列: 固定数の pthread worker（spin の後に condvar で待つ）。work item は動的に配る。
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1 /* E-H21: nanosleep（-std=c11 では隠れる） */
#endif
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#define VT_X86 1
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 12)
#define VT_HAS_AVXVNNI_COMPILER 1
#endif
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define VT_ARM 1
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

#define VT_API __attribute__((visibility("default")))
#define VT_ABI_VERSION 9 /* 4: vt_moe_raw_pairs、5: handshake、6: SSD 読込み、7: 先読み、8: IO thread・統計 12、9: INT8 経路・contiguous down・lock-free pool */
#define MAXG 512 /* 1 行の group 数の上限（K ≤ 8192） */
#define TAB_BYTES 64 /* E-H19: AVX-512 の符号付き 16 通り（FP32）。AVX2・scalar は先頭 8 個、NEON は先頭 32 byte を使う */
#define MAT_TAB (256 * TAB_BYTES)
#define TOK_CHUNK 8

enum {
    PATH_SCALAR = 0,
    PATH_AVX2 = 1,
    PATH_NEON_BF16 = 2,
    PATH_AVX512 = 3,
    PATH_SCALAR_INT8 = 4,
    PATH_AVX2_INT8 = 5,
    PATH_NEON_INT8 = 6,
};

static inline int is_int8_path(int path) { return path >= PATH_SCALAR_INT8; }

static const int8_t E2M1_X2_S8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

typedef struct {
    const uint8_t *gate, *gate_s, *up, *up_s, *down, *down_s; /* codes [O, K/2]、block scale [O, K/16]（E4M3） */
    float g_gate, g_up, g_down;                               /* 行列ごとの FP32 global */
} vt_expert;

static float E4M3[256];

static void init_e4m3(void) {
    for (int c = 0; c < 256; c++) {
        float sign = (c & 0x80) ? -1.0f : 1.0f;
        int e = (c >> 3) & 15, m = c & 7;
        if (e == 15 && m == 7) E4M3[c] = NAN;
        else if (e == 0) E4M3[c] = sign * ((float)m / 8.0f) * ldexpf(1.0f, -6);
        else E4M3[c] = sign * (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
    }
}

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
/* FP32 → BF16（RNE）を FP32 で返す（参照の torch .to(bfloat16) と同じ。NaN は入らない前提）。 */
static inline float bf16r(float f) { uint32_t u = f2u(f); return u2f((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u); }
static inline float bf16_to_f32(uint16_t h) { return u2f((uint32_t)h << 16); }
static inline uint16_t f32_to_bf16_exact(float f) { return (uint16_t)(f2u(f) >> 16); } /* 既に BF16 値のもの */

/* 要素 k（行内）の、SIMD 経路の並べ替え後の位置。 */
static inline long perm_pos(long k) { return (k & ~15L) + (k & 1) * 8 + ((k & 15) >> 1); }

static int PATH = -1;
#ifdef VT_X86
static int HAS_AVX_VNNI = 0;
#endif

/*
 * 行列 1 個ぶんの表（scale code 256 通り × 32 byte）。値は参照と同じ BF16 重み:
 *   大きさ [0, .5b1, b1, b15, 2b1, 2b15, 4b1, 4b15]（b1 = bf16(m)、b15 = bf16(1.5m)、m = E4M3×global）。
 *   scalar・AVX2: FP32 の大きさ 8 個（符号は nibble の bit3 で反転）。
 *   NEON: 符号付きの nibble 16 通りの BF16 を、下位 byte 16 個・上位 byte 16 個に分けて持つ（vqtbl1q で引く）。
 */
static void build_table(float glob, int path, uint8_t *T) {
    for (int s = 0; s < 256; s++) {
        float m = E4M3[s] * glob;
        float b1 = bf16r(m), b15 = bf16r(1.5f * m);
        float mag[8] = {0.0f, 0.5f * b1, b1, b15, 2.0f * b1, 2.0f * b15, 4.0f * b1, 4.0f * b15};
        uint8_t *t = T + (long)s * TAB_BYTES;
        if (path == PATH_NEON_BF16) {
            for (int n = 0; n < 16; n++) {
                uint16_t h = f32_to_bf16_exact((n & 8) ? -mag[n & 7] : mag[n & 7]);
                t[n] = (uint8_t)(h & 0xFF);
                t[16 + n] = (uint8_t)(h >> 8);
            }
        } else {
            /* 大きさ 8 個、続けて符号を反転した 8 個（AVX-512 は nibble の値 0〜15 で直接引く。-0.0 も AVX2 の符号反転と同じ） */
            float signed16[16];
            for (int n = 0; n < 8; n++) { signed16[n] = mag[n]; signed16[8 + n] = -mag[n]; }
            memcpy(t, signed16, sizeof(signed16));
        }
    }
}

/* ---- 1 行 × 最大 TOK_CHUNK token の内積 --------------------------------------------------------------
 * x[t]: scalar は FP32（自然順）、AVX2 は FP32（並べ替え後）、NEON は BF16（並べ替え後）。acc[t] に FP32 内積。 */

static void dot_scalar(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                       const void *const *xs, int nt, float *acc) {
    float w[16];
    for (int t = 0; t < nt; t++) acc[t] = 0.0f;
    for (int g = 0; g < K / 16; g++) {
        const float *tab = (const float *)(const void *)(T + (long)scales[g] * TAB_BYTES);
        for (int j = 0; j < 8; j++) {
            uint8_t b = codes[g * 8 + j];
            uint8_t lo = b & 15, hi = b >> 4;
            w[2 * j] = (lo & 8) ? -tab[lo & 7] : tab[lo & 7];
            w[2 * j + 1] = (hi & 8) ? -tab[hi & 7] : tab[hi & 7];
        }
        for (int t = 0; t < nt; t++) {
            const float *x = (const float *)xs[t] + g * 16;
            float s = acc[t];
            for (int k = 0; k < 16; k++) s += x[k] * w[k];
            acc[t] = s;
        }
    }
}

#ifdef VT_X86
/* 8 nibble（int32 lane）→ 符号付き FP32 重み。permutevar は下位 3 bit で引き、bit3 を bit31 へ移して符号にする。 */
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 avx2_w(__m256 tab, __m256i e) {
    return _mm256_xor_ps(_mm256_permutevar8x32_ps(tab, e),
                         _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(e, 28), _mm256_set1_epi32((int)0x80000000u))));
}

/* NT は compile 時の定数（1〜4）。累積を register に置くため、token 数ごとに展開する（E-H18 P1、2026-12-02）。
 * token ごとの積和順（a0・a1 の 2 本に group ごとに足し、最後に a0+a1 を水平和）は従来と同じなので値は bit 一致。 */
__attribute__((target("avx2,fma"), always_inline))
static inline void dot_avx2_nt(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                               const void *const *xs, float *acc, const int NT) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    int G = K / 16;
    __m256 a0[4], a1[4];
    const float *xp[4];
    for (int t = 0; t < NT; t++) { a0[t] = a1[t] = _mm256_setzero_ps(); xp[t] = (const float *)xs[t]; }
    /* E-H19（2026-12-06、Ryzen 5 3600 の実測で 1 core あたり group 1 個に約 11 cycle、展開の命令数が律速）:
     * 2 group ずつ（16 byte の読み 1 回で 2 group の nibble）、先読みつき。token ごとの積和順（a0・a1 へ group の順に足す）は
     * 1 group ずつと同じなので値は bit 一致（kbench で確認）。端の 1 group は下の従来の loop。 */
    int g = 0;
    for (; g + 1 < G; g += 2) {
        _mm_prefetch((const char *)(codes + g * 8 + 512), _MM_HINT_T0);
        __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)(codes + g * 8));
        __m128i lo8 = _mm_and_si128(v2, m4), hi8 = _mm_and_si128(_mm_srli_epi16(v2, 4), m4);
        __m256 tabA = _mm256_loadu_ps((const float *)(const void *)(T + (long)scales[g] * TAB_BYTES));
        __m256 tabB = _mm256_loadu_ps((const float *)(const void *)(T + (long)scales[g + 1] * TAB_BYTES));
        __m256 wA0 = avx2_w(tabA, _mm256_cvtepu8_epi32(lo8)), wA1 = avx2_w(tabA, _mm256_cvtepu8_epi32(hi8));
        __m256 wB0 = avx2_w(tabB, _mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8)));
        __m256 wB1 = avx2_w(tabB, _mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8)));
        for (int t = 0; t < NT; t++) {
            const float *x = xp[t] + g * 16;
            a0[t] = _mm256_fmadd_ps(wA0, _mm256_loadu_ps(x), a0[t]);
            a1[t] = _mm256_fmadd_ps(wA1, _mm256_loadu_ps(x + 8), a1[t]);
            a0[t] = _mm256_fmadd_ps(wB0, _mm256_loadu_ps(x + 16), a0[t]);
            a1[t] = _mm256_fmadd_ps(wB1, _mm256_loadu_ps(x + 24), a1[t]);
        }
    }
    for (; g < G; g++) {
        __m256 tab = _mm256_loadu_ps((const float *)(const void *)(T + (long)scales[g] * TAB_BYTES));
        __m128i v = _mm_loadl_epi64((const __m128i *)(const void *)(codes + g * 8));
        __m256i lo = _mm256_cvtepu8_epi32(_mm_and_si128(v, m4));                       /* 偶数要素 8 個 */
        __m256i hi = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v, 4), m4));    /* 奇数要素 8 個 */
        __m256 w0 = avx2_w(tab, lo), w1 = avx2_w(tab, hi);
        for (int t = 0; t < NT; t++) {
            const float *x = xp[t] + g * 16;
            a0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a0[t]);
            a1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), a1[t]);
        }
    }
    for (int t = 0; t < NT; t++) {
        __m256 v = _mm256_add_ps(a0[t], a1[t]);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        acc[t] = _mm_cvtss_f32(s);
    }
}

__attribute__((target("avx2,fma")))
static void dot_avx2(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                     const void *const *xs, int nt, float *acc) {
    /* 4 token ずつ（16 本の ymm に累積 8 本＋表・重み）。5 token 以上は重みの展開をもう 1 回する。 */
    for (int t0 = 0; t0 < nt; t0 += 4) {
        int n = nt - t0 < 4 ? nt - t0 : 4;
        switch (n) {
        case 1: dot_avx2_nt(codes, scales, K, T, xs + t0, acc + t0, 1); break;
        case 2: dot_avx2_nt(codes, scales, K, T, xs + t0, acc + t0, 2); break;
        case 3: dot_avx2_nt(codes, scales, K, T, xs + t0, acc + t0, 3); break;
        default: dot_avx2_nt(codes, scales, K, T, xs + t0, acc + t0, 4); break;
        }
    }
}

/* E-H19: AVX-512（32 本の zmm、16 通りの permute）。lane 0〜7 が偶数要素（AVX2 の a0）、lane 8〜15 が奇数要素（a1）で、
 * lane ごとの積和の順と最後の和（a0+a1 → 128bit の半分ずつ → hadd 2 回）は AVX2 と同じなので値は bit 一致。
 * 展開は group ごとに permute 1 回（符号の and・xor が要らない）。token は 8 個まで展開 1 回で済む。 */
__attribute__((target("avx512f,avx2,fma"), always_inline))
static inline void dot_avx512_nt(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                                 const void *const *xs, float *acc, const int NT) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    int G = K / 16;
    __m512 a[8];
    const float *xp[8];
    for (int t = 0; t < NT; t++) { a[t] = _mm512_setzero_ps(); xp[t] = (const float *)xs[t]; }
    for (int g = 0; g < G; g++) {
        __m512 tab = _mm512_loadu_ps((const float *)(const void *)(T + (long)scales[g] * TAB_BYTES));
        __m128i v = _mm_loadl_epi64((const __m128i *)(const void *)(codes + g * 8));
        __m128i lo = _mm_and_si128(v, m4), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
        __m512 w = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo, hi)), tab);
        for (int t = 0; t < NT; t++) a[t] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp[t] + g * 16), a[t]);
    }
    for (int t = 0; t < NT; t++) {
        __m256 a0 = _mm512_castps512_ps256(a[t]);
        __m256 a1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a[t]), 1));
        __m256 v = _mm256_add_ps(a0, a1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        acc[t] = _mm_cvtss_f32(s);
    }
}

__attribute__((target("avx512f,avx2,fma")))
static void dot_avx512(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                       const void *const *xs, int nt, float *acc) {
    switch (nt) {
    case 1: dot_avx512_nt(codes, scales, K, T, xs, acc, 1); break;
    case 2: dot_avx512_nt(codes, scales, K, T, xs, acc, 2); break;
    case 3: dot_avx512_nt(codes, scales, K, T, xs, acc, 3); break;
    case 4: dot_avx512_nt(codes, scales, K, T, xs, acc, 4); break;
    case 5: dot_avx512_nt(codes, scales, K, T, xs, acc, 5); break;
    case 6: dot_avx512_nt(codes, scales, K, T, xs, acc, 6); break;
    case 7: dot_avx512_nt(codes, scales, K, T, xs, acc, 7); break;
    default: dot_avx512_nt(codes, scales, K, T, xs, acc, 8); break;
    }
}
#endif

#ifdef VT_ARM
/* 8 byte（16 nibble）→ BF16 の重み 2 本（偶数要素 8 個・奇数要素 8 個）。表引き 2 回と zip 2 回。 */
__attribute__((target("bf16"), always_inline))
static inline void neon_decode(const uint8_t *c8, const uint8_t *t, bfloat16x8_t *w0, bfloat16x8_t *w1) {
    uint8x8_t v = vld1_u8(c8);
    uint8x16_t z = vcombine_u8(vand_u8(v, vdup_n_u8(0x0F)), vshr_n_u8(v, 4));
    uint8x16_t lo = vqtbl1q_u8(vld1q_u8(t), z), hi = vqtbl1q_u8(vld1q_u8(t + 16), z);
    *w0 = vreinterpretq_bf16_u8(vzip1q_u8(lo, hi));
    *w1 = vreinterpretq_bf16_u8(vzip2q_u8(lo, hi));
}

/* 2〜8 token の内積（NT は compile 時の定数）。token ごとに a0・a1 の 2 本へ group ごとに足し、最後に a0+a1 を水平和（従来と同じ順）。 */
__attribute__((target("bf16"), always_inline))
static inline void dot_neon_nt(const uint8_t *codes, const uint8_t *scales, int G, const uint8_t *T,
                               const void *const *xs, float *acc, const int NT) {
    float32x4_t a0[TOK_CHUNK], a1[TOK_CHUNK];
    const uint16_t *xp[TOK_CHUNK];
    for (int t = 0; t < NT; t++) { a0[t] = a1[t] = vdupq_n_f32(0.0f); xp[t] = (const uint16_t *)xs[t]; }
    for (int g = 0; g < G; g++) {
        bfloat16x8_t w0, w1;
        neon_decode(codes + g * 8, T + (long)scales[g] * TAB_BYTES, &w0, &w1);
        for (int t = 0; t < NT; t++) {
            const uint16_t *x = xp[t] + g * 16;
            a0[t] = vbfdotq_f32(a0[t], w0, vreinterpretq_bf16_u16(vld1q_u16(x)));
            a1[t] = vbfdotq_f32(a1[t], w1, vreinterpretq_bf16_u16(vld1q_u16(x + 8)));
        }
    }
    for (int t = 0; t < NT; t++) acc[t] = vaddvq_f32(vaddq_f32(a0[t], a1[t]));
}

__attribute__((target("bf16")))
static void dot_neon_bf16(const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T,
                          const void *const *xs, int nt, float *acc) {
    int G = K / 16;
    if (nt == 1) { /* decode の主経路: 独立な 4 本の累積で BFDOT の待ちを隠す */
        const uint16_t *x = xs[0];
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        int g = 0;
        for (; g + 1 < G; g += 2) {
            bfloat16x8_t w0, w1, w2, w3;
            neon_decode(codes + g * 8, T + (long)scales[g] * TAB_BYTES, &w0, &w1);
            neon_decode(codes + g * 8 + 8, T + (long)scales[g + 1] * TAB_BYTES, &w2, &w3);
            a0 = vbfdotq_f32(a0, w0, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16)));
            a1 = vbfdotq_f32(a1, w1, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16 + 8)));
            a2 = vbfdotq_f32(a2, w2, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16 + 16)));
            a3 = vbfdotq_f32(a3, w3, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16 + 24)));
        }
        if (g < G) {
            bfloat16x8_t w0, w1;
            neon_decode(codes + g * 8, T + (long)scales[g] * TAB_BYTES, &w0, &w1);
            a0 = vbfdotq_f32(a0, w0, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16)));
            a1 = vbfdotq_f32(a1, w1, vreinterpretq_bf16_u16(vld1q_u16(x + g * 16 + 8)));
        }
        acc[0] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        return;
    }
    switch (nt) { /* token 数ごとに展開（累積を register に置く。積和順は従来と同じで値は bit 一致、E-H18 P1） */
    case 2: dot_neon_nt(codes, scales, G, T, xs, acc, 2); return;
    case 3: dot_neon_nt(codes, scales, G, T, xs, acc, 3); return;
    case 4: dot_neon_nt(codes, scales, G, T, xs, acc, 4); return;
    case 5: dot_neon_nt(codes, scales, G, T, xs, acc, 5); return;
    case 6: dot_neon_nt(codes, scales, G, T, xs, acc, 6); return;
    case 7: dot_neon_nt(codes, scales, G, T, xs, acc, 7); return;
    default: dot_neon_nt(codes, scales, G, T, xs, acc, 8); return;
    }
}
#endif

/* ---- INT8（q8_16 × 2×E2M1）内積経路: 行列ごとの 16KB LUT 構築・参照を廃止し、1 命令 LUT（vpshufb / vqtbl1q）＋整数積和 ---- */

static inline void quantize_group16_perm(const float *v16, int8_t *q16, float *scale_out) {
    float amax = 0.0f;
    for (int j = 0; j < 16; j++) {
        float a = fabsf(v16[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        *scale_out = 0.0f;
        memset(q16, 0, 16);
        return;
    }
    float s = amax / 127.0f;
    float inv = 127.0f / amax;
    *scale_out = s;
    for (int j = 0; j < 16; j++) {
        int q = (int)lrintf(v16[j] * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        q16[(j & 1) * 8 + (j >> 1)] = (int8_t)q;
    }
}

static void prepare_x_int8(const uint16_t *xb, long R, int K, int8_t *xq, float *xs) {
    int G = K / 16;
    float tmp[16];
    for (long r = 0; r < R; r++) {
        const uint16_t *src = xb + r * K;
        int8_t *dq = xq + r * K;
        float *ds = xs + r * G;
        for (int g = 0; g < G; g++) {
            for (int j = 0; j < 16; j++) tmp[j] = bf16_to_f32(src[g * 16 + j]);
            quantize_group16_perm(tmp, dq + g * 16, ds + g);
        }
    }
}

static void dot_scalar_int8(const uint8_t *codes, const uint8_t *scales, int K, float glob,
                            const int8_t *const *xqs, const float *const *xss, int nt, float *acc) {
    int G = K / 16;
    int8_t w[16];
    for (int t = 0; t < nt; t++) acc[t] = 0.0f;
    for (int g = 0; g < G; g++) {
        for (int j = 0; j < 8; j++) {
            uint8_t b = codes[g * 8 + j];
            w[j] = E2M1_X2_S8[b & 15];
            w[8 + j] = E2M1_X2_S8[b >> 4];
        }
        float ws = E4M3[scales[g]];
        for (int t = 0; t < nt; t++) {
            const int8_t *q = xqs[t] + g * 16;
            int32_t s = 0;
            for (int j = 0; j < 16; j++) s += (int32_t)q[j] * (int32_t)w[j];
            acc[t] += (float)s * (ws * xss[t][g]);
        }
    }
    float half_g = 0.5f * glob;
    for (int t = 0; t < nt; t++) acc[t] *= half_g;
}

#ifdef VT_X86
__attribute__((target("avx2,fma"), always_inline))
static inline void dot_avx2_int8_nt(const uint8_t *codes, const uint8_t *scales, int K, float glob,
                                    const int8_t *const *xqs, const float *const *xss, float *acc, const int NT) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i lut_s8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8));
    const __m256i ones16 = _mm256_set1_epi16(1);
    int G = K / 16;
    __m128 acc4[4];
    const int8_t *qp[4];
    const float *sp[4];
    for (int t = 0; t < NT; t++) {
        acc4[t] = _mm_setzero_ps();
        qp[t] = xqs[t];
        sp[t] = xss[t];
    }
    int g = 0;
    for (; g + 3 < G; g += 4) {
        _mm_prefetch((const char *)(codes + g * 8 + 512), _MM_HINT_T0);
        __m128i v_a = _mm_loadu_si128((const __m128i *)(const void *)(codes + g * 8));
        __m128i v_b = _mm_loadu_si128((const __m128i *)(const void *)(codes + g * 8 + 16));
        __m128i lo_a = _mm_and_si128(v_a, m4), hi_a = _mm_and_si128(_mm_srli_epi16(v_a, 4), m4);
        __m128i lo_b = _mm_and_si128(v_b, m4), hi_b = _mm_and_si128(_mm_srli_epi16(v_b, 4), m4);
        __m256i nib_a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo_a, hi_a)),
                                                _mm_unpackhi_epi64(lo_a, hi_a), 1);
        __m256i nib_b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo_b, hi_b)),
                                                _mm_unpackhi_epi64(lo_b, hi_b), 1);
        __m256i ws8_a = _mm256_shuffle_epi8(lut_s8, nib_a);
        __m256i ws8_b = _mm256_shuffle_epi8(lut_s8, nib_b);
        __m256i wu8_a = _mm256_abs_epi8(ws8_a);
        __m256i wu8_b = _mm256_abs_epi8(ws8_b);
        __m128 ws4 = _mm_setr_ps(E4M3[scales[g]], E4M3[scales[g + 1]], E4M3[scales[g + 2]], E4M3[scales[g + 3]]);
        for (int t = 0; t < NT; t++) {
            __m256i xa = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16));
            __m256i xb = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16 + 32));
            __m256i p32_a = _mm256_madd_epi16(_mm256_maddubs_epi16(wu8_a, _mm256_sign_epi8(xa, ws8_a)), ones16);
            __m256i p32_b = _mm256_madd_epi16(_mm256_maddubs_epi16(wu8_b, _mm256_sign_epi8(xb, ws8_b)), ones16);
            __m256i h1 = _mm256_hadd_epi32(p32_a, p32_b);
            __m256i h2 = _mm256_hadd_epi32(h1, h1);
            __m128i d4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
            __m128 xs4 = _mm_loadu_ps(sp[t] + g);
            acc4[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), _mm_mul_ps(ws4, xs4), acc4[t]);
        }
    }
    float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8);
    const __m128i ones128 = _mm_set1_epi16(1);
    for (; g < G; g++) {
        __m128i v = _mm_loadl_epi64((const __m128i *)(const void *)(codes + g * 8));
        __m128i lo = _mm_and_si128(v, m4), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
        __m128i nib = _mm_unpacklo_epi64(lo, hi);
        __m128i ws8 = _mm_shuffle_epi8(lut128, nib);
        __m128i wu8 = _mm_abs_epi8(ws8);
        float ws = E4M3[scales[g]];
        for (int t = 0; t < NT; t++) {
            __m128i x16 = _mm_loadu_si128((const __m128i *)(const void *)(qp[t] + g * 16));
            __m128i p32 = _mm_madd_epi16(_mm_maddubs_epi16(wu8, _mm_sign_epi8(x16, ws8)), ones128);
            p32 = _mm_hadd_epi32(p32, p32);
            p32 = _mm_hadd_epi32(p32, p32);
            tail[t] += (float)_mm_cvtsi128_si32(p32) * (ws * sp[t][g]);
        }
    }
    float half_g = 0.5f * glob;
    for (int t = 0; t < NT; t++) {
        __m128 s = _mm_hadd_ps(acc4[t], acc4[t]);
        s = _mm_hadd_ps(s, s);
        acc[t] = (_mm_cvtss_f32(s) + tail[t]) * half_g;
    }
}

__attribute__((target("avx2,fma")))
static void dot_avx2_int8(const uint8_t *codes, const uint8_t *scales, int K, float glob,
                          const int8_t *const *xqs, const float *const *xss, int nt, float *acc) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        int n = nt - t0 < 4 ? nt - t0 : 4;
        switch (n) {
        case 1: dot_avx2_int8_nt(codes, scales, K, glob, xqs + t0, xss + t0, acc + t0, 1); break;
        case 2: dot_avx2_int8_nt(codes, scales, K, glob, xqs + t0, xss + t0, acc + t0, 2); break;
        case 3: dot_avx2_int8_nt(codes, scales, K, glob, xqs + t0, xss + t0, acc + t0, 3); break;
        default: dot_avx2_int8_nt(codes, scales, K, glob, xqs + t0, xss + t0, acc + t0, 4); break;
        }
    }
}

/* E-H39b: 2 行同時 INT8 内積（x のロードを 2 行で共有し、命令並列性を倍増。結果は単行版と bit 一致） */
__attribute__((target("avx2,fma"), always_inline))
static inline void dot2_avx2_int8_nt(const uint8_t *c0, const uint8_t *s0, float g0,
                                     const uint8_t *c1, const uint8_t *s1, float g1,
                                     int K, const int8_t *const *xqs, const float *const *xss,
                                     float *acc0, float *acc1, const int NT) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i lut_s8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8));
    const __m256i ones16 = _mm256_set1_epi16(1);
    int G = K / 16;
    __m128 a0[4], a1[4];
    const int8_t *qp[4];
    const float *sp[4];
    for (int t = 0; t < NT; t++) {
        a0[t] = _mm_setzero_ps();
        a1[t] = _mm_setzero_ps();
        qp[t] = xqs[t];
        sp[t] = xss[t];
    }
    int g = 0;
    for (; g + 3 < G; g += 4) {
        _mm_prefetch((const char *)(c0 + g * 8 + 512), _MM_HINT_T0);
        _mm_prefetch((const char *)(c1 + g * 8 + 512), _MM_HINT_T0);
        __m128i v0a = _mm_loadu_si128((const __m128i *)(const void *)(c0 + g * 8));
        __m128i v0b = _mm_loadu_si128((const __m128i *)(const void *)(c0 + g * 8 + 16));
        __m128i v1a = _mm_loadu_si128((const __m128i *)(const void *)(c1 + g * 8));
        __m128i v1b = _mm_loadu_si128((const __m128i *)(const void *)(c1 + g * 8 + 16));
        __m128i lo0a = _mm_and_si128(v0a, m4), hi0a = _mm_and_si128(_mm_srli_epi16(v0a, 4), m4);
        __m128i lo0b = _mm_and_si128(v0b, m4), hi0b = _mm_and_si128(_mm_srli_epi16(v0b, 4), m4);
        __m128i lo1a = _mm_and_si128(v1a, m4), hi1a = _mm_and_si128(_mm_srli_epi16(v1a, 4), m4);
        __m128i lo1b = _mm_and_si128(v1b, m4), hi1b = _mm_and_si128(_mm_srli_epi16(v1b, 4), m4);
        __m256i n0a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo0a, hi0a)), _mm_unpackhi_epi64(lo0a, hi0a), 1);
        __m256i n0b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo0b, hi0b)), _mm_unpackhi_epi64(lo0b, hi0b), 1);
        __m256i n1a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo1a, hi1a)), _mm_unpackhi_epi64(lo1a, hi1a), 1);
        __m256i n1b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo1b, hi1b)), _mm_unpackhi_epi64(lo1b, hi1b), 1);
        __m256i ws0a = _mm256_shuffle_epi8(lut_s8, n0a), wu0a = _mm256_abs_epi8(ws0a);
        __m256i ws0b = _mm256_shuffle_epi8(lut_s8, n0b), wu0b = _mm256_abs_epi8(ws0b);
        __m256i ws1a = _mm256_shuffle_epi8(lut_s8, n1a), wu1a = _mm256_abs_epi8(ws1a);
        __m256i ws1b = _mm256_shuffle_epi8(lut_s8, n1b), wu1b = _mm256_abs_epi8(ws1b);
        __m128 ws0_4 = _mm_setr_ps(E4M3[s0[g]], E4M3[s0[g + 1]], E4M3[s0[g + 2]], E4M3[s0[g + 3]]);
        __m128 ws1_4 = _mm_setr_ps(E4M3[s1[g]], E4M3[s1[g + 1]], E4M3[s1[g + 2]], E4M3[s1[g + 3]]);
        for (int t = 0; t < NT; t++) {
            __m256i xa = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16));
            __m256i xb = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16 + 32));
            __m128 xs4 = _mm_loadu_ps(sp[t] + g);
            __m256i p0a = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0a, _mm256_sign_epi8(xa, ws0a)), ones16);
            __m256i p0b = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0b, _mm256_sign_epi8(xb, ws0b)), ones16);
            __m256i h01 = _mm256_hadd_epi32(p0a, p0b);
            __m256i h02 = _mm256_hadd_epi32(h01, h01);
            __m128i d0 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h02), _mm256_extracti128_si256(h02, 1));
            a0[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(ws0_4, xs4), a0[t]);

            __m256i p1a = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1a, _mm256_sign_epi8(xa, ws1a)), ones16);
            __m256i p1b = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1b, _mm256_sign_epi8(xb, ws1b)), ones16);
            __m256i h11 = _mm256_hadd_epi32(p1a, p1b);
            __m256i h12 = _mm256_hadd_epi32(h11, h11);
            __m128i d1 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h12), _mm256_extracti128_si256(h12, 1));
            a1[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(ws1_4, xs4), a1[t]);
        }
    }
    float tail0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, tail1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8);
    const __m128i ones128 = _mm_set1_epi16(1);
    for (; g < G; g++) {
        __m128i v0 = _mm_loadl_epi64((const __m128i *)(const void *)(c0 + g * 8));
        __m128i v1 = _mm_loadl_epi64((const __m128i *)(const void *)(c1 + g * 8));
        __m128i n0 = _mm_unpacklo_epi64(_mm_and_si128(v0, m4), _mm_and_si128(_mm_srli_epi16(v0, 4), m4));
        __m128i n1 = _mm_unpacklo_epi64(_mm_and_si128(v1, m4), _mm_and_si128(_mm_srli_epi16(v1, 4), m4));
        __m128i ws0 = _mm_shuffle_epi8(lut128, n0), wu0 = _mm_abs_epi8(ws0);
        __m128i ws1 = _mm_shuffle_epi8(lut128, n1), wu1 = _mm_abs_epi8(ws1);
        float wsc0 = E4M3[s0[g]], wsc1 = E4M3[s1[g]];
        for (int t = 0; t < NT; t++) {
            __m128i x16 = _mm_loadu_si128((const __m128i *)(const void *)(qp[t] + g * 16));
            float xsc = sp[t][g];
            __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(wu0, _mm_sign_epi8(x16, ws0)), ones128);
            p0 = _mm_hadd_epi32(p0, p0); p0 = _mm_hadd_epi32(p0, p0);
            tail0[t] += (float)_mm_cvtsi128_si32(p0) * (wsc0 * xsc);
            __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(wu1, _mm_sign_epi8(x16, ws1)), ones128);
            p1 = _mm_hadd_epi32(p1, p1); p1 = _mm_hadd_epi32(p1, p1);
            tail1[t] += (float)_mm_cvtsi128_si32(p1) * (wsc1 * xsc);
        }
    }
    float hg0 = 0.5f * g0, hg1 = 0.5f * g1;
    for (int t = 0; t < NT; t++) {
        __m128 r0 = _mm_hadd_ps(a0[t], a0[t]); r0 = _mm_hadd_ps(r0, r0);
        acc0[t] = (_mm_cvtss_f32(r0) + tail0[t]) * hg0;
        __m128 r1 = _mm_hadd_ps(a1[t], a1[t]); r1 = _mm_hadd_ps(r1, r1);
        acc1[t] = (_mm_cvtss_f32(r1) + tail1[t]) * hg1;
    }
}

__attribute__((target("avx2,fma")))
static void dot2_avx2_int8(const uint8_t *c0, const uint8_t *s0, float g0,
                           const uint8_t *c1, const uint8_t *s1, float g1,
                           int K, const int8_t *const *xqs, const float *const *xss, int nt, float *acc0, float *acc1) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        int n = nt - t0 < 4 ? nt - t0 : 4;
        switch (n) {
        case 1: dot2_avx2_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 1); break;
        case 2: dot2_avx2_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 2); break;
        case 3: dot2_avx2_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 3); break;
        default: dot2_avx2_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 4); break;
        }
    }
}

#ifdef VT_HAS_AVXVNNI_COMPILER
/* E-H39b: Alder Lake 等の AVX-VNNI（vpdpbusd）による 2 行同時 INT8 内積（maddubs+madd を 1 命令化、bit 完全一致） */
__attribute__((target("avx2,fma,avxvnni"), always_inline))
static inline void dot2_avx_vnni_int8_nt(const uint8_t *c0, const uint8_t *s0, float g0,
                                         const uint8_t *c1, const uint8_t *s1, float g1,
                                         int K, const int8_t *const *xqs, const float *const *xss,
                                         float *acc0, float *acc1, const int NT) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i lut_s8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8));
    const __m256i zero = _mm256_setzero_si256();
    int G = K / 16;
    __m128 a0[4], a1[4];
    const int8_t *qp[4];
    const float *sp[4];
    for (int t = 0; t < NT; t++) {
        a0[t] = _mm_setzero_ps();
        a1[t] = _mm_setzero_ps();
        qp[t] = xqs[t];
        sp[t] = xss[t];
    }
    int g = 0;
    for (; g + 3 < G; g += 4) {
        _mm_prefetch((const char *)(c0 + g * 8 + 512), _MM_HINT_T0);
        _mm_prefetch((const char *)(c1 + g * 8 + 512), _MM_HINT_T0);
        __m128i v0a = _mm_loadu_si128((const __m128i *)(const void *)(c0 + g * 8));
        __m128i v0b = _mm_loadu_si128((const __m128i *)(const void *)(c0 + g * 8 + 16));
        __m128i v1a = _mm_loadu_si128((const __m128i *)(const void *)(c1 + g * 8));
        __m128i v1b = _mm_loadu_si128((const __m128i *)(const void *)(c1 + g * 8 + 16));
        __m128i lo0a = _mm_and_si128(v0a, m4), hi0a = _mm_and_si128(_mm_srli_epi16(v0a, 4), m4);
        __m128i lo0b = _mm_and_si128(v0b, m4), hi0b = _mm_and_si128(_mm_srli_epi16(v0b, 4), m4);
        __m128i lo1a = _mm_and_si128(v1a, m4), hi1a = _mm_and_si128(_mm_srli_epi16(v1a, 4), m4);
        __m128i lo1b = _mm_and_si128(v1b, m4), hi1b = _mm_and_si128(_mm_srli_epi16(v1b, 4), m4);
        __m256i n0a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo0a, hi0a)), _mm_unpackhi_epi64(lo0a, hi0a), 1);
        __m256i n0b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo0b, hi0b)), _mm_unpackhi_epi64(lo0b, hi0b), 1);
        __m256i n1a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo1a, hi1a)), _mm_unpackhi_epi64(lo1a, hi1a), 1);
        __m256i n1b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo1b, hi1b)), _mm_unpackhi_epi64(lo1b, hi1b), 1);
        __m256i ws0a = _mm256_shuffle_epi8(lut_s8, n0a), wu0a = _mm256_abs_epi8(ws0a);
        __m256i ws0b = _mm256_shuffle_epi8(lut_s8, n0b), wu0b = _mm256_abs_epi8(ws0b);
        __m256i ws1a = _mm256_shuffle_epi8(lut_s8, n1a), wu1a = _mm256_abs_epi8(ws1a);
        __m256i ws1b = _mm256_shuffle_epi8(lut_s8, n1b), wu1b = _mm256_abs_epi8(ws1b);
        __m128 ws0_4 = _mm_setr_ps(E4M3[s0[g]], E4M3[s0[g + 1]], E4M3[s0[g + 2]], E4M3[s0[g + 3]]);
        __m128 ws1_4 = _mm_setr_ps(E4M3[s1[g]], E4M3[s1[g + 1]], E4M3[s1[g + 2]], E4M3[s1[g + 3]]);
        for (int t = 0; t < NT; t++) {
            __m256i xa = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16));
            __m256i xb = _mm256_loadu_si256((const __m256i *)(const void *)(qp[t] + g * 16 + 32));
            __m128 xs4 = _mm_loadu_ps(sp[t] + g);
            __m256i p0a = _mm256_dpbusd_epi32(zero, wu0a, _mm256_sign_epi8(xa, ws0a));
            __m256i p0b = _mm256_dpbusd_epi32(zero, wu0b, _mm256_sign_epi8(xb, ws0b));
            __m256i h01 = _mm256_hadd_epi32(p0a, p0b);
            __m256i h02 = _mm256_hadd_epi32(h01, h01);
            __m128i d0 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h02), _mm256_extracti128_si256(h02, 1));
            a0[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(ws0_4, xs4), a0[t]);

            __m256i p1a = _mm256_dpbusd_epi32(zero, wu1a, _mm256_sign_epi8(xa, ws1a));
            __m256i p1b = _mm256_dpbusd_epi32(zero, wu1b, _mm256_sign_epi8(xb, ws1b));
            __m256i h11 = _mm256_hadd_epi32(p1a, p1b);
            __m256i h12 = _mm256_hadd_epi32(h11, h11);
            __m128i d1 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h12), _mm256_extracti128_si256(h12, 1));
            a1[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(ws1_4, xs4), a1[t]);
        }
    }
    float tail0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, tail1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)(const void *)E2M1_X2_S8);
    const __m128i z128 = _mm_setzero_si128();
    for (; g < G; g++) {
        __m128i v0 = _mm_loadl_epi64((const __m128i *)(const void *)(c0 + g * 8));
        __m128i v1 = _mm_loadl_epi64((const __m128i *)(const void *)(c1 + g * 8));
        __m128i n0 = _mm_unpacklo_epi64(_mm_and_si128(v0, m4), _mm_and_si128(_mm_srli_epi16(v0, 4), m4));
        __m128i n1 = _mm_unpacklo_epi64(_mm_and_si128(v1, m4), _mm_and_si128(_mm_srli_epi16(v1, 4), m4));
        __m128i ws0 = _mm_shuffle_epi8(lut128, n0), wu0 = _mm_abs_epi8(ws0);
        __m128i ws1 = _mm_shuffle_epi8(lut128, n1), wu1 = _mm_abs_epi8(ws1);
        float wsc0 = E4M3[s0[g]], wsc1 = E4M3[s1[g]];
        for (int t = 0; t < NT; t++) {
            __m128i x16 = _mm_loadu_si128((const __m128i *)(const void *)(qp[t] + g * 16));
            float xsc = sp[t][g];
            __m128i p0 = _mm_dpbusd_epi32(z128, wu0, _mm_sign_epi8(x16, ws0));
            p0 = _mm_hadd_epi32(p0, p0); p0 = _mm_hadd_epi32(p0, p0);
            tail0[t] += (float)_mm_cvtsi128_si32(p0) * (wsc0 * xsc);
            __m128i p1 = _mm_dpbusd_epi32(z128, wu1, _mm_sign_epi8(x16, ws1));
            p1 = _mm_hadd_epi32(p1, p1); p1 = _mm_hadd_epi32(p1, p1);
            tail1[t] += (float)_mm_cvtsi128_si32(p1) * (wsc1 * xsc);
        }
    }
    float hg0 = 0.5f * g0, hg1 = 0.5f * g1;
    for (int t = 0; t < NT; t++) {
        __m128 r0 = _mm_hadd_ps(a0[t], a0[t]); r0 = _mm_hadd_ps(r0, r0);
        acc0[t] = (_mm_cvtss_f32(r0) + tail0[t]) * hg0;
        __m128 r1 = _mm_hadd_ps(a1[t], a1[t]); r1 = _mm_hadd_ps(r1, r1);
        acc1[t] = (_mm_cvtss_f32(r1) + tail1[t]) * hg1;
    }
}

__attribute__((target("avx2,fma,avxvnni")))
static void dot2_avx_vnni_int8(const uint8_t *c0, const uint8_t *s0, float g0,
                               const uint8_t *c1, const uint8_t *s1, float g1,
                               int K, const int8_t *const *xqs, const float *const *xss, int nt, float *acc0, float *acc1) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        int n = nt - t0 < 4 ? nt - t0 : 4;
        switch (n) {
        case 1: dot2_avx_vnni_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 1); break;
        case 2: dot2_avx_vnni_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 2); break;
        case 3: dot2_avx_vnni_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 3); break;
        default: dot2_avx_vnni_int8_nt(c0, s0, g0, c1, s1, g1, K, xqs + t0, xss + t0, acc0 + t0, acc1 + t0, 4); break;
        }
    }
}
#endif
#endif

#ifdef VT_ARM
__attribute__((target("dotprod"), always_inline))
static inline void dot_neon_int8_nt(const uint8_t *codes, const uint8_t *scales, int K, float glob,
                                    const int8_t *const *xqs, const float *const *xss, float *acc, const int NT) {
    int8x16_t lut = vld1q_s8(E2M1_X2_S8);
    uint8x8_t m4 = vdup_n_u8(0x0F);
    int G = K / 16;
    float a[TOK_CHUNK];
    const int8_t *qp[TOK_CHUNK];
    const float *sp[TOK_CHUNK];
    for (int t = 0; t < NT; t++) { a[t] = 0.0f; qp[t] = xqs[t]; sp[t] = xss[t]; }
    for (int g = 0; g < G; g++) {
        uint8x8_t v = vld1_u8(codes + g * 8);
        uint8x16_t nib = vcombine_u8(vand_u8(v, m4), vshr_n_u8(v, 4));
        int8x16_t w = vqtbl1q_s8(lut, nib);
        float ws = E4M3[scales[g]];
        for (int t = 0; t < NT; t++) {
            int32x4_t p = vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(qp[t] + g * 16));
            a[t] += (float)vaddvq_s32(p) * (ws * sp[t][g]);
        }
    }
    float half_g = 0.5f * glob;
    for (int t = 0; t < NT; t++) acc[t] = a[t] * half_g;
}

__attribute__((target("dotprod")))
static void dot_neon_int8(const uint8_t *codes, const uint8_t *scales, int K, float glob,
                          const int8_t *const *xqs, const float *const *xss, int nt, float *acc) {
    switch (nt) {
    case 1: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 1); return;
    case 2: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 2); return;
    case 3: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 3); return;
    case 4: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 4); return;
    case 5: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 5); return;
    case 6: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 6); return;
    case 7: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 7); return;
    default: dot_neon_int8_nt(codes, scales, K, glob, xqs, xss, acc, 8); return;
    }
}
#endif

/* ---- thread pool ------------------------------------------------------------------------------------ */

typedef void (*vt_task)(void *ctx, int item);

typedef struct {
    pthread_t th[256];
    int n;                       /* worker 数（呼出 thread を除く） */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    atomic_uint gen;             /* job 世代（増えたら新しい job） */
    atomic_int next, done;       /* 次に配る item、終えた worker 数 */
    atomic_int sleeping;         /* condvar で眠っている worker 数（0 なら parallel_for は mutex 不要） */
    vt_task fn;
    void *ctx;
    int items, chunk;
    atomic_int stop;
} vt_pool;

static vt_pool POOL;
static int POOL_READY = 0;

static void run_items(void) {
    for (;;) {
        int i = atomic_fetch_add(&POOL.next, POOL.chunk);
        if (i >= POOL.items) break;
        int end = i + POOL.chunk < POOL.items ? i + POOL.chunk : POOL.items;
        for (int k = i; k < end; k++) POOL.fn(POOL.ctx, k);
    }
}

static inline void vt_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

static void *worker(void *arg) {
    (void)arg;
    unsigned seen = 0;
    for (;;) {
        unsigned g;
        int spins = 0;
        while ((g = atomic_load(&POOL.gen)) == seen && !atomic_load(&POOL.stop)) {
            vt_cpu_pause();
            if (++spins > 200000) { /* 長く空けば眠る（Dekker パターンで起床漏れなし） */
                atomic_fetch_add(&POOL.sleeping, 1);
                pthread_mutex_lock(&POOL.mu);
                while (atomic_load(&POOL.gen) == seen && !atomic_load(&POOL.stop)) pthread_cond_wait(&POOL.cv, &POOL.mu);
                pthread_mutex_unlock(&POOL.mu);
                atomic_fetch_sub(&POOL.sleeping, 1);
                spins = 0;
            }
        }
        if (atomic_load(&POOL.stop)) return NULL;
        seen = g;
        run_items();
        atomic_fetch_add(&POOL.done, 1);
    }
}

static void parallel_for(vt_task fn, void *ctx, int items, int chunk) {
    if (POOL.n == 0 || items <= chunk) {
        for (int i = 0; i < items; i++) fn(ctx, i);
        return;
    }
    POOL.fn = fn; POOL.ctx = ctx; POOL.items = items; POOL.chunk = chunk;
    atomic_store(&POOL.next, 0);
    atomic_store(&POOL.done, 0);
    atomic_fetch_add(&POOL.gen, 1);
    if (atomic_load(&POOL.sleeping) > 0) {
        pthread_mutex_lock(&POOL.mu);
        pthread_cond_broadcast(&POOL.cv);
        pthread_mutex_unlock(&POOL.mu);
    }
    run_items();
    while (atomic_load(&POOL.done) < POOL.n) { vt_cpu_pause(); }
}

/* ---- MoE 1 層 --------------------------------------------------------------------------------------- */

typedef struct {
    int path, H, I, n_exp;
    const vt_expert *ex;
    const int32_t *start;     /* [n_exp+1] expert ごとの割当て範囲（assignment 番号） */
    const int32_t *tok;       /* [A] 割当ての token 行 */
    const float *wgt;         /* [A] 割当ての routing weight */
    const void *x;            /* [R,H] 経路の形式の入力（scalar: FP32 自然順、AVX2: FP32 並べ替え、NEON: BF16 並べ替え） */
    void *mixed;              /* [A,I] 経路の形式の mixed */
    const uint8_t *tabs;      /* [n_exp,3] 行列ごとの表（gate・up・down） */
    float *out;               /* [R,H]（pairs が NULL の時の出力: expert ID 昇順の FP32 加算） */
    const int32_t *pair;      /* [A] 割当ての pair 番号（pairs 出力の行。pairs が NULL なら未使用） */
    float *pairs;             /* [P,H] pair ごとの down 出力（BF16 の値を FP32 で持つ。重みは掛けず、加算もしない。E-H10） */
    uint16_t *pairs_bf16;     /* [P,H] pair ごとの down 出力（BF16 直接書出し。handshake の resp 用。NULL なら未使用） */
    const float *xs;          /* [R,H/16] INT8 経路の入力 group scale */
    float *ms;                /* [A,I/16] INT8 経路の mixed group scale */
} moe_ctx;

static inline size_t elem_bytes(int path) { return path == PATH_NEON_BF16 ? 2 : 4; }

static void dot_rows_int8(int path, const uint8_t *codes, const uint8_t *scales, int K, float glob,
                          const int8_t *qbase, const float *sbase, const int32_t *rows, int a0, int nt, float *acc) {
    const int8_t *xqs[TOK_CHUNK];
    const float *xss[TOK_CHUNK];
    int G = K / 16;
    for (int t = 0; t < nt; t++) {
        long r = rows ? (long)rows[a0 + t] : (long)(a0 + t);
        xqs[t] = qbase + r * K;
        xss[t] = sbase + r * G;
    }
    switch (path) {
#ifdef VT_X86
    case PATH_AVX2_INT8: dot_avx2_int8(codes, scales, K, glob, xqs, xss, nt, acc); return;
#endif
#ifdef VT_ARM
    case PATH_NEON_INT8: dot_neon_int8(codes, scales, K, glob, xqs, xss, nt, acc); return;
#endif
    default: dot_scalar_int8(codes, scales, K, glob, xqs, xss, nt, acc); return;
    }
}

static void dot2_rows_int8(int path, const uint8_t *c0, const uint8_t *s0, float g0,
                           const uint8_t *c1, const uint8_t *s1, float g1, int K,
                           const int8_t *qbase, const float *sbase, const int32_t *rows, int a0, int nt,
                           float *acc0, float *acc1) {
#ifdef VT_X86
    if (path == PATH_AVX2_INT8) {
        const int8_t *xqs[TOK_CHUNK];
        const float *xss[TOK_CHUNK];
        int G = K / 16;
        for (int t = 0; t < nt; t++) {
            long r = rows ? (long)rows[a0 + t] : (long)(a0 + t);
            xqs[t] = qbase + r * K;
            xss[t] = sbase + r * G;
        }
#ifdef VT_HAS_AVXVNNI_COMPILER
        if (HAS_AVX_VNNI) {
            dot2_avx_vnni_int8(c0, s0, g0, c1, s1, g1, K, xqs, xss, nt, acc0, acc1);
            return;
        }
#endif
        dot2_avx2_int8(c0, s0, g0, c1, s1, g1, K, xqs, xss, nt, acc0, acc1);
        return;
    }
#endif
    dot_rows_int8(path, c0, s0, K, g0, qbase, sbase, rows, a0, nt, acc0);
    dot_rows_int8(path, c1, s1, K, g1, qbase, sbase, rows, a0, nt, acc1);
}

static void dot_rows(int path, const uint8_t *codes, const uint8_t *scales, int K, const uint8_t *T, const void *xbase,
                     const int32_t *rows, int a0, int nt, float *acc) {
    const void *xs[TOK_CHUNK];
    size_t eb = elem_bytes(path);
    for (int t = 0; t < nt; t++) {
        long r = rows ? (long)rows[a0 + t] : (long)(a0 + t);
        xs[t] = (const uint8_t *)xbase + (size_t)r * K * eb;
    }
    switch (path) {
#ifdef VT_X86
    case PATH_AVX2: dot_avx2(codes, scales, K, T, xs, nt, acc); return;
    case PATH_AVX512: dot_avx512(codes, scales, K, T, xs, nt, acc); return;
#endif
#ifdef VT_ARM
    case PATH_NEON_BF16: dot_neon_bf16(codes, scales, K, T, xs, nt, acc); return;
#endif
    default: dot_scalar(codes, scales, K, T, xs, nt, acc); return;
    }
}

/* 経路の形式で 1 要素を書く（mixed は BF16 値なので NEON の BF16 は厳密）。 */
static inline void put_elem(int path, void *base, long row, int K, long k, float v) {
    long pos = row * K + (path == PATH_SCALAR ? k : perm_pos(k));
    if (path == PATH_NEON_BF16) ((uint16_t *)base)[pos] = f32_to_bf16_exact(v);
    else ((float *)base)[pos] = v;
}

static void stage_tables(void *p, int item) {
    const moe_ctx *c = p;
    const vt_expert *x = &c->ex[item / 3];
    float glob = (item % 3 == 0) ? x->g_gate : (item % 3 == 1) ? x->g_up : x->g_down;
    build_table(glob, c->path, (uint8_t *)c->tabs + (size_t)item * MAT_TAB);
}

/* 段 1: item = (expert, 中間行 i)。gate・up → silu → mixed（BF16 値）。 */
static void stage_gate_up(void *p, int item) {
    const moe_ctx *c = p;
    int e = item / c->I, i = item % c->I, H = c->H, I = c->I;
    const vt_expert *x = &c->ex[e];
    const uint8_t *tg = c->tabs + (size_t)(e * 3) * MAT_TAB, *tu = tg + MAT_TAB;
    const uint8_t *gc = x->gate + (long)i * (H / 2), *gs = x->gate_s + (long)i * (H / 16);
    const uint8_t *uc = x->up + (long)i * (H / 2), *us = x->up_s + (long)i * (H / 16);
    float ga[TOK_CHUNK], ua[TOK_CHUNK];
    for (int a = c->start[e]; a < c->start[e + 1]; a += TOK_CHUNK) {
        int nt = c->start[e + 1] - a < TOK_CHUNK ? c->start[e + 1] - a : TOK_CHUNK;
        dot_rows(c->path, gc, gs, H, tg, c->x, c->tok, a, nt, ga);
        dot_rows(c->path, uc, us, H, tu, c->x, c->tok, a, nt, ua);
        for (int t = 0; t < nt; t++) {
            float g = bf16r(ga[t]), u = bf16r(ua[t]);
            float act = bf16r(g / (1.0f + expf(-g)));
            put_elem(c->path, c->mixed, a + t, I, i, bf16r(act * u));
        }
    }
}

/* 段 1 (INT8): item = (expert, 中間 group ig=0..I/16-1)。16 行まとめて gate・up → silu → mixed を q8_16 へ直接量子化。 */
static void stage_gate_up_int8(void *p, int item) {
    const moe_ctx *c = p;
    int IG = c->I / 16;
    int e = item / IG, ig = item % IG, H = c->H, I = c->I;
    const vt_expert *x = &c->ex[e];
    int8_t *mq = (int8_t *)c->mixed;
    float *ms = c->ms;
    float ga[TOK_CHUNK], ua[TOK_CHUNK], m16[TOK_CHUNK][16];
    for (int a = c->start[e]; a < c->start[e + 1]; a += TOK_CHUNK) {
        int nt = c->start[e + 1] - a < TOK_CHUNK ? c->start[e + 1] - a : TOK_CHUNK;
        for (int j = 0; j < 16; j++) {
            int i = ig * 16 + j;
            const uint8_t *gc = x->gate + (long)i * (H / 2), *gs = x->gate_s + (long)i * (H / 16);
            const uint8_t *uc = x->up + (long)i * (H / 2), *us = x->up_s + (long)i * (H / 16);
            dot2_rows_int8(c->path, gc, gs, x->g_gate, uc, us, x->g_up, H, (const int8_t *)c->x, c->xs, c->tok, a, nt, ga, ua);
            for (int t = 0; t < nt; t++) {
                float g = bf16r(ga[t]), u = bf16r(ua[t]);
                float act = bf16r(g / (1.0f + expf(-g)));
                m16[t][j] = bf16r(act * u);
            }
        }
        for (int t = 0; t < nt; t++) {
            long row = (long)(a + t);
            quantize_group16_perm(m16[t], mq + row * I + ig * 16, ms + row * IG + ig);
        }
    }
}

/* 段 2 (INT8・2 行同時 pairs): item = (expert e, 出力列ペア hh=0..H/2-1)。mixed ロードを 2 列で共有。 */
static void stage_down_pairs_int8_x2(void *p, int item) {
    const moe_ctx *c = p;
    int H = c->H, I = c->I, HH = H >> 1;
    int e = item / HH, h = (item % HH) << 1;
    const vt_expert *x = &c->ex[e];
    const uint8_t *dc0 = x->down + (long)h * (I / 2), *ds0 = x->down_s + (long)h * (I / 16);
    const uint8_t *dc1 = dc0 + (I / 2), *ds1 = ds0 + (I / 16);
    float da0[TOK_CHUNK], da1[TOK_CHUNK];
    for (int a = c->start[e]; a < c->start[e + 1]; a += TOK_CHUNK) {
        int nt = c->start[e + 1] - a < TOK_CHUNK ? c->start[e + 1] - a : TOK_CHUNK;
        dot2_rows_int8(c->path, dc0, ds0, x->g_down, dc1, ds1, x->g_down, I, (const int8_t *)c->mixed, c->ms, NULL, a, nt, da0, da1);
        if (c->pairs_bf16) {
            for (int t = 0; t < nt; t++) {
                long dst = (long)c->pair[a + t] * H + h;
                c->pairs_bf16[dst] = f32_to_bf16_exact(bf16r(da0[t]));
                c->pairs_bf16[dst + 1] = f32_to_bf16_exact(bf16r(da1[t]));
            }
        } else {
            for (int t = 0; t < nt; t++) {
                long dst = (long)c->pair[a + t] * H + h;
                c->pairs[dst] = bf16r(da0[t]);
                c->pairs[dst + 1] = bf16r(da1[t]);
            }
        }
    }
}

/* 段 2 (pairs 専用・連続アクセス): item = (expert e, 出力列 h)。1 expert の down 行列を連続走査し、L1/L2 キャッシュ効率を最大化。 */
static void stage_down_pairs(void *p, int item) {
    const moe_ctx *c = p;
    int H = c->H, I = c->I;
    int e = item / H, h = item % H;
    const vt_expert *x = &c->ex[e];
    const uint8_t *dc = x->down + (long)h * (I / 2), *ds = x->down_s + (long)h * (I / 16);
    float da[TOK_CHUNK];
    int int8_mode = is_int8_path(c->path);
    const uint8_t *td = int8_mode ? NULL : (c->tabs + (size_t)(e * 3 + 2) * MAT_TAB);
    for (int a = c->start[e]; a < c->start[e + 1]; a += TOK_CHUNK) {
        int nt = c->start[e + 1] - a < TOK_CHUNK ? c->start[e + 1] - a : TOK_CHUNK;
        if (int8_mode) dot_rows_int8(c->path, dc, ds, I, x->g_down, (const int8_t *)c->mixed, c->ms, NULL, a, nt, da);
        else dot_rows(c->path, dc, ds, I, td, c->mixed, NULL, a, nt, da);
        if (c->pairs_bf16) {
            for (int t = 0; t < nt; t++) c->pairs_bf16[(long)c->pair[a + t] * H + h] = f32_to_bf16_exact(bf16r(da[t]));
        } else {
            for (int t = 0; t < nt; t++) c->pairs[(long)c->pair[a + t] * H + h] = bf16r(da[t]);
        }
    }
}

/* 段 2 (out 加算): item = 出力列 h。expert を logical ID 昇順に回し、out = out + bf16(down)×weight。 */
static void stage_down(void *p, int h) {
    const moe_ctx *c = p;
    int H = c->H, I = c->I;
    int int8_mode = is_int8_path(c->path);
    float da[TOK_CHUNK];
    for (int e = 0; e < c->n_exp; e++) {
        const vt_expert *x = &c->ex[e];
        const uint8_t *td = int8_mode ? NULL : (c->tabs + (size_t)(e * 3 + 2) * MAT_TAB);
        const uint8_t *dc = x->down + (long)h * (I / 2), *ds = x->down_s + (long)h * (I / 16);
        for (int a = c->start[e]; a < c->start[e + 1]; a += TOK_CHUNK) {
            int nt = c->start[e + 1] - a < TOK_CHUNK ? c->start[e + 1] - a : TOK_CHUNK;
            if (int8_mode) dot_rows_int8(c->path, dc, ds, I, x->g_down, (const int8_t *)c->mixed, c->ms, NULL, a, nt, da);
            else dot_rows(c->path, dc, ds, I, td, c->mixed, NULL, a, nt, da);
            for (int t = 0; t < nt; t++) {
                float *o = &c->out[(long)c->tok[a + t] * H + h];
                volatile float prod = bf16r(da[t]) * c->wgt[a + t]; /* fma にしない（参照は乗算→加算） */
                *o = *o + prod;
            }
        }
    }
}

/* BF16 の入力 [R,K] を経路の形式へ。 */
static void prepare_x(int path, const uint16_t *xb, long R, int K, void *dst) {
    for (long r = 0; r < R; r++)
        for (long k = 0; k < K; k++) put_elem(path, dst, r, K, k, bf16_to_f32(xb[r * K + k]));
}

static int detect_path(void) {
#ifdef VT_X86
    __builtin_cpu_init();
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        HAS_AVX_VNNI = (int)((eax >> 4) & 1u);
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return PATH_AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return PATH_AVX2;
#endif
#ifdef VT_ARM
#if defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &sz, NULL, 0) == 0 && v) return PATH_NEON_BF16;
#elif defined(__linux__) && defined(HWCAP2_BF16)
    if (getauxval(AT_HWCAP2) & HWCAP2_BF16) return PATH_NEON_BF16;
#endif
#endif
    return PATH_SCALAR;
}

/* ---- 公開 API --------------------------------------------------------------------------------------- */

VT_API int vt_abi_version(void) { return VT_ABI_VERSION; }

/* threads: 呼出 thread を含む総数（1 なら worker を作らない）。process で 1 回だけ。戻り値は自動選択の経路。 */
VT_API int vt_init(int threads) {
    if (POOL_READY) return -2;
    init_e4m3();
    PATH = detect_path();
    memset(&POOL, 0, sizeof(POOL));
    pthread_mutex_init(&POOL.mu, NULL);
    pthread_cond_init(&POOL.cv, NULL);
    int workers = threads - 1;
    if (workers < 0) workers = 0;
    if (workers > 256) workers = 256;
    for (int i = 0; i < workers; i++) {
        if (pthread_create(&POOL.th[i], NULL, worker, NULL) != 0) return -3;
        POOL.n = i + 1;
    }
    POOL_READY = 1;
    return PATH;
}

#ifdef VT_ARM
static int has_arm_dotprod(void) {
#if defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, NULL, 0) == 0 && v) return 1;
#elif defined(__linux__) && defined(HWCAP_ASIMDDP)
    if (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) return 1;
#endif
    return 0;
}
#endif

/* 経路を固定する（照合用・INT8 切替用）。使えない経路は -1。AVX2 は cpuid が無いと言う環境（Rosetta）でも検査のため許す。 */
VT_API int vt_set_path(int path) {
    int auto_path = detect_path();
    int ok = path == PATH_SCALAR || path == PATH_SCALAR_INT8;
#ifdef VT_X86
    ok |= path == PATH_AVX2 || path == PATH_AVX2_INT8;
    ok |= path == PATH_AVX512 && auto_path == PATH_AVX512;
#endif
#ifdef VT_ARM
    ok |= path == PATH_NEON_BF16 && auto_path == PATH_NEON_BF16;
    ok |= path == PATH_NEON_INT8 && has_arm_dotprod();
#endif
    (void)auto_path;
    if (!ok) return -1;
    PATH = path;
    return PATH;
}

VT_API int vt_path(void) { return PATH; }

/* 呼出側が渡す作業領域の byte 数（x と mixed の経路形式、行列ごとの表）。 */
VT_API long vt_scratch_bytes(int R, int H, int I, int n_exp, int assignments) {
    return (long)R * H * 4 + (long)assignments * I * 4 + (long)n_exp * 3 * MAT_TAB + 64;
}

/*
 * routed MoE 1 層。expert は logical ID 昇順に並べ、割当て（assignment）は expert ごとに連続（start[e]..start[e+1]）。
 * xb: [R,H] BF16、out: [R,H] FP32（0 で初期化して渡す）、scratch: vt_scratch_bytes 以上（16 byte 境界）。
 * 戻り値 0 が成功。寸法の前提（H・I が 16 の倍数、group 数 ≤ MAXG）が崩れたら負。
 */
/* 層 1 回の本体。pairs/pairs_bf16 が NULL なら out へ expert ID 昇順の FP32 加算、そうでなければ pair ごとの down 出力を書く。 */
static int moe_run(int R, int H, int I, int n_exp, const vt_expert *ex, const int32_t *start, const int32_t *tok,
                   const float *wgt, const int32_t *pair, const uint16_t *xb, float *out, float *pairs,
                   uint16_t *pairs_bf16, uint8_t *scratch) {
    if (!POOL_READY || H % 16 || I % 16 || n_exp < 0 || H / 16 > MAXG || I / 16 > MAXG) return -1;
    int A = start[n_exp];
    int path = PATH;
    if (is_int8_path(path)) {
        size_t xq_bytes = ((size_t)R * H + 15) & ~(size_t)15;
        size_t xs_bytes = ((size_t)R * (H / 16) * sizeof(float) + 15) & ~(size_t)15;
        size_t mq_bytes = ((size_t)A * I + 15) & ~(size_t)15;
        uint8_t *xbuf = scratch;
        float *xs = (float *)(void *)(xbuf + xq_bytes);
        uint8_t *mbuf = (uint8_t *)xs + xs_bytes;
        float *ms = (float *)(void *)(mbuf + mq_bytes);
        moe_ctx c = {path, H, I, n_exp, ex, start, tok, wgt, xbuf, mbuf, NULL, out, pair, pairs, pairs_bf16, xs, ms};
        prepare_x_int8(xb, R, H, (int8_t *)xbuf, xs);
        parallel_for(stage_gate_up_int8, &c, n_exp * (I / 16), 2);
        if (pairs || pairs_bf16) parallel_for(stage_down_pairs_int8_x2, &c, n_exp * (H / 2), 16);
        else parallel_for(stage_down, &c, H, 16);
        return 0;
    }
    uint8_t *xbuf = scratch, *mbuf = xbuf + (size_t)R * H * 4, *tabs = mbuf + (size_t)A * I * 4;
    moe_ctx c = {path, H, I, n_exp, ex, start, tok, wgt, xbuf, mbuf, tabs, out, pair, pairs, pairs_bf16, NULL, NULL};
    prepare_x(path, xb, R, H, xbuf);
    parallel_for(stage_tables, &c, n_exp * 3, 1);
    parallel_for(stage_gate_up, &c, n_exp * I, 8);
    if (pairs || pairs_bf16) parallel_for(stage_down_pairs, &c, n_exp * H, 32);
    else parallel_for(stage_down, &c, H, 16);
    return 0;
}

VT_API int vt_moe(int R, int H, int I, int n_exp, const vt_expert *ex, const int32_t *start, const int32_t *tok,
                  const float *wgt, const uint16_t *xb, float *out, uint8_t *scratch) {
    return moe_run(R, H, I, n_exp, ex, start, tok, wgt, NULL, xb, out, NULL, NULL, scratch);
}

/*
 * 照合用: 現在の経路で NVFP4 行列 [O,K] と x[nt,K]（BF16）の内積 out[O,nt]（FP32）を返す。
 * x に単位行列を入れると重みそのもの（参照の nvfp4_decode）と全要素一致することを検査できる。
 * scratch: nt×K×4 + MAT_TAB byte 以上。
 */
VT_API int vt_dot_rows(const uint8_t *codes, const uint8_t *scales, int O, int K, float glob, const uint16_t *xb, int nt,
                       float *out, uint8_t *scratch) {
    if (!POOL_READY || K % 16 || K / 16 > MAXG) return -1;
    int path = PATH;
    float acc[TOK_CHUNK];
    if (is_int8_path(path)) {
        size_t xq_bytes = ((size_t)nt * K + 15) & ~(size_t)15;
        int8_t *xq = (int8_t *)scratch;
        float *xs = (float *)(void *)(scratch + xq_bytes);
        prepare_x_int8(xb, nt, K, xq, xs);
        for (int o = 0; o < O; o++) {
            for (int a = 0; a < nt; a += TOK_CHUNK) {
                int n = nt - a < TOK_CHUNK ? nt - a : TOK_CHUNK;
                dot_rows_int8(path, codes + (long)o * (K / 2), scales + (long)o * (K / 16), K, glob, xq, xs, NULL, a, n, acc);
                for (int t = 0; t < n; t++) out[(long)o * nt + a + t] = acc[t];
            }
        }
        return 0;
    }
    uint8_t *xbuf = scratch, *tab = scratch + (size_t)nt * K * 4;
    prepare_x(path, xb, nt, K, xbuf);
    build_table(glob, path, tab);
    for (int o = 0; o < O; o++) {
        for (int a = 0; a < nt; a += TOK_CHUNK) {
            int n = nt - a < TOK_CHUNK ? nt - a : TOK_CHUNK;
            dot_rows(path, codes + (long)o * (K / 2), scales + (long)o * (K / 16), K, tab, xbuf, NULL, a, n, acc);
            for (int t = 0; t < n; t++) out[(long)o * nt + a + t] = acc[t];
        }
    }
    return 0;
}

/*
 * 常駐 pool の置き場から直接計算する口。base[e] は expert（logical ID 昇順）の連続 byte 列の先頭、off は全 expert で
 * 共通の位置（gate・gate.scale・gate.global・up・…・down.global の 9 個）。global（FP32）は置き場から読む。
 */
static int moe_raw_impl(int R, int H, int I, int n_exp, const uint64_t *base, const int64_t *off, const int32_t *start,
                        const int32_t *tok, const float *wgt, const int32_t *pair, const uint16_t *xb, float *out,
                        float *pairs, uint16_t *pairs_bf16, uint8_t *scratch) {
    if (n_exp < 0 || n_exp > 1 << 16) return -1;
    if ((pairs || pairs_bf16) && !pair) return -6;
    if (!pairs && !pairs_bf16 && (!out || !wgt)) return -6;
    if (n_exp == 0) return moe_run(R, H, I, 0, NULL, start, tok, wgt, pair, xb, out, pairs, pairs_bf16, scratch);
    vt_expert ex_stack[64];
    vt_expert *ex = n_exp <= 64 ? ex_stack : malloc(sizeof(vt_expert) * (size_t)n_exp);
    if (!ex) return -4;
    for (int e = 0; e < n_exp; e++) {
        const uint8_t *b = (const uint8_t *)(uintptr_t)base[e];
        if (!b) { if (ex != ex_stack) free(ex); return -5; }
        ex[e].gate = b + off[0]; ex[e].gate_s = b + off[1]; memcpy(&ex[e].g_gate, b + off[2], 4);
        ex[e].up = b + off[3]; ex[e].up_s = b + off[4]; memcpy(&ex[e].g_up, b + off[5], 4);
        ex[e].down = b + off[6]; ex[e].down_s = b + off[7]; memcpy(&ex[e].g_down, b + off[8], 4);
    }
    int rc = moe_run(R, H, I, n_exp, ex, start, tok, wgt, pair, xb, out, pairs, pairs_bf16, scratch);
    if (ex != ex_stack) free(ex);
    return rc;
}

VT_API int vt_moe_raw_pairs(int R, int H, int I, int n_exp, const uint64_t *base, const int64_t *off, const int32_t *start,
                            const int32_t *tok, const float *wgt, const int32_t *pair, const uint16_t *xb, float *out,
                            float *pairs, uint8_t *scratch) {
    return moe_raw_impl(R, H, I, n_exp, base, off, start, tok, wgt, pair, xb, out, pairs, NULL, scratch);
}

VT_API int vt_moe_raw(int R, int H, int I, int n_exp, const uint64_t *base, const int64_t *off, const int32_t *start,
                      const int32_t *tok, const float *wgt, const uint16_t *xb, float *out, uint8_t *scratch) {
    return moe_raw_impl(R, H, I, n_exp, base, off, start, tok, wgt, NULL, xb, out, NULL, NULL, scratch);
}


/* ---- E-H21: GPU との handshake の worker（CPU 段の expert を、GPU が pinned に書いた要求から計算する） ------------------------
 *
 * GPU（CUDA graph の中の kernel）が pinned（UVA）の要求の表へ ids・x を書き、req[0]=seq を立てる。worker は seq の変化を見て、
 * 層の RAM 段の expert（addr[layer*512+e] が 0 でない）の pair を vt_moe_raw_pairs と同じ式で計算し、resp（BF16、pair の行）と
 * ram_mask（計算した pair が 1）を書いて done[0]=seq を立てる（失敗は -seq）。GPU は done を待って resp を pair 表へ写す。
 * 値: 同じ C kernel・同じ入力なので、Python から vt_moe_raw_pairs を呼ぶ今の経路と bit 一致（expert と token の組ごとの計算は
 * 同じ呼出しに入る他の組に依らない）。
 */
typedef struct {
    volatile int32_t *req;   /* [4]: seq, layer, rows, 0 */
    volatile int32_t *done;  /* [1] */
    const int32_t *ids;      /* [maxr*10] */
    const uint16_t *xb;      /* [maxr*H] BF16 */
    uint16_t *resp;          /* [maxr*10*H] BF16 */
    int32_t *ram_mask;       /* [maxr*10] */
    const uint64_t *addr;    /* [layers*512]（0 は CPU 段で計算しない） */
    const int64_t *off;      /* [9] */
    int32_t layers, H, I, maxr;
    /* E-H21 段 2（任意、gpu_of が NULL なら使わない）: addr が 0 で GPU 段でもない expert（非常駐）は worker が file から読む */
    const uint8_t *gpu_of;   /* [layers*512]: 1 は GPU 段（計算しない） */
    const int32_t *fd_of;    /* [layers*512]: file の fd（-1 は読めない） */
    const int64_t *foff;     /* [layers*512]: file の中の位置 */
    const uint64_t *pool;    /* [npool]: 読込み先の buffer（expert_bytes ずつ） */
    int32_t *loaded;         /* [npool*3]: 読んだ (layer, expert, used)。loaded_n[0] 件。used は計算に使った印（先読みは 0 で始まる） */
    int32_t *loaded_n;       /* [1]: block の始まりに呼出し側が 0 にする */
    int64_t expert_bytes;
    int32_t npool, flags;    /* flags の bit 0（E-H22b）: 非常駐の expert を pool へ読まず、file の mmap（map_of）から直接計算する */
    /* E-H21 段 3（任意、NULL なら使わない）: 次の層の予測（GPU が書く）。[seq, layer, n, ids[n]]。worker は層 L に答えた後、
     * layer が L+1 の予測の expert（非常駐・GPU 段でない）を pool へ先に読む。値は変えない（読む bytes は同じ） */
    volatile int32_t *hint;
    const uint64_t *map_of;  /* [layers*512]（flags の bit 0 の時だけ）: expert の bytes の mmap の先頭（0 は使えない） */
    /* flags の bit 1（HS_FLAG_GPU_LOADS）: 動的読込・RAM 段 expert を CPU で計算せず、pinned pool の番号と job 表を GPU へ渡す */
    int32_t *gpu_job_n;      /* [1]: この層で GPU へ渡す expert 数 */
    int32_t *gpu_job_slot;   /* [maxr * 10]: pinned pool_tensor の行番号（0..npool+maxr*10-1） */
    float   *gpu_job_glob;   /* [maxr * 10 * 3]: (gate, up, down) の global scale */
    int32_t *gpu_job_tok;    /* [maxr * 10 * 16]: expert ごとの token 番号列（空きは -1） */
    int32_t *gpu_job_pair;   /* [maxr * 10 * 16]: expert ごとの pair 番号列（空きは 0） */
} vt_hs_cfg;
#define HS_FLAG_MAP 1
#define HS_FLAG_GPU_LOADS 2

#define HS_TOPK 10
#define HS_EXPERTS 512

static vt_hs_cfg HS;
static pthread_t HS_TH;
static atomic_int HS_RUN;
static int HS_STARTED;
static float *HS_PAIRS;
static uint8_t *HS_SCRATCH;
static long HS_SERVED;
static int64_t HS_NS_READ, HS_NS_COMPUTE, HS_NS_TOTAL, HS_N_READ;  /* E-H21: worker の時間の内訳（観測だけ） */
static int64_t HS_N_PAIRS_CPU, HS_N_PAIRS_GPU, HS_N_EXPERTS_CPU, HS_N_PREFETCH_USED, HS_N_LATE;  /* E-H22: 段ごとの pair の数（観測だけ） */

static int64_t hs_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* 非常駐の (layer, e) に pool の番号を割り当てる（同じ block で割当て済みならそれ）。読むのは hs_read_new（並列）。
 * 戻り値は pool の番号（失敗は負）。 */
static int HS_NEW_FROM;  /* この要求（か先読み）で新しく割り当てた番号の先頭 */
#define HS_PREFETCH_MARGIN 64  /* 先読みは pool の残りがこれ以下なら行わない（本番の読込みの分を残す） */

/* ---- E-H22: 読込みの thread（計算の pool とは別）。読込みを CPU 段の計算と重ねる --------------------------------------------
 *
 * worker は非常駐の expert に pool の番号を割り当てるだけで、読むのは読込みの thread（割当ての順に 1 個ずつ取る）。worker は
 * その間に、既に RAM にある expert の pair を計算し、読み終わった expert の pair を後から計算する（pair の値は expert と token の
 * 組だけで決まるので、2 回に分けても同じ。読む bytes も同じ）。先読みも同じ列に積み、worker を止めない。
 * 番号は block の中で増えるだけ。block の始まり（呼出し側が loaded_n を 0 に戻す）に、前の block の読みが全て終わるのを待って
 * 列を空にする（先読みして使わなかった buffer への読みが、次の block の読みと重ならないように）。
 */
#define HS_IO_MAX 12
static pthread_t HS_IO_TH[HS_IO_MAX];
static int HS_IO_N;
static atomic_int HS_IO_RUN, HS_IO_NEXT, HS_IO_AVAIL, HS_IO_BUSY, HS_IO_SLEEPING;
static atomic_int *HS_IO_STATE; /* [npool]: 0 は未読、2 は読み中、1 は読み終わり、-1 は失敗 */
static pthread_mutex_t HS_IO_MU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t HS_IO_CV = PTHREAD_COND_INITIALIZER;

/* HS_FLAG_GPU_LOADS 向け: 既存 HS_IO スレッド群で 1 expert (2.76MB) を 8 チャンク並列 memcpy する
 * wait-free work-stealing リング（31 スレッドの POOL を一切起こさず、CPU 過飽和ゼロで 340µs→70µs へ短縮）。 */
#define HS_CP_CHUNKS 8
typedef struct {
    int slots[HS_TOPK * 64];
    uint8_t *raw_dst;
    const uint8_t *raw_src;
    size_t raw_len;
    int total;
    atomic_int next;
    atomic_int done;
} hs_dem_batch_t;
static hs_dem_batch_t HS_DEM_RING[4];
static atomic_uint HS_DEM_GEN; /* 奇数=実行中（slot=(gen>>1)&3）、偶数=idle */

static inline void hs_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

#ifdef VT_X86
__attribute__((target("avx2")))
static void hs_memcpy_nt_avx2(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t head = (32u - ((uintptr_t)dst & 31u)) & 31u;
    if (head > len) head = len;
    if (head) memcpy(dst, src, head);
    dst += head;
    src += head;
    len -= head;
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + i + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(src + i + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(src + i + 96));
        _mm256_stream_si256((__m256i *)(dst + i), v0);
        _mm256_stream_si256((__m256i *)(dst + i + 32), v1);
        _mm256_stream_si256((__m256i *)(dst + i + 64), v2);
        _mm256_stream_si256((__m256i *)(dst + i + 96), v3);
    }
    for (; i + 32 <= len; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_stream_si256((__m256i *)(dst + i), v);
    }
    if (i < len) memcpy(dst + i, src + i, len - i);
    _mm_sfence();
}
#endif

/* pinned UVA プール宛のコピー: AVX2 環境では非時間ストア（vmovntdq）で RFO DDR 読込みと L3 汚染・PCIe スヌープ待ちを排除する */
static inline void hs_memcpy_to_pool(void *dst, const void *src, size_t len) {
#ifdef VT_X86
    if ((PATH == PATH_AVX2 || PATH == PATH_AVX512 || PATH == PATH_AVX2_INT8) && len >= 4096) {
        hs_memcpy_nt_avx2((uint8_t *)dst, (const uint8_t *)src, len);
        return;
    }
#endif
    memcpy(dst, src, len);
}

static void hs_run_demand_batch(hs_dem_batch_t *b) {
    int total = b->total;
    if (b->raw_dst != NULL) {
        size_t len = b->raw_len;
        size_t step = (len / HS_CP_CHUNKS) & ~(size_t)63;
        for (;;) {
            int c_i = atomic_fetch_add(&b->next, 1);
            if (c_i >= total) break;
            size_t a = (size_t)c_i * step;
            size_t end = (c_i == HS_CP_CHUNKS - 1) ? len : (a + step);
            hs_memcpy_to_pool(b->raw_dst + a, b->raw_src + a, end - a);
            atomic_fetch_add(&b->done, 1);
        }
        return;
    }
    size_t len = (size_t)HS.expert_bytes;
    size_t step = (len / HS_CP_CHUNKS) & ~(size_t)63;
    for (;;) {
        int item = atomic_fetch_add(&b->next, 1);
        if (item >= total) break;
        int s_i = item / HS_CP_CHUNKS;
        int c_i = item % HS_CP_CHUNKS;
        int idx = b->slots[s_i];
        long key = (long)HS.loaded[3 * idx] * HS_EXPERTS + HS.loaded[3 * idx + 1];
        const uint8_t *src = (const uint8_t *)(uintptr_t)HS.map_of[key];
        uint8_t *dst = (uint8_t *)(uintptr_t)HS.pool[idx];
        size_t a = (size_t)c_i * step;
        size_t end = (c_i == HS_CP_CHUNKS - 1) ? len : (a + step);
        hs_memcpy_to_pool(dst + a, src + a, end - a);
        atomic_fetch_add(&b->done, 1);
    }
}

static void hs_demand_copy_slots(const int *slots, int n_slots) {
    unsigned g = atomic_load(&HS_DEM_GEN);
    hs_dem_batch_t *b = &HS_DEM_RING[(g >> 1) & 3];
    for (int i = 0; i < n_slots; i++) b->slots[i] = slots[i];
    b->raw_dst = NULL;
    b->raw_src = NULL;
    b->raw_len = 0;
    b->total = n_slots * HS_CP_CHUNKS;
    atomic_store(&b->next, 0);
    atomic_store(&b->done, 0);
    atomic_store(&HS_DEM_GEN, g + 1);
    if (atomic_load(&HS_IO_SLEEPING) > 0) {
        atomic_fetch_add(&HS_IO_NEXT, 1);
        pthread_mutex_lock(&HS_IO_MU);
        pthread_cond_broadcast(&HS_IO_CV);
        pthread_mutex_unlock(&HS_IO_MU);
    }
    hs_run_demand_batch(b);
    while (atomic_load(&b->done) < b->total) hs_cpu_pause();
    atomic_store(&HS_DEM_GEN, g + 2);
}

static void hs_demand_copy_raw(void *dst, const void *src, size_t len) {
    if (HS_IO_N < 2 || len < 65536) {
        memcpy(dst, src, len);
        return;
    }
    unsigned g = atomic_load(&HS_DEM_GEN);
    hs_dem_batch_t *b = &HS_DEM_RING[(g >> 1) & 3];
    b->raw_dst = (uint8_t *)dst;
    b->raw_src = (const uint8_t *)src;
    b->raw_len = len;
    b->total = HS_CP_CHUNKS;
    atomic_store(&b->next, 0);
    atomic_store(&b->done, 0);
    atomic_store(&HS_DEM_GEN, g + 1);
    if (atomic_load(&HS_IO_SLEEPING) > 0) {
        atomic_fetch_add(&HS_IO_NEXT, 1);
        pthread_mutex_lock(&HS_IO_MU);
        pthread_cond_broadcast(&HS_IO_CV);
        pthread_mutex_unlock(&HS_IO_MU);
    }
    hs_run_demand_batch(b);
    while (atomic_load(&b->done) < b->total) hs_cpu_pause();
    atomic_store(&HS_DEM_GEN, g + 2);
}

/* mmap の範囲 [addr, addr+len) の page を載せる（写さない）。cache に無い page は SSD から読まれる。 */
static int hs_populate(uint64_t addr, int64_t len) {
    long page = sysconf(_SC_PAGESIZE);
    uintptr_t a = (uintptr_t)addr & ~((uintptr_t)page - 1);
    size_t n = (size_t)(((uintptr_t)addr + (uintptr_t)len) - a);
    (void)madvise((void *)a, n, MADV_WILLNEED);  /* 範囲全体の読みを先に頼む（失敗しても下で読む） */
#ifdef __linux__
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    if (madvise((void *)a, n, MADV_POPULATE_READ) == 0) return 0;  /* 5.14 以降。古い kernel は下の読みへ */
#endif
    volatile uint8_t sink = 0;
    for (uintptr_t q = a; q < a + n; q += (uintptr_t)page) sink ^= *(const volatile uint8_t *)q;
    (void)sink;
    return 0;
}

static int hs_read_slot(int idx) {
    long key = (long)HS.loaded[3 * idx] * HS_EXPERTS + HS.loaded[3 * idx + 1];
    if (HS.flags & HS_FLAG_MAP) return HS.map_of[key] ? hs_populate(HS.map_of[key], HS.expert_bytes) : -1;
    if ((HS.flags & HS_FLAG_GPU_LOADS) && HS.map_of && HS.map_of[key]) {
        hs_memcpy_to_pool((void *)(uintptr_t)HS.pool[idx], (const void *)(uintptr_t)HS.map_of[key], (size_t)HS.expert_bytes);
        return 0;
    }
    int fd = HS.fd_of[key];
    uint8_t *dst = (uint8_t *)(uintptr_t)HS.pool[idx];
    int64_t done = 0;
    while (done < HS.expert_bytes) {
        ssize_t got = pread(fd, dst + done, (size_t)(HS.expert_bytes - done), (off_t)(HS.foff[key] + done));
        if (got <= 0) return -1;
        done += got;
    }
    return 0;
}

/* E-H22c: 次に読む番号を選ぶ。計算に要る番号（used=1。要求で割り当てたものと、要求が来た先読み）を先に、先読みは後に。
 * 先読みのうち、worker が既にその層を過ぎたもの（使われないことが決まった）は読まない。取った番号は印を 2（読み中）にする。
 * 読む bytes・読み先は従来と同じ（順番だけ変わる）。Strata の perf-ideas #5「要求の読みを先読みの後ろに並べない」と同じ考え。 */
static atomic_int HS_CUR_LAYER;
static int hs_io_claim(void) {
    int n = atomic_load(&HS_IO_AVAIL);
    int cur = atomic_load(&HS_CUR_LAYER);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) {
            if (atomic_load(&HS_IO_STATE[i]) != 0) continue;
            int used = HS.loaded[3 * i + 2];
            if (pass == 0 ? !used : (used || HS.loaded[3 * i] <= cur)) continue;
            int zero = 0;
            if (atomic_compare_exchange_strong(&HS_IO_STATE[i], &zero, 2)) return i;
        }
    }
    return -1;
}

static void *hs_io_loop(void *arg) {
    (void)arg;
    for (;;) {
        unsigned dg = atomic_load(&HS_DEM_GEN);
        if (dg & 1u) {
            hs_run_demand_batch(&HS_DEM_RING[(dg >> 1) & 3]);
            continue;
        }
        atomic_fetch_add(&HS_IO_BUSY, 1);
        int i = hs_io_claim();
        if (i >= 0) {
            atomic_store(&HS_IO_STATE[i], hs_read_slot(i) == 0 ? 1 : -1);
            atomic_fetch_sub(&HS_IO_BUSY, 1);
            continue;
        }
        atomic_fetch_sub(&HS_IO_BUSY, 1);
        if (!atomic_load(&HS_IO_RUN)) return NULL;
        int seen = atomic_load(&HS_IO_NEXT);
        int woke = 0;
        /* 検証 block の層間（~0.6–1.0ms）で futex 睡眠・一斉起床を起こさないよう ~3–5ms は低消費 pause スピンする */
        for (int sp = 0; sp < 200000; sp++) {
            if ((atomic_load(&HS_DEM_GEN) & 1u) || atomic_load(&HS_IO_NEXT) != seen || !atomic_load(&HS_IO_RUN)) { woke = 1; break; }
            hs_cpu_pause();
        }
        if (woke) continue;
        atomic_fetch_add(&HS_IO_SLEEPING, 1);
        pthread_mutex_lock(&HS_IO_MU);
        while (!(atomic_load(&HS_DEM_GEN) & 1u) && atomic_load(&HS_IO_NEXT) == seen && atomic_load(&HS_IO_RUN))
            pthread_cond_wait(&HS_IO_CV, &HS_IO_MU);
        pthread_mutex_unlock(&HS_IO_MU);
        atomic_fetch_sub(&HS_IO_SLEEPING, 1);
    }
}

/* 割り当てた番号（loaded_n まで）を読込みの thread へ渡す（Dekker パターンで起床済み時は mutex/futex ゼロ）。 */
static void hs_io_submit(void) {
    atomic_store(&HS_IO_AVAIL, *HS.loaded_n);
    atomic_fetch_add(&HS_IO_NEXT, 1);
    if (atomic_load(&HS_IO_SLEEPING) > 0) {
        pthread_mutex_lock(&HS_IO_MU);
        pthread_cond_broadcast(&HS_IO_CV);
        pthread_mutex_unlock(&HS_IO_MU);
    }
}

/* block の始まり（loaded_n が戻った）: 読み中の番号が無くなるのを待ち、印を空にする（読まなかった先読みは捨てる）。 */
static void hs_io_reset_if_new_block(void) {
    if (!HS.loaded_n || !HS_IO_STATE) return;
    int old = atomic_load(&HS_IO_AVAIL);
    if (*HS.loaded_n >= old) return;
    pthread_mutex_lock(&HS_IO_MU);
    atomic_store(&HS_IO_AVAIL, 0);  /* 以後、読込みの thread は古い番号を取らない */
    atomic_store(&HS_CUR_LAYER, -1);  /* 新しい block の先読みを「過ぎた層」と見なさない */
    pthread_mutex_unlock(&HS_IO_MU);
    for (;;) {  /* 読み中（2）の番号が終わるのを待つ（数 ms 以内） */
        int busy = atomic_load(&HS_IO_BUSY) > 0;
        for (int i = 0; i < old && !busy; i++) busy = atomic_load(&HS_IO_STATE[i]) == 2;
        if (!busy) break;
    }
    for (int i = 0; i < old; i++) atomic_store(&HS_IO_STATE[i], 0);
}

/* 番号 idx の読みが終わるのを待つ。まだ誰も取っていなければ worker がその場で読む。失敗していたら 1 回だけ読み直す。
 * 戻り値 0 が成功。 */
static int hs_io_wait(int idx) {
    int zero = 0;
    if (atomic_compare_exchange_strong(&HS_IO_STATE[idx], &zero, 2)) {
        int rc = hs_read_slot(idx);
        atomic_store(&HS_IO_STATE[idx], rc == 0 ? 1 : -1);
        if (rc == 0) return 0;
    }
    int st;
    while ((st = atomic_load(&HS_IO_STATE[idx])) == 2) { hs_cpu_pause(); }
    if (st == 1) return 0;
    if (hs_read_slot(idx) != 0) return -1;
    atomic_store(&HS_IO_STATE[idx], 1);
    return 0;
}

static int hs_find(int layer, int e) {
    int n = *HS.loaded_n;
    for (int i = 0; i < n; i++)
        if (HS.loaded[3 * i] == layer && HS.loaded[3 * i + 1] == e) return i;
    return -1;
}

static int hs_assign(int layer, int e, int used) {
    int n = *HS.loaded_n;
    if (n >= HS.npool) return -1;
    if ((HS.flags & HS_FLAG_MAP) ? HS.map_of[(long)layer * HS_EXPERTS + e] == 0 : HS.fd_of[(long)layer * HS_EXPERTS + e] < 0) return -2;
    HS.loaded[3 * n] = layer;
    HS.loaded[3 * n + 1] = e;
    HS.loaded[3 * n + 2] = used;
    *HS.loaded_n = n + 1;
    return n;
}

static int hs_load(int layer, int e) {
    int i = hs_find(layer, e);
    if (i >= 0) {
        if (HS.loaded[3 * i + 2] == 0) HS_N_PREFETCH_USED++;
        HS.loaded[3 * i + 2] = 1;  /* 先読み済み（か同じ要求で割当て済み）を計算に使う */
        return i;
    }
    return hs_assign(layer, e, 1);
}

/* 整列済みの割当て [0, na) のうち、expert の印 take[a] が want のものだけを 1 回の kernel 呼出しで計算する。 */
static int hs_compute(int rows, int na, const int *ex_of, const int *tok_of, const int *pair_of, const uint64_t *base_of,
                      const uint8_t *take, int want) {
    uint64_t base[HS_TOPK * 64];
    int32_t start[HS_TOPK * 64 + 1], tok[HS_TOPK * 64], pair[HS_TOPK * 64];
    int k = 0, n = 0;
    for (int a = 0; a < na; a++) {
        if (take[a] != want) continue;
        if (n == 0 || ex_of[a] != ex_of[a - 1] || take[a - 1] != want) { base[k] = base_of[a]; start[k] = n; k++; }
        tok[n] = tok_of[a];
        pair[n] = pair_of[a];
        n++;
    }
    if (n == 0) return 0;
    start[k] = n;
    HS_N_PAIRS_CPU += n;
    HS_N_EXPERTS_CPU += k;
    if (want) HS_N_LATE += k;
    int64_t tc = hs_now_ns();
    int rc = moe_raw_impl(rows, HS.H, HS.I, k, base, HS.off, start, tok, NULL, pair, HS.xb, NULL, NULL, HS.resp, HS_SCRATCH);
    HS_NS_COMPUTE += hs_now_ns() - tc;
    if (rc != 0) return rc;
    for (int a = 0; a < n; a++) HS.ram_mask[pair[a]] = 1;
    return 0;
}

static int HS_LAST_HINT;
static int64_t HS_NS_PREFETCH, HS_N_PREFETCH;

/* 層 layer の予測（hint）の expert を先に読む。読む expert は addr が 0 で GPU 段でもなく、まだ割り当てていないもの。
 * E-H35a: hint[3+i] が 512 以上なら (target_layer << 9) | expert_id として複数層（L+1, L+2 等）を 1 回の hint で同時に受ける。
 * 読みは読込みの thread に任せ、worker は待たない（次の要求をすぐ受ける。失敗した先読みは、要る時に読み直す）。 */
static void hs_prefetch(void) {
    if (!HS.hint || !HS.gpu_of) return;
    int base_layer = HS.hint[1], n = HS.hint[2];
    if (base_layer < 0 || base_layer >= HS.layers || n < 0 || n > 128) return;
    hs_io_reset_if_new_block();
    int from = *HS.loaded_n;
    for (int i = 0; i < n; i++) {
        if (*HS.loaded_n >= HS.npool - HS_PREFETCH_MARGIN) break;
        int raw_e = HS.hint[3 + i];
        if (raw_e < 0) continue;
        int tl = (raw_e >= HS_EXPERTS) ? (raw_e >> 9) : base_layer;
        int e = (raw_e >= HS_EXPERTS) ? (raw_e & (HS_EXPERTS - 1)) : raw_e;
        if (tl < 0 || tl >= HS.layers || e < 0 || e >= HS_EXPERTS) continue;
        long key = (long)tl * HS_EXPERTS + e;
        if (HS.addr[key] || HS.gpu_of[key] || hs_find(tl, e) >= 0) continue;
        if (hs_assign(tl, e, 0) < 0) break;
    }
    int added = *HS.loaded_n - from;
    if (added <= 0) return;
    hs_io_submit();
    HS_N_PREFETCH += added;
}

/* E-H35a: 新しい hint が届いていれば即座に IO thread へ提出する（hs_process 内の hs_compute 前からも呼ぶことで、
 * CPU 計算中の 1〜2ms の間も NVMe IO thread を遊ばせずに L+1 / L+2 を並行先読みする）。 */
static int hs_drain_hint(int cur_layer) {
    if (!HS.hint || !HS.gpu_of) return 0;
    int hseq = HS.hint[0];
    if (hseq == HS_LAST_HINT || hseq == 0) return 0;
    atomic_thread_fence(memory_order_seq_cst);
    int hl = HS.hint[1];
    if (hl > cur_layer && hl <= cur_layer + 2) {
        HS_LAST_HINT = hseq;
        hs_prefetch();
        return 1;
    }
    return 0;
}

/* 1 回の要求を処理する。戻り値 0 が成功（done は呼出側が書く）。 */
static int hs_process(int layer, int rows) {
    if (layer < 0 || layer >= HS.layers || rows < 1 || rows > HS.maxr) return -11;
    int npair = rows * HS_TOPK;
    int ex_of[HS_TOPK * 64], tok_of[HS_TOPK * 64], pair_of[HS_TOPK * 64], slot_of[HS_TOPK * 64], na = 0;
    if (npair > HS_TOPK * 64) return -12;
    hs_io_reset_if_new_block();
    atomic_store(&HS_CUR_LAYER, layer);
    HS_NEW_FROM = HS.loaded_n ? *HS.loaded_n : 0;
    for (int p = 0; p < npair; p++) HS.ram_mask[p] = 0;
    for (int t = 0; t < rows; t++) {
        for (int l = 0; l < HS_TOPK; l++) {
            int e = HS.ids[t * HS_TOPK + l];
            if (e < 0 || e >= HS_EXPERTS) return -13;
            int dup = 0;
            for (int q = 0; q < l; q++) dup |= HS.ids[t * HS_TOPK + q] == e;  /* 畳み: 同じ token の先頭の lane だけ */
            if (dup) continue;
            long key = (long)layer * HS_EXPERTS + e;
            int slot = -1;
            if (HS.gpu_of && HS.gpu_of[key]) { HS_N_PAIRS_GPU++; continue; }  /* GPU 段・PCIe-share: worker は計算しない */
            if (HS.addr[key] == 0) {
                if (!HS.gpu_of) { HS_N_PAIRS_GPU++; continue; }  /* 読込みを使わない構成の非常駐: 計算しない */
                slot = hs_load(layer, e);
                if (slot < 0) return -14;
            }
            ex_of[na] = e; tok_of[na] = t; pair_of[na] = t * HS_TOPK + l; slot_of[na] = slot; na++;
        }
    }
    int fresh = HS.loaded_n ? *HS.loaded_n - HS_NEW_FROM : 0;
    int par_slots[HS_TOPK * 64];
    int n_par = 0;
    int use_par_cp = ((HS.flags & HS_FLAG_GPU_LOADS) && HS.map_of && HS_IO_N >= 2 && HS.expert_bytes >= 65536);
    if (fresh > 0) {
        int io_needed = 0;
        if (use_par_cp) {
            int end = *HS.loaded_n;
            for (int idx = HS_NEW_FROM; idx < end; idx++) {
                long key = (long)HS.loaded[3 * idx] * HS_EXPERTS + HS.loaded[3 * idx + 1];
                if (HS.map_of[key] && n_par < HS_TOPK * 64) {
                    atomic_store(&HS_IO_STATE[idx], 2);
                    par_slots[n_par++] = idx;
                } else {
                    io_needed = 1;
                }
            }
            if (io_needed) {
                hs_io_submit();
            } else {
                atomic_store(&HS_IO_AVAIL, end);
            }
        } else {
            hs_io_submit();  /* この要求で新しく要る expert の読みを、読込みの thread へ（計算と重ねる） */
        }
        HS_N_READ += fresh;
    }
    /* E-H35a: GPU が直後に出した L+1 / L+2 の hint が届いていれば、hs_compute 前に IO thread へ提出して並行読込みさせる */
    hs_drain_hint(layer);
    if (na == 0) {
        if ((HS.flags & HS_FLAG_GPU_LOADS) && HS.gpu_job_n) *HS.gpu_job_n = 0;
        return 0;
    }
    /* expert ID 昇順、同じ expert の中は pair 番号の昇順（挿入整列、na ≤ 640） */
    for (int i = 1; i < na; i++) {
        int e = ex_of[i], t = tok_of[i], p = pair_of[i], sl = slot_of[i], j = i - 1;
        while (j >= 0 && (ex_of[j] > e || (ex_of[j] == e && pair_of[j] > p))) {
            ex_of[j + 1] = ex_of[j]; tok_of[j + 1] = tok_of[j]; pair_of[j + 1] = pair_of[j]; slot_of[j + 1] = slot_of[j]; j--;
        }
        ex_of[j + 1] = e; tok_of[j + 1] = t; pair_of[j + 1] = p; slot_of[j + 1] = sl;
    }
    /* 今すぐ計算できる expert（RAM に常駐・読み終わった pool）と、読みを待つ expert に分ける（expert ごとに同じ印） */
    uint64_t base_of[HS_TOPK * 64];
    uint8_t later[HS_TOPK * 64];
    int waiting = 0;
    for (int a = 0; a < na; a++) {
        if (a > 0 && ex_of[a] == ex_of[a - 1]) { base_of[a] = base_of[a - 1]; later[a] = later[a - 1]; continue; }
        if (slot_of[a] < 0) {
            base_of[a] = HS.addr[(long)layer * HS_EXPERTS + ex_of[a]];
            later[a] = 0;
        } else {
            base_of[a] = (HS.flags & HS_FLAG_MAP) ? HS.map_of[(long)layer * HS_EXPERTS + ex_of[a]] : HS.pool[slot_of[a]];
            later[a] = atomic_load(&HS_IO_STATE[slot_of[a]]) == 1 ? 0 : 1;
            waiting += later[a];
        }
    }
    if (HS.flags & HS_FLAG_GPU_LOADS) {
        if (waiting || n_par > 0) {
            int64_t t0 = hs_now_ns();
            if (use_par_cp) {
                /* 未着手（state==0）の先読み済み待ち slot も回収して HS_IO 8チャンク並列 memcpy へ合流させる */
                for (int a = 0; a < na; a++) {
                    if (later[a] && (a == 0 || ex_of[a] != ex_of[a - 1])) {
                        int idx = slot_of[a];
                        long key = (long)HS.loaded[3 * idx] * HS_EXPERTS + HS.loaded[3 * idx + 1];
                        int zero = 0;
                        if (HS.map_of[key] && n_par < HS_TOPK * 64 &&
                            atomic_compare_exchange_strong(&HS_IO_STATE[idx], &zero, 2)) {
                            par_slots[n_par++] = idx;
                        }
                    }
                }
                if (n_par > 0) {
                    hs_demand_copy_slots(par_slots, n_par);
                    for (int i = 0; i < n_par; i++) atomic_store(&HS_IO_STATE[par_slots[i]], 1);
                }
            }
            for (int a = 0; a < na; a++) {
                if (later[a] && (a == 0 || ex_of[a] != ex_of[a - 1])) {
                    if (atomic_load(&HS_IO_STATE[slot_of[a]]) != 1) {
                        if (hs_io_wait(slot_of[a]) != 0) return -15;
                    }
                    HS_N_LATE++;
                }
            }
            HS_NS_READ += hs_now_ns() - t0;
        }
        int k = 0;
        int tmp_idx = 0;
        int max_jobs = HS.maxr * HS_TOPK;
        int a = 0;
        while (a < na) {
            int a1 = a + 1;
            while (a1 < na && ex_of[a1] == ex_of[a]) a1++;
            if (k >= max_jobs) return -16;
            int src_slot = slot_of[a];
            if (src_slot < 0) {
                if (tmp_idx >= max_jobs) return -16;
                src_slot = HS.npool + tmp_idx++;
                hs_demand_copy_raw((void *)(uintptr_t)HS.pool[src_slot], (const void *)(uintptr_t)base_of[a], (size_t)HS.expert_bytes);
            }
            const uint8_t *ebuf = (const uint8_t *)(uintptr_t)HS.pool[src_slot];
            float g_gate = 0.0f, g_up = 0.0f, g_down = 0.0f;
            memcpy(&g_gate, ebuf + HS.off[2], sizeof(float));
            memcpy(&g_up, ebuf + HS.off[5], sizeof(float));
            memcpy(&g_down, ebuf + HS.off[8], sizeof(float));
            HS.gpu_job_slot[k] = src_slot;
            HS.gpu_job_glob[k * 3 + 0] = g_gate;
            HS.gpu_job_glob[k * 3 + 1] = g_up;
            HS.gpu_job_glob[k * 3 + 2] = g_down;
            int cnt = a1 - a;
            if (cnt > 16) return -17;
            for (int m = 0; m < cnt; m++) {
                HS.gpu_job_tok[k * 16 + m] = tok_of[a + m];
                HS.gpu_job_pair[k * 16 + m] = pair_of[a + m];
            }
            for (int m = cnt; m < 16; m++) {
                HS.gpu_job_tok[k * 16 + m] = -1;
                HS.gpu_job_pair[k * 16 + m] = -1;
            }
            k++;
            a = a1;
        }
        HS_N_PAIRS_CPU += na;
        HS_N_EXPERTS_CPU += k;
        *HS.gpu_job_n = k;
        return 0;
    }
    int rc = hs_compute(rows, na, ex_of, tok_of, pair_of, base_of, later, 0);
    if (rc != 0) return rc;
    /* E-H35a: 常駐分の計算中に届いた hint も待ちの前に吸い上げて IO thread へ渡す */
    hs_drain_hint(layer);
    if (waiting) {
        int64_t t0 = hs_now_ns();
        for (int a = 0; a < na; a++)
            if (later[a] && (a == 0 || ex_of[a] != ex_of[a - 1]) && hs_io_wait(slot_of[a]) != 0) return -15;
        HS_NS_READ += hs_now_ns() - t0;
        rc = hs_compute(rows, na, ex_of, tok_of, pair_of, base_of, later, 1);
    }
    return rc;
}

static void hs_answer(int seq, int rc) {
    atomic_thread_fence(memory_order_seq_cst);
    *HS.done = rc == 0 ? seq : -seq;
    atomic_thread_fence(memory_order_seq_cst);
    HS_SERVED++;
}

static void *hs_loop(void *arg) {
    (void)arg;
    int last = *HS.req;
    HS_LAST_HINT = HS.hint ? HS.hint[0] : 0;
    int last_layer = -1;
    long idle = 0;
    while (atomic_load(&HS_RUN)) {
        int seq = *HS.req;
        if (HS.hint && (seq == last || seq == 0)) {
            if (hs_drain_hint(last_layer)) continue;
        }
        if (seq == last || seq == 0) {
            hs_cpu_pause();
            if (++idle > 600000) {
                struct timespec ts = {0, 20000};  /* 10ms 以上要求が無い idle 時のみ 20µs ずつ眠る（層間では絶対に眠らない） */
                nanosleep(&ts, NULL);
            }
            continue;
        }
        idle = 0;
        atomic_thread_fence(memory_order_seq_cst);
        int layer = HS.req[1], rows = HS.req[2];
        int64_t t0 = hs_now_ns();
        int rc = hs_process(layer, rows);
        HS_NS_TOTAL += hs_now_ns() - t0;
        hs_answer(seq, rc);
        last_layer = layer;
        last = seq;
    }
    return NULL;
}

/* worker を起動する（process で 1 つ）。cfg の pointer は stop まで生きていること。 */
VT_API int vt_hs_start(const vt_hs_cfg *cfg) {
    if (!POOL_READY) return -1;
    if (HS_STARTED) return -2;
    if (cfg->maxr < 1 || cfg->maxr > 64 || cfg->H % 16 || cfg->I % 16) return -3;
    if ((cfg->flags & HS_FLAG_MAP) && (!cfg->gpu_of || !cfg->map_of)) return -3;
    if ((cfg->flags & HS_FLAG_GPU_LOADS) && ((cfg->flags & HS_FLAG_MAP) || !cfg->gpu_of || !cfg->gpu_job_n ||
                                             !cfg->gpu_job_slot || !cfg->gpu_job_glob || !cfg->gpu_job_tok || !cfg->gpu_job_pair))
        return -3;
    if (cfg->gpu_of && (!cfg->fd_of || !cfg->foff || !cfg->pool || !cfg->loaded || !cfg->loaded_n || cfg->npool < 1 ||
                        cfg->expert_bytes < 1)) return -6;
    HS = *cfg;
    HS_PAIRS = malloc(sizeof(float) * (size_t)cfg->maxr * HS_TOPK * cfg->H);
    HS_SCRATCH = aligned_alloc(64, ((size_t)vt_scratch_bytes(cfg->maxr, cfg->H, cfg->I, cfg->maxr * HS_TOPK, cfg->maxr * HS_TOPK) + 63) / 64 * 64);
    if (!HS_PAIRS || !HS_SCRATCH) return -4;
    HS_N_PAIRS_CPU = HS_N_PAIRS_GPU = HS_N_EXPERTS_CPU = HS_N_PREFETCH_USED = HS_N_LATE = 0;
    HS_SERVED = 0;
    HS_IO_N = 0;
    HS_IO_STATE = NULL;
    if (cfg->gpu_of) {
        HS_IO_STATE = calloc((size_t)cfg->npool, sizeof(atomic_int));
        if (!HS_IO_STATE) return -4;
        atomic_store(&HS_IO_NEXT, 0);
        atomic_store(&HS_CUR_LAYER, -1);
        atomic_store(&HS_IO_AVAIL, 0);
        atomic_store(&HS_IO_BUSY, 0);
        atomic_store(&HS_IO_SLEEPING, 0);
        atomic_store(&HS_DEM_GEN, 0);
        atomic_store(&HS_IO_RUN, 1);
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        int io_want = (ncpu >= 24) ? HS_IO_MAX : ((ncpu >= 12) ? 8 : 4);
        const char *env_io = getenv("VTRINO_HS_IO_THREADS");
        if (env_io && env_io[0]) {
            int req_io = atoi(env_io);
            if (req_io >= 1 && req_io <= HS_IO_MAX) io_want = req_io;
        }
        if (io_want > HS_IO_MAX) io_want = HS_IO_MAX;
        for (int i = 0; i < io_want; i++) {
            if (pthread_create(&HS_IO_TH[i], NULL, hs_io_loop, NULL) != 0) break;
            HS_IO_N++;
        }
        if (HS_IO_N == 0) return -5;
    }
    atomic_store(&HS_RUN, 1);
    if (pthread_create(&HS_TH, NULL, hs_loop, NULL) != 0) return -5;
    HS_STARTED = 1;
    return 0;
}

VT_API int vt_hs_stop(void) {
    if (!HS_STARTED) return 0;
    atomic_store(&HS_RUN, 0);
    pthread_join(HS_TH, NULL);
    if (HS_IO_N) {
        pthread_mutex_lock(&HS_IO_MU);
        atomic_store(&HS_IO_RUN, 0);
        pthread_cond_broadcast(&HS_IO_CV);
        pthread_mutex_unlock(&HS_IO_MU);
        for (int i = 0; i < HS_IO_N; i++) pthread_join(HS_IO_TH[i], NULL);
        HS_IO_N = 0;
    }
    free(HS_IO_STATE); HS_IO_STATE = NULL;
    free(HS_PAIRS); HS_PAIRS = NULL;
    free(HS_SCRATCH); HS_SCRATCH = NULL;
    HS_STARTED = 0;
    return 0;
}

VT_API long vt_hs_served(void) { return HS_SERVED; }

/* E-H21: worker の時間の内訳 out[7] = {要求の数, 処理の合計 ns, 読みの ns, 計算の ns, 読んだ expert の数, 先読みの ns, 先読みの数} */
VT_API void vt_hs_stats(int64_t *out) {
    out[0] = HS_SERVED; out[1] = HS_NS_TOTAL; out[2] = HS_NS_READ; out[3] = HS_NS_COMPUTE; out[4] = HS_N_READ;
    out[5] = HS_NS_PREFETCH; out[6] = HS_N_PREFETCH;
    out[7] = HS_N_PAIRS_CPU; out[8] = HS_N_PAIRS_GPU; out[9] = HS_N_EXPERTS_CPU; out[10] = HS_N_PREFETCH_USED; out[11] = HS_N_LATE;
}

/* host（CPU の経路・検査）からの要求: ids・x を書いた後に呼ぶ（fence の後に seq を立てる。弱い memory 順序の CPU でも
 * worker が seq を見た時に ids・x が見える）。 */
VT_API int vt_hs_publish(int seq, int layer, int rows) {
    if (!HS_STARTED) return -1;
    HS.req[1] = layer;
    HS.req[2] = rows;
    atomic_thread_fence(memory_order_seq_cst);
    HS.req[0] = seq;
    atomic_thread_fence(memory_order_seq_cst);
    return 0;
}

/* done が seq か -seq になるまで待つ（timeout_us を超えたら 0）。戻り値は done の値。 */
VT_API int vt_hs_wait(int seq, long timeout_us) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        int d = *HS.done;
        if (d == seq || d == -seq) {
            atomic_thread_fence(memory_order_seq_cst);
            return d;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if ((t1.tv_sec - t0.tv_sec) * 1000000L + (t1.tv_nsec - t0.tv_nsec) / 1000 > timeout_us) return 0;
    }
}

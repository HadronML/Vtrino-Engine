/* AVX2 経路を scalar 経路と比べる C の照合 harness（x86-64 で実行。Apple Silicon では Rosetta）。 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *gate, *gate_s, *up, *up_s, *down, *down_s;
    float g_gate, g_up, g_down;
} vt_expert;
int vt_init(int threads);
int vt_set_path(int path);
long vt_scratch_bytes(int R, int H, int I, int n_exp, int assignments);
int vt_moe(int R, int H, int I, int n_exp, const vt_expert *ex, const int32_t *start, const int32_t *tok, const float *wgt,
           const uint16_t *xb, float *out, uint8_t *scratch);

static uint32_t rng = 12345;
static uint32_t next(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

int main(void) {
    enum { H = 2560, I = 640, E = 10, R = 3 };
    if (vt_init(4) < 0) return 1;
    vt_expert ex[E];
    for (int e = 0; e < E; e++) {
        uint8_t *buf[6];
        size_t sizes[6] = {I * H / 2, I * H / 16, I * H / 2, I * H / 16, H * I / 2, H * I / 16};
        for (int k = 0; k < 6; k++) {
            buf[k] = malloc(sizes[k]);
            for (size_t j = 0; j < sizes[k]; j++) buf[k][j] = (k % 2) ? (uint8_t)(40 + next() % 20) : (uint8_t)next();
        }
        ex[e] = (vt_expert){buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], 1e-3f, 1e-3f, 1e-3f};
    }
    int32_t start[E + 1], tok[E * R];
    float wgt[E * R];
    int a = 0;
    for (int e = 0; e < E; e++) {
        start[e] = a;
        for (int r = 0; r < R; r++) { tok[a] = r; wgt[a] = 0.1f; a++; }
    }
    start[E] = a;
    uint16_t *xb = malloc(sizeof(uint16_t) * R * H);
    for (int k = 0; k < R * H; k++) {
        float f = ((float)(next() % 2001) - 1000.0f) / 500.0f;
        uint32_t u; memcpy(&u, &f, 4); xb[k] = (uint16_t)(u >> 16);
    }
    float *out[2];
    uint8_t *scratch = aligned_alloc(64, (size_t)((vt_scratch_bytes(R, H, I, E, a) + 63) / 64 * 64));
    for (int p = 0; p < 2; p++) {
        out[p] = calloc(R * H, sizeof(float));
        if (vt_set_path(p) != p) { printf("FAIL set_path %d\n", p); return 1; }
        if (vt_moe(R, H, I, E, ex, start, tok, wgt, xb, out[p], scratch) != 0) return 1;
    }
    double worst = 0;
    for (int k = 0; k < R * H; k++) {
        double d = fabs((double)out[0][k] - out[1][k]), tol = 1e-2 + 1e-2 * fabs((double)out[0][k]);
        if (!isfinite(out[1][k])) { printf("FAIL nonfinite\n"); return 1; }
        if (d / tol > worst) worst = d / tol;
    }
    printf("%s avx2 worst=%.4f\n", worst <= 1.0 ? "PASS" : "FAIL", worst);
    return worst <= 1.0 ? 0 : 1;
}

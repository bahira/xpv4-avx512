/* XPv4 pruning bounds: AVX2 reference vs AVX-512 VNNI kernels.
   The AVX-512 path is compiled (xp512_kernels.c) and only executed when the
   CPU reports avx512f + avx512bw + avx512vnni; otherwise it is reported as
   skipped. The AVX2 path is always compared against the scalar reference. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <immintrin.h>
#include "xp512.h"

#define D 64
#define TRIALS 100000

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static int ri(int lo, int hi) { return lo + (int)(xs() % (uint64_t)(hi - lo + 1)); }

static int32_t scalar_box_dot(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U) {
    int64_t s = 0;
    for (int d = 0; d < D; d++) { int b = neg[d] ? L[d] : U[d]; s += (int64_t)q[d] * b; }
    return (int32_t)s;
}
static int32_t avx2_box_dot(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U) {
    __m256i acc = _mm256_setzero_si256();
    for (int d = 0; d < D; d += 16) {
        __m128i l8 = _mm_loadu_si128((const __m128i *)(L + d));
        __m128i u8 = _mm_loadu_si128((const __m128i *)(U + d));
        __m128i n8 = _mm_loadu_si128((const __m128i *)(neg + d));
        __m128i b8 = _mm_blendv_epi8(u8, l8, n8);
        __m256i b16 = _mm256_cvtepi8_epi16(b8);
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q + d));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q16, b16));
    }
    __m128i lo = _mm256_castsi256_si128(acc), hi = _mm256_extracti128_si256(acc, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}
static float avx2_exact_dot(const float *q, const int8_t *k) {
    __m256 acc = _mm256_setzero_ps();
    for (int d = 0; d < D; d += 8) {
        __m256i k32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(k + d)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(k32), _mm256_loadu_ps(q + d), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo), su = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, su);
    return _mm_cvtss_f32(_mm_add_ss(su, sh));
}

int main(void) {
    int f = __builtin_cpu_supports("avx512f") ? 1 : 0;
    int bw = __builtin_cpu_supports("avx512bw") ? 1 : 0;
    int vnni = __builtin_cpu_supports("avx512vnni") ? 1 : 0;
    int have = f && bw && vnni;
    printf("CPU: avx512f=%d avx512bw=%d avx512vnni=%d -> AVX-512 VNNI %s\n", f, bw, vnni,
           have ? "available" : "NOT available (compiled, not executed)");

    int16_t q[D]; int8_t neg[D], L[D], U[D], k[D]; float qf[D];
    long bad2 = 0, bad512 = 0, badx2 = 0, badx512 = 0;
    for (int it = 0; it < TRIALS; it++) {
        for (int d = 0; d < D; d++) {
            q[d] = (int16_t)ri(-32767, 32767);
            int a = ri(-127, 127), b = ri(-127, 127);
            if (a > b) { int t = a; a = b; b = t; }
            L[d] = (int8_t)a; U[d] = (int8_t)b;
            neg[d] = (int8_t)(ri(0, 1) ? -1 : 0);
            k[d] = (int8_t)ri(-127, 127);
            qf[d] = (float)ri(-100000, 100000) / 1000.0f;
        }
        int32_t rs = scalar_box_dot(q, neg, L, U);
        if (avx2_box_dot(q, neg, L, U) != rs) bad2++;
        if (have && xp512_box_dot(q, neg, L, U) != rs) bad512++;

        double esd = 0.0, sumabs = 0.0;
        for (int d = 0; d < D; d++) { double term = (double)qf[d] * (double)k[d]; esd += term; sumabs += fabs(term); }
        double tol = 1e-5 * sumabs + 1e-6;   /* gamma_64 ~ 3.8e-6, with margin */
        if (fabs((double)avx2_exact_dot(qf, k) - esd) > tol) badx2++;
        if (have && fabs((double)xp512_exact_dot(qf, k) - esd) > tol) badx512++;
    }
    printf("box dot   : AVX2 vs scalar mismatches %ld/%d\n", bad2, TRIALS);
    printf("box dot   : AVX-512 %s\n", have ? (bad512 ? "MISMATCH" : "exact match") : "skipped (not executed)");
    printf("exact dot : AVX2 out-of-tolerance %ld/%d\n", badx2, TRIALS);
    printf("exact dot : AVX-512 %s\n", have ? (badx512 ? "MISMATCH" : "within tolerance") : "skipped (not executed)");
    int ok = (bad2 == 0) && (bad512 == 0) && (badx2 == 0) && (badx512 == 0);
    printf("%s\n", ok ? "RESULT: PASS" : "RESULT: FAIL");
    return ok ? 0 : 1;
}

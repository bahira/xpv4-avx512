/* AVX-512 VNNI kernels for the XPv4 pruning bounds.
   Build: gcc -O3 -mavx512f -mavx512bw -mavx512vnni -c xp512_kernels.c
   These run only on CPUs with AVX-512 VNNI; the caller checks first. */
#include "xp512.h"
#include <immintrin.h>

/* sum_d q_i16[d] * (neg[d] ? L[d] : U[d]), exactly as the AVX2 reference.
   _mm512_dpwssd_epi32 does signed 16x16 dot-accumulate into int32, which is
   bit-identical to _mm256_madd_epi16 summed over the same products. */
int32_t xp512_box_dot(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U) {
    __m512i acc = _mm512_setzero_si512();
    for (int d = 0; d < XP512_D; d += 32) {
        __m256i l8 = _mm256_loadu_si256((const __m256i *)(L + d));
        __m256i u8 = _mm256_loadu_si256((const __m256i *)(U + d));
        __m256i n8 = _mm256_loadu_si256((const __m256i *)(neg + d));
        __m256i b8 = _mm256_blendv_epi8(u8, l8, n8);
        __m512i b16 = _mm512_cvtepi8_epi16(b8);
        __m512i q16 = _mm512_loadu_si512((const void *)(q + d));
        acc = _mm512_dpwssd_epi32(acc, q16, b16);
    }
    return _mm512_reduce_add_epi32(acc);
}

/* FP32 dot of a float query with an int8 key, matching the AVX2 reference. */
float xp512_exact_dot(const float *q, const int8_t *k) {
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < XP512_D; d += 16) {
        __m128i k8 = _mm_loadu_si128((const __m128i *)(k + d));
        __m512i k32 = _mm512_cvtepi8_epi32(k8);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(k32), _mm512_loadu_ps(q + d), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

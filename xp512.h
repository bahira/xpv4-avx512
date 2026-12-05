#ifndef XP512_H
#define XP512_H
#include <stdint.h>

#define XP512_D 64

/* AVX-512 VNNI implementations. Compiled in their own translation unit with
   -mavx512f -mavx512bw -mavx512vnni; only called when the CPU supports them. */
int32_t xp512_box_dot(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U);
float   xp512_exact_dot(const float *q, const int8_t *k);

#endif

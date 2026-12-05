#!/usr/bin/env bash
set -e
CC=${CC:-gcc}
$CC -O3 -Wall -Wextra -mavx2 -mfma -c xp_avx512.c -o xp_avx512.o
$CC -O3 -Wall -Wextra -mavx512f -mavx512bw -mavx512vnni -c xp512_kernels.c -o xp512_kernels.o
$CC xp_avx512.o xp512_kernels.o -o xp_avx512 -lm
exec ./xp_avx512

CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra
AVX2 = -mavx2 -mfma
AVX512 = -mavx512f -mavx512bw -mavx512vnni

xp_avx512: xp_avx512.c xp512_kernels.c xp512.h
	$(CC) $(CFLAGS) $(AVX2) -c xp_avx512.c -o xp_avx512.o
	$(CC) $(CFLAGS) $(AVX512) -c xp512_kernels.c -o xp512_kernels.o
	$(CC) xp_avx512.o xp512_kernels.o -o xp_avx512 -lm

run: xp_avx512
	./xp_avx512

clean:
	rm -f *.o xp_avx512 xp_avx512.exe

.PHONY: run clean

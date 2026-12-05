# XPv4 AVX-512 VNNI bounds

**AVX-512 VNNI kernels for the XPv4 pruning bounds**, next to the AVX2 reference
and a scalar oracle. This is the `v8.0` "AVX-512 VNNI (`vpdpbusd`/`vpdpwssd`)"
roadmap item, implemented as a standalone, testable unit.

The box bound of XPv4 is `sum_d q_i16[d] * B*[d]` with `B*[d] = neg[d] ? L[d] : U[d]`.
In AVX2 that is `_mm256_madd_epi16` (16 signed 16x16 products per instruction).
In AVX-512 VNNI, `_mm512_dpwssd_epi32` is a **signed 16x16 dot-accumulate into
int32**: it computes exactly the same integer sum, only 32 lanes wide instead of
16. The query stays `int16`, so **there is no precision change** -- the AVX-512
result is bit-identical to the AVX2 one, not an approximation.

The exact `float x int8` L0 dot is also ported (`_mm512_cvtepi8_epi32` +
`_mm512_fmadd_ps`).

## Build and run

POSIX / WSL (AVX2 + FMA for the harness; AVX-512 VNNI for the kernels):

```bash
./run.sh
```

or with make:

```bash
make run
```

Windows (MinGW):

```bash
gcc -O3 -mavx2 -mfma -c xp_avx512.c -o xp_avx512.o
gcc -O3 -mavx512f -mavx512bw -mavx512vnni -c xp512_kernels.c -o xp512_kernels.o
gcc xp_avx512.o xp512_kernels.o -o xp_avx512.exe -lm
./xp_avx512.exe
```

The AVX-512 code lives in its own translation unit so the rest of the program
is never auto-vectorized with EVEX instructions: on a CPU without AVX-512 the
binary runs fine and simply skips the AVX-512 comparisons.

## Verified here (i7-7660U, 2 cores, Windows, MinGW gcc 15.2)

This CPU has no AVX-512, so the run is:

```
CPU: avx512f=0 avx512bw=0 avx512vnni=0 -> AVX-512 VNNI NOT available (compiled, not executed)
box dot   : AVX2 vs scalar mismatches 0/100000
box dot   : AVX-512 skipped (not executed)
exact dot : AVX2 out-of-tolerance 0/100000
exact dot : AVX-512 skipped (not executed)
RESULT: PASS
```

- **AVX2 path**: bit-identical to the scalar oracle over 100,000 random cases for
  the integer box dot, and within the standard `gamma_64` FP32 error bound
  (`1e-5 * sum|terms| + 1e-6`) against a `double` reference for the exact dot.
- **AVX-512 path**: compiles clean with `-mavx512f -mavx512bw -mavx512vnni`, and
  `objdump -d xp512_kernels.o` confirms real EVEX code: `vpdpwssd %zmm`, `%zmm`
  loads, `vfmadd132ps %zmm`. It is **not executed here** (no AVX-512 hardware).

## What to verify on an AVX-512 machine

`./run.sh` will print `available` and compare the AVX-512 box dot against the
scalar oracle over the same 100,000 cases (`exact match` expected, since
`vpdpwssd` is the same integer operation as `vpmaddwd`), and the exact dot within
tolerance. `RESULT: PASS` with both AVX-512 lines asserted is the proof.

## Honest limits

- No AVX-512 CPU on the authoring machine: the AVX-512 kernels are compiled and
  inspected, not run. The bit-exactness claim is by construction (same integer
  products, wider accumulation) and is what the other machine must confirm.
- The 2x-4x throughput gain of AVX-512 over AVX2 is **not measured** here.
- This is one kernel of the XPv4 engine, not the full attention pipeline: it
  demonstrates the bound arithmetic, not end-to-end latency.

## License

MIT.

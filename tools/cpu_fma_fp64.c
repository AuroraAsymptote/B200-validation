/*
 * Single-core FP64 SIMD FMA peak throughput microbenchmark for GB300 Grace CPU acceptance.
 * Keeps 12 independent SIMD vector accumulators strictly in registers (zero loop loads)
 * to saturate all hardware FMA pipelines (4x128-bit NEON/SVE on Grace Neoverse V2).
 *
 * Build: gcc -O3 -march=native -ffp-contract=fast cpu_fma_fp64.c -o cpu_fma_fp64
 * Usage: taskset -c <core> ./cpu_fma_fp64 [seconds]   (default: 5 seconds)
 *
 * Zero external dependencies beyond standard C library + POSIX clock_gettime.
 */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define VEC_BYTES 16
#define VEC_ELEMS 2

typedef double vec_t __attribute__((vector_size(VEC_BYTES)));

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static vec_t splat(double x) {
    vec_t v;
    for (int i = 0; i < VEC_ELEMS; ++i) {
        v[i] = x;
    }
    return v;
}

#define FMA_STEP \
    a0  = a0  * m + c; a1  = a1  * m + c; a2  = a2  * m + c; a3  = a3  * m + c; \
    a4  = a4  * m + c; a5  = a5  * m + c; a6  = a6  * m + c; a7  = a7  * m + c; \
    a8  = a8  * m + c; a9  = a9  * m + c; a10 = a10 * m + c; a11 = a11 * m + c;

int main(int argc, char **argv) {
    double target_sec = argc > 1 ? atof(argv[1]) : 5.0;
    if (target_sec < 0.5) target_sec = 0.5;

    /* Keep the multiplier runtime-dependent. All increments are exact in FP64. */
    volatile double factor = 1.0;
    const vec_t m = splat(factor);
    const vec_t c = splat(1.0);
    const int core = sched_getcpu();
    vec_t a0  = splat(1.0), a1  = splat(2.0), a2  = splat(3.0), a3  = splat(4.0);
    vec_t a4  = splat(5.0), a5  = splat(6.0), a6  = splat(7.0), a7  = splat(8.0);
    vec_t a8  = splat(9.0), a9  = splat(10.0), a10 = splat(11.0), a11 = splat(12.0);

    const unsigned long long batch = 4000000ULL;
    const double flops_per_iter = 12.0 * (double)VEC_ELEMS * 2.0 * 4.0;

    /* Warmup */
    for (unsigned long long i = 0; i < batch / 4; ++i) {
        FMA_STEP; FMA_STEP; FMA_STEP; FMA_STEP;
    }

    double t0 = now_sec();
    double t1 = t0;
    unsigned long long total = 0;
    while ((t1 = now_sec()) - t0 < target_sec) {
        for (unsigned long long i = 0; i < batch; ++i) {
            FMA_STEP; FMA_STEP; FMA_STEP; FMA_STEP;
        }
        total += batch;
    }

    double elapsed = now_sec() - t0;
    vec_t accum[] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11};
    const double steps = (double)(batch + 4ULL * total);
    double sink = 0;
    if (core < 0 || sched_getcpu() != core) return 2;
    for (int i = 0; i < 12; ++i) {
        for (int lane = 0; lane < VEC_ELEMS; ++lane) {
            if (accum[i][lane] != steps + i + 1) {
                fprintf(stderr, "CPU %d accumulator %d lane %d mismatch\n", core, i, lane);
                return 1;
            }
            sink += accum[i][lane];
        }
    }
    double total_flops = (double)total * flops_per_iter;
    double gops = total_flops / (elapsed * 1e9);

    printf("core=%d verified=1 vec_elems=%d elapsed_s=%.4f total_flops=%.3e fp64_fma_gops=%.3f checksum=%.6e\n",
           core, VEC_ELEMS, elapsed, total_flops, gops, (double)sink);
    return 0;
}

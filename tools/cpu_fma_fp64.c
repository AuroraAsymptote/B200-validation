/*
 * Single-core FP64 SIMD FMA peak throughput microbenchmark for GB300 Grace CPU acceptance.
 * Measures sustained FP64 Gop/s on the pinned core (bind with taskset -c <core>).
 *
 * Build: gcc -O3 -march=native -ffp-contract=fast -funroll-loops cpu_fma_fp64.c -o cpu_fma_fp64
 * Usage: cpu_fma_fp64 [seconds]   (default: 5 seconds)
 *
 * Zero external dependencies beyond standard C library + POSIX clock_gettime.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define LANES 64

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fma_kernel(double * __restrict acc,
                       const double * __restrict mul,
                       const double * __restrict add,
                       unsigned long long iters) {
    for (unsigned long long i = 0; i < iters; ++i) {
        for (int k = 0; k < LANES; ++k) {
            acc[k] = acc[k] * mul[k] + add[k];
        }
    }
}

int main(int argc, char **argv) {
    double target_sec = 5.0;
    if (argc > 1) {
        target_sec = atof(argv[1]);
        if (target_sec < 0.5) target_sec = 0.5;
    }

    double acc[LANES] __attribute__((aligned(64)));
    double mul[LANES] __attribute__((aligned(64)));
    double add[LANES] __attribute__((aligned(64)));

    for (int k = 0; k < LANES; ++k) {
        acc[k] = 1.0 + 0.01 * (double)k;
        mul[k] = 1.0000000000000002;
        add[k] = 1e-12 * (double)(k + 1);
    }

    const unsigned long long batch = 4000000ULL;
    const double flops_per_iter = (double)LANES * 2.0;

    /* Warmup */
    fma_kernel(acc, mul, add, batch / 4);

    double t0 = now_sec();
    double t1 = t0;
    unsigned long long total_iters = 0;
    while ((t1 = now_sec()) - t0 < target_sec) {
        fma_kernel(acc, mul, add, batch);
        total_iters += batch;
    }

    volatile double sink = 0.0;
    for (int k = 0; k < LANES; ++k) {
        sink += acc[k];
    }
    double elapsed = t1 - t0;
    double total_flops = (double)total_iters * flops_per_iter;
    double gops = total_flops / (elapsed * 1e9);

    printf("elapsed_s=%.4f total_flops=%.3e fp64_fma_gops=%.3f checksum=%.6e\n",
           elapsed, total_flops, gops, (double)sink);
    return 0;
}

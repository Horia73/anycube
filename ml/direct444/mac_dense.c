// Time the FP32 matrix products only, using the same API as src/neural/model.rs.
// This does not train a model or predict its solving quality. Reusing an array
// of weights intentionally avoids allocating a full billion-parameter model.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static float *matrix(size_t n, float scale) {
    float *p = malloc(n * sizeof(*p));
    if (!p) {
        perror("matrix");
        exit(1);
    }
    uint32_t s = 1234567;
    for (size_t i = 0; i < n; ++i) {
        s = 1664525u * s + 1013904223u;
        p[i] = ((int32_t)(s >> 8) - 8388608) * (scale / 8388608.f);
    }
    return p;
}

static void trial(int rows, int width, int layers, int round) {
    const size_t count = (size_t)rows * width;
    float *a = matrix(count, 1.f);
    float *b = matrix(count, 1.f);
    float *w = matrix((size_t)width * width, sqrtf(3.f / width));
    // Warm up outside the timed section and use a separate output buffer.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, width, width,
                1.f, a, width, w, width, 0.f, b, width);
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    for (int i = 0; i < layers; ++i) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, width, width,
                    1.f, a, width, w, width, 0.f, b, width);
        float *tmp = a;
        a = b;
        b = tmp;
    }
    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC) - start;
    if (!isfinite(a[0]) || !isfinite(a[count - 1])) {
        fprintf(stderr, "nonfinite result\n");
        exit(1);
    }
    printf("%d\t%d\t%d\t%d\t%d\t%.3f\n", round, rows, width, layers,
           width * width * layers, elapsed / 1e6);
    fflush(stdout);
    free(a);
    free(b);
    free(w);
}

int main(void) {
    const int widths[] = {768, 2048, 4096};
    const int layers[] = {10, 12, 60};
    puts("round\trows\twidth\tlayers\tcoefficients\tms");
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 3; ++i) {
            int k = (round + i) % 3;
            trial(1024, widths[k], layers[k], round);
        }
    }
    return 0;
}

/*
 * Serial Gaussian Elimination (Baseline)
 * 2413498 陈梓轩
 */
#include "gauss_common.h"

int main(int argc, char *argv[]) {
    int n = 1024;
    if (argc > 1) n = atoi(argv[1]);

    printf("=== Serial Gaussian Elimination ===\n");
    printf("Matrix size: %d x %d\n", n, n);

    float *A = (float*)aligned_alloc(32, n * n * sizeof(float));
    float *b = (float*)aligned_alloc(32, n * sizeof(float));
    if (!A || !b) { fprintf(stderr, "Memory allocation failed\n"); return 1; }

    generate_data(A, b, n);

    /* Warmup */
    {
        float *Aw = (float*)aligned_alloc(32, n * n * sizeof(float));
        float *bw = (float*)aligned_alloc(32, n * sizeof(float));
        memcpy(Aw, A, n * n * sizeof(float));
        memcpy(bw, b, n * sizeof(float));
        gauss_serial(Aw, bw, n);
        free(Aw); free(bw);
    }

    /* Timed run (best of 5) */
    double best_time = 1e9;
    float *best_b = (float*)aligned_alloc(32, n * sizeof(float));
    for (int run = 0; run < 5; run++) {
        float *Ar = (float*)aligned_alloc(32, n * n * sizeof(float));
        float *br = (float*)aligned_alloc(32, n * sizeof(float));
        memcpy(Ar, A, n * n * sizeof(float));
        memcpy(br, b, n * sizeof(float));

        double start = get_time_ms();
        gauss_serial(Ar, br, n);
        double elapsed = get_time_ms() - start;

        if (elapsed < best_time) {
            best_time = elapsed;
            memcpy(best_b, br, n * sizeof(float));
        }
        free(Ar); free(br);
    }

    double max_err = verify_result(best_b, n);
    printf("Elapsed time: %.3f ms\n", best_time);
    printf("Max error: %.6e %s\n", max_err, max_err < 0.01 ? "(PASS)" : "(FAIL)");

    free(A); free(b); free(best_b);
    return 0;
}

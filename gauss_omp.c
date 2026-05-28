/*
 * Gaussian Elimination with OpenMP — Complete implementation
 * 2413498 陈梓轩
 * Supports x86 (AVX) and ARM (NEON) with SIMD intrinsics integration
 */

#include "gauss_common.h"
#include <omp.h>

/* ========== Platform SIMD detection ========== */
#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #define HAS_AVX 1
  #define SIMD_WIDTH 8
#elif defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define HAS_NEON 1
  #define SIMD_WIDTH 4
#else
  #define SIMD_WIDTH 1
#endif

/* ========== OpenMP + SIMD Gaussian Elimination ========== */
void gauss_omp(float *A, float *b, int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k * n + k];
        float inv_pivot = 1.0f / pivot;

        /* --- Normalization with SIMD (single-thread, master row) --- */
#if HAS_AVX
        __m256 vinv = _mm256_set1_ps(inv_pivot);
        #pragma omp simd
        for (int j = k + 1; j < n; j++) {
            A[k * n + j] *= inv_pivot;
        }
        /* SIMD-enabled block */
        {
            int j;
            #pragma omp simd
            for (j = k + 1; j < n; j++)
                A[k * n + j] *= inv_pivot;
        }
#elif HAS_NEON
        {
            float32x4_t vinv = vdupq_n_f32(inv_pivot);
            int j;
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vrow = vld1q_f32(&A[k * n + j]);
                vrow = vmulq_f32(vrow, vinv);
                vst1q_f32(&A[k * n + j], vrow);
            }
            for (; j < n; j++) A[k * n + j] *= inv_pivot;
        }
#else
        for (int j = k + 1; j < n; j++) A[k * n + j] *= inv_pivot;
#endif
        A[k * n + k] = 1.0f;
        b[k] *= inv_pivot;

        /* --- Elimination (OpenMP parallel across rows, SIMD across columns) --- */
        #pragma omp parallel for schedule(static)
        for (int i = k + 1; i < n; i++) {
            float factor = A[i * n + k];

#if HAS_AVX
            __m256 vfactor = _mm256_set1_ps(factor);
            int j;
            for (j = k + 1; j <= n - 8; j += 8) {
                __m256 vrow_k = _mm256_loadu_ps(&A[k * n + j]);
                __m256 vrow_i = _mm256_loadu_ps(&A[i * n + j]);
                vrow_i = _mm256_sub_ps(vrow_i, _mm256_mul_ps(vfactor, vrow_k));
                _mm256_storeu_ps(&A[i * n + j], vrow_i);
            }
            #pragma omp simd
            for (; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
#elif HAS_NEON
            float32x4_t vfactor = vdupq_n_f32(factor);
            int j;
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vrow_k = vld1q_f32(&A[k * n + j]);
                float32x4_t vrow_i = vld1q_f32(&A[i * n + j]);
                vrow_i = vsubq_f32(vrow_i, vmulq_f32(vfactor, vrow_k));
                vst1q_f32(&A[i * n + j], vrow_i);
            }
            #pragma omp simd
            for (; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
#else
            #pragma omp simd
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
#endif
            A[i * n + k] = 0.0f;
            b[i] -= factor * b[k];
        }
    }

    /* --- Back substitution --- */
    for (int i = n - 1; i >= 0; i--) {
        float sum = 0.0f;
        #pragma omp simd reduction(+:sum)
        for (int j = i + 1; j < n; j++)
            sum += A[i * n + j] * b[j];
        b[i] -= sum;
    }
}

/* ========== Main entry ========== */
int main(int argc, char *argv[]) {
    int n = 1024;
    int num_threads = 4;

    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) num_threads = atoi(argv[2]);

    omp_set_num_threads(num_threads);

    printf("=== OpenMP Gaussian Elimination ===\n");
    printf("Matrix size: %d x %d, Threads: %d\n", n, n, num_threads);
#if HAS_AVX
    printf("SIMD: x86 AVX (256-bit, 8 floats/op)\n");
#elif HAS_NEON
    printf("SIMD: ARM NEON (128-bit, 4 floats/op)\n");
#else
    printf("SIMD: None (scalar only)\n");
#endif

    /* Allocate memory */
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
        gauss_omp(Aw, bw, n);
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
        gauss_omp(Ar, br, n);
        double elapsed = get_time_ms() - start;

        if (elapsed < best_time) {
            best_time = elapsed;
            memcpy(best_b, br, n * sizeof(float));
        }
        free(Ar); free(br);
    }

    /* Verify */
    double max_err = verify_result(best_b, n);
    printf("Elapsed time: %.3f ms\n", best_time);
    printf("Max error: %.6e %s\n", max_err, max_err < 0.01 ? "(PASS)" : "(FAIL)");

    /* Serial comparison */
    {
        float *As = (float*)aligned_alloc(32, n * n * sizeof(float));
        float *bs = (float*)aligned_alloc(32, n * sizeof(float));
        memcpy(As, A, n * n * sizeof(float));
        memcpy(bs, b, n * sizeof(float));
        double start = get_time_ms();
        gauss_serial(As, bs, n);
        double serial_time = get_time_ms() - start;
        if (serial_time > 0.001) {
            printf("Serial time: %.3f ms, Speedup: %.2fx\n",
                   serial_time, serial_time / best_time);
        }
        free(As); free(bs);
    }

    free(A); free(b); free(best_b);
    return 0;
}

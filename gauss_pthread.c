/*
 * Gaussian Elimination with Pthreads — Complete implementation
 * 2413498 陈梓轩
 * Supports x86 (AVX) and ARM (NEON) with SIMD intrinsics integration
 */

#include "gauss_common.h"
#include <pthread.h>
#include <sched.h>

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

/* ========== Thread argument structure ========== */
typedef struct {
    int tid;         /* thread id */
    int num_threads;
    float *A;
    float *b;
    int n;
    int k;           /* current pivot row */
    pthread_barrier_t *barrier;
} thread_arg_t;

/* ========== Pthread + SIMD Gaussian Elimination ========== */
static void* gauss_pthread_worker(void *arg) {
    thread_arg_t *targ = (thread_arg_t*)arg;
    float *A = targ->A;
    float *b = targ->b;
    int n = targ->n;
    int num_threads = targ->num_threads;
    int tid = targ->tid;

    for (int k = 0; k < n; k++) {
        /* --- Phase 1: Normalization (single-threaded master row) --- */
        if (tid == 0) {
            float pivot = A[k * n + k];
            float inv_pivot = 1.0f / pivot;

#if HAS_AVX
            __m256 vinv = _mm256_set1_ps(inv_pivot);
            int j;
            for (j = k + 1; j <= n - 8; j += 8) {
                __m256 vrow = _mm256_loadu_ps(&A[k * n + j]);
                vrow = _mm256_mul_ps(vrow, vinv);
                _mm256_storeu_ps(&A[k * n + j], vrow);
            }
            for (; j < n; j++) A[k * n + j] *= inv_pivot;
#elif HAS_NEON
            float32x4_t vinv = vdupq_n_f32(inv_pivot);
            int j;
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vrow = vld1q_f32(&A[k * n + j]);
                vrow = vmulq_f32(vrow, vinv);
                vst1q_f32(&A[k * n + j], vrow);
            }
            for (; j < n; j++) A[k * n + j] *= inv_pivot;
#else
            for (int j = k + 1; j < n; j++) A[k * n + j] *= inv_pivot;
#endif
            A[k * n + k] = 1.0f;
            b[k] *= inv_pivot;
        }

        /* Barrier: normalization complete before elimination */
        pthread_barrier_wait(targ->barrier);

        /* --- Phase 2: Elimination (parallelized across rows) --- */
        int rows_per_thread = (n - k - 1 + num_threads - 1) / num_threads;
        int start_row = k + 1 + tid * rows_per_thread;
        int end_row = (start_row + rows_per_thread < n) ? (start_row + rows_per_thread) : n;
        if (start_row >= n) { start_row = end_row = n; }

        for (int i = start_row; i < end_row; i++) {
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
            for (; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
#else
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
#endif
            A[i * n + k] = 0.0f;
            b[i] -= factor * b[k];
        }

        /* Barrier: elimination complete before next pivot */
        pthread_barrier_wait(targ->barrier);
    }

    /* --- Phase 3: Back substitution (parallelized) --- */
    for (int i = n - 1; i >= 0; i--) {
        if (tid == 0) {
            for (int j = i + 1; j < n; j++)
                b[i] -= A[i * n + j] * b[j];
        }
        pthread_barrier_wait(targ->barrier);
    }

    return NULL;
}

/* ========== Main entry ========== */
int main(int argc, char *argv[]) {
    int n = 1024;
    int num_threads = 4;

    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) num_threads = atoi(argv[2]);

    printf("=== Pthread Gaussian Elimination ===\n");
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

    /* Set up threads */
    pthread_t *threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, num_threads);
    thread_arg_t *targs = (thread_arg_t*)malloc(num_threads * sizeof(thread_arg_t));

    /* Warmup run */
    float *Aw = (float*)aligned_alloc(32, n * n * sizeof(float));
    float *bw = (float*)aligned_alloc(32, n * sizeof(float));
    memcpy(Aw, A, n * n * sizeof(float));
    memcpy(bw, b, n * sizeof(float));
    for (int t = 0; t < num_threads; t++) {
        targs[t] = (thread_arg_t){t, num_threads, Aw, bw, n, 0, &barrier};
        pthread_create(&threads[t], NULL, gauss_pthread_worker, &targs[t]);
    }
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    free(Aw); free(bw);

    /* Timed run */
    double best_time = 1e9;
    float *best_b = (float*)aligned_alloc(32, n * sizeof(float));
    for (int run = 0; run < 5; run++) {
        float *Ar = (float*)aligned_alloc(32, n * n * sizeof(float));
        float *br = (float*)aligned_alloc(32, n * sizeof(float));
        memcpy(Ar, A, n * n * sizeof(float));
        memcpy(br, b, n * sizeof(float));

        double start = get_time_ms();
        for (int t = 0; t < num_threads; t++) {
            targs[t] = (thread_arg_t){t, num_threads, Ar, br, n, 0, &barrier};
            pthread_create(&threads[t], NULL, gauss_pthread_worker, &targs[t]);
        }
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
        double elapsed = get_time_ms() - start;

        if (elapsed < best_time) {
            best_time = elapsed;
            memcpy(best_b, br, n * sizeof(float));
        }
        free(Ar);
        free(br);
    }

    /* Verify */
    double max_err = verify_result(best_b, n);
    printf("Elapsed time: %.3f ms\n", best_time);
    printf("Max error: %.6e %s\n", max_err, max_err < 0.01 ? "(PASS)" : "(FAIL)");

    /* Speedup vs serial */
    generate_data(A, b, n);
    double start = get_time_ms();
    gauss_serial(A, b, n);
    double serial_time = get_time_ms() - start;
    if (serial_time > 0.001) {
        printf("Serial time: %.3f ms, Speedup: %.2fx\n",
               serial_time, serial_time / best_time);
    }

    /* Cleanup */
    pthread_barrier_destroy(&barrier);
    free(threads);
    free(targs);
    free(A); free(b); free(best_b);
    return 0;
}

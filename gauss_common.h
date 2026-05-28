#ifndef GAUSS_COMMON_H
#define GAUSS_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

static inline double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* Generate n*n random float matrix and n*1 vector, seed fixed for reproducibility */
static inline void generate_data(float *A, float *b, int n) {
    srand(42);
    for (int i = 0; i < n; i++) {
        float row_sum = 0.0f;
        for (int j = 0; j < n; j++) {
            A[i * n + j] = (float)(rand() % 1000) / 100.0f;
            row_sum += A[i * n + j];
        }
        b[i] = row_sum; /* guarantee solution x = [1,1,...,1] */
    }
}

/* Serial Gaussian Elimination (baseline) */
void gauss_serial(float *A, float *b, int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k * n + k];
        /* Normalization */
        for (int j = k + 1; j < n; j++)
            A[k * n + j] /= pivot;
        A[k * n + k] = 1.0f;
        b[k] /= pivot;
        /* Elimination */
        for (int i = k + 1; i < n; i++) {
            float factor = A[i * n + k];
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
            A[i * n + k] = 0.0f;
            b[i] -= factor * b[k];
        }
    }
    /* Back substitution */
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            b[i] -= A[i * n + j] * b[j];
    }
}

/* Verify result: compare with known solution [1,1,...,1] */
static inline double verify_result(float *b, int n) {
    double max_err = 0.0;
    for (int i = 0; i < n; i++) {
        double err = fabs(b[i] - 1.0);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

#endif

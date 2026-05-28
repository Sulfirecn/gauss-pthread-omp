/*
 * 高斯消去 — 并行实现 (Pthread + OpenMP)
 * 适配 OpenEuler 服务器 (ARM aarch64, NEON)
 * 2413498 陈梓轩
 */

#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <pthread.h>
#include <omp.h>
#include <arm_neon.h>

using namespace std;
using namespace std::chrono;

/* ========== 串行高斯消去（基线） ========== */
void gauss_serial(vector<vector<float>> &A, vector<float> &b, int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k][k];
        float inv = 1.0f / pivot;

        /* 归一化 */
        for (int j = k + 1; j < n; j++)
            A[k][j] *= inv;
        A[k][k] = 1.0f;
        b[k] *= inv;

        /* 消去 */
        for (int i = k + 1; i < n; i++) {
            float factor = A[i][k];
            for (int j = k + 1; j < n; j++)
                A[i][j] -= factor * A[k][j];
            A[i][k] = 0.0f;
            b[i] -= factor * b[k];
        }
    }
}

/* ========== Pthread + NEON 并行高斯消去 ========== */
struct ThreadArg {
    int tid, num_threads, n;
    vector<vector<float>> *A;
    vector<float> *b;
    pthread_barrier_t *barrier;
};

static void* pthread_worker(void *arg) {
    ThreadArg *ta = (ThreadArg*)arg;
    auto &A = *(ta->A);
    auto &b = *(ta->b);
    int n = ta->n, tid = ta->tid, nt = ta->num_threads;

    for (int k = 0; k < n; k++) {
        /* Phase 1: 归一化（仅主线程） */
        if (tid == 0) {
            float inv = 1.0f / A[k][k];
            /* NEON 向量化 */
            float32x4_t vinv = vdupq_n_f32(inv);
            int j;
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vrow = vld1q_f32(&A[k][j]);
                vrow = vmulq_f32(vrow, vinv);
                vst1q_f32(&A[k][j], vrow);
            }
            for (; j < n; j++) A[k][j] *= inv;
            A[k][k] = 1.0f;
            b[k] *= inv;
        }
        pthread_barrier_wait(ta->barrier);

        /* Phase 2: 消去（按行并行） */
        int rows_per = (n - k - 1 + nt - 1) / nt;
        int start = k + 1 + tid * rows_per;
        int end = min(start + rows_per, n);

        for (int i = start; i < end; i++) {
            float factor = A[i][k];
            float32x4_t vf = vdupq_n_f32(factor);
            int j;
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vk = vld1q_f32(&A[k][j]);
                float32x4_t vi = vld1q_f32(&A[i][j]);
                vi = vsubq_f32(vi, vmulq_f32(vf, vk));
                vst1q_f32(&A[i][j], vi);
            }
            for (; j < n; j++)
                A[i][j] -= factor * A[k][j];
            A[i][k] = 0.0f;
            b[i] -= factor * b[k];
        }
        pthread_barrier_wait(ta->barrier);
    }
    return NULL;
}

/* ========== OpenMP + NEON 并行高斯消去 ========== */
void gauss_openmp(vector<vector<float>> &A, vector<float> &b, int n, int nt) {
    #pragma omp parallel num_threads(nt)
    {
        for (int k = 0; k < n; k++) {
            /* 归一化 */
            #pragma omp single
            {
                float inv = 1.0f / A[k][k];
                float32x4_t vinv = vdupq_n_f32(inv);
                int j;
                for (j = k + 1; j <= n - 4; j += 4) {
                    float32x4_t vrow = vld1q_f32(&A[k][j]);
                    vrow = vmulq_f32(vrow, vinv);
                    vst1q_f32(&A[k][j], vrow);
                }
                for (; j < n; j++) A[k][j] *= inv;
                A[k][k] = 1.0f;
                b[k] *= inv;
            }

            int remaining = n - k - 1;
            if (remaining > nt * 4) {
                /* 行数足够多，并行化 */
                #pragma omp for schedule(dynamic, 16)
                for (int i = k + 1; i < n; i++) {
                    float factor = A[i][k];
                    float32x4_t vf = vdupq_n_f32(factor);
                    int jj;
                    for (jj = k + 1; jj <= n - 4; jj += 4) {
                        float32x4_t vk = vld1q_f32(&A[k][jj]);
                        float32x4_t vi = vld1q_f32(&A[i][jj]);
                        vi = vsubq_f32(vi, vmulq_f32(vf, vk));
                        vst1q_f32(&A[i][jj], vi);
                    }
                    for (; jj < n; jj++)
                        A[i][jj] -= factor * A[k][jj];
                    A[i][k] = 0.0f;
                    b[i] -= factor * b[k];
                }
            } else {
                /* 剩余行太少，串行执行更高效 */
                #pragma omp single
                {
                    for (int i = k + 1; i < n; i++) {
                        float factor = A[i][k];
                        float32x4_t vf = vdupq_n_f32(factor);
                        int jj;
                        for (jj = k + 1; jj <= n - 4; jj += 4) {
                            float32x4_t vk = vld1q_f32(&A[k][jj]);
                            float32x4_t vi = vld1q_f32(&A[i][jj]);
                            vi = vsubq_f32(vi, vmulq_f32(vf, vk));
                            vst1q_f32(&A[i][jj], vi);
                        }
                        for (; jj < n; jj++)
                            A[i][jj] -= factor * A[k][jj];
                        A[i][k] = 0.0f;
                        b[i] -= factor * b[k];
                    }
                }
            }
        }
    }
}

/* ========== 验证结果 ========== */
double verify(vector<vector<float>> &A, vector<float> &b, vector<float> &x, int n) {
    double max_res = 0.0;
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++)
            sum += (double)A[i][j] * x[j];
        double r = fabs(sum - b[i]);
        if (r > max_res) max_res = r;
    }
    return max_res;
}

/* ========== 回代求解 ========== */
void back_sub(vector<vector<float>> &A, vector<float> &b, vector<float> &x, int n) {
    for (int i = n - 1; i >= 0; i--) {
        x[i] = b[i];
        for (int j = i + 1; j < n; j++)
            x[i] -= A[i][j] * x[j];
    }
}

int main(int argc, char *argv[])
{
    auto Start = high_resolution_clock::now();

    /* 读取参数 */
    int n = (argc > 1) ? atoi(argv[1]) : 512;
    int num_threads = (argc > 2) ? atoi(argv[2]) : 8;
    int mode = (argc > 3) ? atoi(argv[3]) : 0;
    /* mode: 0=串行, 1=Pthread, 2=OpenMP */

    omp_set_num_threads(num_threads);

    /* 生成测试数据：A 随机，b = sum(A行)，解为 x=[1,1,...1] */
    srand(42);
    vector<vector<float>> A(n, vector<float>(n, 0.0f));
    vector<float> b(n, 0.0f);
    vector<float> orig_b(n, 0.0f);
    vector<float> x(n, 0.0f);

    vector<vector<float>> orig_A(n, vector<float>(n, 0.0f));
    for (int i = 0; i < n; i++) {
        float row_sum = 0.0f;
        for (int j = 0; j < n; j++) {
            float val = (float)(rand() % 1000) / 100.0f;
            A[i][j] = val;
            orig_A[i][j] = val;
            row_sum += val;
        }
        b[i] = row_sum;
        orig_b[i] = row_sum;
    }

    if (mode == 1) {
        /* Pthread 版本 */
        pthread_t threads[16];
        pthread_barrier_t barrier;
        ThreadArg targs[16];

        pthread_barrier_init(&barrier, NULL, num_threads);
        for (int t = 0; t < num_threads; t++) {
            targs[t] = {t, num_threads, n, &A, &b, &barrier};
            pthread_create(&threads[t], NULL, pthread_worker, &targs[t]);
        }
        for (int t = 0; t < num_threads; t++)
            pthread_join(threads[t], NULL);
        pthread_barrier_destroy(&barrier);
    }
    else if (mode == 2) {
        /* OpenMP 版本 */
        gauss_openmp(A, b, n, num_threads);
    }
    else {
        /* 串行版本 */
        gauss_serial(A, b, n);
    }

    back_sub(A, b, x, n);

    auto End = high_resolution_clock::now();
    duration<double, milli> elapsed = End - Start;

    /* 输出结果 */
    cout << "========================================" << endl;
    cout << "  高斯消去 (Gaussian Elimination)" << endl;
    cout << "  2413498 陈梓轩" << endl;
    cout << "========================================" << endl;
    cout << "Matrix size : " << n << " x " << n << endl;
    cout << "Threads     : " << num_threads << endl;
    cout << "Mode        : "
         << (mode == 0 ? "Serial" : (mode == 1 ? "Pthread" : "OpenMP"))
         << endl;
    #ifdef __aarch64__
    cout << "Platform    : ARM aarch64 (NEON enabled)" << endl;
    #else
    cout << "Platform    : x86_64 (AVX enabled)" << endl;
    #endif

    double err = verify(orig_A, orig_b, x, n);
    double rel_err = err / (n * 10.0);  /* 相对误差 */
    cout << "Max residual: " << scientific << err
         << "  (relative: " << rel_err << ")" << endl;
    cout << "Status      : " << (rel_err < 1e-4 ? "PASS" : "FAIL") << endl;
    cout << "Elapsed time: " << fixed << setprecision(3)
         << elapsed.count() << " ms" << endl;

    return 0;
}

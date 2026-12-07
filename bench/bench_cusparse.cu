/*
 * bench_cusparse.cu — Semana 12: nuestro kernel K·U contra cuSPARSE, y el
 * costo de las transferencias CPU <-> GPU.
 *
 * El cronograma pide para S12 "contraste con cuSPARSE como referencia" y
 * "medir transferencias host-device". Para cada edificio se mide:
 *
 *   propio             kernel_KU (copia exacta del de src/cuda/gpu_sim.cu):
 *                      1 hilo por (nodo, sismo)
 *   cusparse_*         cusparseSpMM con K en CSR y U densa por filas (cada
 *                      algoritmo de cuSPARSE que acepte ese formato)
 *   subir_U, bajar_KU  copiar U a la GPU y K·U de vuelta (lo que costaría
 *                      CADA PASO si los datos no se quedaran en la GPU)
 *
 * Verificación: el propio tiene que ser IDÉNTICO bit a bit a spmm_csr (CPU);
 * cuSPARSE suma en otro orden (y puede usar FMA), así que se reporta su
 * diferencia relativa máxima, que debe estar dentro de ε (1e-9).
 *
 * Uso: build\bench_cusparse.exe [--sismos 32] [--reps 5] [--csv archivo]
 * CSV: fecha,host,gpu,pisos,vanos,n,nnz,sismos,metodo,rep,t_ms,gflops,dif_rel_max,ok
 */
#include <cuda_runtime.h>
#include <cusparse.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern "C" {
#include "building.h"
#include "generators.h"
#include "seq.h"
}

#define HILOS 256
#define LANZAMIENTOS 50   /* productos por medición (el tiempo de uno es el promedio) */

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA: %s en %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

/* Copia EXACTA de kernel_KU (src/cuda/gpu_sim.cu) */
__global__ void kernel_KU(int n, int k, const int *__restrict__ rp, const int *__restrict__ ci,
                          const double *__restrict__ val, const double *__restrict__ U,
                          double *__restrict__ KU) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n * (size_t)k) return;
    int i = (int)(idx / (size_t)k), s = (int)(idx - (size_t)i * (size_t)k);
    double c = 0.0;
    for (int t = rp[i]; t < rp[i + 1]; t++) c += val[t] * U[(size_t)ci[t] * k + s];
    KU[idx] = c;
}

static const char *g_csv = NULL;
static char g_host[256] = "PC", g_gpu[256] = "";

static void fila(const Building *b, int k, const char *metodo, int rep, double ms, double dif, int ok) {
    const double gf = ms > 0 ? 2.0 * b->K->nnz * (double)k / (ms * 1e-3) * 1e-9 : 0.0;
    char fecha[32];
    time_t ahora = time(NULL);
    strftime(fecha, sizeof fecha, "%Y-%m-%d %H:%M:%S", localtime(&ahora));
    FILE *f = NULL;
    if (g_csv) {
        FILE *r = fopen(g_csv, "r");
        int nuevo = r == NULL;
        if (r) fclose(r);
        f = fopen(g_csv, "a");
        if (f && nuevo) fprintf(f, "fecha,host,gpu,pisos,vanos,n,nnz,sismos,metodo,rep,t_ms,gflops,dif_rel_max,ok\n");
    }
    FILE *d = f ? f : stdout;
    fprintf(d, "%s,%s,%s,%d,%d,%d,%d,%d,%s,%d,%.5f,%.3f,%.3e,%d\n", fecha, g_host, g_gpu, b->pisos, b->vanos, b->n,
            b->K->nnz, k, metodo, rep, ms, gf, dif, ok);
    if (f) fclose(f);
}

static double dif_rel(const double *ref, const double *x, size_t m) {
    double peor = 0.0;
    for (size_t t = 0; t < m; t++) {
        double d = fabs(x[t] - ref[t]) / (1.0 + fabs(ref[t]));   /* el criterio de verify.h */
        if (d > peor) peor = d;
    }
    return peor;
}

static double mediana(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { double t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    int k = 32, reps = 5;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sismos") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) g_csv = argv[++i];
        else { fprintf(stderr, "Uso: bench_cusparse [--sismos 32] [--reps 5] [--csv archivo]\n"); return 1; }
    }
    if (k < 1 || reps < 1 || reps > 64) return 1;
    const char *cn = getenv("COMPUTERNAME");
    if (cn) snprintf(g_host, sizeof g_host, "%s", cn);
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    snprintf(g_gpu, sizeof g_gpu, "%s", pr.name);
    for (char *c = g_gpu; *c; c++) if (*c == ',') *c = ' ';
    printf("K*U en la GPU: kernel propio vs cuSPARSE | %s | %d sismos | mediana de %d (cada una = %d productos)\n",
           g_gpu, k, reps, LANZAMIENTOS);

    cusparseHandle_t h;
    if (cusparseCreate(&h) != CUSPARSE_STATUS_SUCCESS) { fprintf(stderr, "No se pudo iniciar cuSPARSE\n"); return 1; }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    const int edificios[][2] = {{20, 50}, {50, 200}, {100, 400}, {200, 800}};
    int todo_ok = 1;
    for (int z = 0; z < 4; z++) {
        Building *b = building_create(edificios[z][0], edificios[z][1], 2.0e4, 3.5e7, 1.0e8, 3.0);
        const int n = b->n, nnz = b->K->nnz;
        const size_t m = (size_t)n * k;
        Matrix *U = gen_random(n, k, 77 + n), *ref = mat_alloc(n, k);
        spmm_csr(b->K, U, ref);
        double *hx = (double *)malloc(m * sizeof(double));

        int *drp, *dci;
        double *dval, *dU, *dKU;
        CK(cudaMalloc(&drp, (n + 1) * sizeof(int)));
        CK(cudaMalloc(&dci, nnz * sizeof(int)));
        CK(cudaMalloc(&dval, nnz * sizeof(double)));
        CK(cudaMalloc(&dU, m * sizeof(double)));
        CK(cudaMalloc(&dKU, m * sizeof(double)));
        CK(cudaMemcpy(drp, b->K->row_ptr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dci, b->K->col_idx, nnz * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dval, b->K->val, nnz * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dU, U->data, m * sizeof(double), cudaMemcpyHostToDevice));
        printf("\nEdificio %d x %d: n = %d, nnz = %d, U de %d x %d (%.1f MB)\n", b->pisos, b->vanos, n, nnz, n, k,
               m * 8.0 / 1e6);

        double t[64];
        /* ---- kernel propio ---- */
        const unsigned bl = (unsigned)((m + HILOS - 1) / HILOS);
        kernel_KU<<<bl, HILOS>>>(n, k, drp, dci, dval, dU, dKU);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hx, dKU, m * sizeof(double), cudaMemcpyDeviceToHost));
        int exacto = !memcmp(hx, ref->data, m * sizeof(double));
        todo_ok &= exacto;
        for (int r = 0; r < reps; r++) {
            CK(cudaEventRecord(e0));
            for (int l = 0; l < LANZAMIENTOS; l++) kernel_KU<<<bl, HILOS>>>(n, k, drp, dci, dval, dU, dKU);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[r] = ms / LANZAMIENTOS;
            fila(b, k, "propio", r + 1, t[r], 0.0, exacto);
        }
        double t_propio = mediana(t, reps);
        printf("  %-22s %9.4f ms  %7.2f GFLOP/s  %s\n", "propio (1 hilo/elem.)", t_propio,
               2.0 * nnz * k / (t_propio * 1e-3) * 1e-9, exacto ? "identico a la CPU" : "DISTINTO a la CPU");

        /* ---- cuSPARSE: cada algoritmo que acepte U por filas ---- */
        cusparseSpMatDescr_t A;
        cusparseDnMatDescr_t B, C;
        cusparseCreateCsr(&A, n, n, nnz, drp, dci, dval, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                          CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
        cusparseCreateDnMat(&B, n, k, k, dU, CUDA_R_64F, CUSPARSE_ORDER_ROW);
        cusparseCreateDnMat(&C, n, k, k, dKU, CUDA_R_64F, CUSPARSE_ORDER_ROW);
        const struct { const char *nombre; cusparseSpMMAlg_t alg; } algs[] = {
            {"cusparse_default", CUSPARSE_SPMM_ALG_DEFAULT},
            {"cusparse_csr_alg1", CUSPARSE_SPMM_CSR_ALG1},
            {"cusparse_csr_alg2", CUSPARSE_SPMM_CSR_ALG2},
            {"cusparse_csr_alg3", CUSPARSE_SPMM_CSR_ALG3},
        };
        const double uno = 1.0, cero = 0.0;
        for (int a = 0; a < 4; a++) {
            size_t tam = 0;
            void *buf = NULL;
            if (cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &uno, A,
                                        B, &cero, C, CUDA_R_64F, algs[a].alg, &tam) != CUSPARSE_STATUS_SUCCESS) {
                printf("  %-22s no acepta este formato (se salta)\n", algs[a].nombre);
                continue;
            }
            if (tam) CK(cudaMalloc(&buf, tam));
            CK(cudaMemset(dKU, 0, m * sizeof(double)));
            cusparseStatus_t s = cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                              &uno, A, B, &cero, C, CUDA_R_64F, algs[a].alg, buf);
            CK(cudaDeviceSynchronize());
            if (s != CUSPARSE_STATUS_SUCCESS) {
                printf("  %-22s fallo (%s): se salta\n", algs[a].nombre, cusparseGetErrorString(s));
                if (buf) cudaFree(buf);
                continue;
            }
            CK(cudaMemcpy(hx, dKU, m * sizeof(double), cudaMemcpyDeviceToHost));
            double dif = dif_rel(ref->data, hx, m);
            int ok = dif <= 1e-9;
            todo_ok &= ok;
            for (int r = 0; r < reps; r++) {
                CK(cudaEventRecord(e0));
                for (int l = 0; l < LANZAMIENTOS; l++)
                    cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &uno, A, B,
                                 &cero, C, CUDA_R_64F, algs[a].alg, buf);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                t[r] = ms / LANZAMIENTOS;
                fila(b, k, algs[a].nombre, r + 1, t[r], dif, ok);
            }
            double med = mediana(t, reps);
            printf("  %-22s %9.4f ms  %7.2f GFLOP/s  dif. rel. max %.1e  (propio / cuSPARSE = %.2f)\n",
                   algs[a].nombre, med, 2.0 * nnz * k / (med * 1e-3) * 1e-9, dif, t_propio / med);
            if (buf) cudaFree(buf);
        }
        cusparseDestroySpMat(A);
        cusparseDestroyDnMat(B);
        cusparseDestroyDnMat(C);

        /* ---- transferencias: lo que costaría CADA PASO sin dejar los datos en la GPU ---- */
        for (int dir = 0; dir < 2; dir++) {
            for (int r = 0; r < reps; r++) {
                CK(cudaEventRecord(e0));
                for (int l = 0; l < 10; l++) {
                    if (dir == 0) CK(cudaMemcpy(dU, U->data, m * sizeof(double), cudaMemcpyHostToDevice));
                    else CK(cudaMemcpy(hx, dKU, m * sizeof(double), cudaMemcpyDeviceToHost));
                }
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                t[r] = ms / 10;
                fila(b, k, dir == 0 ? "subir_U" : "bajar_KU", r + 1, t[r], 0.0, 1);
            }
            double med = mediana(t, reps);
            printf("  %-22s %9.4f ms  %7.2f GB/s   (= %.1f veces el producto K*U)\n",
                   dir == 0 ? "copiar U CPU->GPU" : "copiar K*U GPU->CPU", med, m * 8.0 / (med * 1e-3) / 1e9,
                   med / t_propio);
        }
        cudaFree(drp); cudaFree(dci); cudaFree(dval); cudaFree(dU); cudaFree(dKU);
        free(hx);
        mat_free(U); mat_free(ref);
        building_free(b);
    }
    cusparseDestroy(h);
    printf("\n%s\n", todo_ok ? "Verificacion OK: propio identico a la CPU y cuSPARSE dentro de eps"
                             : "OJO: alguna verificacion fallo");
    return todo_ok ? 0 : 1;
}

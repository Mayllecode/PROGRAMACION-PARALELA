/*
 * gpu_sim.cu — El simulador sísmico en la GPU (semanas 12-13).
 *
 * Es sim_run (src/sim.c) con cada bucle "para cada nodo i, para cada sismo s"
 * convertido en un kernel donde CADA HILO HACE UN (i, s). Ver par_cuda.h.
 *
 * Organización de la memoria: U es n x k por filas (como Matrix), así que el
 * elemento (i, s) está en U[i*k + s] y el hilo número idx = i*k + s. Hilos
 * vecinos (mismo i, s seguidos) leen posiciones seguidas de memoria: la GPU
 * junta esas lecturas en una sola transacción ("acceso coalescente").
 *
 * Compilar SIEMPRE con -fmad=false (ver compilar_cuda.bat): sin eso nvcc
 * usa FMA y el resultado deja de ser idéntico al secuencial en el último bit.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAR_CUDA_SOLO_GPU
#include "par_cuda.h"

#define HILOS_POR_BLOQUE 256

struct GpuSim {
    int dev, n, nnz, k, nsteps, paso, rec;
    double dt, alpha;
    /* en la GPU: */
    int *rp, *ci, *below;
    double *val, *mass, *ag;
    double *Up, *U, *Un, *KU;   /* U(n-1), U(n), U(n+1), K·U(n) */
    double *pu, *pd;            /* picos: |u| y deriva */
    double *hist;               /* (nsteps + 1) x k, o NULL */
};

static char g_err[512] = "";

extern "C" PAR_CUDA_API const char *gpu_error(void) { return g_err; }

/* Devuelve 1 (y guarda el mensaje) si e es un error */
static int fallo(cudaError_t e, const char *donde) {
    if (e == cudaSuccess) return 0;
    snprintf(g_err, sizeof g_err, "%s: %s", donde, cudaGetErrorString(e));
    return 1;
}

/* ------------------------------------------------------------------------
 * Los kernels. Cada hilo: idx = i*k + s  ->  nodo i, sismo s.
 * ------------------------------------------------------------------------ */

__device__ __forceinline__ bool mi_elemento(int n, int k, size_t *idx, int *i, int *s) {
    *idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (*idx >= (size_t)n * (size_t)k) return false;   /* hilos sobrantes del último bloque */
    *i = (int)(*idx / (size_t)k);
    *s = (int)(*idx - (size_t)(*i) * (size_t)k);
    return true;
}

/* K·U con K en CSR: el hilo (i, s) recorre la fila i de K (5 no nulos en
 * este edificio) y acumula K[i][j]·U[j][s], en el mismo orden que spmm_csr. */
__global__ void kernel_KU(int n, int k, const int *__restrict__ rp, const int *__restrict__ ci,
                          const double *__restrict__ val, const double *__restrict__ U,
                          double *__restrict__ KU) {
    size_t idx; int i, s;
    if (!mi_elemento(n, k, &idx, &i, &s)) return;
    double c = 0.0;
    for (int t = rp[i]; t < rp[i + 1]; t++) c += val[t] * U[(size_t)ci[t] * k + s];
    KU[idx] = c;
}

/* U(n+1) = [ (2/Δt²)·U(n) − c2·U(n−1) − a_g(n) − K·U(n)/m ] / c1  (como sim_run) */
__global__ void kernel_mover(int n, int k, int step, double inv_dt2, double c1, double c2,
                             const double *__restrict__ mass, const double *__restrict__ ag,
                             const double *__restrict__ U, const double *__restrict__ Up,
                             const double *__restrict__ KU, double *__restrict__ Un,
                             int rec, double *__restrict__ hist) {
    size_t idx; int i, s;
    if (!mi_elemento(n, k, &idx, &i, &s)) return;
    const double inv_m = 1.0 / mass[i];
    double g = ag ? ag[(size_t)step * k + s] : 0.0;
    double rhs = 2.0 * inv_dt2 * U[idx] - c2 * Up[idx] - g - KU[idx] * inv_m;
    double un = rhs / c1;
    Un[idx] = un;
    if (i == rec) hist[(size_t)(step + 1) * k + s] = un;
}

/* Picos de U: máximo |u| y máxima deriva |u_i − u_abajo(i)|. Cada hilo
 * escribe solo SU (i, s): no hay carreras. Lee el nodo de abajo, que ya
 * está completo porque kernel_mover terminó antes (fin de kernel = barrera). */
__global__ void kernel_picos(int n, int k, const int *__restrict__ below,
                             const double *__restrict__ U, double *__restrict__ pu,
                             double *__restrict__ pd) {
    size_t idx; int i, s;
    if (!mi_elemento(n, k, &idx, &i, &s)) return;
    double u = U[idx];
    if (fabs(u) > pu[idx]) pu[idx] = fabs(u);
    if (below) {
        double d = below[i] >= 0 ? u - U[(size_t)below[i] * k + s] : u;
        if (fabs(d) > pd[idx]) pd[idx] = fabs(d);
    }
}

/* Arranque: U(-1) = U(0) − Δt·V(0) + Δt²/2·A(0) (como sim_run) */
__global__ void kernel_arranque(int n, int k, double dt, double a, const double *__restrict__ mass,
                                const double *__restrict__ ag, const double *__restrict__ U,
                                const double *__restrict__ KU, const double *__restrict__ V0,
                                double *__restrict__ Up) {
    size_t idx; int i, s;
    if (!mi_elemento(n, k, &idx, &i, &s)) return;
    double v = V0 ? V0[idx] : 0.0;
    double g = ag ? ag[s] : 0.0;
    double acc = -g - KU[idx] / mass[i] - a * v;
    Up[idx] = U[idx] - dt * v + 0.5 * dt * dt * acc;
}

/* ------------------------------------------------------------------------
 * La API (la usan sim_cuda.cu, el programa MPI y el VISUAL por la DLL)
 * ------------------------------------------------------------------------ */

static unsigned int bloques(const GpuSim *g) {
    size_t total = (size_t)g->n * (size_t)g->k;
    return (unsigned int)((total + HILOS_POR_BLOQUE - 1) / HILOS_POR_BLOQUE);
}

static void lanzar_KU(GpuSim *g) {
    kernel_KU<<<bloques(g), HILOS_POR_BLOQUE>>>(g->n, g->k, g->rp, g->ci, g->val, g->U, g->KU);
}

static int nucleos_por_sm(int major, int minor) {
    switch (major) {
        case 3: return 192;
        case 5: return 128;
        case 6: return minor == 0 ? 64 : 128;
        case 7: return 64;                      /* Volta y Turing (GTX 16xx, RTX 20xx) */
        case 8: return minor == 0 ? 64 : 128;   /* A100 / RTX 30xx y 40xx */
        default: return 128;
    }
}

extern "C" PAR_CUDA_API int gpu_contar(void) {
    int c = 0;
    if (fallo(cudaGetDeviceCount(&c), "cudaGetDeviceCount")) return 0;
    return c;
}

extern "C" PAR_CUDA_API int gpu_info(int dispositivo, GpuInfo *info) {
    cudaDeviceProp p;
    memset(info, 0, sizeof *info);
    if (fallo(cudaGetDeviceProperties(&p, dispositivo), "cudaGetDeviceProperties")) return -1;
    snprintf(info->nombre, sizeof info->nombre, "%s", p.name);
    info->sm = p.multiProcessorCount;
    info->cc_major = p.major;
    info->cc_minor = p.minor;
    info->nucleos = p.multiProcessorCount * nucleos_por_sm(p.major, p.minor);
    info->memoria_gb = (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    return 0;
}

extern "C" PAR_CUDA_API int gpu_hilos_por_bloque(void) { return HILOS_POR_BLOQUE; }

extern "C" PAR_CUDA_API int gpu_paso(const GpuSim *g) { return g ? g->paso : 0; }

extern "C" PAR_CUDA_API void gpu_liberar(GpuSim *g) {
    if (!g) return;
    cudaSetDevice(g->dev);
    void *ps[] = {g->rp, g->ci, g->below, g->val, g->mass, g->ag, g->Up, g->U, g->Un, g->KU,
                  g->pu, g->pd, g->hist};
    for (size_t t = 0; t < sizeof ps / sizeof ps[0]; t++)
        if (ps[t]) cudaFree(ps[t]);
    free(g);
}

/* cudaMalloc + cudaMemcpy de la CPU a la GPU (src puede ser NULL: solo reserva) */
static int subir(void **dst, const void *src, size_t bytes, const char *nombre) {
    char donde[96];
    snprintf(donde, sizeof donde, "cudaMalloc(%s, %.1f MB)", nombre, bytes / 1048576.0);
    if (fallo(cudaMalloc(dst, bytes ? bytes : 1), donde)) return 1;
    if (src && bytes) {
        snprintf(donde, sizeof donde, "cudaMemcpy(%s)", nombre);
        if (fallo(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice), donde)) return 1;
    }
    return 0;
}

extern "C" PAR_CUDA_API GpuSim *gpu_crear(const GpuSimDatos *d, int dispositivo) {
    if (d->n < 1 || d->k < 1 || d->nsteps < 1 || d->dt <= 0.0 || d->record_node >= d->n) {
        snprintf(g_err, sizeof g_err, "gpu_crear: datos no validos");
        return NULL;
    }
    if (fallo(cudaSetDevice(dispositivo), "cudaSetDevice")) return NULL;
    GpuSim *g = (GpuSim *)calloc(1, sizeof *g);
    g->dev = dispositivo;
    g->n = d->n; g->nnz = d->nnz; g->k = d->k; g->nsteps = d->nsteps;
    g->dt = d->dt; g->alpha = d->alpha; g->rec = d->record_node;
    const size_t n = (size_t)d->n, nk = n * (size_t)d->k, D = sizeof(double);
    int err = 0;
    err |= subir((void **)&g->rp, d->row_ptr, (n + 1) * sizeof(int), "row_ptr");
    err = err || subir((void **)&g->ci, d->col_idx, (size_t)d->nnz * sizeof(int), "col_idx");
    err = err || subir((void **)&g->val, d->val, (size_t)d->nnz * D, "val");
    err = err || subir((void **)&g->mass, d->mass, n * D, "masas");
    if (!err && d->below) err = subir((void **)&g->below, d->below, n * sizeof(int), "below");
    if (!err && d->ag) err = subir((void **)&g->ag, d->ag, (size_t)d->nsteps * d->k * D, "sismos a_g");
    err = err || subir((void **)&g->Up, NULL, nk * D, "U(n-1)");
    err = err || subir((void **)&g->U, NULL, nk * D, "U(n)");
    err = err || subir((void **)&g->Un, NULL, nk * D, "U(n+1)");
    err = err || subir((void **)&g->KU, NULL, nk * D, "K*U");
    err = err || subir((void **)&g->pu, NULL, nk * D, "picos u");
    if (!err && d->below) err = subir((void **)&g->pd, NULL, nk * D, "picos deriva");
    if (!err && g->rec >= 0) err = subir((void **)&g->hist, NULL, ((size_t)d->nsteps + 1) * d->k * D, "historia");
    if (err || gpu_reiniciar(g, NULL, NULL) != 0) {
        char copia[512];
        snprintf(copia, sizeof copia, "%s", g_err);
        gpu_liberar(g);
        snprintf(g_err, sizeof g_err, "%s", copia);
        return NULL;
    }
    return g;
}

extern "C" PAR_CUDA_API int gpu_reiniciar(GpuSim *g, const double *u0, const double *v0) {
    if (fallo(cudaSetDevice(g->dev), "cudaSetDevice")) return -1;
    const size_t nk = (size_t)g->n * g->k, B = nk * sizeof(double);
    if (u0) { if (fallo(cudaMemcpy(g->U, u0, B, cudaMemcpyHostToDevice), "subir u0")) return -1; }
    else if (fallo(cudaMemset(g->U, 0, B), "cudaMemset U")) return -1;
    if (fallo(cudaMemset(g->pu, 0, B), "cudaMemset picos")) return -1;
    if (g->pd && fallo(cudaMemset(g->pd, 0, B), "cudaMemset deriva")) return -1;
    if (g->hist && fallo(cudaMemset(g->hist, 0, ((size_t)g->nsteps + 1) * g->k * sizeof(double)), "cudaMemset historia")) return -1;
    /* V(0) se sube a Un (todavía no se usa: el primer kernel_mover lo sobrescribe) */
    const double *V0 = NULL;
    if (v0) {
        if (fallo(cudaMemcpy(g->Un, v0, B, cudaMemcpyHostToDevice), "subir v0")) return -1;
        V0 = g->Un;
    }
    g->paso = 0;
    lanzar_KU(g);
    kernel_arranque<<<bloques(g), HILOS_POR_BLOQUE>>>(g->n, g->k, g->dt, g->alpha, g->mass, g->ag,
                                                       g->U, g->KU, V0, g->Up);
    kernel_picos<<<bloques(g), HILOS_POR_BLOQUE>>>(g->n, g->k, g->below, g->U, g->pu, g->pd);
    if (g->hist && fallo(cudaMemcpy(g->hist, g->U + (size_t)g->rec * g->k, g->k * sizeof(double),
                                    cudaMemcpyDeviceToDevice), "historia[0]")) return -1;
    if (fallo(cudaGetLastError(), "lanzar kernels de arranque")) return -1;
    if (fallo(cudaDeviceSynchronize(), "arranque en la GPU")) return -1;
    return 0;
}

extern "C" PAR_CUDA_API int gpu_avanzar(GpuSim *g, int pasos) {
    if (fallo(cudaSetDevice(g->dev), "cudaSetDevice")) return -1;
    const double dt = g->dt, a = g->alpha;
    const double inv_dt2 = 1.0 / (dt * dt);
    const double c1 = inv_dt2 + a / (2.0 * dt), c2 = inv_dt2 - a / (2.0 * dt);
    const unsigned int nb = bloques(g);
    int hechos = 0;
    for (; hechos < pasos && g->paso < g->nsteps; hechos++) {
        /* 1. mover: U(n+1) de cada (nodo, sismo) */
        kernel_mover<<<nb, HILOS_POR_BLOQUE>>>(g->n, g->k, g->paso, inv_dt2, c1, c2, g->mass, g->ag,
                                               g->U, g->Up, g->KU, g->Un, g->rec, g->hist);
        /* 2. picos de U(n+1) (después del 1: lee el nodo de abajo) */
        kernel_picos<<<nb, HILOS_POR_BLOQUE>>>(g->n, g->k, g->below, g->Un, g->pu, g->pd);
        /* rotar U(n-1), U(n), U(n+1): solo se cambian punteros, no se copia nada */
        double *tmp = g->Up; g->Up = g->U; g->U = g->Un; g->Un = tmp;
        g->paso++;
        /* 3. K·U del paso siguiente */
        if (g->paso < g->nsteps) lanzar_KU(g);
    }
    if (fallo(cudaGetLastError(), "lanzar kernels")) return -1;
    if (fallo(cudaDeviceSynchronize(), "pasos en la GPU")) return -1;   /* esperar a la GPU */
    return hechos;
}

extern "C" PAR_CUDA_API int gpu_bajar(const GpuSim *g, double *u, double *peak_u, double *peak_drift) {
    if (fallo(cudaSetDevice(g->dev), "cudaSetDevice")) return -1;
    const size_t B = (size_t)g->n * g->k * sizeof(double);
    if (u && fallo(cudaMemcpy(u, g->U, B, cudaMemcpyDeviceToHost), "bajar U")) return -1;
    if (peak_u && fallo(cudaMemcpy(peak_u, g->pu, B, cudaMemcpyDeviceToHost), "bajar picos")) return -1;
    if (peak_drift) {
        if (!g->pd) memset(peak_drift, 0, B);
        else if (fallo(cudaMemcpy(peak_drift, g->pd, B, cudaMemcpyDeviceToHost), "bajar deriva")) return -1;
    }
    return 0;
}

extern "C" PAR_CUDA_API int gpu_bajar_historia(const GpuSim *g, double *history) {
    if (!g->hist) return -1;
    if (fallo(cudaSetDevice(g->dev), "cudaSetDevice")) return -1;
    const size_t B = ((size_t)g->nsteps + 1) * g->k * sizeof(double);
    return fallo(cudaMemcpy(history, g->hist, B, cudaMemcpyDeviceToHost), "bajar historia") ? -1 : 0;
}

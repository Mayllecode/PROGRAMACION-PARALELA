/*
 * par_cuda.h — El simulador sísmico en la GPU con CUDA (semanas 12-13).
 *
 * Idea: en la GPU se lanza UN HILO POR CADA (nodo, sismo). Con el edificio
 * "muy grande" (40 100 nodos) y 8 sismos son 320 800 hilos por paso; la GPU
 * los reparte entre sus núcleos CUDA (una GTX 1660 SUPER tiene 1 408).
 *
 * Un paso de tiempo son 3 kernels, los mismos 3 pasos de sim_run:
 *   1. kernel_mover  U(n+1) de cada nodo y sismo (con K·U(n) ya calculado)
 *   2. kernel_picos  máximo |u| y máxima deriva |u_i − u_abajo| (va DESPUÉS
 *                    del 1 porque la deriva lee el nodo de abajo, que lo
 *                    calcula otro hilo: el fin de un kernel es la barrera)
 *   3. kernel_KU     K·U(n+1) para el paso siguiente (SpMM con K en CSR)
 *
 * Todos los datos (K, masas, sismos, U) se suben a la GPU UNA vez al
 * principio y se quedan allí durante toda la simulación: la CPU solo lanza
 * los kernels. Copiar U a la CPU en cada paso mataría el rendimiento.
 *
 * Resultado IDÉNTICO bit a bit al secuencial: cada hilo hace las mismas
 * operaciones y en el mismo orden que sim_run, y se compila con
 * -fmad=false para que nvcc no fusione a·b + c en una sola instrucción FMA
 * (que redondea una vez en lugar de dos y cambia el último bit).
 * tests/test_cuda.cu lo comprueba.
 *
 * Con MPI (apps/sismo_mpi_cuda.cu) cada proceso crea su propio GpuSim con
 * SUS sismos (columnas de U) en la GPU de SU PC.
 */
#ifndef PAR_CUDA_H
#define PAR_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(PAR_CUDA_DLL)
#define PAR_CUDA_API __declspec(dllexport)
#else
#define PAR_CUDA_API
#endif

/* Simulación que vive en la GPU (opaca: los punteros son de la GPU) */
typedef struct GpuSim GpuSim;

/* Datos para crear la simulación. Todo está en la memoria de la CPU y se
 * COPIA a la GPU en gpu_crear (después se pueden liberar). */
typedef struct {
    int n;                 /* nodos (filas de K) */
    int nnz;               /* no nulos de K */
    int k;                 /* sismos = columnas de U */
    int nsteps;            /* pasos de tiempo */
    const int *row_ptr;    /* K en CSR: n + 1 */
    const int *col_idx;    /* nnz */
    const double *val;     /* nnz */
    const double *mass;    /* n */
    const int *below;      /* n (nodo de abajo, -1 = suelo) o NULL: sin deriva */
    const double *ag;      /* nsteps x k [m/s^2] o NULL: vibración libre */
    double dt, alpha;      /* paso de tiempo [s] y amortiguamiento [1/s] */
    int record_node;       /* nodo cuya historia se guarda; -1 = ninguno */
} GpuSimDatos;

/* Información de una GPU, para mostrarla */
typedef struct {
    char nombre[128];
    int sm;                /* multiprocesadores (SM) */
    int nucleos;           /* núcleos CUDA (estimado según la arquitectura) */
    int cc_major, cc_minor;
    double memoria_gb;
} GpuInfo;

/* Cuántas GPU CUDA hay (0 si ninguna o falta el driver) */
PAR_CUDA_API int gpu_contar(void);
/* Llena info de la GPU `dispositivo`. Devuelve 0 si se pudo. */
PAR_CUDA_API int gpu_info(int dispositivo, GpuInfo *info);
/* Último error en texto (para mostrarlo) */
PAR_CUDA_API const char *gpu_error(void);

/* Reserva todo en la GPU `dispositivo`, sube los datos y deja el edificio en
 * reposo (como gpu_reiniciar(g, NULL, NULL)). NULL si algo falla. */
PAR_CUDA_API GpuSim *gpu_crear(const GpuSimDatos *d, int dispositivo);

/* Condiciones iniciales (n x k, NULL = reposo), picos a cero y arranque
 * U(-1) = U(0) − Δt·V(0) + Δt²/2·A(0), igual que sim_run. 0 si todo bien. */
PAR_CUDA_API int gpu_reiniciar(GpuSim *g, const double *u0, const double *v0);

/* Avanza `pasos` pasos (sin pasar del final) y ESPERA a que la GPU termine.
 * Devuelve los pasos hechos o -1 si hubo un error de CUDA. */
PAR_CUDA_API int gpu_avanzar(GpuSim *g, int pasos);

PAR_CUDA_API int gpu_paso(const GpuSim *g);   /* pasos ya calculados */
PAR_CUDA_API int gpu_hilos_por_bloque(void);  /* tamaño de bloque de los kernels */

/* Copia a la CPU (n x k cada uno; cualquiera puede ser NULL). 0 si todo bien. */
PAR_CUDA_API int gpu_bajar(const GpuSim *g, double *u, double *peak_u, double *peak_drift);
/* Copia la historia del nodo record_node: (nsteps + 1) x k. 0 si todo bien. */
PAR_CUDA_API int gpu_bajar_historia(const GpuSim *g, double *history);

PAR_CUDA_API void gpu_liberar(GpuSim *g);

#ifdef __cplusplus
}
#endif

/* ---- Versión con la misma firma que sim_run (para pruebas y mediciones) ----
 * Usa las estructuras del proyecto; está en src/cuda/sim_cuda.cu. Hace todo
 * en la GPU 0: cfg->spmm no se usa (K·U lo hace kernel_KU). t_kernel queda
 * en 0: en la GPU los kernels se encolan sin esperar y no se separan. */
#ifndef PAR_CUDA_SOLO_GPU
#ifdef __cplusplus
extern "C" {
#endif
#include "sim.h"
int sim_run_cuda(const CSR *K, const double *mass, const int *below, const SimConfig *cfg,
                 const Matrix *ag, const Matrix *u0, const Matrix *v0, SimResult *res);
#ifdef __cplusplus
}
#endif
#endif

#endif

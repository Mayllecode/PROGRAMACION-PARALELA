/*
 * motor_cuda.c — Carga build\sismo_cuda.dll y la usa como 4.º motor.
 *
 * Por qué una DLL: el VISUAL se compila con gcc (cgo) y CUDA en Windows
 * necesita nvcc + el compilador de Visual Studio. La DLL es el puente: nvcc
 * la compila aparte y aquí se cargan sus funciones con GetProcAddress.
 */
#include "motor_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "timer.h"

#ifdef _WIN32
#include <windows.h>
typedef HMODULE Lib;
#define abrir_lib() LoadLibraryA("sismo_cuda.dll")
#define simbolo(h, n) ((void *)GetProcAddress((h), (n)))
#else
#include <dlfcn.h>
typedef void *Lib;
#define abrir_lib() dlopen("./libsismo_cuda.so", RTLD_NOW)
#define simbolo(h, n) dlsym((h), (n))
#endif

static struct {
    int estado;   /* 0 sin intentar, 1 lista, -1 no disponible */
    int (*contar)(void);
    int (*info)(int, GpuInfo *);
    const char *(*error)(void);
    GpuSim *(*crear)(const GpuSimDatos *, int);
    int (*reiniciar)(GpuSim *, const double *, const double *);
    int (*avanzar)(GpuSim *, int);
    int (*bajar)(const GpuSim *, double *, double *, double *);
    void (*liberar)(GpuSim *);
} api;

static char g_msg[600] = "";
static GpuInfo g_info;

const char *mcu_mensaje(void) { return g_msg; }
const GpuInfo *mcu_info(void) { return &g_info; }

int mcu_cargar(void) {
    if (api.estado) return api.estado > 0;
    api.estado = -1;
    Lib h = abrir_lib();
    if (!h) {
        snprintf(g_msg, sizeof g_msg, "falta build\\sismo_cuda.dll (compílala con compilar_cuda.bat)");
        return 0;
    }
    *(void **)&api.contar = simbolo(h, "gpu_contar");
    *(void **)&api.info = simbolo(h, "gpu_info");
    *(void **)&api.error = simbolo(h, "gpu_error");
    *(void **)&api.crear = simbolo(h, "gpu_crear");
    *(void **)&api.reiniciar = simbolo(h, "gpu_reiniciar");
    *(void **)&api.avanzar = simbolo(h, "gpu_avanzar");
    *(void **)&api.bajar = simbolo(h, "gpu_bajar");
    *(void **)&api.liberar = simbolo(h, "gpu_liberar");
    if (!api.contar || !api.info || !api.error || !api.crear || !api.reiniciar || !api.avanzar ||
        !api.bajar || !api.liberar) {
        snprintf(g_msg, sizeof g_msg, "sismo_cuda.dll es de otra versión: vuelve a compilarla");
        return 0;
    }
    if (api.contar() <= 0) {
        snprintf(g_msg, sizeof g_msg, "no hay GPU NVIDIA usable (%s)", api.error());
        return 0;
    }
    api.info(0, &g_info);
    api.estado = 1;
    return 1;
}

MotorCU *mcu_crear(const Esc *e) {
    if (!mcu_cargar()) return NULL;
    GpuSimDatos d;
    memset(&d, 0, sizeof d);
    d.n = e->n; d.nnz = e->b->K->nnz; d.k = e->k; d.nsteps = e->nsteps;
    d.row_ptr = e->b->K->row_ptr; d.col_idx = e->b->K->col_idx; d.val = e->b->K->val;
    d.mass = e->b->mass; d.below = e->b->below; d.ag = e->ag->data;
    d.dt = e->dt; d.alpha = e->alpha; d.record_node = -1;
    GpuSim *g = api.crear(&d, 0);
    if (!g) {
        snprintf(g_msg, sizeof g_msg, "la GPU no pudo crear la simulación: %s", api.error());
        return NULL;
    }
    MotorCU *m = xcalloc(1, sizeof *m);
    m->g = g; m->e = e;
    m->U = xcalloc((size_t)e->n * e->k, sizeof(double));
    m->pd = xcalloc((size_t)e->n * e->k, sizeof(double));
    return m;
}

void mcu_reiniciar(MotorCU *m) {
    api.reiniciar(m->g, NULL, NULL);
    memset(m->U, 0, (size_t)m->e->n * m->e->k * sizeof(double));
    memset(m->pd, 0, (size_t)m->e->n * m->e->k * sizeof(double));
    m->paso = 0;
}

double mcu_avanzar(MotorCU *m, int pasos) {
    double t0 = now_sec();
    int hechos = api.avanzar(m->g, pasos);   /* espera a que la GPU termine */
    double t = now_sec() - t0;
    if (hechos > 0) m->paso += hechos;
    api.bajar(m->g, m->U, NULL, m->pd);      /* copia para dibujar: no se mide */
    return t;
}

void mcu_liberar(MotorCU *m) {
    if (!m) return;
    api.liberar(m->g);
    free(m->U);
    free(m->pd);
    free(m);
}

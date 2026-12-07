/*
 * sim_cuda.cu — sim_run_cuda: el simulador en la GPU con la MISMA firma y el
 * MISMO resultado que sim_run (src/sim.c). Sirve para las pruebas
 * (tests/test_cuda.cu) y para comparar directamente con las otras versiones.
 *
 * Por dentro usa la API de gpu_sim.cu: sube K, masas y sismos, avanza todos
 * los pasos en la GPU y al final baja U, los picos y la historia.
 */
#include <string.h>

#include "par_cuda.h"

extern "C" {
#include "timer.h"
}

extern "C" int sim_run_cuda(const CSR *K, const double *mass, const int *below, const SimConfig *cfg,
                            const Matrix *ag, const Matrix *u0, const Matrix *v0, SimResult *res) {
    const int n = K->rows, k = cfg->k, N = cfg->nsteps;
    if (K->rows != K->cols || k < 1 || N < 1 || cfg->dt <= 0.0) return -1;
    if (ag && (ag->rows < N || ag->cols != k)) return -1;
    if (u0 && (u0->rows != n || u0->cols != k)) return -1;
    if (v0 && (v0->rows != n || v0->cols != k)) return -1;
    if (cfg->record_node >= n) return -1;

    double t_start = now_sec();
    memset(res, 0, sizeof *res);
    GpuSimDatos d;
    memset(&d, 0, sizeof d);
    d.n = n; d.nnz = K->nnz; d.k = k; d.nsteps = N;
    d.row_ptr = K->row_ptr; d.col_idx = K->col_idx; d.val = K->val;
    d.mass = mass; d.below = below; d.ag = ag ? ag->data : NULL;
    d.dt = cfg->dt; d.alpha = cfg->alpha; d.record_node = cfg->record_node;

    GpuSim *g = gpu_crear(&d, 0);
    if (!g) return -2;
    if (gpu_reiniciar(g, u0 ? u0->data : NULL, v0 ? v0->data : NULL) != 0 || gpu_avanzar(g, N) != N) {
        gpu_liberar(g);
        return -2;
    }
    res->u = mat_alloc(n, k);
    res->peak_u = mat_alloc(n, k);
    res->peak_drift = mat_alloc(n, k);
    int err = gpu_bajar(g, res->u->data, res->peak_u->data, res->peak_drift->data);
    if (!err && cfg->record_node >= 0) {
        res->history = (double *)xcalloc(((size_t)N + 1) * (size_t)k, sizeof(double));
        err = gpu_bajar_historia(g, res->history);
    }
    gpu_liberar(g);
    res->t_total = now_sec() - t_start;
    if (err) { sim_result_free(res); return -2; }
    return 0;
}

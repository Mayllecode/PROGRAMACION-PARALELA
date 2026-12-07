/*
 * sim_mpi.c — El simulador sísmico repartido POR PISOS entre procesos MPI
 * (semana 11, y el solapamiento de S13). Ver include/par_mpi.h.
 *
 * Cada proceso guarda sus filas de U más un piso de "halo" arriba y abajo:
 *
 *     filas locales [g0, g1) = [r0 - W, r1 + W)   (W = nodos por piso)
 *     filas propias [r0, r1)                       (las que calcula)
 *
 * En cada paso:
 *   1. U(n+1) de las filas propias (como sim_run)
 *   2. mandar el piso de abajo al vecino de abajo y el de arriba al de
 *      arriba; recibir sus pisos de frontera en el halo
 *   3. picos (la deriva lee el nodo de ABAJO) y K·U (lee los pisos de
 *      arriba y abajo) de las filas propias
 * Con solapar = 1, el paso 3 empieza por el INTERIOR (filas que no tocan el
 * halo) mientras los mensajes viajan, y los pisos de frontera van al final.
 *
 * Cada fila hace exactamente las operaciones de sim_run, en el mismo orden:
 * el resultado es idéntico bit a bit con cualquier número de procesos.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "par_mpi.h"

int pisos_repartir(const Building *b, int P, int *piso0) {
    const int pisos = b->pisos, W = b->vanos + 1;
    if (P < 1 || P > pisos) return -1;
    const double total = b->K->nnz;
    piso0[0] = 0;
    for (int r = 1; r < P; r++) {
        const double objetivo = total * r / P;
        const int maximo = pisos - (P - r);           /* deja al menos un piso a cada uno */
        int f = piso0[r - 1] + 1;
        while (f < maximo && b->K->row_ptr[f * W] < objetivo) f++;
        /* ¿el corte anterior queda más cerca del objetivo? */
        if (f - 1 > piso0[r - 1] && objetivo - b->K->row_ptr[(f - 1) * W] < b->K->row_ptr[f * W] - objetivo) f--;
        piso0[r] = f;
    }
    piso0[P] = pisos;
    return 0;
}

/* Datos del proceso que se pasan a las funciones de filas */
typedef struct {
    const CSR *K;
    const double *mass;
    const int *below;
    int g0, k;
} Local;

#define FILA(M, L, i) (&(M)->data[(size_t)((i) - (L)->g0) * (size_t)(L)->k])

/* K·U de las filas [i0, i1): mismo orden de sumas que spmm_csr */
static void ku_filas(const Local *L, const Matrix *U, Matrix *KU, int i0, int i1) {
    const int k = L->k;
    for (int i = i0; i < i1; i++) {
        double *c = FILA(KU, L, i);
        for (int s = 0; s < k; s++) c[s] = 0.0;
        for (int t = L->K->row_ptr[i]; t < L->K->row_ptr[i + 1]; t++) {
            const double a = L->K->val[t];
            const double *b = FILA(U, L, L->K->col_idx[t]);
            for (int s = 0; s < k; s++) c[s] += a * b[s];
        }
    }
}

/* Picos de las filas [i0, i1): como update_peaks de sim.c */
static void picos_filas(const Local *L, const Matrix *U, Matrix *pu, Matrix *pd, int i0, int i1) {
    const int k = L->k;
    for (int i = i0; i < i1; i++) {
        const double *u = FILA(U, L, i);
        double *a = FILA(pu, L, i), *d = FILA(pd, L, i);
        const double *ub = L->below && L->below[i] >= 0 ? FILA(U, L, L->below[i]) : NULL;
        for (int s = 0; s < k; s++) {
            if (fabs(u[s]) > a[s]) a[s] = fabs(u[s]);
            if (L->below) {
                double dd = ub ? u[s] - ub[s] : u[s];
                if (fabs(dd) > d[s]) d[s] = fabs(dd);
            }
        }
    }
}

int sim_run_mpi(MPI_Comm comm, const Building *b, const SimConfig *cfg, const Matrix *ag,
                const Matrix *u0, const Matrix *v0, int solapar, SimResult *res, MpiStats *st) {
    MpiStats local_st;
    if (!st) st = &local_st;
    memset(st, 0, sizeof *st);
    memset(res, 0, sizeof *res);
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    const CSR *K = b->K;
    const int n = b->n, W = b->vanos + 1, k = cfg->k, N = cfg->nsteps;
    const double dt = cfg->dt, a = cfg->alpha;
    if (K->rows != K->cols || k < 1 || N < 1 || dt <= 0.0) return -1;
    if (ag && (ag->rows < N || ag->cols != k)) return -1;
    if (u0 && (u0->rows != n || u0->cols != k)) return -1;
    if (v0 && (v0->rows != n || v0->cols != k)) return -1;
    int *piso0 = xcalloc((size_t)P + 1, sizeof(int));
    if (pisos_repartir(b, P, piso0)) { free(piso0); return -1; }

    double t_start = MPI_Wtime();
    const int r0 = piso0[rank] * W, r1 = piso0[rank + 1] * W;        /* mis filas */
    const int abajo = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    const int arriba = rank < P - 1 ? rank + 1 : MPI_PROC_NULL;
    const int g0 = rank > 0 ? r0 - W : r0, g1 = rank < P - 1 ? r1 + W : r1;
    const int nl = g1 - g0;
    Local L = {K, b->mass, b->below, g0, k};

    Matrix *Up = mat_alloc(nl, k), *U = mat_alloc(nl, k), *Un = mat_alloc(nl, k), *KU = mat_alloc(nl, k);
    Matrix *pu = mat_alloc(nl, k), *pd = mat_alloc(nl, k);
    if (u0) memcpy(U->data, &M_AT(u0, g0, 0), (size_t)nl * k * sizeof(double));   /* con el halo */

    ku_filas(&L, U, KU, r0, r1);
    /* Arranque: U(-1) = U(0) − Δt·V(0) + Δt²/2·A(0) */
    for (int i = r0; i < r1; i++)
        for (int s = 0; s < k; s++) {
            double v = v0 ? M_AT(v0, i, s) : 0.0;
            double g = ag ? M_AT(ag, 0, s) : 0.0;
            double acc = -g - FILA(KU, &L, i)[s] / b->mass[i] - a * v;
            FILA(Up, &L, i)[s] = FILA(U, &L, i)[s] - dt * v + 0.5 * dt * dt * acc;
        }
    const double inv_dt2 = 1.0 / (dt * dt);
    const double c1 = inv_dt2 + a / (2.0 * dt), c2 = inv_dt2 - a / (2.0 * dt);
    picos_filas(&L, U, pu, pd, r0, r1);

    const int cnt = W * k;                       /* un piso de U */
    const int vecinos = (abajo != MPI_PROC_NULL) + (arriba != MPI_PROC_NULL);
    const int in0 = r0 + W, in1 = r1 - W;        /* interior: no toca el halo */

    for (int step = 0; step < N; step++) {
        for (int i = r0; i < r1; i++) {
            const double inv_m = 1.0 / b->mass[i];
            const double *u = FILA(U, &L, i), *up = FILA(Up, &L, i), *ku = FILA(KU, &L, i);
            double *un = FILA(Un, &L, i);
            for (int s = 0; s < k; s++) {
                double g = ag ? M_AT(ag, step, s) : 0.0;
                double rhs = 2.0 * inv_dt2 * u[s] - c2 * up[s] - g - ku[s] * inv_m;
                un[s] = rhs / c1;
            }
        }
        Matrix *tmp = Up; Up = U; U = Un; Un = tmp;

        /* Halos: mi piso de abajo baja, mi piso de arriba sube */
        MPI_Request req[4];
        MPI_Status sts[4];
        int nr = 0;
        double tc = MPI_Wtime();
        if (abajo != MPI_PROC_NULL) {
            MPI_Irecv(FILA(U, &L, g0), cnt, MPI_DOUBLE, abajo, 1, comm, &req[nr++]);
            MPI_Isend(FILA(U, &L, r0), cnt, MPI_DOUBLE, abajo, 2, comm, &req[nr++]);
        }
        if (arriba != MPI_PROC_NULL) {
            MPI_Irecv(FILA(U, &L, r1), cnt, MPI_DOUBLE, arriba, 2, comm, &req[nr++]);
            MPI_Isend(FILA(U, &L, r1 - W), cnt, MPI_DOUBLE, arriba, 1, comm, &req[nr++]);
        }
        st->t_comm += MPI_Wtime() - tc;
        st->mensajes += vecinos;
        st->bytes += (double)vecinos * cnt * sizeof(double);
        const int hacer_ku = step + 1 < N;   /* en el último paso no hace falta */

        if (solapar && in0 < in1) {
            picos_filas(&L, U, pu, pd, in0, in1);              /* mientras viajan los halos */
            if (hacer_ku) ku_filas(&L, U, KU, in0, in1);
            tc = MPI_Wtime();
            MPI_Waitall(nr, req, sts);
            st->t_comm += MPI_Wtime() - tc;
            picos_filas(&L, U, pu, pd, r0, in0);               /* pisos de frontera */
            picos_filas(&L, U, pu, pd, in1, r1);
            if (hacer_ku) { ku_filas(&L, U, KU, r0, in0); ku_filas(&L, U, KU, in1, r1); }
        } else {
            tc = MPI_Wtime();
            MPI_Waitall(nr, req, sts);
            st->t_comm += MPI_Wtime() - tc;
            picos_filas(&L, U, pu, pd, r0, r1);
            if (hacer_ku) ku_filas(&L, U, KU, r0, r1);
        }
    }

    /* El rank 0 junta la respuesta global (fuera de t_comm: se hace una vez) */
    int *cuentas = NULL, *despl = NULL;
    if (rank == 0) {
        cuentas = xcalloc((size_t)P, sizeof(int));
        despl = xcalloc((size_t)P, sizeof(int));
        for (int r = 0; r < P; r++) {
            cuentas[r] = (piso0[r + 1] - piso0[r]) * W * k;
            despl[r] = piso0[r] * W * k;
        }
        res->u = mat_alloc(n, k);
        res->peak_u = mat_alloc(n, k);
        res->peak_drift = mat_alloc(n, k);
    }
    const int mio = (r1 - r0) * k;
    MPI_Gatherv(FILA(U, &L, r0), mio, MPI_DOUBLE, rank == 0 ? res->u->data : NULL, cuentas, despl, MPI_DOUBLE, 0, comm);
    MPI_Gatherv(FILA(pu, &L, r0), mio, MPI_DOUBLE, rank == 0 ? res->peak_u->data : NULL, cuentas, despl, MPI_DOUBLE, 0, comm);
    MPI_Gatherv(FILA(pd, &L, r0), mio, MPI_DOUBLE, rank == 0 ? res->peak_drift->data : NULL, cuentas, despl, MPI_DOUBLE, 0, comm);
    if (!b->below && rank == 0) mat_zero(res->peak_drift);

    st->t_total = MPI_Wtime() - t_start;
    if (rank == 0) res->t_total = st->t_total;
    free(cuentas); free(despl); free(piso0);
    mat_free(Up); mat_free(U); mat_free(Un); mat_free(KU); mat_free(pu); mat_free(pd);
    return 0;
}

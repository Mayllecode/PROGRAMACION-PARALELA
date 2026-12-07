/*
 * matmul_mpi.c — Producto denso C = A·B con MPI: Cannon y SUMMA (S9-S10).
 * Ver include/par_mpi.h.
 *
 * Los bloques son Matrix de nb x nb (nb = n/q), por filas, como en todo el
 * proyecto. El producto local de bloques es el orden i-k-j de matmul_ikj.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "par_mpi.h"

/* ------------------------------------------------------------------ */
void mpi_stats_reducir(MPI_Comm comm, const MpiStats *mio, MpiStats *total) {
    double t[2] = {mio->t_total, mio->t_comm}, tm[2] = {0, 0};
    double c[2] = {mio->bytes, mio->mensajes}, cs[2] = {0, 0};
    MPI_Reduce(t, tm, 2, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(c, cs, 2, MPI_DOUBLE, MPI_SUM, 0, comm);
    total->t_total = tm[0];
    total->t_comm = tm[1];
    total->bytes = cs[0];
    total->mensajes = cs[1];
}

void bloque_acumular(const Matrix *A, const Matrix *B, Matrix *C) {
    const int n = A->rows, p = A->cols, m = B->cols;
    for (int i = 0; i < n; i++) {
        double *c = &M_AT(C, i, 0);
        for (int k = 0; k < p; k++) {
            const double a = M_AT(A, i, k);
            const double *b = &M_AT(B, k, 0);
            for (int j = 0; j < m; j++) c[j] += a * b[j];
        }
    }
}

/* ------------------------------ Malla ------------------------------ */
int malla_crear(MPI_Comm comm, Malla *m) {
    memset(m, 0, sizeof *m);
    MPI_Comm_rank(comm, &m->rank);
    MPI_Comm_size(comm, &m->P);
    int q = (int)lround(sqrt((double)m->P));
    if (q * q != m->P) return -1;
    m->q = q;
    int dims[2] = {q, q}, periodos[2] = {1, 1}, coords[2];
    /* reorder = 0: el rank de la malla es el mismo que el de comm */
    MPI_Cart_create(comm, 2, dims, periodos, 0, &m->cart);
    MPI_Cart_coords(m->cart, m->rank, 2, coords);
    m->mi_fila = coords[0];
    m->mi_col = coords[1];
    int solo_col[2] = {0, 1}, solo_fila[2] = {1, 0};
    MPI_Cart_sub(m->cart, solo_col, &m->fila);    /* mi fila: varía la columna; rank = columna */
    MPI_Cart_sub(m->cart, solo_fila, &m->col);    /* mi columna: varía la fila; rank = fila */
    return 0;
}

void malla_liberar(Malla *m) {
    if (m->q == 0) return;
    MPI_Comm_free(&m->fila);
    MPI_Comm_free(&m->col);
    MPI_Comm_free(&m->cart);
    m->q = 0;
}

/* Copia el bloque (bi, bj) de G (n x n) a/desde un búfer contiguo nb x nb */
static void bloque_sacar(const Matrix *G, int bi, int bj, int nb, double *buf) {
    for (int i = 0; i < nb; i++)
        memcpy(buf + (size_t)i * nb, &M_AT(G, bi * nb + i, bj * nb), (size_t)nb * sizeof(double));
}

static void bloque_poner(Matrix *G, int bi, int bj, int nb, const double *buf) {
    for (int i = 0; i < nb; i++)
        memcpy(&M_AT(G, bi * nb + i, bj * nb), buf + (size_t)i * nb, (size_t)nb * sizeof(double));
}

int bloques_repartir(const Malla *m, const Matrix *G, int n, Matrix *bloque) {
    const int q = m->q, nb = n / q;
    if (n % q || bloque->rows != nb || bloque->cols != nb) return -1;
    if (m->rank == 0) {
        double *buf = xcalloc((size_t)nb * nb, sizeof(double));
        for (int r = 0; r < m->P; r++) {
            int c[2];
            MPI_Cart_coords(m->cart, r, 2, c);
            if (r == 0) { bloque_sacar(G, c[0], c[1], nb, bloque->data); continue; }
            bloque_sacar(G, c[0], c[1], nb, buf);
            MPI_Send(buf, nb * nb, MPI_DOUBLE, r, 10, m->cart);
        }
        free(buf);
    } else {
        MPI_Recv(bloque->data, nb * nb, MPI_DOUBLE, 0, 10, m->cart, MPI_STATUS_IGNORE);
    }
    return 0;
}

int bloques_juntar(const Malla *m, const Matrix *bloque, int n, Matrix *G) {
    const int q = m->q, nb = n / q;
    if (n % q || bloque->rows != nb || bloque->cols != nb) return -1;
    if (m->rank == 0) {
        double *buf = xcalloc((size_t)nb * nb, sizeof(double));
        for (int r = 0; r < m->P; r++) {
            int c[2];
            MPI_Cart_coords(m->cart, r, 2, c);
            if (r == 0) { bloque_poner(G, c[0], c[1], nb, bloque->data); continue; }
            MPI_Recv(buf, nb * nb, MPI_DOUBLE, r, 11, m->cart, MPI_STATUS_IGNORE);
            bloque_poner(G, c[0], c[1], nb, buf);
        }
        free(buf);
    } else {
        MPI_Send(bloque->data, nb * nb, MPI_DOUBLE, 0, 11, m->cart);
    }
    return 0;
}

/* ------------------------------ Cannon ------------------------------ */

/* Corre el bloque X `pasos` lugares en la dirección dim (0 = filas: hacia
 * arriba; 1 = columnas: hacia la izquierda), con un solo búfer. */
static void rotar(const Malla *m, Matrix *X, int dim, int pasos, MpiStats *st) {
    if (pasos % m->q == 0) return;               /* vuelve a su lugar: no se manda nada */
    int origen, destino;
    MPI_Cart_shift(m->cart, dim, -pasos, &origen, &destino);
    const int cnt = X->rows * X->cols;
    double t = MPI_Wtime();
    MPI_Sendrecv_replace(X->data, cnt, MPI_DOUBLE, destino, 20 + dim, origen, 20 + dim, m->cart,
                         MPI_STATUS_IGNORE);
    st->t_comm += MPI_Wtime() - t;
    st->bytes += (double)cnt * sizeof(double);
    st->mensajes += 1;
}

int cannon(const Malla *m, Matrix *A, Matrix *B, Matrix *C, MpiStats *st) {
    MpiStats local;
    memset(&local, 0, sizeof local);
    if (!st) st = &local;
    memset(st, 0, sizeof *st);
    if (A->rows != A->cols || B->rows != A->rows || B->cols != A->cols ||
        C->rows != A->rows || C->cols != A->cols) return -1;
    double t0 = MPI_Wtime();
    mat_zero(C);
    /* Torcer: el proceso (i, j) queda con A(i, i+j) y B(i+j, j) */
    rotar(m, A, 1, m->mi_fila, st);   /* fila i de A: i lugares a la izquierda */
    rotar(m, B, 0, m->mi_col, st);    /* columna j de B: j lugares hacia arriba */
    for (int t = 0; t < m->q; t++) {
        bloque_acumular(A, B, C);
        if (t + 1 < m->q) {
            rotar(m, A, 1, 1, st);
            rotar(m, B, 0, 1, st);
        }
    }
    st->t_total = MPI_Wtime() - t0;
    return 0;
}

/* ------------------------------- SUMMA ------------------------------- */
int summa(const Malla *m, const Matrix *A, const Matrix *B, Matrix *C, MpiStats *st) {
    MpiStats local;
    memset(&local, 0, sizeof local);
    if (!st) st = &local;
    memset(st, 0, sizeof *st);
    const int nb = A->rows, cnt = nb * nb;
    if (A->cols != nb || B->rows != nb || B->cols != nb || C->rows != nb || C->cols != nb) return -1;
    double t0 = MPI_Wtime();
    Matrix *Ab = mat_alloc(nb, nb), *Bb = mat_alloc(nb, nb);
    mat_zero(C);
    for (int t = 0; t < m->q; t++) {
        /* El de la columna t manda su A a la fila; el de la fila t, su B a la columna */
        /* (el que manda usa su propio bloque como búfer; los demás reciben en Ab / Bb) */
        const Matrix *a = A, *b = B;
        double tc = MPI_Wtime();
        MPI_Bcast(m->mi_col == t ? A->data : Ab->data, cnt, MPI_DOUBLE, t, m->fila);
        MPI_Bcast(m->mi_fila == t ? B->data : Bb->data, cnt, MPI_DOUBLE, t, m->col);
        st->t_comm += MPI_Wtime() - tc;
        if (m->mi_col != t) { a = Ab; st->bytes += (double)cnt * sizeof(double); st->mensajes += 1; }
        if (m->mi_fila != t) { b = Bb; st->bytes += (double)cnt * sizeof(double); st->mensajes += 1; }
        bloque_acumular(a, b, C);
    }
    mat_free(Ab);
    mat_free(Bb);
    st->t_total = MPI_Wtime() - t0;
    return 0;
}

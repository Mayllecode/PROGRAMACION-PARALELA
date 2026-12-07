/*
 * test_mpi.c — Verificación de la parte MPI (semanas 9 a 11, Hito H3).
 *
 * Criterio del Hito H3: "Cannon y SUMMA verificados; la simulación con MPI
 * da los mismos desplazamientos que la secuencial con 1, 4, 9 y 16
 * procesos". Se corre con varios números de procesos:
 *
 *     mpiexec -n 1  build\test_mpi.exe
 *     mpiexec -n 4  build\test_mpi.exe
 *     mpiexec -n 9  build\test_mpi.exe
 *     mpiexec -n 16 build\test_mpi.exe
 *     mpiexec -n 3  build\test_mpi.exe   (no es cuadrado: solo la simulación)
 *
 * Grupos:
 *   1. Cannon y SUMMA: A·I = A, P·A (permutación) y matrices de enteros
 *      (con enteros la suma es exacta en cualquier orden: igualdad exacta)
 *   2. Matrices reales aleatorias: SUMMA idéntico bit a bit a matmul_ikj
 *      (suma en el mismo orden); Cannon dentro de ε (suma en otro orden)
 *   3. Bytes y mensajes: los que predice la teoría
 *   4. Simulación por pisos: idéntica bit a bit a sim_run (u, picos de u y
 *      de deriva), sin y con solapamiento, en varios edificios
 *   5. Reparto de pisos: cubre todos los pisos, sin huecos, balanceado
 *
 * Devuelve 0 si todo pasa y 1 si algo falla (en todos los procesos).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "building.h"
#include "generators.h"
#include "ground_motion.h"
#include "par_mpi.h"
#include "seq.h"
#include "sim.h"
#include "verify.h"

#define PI 3.14159265358979323846

static int g_rank = 0, g_P = 1;
static int n_ok = 0, n_fail = 0;

/* Todos los procesos llaman a check con su resultado; pasa si pasa en TODOS */
static void check(int cond, const char *msg) {
    int todos = 0;
    MPI_Allreduce(&cond, &todos, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (todos) n_ok++; else n_fail++;
    if (g_rank == 0) printf("  %s %s\n", todos ? "[OK]   " : "[FALLA]", msg);
}

static void titulo(const char *t) { if (g_rank == 0) printf("\n%s\n", t); }

/* Matriz de enteros pequeños en [-4, 4] (a partir de gen_random) */
static Matrix *gen_enteros(int n, unsigned long long semilla) {
    Matrix *M = gen_random(n, n, semilla);
    for (size_t t = 0; t < (size_t)n * n; t++) M->data[t] = floor(M->data[t] * 4.5);
    return M;
}

/* Corre Cannon o SUMMA sobre A y B globales (en el rank 0); C global en el rank 0 */
static void producto_mpi(const Malla *m, int cual, const Matrix *A, const Matrix *B, int n, Matrix *C,
                         MpiStats *st) {
    const int nb = n / m->q;
    Matrix *a = mat_alloc(nb, nb), *b = mat_alloc(nb, nb), *c = mat_alloc(nb, nb);
    bloques_repartir(m, A, n, a);
    bloques_repartir(m, B, n, b);
    if (cual == 0) cannon(m, a, b, c, st); else summa(m, a, b, c, st);
    bloques_juntar(m, c, n, C);
    mat_free(a); mat_free(b); mat_free(c);
}

static const char *NOMBRE[2] = {"Cannon", "SUMMA "};

static void test_productos(const Malla *m) {
    const int q = m->q;
    const int tamanos[] = {q, 5 * q, 16 * q, 37 * q};
    titulo("1) Cannon y SUMMA con resultados exactos (identidad, permutacion, enteros)");
    for (int z = 0; z < 4; z++) {
        const int n = tamanos[z];
        Matrix *A = NULL, *I = NULL, *Pm = NULL, *E1 = NULL, *E2 = NULL, *ref = NULL, *C = NULL;
        if (g_rank == 0) {
            A = gen_random(n, n, 100 + n);
            I = gen_identity(n);
            Pm = gen_permutation(n, 200 + n, NULL);
            E1 = gen_enteros(n, 300 + n);
            E2 = gen_enteros(n, 400 + n);
            ref = mat_alloc(n, n);
            C = mat_alloc(n, n);
        }
        for (int cual = 0; cual < 2; cual++) {
            char msg[160];
            int ok = 1;
            producto_mpi(m, cual, A, I, n, C, NULL);
            if (g_rank == 0) ok = mat_equal_exact(A, C);
            snprintf(msg, sizeof msg, "%s n = %4d, P = %2d: A*I = A exacto", NOMBRE[cual], n, g_P);
            check(ok, msg);

            producto_mpi(m, cual, Pm, A, n, C, NULL);
            if (g_rank == 0) { matmul_ikj(Pm, A, ref); ok = mat_equal_exact(ref, C); }
            snprintf(msg, sizeof msg, "%s n = %4d, P = %2d: permutacion*A exacto", NOMBRE[cual], n, g_P);
            check(ok, msg);

            producto_mpi(m, cual, E1, E2, n, C, NULL);
            if (g_rank == 0) { matmul_naive(E1, E2, ref); ok = mat_equal_exact(ref, C); }
            snprintf(msg, sizeof msg, "%s n = %4d, P = %2d: matrices de enteros, exacto", NOMBRE[cual], n, g_P);
            check(ok, msg);
        }
        if (g_rank == 0) { mat_free(A); mat_free(I); mat_free(Pm); mat_free(E1); mat_free(E2); mat_free(ref); mat_free(C); }
    }

    titulo("2) Matrices reales aleatorias: SUMMA bit a bit, Cannon dentro de eps");
    const int reales[] = {12 * q, 40 * q};
    for (int z = 0; z < 2; z++) {
        const int n = reales[z];
        Matrix *A = NULL, *B = NULL, *ref = NULL, *C = NULL;
        if (g_rank == 0) {
            A = gen_random(n, n, 500 + n);
            B = gen_random(n, n, 600 + n);
            ref = mat_alloc(n, n);
            C = mat_alloc(n, n);
            matmul_ikj(A, B, ref);
        }
        char msg[200];
        int ok = 1;
        producto_mpi(m, 1, A, B, n, C, NULL);
        if (g_rank == 0) ok = mat_equal_exact(ref, C);
        snprintf(msg, sizeof msg, "SUMMA  n = %4d, P = %2d: identico bit a bit a matmul_ikj", n, g_P);
        check(ok, msg);

        producto_mpi(m, 0, A, B, n, C, NULL);
        double dif = 0.0;
        if (g_rank == 0) {
            VerifyResult v = mat_compare(ref, C, VERIFY_EPS);
            ok = v.ok;
            dif = v.max_abs;
        }
        MPI_Bcast(&dif, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        snprintf(msg, sizeof msg, "Cannon n = %4d, P = %2d: dentro de eps (max |dif| = %.1e)", n, g_P, dif);
        check(ok, msg);
        if (g_rank == 0) { mat_free(A); mat_free(B); mat_free(ref); mat_free(C); }
    }

    titulo("3) Comunicacion medida = la que predice la teoria");
    {
        const int n = 8 * q, nb = n / q;
        Matrix *A = NULL, *B = NULL, *C = NULL;
        if (g_rank == 0) { A = gen_random(n, n, 7); B = gen_random(n, n, 8); C = mat_alloc(n, n); }
        const double blk = (double)nb * nb * sizeof(double);
        for (int cual = 0; cual < 2; cual++) {
            MpiStats st, tot;
            producto_mpi(m, cual, A, B, n, C, &st);
            mpi_stats_reducir(MPI_COMM_WORLD, &st, &tot);
            /* Cannon: torcer (q-1 filas de A y q-1 columnas de B se mueven: 2·q·(q-1)
             * bloques) + q-1 rotaciones de A y de B en los P procesos.
             * SUMMA: en cada paso, los q-1 de cada fila que no mandan reciben A,
             * y los q-1 de cada columna reciben B: 2·q·(q-1) por paso, q pasos. */
            double esperado = cual == 0 ? 2.0 * q * (q - 1) + 2.0 * (q - 1) * g_P : 2.0 * q * q * (q - 1);
            int ok = 1;
            if (g_rank == 0) ok = fabs(tot.mensajes - esperado) < 0.5 && fabs(tot.bytes - esperado * blk) < 0.5;
            char msg[200];
            snprintf(msg, sizeof msg, "%s P = %2d: %.0f mensajes, %.0f bytes (esperado %.0f mensajes)",
                     NOMBRE[cual], g_P, tot.mensajes, tot.bytes, esperado);
            check(ok, msg);
        }
        if (g_rank == 0) { mat_free(A); mat_free(B); mat_free(C); }
    }
}

/* ------------------------ Simulación por pisos ------------------------ */
static void test_simulacion(void) {
    titulo("4) Simulacion repartida por pisos: identica bit a bit a sim_run");
    const int edificios[][2] = {{16, 4}, {20, 50}, {33, 7}, {16, 0}, {50, 20}};
    const int ks[] = {1, 3, 8};
    for (int e = 0; e < 5; e++) {
        const int pisos = edificios[e][0], vanos = edificios[e][1], k = ks[e % 3];
        Building *b = building_create(pisos, vanos, 2.0e4, 3.5e7, 1.0e8, 3.0);
        const double dt = 0.5 * sim_dt_critical(b->K, b->mass);
        const double alpha = 2.0 * 0.05 * (2.0 * PI / building_fundamental_period(b));
        const int N = 300;
        Matrix *ag = mat_alloc(N, k);
        double *col = xcalloc(N, sizeof(double));
        for (int s = 0; s < k; s++) {
            ground_motion_synthetic(col, N, dt, 0.3 * G_ACCEL, 0.5 + 3.5 * s / (k > 1 ? k - 1 : 1));
            for (int t = 0; t < N; t++) M_AT(ag, t, s) = col[t];
        }
        free(col);
        SimConfig cfg = {dt, N, k, alpha, spmm_csr, -1};
        SimResult ref;
        sim_run(b->K, b->mass, b->below, &cfg, ag, NULL, NULL, &ref);   /* todos: es barato */
        for (int sol = 0; sol < 2; sol++) {
            SimResult r;
            MpiStats st;
            int ret = sim_run_mpi(MPI_COMM_WORLD, b, &cfg, ag, NULL, NULL, sol, &r, &st);
            char msg[200];
            if (g_P > pisos) {
                snprintf(msg, sizeof msg, "%2d pisos x %2d vanos, P = %2d: mas procesos que pisos -> se rechaza",
                         pisos, vanos, g_P);
                check(ret == -1, msg);
                break;
            }
            int ok = ret == 0;
            if (ok && g_rank == 0)
                ok = mat_equal_exact(ref.u, r.u) && mat_equal_exact(ref.peak_u, r.peak_u) &&
                     mat_equal_exact(ref.peak_drift, r.peak_drift);
            snprintf(msg, sizeof msg, "%2d pisos x %2d vanos, %d sismo(s), P = %2d, %s: u, picos y deriva identicos",
                     pisos, vanos, k, g_P, sol ? "con solapamiento" : "sin solapamiento");
            check(ok, msg);
            sim_result_free(&r);
        }
        /* Vibración libre con desplazamiento inicial (u0 global en todos) */
        {
            Matrix *u0 = mat_alloc(b->n, k);
            for (int i = 0; i < b->n; i++)
                for (int s = 0; s < k; s++) M_AT(u0, i, s) = 0.01 * (i / (vanos + 1) + 1) * (s + 1);
            SimConfig c2 = {dt, 120, k, 0.0, spmm_csr, -1};
            SimResult r1, r2;
            sim_run(b->K, b->mass, b->below, &c2, NULL, u0, NULL, &r1);
            int ret = sim_run_mpi(MPI_COMM_WORLD, b, &c2, NULL, u0, NULL, 1, &r2, NULL);
            if (g_P <= pisos) {
                int ok = ret == 0;
                if (ok && g_rank == 0) ok = mat_equal_exact(r1.u, r2.u) && mat_equal_exact(r1.peak_drift, r2.peak_drift);
                char msg[200];
                snprintf(msg, sizeof msg, "%2d pisos x %2d vanos, P = %2d: vibracion libre con u0, identica",
                         pisos, vanos, g_P);
                check(ok, msg);
            }
            sim_result_free(&r1); sim_result_free(&r2); mat_free(u0);
        }
        sim_result_free(&ref);
        mat_free(ag);
        building_free(b);
    }

    titulo("5) Reparto de los pisos entre los procesos");
    const int casos[][2] = {{200, 800}, {50, 200}, {16, 4}, {9, 3}};
    for (int c = 0; c < 4; c++) {
        Building *b = building_create(casos[c][0], casos[c][1], 2.0e4, 3.5e7, 1.0e8, 3.0);
        const int Ps[] = {1, 2, 3, 4, 9, 16};
        int ok = 1;
        double peor = 0.0;
        for (int z = 0; z < 6; z++) {
            const int P = Ps[z];
            int piso0[17];
            int ret = pisos_repartir(b, P, piso0);
            if (P > b->pisos) { ok &= ret == -1; continue; }
            ok &= ret == 0 && piso0[0] == 0 && piso0[P] == b->pisos;
            int maxnnz = 0;
            for (int r = 0; r < P; r++) {
                ok &= piso0[r + 1] > piso0[r];
                int nz = b->K->row_ptr[piso0[r + 1] * (b->vanos + 1)] - b->K->row_ptr[piso0[r] * (b->vanos + 1)];
                if (nz > maxnnz) maxnnz = nz;
            }
            double desb = maxnnz / ((double)b->K->nnz / P);   /* 1.0 = perfecto */
            if (desb > peor) peor = desb;
        }
        char msg[200];
        snprintf(msg, sizeof msg, "%3d pisos x %3d vanos con P = 1..16: sin huecos (desbalance max %.2f)",
                 casos[c][0], casos[c][1], peor);
        check(ok, msg);
        building_free(b);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_P);
    if (g_rank == 0) printf("=== Pruebas MPI (S9-S11) con %d proceso(s) ===\n", g_P);

    Malla m;
    if (malla_crear(MPI_COMM_WORLD, &m) == 0) {
        test_productos(&m);
        malla_liberar(&m);
    } else if (g_rank == 0) {
        printf("\n(P = %d no es un cuadrado perfecto: se saltan Cannon y SUMMA, que usan una malla q x q)\n", g_P);
    }
    test_simulacion();

    if (g_rank == 0) printf("\nResumen (P = %d): %d OK, %d FALLAS\n", g_P, n_ok, n_fail);
    MPI_Finalize();
    return n_fail ? 1 : 0;
}

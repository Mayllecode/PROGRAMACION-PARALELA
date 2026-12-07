/*
 * bench_mpi.c — Cannon vs SUMMA en el producto denso (semanas 9-10).
 *
 * Uso (un número de procesos por corrida; P = 1, 4, 9, 16):
 *   mpiexec -n 4 build\bench_mpi.exe --reps 5 --n 600,1200,1800 --csv results\s9_mpi_PC.csv
 *
 * Con P = 1 mide además el secuencial (matmul_ikj y matmul_blocked con
 * bloques de 64): T(1) = el más rápido de los dos, como en S7.
 *
 * Antes de medir, cada algoritmo se VERIFICA contra matmul_ikj (SUMMA
 * bit a bit, Cannon dentro de ε). Se mide solo el algoritmo, con los
 * bloques ya repartidos (repartir y juntar se hace una vez y no se cuenta).
 *
 * CSV (se agrega al archivo; la cabecera solo si es nuevo):
 *   fecha,host,algoritmo,n,P,q,rep,tiempo_s,t_comm_s,gflops,bytes,mensajes,verificado
 *   tiempo_s y t_comm_s: el MÁXIMO entre los procesos; bytes y mensajes: la SUMA.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "generators.h"
#include "par_mpi.h"
#include "seq.h"
#include "timer.h"
#include "verify.h"

static int g_rank = 0;

static void fila_csv(const char *csv, const char *alg, int n, int P, int q, int rep, double t, double tc,
                     double bytes, double msgs, int ok) {
    if (g_rank != 0) return;
    char host[MPI_MAX_PROCESSOR_NAME];
    int largo;
    MPI_Get_processor_name(host, &largo);
    char fecha[32];
    time_t ahora = time(NULL);
    strftime(fecha, sizeof fecha, "%Y-%m-%d %H:%M:%S", localtime(&ahora));
    const double gf = 2.0 * n * (double)n * n / t * 1e-9;
    FILE *f = NULL;
    if (csv) {
        FILE *r = fopen(csv, "r");
        int nuevo = r == NULL;
        if (r) fclose(r);
        f = fopen(csv, "a");
        if (f && nuevo) fprintf(f, "fecha,host,algoritmo,n,P,q,rep,tiempo_s,t_comm_s,gflops,bytes,mensajes,verificado\n");
    }
    FILE *dst = f ? f : stdout;
    fprintf(dst, "%s,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.0f,%.0f,%d\n", fecha, host, alg, n, P, q, rep, t, tc, gf,
            bytes, msgs, ok);
    if (f) fclose(f);
}

static int leer_lista(const char *s, int *out, int max) {
    int c = 0;
    while (*s && c < max) {
        char *fin;
        long v = strtol(s, &fin, 10);
        if (fin == s || v < 1) return 0;
        out[c++] = (int)v;
        s = *fin == ',' ? fin + 1 : fin;
    }
    return c;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int P;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int reps = 5, ns[16] = {600, 1200, 1800}, nn = 3;
    const char *csv = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) nn = leer_lista(argv[++i], ns, 16);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else {
            if (g_rank == 0) fprintf(stderr, "Uso: bench_mpi [--reps 5] [--n 600,1200,1800] [--csv archivo]\n");
            MPI_Finalize();
            return 1;
        }
    }
    if (reps < 1 || nn < 1) { MPI_Finalize(); return 1; }

    Malla m;
    if (malla_crear(MPI_COMM_WORLD, &m)) {
        if (g_rank == 0) fprintf(stderr, "P = %d no es un cuadrado perfecto (usar 1, 4, 9 o 16 procesos)\n", P);
        MPI_Finalize();
        return 1;
    }
    const int q = m.q;
    if (g_rank == 0) fprintf(stderr, "Cannon y SUMMA con P = %d (malla %d x %d), mediana de %d\n", P, q, q, reps);

    for (int z = 0; z < nn; z++) {
        const int n = ns[z], nb = n / q;
        if (n % q) {
            if (g_rank == 0) fprintf(stderr, "  n = %d no es multiplo de q = %d: se salta\n", n, q);
            continue;
        }
        Matrix *A = NULL, *B = NULL, *ref = NULL, *C = NULL;
        if (g_rank == 0) {
            A = gen_random(n, n, 1000 + n);
            B = gen_random(n, n, 2000 + n);
            ref = mat_alloc(n, n);
            C = mat_alloc(n, n);
            matmul_ikj(A, B, ref);                         /* referencia (sin medir) */
        }
        if (P == 1 && g_rank == 0) {                       /* T(1): los secuenciales */
            for (int rep = 1; rep <= reps; rep++) {
                double t = now_sec();
                matmul_ikj(A, B, C);
                t = now_sec() - t;
                fila_csv(csv, "seq_ikj", n, 1, 1, rep, t, 0, 0, 0, mat_equal_exact(ref, C));
                t = now_sec();
                matmul_blocked(A, B, C, 64);
                t = now_sec() - t;
                fila_csv(csv, "seq_blocked64", n, 1, 1, rep, t, 0, 0, 0, mat_compare(ref, C, VERIFY_EPS).ok);
            }
        }
        Matrix *a0 = mat_alloc(nb, nb), *b0 = mat_alloc(nb, nb);
        Matrix *a = mat_alloc(nb, nb), *b = mat_alloc(nb, nb), *c = mat_alloc(nb, nb);
        bloques_repartir(&m, A, n, a0);
        bloques_repartir(&m, B, n, b0);
        for (int cual = 0; cual < 2; cual++) {
            const char *alg = cual == 0 ? "cannon" : "summa";
            /* calentamiento + verificación */
            memcpy(a->data, a0->data, (size_t)nb * nb * sizeof(double));
            memcpy(b->data, b0->data, (size_t)nb * nb * sizeof(double));
            if (cual == 0) cannon(&m, a, b, c, NULL); else summa(&m, a, b, c, NULL);
            bloques_juntar(&m, c, n, C);
            int ok = 1;
            if (g_rank == 0) ok = cual == 1 ? mat_equal_exact(ref, C) : mat_compare(ref, C, VERIFY_EPS).ok;
            MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
            double tmed[64];
            for (int rep = 1; rep <= reps; rep++) {
                memcpy(a->data, a0->data, (size_t)nb * nb * sizeof(double));
                memcpy(b->data, b0->data, (size_t)nb * nb * sizeof(double));
                MpiStats st, tot;
                MPI_Barrier(MPI_COMM_WORLD);
                if (cual == 0) cannon(&m, a, b, c, &st); else summa(&m, a, b, c, &st);
                mpi_stats_reducir(MPI_COMM_WORLD, &st, &tot);
                fila_csv(csv, alg, n, P, q, rep, tot.t_total, tot.t_comm, tot.bytes, tot.mensajes, ok);
                if (rep <= 64) tmed[rep - 1] = tot.t_total;
            }
            if (g_rank == 0) {
                /* mediana para el resumen en pantalla */
                int r = reps < 64 ? reps : 64;
                for (int i = 1; i < r; i++)
                    for (int j = i; j > 0 && tmed[j - 1] > tmed[j]; j--) { double x = tmed[j]; tmed[j] = tmed[j - 1]; tmed[j - 1] = x; }
                double med = r % 2 ? tmed[r / 2] : 0.5 * (tmed[r / 2 - 1] + tmed[r / 2]);
                fprintf(stderr, "  n = %5d  %-6s  P = %2d  mediana %8.4f s  %6.2f GFLOP/s  %s\n", n, alg, P, med,
                        2.0 * n * (double)n * n / med * 1e-9, ok ? "verificado" : "VERIFICACION FALLIDA");
            }
        }
        mat_free(a0); mat_free(b0); mat_free(a); mat_free(b); mat_free(c);
        if (g_rank == 0) { mat_free(A); mat_free(B); mat_free(ref); mat_free(C); }
    }
    malla_liberar(&m);
    MPI_Finalize();
    return 0;
}

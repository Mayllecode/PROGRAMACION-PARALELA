/*
 * bench_sim_mpi.c — La simulación repartida POR PISOS con MPI (semana 11)
 * y el solapamiento de comunicación y cálculo (semana 13).
 *
 * Uso (un número de procesos por corrida):
 *   mpiexec -n 4 build\bench_sim_mpi.exe --reps 5 --pasos 400 --sismos 8 ^
 *           --edificios 20x50,50x200,100x400 --csv results\s11_sim_mpi_PC.csv
 *
 * Con P = 1 mide además el secuencial (sim_run + spmm_csr_rowinit, la T(1)
 * de S7). Cada versión se VERIFICA antes de medir: u y los picos tienen que
 * ser idénticos bit a bit a sim_run.
 *
 * CSV (se agrega al archivo; la cabecera solo si es nuevo):
 *   fecha,host,algoritmo,pisos,vanos,n,sismos,pasos,P,rep,tiempo_s,t_comm_s,bytes,mensajes,verificado
 *   algoritmo: sim_seq | pisos (Isend/Irecv y esperar) | pisos_solapado
 *   tiempo_s y t_comm_s: el MÁXIMO entre procesos; bytes y mensajes: la SUMA.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "building.h"
#include "ground_motion.h"
#include "par_mpi.h"
#include "seq.h"
#include "sim.h"
#include "verify.h"

#define PI 3.14159265358979323846

static int g_rank = 0;

static void fila_csv(const char *csv, const char *alg, const Building *b, int k, int pasos, int P, int rep,
                     double t, double tc, double bytes, double msgs, int ok) {
    if (g_rank != 0) return;
    char host[MPI_MAX_PROCESSOR_NAME];
    int largo;
    MPI_Get_processor_name(host, &largo);
    char fecha[32];
    time_t ahora = time(NULL);
    strftime(fecha, sizeof fecha, "%Y-%m-%d %H:%M:%S", localtime(&ahora));
    FILE *f = NULL;
    if (csv) {
        FILE *r = fopen(csv, "r");
        int nuevo = r == NULL;
        if (r) fclose(r);
        f = fopen(csv, "a");
        if (f && nuevo)
            fprintf(f, "fecha,host,algoritmo,pisos,vanos,n,sismos,pasos,P,rep,tiempo_s,t_comm_s,bytes,mensajes,verificado\n");
    }
    FILE *dst = f ? f : stdout;
    fprintf(dst, "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.0f,%.0f,%d\n", fecha, host, alg, b->pisos, b->vanos, b->n,
            k, pasos, P, rep, t, tc, bytes, msgs, ok);
    if (f) fclose(f);
}

static double mediana(double *v, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { double x = v[j]; v[j] = v[j - 1]; v[j - 1] = x; }
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int P;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int reps = 5, pasos = 400, k = 8;
    int ed[8][2] = {{20, 50}, {50, 200}, {100, 400}}, ned = 3;
    const char *csv = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pasos") && i + 1 < argc) pasos = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sismos") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--edificios") && i + 1 < argc) {
            const char *s = argv[++i];
            ned = 0;
            while (*s && ned < 8) {
                int p, v, used = 0;
                if (sscanf(s, "%dx%d%n", &p, &v, &used) != 2) break;
                ed[ned][0] = p; ed[ned][1] = v; ned++;
                s += used;
                if (*s == ',') s++;
            }
        } else {
            if (g_rank == 0)
                fprintf(stderr, "Uso: bench_sim_mpi [--reps 5] [--pasos 400] [--sismos 8] "
                                "[--edificios 20x50,50x200,100x400] [--csv archivo]\n");
            MPI_Finalize();
            return 1;
        }
    }
    if (reps < 1 || pasos < 1 || k < 1 || ned < 1 || reps > 64) { MPI_Finalize(); return 1; }
    if (g_rank == 0)
        fprintf(stderr, "Simulacion repartida por pisos: P = %d, %d pasos, %d sismos, mediana de %d\n", P, pasos, k, reps);

    double tt[64];
    for (int e = 0; e < ned; e++) {
        Building *b = building_create(ed[e][0], ed[e][1], 2.0e4, 3.5e7, 1.0e8, 3.0);
        if (P > b->pisos) {
            if (g_rank == 0) fprintf(stderr, "  %d x %d: mas procesos que pisos, se salta\n", ed[e][0], ed[e][1]);
            building_free(b);
            continue;
        }
        const double dt = 0.5 * sim_dt_critical(b->K, b->mass);
        const double alpha = 2.0 * 0.05 * (2.0 * PI / building_fundamental_period(b));
        Matrix *ag = mat_alloc(pasos, k);
        double *col = xcalloc((size_t)pasos, sizeof(double));
        for (int s = 0; s < k; s++) {
            ground_motion_synthetic(col, pasos, dt, 0.3 * G_ACCEL, 0.5 + 3.5 * s / (k > 1 ? k - 1 : 1));
            for (int t = 0; t < pasos; t++) M_AT(ag, t, s) = col[t];
        }
        free(col);
        SimConfig cfg = {dt, pasos, k, alpha, spmm_csr_rowinit, -1};
        SimResult ref;
        memset(&ref, 0, sizeof ref);
        if (g_rank == 0) {
            sim_run(b->K, b->mass, b->below, &cfg, ag, NULL, NULL, &ref);   /* referencia y calentamiento */
            if (P == 1) {
                for (int rep = 1; rep <= reps; rep++) {
                    SimResult r;
                    sim_run(b->K, b->mass, b->below, &cfg, ag, NULL, NULL, &r);
                    tt[rep - 1] = r.t_total;
                    fila_csv(csv, "sim_seq", b, k, pasos, 1, rep, r.t_total, 0, 0, 0,
                             mat_equal_exact(ref.u, r.u));
                    sim_result_free(&r);
                }
                fprintf(stderr, "  %3d x %3d (n = %6d)  sim_seq          P =  1  mediana %8.4f s\n", b->pisos,
                        b->vanos, b->n, mediana(tt, reps));
            }
        }
        for (int sol = 0; sol < 2; sol++) {
            const char *alg = sol ? "pisos_solapado" : "pisos";
            SimResult r;
            sim_run_mpi(MPI_COMM_WORLD, b, &cfg, ag, NULL, NULL, sol, &r, NULL);   /* calentamiento */
            int ok = 1;
            if (g_rank == 0)
                ok = mat_equal_exact(ref.u, r.u) && mat_equal_exact(ref.peak_u, r.peak_u) &&
                     mat_equal_exact(ref.peak_drift, r.peak_drift);
            MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
            sim_result_free(&r);
            double tcm[64];
            for (int rep = 1; rep <= reps; rep++) {
                MpiStats st, tot;
                MPI_Barrier(MPI_COMM_WORLD);
                sim_run_mpi(MPI_COMM_WORLD, b, &cfg, ag, NULL, NULL, sol, &r, &st);
                sim_result_free(&r);
                mpi_stats_reducir(MPI_COMM_WORLD, &st, &tot);
                fila_csv(csv, alg, b, k, pasos, P, rep, tot.t_total, tot.t_comm, tot.bytes, tot.mensajes, ok);
                tt[rep - 1] = tot.t_total;
                tcm[rep - 1] = tot.t_comm;
            }
            if (g_rank == 0)
                fprintf(stderr, "  %3d x %3d (n = %6d)  %-15s  P = %2d  mediana %8.4f s  (comunicacion %.4f s)  %s\n",
                        b->pisos, b->vanos, b->n, alg, P, mediana(tt, reps), mediana(tcm, reps),
                        ok ? "identico" : "DISTINTO AL SECUENCIAL");
        }
        sim_result_free(&ref);
        mat_free(ag);
        building_free(b);
    }
    MPI_Finalize();
    return 0;
}

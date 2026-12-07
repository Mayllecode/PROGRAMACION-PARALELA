/*
 * sismo_cpu.c — El MISMO cálculo de la demo MPI + CUDA, pero en la CPU:
 * secuencial y OpenMP (semana 14, "la escalera" del speedup).
 *
 * Es el escalón de abajo de la comparación del proyecto:
 *
 *     Secuencial (1 núcleo) -> OpenMP (p hilos) -> 1 GPU -> 2 GPUs -> ...
 *
 * Usa el mismo edificio, los mismos sismos, el mismo paso de tiempo y el
 * mismo resumen que apps/sismo_mpi_cuda.cu, y calcula la misma HUELLA: si
 * la huella de la CPU es igual a la de la GPU, dieron exactamente los
 * mismos números (edificio gigante con 32 sismos: 77F368DAB0E8D948).
 *
 *   secuencial: sim_run + spmm_csr_rowinit (la mejor T(1), ver GUIA_S7)
 *   omp:        sim_run_omp + spmm_csr_omp (todo el paso en paralelo)
 *
 * Uso:
 *   build\sismo_cpu.exe --pisos 200 --vanos 800 --sismos 32 --hilos 0,6,12 ^
 *                       --reps 3 --csv results\s14_cpu_PC.csv
 *   --hilos: lista; 0 = secuencial. --pasos N para una prueba corta.
 *
 * CSV (se agrega; cabecera solo si el archivo es nuevo):
 *   fecha,host,motor,hilos,pisos,vanos,nodos,sismos,pasos,rep,t_total_s,huella
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "building.h"
#include "ground_motion.h"
#include "par_omp.h"
#include "seq.h"
#include "sim.h"
#include "timer.h"

#define PI 3.14159265358979323846

/* Mismos parámetros que apps/sismo_mpi_cuda.cu y el VISUAL */
static const double MASA = 2.0e4, KC = 3.5e7, KB = 1.0e8, H = 3.0, ZETA = 0.05;

/* Igual que en sismo_mpi_cuda.cu */
typedef struct {
    double deriva_max, piso, techo_max, suma_deriva, suma_u;
} Resumen;

static double frecuencia(int s, int k) { return 0.5 + 3.5 * s / (k > 1 ? k - 1 : 1); }

static void resumir(const Building *b, const Matrix *pu, const Matrix *pd, Resumen *r) {
    const int n = b->n, W = b->vanos + 1, k = pu->cols;
    for (int j = 0; j < k; j++) {
        Resumen z = {0, 1, 0, 0, 0};
        for (int i = 0; i < n; i++) {
            double d = M_AT(pd, i, j), u = M_AT(pu, i, j);
            if (d > z.deriva_max) { z.deriva_max = d; z.piso = i / W + 1; }
            if (i >= n - W && u > z.techo_max) z.techo_max = u;
            z.suma_deriva += d;
            z.suma_u += u;
        }
        z.deriva_max /= b->h;
        r[j] = z;
    }
}

static unsigned long long huella(const Resumen *r, int k) {
    unsigned long long h = 1469598103934665603ULL;
    const unsigned char *p = (const unsigned char *)r;
    for (size_t t = 0; t < (size_t)k * sizeof(Resumen); t++) { h ^= p[t]; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char **argv) {
    int pisos = 200, vanos = 800, k = 32, pasos = 0, reps = 1;
    double duracion = 30.0;
    int hilos[16] = {0}, nh = 1;
    const char *csv = NULL, *esperada = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "Falta el valor de %s\n", a); return 1; }
        if (!strcmp(a, "--pisos")) pisos = atoi(v);
        else if (!strcmp(a, "--vanos")) vanos = atoi(v);
        else if (!strcmp(a, "--sismos")) k = atoi(v);
        else if (!strcmp(a, "--pasos")) pasos = atoi(v);
        else if (!strcmp(a, "--duracion")) duracion = atof(v);
        else if (!strcmp(a, "--reps")) reps = atoi(v);
        else if (!strcmp(a, "--csv")) csv = v;
        else if (!strcmp(a, "--huella")) esperada = v;
        else if (!strcmp(a, "--hilos")) {
            nh = 0;
            const char *s = v;
            while (*s && nh < 16) {
                char *fin;
                long x = strtol(s, &fin, 10);
                if (fin == s || x < 0) { fprintf(stderr, "--hilos: lista como 0,6,12\n"); return 1; }
                hilos[nh++] = (int)x;
                s = *fin == ',' ? fin + 1 : fin;
            }
        } else { fprintf(stderr, "Opcion desconocida: %s\n", a); return 1; }
        i++;
    }
    if (pisos < 1 || vanos < 0 || k < 1 || reps < 1 || nh < 1) { fprintf(stderr, "Valores no validos\n"); return 1; }
    omp_set_dynamic(0);

    Building *b = building_create(pisos, vanos, MASA, KC, KB, H);
    const double T1 = building_fundamental_period(b);
    const double alpha = 2.0 * ZETA * (2.0 * PI / T1);
    const double dt = 0.5 * sim_dt_critical(b->K, b->mass);
    const int N = pasos > 0 ? pasos : (int)(duracion / dt);
    Matrix *ag = mat_alloc(N, k);
    double *col = xcalloc((size_t)N, sizeof(double));
    for (int s = 0; s < k; s++) {
        ground_motion_synthetic(col, N, dt, 0.3 * G_ACCEL, frecuencia(s, k));
        for (int t = 0; t < N; t++) M_AT(ag, t, s) = col[t];
    }
    free(col);

    char host[256] = "PC";
    const char *cn = getenv("COMPUTERNAME");
    if (cn) snprintf(host, sizeof host, "%s", cn);
    printf("================ SISMO EN CPU (secuencial / OpenMP) ================\n");
    printf("Edificio %d pisos x %d vanos = %d nodos | %d sismos | %d pasos (%.0f s) | %d nucleos logicos\n",
           pisos, vanos, b->n, k, N, N * dt, omp_get_num_procs());
    fflush(stdout);

    Resumen *res = xcalloc((size_t)k, sizeof(Resumen));
    unsigned long long primera = 0;
    int distintas = 0;
    for (int h = 0; h < nh; h++) {
        const int p = hilos[h];
        const char *motor = p == 0 ? "secuencial" : "openmp";
        if (p > 0) omp_set_num_threads(p);
        for (int rep = 1; rep <= reps; rep++) {
            SimConfig cfg = {dt, N, k, alpha, p == 0 ? spmm_csr_rowinit : spmm_csr_omp, -1};
            SimResult r;
            double t = now_sec();
            int ret = p == 0 ? sim_run(b->K, b->mass, b->below, &cfg, ag, NULL, NULL, &r)
                             : sim_run_omp(b->K, b->mass, b->below, &cfg, ag, NULL, NULL, &r);
            t = now_sec() - t;
            if (ret) { fprintf(stderr, "ERROR en la simulacion\n"); return 1; }
            resumir(b, r.peak_u, r.peak_drift, res);
            unsigned long long hh = huella(res, k);
            if (h == 0 && rep == 1) primera = hh;
            if (hh != primera) distintas = 1;
            printf("%-10s %2d hilo(s)  rep %d: %8.2f s   huella %016llX\n", motor, p == 0 ? 1 : p, rep, t, hh);
            fflush(stdout);
            if (csv) {
                FILE *f = fopen(csv, "r");
                int nuevo = f == NULL;
                if (f) fclose(f);
                f = fopen(csv, "a");
                if (f) {
                    if (nuevo) fprintf(f, "fecha,host,motor,hilos,pisos,vanos,nodos,sismos,pasos,rep,t_total_s,huella\n");
                    char fecha[32];
                    time_t ahora = time(NULL);
                    strftime(fecha, sizeof fecha, "%Y-%m-%d %H:%M:%S", localtime(&ahora));
                    fprintf(f, "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.4f,%016llX\n", fecha, host, motor, p == 0 ? 1 : p,
                            pisos, vanos, b->n, k, N, rep, t, hh);
                    fclose(f);
                }
            }
            sim_result_free(&r);
        }
    }
    printf("%s\n", distintas ? "OJO: las huellas NO coinciden entre motores"
                             : "Todas las corridas dieron la MISMA huella (mismos numeros que la GPU si coincide con ella)");
    if (esperada) {
        char mia[32];
        snprintf(mia, sizeof mia, "%016llX", primera);
        int igual = !strcmp(mia, esperada);
        printf("Huella esperada (GPU) %s: %s\n", esperada, igual ? "IGUAL" : "DISTINTA");
        if (!igual) distintas = 1;
    }
    free(res);
    mat_free(ag);
    building_free(b);
    return distintas;
}

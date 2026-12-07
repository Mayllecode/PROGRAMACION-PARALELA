/*
 * test_cuda.cu — Verificación del simulador en la GPU (semanas 12-13).
 *
 * Criterio: la versión CUDA da EXACTAMENTE (bit a bit) lo mismo que el
 * secuencial sim_run + spmm_csr. Cada hilo de la GPU hace las mismas
 * operaciones y en el mismo orden, y se compila con -fmad=false.
 *
 * Grupos:
 *   1. Hay GPU y se puede usar
 *   2. Simulador completo: varios edificios y números de sismos (incluido
 *      un total de hilos que NO es múltiplo de 256: el último bloque sobra)
 *   3. Vibración libre con u0 y v0, sin sismo y sin deriva
 *   4. Avanzar de a pocos pasos (como el VISUAL) = avanzar todo de una vez
 *   5. EL REPARTO DE MPI: calcular los sismos en dos grupos separados (como
 *      dos PCs) da lo mismo que calcularlos todos juntos
 *   6. Errores de datos
 * Al final, una medición rápida: secuencial vs GPU.
 *
 * Uso: build\test_cuda.exe   (devuelve 0 si todo pasa, 1 si algo falla)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "par_cuda.h"

extern "C" {
#include "building.h"
#include "generators.h"
#include "ground_motion.h"
#include "seq.h"
#include "timer.h"
#include "verify.h"
}

#define PI 3.14159265358979323846

static int n_ok = 0, n_fail = 0;

static void check(int cond, const char *msg) {
    if (cond) { n_ok++;   printf("  [OK]    %s\n", msg); }
    else      { n_fail++; printf("  [FALLA] %s\n", msg); }
}

static int same_result(const SimResult *a, const SimResult *b, int n_hist) {
    if (!mat_equal_exact(a->u, b->u) || !mat_equal_exact(a->peak_u, b->peak_u) ||
        !mat_equal_exact(a->peak_drift, b->peak_drift)) return 0;
    if ((a->history == NULL) != (b->history == NULL)) return 0;
    if (a->history)
        for (int t = 0; t < n_hist; t++) if (a->history[t] != b->history[t]) return 0;
    return 1;
}

/* Un caso de prueba: edificio + k sismos sintéticos de 0.5 a 4 Hz */
typedef struct {
    Building *b;
    Matrix *ag;
    double dt, alpha;
    int N, k;
} Caso;

static Caso caso_crear(int pisos, int vanos, int k, int N) {
    Caso c;
    c.b = building_create(pisos, vanos, 2e4, 3.5e7, 1e8, 3.0);
    c.k = k; c.N = N;
    double T1 = building_fundamental_period(c.b);
    c.dt = 0.5 * sim_dt_critical(c.b->K, c.b->mass);
    c.alpha = 2.0 * 0.05 * (2.0 * PI / T1);
    c.ag = mat_alloc(N, k);
    double *col = (double *)xcalloc((size_t)N, sizeof(double));
    for (int s = 0; s < k; s++) {
        ground_motion_synthetic(col, N, c.dt, 0.3 * G_ACCEL, 0.5 + 3.5 * s / (k > 1 ? k - 1 : 1));
        for (int t = 0; t < N; t++) M_AT(c.ag, t, s) = col[t];
    }
    free(col);
    return c;
}

static void caso_liberar(Caso *c) { building_free(c->b); mat_free(c->ag); }

static GpuSimDatos datos_de(const Caso *c, const double *ag, int k, int rec) {
    GpuSimDatos d;
    memset(&d, 0, sizeof d);
    d.n = c->b->n; d.nnz = c->b->K->nnz; d.k = k; d.nsteps = c->N;
    d.row_ptr = c->b->K->row_ptr; d.col_idx = c->b->K->col_idx; d.val = c->b->K->val;
    d.mass = c->b->mass; d.below = c->b->below; d.ag = ag;
    d.dt = c->dt; d.alpha = c->alpha; d.record_node = rec;
    return d;
}

static int test_gpu(void) {
    printf("\n1) Hay GPU CUDA\n");
    int n = gpu_contar();
    char msg[200];
    snprintf(msg, sizeof msg, "cudaGetDeviceCount = %d %s", n, n > 0 ? "" : gpu_error());
    check(n > 0, msg);
    if (n <= 0) return 0;
    for (int d = 0; d < n; d++) {
        GpuInfo gi;
        if (gpu_info(d, &gi) == 0)
            printf("          GPU %d: %s, %d SM, ~%d nucleos CUDA, cc %d.%d, %.1f GB\n", d, gi.nombre,
                   gi.sm, gi.nucleos, gi.cc_major, gi.cc_minor, gi.memoria_gb);
    }
    return 1;
}

static void test_simulador(void) {
    printf("\n2) Simulador completo en la GPU = secuencial (u, picos, derivas, historia)\n");
    const int casos[][4] = {          /* pisos, vanos, sismos, pasos */
        {12, 5, 4, 800},              /* el de test_omp */
        {10, 4, 8, 600},              /* el "chico" del VISUAL */
        {7, 3, 3, 500},               /* 28 nodos x 3 = 84 hilos: menos que 1 bloque */
        {33, 20, 5, 300},             /* 693 x 5 = 3 465 hilos: no es múltiplo de 256 */
        {20, 50, 8, 300},             /* el "mediano" del VISUAL */
        {1, 1, 1, 200},               /* lo mínimo: 2 nodos, 1 sismo */
    };
    for (size_t t = 0; t < sizeof casos / sizeof casos[0]; t++) {
        Caso c = caso_crear(casos[t][0], casos[t][1], casos[t][2], casos[t][3]);
        const int roof = building_node(c.b, c.b->pisos, 0);
        SimConfig cfg = {c.dt, c.N, c.k, c.alpha, spmm_csr, roof};
        SimResult ref, r;
        sim_run(c.b->K, c.b->mass, c.b->below, &cfg, c.ag, NULL, NULL, &ref);
        int rc = sim_run_cuda(c.b->K, c.b->mass, c.b->below, &cfg, c.ag, NULL, NULL, &r);
        char msg[160];
        snprintf(msg, sizeof msg, "edificio %dx%d (%d nodos) x %d sismos, %d pasos: identico",
                 casos[t][0], casos[t][1], c.b->n, c.k, c.N);
        check(rc == 0 && same_result(&ref, &r, (c.N + 1) * c.k), msg);
        if (rc != 0) printf("          error: %s\n", gpu_error());
        sim_result_free(&ref);
        if (rc == 0) sim_result_free(&r);
        caso_liberar(&c);
    }
}

static void test_vibracion_libre(void) {
    printf("\n3) Vibracion libre con u0 y v0 (sin sismo, sin deriva, sin amortiguar)\n");
    Building *b = building_create(12, 5, 2e4, 3.5e7, 1e8, 3.0);
    double dt = 0.5 * sim_dt_critical(b->K, b->mass);
    Matrix *u0 = gen_random(b->n, 2, 41), *v0 = gen_random(b->n, 2, 42);
    SimConfig cfg = {dt, 300, 2, 0.0, spmm_csr, -1};
    SimResult ref, r;
    sim_run(b->K, b->mass, NULL, &cfg, NULL, u0, v0, &ref);
    int rc = sim_run_cuda(b->K, b->mass, NULL, &cfg, NULL, u0, v0, &r);
    check(rc == 0 && same_result(&ref, &r, 0), "vibracion libre: identico");
    sim_result_free(&ref);
    if (rc == 0) sim_result_free(&r);
    mat_free(u0); mat_free(v0); building_free(b);
}

static void test_de_a_pocos(void) {
    printf("\n4) Avanzar de a pocos pasos (como el VISUAL) = todo de una vez\n");
    Caso c = caso_crear(20, 50, 8, 457);
    GpuSimDatos d = datos_de(&c, c.ag->data, c.k, -1);
    GpuSim *g1 = gpu_crear(&d, 0), *g2 = gpu_crear(&d, 0);
    check(g1 && g2, "se crean dos simulaciones en la GPU");
    if (!g1 || !g2) { gpu_liberar(g1); gpu_liberar(g2); caso_liberar(&c); return; }
    gpu_avanzar(g1, c.N);
    const int trozos[] = {1, 2, 5, 10, 20, 7};
    int t = 0;
    while (gpu_paso(g2) < c.N) gpu_avanzar(g2, trozos[t++ % 6]);
    Matrix *a = mat_alloc(c.b->n, c.k), *b = mat_alloc(c.b->n, c.k);
    Matrix *pa = mat_alloc(c.b->n, c.k), *pb = mat_alloc(c.b->n, c.k);
    gpu_bajar(g1, a->data, NULL, pa->data);
    gpu_bajar(g2, b->data, NULL, pb->data);
    check(gpu_paso(g1) == c.N && gpu_paso(g2) == c.N, "las dos llegan al ultimo paso (y no lo pasan)");
    check(mat_equal_exact(a, b) && mat_equal_exact(pa, pb), "1, 2, 5, 10, 20, 7 pasos por llamada: identico");
    /* reiniciar y volver a correr da lo mismo */
    gpu_reiniciar(g2, NULL, NULL);
    gpu_avanzar(g2, c.N);
    gpu_bajar(g2, b->data, NULL, pb->data);
    check(mat_equal_exact(a, b) && mat_equal_exact(pa, pb), "gpu_reiniciar y correr de nuevo: identico");
    mat_free(a); mat_free(b); mat_free(pa); mat_free(pb);
    gpu_liberar(g1); gpu_liberar(g2); caso_liberar(&c);
}

/* Copia las columnas [s0, s1) de M (filas x k) a una matriz filas x (s1 - s0) */
static Matrix *columnas(const Matrix *M, int s0, int s1) {
    Matrix *R = mat_alloc(M->rows, s1 - s0);
    for (int i = 0; i < M->rows; i++)
        for (int s = s0; s < s1; s++) M_AT(R, i, s - s0) = M_AT(M, i, s);
    return R;
}

static void test_reparto_mpi(void) {
    printf("\n5) Reparto de MPI: los sismos en grupos separados (como en 2 o 3 PCs) = todos juntos\n");
    Caso c = caso_crear(30, 40, 10, 400);
    const int n = c.b->n;
    GpuSimDatos d = datos_de(&c, c.ag->data, c.k, -1);
    GpuSim *todo = gpu_crear(&d, 0);
    if (!todo) { check(0, gpu_error()); caso_liberar(&c); return; }
    gpu_avanzar(todo, c.N);
    Matrix *U = mat_alloc(n, c.k), *P = mat_alloc(n, c.k);
    gpu_bajar(todo, U->data, NULL, P->data);
    gpu_liberar(todo);

    const int cortes[][4] = {{0, 5, 10, -1}, {0, 3, 10, -1}, {0, 4, 7, 10}};   /* 2 PCs, 2 PCs disparejo, 3 PCs */
    const char *nombre[] = {"2 grupos de 5 sismos", "2 grupos de 3 y 7", "3 grupos de 4, 3 y 3"};
    for (int c2 = 0; c2 < 3; c2++) {
        int iguales = 1;
        for (int p = 0; p < 3 && cortes[c2][p + 1] > 0; p++) {
            int s0 = cortes[c2][p], s1 = cortes[c2][p + 1];
            Matrix *agp = columnas(c.ag, s0, s1);
            GpuSimDatos dp = datos_de(&c, agp->data, s1 - s0, -1);
            GpuSim *g = gpu_crear(&dp, 0);
            gpu_avanzar(g, c.N);
            Matrix *Up = mat_alloc(n, s1 - s0), *Pp = mat_alloc(n, s1 - s0);
            gpu_bajar(g, Up->data, NULL, Pp->data);
            Matrix *Ur = columnas(U, s0, s1), *Pr = columnas(P, s0, s1);
            iguales = iguales && mat_equal_exact(Up, Ur) && mat_equal_exact(Pp, Pr);
            mat_free(agp); mat_free(Up); mat_free(Pp); mat_free(Ur); mat_free(Pr);
            gpu_liberar(g);
        }
        char msg[120];
        snprintf(msg, sizeof msg, "%s: cada grupo da exactamente sus columnas", nombre[c2]);
        check(iguales, msg);
    }
    mat_free(U); mat_free(P); caso_liberar(&c);
}

static void test_errores(void) {
    printf("\n6) Errores de datos\n");
    Caso c = caso_crear(5, 2, 2, 50);
    SimConfig cfg = {c.dt, c.N, c.k, c.alpha, spmm_csr, -1};
    SimResult r;
    SimConfig mal = cfg; mal.k = 3;   /* ag tiene 2 columnas */
    check(sim_run_cuda(c.b->K, c.b->mass, c.b->below, &mal, c.ag, NULL, NULL, &r) == -1, "k distinto de las columnas de ag: -1");
    mal = cfg; mal.record_node = c.b->n;
    check(sim_run_cuda(c.b->K, c.b->mass, c.b->below, &mal, c.ag, NULL, NULL, &r) == -1, "nodo de historia fuera del edificio: -1");
    mal = cfg; mal.dt = 0.0;
    check(sim_run_cuda(c.b->K, c.b->mass, c.b->below, &mal, c.ag, NULL, NULL, &r) == -1, "dt = 0: -1");
    caso_liberar(&c);
}

static void medicion_rapida(void) {
    printf("\nMedicion rapida (informativa): 8 sismos, 400 pasos, secuencial vs GPU\n");
    printf("  %-22s %10s %12s %12s %9s\n", "edificio", "nodos", "secuencial", "GPU", "speedup");
    const int eds[][2] = {{10, 4}, {20, 50}, {50, 200}, {100, 400}, {200, 800}};
    const char *nom[] = {"chico 10x4", "mediano 20x50", "grande 50x200", "muy grande 100x400", "gigante 200x800"};
    for (int e = 0; e < 5; e++) {
        Caso c = caso_crear(eds[e][0], eds[e][1], 8, 400);
        SimConfig cfg = {c.dt, c.N, c.k, c.alpha, spmm_csr, -1};
        SimResult r;
        double t0 = now_sec();
        sim_run(c.b->K, c.b->mass, c.b->below, &cfg, c.ag, NULL, NULL, &r);
        double ts = now_sec() - t0;
        sim_result_free(&r);
        GpuSimDatos d = datos_de(&c, c.ag->data, c.k, -1);
        GpuSim *g = gpu_crear(&d, 0);
        gpu_avanzar(g, 20);              /* calentamiento */
        gpu_reiniciar(g, NULL, NULL);
        t0 = now_sec();
        gpu_avanzar(g, c.N);
        double tg = now_sec() - t0;
        gpu_liberar(g);
        printf("  %-22s %10d %10.4f s %10.4f s %8.1fx\n", nom[e], c.b->n, ts, tg, ts / tg);
        caso_liberar(&c);
    }
}

int main(void) {
    printf("=== test_cuda: simulador en la GPU contra el secuencial ===\n");
    if (test_gpu()) {
        test_simulador();
        test_vibracion_libre();
        test_de_a_pocos();
        test_reparto_mpi();
        test_errores();
    }
    printf("\nResumen: %d OK, %d FALLAS\n", n_ok, n_fail);
    if (n_fail == 0 && n_ok > 0) medicion_rapida();
    return n_fail == 0 && n_ok > 0 ? 0 : 1;
}

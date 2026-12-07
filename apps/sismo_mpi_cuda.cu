/*
 * sismo_mpi_cuda.cu — El simulador sísmico repartido entre VARIAS PCs con
 * GPU: MPI entre las PCs + CUDA dentro de cada una (semanas 12-13).
 *
 * EL REPARTO: por sismos (columnas de U).
 *   El producto del simulador es K·U, con U de n x k (una columna por
 *   sismo). Cada columna de K·U depende SOLO de la misma columna de U:
 *       (K·U)[:, s] = K · U[:, s]
 *   Así que si cada proceso tiene la matriz K completa y SUS columnas
 *   (sus sismos), puede avanzar los ~4 900 pasos del sismo sin hablar con
 *   nadie. Es la descomposición de C = A·B por columnas de B, con A (= K)
 *   replicada: cada proceso arma K él mismo (es barato y determinista).
 *
 *       PC 1 (rank 0, su GPU)          PC 2 (rank 1, su GPU)
 *       K completa + sismos 1..k/2     K completa + sismos k/2+1..k
 *       4 900 pasos en la GPU          4 900 pasos en la GPU
 *                 \                         /
 *                  MPI_Gather: un resumen por sismo (40 bytes) -> rank 0
 *
 *   ¿Por qué no repartir por pisos (filas de K)? Porque entonces cada paso
 *   necesita los desplazamientos del piso frontera del otro proceso: 4 900
 *   mensajes por sismo. Por Tailscale cada mensaje tarda ~130 ms: serían
 *   ~10 minutos solo esperando la red. Por sismos hay UN mensaje al final.
 *
 * Cada proceso usa la GPU de su PC (si en una PC hay 2 procesos y 1 GPU,
 * los dos la comparten y no se gana nada: el programa lo avisa).
 *
 * Uso (ver docs/GUIA_S12_MPI_CUDA.md):
 *   mpiexec -n 1 sismo_mpi_cuda.exe                       (1 PC, 1 GPU)
 *   mpiexec -hosts 2 PC1 1 PC2 1 -env MPICH_NETMASK 100.64.0.0/10 ^
 *           C:\sismo\sismo_mpi_cuda.exe                   (2 PCs, 2 GPUs)
 * Opciones: --pisos 200 --vanos 800 --sismos 32 --duracion 30 --pasos N
 *           --csv archivo.csv --etiqueta "texto" --estimar-cpu
 *           --prueba   (cada nodo verifica su GPU contra la CPU y termina)
 *
 * Las líneas que empiezan con @@ son para el VISUAL (tecla C).
 */
#include <cuda_runtime.h>
#include <mpi.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "par_cuda.h"

extern "C" {
#include "building.h"
#include "ground_motion.h"
#include "seq.h"
#include "timer.h"
#include "verify.h"
}

#define PI 3.14159265358979323846

/* printf + fflush: cada línea sale ENTERA y de inmediato. mpiexec junta la
 * salida de todos los procesos; sin esto las letras de dos procesos se
 * mezclan, y el VISUAL no vería el avance hasta el final. */
static void out(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    fflush(stdout);
}

/* Mismos parámetros que el VISUAL (visual/motor_c.c) y bench_sim_omp */
static const double MASA = 2.0e4, KC = 3.5e7, KB = 1.0e8, H = 3.0, ZETA = 0.05;

/* Lo que cada proceso le cuenta al rank 0 al final */
typedef struct {
    int rank, s0, s1, dev, comparte;
    char host[MPI_MAX_PROCESSOR_NAME];
    char gpu[128];
    double t_prep, t_subir, t_gpu, t_bajar, t_calc;
} InfoNodo;

/* Resumen de un sismo (lo único que viaja por la red) */
typedef struct {
    double deriva_max;   /* máxima deriva / altura de entrepiso (0.007 = 0.7 %) */
    double piso;         /* piso donde ocurre */
    double techo_max;    /* máximo desplazamiento del techo [m] */
    double suma_deriva;  /* Σ de los picos de deriva de todos los nodos (huella) */
    double suma_u;       /* Σ de los picos de |u| de todos los nodos (huella) */
} Resumen;
#define RES_DOUBLES 5

typedef struct {
    int pisos, vanos, sismos, pasos, prueba, estimar_cpu;
    double duracion;
    const char *csv, *etiqueta;
} Opciones;

static int g_rank = 0;

static void salir_error(const char *msg) {
    fprintf(stdout, "[Rank %d] ERROR: %s\n@@ERROR %d %s\n", g_rank, msg, g_rank, msg);
    fflush(stdout);
    MPI_Abort(MPI_COMM_WORLD, 2);
}

static Opciones leer_opciones(int argc, char **argv) {
    Opciones o = {200, 800, 32, 0, 0, 0, 30.0, NULL, ""};
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--pisos") && v) { o.pisos = atoi(v); i++; }
        else if (!strcmp(a, "--vanos") && v) { o.vanos = atoi(v); i++; }
        else if (!strcmp(a, "--sismos") && v) { o.sismos = atoi(v); i++; }
        else if (!strcmp(a, "--pasos") && v) { o.pasos = atoi(v); i++; }
        else if (!strcmp(a, "--duracion") && v) { o.duracion = atof(v); i++; }
        else if (!strcmp(a, "--csv") && v) { o.csv = v; i++; }
        else if (!strcmp(a, "--etiqueta") && v) { o.etiqueta = v; i++; }
        else if (!strcmp(a, "--prueba")) o.prueba = 1;
        else if (!strcmp(a, "--estimar-cpu")) o.estimar_cpu = 1;
        else {
            if (g_rank == 0) out("Opcion desconocida: %s\n", a);
            MPI_Finalize();
            exit(1);
        }
    }
    if (o.pisos < 1 || o.vanos < 0 || o.sismos < 1 || o.duracion <= 0.0) {
        if (g_rank == 0) out("Valores no validos (pisos >= 1, vanos >= 0, sismos >= 1)\n");
        MPI_Finalize();
        exit(1);
    }
    return o;
}

/* El edificio y su paso de tiempo: IGUALES en todos los procesos */
typedef struct {
    Building *b;
    double dt, alpha, T1;
    int nsteps;
} Modelo;

static Modelo modelo_crear(const Opciones *o) {
    Modelo m;
    m.b = building_create(o->pisos, o->vanos, MASA, KC, KB, H);
    m.T1 = building_fundamental_period(m.b);
    m.alpha = 2.0 * ZETA * (2.0 * PI / m.T1);
    m.dt = 0.5 * sim_dt_critical(m.b->K, m.b->mass);
    m.nsteps = o->pasos > 0 ? o->pasos : (int)(o->duracion / m.dt);
    return m;
}

static double frecuencia(int s, int k) { return 0.5 + 3.5 * s / (k > 1 ? k - 1 : 1); }

/* a_g de los sismos s0..s1-1 (nsteps x (s1 - s0)): cada proceso genera SOLO los suyos */
static double *sismos_locales(const Modelo *m, int s0, int s1, int k) {
    const int kl = s1 - s0, N = m->nsteps;
    double *ag = (double *)xcalloc((size_t)N * (kl > 0 ? kl : 1), sizeof(double));
    double *col = (double *)xcalloc((size_t)N, sizeof(double));
    for (int j = 0; j < kl; j++) {
        ground_motion_synthetic(col, N, m->dt, 0.3 * G_ACCEL, frecuencia(s0 + j, k));
        for (int t = 0; t < N; t++) ag[(size_t)t * kl + j] = col[t];
    }
    free(col);
    return ag;
}

static GpuSimDatos datos_gpu(const Modelo *m, const double *ag, int kl) {
    GpuSimDatos d;
    memset(&d, 0, sizeof d);
    d.n = m->b->n; d.nnz = m->b->K->nnz; d.k = kl; d.nsteps = m->nsteps;
    d.row_ptr = m->b->K->row_ptr; d.col_idx = m->b->K->col_idx; d.val = m->b->K->val;
    d.mass = m->b->mass; d.below = m->b->below; d.ag = ag;
    d.dt = m->dt; d.alpha = m->alpha; d.record_node = -1;
    return d;
}

static void resumir(const Modelo *m, const double *pu, const double *pd, int kl, Resumen *r) {
    const int n = m->b->n, W = m->b->vanos + 1;
    for (int j = 0; j < kl; j++) {
        Resumen z = {0, 1, 0, 0, 0};
        for (int i = 0; i < n; i++) {
            double d = pd[(size_t)i * kl + j], u = pu[(size_t)i * kl + j];
            if (d > z.deriva_max) { z.deriva_max = d; z.piso = i / W + 1; }
            if (i >= n - W && u > z.techo_max) z.techo_max = u;
            z.suma_deriva += d;
            z.suma_u += u;
        }
        z.deriva_max /= m->b->h;
        r[j] = z;
    }
}

/* Huella del resultado (FNV-1a de 64 bits sobre los bytes de los resúmenes):
 * si dos corridas dan la misma huella, dieron exactamente los mismos números. */
static unsigned long long huella(const Resumen *r, int k) {
    unsigned long long h = 1469598103934665603ULL;
    const unsigned char *p = (const unsigned char *)r;
    for (size_t t = 0; t < (size_t)k * sizeof(Resumen); t++) { h ^= p[t]; h *= 1099511628211ULL; }
    return h;
}

static void miles(char *out, size_t len, long long v) {
    char tmp[32];
    snprintf(tmp, sizeof tmp, "%lld", v);
    int L = (int)strlen(tmp), o = 0;
    for (int i = 0; i < L && o + 2 < (int)len; i++) {
        if (i > 0 && (L - i) % 3 == 0) out[o++] = ' ';
        out[o++] = tmp[i];
    }
    out[o] = '\0';
}

/* ---------------- --prueba: cada nodo verifica su GPU ---------------- */
static int prueba_nodo(int dev) {
    Opciones o = {20, 50, 8, 300, 0, 0, 30.0, NULL, ""};
    Modelo m = modelo_crear(&o);
    double *ag = sismos_locales(&m, 0, 8, 8);
    Matrix agM = {m.nsteps, 8, ag};
    SimConfig cfg = {m.dt, m.nsteps, 8, m.alpha, spmm_csr, -1};
    SimResult ref;
    sim_run(m.b->K, m.b->mass, m.b->below, &cfg, &agM, NULL, NULL, &ref);
    GpuSimDatos d = datos_gpu(&m, ag, 8);
    GpuSim *g = gpu_crear(&d, dev);
    int ok = 0;
    if (g && gpu_avanzar(g, m.nsteps) == m.nsteps) {
        Matrix *U = mat_alloc(m.b->n, 8), *P = mat_alloc(m.b->n, 8);
        gpu_bajar(g, U->data, NULL, P->data);
        ok = mat_equal_exact(U, ref.u) && mat_equal_exact(P, ref.peak_drift);
        mat_free(U); mat_free(P);
    }
    gpu_liberar(g);
    sim_result_free(&ref);
    free(ag);
    building_free(m.b);
    return ok;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif
    /* búfer grande + fflush en out(): una escritura por mensaje */
    setvbuf(stdout, NULL, _IOFBF, 1 << 16);
    MPI_Init(&argc, &argv);
    int P;
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const int rank = g_rank;
    Opciones o = leer_opciones(argc, argv);

    InfoNodo yo;
    memset(&yo, 0, sizeof yo);
    yo.rank = rank;
    int largo;
    MPI_Get_processor_name(yo.host, &largo);

    /* ¿Cuántos procesos hay en MI PC? (para usar GPUs distintas si hay varias) */
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int rank_local, procs_local;
    MPI_Comm_rank(local, &rank_local);
    MPI_Comm_size(local, &procs_local);
    MPI_Comm_free(&local);

    int ngpu = gpu_contar();
    if (ngpu <= 0) {
        char msg[300];
        snprintf(msg, sizeof msg, "%s no tiene GPU CUDA usable (%s)", yo.host, gpu_error());
        salir_error(msg);
    }
    yo.dev = rank_local % ngpu;
    yo.comparte = procs_local > ngpu;
    GpuInfo gi;
    gpu_info(yo.dev, &gi);
    snprintf(yo.gpu, sizeof yo.gpu, "%s", gi.nombre);
    /* Crear el contexto CUDA ANTES de medir (como MPI_Init: es costo de arranque) */
    if (cudaSetDevice(yo.dev) != cudaSuccess || cudaFree(0) != cudaSuccess)
        salir_error("no se pudo inicializar la GPU");

    if (o.prueba) {
        int ok = prueba_nodo(yo.dev);
        out("[Rank %d] %-18s GPU %d %s: %s\n", rank, yo.host, yo.dev, yo.gpu,
               ok ? "prueba OK (identico al secuencial)" : "PRUEBA FALLIDA");
        out("@@PRUEBA %d %d %s|%s\n", rank, ok, yo.host, yo.gpu);
        int todos = 0;
        MPI_Allreduce(&ok, &todos, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0) out("%s (%d proceso(s))\n", todos ? "TODOS LOS NODOS OK" : "ALGUN NODO FALLO", P);
        MPI_Finalize();
        return todos ? 0 : 1;
    }

    /* Reparto por bloques: el rank r se queda con los sismos [s0, s1) */
    const int K = o.sismos;
    yo.s0 = (int)((long long)K * rank / P);
    yo.s1 = (int)((long long)K * (rank + 1) / P);
    const int kl = yo.s1 - yo.s0;

    Modelo m0 = modelo_crear(&o);   /* solo para imprimir la cabecera */
    const int N = m0.nsteps, n = m0.b->n;
    if (rank == 0) {
        char sn[32], sh[32];
        miles(sn, sizeof sn, n);
        miles(sh, sizeof sh, (long long)n * K);
        out("================ SISMO PARALELO · MPI + CUDA ================\n");
        out("Edificio %d pisos x %d vanos = %s nodos | %d sismos (0.5 a 4 Hz) | %d pasos (%.0f s)\n",
               o.pisos, o.vanos, sn, K, N, N * m0.dt);
        out("Reparto por SISMOS (columnas de U): cada proceso arma K completa y calcula\n"
               "solo sus sismos en SU GPU, sin comunicarse durante los %d pasos.\n", N);
        out("Trabajo total por paso: %s hilos de GPU (nodo x sismo) | %d proceso(s)\n\n", sh, P);
        out("@@CONFIG %d %d %d %d %d %d %.6f\n", P, o.pisos, o.vanos, n, K, N, m0.dt);
    }
    building_free(m0.b);

    /* ================= desde aquí se mide ================= */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime(), t;

    Modelo m = modelo_crear(&o);                      /* K y masas: cada proceso las arma */
    double *ag = sismos_locales(&m, yo.s0, yo.s1, K); /* solo SUS sismos */
    yo.t_prep = MPI_Wtime() - t0;

    out("[Rank %d] %s · GPU %d %s · sismos %d-%d (%d)%s\n", rank, yo.host, yo.dev, yo.gpu,
           yo.s0 + 1, yo.s1, kl, yo.comparte ? " · OJO: comparte la GPU con otro proceso" : "");
    out("@@INICIO %d %d %d %d %d %s|%s\n", rank, yo.s0, yo.s1, yo.dev, yo.comparte, yo.host, yo.gpu);

    Resumen *mio = (Resumen *)xcalloc((size_t)(kl > 0 ? kl : 1), sizeof(Resumen));
    if (kl > 0) {
        t = MPI_Wtime();
        GpuSimDatos d = datos_gpu(&m, ag, kl);
        GpuSim *g = gpu_crear(&d, yo.dev);            /* sube K, masas y sismos a la GPU */
        if (!g) {
            char msg[600];
            snprintf(msg, sizeof msg, "GPU de %s: %s", yo.host, gpu_error());
            salir_error(msg);
        }
        yo.t_subir = MPI_Wtime() - t;

        t = MPI_Wtime();
        const int trozo = N / 40 > 0 ? N / 40 : 1;    /* avisar el avance ~40 veces */
        while (gpu_paso(g) < N) {
            if (gpu_avanzar(g, trozo) < 0) {
                char msg[600];
                snprintf(msg, sizeof msg, "GPU de %s: %s", yo.host, gpu_error());
                salir_error(msg);
            }
            out("@@PROG %d %d %d\n", rank, gpu_paso(g), N);
        }
        yo.t_gpu = MPI_Wtime() - t;

        t = MPI_Wtime();
        double *pu = (double *)xcalloc((size_t)n * kl, sizeof(double));
        double *pd = (double *)xcalloc((size_t)n * kl, sizeof(double));
        gpu_bajar(g, NULL, pu, pd);                    /* picos: GPU -> CPU */
        gpu_liberar(g);
        resumir(&m, pu, pd, kl, mio);
        free(pu); free(pd);
        yo.t_bajar = MPI_Wtime() - t;
    }
    yo.t_calc = MPI_Wtime() - t0;
    out("[Rank %d] %s terminó sus %d sismos: %.2f s de GPU (%.2f s en total)\n",
           rank, yo.host, kl, yo.t_gpu, yo.t_calc);

    /* La ÚNICA comunicación: cada proceso manda sus resúmenes al rank 0 */
    double t_gather0 = MPI_Wtime();
    int *cuentas = NULL, *despl = NULL;
    Resumen *todos = NULL;
    if (rank == 0) {
        cuentas = (int *)xcalloc((size_t)P, sizeof(int));
        despl = (int *)xcalloc((size_t)P, sizeof(int));
        for (int r = 0; r < P; r++) {
            int a = (int)((long long)K * r / P), b = (int)((long long)K * (r + 1) / P);
            cuentas[r] = (b - a) * RES_DOUBLES;
            despl[r] = a * RES_DOUBLES;
        }
        todos = (Resumen *)xcalloc((size_t)K, sizeof(Resumen));
    }
    MPI_Gatherv(mio, kl * RES_DOUBLES, MPI_DOUBLE, todos, cuentas, despl, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    InfoNodo *info = rank == 0 ? (InfoNodo *)xcalloc((size_t)P, sizeof(InfoNodo)) : NULL;
    MPI_Gather(&yo, (int)sizeof(InfoNodo), MPI_BYTE, info, (int)sizeof(InfoNodo), MPI_BYTE, 0, MPI_COMM_WORLD);
    double t_fin = MPI_Wtime();
    /* ================= hasta aquí se mide ================= */

    if (rank == 0) {
        const double t_total = t_fin - t0;
        double t_calc_max = 0, t_gpu_max = 0;
        int pcs = 0;
        for (int r = 0; r < P; r++) {
            if (info[r].t_calc > t_calc_max) t_calc_max = info[r].t_calc;
            if (info[r].t_gpu > t_gpu_max) t_gpu_max = info[r].t_gpu;
            int nueva = 1;
            for (int q = 0; q < r; q++) if (!strcmp(info[q].host, info[r].host)) nueva = 0;
            pcs += nueva;
        }
        double t_red = t_total - t_calc_max;           /* esperar la red + MPI_Gather */
        if (t_red < 0) t_red = 0;
        const double bytes = (double)K * sizeof(Resumen) + (double)P * sizeof(InfoNodo);
        int peor = 0;
        for (int s = 1; s < K; s++) if (todos[s].deriva_max > todos[peor].deriva_max) peor = s;
        unsigned long long hh = huella(todos, K);

        out("\n------------------- QUÉ HIZO CADA NODO -------------------\n");
        out("%-5s %-18s %-28s %-9s %8s %8s %8s %8s\n", "rank", "PC", "GPU", "sismos", "armar", "subir", "GPU", "bajar");
        for (int r = 0; r < P; r++) {
            char ss[24];
            snprintf(ss, sizeof ss, "%d-%d", info[r].s0 + 1, info[r].s1);
            out("%-5d %-18.18s %-28.28s %-9s %7.2fs %7.2fs %7.2fs %7.2fs\n", r, info[r].host, info[r].gpu, ss,
                   info[r].t_prep, info[r].t_subir, info[r].t_gpu, info[r].t_bajar);
            out("@@NODO %d %d %d %d %d %.6f %.6f %.6f %.6f %.6f %s|%s\n", r, info[r].s0, info[r].s1, info[r].dev,
                   info[r].comparte, info[r].t_prep, info[r].t_subir, info[r].t_gpu, info[r].t_bajar, info[r].t_calc,
                   info[r].host, info[r].gpu);
        }
        out("\nMPI_Gather: %.1f KB de resúmenes | red + espera: %.3f s\n", bytes / 1024.0, t_red);
        out("TIEMPO TOTAL: %.3f s   (%d proceso(s) en %d PC(s))\n", t_total, P, pcs);
        out("Sismo más dañino: #%d (%.2f Hz): deriva %.2f %% en el piso %d (límite E.030: 0.7 %%)\n",
               peor + 1, frecuencia(peor, K), todos[peor].deriva_max * 100, (int)todos[peor].piso);
        out("Huella del resultado: %016llX  (debe ser IGUAL con 1, 2 o más PCs)\n", hh);
        out("@@FIN %d %d %.6f %.6f %.6f %.6f %016llX %d %.6f %d %.0f\n", P, pcs, t_total, t_calc_max, t_gpu_max,
               t_red, hh, peor, todos[peor].deriva_max, (int)todos[peor].piso, bytes);

        if (o.estimar_cpu) {   /* fuera de la medición: cuánto tardaría 1 núcleo de CPU */
            const int kk = K < 8 ? K : 8, pasos = N < 40 ? N : 40;
            double *agc = sismos_locales(&m, 0, kk, K);
            Matrix agM = {N, kk, agc};
            SimConfig cfg = {m.dt, pasos, kk, m.alpha, spmm_csr, -1};
            SimResult r;
            double tc = now_sec();
            sim_run(m.b->K, m.b->mass, m.b->below, &cfg, &agM, NULL, NULL, &r);
            tc = (now_sec() - tc) * ((double)K / kk) * ((double)N / pasos);
            sim_result_free(&r);
            free(agc);
            out("Secuencial en 1 núcleo de CPU (ESTIMADO con %d pasos): %.1f s\n", pasos, tc);
            out("@@CPU %.6f\n", tc);
        }

        if (o.csv) {
            /* S14: se agregaron al final 3 columnas con el desglose (máximo entre
             * los nodos): armar K y sismos, subir a la GPU, bajar los picos. Si el
             * archivo ya existe con la cabecera vieja (15 columnas), se sigue
             * escribiendo en el formato viejo para no mezclar. */
            FILE *f = fopen(o.csv, "r");
            int nuevo = f == NULL, desglose = 1;
            if (f) {
                char cab[512] = "";
                if (!fgets(cab, sizeof cab, f) || !strstr(cab, "t_subir")) desglose = 0;
                fclose(f);
            }
            f = fopen(o.csv, "a");
            if (f) {
                if (nuevo) fprintf(f, "fecha,etiqueta,procesos,pcs,hosts,pisos,vanos,nodos,sismos,pasos,"
                                      "t_total_s,t_calc_max_s,t_gpu_max_s,t_red_s,huella,"
                                      "t_armar_max_s,t_subir_max_s,t_bajar_max_s\n");
                char fecha[32];
                time_t ahora = time(NULL);
                strftime(fecha, sizeof fecha, "%Y-%m-%d %H:%M:%S", localtime(&ahora));
                fprintf(f, "%s,%s,%d,%d,", fecha, o.etiqueta, P, pcs);
                for (int r = 0; r < P; r++) fprintf(f, "%s%s", r ? " " : "", info[r].host);
                fprintf(f, ",%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%016llX", o.pisos, o.vanos, n, K, N,
                        t_total, t_calc_max, t_gpu_max, t_red, hh);
                if (desglose) {
                    double ta = 0, ts = 0, tb = 0;
                    for (int r = 0; r < P; r++) {
                        if (info[r].t_prep > ta) ta = info[r].t_prep;
                        if (info[r].t_subir > ts) ts = info[r].t_subir;
                        if (info[r].t_bajar > tb) tb = info[r].t_bajar;
                    }
                    fprintf(f, ",%.4f,%.4f,%.4f", ta, ts, tb);
                }
                fprintf(f, "\n");
                fclose(f);
            }
        }
        free(cuentas); free(despl); free(todos); free(info);
    }
    free(mio);
    free(ag);
    building_free(m.b);
    MPI_Finalize();
    return 0;
}

/*
 * par_mpi.h — Memoria distribuida con MPI (semanas 9 a 11).
 *
 * Dos partes:
 *
 * 1. EL PRODUCTO DENSO C = A·B (S9-S10), con los dos algoritmos clásicos
 *    sobre una malla q x q de procesos (P = q² procesos):
 *
 *      Cannon  Cada proceso (i, j) tiene un bloque de A, de B y de C.
 *              Primero se "tuercen" los bloques (la fila i de A se corre i
 *              lugares a la izquierda, la columna j de B se corre j lugares
 *              hacia arriba) y después, q veces: multiplicar los bloques
 *              que se tienen y correr A uno a la izquierda y B uno arriba.
 *              Solo mensajes entre vecinos (MPI_Sendrecv_replace).
 *
 *      SUMMA   En el paso t (t = 0..q-1) el proceso de la columna t manda
 *              su bloque de A a toda su fila y el de la fila t manda su
 *              bloque de B a toda su columna (MPI_Bcast en comunicadores
 *              de fila y de columna). Cada proceso acumula A(i,t)·B(t,j).
 *              Suma los bloques en el MISMO orden que el secuencial
 *              (t = 0, 1, ...): por eso da idéntico bit a bit a matmul_ikj.
 *              Cannon suma en otro orden (empieza en t = i + j) y solo
 *              coincide dentro de la tolerancia ε de verify.h.
 *
 *    Los dos cuentan lo que RECIBE cada proceso (bytes y mensajes) y el
 *    tiempo que pasa dentro de las llamadas de comunicación.
 *
 * 2. LA SIMULACIÓN REPARTIDA POR PISOS (S11): cada proceso avanza en el
 *    tiempo SUS pisos del edificio (un bloque de filas de K, balanceado por
 *    número de no nulos) y en cada paso intercambia con sus vecinos el piso
 *    de frontera ("halo"): el de abajo lo necesita para K·U y para la
 *    deriva, el de arriba para K·U.
 *
 *        proceso 2   pisos 9..12    | halo: piso 8 (de abajo)
 *        proceso 1   pisos 5..8     | halo: pisos 4 y 9
 *        proceso 0   pisos 1..4     | halo: piso 5 (de arriba)
 *
 *    Con solapar = 1 se hace como pide S13: se mandan los halos sin
 *    esperar (MPI_Isend / MPI_Irecv), se calcula el INTERIOR mientras
 *    viajan y al final los pisos de frontera.
 *
 *    Mismo resultado bit a bit que sim_run (cada fila hace las mismas
 *    operaciones en el mismo orden). Es el reparto que NO se usó con 2 PCs
 *    (ver apps/sismo_mpi_cuda.cu): necesita un mensaje por paso y por
 *    vecino; por Tailscale (~130 ms por mensaje) eso son minutos de espera.
 *    Aquí se mide su costo real en una PC y se proyecta a la red.
 */
#ifndef PAR_MPI_H
#define PAR_MPI_H

#include <mpi.h>

#include "building.h"
#include "matrix.h"
#include "sim.h"

/* Lo que mide cada proceso. Para el total del grupo: MAX de los tiempos y
 * SUMA de bytes y mensajes (mpi_stats_reducir). */
typedef struct {
    double t_total;    /* segundos del algoritmo (cálculo + comunicación) */
    double t_comm;     /* segundos dentro de las llamadas de comunicación */
    double bytes;      /* bytes que RECIBIÓ este proceso */
    double mensajes;   /* mensajes que recibió este proceso */
} MpiStats;

/* Reduce al rank 0 de comm: tiempos = máximo; bytes y mensajes = suma */
void mpi_stats_reducir(MPI_Comm comm, const MpiStats *mio, MpiStats *total);

/* ---------------------------- Malla q x q ---------------------------- */
typedef struct {
    MPI_Comm cart;           /* malla 2D periódica (para Cannon) */
    MPI_Comm fila, col;      /* comunicadores de fila y de columna (para SUMMA) */
    int q, mi_fila, mi_col;  /* lado de la malla y mis coordenadas */
    int rank, P;
} Malla;

/* Arma la malla q x q con todos los procesos de comm. Devuelve -1 (y no
 * crea nada) si P no es un cuadrado perfecto (1, 4, 9, 16, ...). */
int malla_crear(MPI_Comm comm, Malla *m);
void malla_liberar(Malla *m);

/* El rank 0 de la malla tiene la matriz global G (n x n); cada proceso
 * recibe su bloque (n/q x n/q) en `bloque` (ya reservado). n % q == 0. */
int bloques_repartir(const Malla *m, const Matrix *G, int n, Matrix *bloque);
/* Lo contrario: junta los bloques en G (n x n) en el rank 0. */
int bloques_juntar(const Malla *m, const Matrix *bloque, int n, Matrix *G);

/* C = A·B. Cada proceso pasa SUS bloques (los que le dio bloques_repartir).
 * Cannon cambia A y B (los rota); SUMMA no. Devuelve 0 o -1. */
int cannon(const Malla *m, Matrix *A, Matrix *B, Matrix *C, MpiStats *st);
int summa(const Malla *m, const Matrix *A, const Matrix *B, Matrix *C, MpiStats *st);

/* C += A·B (orden i-k-j, como matmul_ikj pero sin poner C en cero) */
void bloque_acumular(const Matrix *A, const Matrix *B, Matrix *C);

/* ---------------------- Simulación por pisos ---------------------- */

/* Reparto de los pisos entre P procesos, balanceado por no nulos de K:
 * el proceso r se queda con los pisos [piso0[r], piso0[r+1]) (base 0).
 * piso0 tiene P + 1 elementos. Devuelve -1 si hay más procesos que pisos. */
int pisos_repartir(const Building *b, int P, int *piso0);

/* Como sim_run, pero repartido por pisos entre los procesos de comm.
 * TODOS los procesos pasan el mismo edificio, la misma configuración y los
 * mismos sismos (cfg->spmm y cfg->record_node no se usan).
 * u0, v0: NULL = reposo (o la matriz global n x k, igual en todos).
 * Al terminar, el rank 0 recibe en res la respuesta GLOBAL (u, peak_u,
 * peak_drift, t_total); en los demás res queda vacío.
 * st: lo medido por ESTE proceso (puede ser NULL). Devuelve 0 o -1. */
int sim_run_mpi(MPI_Comm comm, const Building *b, const SimConfig *cfg, const Matrix *ag,
                const Matrix *u0, const Matrix *v0, int solapar, SimResult *res, MpiStats *st);

#endif

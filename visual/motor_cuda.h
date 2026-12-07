/*
 * motor_cuda.h — El motor CUDA del programa visual.
 *
 * El código de la GPU (src/cuda/gpu_sim.cu) se compila con nvcc en
 * build\sismo_cuda.dll (compilar_cuda.bat). El VISUAL lo carga al arrancar
 * con LoadLibrary: si la DLL o la GPU no están, el programa funciona igual
 * con los otros 3 motores y muestra por qué falta CUDA.
 */
#ifndef MOTOR_CUDA_H
#define MOTOR_CUDA_H

#include "motor_c.h"

#define PAR_CUDA_SOLO_GPU
#include "par_cuda.h"

/* 1 si la DLL se cargó y hay GPU; si no, 0 y mcu_mensaje() dice por qué */
int mcu_cargar(void);
const char *mcu_mensaje(void);
const GpuInfo *mcu_info(void);

typedef struct {
    GpuSim *g;
    const Esc *e;
    double *U, *pd;    /* copias en la CPU para dibujar y comparar: n x k */
    int paso;
} MotorCU;

MotorCU *mcu_crear(const Esc *e);           /* NULL si falla (ver mcu_mensaje) */
void mcu_reiniciar(MotorCU *m);
double mcu_avanzar(MotorCU *m, int pasos);  /* segundos de GPU (sin contar la copia para dibujar) */
void mcu_liberar(MotorCU *m);

#endif

// motor_cuda.go — El 4.º motor: el simulador en la GPU (CUDA).
//
// Los cálculos los hace la DLL compilada con nvcc (src/cuda/gpu_sim.cu):
// un hilo de GPU por cada (nodo, sismo), 3 kernels por paso. Aquí solo se
// lanza y se trae U a la CPU para dibujar el edificio y comparar.
package main

/*
#cgo linux LDFLAGS: -ldl
#include "motor_cuda.h"
*/
import "C"

import "unsafe"

// InfoGPU: lo que se muestra de la tarjeta
type InfoGPU struct {
	Nombre      string
	SM, Nucleos int
	MemoriaGB   float64
}

// CargarCUDA: true si hay DLL y GPU. Si no, el mensaje dice por qué.
func CargarCUDA() (bool, string, InfoGPU) {
	ok := C.mcu_cargar() != 0
	if !ok {
		return false, C.GoString(C.mcu_mensaje()), InfoGPU{}
	}
	gi := C.mcu_info()
	return true, "", InfoGPU{C.GoString(&gi.nombre[0]), int(gi.sm), int(gi.nucleos), float64(gi.memoria_gb)}
}

type MotorCUDA struct {
	c *C.MotorCU
	e *Escenario
}

// NuevoMotorCUDA: nil y el motivo si no se pudo (sin DLL, sin GPU o sin memoria)
func NuevoMotorCUDA(e *Escenario) (*MotorCUDA, string) {
	c := C.mcu_crear(e.c)
	if c == nil {
		return nil, C.GoString(C.mcu_mensaje())
	}
	return &MotorCUDA{c: c, e: e}, ""
}

func (m *MotorCUDA) Reiniciar()                { C.mcu_reiniciar(m.c) }
func (m *MotorCUDA) Avanzar(pasos int) float64 { return float64(C.mcu_avanzar(m.c, C.int(pasos))) }
func (m *MotorCUDA) Paso() int                 { return int(m.c.paso) }
func (m *MotorCUDA) Liberar()                  { C.mcu_liberar(m.c) }

func (m *MotorCUDA) U() []float64 {
	return unsafe.Slice((*float64)(unsafe.Pointer(m.c.U)), m.e.N*m.e.K)
}

func (m *MotorCUDA) PicoDeriva() []float64 {
	return unsafe.Slice((*float64)(unsafe.Pointer(m.c.pd)), m.e.N*m.e.K)
}

// HilosPorBloque: como HILOS_POR_BLOQUE en gpu_sim.cu (para la vista HILOS)
const HilosPorBloque = 256

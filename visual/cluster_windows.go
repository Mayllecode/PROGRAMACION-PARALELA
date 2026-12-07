//go:build windows

package main

import (
	"os/exec"
	"syscall"
)

// ocultarVentana: mpiexec corre en una consola PROPIA y OCULTA. Así no
// escribe encima de la pantalla del VISUAL (su salida llega por la tubería).
// Ojo: sin consola (CREATE_NO_WINDOW) el smpd de MS-MPI rechaza la conexión
// con "Failed to connect to SMPD Manager Instance error 5"; con una consola
// oculta funciona igual que escrito a mano.
func ocultarVentana(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x00000010} // CREATE_NEW_CONSOLE
}

# bin/ · El programa VISUAL ya compilado (Windows 10/11, 64 bits)

Para ver la demo sin instalar compiladores. Los dos archivos tienen que estar **en la misma
carpeta**.

| Archivo | Qué es |
|---|---|
| `sismo_visual.exe` | el VISUAL: el edificio animado y la carrera Secuencial vs OpenMP vs Go vs CUDA |
| `sismo_cuda.dll` | el motor CUDA (la GPU). Funciona con GPUs NVIDIA GTX 10xx o más nuevas |
| `abrir_visual.bat` | lo abre con la consola en UTF-8, para que se vean los acentos |

**Cómo usarlo:** doble clic en `abrir_visual.bat` y maximizar la ventana.

- **Sin GPU NVIDIA** funciona igual con los otros 3 motores (Secuencial, OpenMP y Go); el motor
  CUDA dice que no hay GPU.
- Con GPU NVIDIA, el driver tiene que ser reciente (el programa usa CUDA 12.9).

**Teclas:** Espacio pausa · N un paso · 1-8 sismo · E edificio · M motor · V vista daño/hilos ·
+/- hilos · ←/→ velocidad · B medir · C varias PCs · H ayuda · Q salir.

**El panel C (MPI + CUDA)** necesita además MS-MPI instalado y `sismo_mpi_cuda.exe` en esta misma
carpeta, que se compila con `compilar_cuda.bat`. Para la opción [3] (varias PCs), seguir
`cluster/LEEME_NODO.md`.

Para compilarlo desde el código: `VISUAL.bat` en la carpeta principal (necesita Go, gcc de
WinLibs y, para la DLL, CUDA 12.9 + Visual Studio).

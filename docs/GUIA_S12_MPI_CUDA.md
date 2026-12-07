# S12-S13 · MPI + CUDA: el simulador en varias PCs con GPU

## 1. Qué se hizo
| Archivo | Qué es |
|---|---|
| `include/par_cuda.h`, `src/cuda/gpu_sim.cu` | El simulador en la GPU: **1 hilo por (nodo, sismo)**, 3 kernels por paso (`kernel_mover` → `kernel_picos` → `kernel_KU`). Los datos se suben una vez y no salen de la GPU. |
| `src/cuda/sim_cuda.cu` | `sim_run_cuda`: misma firma y **mismo resultado bit a bit** que `sim_run` (se compila con `-fmad=false`). |
| `tests/test_cuda.cu` | 18 pruebas: GPU = secuencial en 6 edificios, vibración libre, avanzar de a pocos pasos, y **el reparto de MPI** (sismos en 2 o 3 grupos = todos juntos). |
| `apps/sismo_mpi_cuda.cu` | El programa **MPI + CUDA**: reparte los sismos entre los procesos; cada uno usa la GPU de su PC. |
| `visual/motor_cuda.*`, `visual/cluster.go` | VISUAL: 4.º motor **CUDA (GPU)** en la carrera y la tecla **[C]**, que abre el panel "varias PCs". |
| Edificio **gigante** 200×800 | 160 200 nodos (4 veces el "muy grande"): así la diferencia entre 1 y 2 GPUs se ve clara. |
| `compilar_cuda.bat` | Compila `test_cuda.exe`, `sismo_mpi_cuda.exe` y `sismo_cuda.dll` (`rapido` = solo sm_75). |

## 2. La idea (para explicarla)
- En el simulador, U es n × k: **una columna por sismo**, y `(K·U)[:, s] = K·U[:, s]`. Cada sismo avanza sin necesitar a los otros.
- Por eso **se reparte por sismos (columnas de U)**: cada PC arma K completa (es barato) y calcula SOLO sus sismos en SU GPU. Durante los ~4 900 pasos **no hay comunicación**; al final, **un solo `MPI_Gather`** de unos pocos KB con el resumen de cada sismo.
- ¿Por qué no por pisos (filas de K)? Porque cada paso necesitaría los desplazamientos del piso frontera de la otra PC: 4 900 mensajes × ~130 ms por Tailscale ≈ **10 minutos solo esperando la red**. Ese fue el problema del LLM (el Allgather era el 97–99 % del tiempo).
- **2 procesos en 1 GPU no aceleran** (se reparten la misma tarjeta). Lo que acelera es **otra GPU**, es decir, otra PC.
- La **huella** (hash de los resultados) sale igual con 1 o 2 PCs: el reparto no cambia ni un bit.

## 3. Resultados medidos (26/11/2026, clúster REAL: DESKTOP-R3PLOD9 + Memo, 2 × GTX 1660 SUPER, Tailscale)
Edificio gigante (160 200 nodos), 32 sismos, 4 929 pasos (30 s de sismo), panel [C] del VISUAL:

| Configuración | Tiempo | Speedup vs 1 GPU | Speedup vs Secuencial | Resultado |
|---|---|---|---|---|
| Secuencial, 1 núcleo de CPU (estimado) | ≈ 3.2 min | — | 1× | — |
| 1 PC · 1 GPU | 13.78 s | 1.00× | 14× | referencia |
| 1 PC · 2 procesos, 1 GPU | 13.86 s | 0.99× (no mejora) | 14× | ✓ idéntico |
| **2 PCs · 2 GPUs** | **6.95 s** | **1.98×** | **27×** | ✓ idéntico |

Con 2 PCs, cada GPU tardó 6.5–6.9 s con sus 16 sismos y por la red solo viajó 1.9 KB al final. La escala es lineal: 16 sismos 6.8 s, 32 sismos 13.5 s, 64 sismos 28.3 s. En la carrera del VISUAL (8 sismos) CUDA sale ~2–3× más rápido que el Secuencial, porque ahí la GPU trabaja a ratos (5 pasos por cuadro); sin pausas rinde ~14×. En el edificio chico **pierde** (lanzar kernels cuesta más que la cuenta). Eso también es didáctico.

**Importante:** el VISUAL debe abrirse desde la ventana de `oso` (`whoami` → `desktop-r3plod9\oso`). Si no, [3] da "Failed to connect to SMPD Manager Instance error 5".

## 4. Compilar y probar (solo en esta PC)
```
compilar_cuda.bat rapido        (o sin "rapido": sm_61/75/86/89, para cualquier GPU)
build\test_cuda.exe             -> "Resumen: 18 OK, 0 FALLAS"
mpiexec -n 2 build\sismo_mpi_cuda.exe --prueba     -> TODOS LOS NODOS OK
```
El VISUAL se recompila con `VISUAL.bat` (si falta `build\sismo_cuda.dll`, llama a `compilar_cuda.bat rapido`). Para la expo se usa la copia en **`C:\sismo`** (VISUAL + DLL + programa MPI + `cluster.txt`).

## 5. El día de la exposición
**Memo** (pasos en [`cluster/LEEME_NODO.md`](../cluster/LEEME_NODO.md)): `C:\sismo\sismo_mpi_cuda.exe` copiado, firewall abierto, `probar_nodo.bat` OK, Tailscale conectado y **`smpd -d` abierto como oso**.

**Tu PC:**
1. Una vez, como administrador: `C:\sismo\abrir_firewall.bat` (agrega la regla del programa nuevo).
2. Ventana A: `runas /user:%COMPUTERNAME%\oso cmd` y luego `smpd -d` (no tocar).
3. Ventana B: otra `runas /user:%COMPUTERNAME%\oso cmd`. Prueba la conexión:
   `mpiexec -hosts 2 DESKTOP-R3PLOD9 1 100.106.207.1 1 -env MPICH_NETMASK 100.64.0.0/10 C:\sismo\sismo_mpi_cuda.exe --prueba`
   Debe salir "TODOS LOS NODOS OK (2 proceso(s))" con las 2 PCs.
4. En la misma ventana B, **maximizada**: `C:\sismo\VISUAL_CLUSTER.bat`.
   - Muestra la carrera con los 4 motores (edificio gigante con **[E]**, **[M]** hasta CUDA, **[V]** para ver los bloques de hilos de la GPU).
   - Pulsa **[C]** y luego **[A]**: corre [1] 1 PC·1 GPU, [2] 2 procesos en 1 GPU y [3] 2 PCs·2 GPUs. Verás las 2 PCs, la barra de avance de cada GPU, los tiempos, el speedup y "✓ idéntico".
   - Con **[+/-]** cambias el número de sismos (más sismos = más trabajo por GPU = speedup más cerca de 2×).

Si [3] falla, el panel muestra el error y qué revisar: Tailscale, `smpd -d` como oso en las 2 PCs, el VISUAL abierto desde la ventana de oso, `C:\sismo` en las 2 PCs y el firewall. Los resultados se guardan en `C:\sismo\resultados_cluster.csv`.

**Sin el VISUAL** (en la ventana B):
```
mpiexec -n 1 C:\sismo\sismo_mpi_cuda.exe --sismos 32 --estimar-cpu
mpiexec -hosts 2 DESKTOP-R3PLOD9 1 100.106.207.1 1 -env MPICH_NETMASK 100.64.0.0/10 -wdir C:\sismo C:\sismo\sismo_mpi_cuda.exe --sismos 32
```
Cada corrida imprime qué hizo cada nodo (sismos, tiempo de GPU), el tiempo total y la huella.

## 6. Después de la exposición
En las 2 PCs, como administrador: `C:\sismo\cerrar_firewall.bat` y lo pendiente del LLM (borrar la cuenta `oso`, `MPIEXEC_DISABLE_KERB` y `cerrar_firewall.bat` de `C:\llm`).

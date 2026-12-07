# S9-S11 · Memoria distribuida con MPI (Cannon, SUMMA y la simulación por pisos)

Hito **H3** del cronograma: *"Cannon y SUMMA verificados; la simulación con MPI da los mismos
desplazamientos que la secuencial con 1, 4, 9 y 16 procesos"*. Todo corre en **una PC** con
`mpiexec -n P` (los procesos se comunican por memoria compartida). Las mediciones están en
[`GUIA_S14_METRICAS.md`](GUIA_S14_METRICAS.md) (`medir_s14.bat mpi`).

## 1. Qué se hizo

| Archivo | Qué es |
|---|---|
| `include/par_mpi.h` | La API: malla q × q, Cannon, SUMMA, reparto de pisos y `sim_run_mpi`. |
| `src/mpi/matmul_mpi.c` | **Cannon** (`MPI_Cart_create` + `MPI_Sendrecv_replace`) y **SUMMA** (`MPI_Cart_sub` + `MPI_Bcast` por fila y columna). Cuentan bytes y mensajes recibidos y el tiempo en comunicación. |
| `src/mpi/sim_mpi.c` | **El simulador repartido por pisos**: cada proceso avanza sus pisos e intercambia el piso de frontera (halo) en cada paso. Con `solapar = 1` calcula el interior mientras viajan los halos (lo de S13). |
| `tests/test_mpi.c` | 49 pruebas con P = 1, 4, 9, 16 (19 con P no cuadrado, por ejemplo 3). |
| `bench/bench_mpi.c` | Mide Cannon vs SUMMA vs el secuencial (CSV). |
| `bench/bench_sim_mpi.c` | Mide la simulación por pisos, sin y con solapamiento (CSV). |
| `compilar_mpi.bat` | Compila todo lo anterior y `sismo_cpu.exe` (S14) con gcc + MS-MPI. |

## 2. Cómo funciona (para explicarlo)

### Cannon (S9)
Malla de q × q procesos; el proceso (i, j) tiene los bloques A(i,j), B(i,j) y calcula C(i,j).
1. **Torcer**: la fila i de A se corre i lugares a la izquierda y la columna j de B se corre
   j lugares hacia arriba. Así el proceso (i, j) queda con A(i, i+j) y B(i+j, j), que se pueden
   multiplicar.
2. **q veces**: multiplicar los bloques que tiene y sumarlos a C; correr A un lugar a la
   izquierda y B un lugar hacia arriba (`MPI_Sendrecv_replace` con los vecinos de la malla
   periódica).

Solo hay mensajes entre **vecinos**. Cada proceso empieza la suma por un bloque distinto
(t = i + j), así que suma en otro orden que el secuencial: coincide **dentro de ε**
(diferencias de 1e-15), no bit a bit.

### SUMMA (S10)
En el paso t = 0 … q−1, el proceso de la **columna t** manda su bloque de A a toda su fila
(`MPI_Bcast` en el comunicador de fila) y el de la **fila t** manda su bloque de B a toda su
columna. Cada proceso acumula A(i,t)·B(t,j). Como suma los bloques en el mismo orden que el
secuencial (t = 0, 1, 2, …), **da idéntico bit a bit a `matmul_ikj`**. No necesita torcer al
principio.

### Comunicación (lo que pide S10: "bytes y n.º de mensajes")
Lo que reciben **todos los procesos juntos**, con bloques de (n/q)²·8 bytes:

| | Mensajes | Por qué |
|---|---|---|
| Cannon | 2·q·(q−1) + 2·(q−1)·P | torcer (las filas y columnas que se mueven) + q−1 rotaciones de A y de B en cada proceso |
| SUMMA | 2·q²·(q−1) | en cada uno de los q pasos, los que no mandan reciben un bloque de A y uno de B |

Con P = 4: Cannon 12, SUMMA 8. Con P = 16: Cannon 120, SUMMA 96. La prueba 3 de `test_mpi`
comprueba que lo medido es exactamente esto. En la práctica, `MPI_Bcast` usa un árbol, así
que SUMMA hace menos "saltos" en serie que mensajes.

### La simulación repartida por pisos (S11) y el solapamiento (S13)
- El edificio se reparte **por pisos** (bloques de filas de K), balanceado por número de no
  nulos (`pisos_repartir`). Con 200 pisos y P = 16 el más cargado tiene 4 % más que el
  promedio; con 50 pisos, 29 % (los pisos no se pueden partir).
- Cada proceso guarda sus filas de U **más un piso de halo** arriba y abajo. En cada paso,
  después de calcular U(n+1), manda su piso de abajo al vecino de abajo y su piso de arriba al
  de arriba (`MPI_Isend` / `MPI_Irecv`), y recibe los de ellos en el halo. Con el halo calcula
  la deriva (lee el nodo de abajo) y K·U (lee los pisos de arriba y de abajo).
- **Solapado** (`pisos_solapado`): primero calcula el INTERIOR (las filas que no tocan el halo)
  mientras los mensajes viajan, después espera y calcula los dos pisos de frontera.
- Cada fila hace exactamente las mismas operaciones que `sim_run`: **idéntico bit a bit** con
  cualquier P (prueba 4 de `test_mpi`, también con desplazamiento inicial).

### ¿Por qué la demo de 2 PCs reparte por sismos y no por pisos?
Por pisos hay que mandar el halo **en cada paso**: 4 929 pasos con ~130 ms por mensaje en
Tailscale son **~10.7 minutos solo esperando la red**, cuando toda la simulación en 1 GPU
tarda ~14 s. En una sola PC el "mensaje" es una copia en memoria (microsegundos) y por pisos
sí acelera. Por sismos (S12-S13) hay **un mensaje al final**. La figura 17 lo muestra, y
`medir_cluster.bat pisos` lo puede medir de verdad entre 2 PCs.

## 3. Compilar y probar

```
compilar_mpi.bat
mpiexec -n 1  build\test_mpi.exe      -> Resumen (P = 1): 49 OK, 0 FALLAS
mpiexec -n 4  build\test_mpi.exe      -> 49 OK
mpiexec -n 9  build\test_mpi.exe      -> 49 OK
mpiexec -n 16 build\test_mpi.exe      -> 49 OK
mpiexec -n 3  build\test_mpi.exe      -> 19 OK (3 no es cuadrado: solo la simulación)
```
`medir_s14.bat verificar` corre todo esto y además compara las huellas de la CPU y la GPU.

## 4. Medir (lo hace `medir_s14.bat mpi`, ~6 min)

```
for %P in (1 4 9 16) do mpiexec -n %P build\bench_mpi.exe --reps 5 --n 600,1200,1800 --csv results\s9_mpi_%COMPUTERNAME%.csv
for %P in (1 2 3 4 6 8 12) do mpiexec -n %P build\bench_sim_mpi.exe --reps 5 --pasos 400 --sismos 32 --edificios 20x50,50x200,100x400 --csv results\s11_sim_mpi_%COMPUTERNAME%.csv
```
- Con P = 1, `bench_mpi` mide también el secuencial (`matmul_ikj` y `matmul_blocked` 64):
  T(1) = el más rápido. `bench_sim_mpi` mide `sim_run` (la T(1) de S7).
- Antes de medir, cada algoritmo se **verifica**; la columna `verificado` del CSV lo dice.
- Esta PC (i5-11400F) tiene **6 núcleos y 12 hilos**: con P = 9 y 16 los procesos comparten
  núcleos, y el speedup se frena por la máquina, no por el algoritmo. Hay que decirlo en el
  informe.

Valores de una prueba rápida (2 repeticiones, solo para orientarse; los oficiales salen de
`medir_s14.bat`): n = 720, secuencial ≈ 6 GFLOP/s; Cannon y SUMMA con P = 4 ≈ 3.5× y con
P = 9 ≈ 3.7×. Simulación 100 × 400 por pisos con P = 4 ≈ 2.5×, y la comunicación es el 8 %
del tiempo.

## 5. Para la exposición (preguntas probables)
- **¿Por qué SUMMA da idéntico y Cannon no?** Por el orden de las sumas: SUMMA suma los
  bloques k = 0, 1, 2… como el secuencial; Cannon empieza en k = i + j. En punto flotante,
  (a + b) + c ≠ a + (b + c) en el último bit. Con matrices de enteros los dos son exactos.
- **¿Cuál comunica menos?** En mensajes, SUMMA (no tuerce al principio). En la red real,
  Cannon solo habla con vecinos y SUMMA hace broadcasts; con más procesos importa la latencia
  de cada uno.
- **¿Qué es el halo?** La copia del piso de frontera del vecino, que se necesita para calcular
  los nodos del borde.
- **¿Qué gana el solapamiento?** Esconde el tiempo de la red detrás del cálculo del interior.
  En 1 PC la red es casi gratis y gana poco; entre PCs sería lo único que ayuda, pero no
  alcanza para esconder 130 ms por paso.

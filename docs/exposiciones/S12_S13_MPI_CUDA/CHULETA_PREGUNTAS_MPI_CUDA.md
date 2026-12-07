# CHULETA · Sismo Paralelo MPI + CUDA (para responder preguntas rápido)

## Números clave (memorizar)
| Dato | Valor |
|---|---|
| Edificio de la demo | gigante 200 pisos × 800 vanos = **160 200 nodos** |
| Sismos | **32** (sintéticos, de 0.5 a 4 Hz, 0.3 g) |
| Pasos | **4 929** (30 s de sismo, Δt ≈ 0.0061 s) |
| Hilos de GPU por paso | 160 200 × 32 = **5 126 400** (en la carrera, con 8 sismos: 1 281 600) |
| Secuencial, 1 núcleo de CPU | **≈ 3.2 min** (estimado) |
| 1 PC · 1 GPU | **13.78 s** → 14× vs secuencial |
| 1 PC · 2 procesos, 1 GPU | **13.86 s** → 0.99× (no mejora) |
| **2 PCs · 2 GPUs** | **6.95 s** → **1.98× vs 1 GPU** · **27× vs secuencial** |
| Cada GPU con 2 PCs | 16 sismos, 6.5–6.9 s de GPU |
| Lo que viaja por la red | **1.9 KB**, una sola vez al final (MPI_Gather) |
| GPUs | 2 × GTX 1660 SUPER: 22 SM, 1 408 núcleos CUDA, 6 GB |
| Red | Tailscale (VPN), relay en Miami, ~130 ms por mensaje |
| PCs | DESKTOP-R3PLOD9 (100.101.65.93, rank 0) + Memo (100.106.207.1, rank 1) |
| Pruebas | 18 OK en test_cuda: GPU idéntica al secuencial bit a bit |

## El proyecto en 3 frases
1. Simulamos cómo se mueve un edificio en un sismo: una malla de nodos (masas) unidos por resortes (vigas y columnas).
2. En cada paso se calcula **K·U** (rigidez × desplazamientos = fuerzas) y se mueve cada nodo; K es dispersa (formato CSR, 5 no nulos por fila).
3. U tiene **una columna por sismo** (n × k): se simulan muchos sismos a la vez.

## Cronograma (dónde estamos)
- S5–S6: secuencial + verificación (hecho).
- S7–S8: memoria compartida, OpenMP y Go (hecho).
- S9–S11: MPI (Cannon/SUMMA para el producto denso).
- **S12–S13: MPI + CUDA → HECHO HOY, probado en 2 PCs reales.**

## Cómo funciona (explicación corta)
- **CUDA:** 1 hilo de GPU por cada (nodo, sismo). Cada paso = 3 kernels: `kernel_mover` (nueva posición) → `kernel_picos` (deriva máxima) → `kernel_KU` (K·U del paso siguiente). Bloques de 256 hilos.
- Los datos se suben a la GPU **una sola vez**; durante los 4 929 pasos no salen de la GPU.
- **MPI:** reparto **por sismos** (columnas de U). La PC 1 calcula los sismos 1–16 y la PC 2 los 17–32. Cada PC arma K completa ella misma. **Nadie se comunica durante los pasos**; al final, un `MPI_Gather` de 1.9 KB al rank 0.
- Es la descomposición de C = A·B **por columnas de B** con A (K) replicada.

## Preguntas y respuestas
**¿Por qué no llega a 2× exacto?** Por la parte que no se reparte: arrancar procesos, subir datos a la GPU y la red al final. Es la ley de Amdahl. Con más sismos se acerca más a 2×.

**¿Por qué repartir por sismos y no por pisos?** Por pisos, cada paso necesita los desplazamientos del piso frontera de la otra PC: 4 929 mensajes × 130 ms ≈ **10 minutos solo esperando la red**. Por sismos hay 1 mensaje al final.

**¿Por qué 2 procesos en 1 GPU no mejoran?** La GPU ya estaba al 100 %; los 2 procesos se turnan la misma tarjeta. Lo que acelera es OTRA GPU.

**¿Cómo saben que el resultado es correcto?** La GPU da lo mismo **bit a bit** que el secuencial (18 pruebas). Cada corrida imprime una "huella" (hash) que sale **igual con 1 o 2 PCs**.

**¿Qué es `-fmad=false`?** Evita que la GPU junte multiplicación y suma en una sola instrucción (FMA), que redondea distinto. Así el resultado es idéntico al de la CPU.

**¿Qué viaja por MPI?** Solo al final: 5 números por sismo (deriva máxima, piso donde ocurre, desplazamiento del techo y 2 sumas de control) = 1.9 KB.

**¿Por qué la GPU pierde en el edificio chico?** 50 nodos × 8 sismos = 400 hilos: lanzar 3 kernels por paso cuesta más que la cuenta. La GPU necesita mucho trabajo.

**¿Por qué en la carrera del VISUAL CUDA solo sale ~2–3×?** Ahí la GPU trabaja a ratos (5 pasos por cuadro y espera a los motores de CPU). Sin pausas (panel C) rinde 14×.

**¿Qué es Tailscale?** Una VPN: une las 2 PCs como si estuvieran en la misma red aunque estén en casas distintas.

**¿Qué es smpd y la cuenta oso?** smpd es el servicio de MS-MPI que recibe los procesos en cada PC. Las 2 PCs usan la misma cuenta local `oso` para que MPI pueda lanzar procesos en la otra sin "acceso denegado".

**¿Escala a más PCs?** Sí: con 3 PCs cada una hace un tercio de los sismos (ya probado en test_cuda con 3 grupos). Se agrega la PC en `cluster.txt`.

**¿Qué es un kernel?** Una función que corre en la GPU, ejecutada a la vez por miles de hilos.

**¿Qué es la deriva?** Cuánto se inclina un piso respecto al de abajo (desplazamiento relativo / altura). La norma peruana E.030 limita 0.7 %.

**¿Speedup y eficiencia?** Speedup 2 PCs = 13.78 / 6.95 = **1.98×**; eficiencia = 1.98 / 2 = **99 %**. (Mejor corrida; con la MEDIANA, que es lo correcto, es **1.96× y 98 %**: ver abajo.)

**¿Tecnologías?** C (simulador), CUDA 12.9 (GPU), MS-MPI 10.1 (MPI en Windows), Go (programa visual), Tailscale (VPN).

---

## Actualización S14 (7/12/2026): métricas con MEDIANA y lo nuevo

| Dato | Valor |
|---|---|
| 1 GPU, gigante 32 sismos (mediana de 7) | **13.87 s** |
| 2 PCs (mediana de 2; faltan 3 corridas) | **7.07 s** |
| Speedup / eficiencia | **1.96× / 98 %** |
| Karp-Flatt (fracción que no se reparte) | **e = 0.020 → 2 %** |
| Proyección de Amdahl con e = 2 % | 3 PCs ≈ **2.89×**, 4 PCs ≈ 3.77× |
| Edificio chico 20 × 50 con 2 PCs | **0.91×** (más lento: poco trabajo, pesa la red) |

**¿Qué es Karp-Flatt?** e = (1/S − 1/p) / (1 − 1/p): la parte del trabajo que NO se reparte (arrancar procesos, subir datos a la GPU, la red). Con 2 PCs sale 2 %. Si al agregar la 3.ª PC sigue en ~2 %, el límite es Amdahl; si sube, pesa la comunicación.

**¿Escalabilidad fuerte y débil?** Fuerte: el mismo problema (32 sismos) con más GPUs, y el tiempo debe bajar. Débil: 16 sismos POR GPU (16, 32, 48…), y el tiempo debe quedar igual. Con 2 PCs, 32 sismos tardan lo mismo que 16 sismos en 1 GPU.

**¿Cannon vs SUMMA?** Los dos multiplican C = A·B en una malla q × q de procesos. Cannon tuerce los bloques y luego los rota entre vecinos (`MPI_Sendrecv_replace`). SUMMA, en cada paso, hace broadcast del bloque de A por la fila y del de B por la columna. SUMMA da idéntico bit a bit al secuencial porque suma en el mismo orden; Cannon coincide dentro de ε. Con P = 16: Cannon 120 mensajes, SUMMA 96.

**¿Probaron repartir por pisos?** Sí (S11, `sim_mpi.c`): cada proceso avanza sus pisos e intercambia el piso de frontera (halo) en cada paso. Es idéntico al secuencial y en 1 PC acelera (≈ 2.5× con 4 procesos). Entre PCs serían 4 929 mensajes × 130 ms ≈ **10.7 min de red**, contra 14 s de cálculo en la GPU. Por eso la demo reparte por sismos.

**¿Qué es el solapamiento?** Mandar el halo sin esperar (`MPI_Isend` / `MPI_Irecv`), calcular el interior mientras viaja y al final los pisos del borde. Esconde la red detrás del cálculo.

**¿Por qué no usaron cuSPARSE?** Se comparó (S12, `bench_cusparse`): nuestro kernel es la referencia exacta (bit a bit), y cuSPARSE suma en otro orden. *(Completar con el resultado de `medir_s14.bat cusparse`: cuál es más rápido y por cuánto.)*

**¿Y si copian U a la CPU en cada paso?** `bench_cusparse` mide cuánto costaría. En el gigante, U pesa 41 MB, así que por PCIe deberían ser varios milisegundos por paso, más que el propio producto. *(Completar con el número medido.)* Por eso los datos se suben UNA vez y se quedan en la GPU.

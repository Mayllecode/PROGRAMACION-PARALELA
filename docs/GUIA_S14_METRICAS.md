# S14 · Evaluación: métricas, escalabilidad y figuras (+ lo pendiente de S12)

El cronograma pide para S14: *"Escalabilidad fuerte y débil; 5 repeticiones, mediana"* y
*"datos, gráficos y mapas; código congelado"*. Para S12 quedaba: *"contraste con cuSPARSE"* y
*"medir transferencias host–device"*. Esta guía junta todo: qué se mide, cómo se corre y
qué sale. La parte MPI en CPU (Cannon, SUMMA, pisos) se explica en
[`GUIA_S9_S11_MPI.md`](GUIA_S9_S11_MPI.md).

## 1. Resumen: qué correr

| Dónde | Comando | Tiempo | Qué mide |
|---|---|---|---|
| Esta PC | `compilar_cuda.bat` y `compilar_mpi.bat` | ~5 min | (una vez) |
| Esta PC | `medir_s14.bat` | ~35-40 min | todo lo de 1 PC (verifica antes de medir) |
| Clúster | `C:\sismo\medir_cluster.bat` (ventana de oso) | ~4 min con 2 PCs, ~6 con 3 | fuerte y débil con 1..N PCs |
| Esta PC | `medir_s14.bat figuras` | segundos | tablas y figuras con TODO lo medido |

`medir_s14.bat` también se puede correr por partes: `verificar`, `gpu`, `cpu`, `mpi`,
`cusparse` y `figuras`. Los CSV se **agregan**: correr dos veces suma repeticiones.
**Mientras mide, no usar la PC** (nada de juegos, videos ni el VISUAL abierto).

## 2. Las métricas (cómo se calculan; las hace `scripts/metricas_s14.py`)

Siempre con la **mediana** de las repeticiones (protocolo de `PROTOCOLO_MEDICION.md`):

| Métrica | Fórmula | Qué dice |
|---|---|---|
| Speedup | S(p) = T(1) / T(p) | cuántas veces más rápido |
| Eficiencia | E(p) = S(p) / p | 100 % = cada GPU rinde completa |
| **Karp-Flatt** | e = (1/S − 1/p) / (1 − 1/p) | la **fracción que no se reparte** (arrancar, subir datos, red). Si e se mantiene al agregar PCs, el límite es Amdahl; si crece, pesa la comunicación |
| Proyección de Amdahl | S(p) = 1 / (e + (1 − e)/p) | cuánto daría con 3, 4… PCs si e se mantiene |
| Escalabilidad débil | E_d(p) = T(1 GPU, 16 sismos) / T(p GPUs, 16·p sismos) | si el tiempo queda plano, más PCs = más sismos en el mismo tiempo |
| Rendimiento | nodos × sismos × pasos / tiempo | compara tamaños y versiones (no depende de los pasos medidos) |

**Lo que YA sale con tus pruebas del 26/11** (`results/S14_METRICAS.md`):

| GPUs | Corridas | Mediana | S(p) | E(p) | Karp-Flatt |
|---|---|---|---|---|---|
| 1 | 7 | 13.87 s | 1.00× | 100 % | — |
| 2 | 2 | 7.07 s | **1.96×** | **98 %** | **0.020** |
| 2 procesos en 1 GPU | 6 | 14.34 s | 0.97× | 48 % | — |

- Solo el **2 %** del trabajo no se reparte. Si se mantiene, con 3 PCs daría **≈ 2.89×** y
  con 4 PCs ≈ 3.77×. La 3.ª PC sirve justamente para comprobar esa predicción.
- Ojo: en las diapositivas del 26/11 dice **1.98×**, que es la mejor corrida. Con la
  **mediana** (lo correcto según el protocolo) es **1.96×**. Con 2 PCs hay solo 2 corridas;
  `medir_cluster.bat` hace las 5.
- Edificio chico (20 × 50): con 2 PCs **0.91×**, es decir más lento. Con poco trabajo pesan más
  el arranque y la red. También es un resultado: la figura 13 lo muestra.

## 3. Las figuras (`results/figuras/`)

| Figura | Qué muestra | Necesita |
|---|---|---|
| `10_s14_escalera.png` | Secuencial → OpenMP → 1 GPU → 2 GPUs → 3 GPUs: el mismo cálculo y la misma huella | cpu + gpu + clúster |
| `11_s14_escalabilidad_fuerte.png` | S(p), E(p), ideal y proyección de Amdahl con Karp-Flatt | gpu + clúster (**ya sale**) |
| `12_s14_escalabilidad_debil.png` | 16 sismos por GPU: ¿el tiempo queda plano? | gpu (16 sismos) + clúster |
| `13_s14_tamano.png` | rendimiento según el tamaño: desde dónde conviene la GPU y el clúster | cpu + gpu (**ya sale en parte**) |
| `14_s14_desglose.png` | en qué se va el tiempo: armar, subir, GPU, bajar, red | gpu (**ya sale**) |
| `15_s12_cusparse.png` | K·U propio vs cuSPARSE, y lo que costaría copiar U en cada paso | cusparse |
| `16_s9_cannon_summa.png` | speedup y MB / mensajes de Cannon y SUMMA | mpi |
| `17_s11_pisos.png` | simulación por pisos en 1 PC + proyección a 2 PCs por Tailscale | mpi |

Además, `results/S14_METRICAS.md` tiene todas las tablas con las medianas, listas para el
informe.

## 4. Qué mide `medir_s14.bat` (en 1 PC)

1. **verificar**: `test_cuda` (18 OK), `test_mpi` con 1/4/9/16 procesos (49 OK cada uno) y la
   **huella**: la CPU (`sismo_cpu.exe`) y la GPU (`sismo_mpi_cuda.exe`) tienen que dar la
   misma (`45291B86F659197C` en el edificio 20 × 50). Si algo falla, no mide nada.
2. **gpu** (`results/s14_gpu_<PC>.csv`, 5 repeticiones):
   - 4 edificios (20×50, 50×200, 100×400, 200×800) con 32 sismos (figura 13)
   - gigante con 8, 16 y 64 sismos (16 = escalabilidad débil con 1 GPU; 8 y 64: el tiempo crece
     lineal con los sismos)
   - gigante con 2 procesos en 1 GPU (no mejora: falta OTRA GPU)
   - el CSV trae ahora el **desglose**: `t_armar`, `t_subir` (transferencia CPU→GPU),
     `t_bajar` (GPU→CPU)
3. **cpu** (`results/s14_cpu_<PC>.csv`): el MISMO cálculo en la CPU, con `sismo_cpu.exe`:
   secuencial (1 núcleo) y OpenMP con 6 y 12 hilos (la mitad y todos los hilos de la PC).
   El gigante en 1 núcleo tarda unos **2.5 min por corrida**, así que ahí son 3 repeticiones.
   Antes los "3.2 min" eran una ESTIMACIÓN; ahora se mide de verdad. Cada corrida imprime la
   huella: en el gigante debe ser `77F368DAB0E8D948`, igual que en la GPU.
4. **mpi**: Cannon/SUMMA y la simulación por pisos (ver `GUIA_S9_S11_MPI.md`).
5. **cusparse** (S12): ver la sección 6.
6. **figuras**: copia `C:\sismo\resultados_cluster.csv` a `results\s14_cluster.csv` y corre
   `python scripts\metricas_s14.py`.

## 5. El clúster: 2 PCs ahora, 3 PCs cuando la consigas

`C:\sismo\medir_cluster.bat` usa las PCs de `C:\sismo\cluster.txt` (la misma lista del VISUAL)
y mide, con 5 repeticiones:
- **1 PC** (esta): 32 sismos (fuerte) y 16 sismos (débil)
- **p = 2 … N PCs** (las primeras p de la lista): 32 sismos (fuerte) y 16·p sismos (débil)

Todo se guarda en `C:\sismo\resultados_cluster.csv` (el mismo archivo del panel [C]).

**Con Memo (2 PCs)**, igual que el día de la demo:
1. Memo: Tailscale conectado, `smpd -d` abierto como oso. Conviene copiarle el
   `sismo_mpi_cuda.exe` nuevo (ver abajo), aunque el viejo también funciona.
2. Tú: ventana A `runas /user:%COMPUTERNAME%\oso cmd` → `smpd -d`.
   Ventana B (también oso) → `C:\sismo\medir_cluster.bat`
3. En la carpeta del proyecto: `medir_s14.bat figuras`.

**Para agregar la 3.ª PC (tiene que tener GPU NVIDIA):**
1. Copiar a `C:\sismo` de esa PC la carpeta `cluster/` y los programas compilados
   (`build\sismo_mpi_cuda.exe` y `build\bench_sim_mpi.exe`), y seguir
   [`cluster/LEEME_NODO.md`](../cluster/LEEME_NODO.md): driver, MS-MPI, Tailscale (en la misma
   red de Tailscale: hay que invitarla), la cuenta oso, el firewall y la prueba de su GPU.
2. En tu PC, agregar su IP de Tailscale a `C:\sismo\cluster.txt`:
   ```
   host DESKTOP-R3PLOD9 1
   host 100.106.207.1 1
   host 100.x.y.z 1          <- la PC nueva
   ```
3. Las 3 PCs con `smpd -d` como oso; en tu ventana de oso: `C:\sismo\medir_cluster.bat`.
   Mide 1, 2 y 3 PCs y la figura 11 sale con 3 puntos.
   El panel [C] del VISUAL también la usa: la opción [3] reparte entre todas las PCs de la lista.
4. `medir_s14.bat figuras`.

Si la GPU de la 3.ª PC es distinta (más lenta o más rápida), el reparto es parejo y **la más
lenta marca el tiempo**. Eso se ve en la tabla "QUÉ HIZO CADA NODO" y en la eficiencia; se
explica como desbalance de carga.

**Opcional, `medir_cluster.bat pisos`:** corre la simulación repartida **por pisos** entre las
2 primeras PCs (solo 50 pasos) y mide de verdad cuánto se espera a la red en cada paso.
Necesita `bench_sim_mpi.exe` en `C:\sismo` de las 2 PCs (se copia con los demás programas) y la regla de
firewall "MPI-sismo pisos" (`abrir_firewall.bat` como administrador, en las 2). Copiar el
`C:\sismo\s11_sim_mpi_cluster.csv` que genera a `results\`: la figura 17 usa entonces la red
medida en vez de los 130 ms.

**Actualizar la PC de Memo:** copiar los mismos archivos a su `C:\sismo` y hacer solo los pasos
1, 4 y 5 de `cluster/LEEME_NODO.md` (copiar, firewall y `probar_nodo.bat`).

## 6. S12 · cuSPARSE y las transferencias CPU ↔ GPU

`build\bench_cusparse.exe` mide, en los 4 edificios con 32 sismos, el tiempo de UN producto
K·U con:
- **nuestro `kernel_KU`** (1 hilo por nodo × sismo; idéntico bit a bit a la CPU)
- **cuSPARSE** `cusparseSpMM` (K en CSR, U densa por filas; prueba los 4 algoritmos y se queda
  con los que aceptan ese formato; su resultado debe estar dentro de ε = 1e-9)
- **copiar U a la GPU y K·U de vuelta**: lo que costaría CADA PASO si los datos no se
  quedaran en la GPU. Es la "medición de transferencias host–device" del cronograma.

**Sobre la instalación:** tu CUDA 12.9 no trae cuSPARSE (se instaló sin las librerías). Se bajó
el paquete **oficial de NVIDIA** (`nvidia-cusparse-cu12` 12.5.10 + `nvidia-nvjitlink-cu12`
12.9.86, desde PyPI) a una carpeta `_cusparse\` al lado del proyecto (fuera del repositorio:
la DLL pesa ~480 MB) y se generó `cusparse.lib` a partir de la DLL. `compilar_cuda.bat` lo
encuentra solo, y `medir_s14.bat cusparse` pone `_cusparse\bin` en el PATH para correrlo.
Si prefieres lo estándar: instalador de CUDA 12.9 → Personalizada → marcar "cuSPARSE"; entonces
`compilar_cuda.bat` usa el del Toolkit. Si no hay cuSPARSE, ese paso se salta y lo demás
funciona igual.

**El programa ya está compilado, pero todavía no se corrió.** La primera vez:
`medir_s14.bat cusparse`. Debe terminar con "Verificacion OK".

## 7. Archivos nuevos de esta etapa

| Archivo | Qué es |
|---|---|
| `apps/sismo_cpu.c` | el cálculo de la demo en CPU (secuencial / OpenMP), con la misma huella que la GPU |
| `apps/sismo_mpi_cuda.cu` | (cambio) el CSV trae 3 columnas nuevas con el desglose; si el archivo ya existe con el formato viejo, sigue en el formato viejo |
| `bench/bench_cusparse.cu` | S12: kernel propio vs cuSPARSE vs copias |
| `scripts/metricas_s14.py` | todas las métricas, tablas y figuras 10-17 |
| `cluster/medir_cluster.bat` | el script del clúster (se copia a `C:\sismo` con el resto de `cluster/`) |
| `medir_s14.bat` | todas las mediciones de 1 PC |
| `C:\sismo\sismo_mpi_cuda_26nov.exe` | respaldo del programa de la demo del 26/11 |

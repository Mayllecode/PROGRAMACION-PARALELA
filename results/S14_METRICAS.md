# Métricas del proyecto: S9 a S14

Generado por `scripts/metricas_s14.py` a partir de los CSV de `results/`. Todas las cifras son MEDIANAS de las repeticiones. Definiciones al final.

## 1. La escalera: el mismo cálculo en cada nivel de paralelismo

Edificio gigante (200 × 800 = 160 200 nodos), 32 sismos, 4929 pasos. Mediana de las repeticiones. Todas las versiones dan la MISMA huella (mismos números bit a bit).

| Nivel | Tiempo | Speedup vs secuencial | Speedup vs 1 GPU |
|---|---|---|---|
| 1 PC · 1 GPU | 13.87 s | falta medir el secuencial | 1.00× |
| 2 PCs · 2 GPUs | 7.07 s | falta medir el secuencial | 1.96× |

## 2. Escalabilidad fuerte (mismo problema, más GPUs)

| GPUs (PCs) | Corridas | Mediana | S(p) | E(p) | Karp-Flatt e |
|---|---|---|---|---|---|
| 1 | 7 | 13.87 s | 1.00× | 100 % | — |
| 2 | 2 | 7.07 s | 1.96× | 98 % | 0.020 |
| 2 procesos en 1 GPU | 6 | 14.34 s | 0.97× | 48 % | — |

Fracción que no se reparte (Karp-Flatt, promedio): **e = 0.020** (2.0 %). Si e se mantiene, la ley de Amdahl proyecta: S(2) ≈ 1.96×, S(3) ≈ 2.89×, S(4) ≈ 3.77×. Si e crece al agregar PCs, la red o el reparto están pesando más.

_Ojo: con 2 PCs hay solo 2 corrida(s); el protocolo pide 5 (medir_cluster.bat)._

## 3. Escalabilidad débil (el mismo trabajo por GPU: 16 sismos cada una)

_Faltan datos: 1 GPU con 16 sismos (medir_s14.bat gpu) y p PCs con 16·p sismos._

## 4. ¿Desde qué tamaño conviene cada versión? (32 sismos)

Rendimiento = nodos × sismos × pasos / tiempo (millones de actualizaciones por segundo); no depende de cuántos pasos se midieron. La tabla muestra tiempos solo de corridas completas (4929 pasos).

| Nodos | Secuencial | OpenMP (mejor) | 1 GPU | 2 PCs · 2 GPUs |
|---|---|---|---|---|
| 50 | — | — | — | 130 ms |
| 1 020 | — | — | 156 ms | 170 ms |
| 40 100 | — | — | 3.48 s | — |
| 160 200 | — | — | 13.87 s | 7.07 s |

Speedup de 2 PCs frente a 1 GPU según el tamaño: 1 020 nodos → 0.91×, 160 200 nodos → 1.96×. Con poco trabajo, arrancar procesos y la red cuestan más de lo que se gana.

## 5. ¿En qué se va el tiempo? (edificio gigante, 32 sismos)

| Configuración | Total | Desglose (medianas) |
|---|---|---|
| 1 PC · 1 GPU | 13.87 s | Preparar: armar, subir y bajar: 118 ms · Cálculo en la GPU: 13.75 s · Red + espera (MPI_Gather): 0 ms |
| 1 PC · 2 procesos, 1 GPU | 14.34 s | Preparar: armar, subir y bajar: 81 ms · Cálculo en la GPU: 14.26 s · Red + espera (MPI_Gather): 0 ms |
| 2 PCs · 2 GPUs | 7.07 s | Preparar: armar, subir y bajar: 62 ms · Cálculo en la GPU: 7.01 s · Red + espera (MPI_Gather): 0 ms |

La GPU calcula casi todo el tiempo; lo que no se reparte (preparar y la red) es la fracción de Karp-Flatt de la sección 2.

## 6. S12 · Nuestro kernel K·U contra cuSPARSE, y el costo de copiar U

_Faltan datos (medir_s14.bat cusparse)._

## 7. S9-S10 · Producto denso con MPI: Cannon vs SUMMA (1 PC)

_Faltan datos (medir_s14.bat mpi)._

## 8. S11 y S13 · La simulación repartida por pisos (1 PC) y por qué no se usó entre PCs

_Faltan datos (medir_s14.bat mpi)._

## Definiciones

- **Speedup** S(p) = T(1) / T(p), con T(1) la MEJOR versión de referencia.
- **Eficiencia** E(p) = S(p) / p (100 % = ideal).
- **Karp-Flatt** e = (1/S − 1/p) / (1 − 1/p): fracción del trabajo que no se reparte. Si e se mantiene al crecer p, el límite es la parte serial (Amdahl); si e crece, pesa la comunicación.
- **Escalabilidad fuerte**: mismo problema, más recursos. **Débil**: el problema crece con los recursos (aquí, 16 sismos por GPU); ideal = tiempo constante.
- Protocolo (docs/PROTOCOLO_MEDICION.md): 5 repeticiones, mediana; la verificación pasa antes de medir.


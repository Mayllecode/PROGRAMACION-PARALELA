# Contenido para la PPT · Sismo Paralelo: avance S12–S13 (MPI + CUDA)

5 diapositivas. Usar el MISMO estilo del cronograma que ya presentamos (Cronograma_Simulacion_Sismica_S5-S16).
Cada diapositiva trae: título, texto que va en la lámina, qué dibujar y nota para el expositor.

---

## Diapositiva 1 · El proyecto

**Título:** Simulación paralela de la respuesta sísmica de edificios

**Texto:**
- Simulamos cómo se mueve un edificio durante un sismo.
- El edificio es una malla de nodos (masas) unidos por resortes (vigas y columnas).
- En cada paso de tiempo se calcula **K · U** (rigidez × desplazamientos = fuerzas) y se mueve cada nodo.
- U tiene una columna por sismo: se simulan muchos sismos a la vez.
- Un sismo de 30 s = ~4 900 pasos → miles de productos de matrices: por eso lo paralelizamos (OpenMP, Go, MPI, CUDA).

**Dibujar:** edificio como malla de puntos (pisos × vanos) con el suelo moviéndose; al lado la fórmula `U(n+1) = f( U(n), U(n−1), K·U(n) )`.

**Nota:** "El núcleo del proyecto es la multiplicación de matrices K por U, que se repite en cada paso del sismo."

---

## Diapositiva 2 · Cronograma: dónde estábamos y dónde estamos

**Título:** Cronograma S5–S16: avance

**Tabla (marcar con color):**

| Semanas | Fase | Estado |
|---|---|---|
| S5–S6 | Fundamentos y modelo: simulador secuencial validado (H1) | ✓ Hecho |
| S7–S8 | Memoria compartida: OpenMP y Go, demo (H2) | ✓ Hecho · **última exposición** |
| S9–S11 | Memoria distribuida: MPI (Cannon y SUMMA en el producto denso) | MPI entre PCs ya funciona dentro del híbrido; Cannon/SUMMA pendientes |
| **S12–S13** | **Híbrido MPI + CUDA (H4)** | **✓ Hecho HOY, probado en 2 PCs reales** |
| S14–S16 | Evaluación, escenarios e informe final | Siguiente |

**Dibujar:** la barra de semanas S5…S16 del cronograma original con una flecha "LA ÚLTIMA VEZ" en S8 y otra "HOY" en S13.

**Nota:** "La última vez mostramos OpenMP y Go en una sola PC. Hoy llegamos al híbrido MPI + CUDA: el simulador corre en la GPU y repartido entre dos computadoras."

---

## Diapositiva 3 · Lo que avanzamos

**Título:** Hito H4: simulador híbrido MPI + CUDA funcionando

**Texto:**
- El simulador corre en la **GPU (CUDA)**: un hilo por cada nodo y cada sismo.
- Repartido entre **2 PCs con GPU** (GTX 1660 SUPER) con **MPI**, unidas por **Tailscale** (VPN).
- Da **exactamente** los mismos números que la versión secuencial (18 pruebas automáticas).
- Edificio **gigante**: 200 pisos × 800 vanos = 160 200 nodos, 32 sismos.
- Programa visual con 4 motores (Secuencial, OpenMP, Go, CUDA) y un panel para varias PCs.

**Tabla de resultados (lo más importante):**

| Configuración | Tiempo | vs 1 GPU | vs Secuencial |
|---|---|---|---|
| Secuencial (1 núcleo de CPU) | ≈ 3.2 min | — | 1× |
| 1 PC · 1 GPU | 13.78 s | 1.00× | 14× |
| 1 PC · 2 procesos, 1 GPU | 13.86 s | 0.99× | 14× |
| **2 PCs · 2 GPUs** | **6.95 s** | **1.98×** | **27×** |

**Nota:** "Con dos GPUs es casi el doble de rápido que con una, y 27 veces más rápido que el secuencial: de 3 minutos a 7 segundos."

---

## Diapositiva 4 · Cómo lo hicimos (1): CUDA dentro de cada PC

**Título:** La GPU: miles de hilos a la vez

**Texto:**
- 1 hilo de GPU por cada (nodo, sismo): 160 200 × 32 = **5 millones de hilos por paso**.
- Cada paso = 3 kernels (funciones de la GPU):
  1. **mover**: nueva posición de cada nodo
  2. **picos**: guarda la deriva máxima
  3. **K·U**: el producto para el paso siguiente
- Los datos se suben a la GPU **una sola vez** y se quedan ahí los 4 900 pasos.
- Ojo: en un edificio chico la GPU **pierde** (poco trabajo para tantos hilos).

**Dibujar:** CPU → (una flecha "sube datos 1 vez") → GPU con una cuadrícula de muchos hilos pequeños; dentro, el ciclo mover → picos → K·U repitiéndose.

**Nota:** "La CPU solo da las órdenes; todo el cálculo se queda en la GPU."

---

## Diapositiva 5 · Cómo lo hicimos (2): MPI entre 2 PCs

**Título:** Repartir por sismos: cada PC con su GPU

**Texto:**
- La PC 1 calcula los sismos **1–16** y la PC 2 los **17–32**, cada una en su GPU.
- Durante los 4 900 pasos **las PCs no se hablan**.
- Al final, un solo mensaje (**MPI_Gather**) de **1.9 KB** con el resumen de cada sismo.
- ¿Por qué no repartir por pisos? Habría que comunicarse en cada paso: 4 900 mensajes × 130 ms ≈ **10 minutos esperando la red**.
- 2 procesos en la misma GPU **no ayudan** (0.99×): hace falta OTRA GPU.

**Dibujar:** dos cajas "PC 1 · GTX 1660 SUPER · sismos 1–16" y "PC 2 (Memo) · GTX 1660 SUPER · sismos 17–32", unidas por una flecha "Tailscale (VPN) · MPI · 1.9 KB al final"; debajo, barras de tiempo: 13.78 s (1 GPU) vs 6.95 s (2 GPUs).

**Nota:** "La clave fue repartir por sismos para comunicarse una sola vez. Por eso, aunque la VPN es lenta, casi duplicamos la velocidad."

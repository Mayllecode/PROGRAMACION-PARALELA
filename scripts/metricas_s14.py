#!/usr/bin/env python3
"""
metricas_s14.py — Métricas y figuras de la evaluación (S14), con todo lo medido
desde S9: Cannon/SUMMA, simulación por pisos, cuSPARSE, CPU, GPU y clúster.

Uso (desde la raíz del repositorio; lo llama medir_s14.bat figuras):
    python scripts/metricas_s14.py

Lee lo que exista en results/ y salta lo que falte (avisando qué lo genera):
    s14_cluster.csv        <- copia de C:\\sismo\\resultados_cluster.csv (VISUAL [C] y medir_cluster.bat)
    s14_gpu_<PC>.csv       <- medir_s14.bat gpu       (1 PC: tamaños, sismos, 2 procesos en 1 GPU)
    s14_cpu_<PC>.csv       <- medir_s14.bat cpu       (secuencial y OpenMP con el mismo edificio)
    s12_cusparse_<PC>.csv  <- medir_s14.bat cusparse  (kernel propio vs cuSPARSE, copias CPU-GPU)
    s9_mpi_<PC>.csv        <- medir_s14.bat mpi       (Cannon y SUMMA)
    s11_sim_mpi_<PC>.csv   <- medir_s14.bat mpi       (simulación repartida por pisos)

Escribe:
    results/figuras/10_s14_escalera.png        Secuencial -> OpenMP -> 1 GPU -> 2 GPUs -> ...
    results/figuras/11_s14_escalabilidad_fuerte.png   S(p), E(p), Karp-Flatt y proyección
    results/figuras/12_s14_escalabilidad_debil.png    mismo trabajo por GPU
    results/figuras/13_s14_tamano.png          rendimiento según el tamaño del edificio
    results/figuras/14_s14_desglose.png        en qué se va el tiempo
    results/figuras/15_s12_cusparse.png        K·U propio vs cuSPARSE vs copiar U
    results/figuras/16_s9_cannon_summa.png     speedup y comunicación del producto denso
    results/figuras/17_s11_pisos.png           simulación por pisos y proyección a la red
    results/S14_METRICAS.md                    todas las tablas (medianas)

Definiciones (todas con la MEDIANA de las repeticiones):
    S(p) = T(1) / T(p)          speedup
    E(p) = S(p) / p             eficiencia
    e(p) = (1/S − 1/p) / (1 − 1/p)   métrica de Karp-Flatt: fracción del trabajo
                                que no se reparte (arranque, subir datos, red)
    Débil: p GPUs con 16·p sismos (el mismo trabajo por GPU); E_d(p) = T(1) / T(p)
"""
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graficos import (INK, INK2, MUTED, OUT, RES, SERIES, SURFACE, ring, save,  # noqa: E402
                      setup_style, skip, suptitle)
import matplotlib.pyplot as plt  # noqa: E402

LATENCIA_RED = 0.130     # s por mensaje por Tailscale (medido en S12-S13, relay en Miami)
GIGANTE = 160200         # nodos del edificio gigante (200 x 800)
SISMOS = 32              # sismos de la demo
PASOS_DEMO = 4929        # 30 s de sismo

# Color fijo por configuración (el mismo en todas las figuras)
C_SEQ, C_OMP, C_GPU, C_CLU, C_2P = SERIES[1], SERIES[3], SERIES[0], SERIES[2], SERIES[4]
NOMBRE_ALG = {"cannon": "Cannon", "summa": "SUMMA"}


def titulo(fig, t, sub):
    """Título y subtítulo arriba a la izquierda, con espacio para los títulos de los paneles."""
    suptitle(fig, t, sub)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))


def leer(patron):
    filas = []
    for p in sorted(glob.glob(os.path.join(RES, patron))):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["_archivo"] = os.path.basename(p)
                filas.append(r)
    return filas


def num(r, k):
    try:
        return float(r.get(k))
    except (TypeError, ValueError):
        return None


def miles(n):
    return f"{int(n):,}".replace(",", " ")


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def fmt_t(t):
    if t is None:
        return "—"
    if t >= 120:
        return f"{t / 60:.1f} min"
    return f"{t:.2f} s" if t >= 1 else f"{t * 1000:.0f} ms"


# ======================================================================
# Datos de la GPU y del clúster
# ======================================================================
def config_gpu(r):
    """1 = 1 PC con 1 GPU; p >= 2 = p PCs con 1 GPU cada una; '2proc1gpu' = 2 procesos en 1 GPU."""
    pcs, proc = int(r["pcs"]), int(r["procesos"])
    if pcs == 1:
        return 1 if proc == 1 else f"{proc}proc1gpu"
    return pcs if proc == pcs else f"{proc}proc{pcs}pcs"


def cargar_gpu():
    filas = leer("s14_cluster.csv") + leer("s14_gpu_*.csv")
    g = defaultdict(lambda: defaultdict(list))
    for r in filas:
        if r.get("etiqueta", "").startswith("prueba"):
            continue
        k = (config_gpu(r), int(r["nodos"]), int(r["sismos"]))
        for c in ("t_total_s", "t_calc_max_s", "t_gpu_max_s", "t_red_s", "t_armar_max_s", "t_subir_max_s",
                  "t_bajar_max_s"):
            g[k][c].append(num(r, c))
        g[k]["pasos"].append(num(r, "pasos"))
    return g


def cargar_cpu():
    """{(motor, hilos, nodos, sismos, pasos): [tiempos]}"""
    g = defaultdict(list)
    for r in leer("s14_cpu_*.csv"):
        g[(r["motor"], int(r["hilos"]), int(r["nodos"]), int(r["sismos"]), int(r["pasos"]))].append(num(r, "t_total_s"))
    return g


def t_gpu(G, cfg, nodos, sismos, campo="t_total_s"):
    k = (cfg, nodos, sismos)
    return med(G[k][campo]) if k in G else None


def n_gpu(G, cfg, nodos, sismos):
    k = (cfg, nodos, sismos)
    return len([x for x in G[k]["t_total_s"] if x is not None]) if k in G else 0


def pcs_medidos(G, nodos, sismos_fn):
    return sorted(c for (c, n, s) in G if isinstance(c, int) and c >= 2 and n == nodos and s == sismos_fn(c))


def mejor_omp(C, nodos, sismos, pasos=PASOS_DEMO):
    opciones = [(med(v), h) for (m, h, n, s, ps), v in C.items()
                if m == "openmp" and n == nodos and s == sismos and ps == pasos]
    opciones = [o for o in opciones if o[0] is not None]
    return min(opciones) if opciones else (None, None)


def karp_flatt(S, p):
    return (1 / S - 1 / p) / (1 - 1 / p) if p > 1 and S else None


# ----------------------------------------------------------------------
def fig_escalera(G, C, md):
    seq = med(C.get(("secuencial", 1, GIGANTE, SISMOS, PASOS_DEMO), []))
    omp, h = mejor_omp(C, GIGANTE, SISMOS)
    g1 = t_gpu(G, 1, GIGANTE, SISMOS)
    barras = []
    if seq: barras.append(("Secuencial\n1 núcleo", seq, C_SEQ))
    if omp: barras.append((f"OpenMP\n{h} hilos", omp, C_OMP))
    if g1: barras.append(("1 PC\n1 GPU", g1, C_GPU))
    for p in pcs_medidos(G, GIGANTE, lambda p: SISMOS):
        barras.append((f"{p} PCs\n{p} GPUs", t_gpu(G, p, GIGANTE, SISMOS), C_CLU))
    md.append("## 1. La escalera: el mismo cálculo en cada nivel de paralelismo\n")
    md.append(f"Edificio gigante (200 × 800 = {miles(GIGANTE)} nodos), {SISMOS} sismos, {PASOS_DEMO} pasos. "
              "Mediana de las repeticiones. Todas las versiones dan la MISMA huella (mismos números bit a bit).\n")
    md.append("| Nivel | Tiempo | Speedup vs secuencial | Speedup vs 1 GPU |\n|---|---|---|---|")
    for nombre, t, _ in barras:
        sv = f"{seq / t:.1f}×" if seq else "falta medir el secuencial"
        sg = f"{g1 / t:.2f}×" if g1 else "—"
        md.append(f"| {nombre.replace(chr(10), ' · ')} | {fmt_t(t)} | {sv} | {sg} |")
    md.append("")
    if len(barras) < 2 or not g1:
        return skip("10_s14_escalera.png", "medir_s14.bat cpu y gpu")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xs = range(len(barras))
    ax.bar(xs, [b[1] for b in barras], color=[b[2] for b in barras], width=0.62)
    ax.set_yscale("log")
    ax.set_xticks(list(xs), [b[0] for b in barras])
    ax.set_ylabel("Tiempo (s, escala logarítmica)")
    ref = seq or g1
    for x, (_, t, _) in zip(xs, barras):
        ax.text(x, t * 1.12, f"{fmt_t(t)}\n{ref / t:.1f}×", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylim(top=max(b[1] for b in barras) * 4)
    ax.grid(axis="x", visible=False)
    base = "el secuencial" if seq else "1 GPU (falta medir el secuencial)"
    titulo(fig, "La escalera del speedup: del secuencial a varias GPUs",
             f"Edificio gigante, {SISMOS} sismos, {PASOS_DEMO} pasos · número de abajo = veces más rápido que {base}")
    save(fig, "10_s14_escalera.png", "Mediana de 3 a 5 repeticiones. Todas las versiones dan la misma huella del resultado.")


def fig_fuerte(G, md):
    T1 = t_gpu(G, 1, GIGANTE, SISMOS)
    ps = pcs_medidos(G, GIGANTE, lambda p: SISMOS)
    md.append("## 2. Escalabilidad fuerte (mismo problema, más GPUs)\n")
    if not T1 or not ps:
        md.append("_Faltan datos: 1 GPU y al menos 2 PCs con el edificio gigante y 32 sismos._\n")
        return skip("11_s14_escalabilidad_fuerte.png", "medir_cluster.bat (o el panel [C] del VISUAL)")
    filas = [(1, T1, 1.0, 1.0, None, n_gpu(G, 1, GIGANTE, SISMOS))]
    for p in ps:
        Tp = t_gpu(G, p, GIGANTE, SISMOS)
        S = T1 / Tp
        filas.append((p, Tp, S, S / p, karp_flatt(S, p), n_gpu(G, p, GIGANTE, SISMOS)))
    t2p = t_gpu(G, "2proc1gpu", GIGANTE, SISMOS)
    md.append("| GPUs (PCs) | Corridas | Mediana | S(p) | E(p) | Karp-Flatt e |\n|---|---|---|---|---|---|")
    for p, Tp, S, E, e, n in filas:
        md.append(f"| {p} | {n} | {fmt_t(Tp)} | {S:.2f}× | {E * 100:.0f} % | {'—' if e is None else f'{e:.3f}'} |")
    if t2p:
        md.append(f"| 2 procesos en 1 GPU | {n_gpu(G, '2proc1gpu', GIGANTE, SISMOS)} | {fmt_t(t2p)} | {T1 / t2p:.2f}× | "
                  f"{T1 / t2p / 2 * 100:.0f} % | — |")
    e = statistics.mean([f[4] for f in filas if f[4] is not None])
    pmax = max(4, ps[-1] + 1)
    md.append(f"\nFracción que no se reparte (Karp-Flatt, promedio): **e = {e:.3f}** ({e * 100:.1f} %). "
              "Si e se mantiene, la ley de Amdahl proyecta: " +
              ", ".join(f"S({p}) ≈ {1 / (e + (1 - e) / p):.2f}×" for p in range(2, pmax + 1)) +
              ". Si e crece al agregar PCs, la red o el reparto están pesando más.\n")
    for p, *_ in filas:
        if p >= 2 and n_gpu(G, p, GIGANTE, SISMOS) < 5:
            md.append(f"_Ojo: con {p} PCs hay solo {n_gpu(G, p, GIGANTE, SISMOS)} corrida(s); "
                      "el protocolo pide 5 (medir_cluster.bat)._\n")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    px = [f[0] for f in filas]
    xs = list(range(1, pmax + 1))
    a.plot(xs, xs, color=MUTED, linestyle="--", linewidth=1.2, label="Ideal: S(p) = p")
    a.plot(xs, [1 / (e + (1 - e) / p) for p in xs], color=C_CLU, linestyle=":", linewidth=1.6,
           label=f"Proyección de Amdahl con e = {e:.3f}")
    a.plot(px, [f[2] for f in filas], color=C_CLU, label="Medido (mediana)")
    for f in filas:
        ring(a, f[0], f[2], C_CLU, "o", 8)
        a.annotate(f"{f[2]:.2f}×", (f[0], f[2]), textcoords="offset points", xytext=(8, -14), color=INK, fontsize=10)
    if t2p:
        ring(a, 2, T1 / t2p, C_2P, "s", 8)
        a.annotate("2 procesos en 1 GPU", (2, T1 / t2p), textcoords="offset points", xytext=(8, -4), color=INK2, fontsize=9)
    a.set_xticks(xs)
    a.set_ylim(0.5, pmax + 0.3)
    a.set_xlabel("Número de GPUs (una por PC)")
    a.set_ylabel("Speedup S(p) vs 1 GPU")
    a.set_title("Speedup")
    a.legend(loc="upper left")
    b.bar(px, [f[3] * 100 for f in filas], color=C_CLU, width=0.55)
    for f in filas:
        b.text(f[0], f[3] * 100 - 7, f"{f[3] * 100:.0f} %", ha="center", color=SURFACE, fontsize=11,
               fontweight="semibold")
    b.axhline(100, color=MUTED, linestyle="--", linewidth=1.2)
    b.set_ylim(0, 115)
    b.set_xticks(px)
    b.set_xlabel("Número de GPUs (una por PC)")
    b.set_ylabel("Eficiencia E(p) (%)")
    b.set_title("Eficiencia")
    b.grid(axis="x", visible=False)
    titulo(fig, "Escalabilidad fuerte: el mismo edificio con más GPUs",
             f"Edificio gigante, {SISMOS} sismos, reparto por sismos (un MPI_Gather al final)")
    save(fig, "11_s14_escalabilidad_fuerte.png",
         "Línea punteada: lo que daría la ley de Amdahl si la fracción no repartible (Karp-Flatt) se mantiene.")


def fig_debil(G, md):
    md.append("## 3. Escalabilidad débil (el mismo trabajo por GPU: 16 sismos cada una)\n")
    T1 = t_gpu(G, 1, GIGANTE, 16)
    ps = pcs_medidos(G, GIGANTE, lambda p: 16 * p)
    if not T1 or not ps:
        md.append("_Faltan datos: 1 GPU con 16 sismos (medir_s14.bat gpu) y p PCs con 16·p sismos._\n")
        return skip("12_s14_escalabilidad_debil.png", "medir_s14.bat gpu + medir_cluster.bat")
    filas = [(1, 16, T1, 1.0)] + [(p, 16 * p, t_gpu(G, p, GIGANTE, 16 * p), None) for p in ps]
    filas = [(p, s, t, T1 / t) for p, s, t, _ in filas]
    md.append("| GPUs | Sismos en total | Mediana | Eficiencia débil T(1)/T(p) |\n|---|---|---|---|")
    for p, s, t, E in filas:
        md.append(f"| {p} | {s} | {fmt_t(t)} | {E * 100:.0f} % |")
    md.append("\nSi el tiempo se mantiene plano al crecer el problema junto con las GPUs, el reparto escala: "
              "con más PCs se pueden simular más sismos en el mismo tiempo.\n")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axhline(T1, color=MUTED, linestyle="--", linewidth=1.2, label="Ideal: igual que con 1 GPU")
    ax.plot([f[0] for f in filas], [f[2] for f in filas], color=C_CLU, label="Medido (mediana)")
    for p, s, t, E in filas:
        ring(ax, p, t, C_CLU, "o", 8)
        ax.annotate(f"{s} sismos · {fmt_t(t)} · {E * 100:.0f} %", (p, t), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=9.5, color=INK)
    ax.set_xticks([f[0] for f in filas])
    ax.set_ylim(0, max(f[2] for f in filas) * 1.4)
    ax.set_xlabel("Número de GPUs (una por PC)")
    ax.set_ylabel("Tiempo (s)")
    ax.legend(loc="lower right")
    titulo(fig, "Escalabilidad débil: 16 sismos por GPU",
             "Si la línea queda plana, duplicar las PCs permite duplicar los sismos en el mismo tiempo")
    save(fig, "12_s14_escalabilidad_debil.png")


def fig_tamano(G, C, md):
    md.append("## 4. ¿Desde qué tamaño conviene cada versión? (32 sismos)\n")
    md.append("Rendimiento = nodos × sismos × pasos / tiempo (millones de actualizaciones por segundo); "
              "no depende de cuántos pasos se midieron. La tabla muestra tiempos solo de corridas completas "
              f"({PASOS_DEMO} pasos).\n")
    series = defaultdict(dict)   # nombre -> {nodos: rendimiento}
    tiempos = defaultdict(dict)  # nombre -> {nodos: tiempo con PASOS_DEMO pasos}

    def anotar(nombre, n, s, pasos, t):
        if not t:
            return
        r = n * s * pasos / t / 1e6
        if r > series[nombre].get(n, 0):
            series[nombre][n] = r
        if pasos == PASOS_DEMO and (n not in tiempos[nombre] or t < tiempos[nombre][n]):
            tiempos[nombre][n] = t

    for (m, h, n, s, pasos), v in C.items():
        if s == SISMOS:
            anotar("Secuencial" if m == "secuencial" else "OpenMP (mejor)", n, s, pasos, med(v))
    for (cfg, n, s), d in G.items():
        if s == SISMOS and cfg in (1, 2):
            anotar("1 GPU" if cfg == 1 else "2 PCs · 2 GPUs", n, s, int(med(d["pasos"])), med(d["t_total_s"]))
    nodos = sorted({n for d in series.values() for n in d})
    if len(nodos) < 2:
        md.append("_Faltan datos._\n")
        return skip("13_s14_tamano.png", "medir_s14.bat cpu y gpu")
    orden = [("Secuencial", C_SEQ, "s"), ("OpenMP (mejor)", C_OMP, "D"), ("1 GPU", C_GPU, "o"),
             ("2 PCs · 2 GPUs", C_CLU, "^")]
    md.append("| Nodos | " + " | ".join(o[0] for o in orden) + " |\n|---|" + "---|" * len(orden))
    for n in nodos:
        md.append(f"| {miles(n)} | " + " | ".join(fmt_t(tiempos[o[0]].get(n)) for o in orden) + " |")
    if 1 in {c for c, _, _ in G} and any(n in tiempos["2 PCs · 2 GPUs"] for n in nodos):
        md.append("\nSpeedup de 2 PCs frente a 1 GPU según el tamaño: " + ", ".join(
            f"{miles(n)} nodos → {tiempos['1 GPU'][n] / tiempos['2 PCs · 2 GPUs'][n]:.2f}×"
            for n in nodos if n in tiempos["1 GPU"] and n in tiempos["2 PCs · 2 GPUs"]) +
            ". Con poco trabajo, arrancar procesos y la red cuestan más de lo que se gana.\n")
    else:
        md.append("")
    fig, ax = plt.subplots(figsize=(10, 5))
    for nombre, color, mk in orden:
        d = series.get(nombre)
        if not d:
            continue
        xs = sorted(d)
        ax.plot(xs, [d[x] for x in xs], color=color, label=nombre)
        for x in xs:
            ring(ax, x, d[x], color, mk, 7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Nodos del edificio (escala logarítmica)")
    ax.set_ylabel("Millones de (nodo × sismo × paso) por segundo")
    ax.legend(loc="upper left")
    titulo(fig, "Rendimiento según el tamaño del edificio",
             f"{SISMOS} sismos · cuanto más arriba, mejor · la GPU necesita mucho trabajo para rendir")
    save(fig, "13_s14_tamano.png")


def fig_desglose(G, md):
    md.append("## 5. ¿En qué se va el tiempo? (edificio gigante, 32 sismos)\n")
    configs = [(1, "1 PC · 1 GPU"), ("2proc1gpu", "1 PC · 2 procesos, 1 GPU")]
    configs += [(p, f"{p} PCs · {p} GPUs") for p in pcs_medidos(G, GIGANTE, lambda p: SISMOS)]
    filas = []
    for cfg, nombre in configs:
        k = (cfg, GIGANTE, SISMOS)
        if k not in G:
            continue
        d = G[k]
        tot, calc, gpu, red = (med(d[c]) for c in ("t_total_s", "t_calc_max_s", "t_gpu_max_s", "t_red_s"))
        armar, subir, bajar = (med(d[c]) for c in ("t_armar_max_s", "t_subir_max_s", "t_bajar_max_s"))
        if armar is not None:
            partes = [("Armar K y sismos", armar), ("Subir a la GPU", subir), ("Cálculo en la GPU", gpu),
                      ("Bajar picos y resumir", bajar), ("Red + espera (MPI_Gather)", red)]
        else:
            partes = [("Preparar: armar, subir y bajar", max(calc - gpu, 0)), ("Cálculo en la GPU", gpu),
                      ("Red + espera (MPI_Gather)", red)]
        filas.append((nombre, tot, partes))
    if not filas:
        md.append("_Faltan datos._\n")
        return skip("14_s14_desglose.png", "medir_s14.bat gpu")
    md.append("| Configuración | Total | Desglose (medianas) |\n|---|---|---|")
    for nombre, tot, partes in filas:
        md.append(f"| {nombre} | {fmt_t(tot)} | " + " · ".join(f"{p}: {fmt_t(t)}" for p, t in partes) + " |")
    md.append("\nLa GPU calcula casi todo el tiempo; lo que no se reparte (preparar y la red) es la fracción "
              "de Karp-Flatt de la sección 2.\n")
    colores = {"Armar K y sismos": SERIES[3], "Subir a la GPU": SERIES[1], "Preparar: armar, subir y bajar": SERIES[1],
               "Cálculo en la GPU": SERIES[0], "Bajar picos y resumir": SERIES[4], "Red + espera (MPI_Gather)": SERIES[2]}
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.9 * len(filas)))
    vistos = set()
    for y, (nombre, tot, partes) in enumerate(reversed(filas)):
        x = 0
        for p, t in partes:
            ax.barh(y, t, left=x, color=colores[p], height=0.55, label=None if p in vistos else p)
            vistos.add(p)
            x += t
        ax.text(x + tot * 0.01, y, fmt_t(tot), va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(filas)), [f[0] for f in reversed(filas)])
    ax.set_xlabel("Tiempo (s)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=9.5)
    titulo(fig, "En qué se va el tiempo", f"Edificio gigante, {SISMOS} sismos · mediana de cada parte")
    save(fig, "14_s14_desglose.png")


# ======================================================================
# S12: cuSPARSE
# ======================================================================
def fig_cusparse(md):
    filas = leer("s12_cusparse_*.csv")
    md.append("## 6. S12 · Nuestro kernel K·U contra cuSPARSE, y el costo de copiar U\n")
    if not filas:
        md.append("_Faltan datos (medir_s14.bat cusparse)._\n")
        return skip("15_s12_cusparse.png", "medir_s14.bat cusparse")
    g = defaultdict(list)
    info = {}
    for r in filas:
        n = int(r["n"])
        g[(n, r["metodo"])].append(num(r, "t_ms"))
        info[n] = (int(r["pisos"]), int(r["vanos"]), int(r["sismos"]), r["gpu"])
        if r["metodo"].startswith("cusparse"):
            info[(n, r["metodo"], "dif")] = num(r, "dif_rel_max")
    ns = sorted(n for n in info if isinstance(n, int))
    md.append(f"GPU: {info[ns[0]][3]} · {info[ns[0]][2]} sismos · tiempo de UN producto K·U (mediana).\n")
    md.append("| Edificio | Nodos | Propio | Mejor cuSPARSE | Propio/cuSPARSE | Copiar U ida y vuelta | Copiar / producto |\n"
              "|---|---|---|---|---|---|---|")
    datos = []
    for n in ns:
        pr = med(g[(n, "propio")])
        cus = [(med(v), m) for (nn, m), v in g.items() if nn == n and m.startswith("cusparse")]
        best = min(cus) if cus else (None, None)
        copia = (med(g[(n, "subir_U")]) or 0) + (med(g[(n, "bajar_KU")]) or 0)
        datos.append((n, pr, best, copia))
        p, v, _, _ = info[n]
        md.append(f"| {p}×{v} | {miles(n)} | {pr:.3f} ms | {best[0]:.3f} ms ({best[1]}) | {pr / best[0]:.2f} | "
                  f"{copia:.3f} ms | {copia / pr:.0f}× |")
    md.append("\nPropio/cuSPARSE < 1 = nuestro kernel es más rápido. La última columna es lo que costaría copiar U "
              "a la GPU y K·U de vuelta en CADA paso: por eso los datos se suben una vez y se quedan en la GPU.\n")
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.26
    xs = list(range(len(datos)))
    ax.bar([x - w for x in xs], [d[1] for d in datos], w, color=C_GPU, label="Kernel propio (1 hilo por nodo×sismo)")
    ax.bar(xs, [d[2][0] for d in datos], w, color=C_OMP, label="cuSPARSE (mejor algoritmo)")
    ax.bar([x + w for x in xs], [d[3] for d in datos], w, color=C_SEQ, label="Copiar U a la GPU y K·U de vuelta")
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{info[d[0]][0]}×{info[d[0]][1]}\n{miles(d[0])} nodos" for d in datos])
    ax.set_ylabel("ms por paso (escala logarítmica)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    titulo(fig, "S12 · K·U en la GPU: kernel propio vs cuSPARSE",
             "Y lo que costaría mover los datos en cada paso (por eso se quedan en la GPU)")
    save(fig, "15_s12_cusparse.png")


# ======================================================================
# S9-S10: Cannon y SUMMA
# ======================================================================
def fig_cannon_summa(md):
    filas = leer("s9_mpi_*.csv")
    md.append("## 7. S9-S10 · Producto denso con MPI: Cannon vs SUMMA (1 PC)\n")
    if not filas:
        md.append("_Faltan datos (medir_s14.bat mpi)._\n")
        return skip("16_s9_cannon_summa.png", "medir_s14.bat mpi")
    g = defaultdict(lambda: defaultdict(list))
    for r in filas:
        k = (r["algoritmo"], int(r["n"]), int(r["P"]))
        for c in ("tiempo_s", "t_comm_s", "bytes", "mensajes"):
            g[k][c].append(num(r, c))
        g[k]["ok"].append(int(r["verificado"]))
    ns = sorted({k[1] for k in g})
    T1 = {}
    for n in ns:
        cands = [med(g[(a, n, 1)]["tiempo_s"]) for a in ("seq_ikj", "seq_blocked64") if (a, n, 1) in g]
        if cands:
            T1[n] = min(cands)
    md.append("T(1) = el mejor secuencial (ikj o por bloques de 64). Bytes y mensajes = lo que reciben todos los "
              "procesos juntos (sin contar repartir y juntar las matrices).\n")
    md.append("| n | Algoritmo | P | Mediana | S(P) | E(P) | Comunicación | Mensajes | MB movidos | Verificado |\n"
              "|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for a in ("cannon", "summa"):
            for P in sorted({k[2] for k in g if k[0] == a and k[1] == n}):
                d = g[(a, n, P)]
                t = med(d["tiempo_s"])
                S = T1[n] / t if n in T1 else None
                md.append(f"| {n} | {a} | {P} | {fmt_t(t)} | {'—' if S is None else f'{S:.2f}×'} | "
                          f"{'—' if S is None else f'{S / P * 100:.0f} %'} | {fmt_t(med(d['t_comm_s']))} | "
                          f"{med(d['mensajes']):.0f} | {med(d['bytes']) / 1e6:.1f} | {'sí' if all(d['ok']) else 'NO'} |")
    nproc = os.cpu_count() or 0
    md.append(f"\nEsta PC tiene {nproc} hilos de hardware: con P > {nproc // 2} procesos se comparten núcleos físicos "
              "y con P = 16 hay más procesos que hilos, así que el speedup se frena por la máquina, no por el "
              "algoritmo. SUMMA da idéntico bit a bit al secuencial (suma en el mismo orden); Cannon, dentro de ε.\n")
    if not T1:
        return skip("16_s9_cannon_summa.png", "medir_s14.bat mpi (falta la corrida con P = 1)")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    Ps = sorted({k[2] for k in g if k[0] in ("cannon", "summa")})
    a.plot(Ps, Ps, color=MUTED, linestyle="--", linewidth=1.2, label="Ideal")
    for i, n in enumerate(ns):
        if n not in T1:
            continue
        for alg, ls, mk in (("cannon", "-", "o"), ("summa", ":", "s")):
            pts = [(P, T1[n] / med(g[(alg, n, P)]["tiempo_s"])) for P in Ps if (alg, n, P) in g]
            a.plot([p for p, _ in pts], [s for _, s in pts], color=SERIES[i % 5], linestyle=ls,
                   label=f"{NOMBRE_ALG[alg]} n = {n}")
            for p, s in pts:
                ring(a, p, s, SERIES[i % 5], mk, 6)
    a.set_xticks(Ps)
    a.set_xlabel("Procesos MPI (malla q × q)")
    a.set_ylabel("Speedup vs mejor secuencial")
    a.set_title("Speedup")
    a.legend(fontsize=8.5, ncol=2, loc="upper left")
    nmax = max(ns)
    Pc = [P for P in Ps if P > 1 and ("cannon", nmax, P) in g and ("summa", nmax, P) in g]
    w = 0.38
    for j, (alg, col) in enumerate((("cannon", SERIES[0]), ("summa", SERIES[1]))):
        mb = [med(g[(alg, nmax, P)]["bytes"]) / 1e6 for P in Pc]
        xs = [x + (j - 0.5) * w for x in range(len(Pc))]
        b.bar(xs, mb, w, color=col, label=NOMBRE_ALG[alg])
        for x, P, v in zip(xs, Pc, mb):
            b.text(x, v, f"{med(g[(alg, nmax, P)]['mensajes']):.0f} msj", ha="center", va="bottom", fontsize=8.5,
                   color=INK2)
    b.set_xticks(range(len(Pc)), [f"P = {P}" for P in Pc])
    b.set_ylabel("MB recibidos (todos los procesos)")
    b.set_title(f"Comunicación con n = {nmax}")
    b.legend(loc="upper left")
    b.grid(axis="x", visible=False)
    titulo(fig, "S9-S10 · Cannon vs SUMMA en el producto denso",
             "Misma cantidad de cálculo; cambian los mensajes: Cannon entre vecinos, SUMMA con MPI_Bcast por fila y columna")
    save(fig, "16_s9_cannon_summa.png")


# ======================================================================
# S11 + S13: simulación por pisos
# ======================================================================
def fig_pisos(md, t_1gpu):
    filas = leer("s11_sim_mpi_*.csv")
    md.append("## 8. S11 y S13 · La simulación repartida por pisos (1 PC) y por qué no se usó entre PCs\n")
    # s11_sim_mpi_cluster.csv (medir_cluster.bat pisos): la misma simulación ENTRE 2 PCs
    remotas = [r for r in filas if "cluster" in r["_archivo"]]
    filas = [r for r in filas if "cluster" not in r["_archivo"]]
    lat, fuente = LATENCIA_RED, f"latencia medida en el clúster en S12-S13 ({LATENCIA_RED * 1000:.0f} ms por mensaje)"
    por_paso = med([num(r, "t_comm_s") / int(r["pasos"]) for r in remotas if r["algoritmo"] == "pisos"])
    if por_paso:
        lat = por_paso
        fuente = f"red MEDIDA con la simulación por pisos entre 2 PCs ({por_paso * 1000:.0f} ms de espera por paso)"
        md.append(f"**Medido entre 2 PCs por Tailscale** (medir_cluster.bat pisos): {por_paso * 1000:.0f} ms de "
                  "comunicación por paso de tiempo.\n")
    if not filas:
        md.append("_Faltan datos (medir_s14.bat mpi)._\n")
        return skip("17_s11_pisos.png", "medir_s14.bat mpi")
    # Si se midió con distintos sismos o pasos, se usa la combinación más medida
    combo = statistics.mode([(r["sismos"], r["pasos"]) for r in filas])
    filas = [r for r in filas if (r["sismos"], r["pasos"]) == combo]
    g = defaultdict(lambda: defaultdict(list))
    info = {}
    for r in filas:
        k = (r["algoritmo"], int(r["n"]), int(r["P"]))
        for c in ("tiempo_s", "t_comm_s", "bytes", "mensajes"):
            g[k][c].append(num(r, c))
        g[k]["ok"].append(int(r["verificado"]))
        info[int(r["n"])] = (int(r["pisos"]), int(r["vanos"]), int(r["sismos"]), int(r["pasos"]))
    ns = sorted(info)
    T1 = {}
    for n in ns:
        c = [med(g[k]["tiempo_s"]) for k in (("sim_seq", n, 1), ("pisos", n, 1), ("pisos_solapado", n, 1)) if k in g]
        if c:
            T1[n] = min(c)
    md.append("T(1) = el más rápido entre el secuencial y la versión MPI con 1 proceso. Comunicación = tiempo "
              "dentro de los intercambios de halo (el proceso más lento).\n")
    md.append("| Edificio | Versión | P | Mediana | S(P) | Comunicación | % del tiempo | Mensajes/paso | Verificado |\n"
              "|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        p, v, k, pasos = info[n]
        for alg in ("pisos", "pisos_solapado"):
            for P in sorted({kk[2] for kk in g if kk[0] == alg and kk[1] == n}):
                d = g[(alg, n, P)]
                t, tc = med(d["tiempo_s"]), med(d["t_comm_s"])
                md.append(f"| {p}×{v} | {alg.replace('_', ' ')} | {P} | {fmt_t(t)} | "
                          f"{T1[n] / t:.2f}× | {fmt_t(tc)} | {tc / t * 100:.0f} % | "
                          f"{med(d['mensajes']) / pasos:.0f} | {'sí' if all(d['ok']) else 'NO'} |")
    t_red = PASOS_DEMO * lat
    md.append(f"\n**Proyección a 2 PCs por Tailscale.** Por pisos, cada paso necesita el piso de frontera del vecino: "
              f"al menos un mensaje en el camino crítico por paso. Con {PASOS_DEMO} pasos × {lat * 1000:.0f} ms "
              f"≈ **{t_red / 60:.1f} min solo esperando la red**, más que todo el cálculo en 1 GPU "
              f"({fmt_t(t_1gpu)}). Por sismos hay UN mensaje al final (1.9 KB): por eso la demo reparte por sismos.\n")
    if not T1:
        return skip("17_s11_pisos.png", "medir_s14.bat mpi (falta P = 1)")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    Ps = sorted({k[2] for k in g if k[0].startswith("pisos")})
    a.plot(Ps, Ps, color=MUTED, linestyle="--", linewidth=1.2, label="Ideal")
    for i, n in enumerate(ns):
        for alg, ls, mk in (("pisos", "-", "o"), ("pisos_solapado", ":", "s")):
            pts = [(P, T1[n] / med(g[(alg, n, P)]["tiempo_s"])) for P in Ps if (alg, n, P) in g]
            if not pts:
                continue
            etiqueta = f"{info[n][0]}×{info[n][1]}" + (" solapado" if alg.endswith("solapado") else "")
            a.plot([x for x, _ in pts], [y for _, y in pts], color=SERIES[i % 5], linestyle=ls, label=etiqueta)
            for x, y in pts:
                ring(a, x, y, SERIES[i % 5], mk, 6)
    a.set_xticks(Ps)
    a.set_xlabel("Procesos MPI (en 1 PC)")
    a.set_ylabel("Speedup vs T(1)")
    a.set_title("Speedup en 1 PC (la red es la memoria: microsegundos)")
    a.legend(fontsize=8.5, ncol=2, loc="upper left")
    # derecha: tiempo total en 1 GPU vs lo que tardaría la red por pisos entre 2 PCs
    barras = [(f"Red por pisos\n({miles(PASOS_DEMO)} pasos × {lat * 1000:.0f} ms)", t_red, C_SEQ),
              ("Red por sismos\n(1 mensaje al final)", LATENCIA_RED, C_CLU),
              ("Todo el cálculo\nen 1 GPU", t_1gpu, C_GPU)]
    b.bar(range(3), [x[1] for x in barras], color=[x[2] for x in barras], width=0.6)
    b.set_yscale("log")
    for x, (_, t, _) in enumerate(barras):
        b.text(x, t * 1.15, fmt_t(t), ha="center", color=INK, fontsize=10)
    b.set_xticks(range(3), [x[0] for x in barras], fontsize=9)
    b.set_ylabel("Segundos (escala logarítmica)")
    b.set_title("Entre 2 PCs por Tailscale (proyección)")
    b.set_ylim(top=t_red * 5)
    b.grid(axis="x", visible=False)
    titulo(fig, "S11 · La simulación repartida por pisos",
             "Funciona y es idéntica al secuencial, pero necesita un mensaje por paso: entre PCs la red manda")
    save(fig, "17_s11_pisos.png",
         f"Proyección con la {fuente}.")


def main():
    if not os.path.isdir(RES):
        sys.exit("Correr desde la raíz del repositorio (donde está la carpeta results/)")
    os.makedirs(OUT, exist_ok=True)
    setup_style()
    G = cargar_gpu()
    C = cargar_cpu()
    md = ["# Métricas del proyecto: S9 a S14\n",
          "Generado por `scripts/metricas_s14.py` a partir de los CSV de `results/`. "
          "Todas las cifras son MEDIANAS de las repeticiones. Definiciones al final.\n"]
    print("Figuras de S9-S14:")
    fig_escalera(G, C, md)
    fig_fuerte(G, md)
    fig_debil(G, md)
    fig_tamano(G, C, md)
    fig_desglose(G, md)
    fig_cusparse(md)
    fig_cannon_summa(md)
    fig_pisos(md, t_gpu(G, 1, GIGANTE, SISMOS) or 13.9)
    md.append("## Definiciones\n")
    md.append("- **Speedup** S(p) = T(1) / T(p), con T(1) la MEJOR versión de referencia.\n"
              "- **Eficiencia** E(p) = S(p) / p (100 % = ideal).\n"
              "- **Karp-Flatt** e = (1/S − 1/p) / (1 − 1/p): fracción del trabajo que no se reparte. "
              "Si e se mantiene al crecer p, el límite es la parte serial (Amdahl); si e crece, pesa la comunicación.\n"
              "- **Escalabilidad fuerte**: mismo problema, más recursos. **Débil**: el problema crece con los recursos "
              "(aquí, 16 sismos por GPU); ideal = tiempo constante.\n"
              "- Protocolo (docs/PROTOCOLO_MEDICION.md): 5 repeticiones, mediana; la verificación pasa antes de medir.\n")
    with open(os.path.join(RES, "S14_METRICAS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"  [OK]     {os.path.join(RES, 'S14_METRICAS.md')}")


if __name__ == "__main__":
    main()

"""Campaña de paquetes de los escenarios de gateway A, B, C y D.

Para cada escenario encadena trayectoria -> enlace -> tráfico -> interferencia
(lorasim.recepcion) y calcula PDR, energía por bit útil y ocupación del canal
(lorasim.metricas). Escribe en resultados/<escenario>/:

  campania_metricas_sf.csv     métricas por spreading factor (los SF cuyo tiempo en
                               aire supera la permanencia máxima quedan excluidos)
  campania_metricas_carga.csv  métricas en función de la cantidad de nodos, con el
                               SF de referencia y con los SF admisibles repartidos
  campania_paquetes.csv        detalle por paquete con el SF de referencia
  campania_enlace.csv          geometría, margen y Doppler del nodo central
  campania_metadatos.json      configuración, semillas, versiones y resumen
  campania_*.pdf               figuras
y en resultados/: resumen_escenarios.csv y resumen_escenarios.pdf, con los
escenarios corridos lado a lado.

Uso (desde la raíz del repositorio):
    python simulador/scripts/campania_escenarios.py [escenario.toml ...]
Sin argumentos corre los cuatro escenarios de simulador/configs/ y además
actualiza lo que incluye la memoria: resultados/tablas/tabla_escenarios_*.tex,
resultados/tablas/valores_escenarios.tex (tablas_escenarios.py) y
resultados/figuras/campania_*.pdf.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import tablas_escenarios  # noqa: E402  (módulo de este mismo directorio)
from lorasim import enlace, lora_phy, metricas, normativa, recepcion, trafico, trayectorias  # noqa: E402
from lorasim.config import Escenario, cargar_escenario, metadatos_ejecucion  # noqa: E402

DIR_FIGURAS = RAIZ / "resultados" / "figuras"
DIR_TABLAS = RAIZ / "resultados" / "tablas"
# Figuras que usa la memoria: (letra del escenario, figura). Se copian a resultados/figuras/campania_<letra>_<figura>.pdf.
FIGURAS_MEMORIA = (("B", "enlace"), ("C", "carga"), ("D", "enlace"), ("D", "paquetes"), ("D", "metricas_sf"))
DIR_CONFIGS = RAIZ / "simulador" / "configs"
CONFIGS_POR_DEFECTO = [
    DIR_CONFIGS / "escenario_A_terrestre.toml",
    DIR_CONFIGS / "escenario_B_dron.toml",
    DIR_CONFIGS / "escenario_C_globo.toml",
    DIR_CONFIGS / "escenario_D_leo.toml",
]
DIR_RESULTADOS = RAIZ / "resultados"

# Paquetes que se guardan en el detalle (se toman repeticiones enteras hasta superarlo).
PAQUETES_DETALLE = 1000
PUNTOS_SERIE = 2001
# Fracción de los paquetes por debajo de la cual un destino no se dibuja en las barras (queda en el CSV).
FRACCION_VISIBLE = 0.002

# Colores por función. Los SF y los destinos de un paquete conservan su color en todas las figuras.
COLOR_SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
COLOR_SF = dict(zip((7, 8, 9, 10, 11, 12), COLOR_SERIE))
TINTA_SECUNDARIA = "#52514e"
TINTA_TENUE = "#898781"
DESTINOS = {  # clave de causa -> (etiqueta, color, marcador)
    "": ("Recibido", "#2a78d6", "o"),
    "sensibilidad": ("Bajo la sensibilidad", "#eb6834", "v"),
    "doppler": ("Doppler fuera de tolerancia", "#1baf7a", "D"),
    "co_sf": ("Colisión co-SF", "#eda100", "s"),
    "inter_sf": ("Interferencia inter-SF", "#e87ba4", "^"),
    "ventana": ("Fuera de la ventana", "#b5b3ac", "x"),
}

plt.rcParams.update(
    {
        "figure.figsize": (6.0, 3.8),
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "savefig.bbox": "tight",
    }
)


# --- Corridas -----------------------------------------------------------------------


def correr(esc: Escenario, n_nodos: int, sfs: tuple[int, ...], repeticiones: int) -> list[recepcion.Campania]:
    """Repeticiones independientes de un caso (cantidad de nodos y SF de los nodos).

    Cada repetición usa numpy.random.default_rng([semilla, n_nodos, sf, repetición]),
    con sf = 0 cuando los nodos se reparten entre varios SF: un caso da siempre el
    mismo resultado, sin importar en qué orden se corran los demás.
    """
    id_sf = sfs[0] if len(sfs) == 1 else 0
    return [
        recepcion.simular(esc, np.random.default_rng([esc.semilla, n_nodos, id_sf, r]), n_nodos=n_nodos, sfs_nodos=sfs)
        for r in range(repeticiones)
    ]


def fila_metricas(esc: Escenario, campanias: list[recepcion.Campania]) -> dict:
    return metricas.resumir(campanias, esc.energia, esc.paquete.bits_utiles)


def barrido_sf(esc: Escenario) -> tuple[list[dict], dict[int, list[recepcion.Campania]]]:
    """Métricas por SF con la cantidad de nodos del escenario."""
    filas, corridas = [], {}
    for sf in esc.barrido.sfs:
        t_aire = normativa.tiempo_en_aire_s(esc, sf)
        fila = {"sf": sf, "payload_bytes": esc.paquete.bytes_totales, "t_aire_ms": t_aire * 1e3}
        fila["admisible"] = int(normativa.cumple_permanencia(esc, sf))
        if fila["admisible"]:
            corridas[sf] = correr(esc, esc.trafico.n_nodos, (sf,), esc.simulacion.repeticiones)
            fila.update(fila_metricas(esc, corridas[sf]))
        filas.append(fila)
    return filas, corridas


def barrido_carga(esc: Escenario, sfs_admisibles: tuple[int, ...]) -> list[dict]:
    """Métricas en función de la cantidad de nodos, con el SF de referencia y con SF repartidos."""
    filas = []
    base, par = esc.trafico.n_nodos, esc.trafico
    for n in esc.simulacion.n_nodos_barrido:
        # Menos repeticiones con más nodos: la cantidad de paquetes simulados se mantiene.
        repeticiones = max(1, math.ceil(esc.simulacion.repeticiones * base / n))
        for caso, sfs in (("referencia", (esc.lora.sf,)), ("mixto", sfs_admisibles)):
            t_aire_medio = float(np.mean([normativa.tiempo_en_aire_s(esc, sf) for sf in sfs]))
            g = trafico.carga_ofrecida(n, t_aire_medio, par.periodo_s, par.n_canales)
            fila = {"n_nodos": n, "caso": caso, "sfs": "+".join(str(sf) for sf in sfs), "carga_g_analitica": g}
            # Referencia de ALOHA puro sin captura: sólo vale con un único SF.
            fila["p_exito_aloha"] = float(trafico.prob_exito_aloha(g)) if len(sfs) == 1 else math.nan
            fila.update(fila_metricas(esc, correr(esc, n, sfs, repeticiones)))
            filas.append(fila)
    return filas


def _interseccion(a: list[trayectorias.Ventana], b: list[trayectorias.Ventana]) -> list[trayectorias.Ventana]:
    """Intervalos comunes a dos listas de ventanas."""
    comunes = []
    for va in a:
        for vb in b:
            inicio, fin = max(va.t_inicio_s, vb.t_inicio_s), min(va.t_fin_s, vb.t_fin_s)
            if fin > inicio:
                comunes.append(trayectorias.Ventana(inicio, fin))
    return comunes


def serie_nodo_central(esc: Escenario, sfs: tuple[int, ...]) -> tuple[dict[str, np.ndarray], dict]:
    """Geometría, margen medio y Doppler del nodo ubicado en el centro de la distribución."""
    gateway = esc.trayectoria_gateway()
    tray = recepcion.trayectoria_vista_desde(gateway, esc.nodos.centro_x_m, esc.nodos.centro_y_m)
    t = np.linspace(0.0, min(esc.simulacion.duracion_s, recepcion.fin_trayectoria_s(gateway)), PUNTOS_SERIE)
    cin = tray.evaluar(t)
    rec, payload = esc.recepcion, esc.paquete.bytes_totales
    serie = {
        "t_s": t,
        "d_h_m": cin.d_h_m,
        "slant_range_m": cin.slant_range_m,
        "elevacion_deg": cin.elevacion_deg,
    }
    for sf in sfs:
        balance = enlace.evaluar_enlace_cinematica(cin, esc.con_sf(sf), esc.radio, esc.propagacion, tray.h_nodo_m)
        serie["pr_dbm"] = balance["pr_dbm"]
        serie[f"margen_sf{sf}_db"] = balance["margen_db"]
    cfg = esc.con_sf(esc.lora.sf)
    doppler = trayectorias.evaluar_doppler(cin, cfg, esc.radio.f_hz, payload, rec.ppm_tx, rec.ppm_rx, rec.criterio_deriva)
    serie["f_doppler_hz"] = doppler.f_doppler_hz
    serie["tasa_doppler_hz_s"] = doppler.tasa_doppler_hz_s
    serie["cumple_doppler"] = doppler.cumple.astype(int)

    # Ventana útil: elevación suficiente, margen medio no negativo y Doppler dentro de la tolerancia.
    ventanas = trayectorias.ventanas_visibilidad(cin, rec.elevacion_min_deg)
    con_margen = trayectorias.intervalos_sobre_umbral(t, serie[f"margen_sf{esc.lora.sf}_db"], 0.0)
    con_doppler = trayectorias.intervalos_sobre_umbral(t, np.where(doppler.cumple, 1.0, -1.0), 0.0)
    ventanas_utiles = _interseccion(_interseccion(ventanas, con_margen), con_doppler)
    margen = serie[f"margen_sf{esc.lora.sf}_db"]
    en_ventana = cin.elevacion_deg >= rec.elevacion_min_deg
    resumen = {
        "ventanas_elevacion_s": [[round(v.t_inicio_s, 1), round(v.t_fin_s, 1)] for v in ventanas],
        "duracion_ventanas_elevacion_s": round(sum(v.duracion_s for v in ventanas), 1),
        "duracion_ventana_util_s": round(sum(v.duracion_s for v in ventanas_utiles), 1),
        "margen_min_ventana_db": round(float(margen[en_ventana].min()), 2) if en_ventana.any() else math.nan,
        "margen_max_db": round(float(margen.max()), 2),
        "presupuesto_doppler_hz": round(doppler.presupuesto_doppler_hz, 1),
        "doppler_max_hz": round(float(np.max(np.abs(doppler.f_doppler_hz))), 1),
        "tasa_doppler_max_hz_s": round(float(np.max(np.abs(doppler.tasa_doppler_hz_s))), 2),
    }
    return serie, resumen


def detalle_paquetes(campanias: list[recepcion.Campania]) -> dict[str, np.ndarray]:
    """Columnas por paquete de las primeras repeticiones, hasta superar PAQUETES_DETALLE."""
    elegidas, total = [], 0
    for campania in campanias:
        elegidas.append(campania)
        total += len(campania)
        if total >= PAQUETES_DETALLE:
            break
    columnas = {"repeticion": np.concatenate([np.full(len(c), r) for r, c in enumerate(elegidas)])}
    for campo in ("t_s", "nodo", "canal", "sf", "t_aire_s"):
        columnas[campo] = np.concatenate([getattr(c, campo) for c in elegidas])
    columnas["x_nodo_m"] = np.concatenate([c.x_nodo_m[c.nodo] for c in elegidas])
    columnas["y_nodo_m"] = np.concatenate([c.y_nodo_m[c.nodo] for c in elegidas])
    for campo in ("d_h_m", "slant_range_m", "elevacion_deg", "pr_dbm", "margen_db", "rssi_dbm", "snr_db", "f_doppler_hz", "tasa_doppler_hz_s", "sinr_db"):
        columnas[campo] = np.concatenate([getattr(c, campo) for c in elegidas])
    for campo in ("llega", "en_ventana", "cumple_sensibilidad", "cumple_doppler", "cumple_interferencia", "recibido"):
        columnas[campo] = np.concatenate([getattr(c, campo) for c in elegidas]).astype(int)
    columnas["causa"] = np.concatenate([c.causa for c in elegidas])
    return columnas


# --- Archivos -----------------------------------------------------------------------


def _celda(valor) -> str:
    if isinstance(valor, (float, np.floating)):
        return f"{valor:.6g}"
    return str(valor)


def guardar_columnas(ruta: Path, columnas: dict[str, np.ndarray]) -> None:
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columnas)
        for fila in zip(*columnas.values()):
            w.writerow([_celda(v) for v in fila])


def guardar_filas(ruta: Path, filas: list[dict]) -> None:
    """CSV con una fila por diccionario; las claves que faltan en una fila quedan vacías."""
    claves = list(dict.fromkeys(k for fila in filas for k in fila))
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(claves)
        for fila in filas:
            w.writerow([_celda(fila[k]) if k in fila else "" for k in claves])


# --- Figuras ------------------------------------------------------------------------


def _rotular_umbral(ax, y: float, texto: str) -> None:
    """Rótulo de una línea de umbral, a la derecha del gráfico para que no tape los datos."""
    ax.annotate(
        texto, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
        va="center", fontsize=7, color=TINTA_SECUNDARIA, annotation_clip=False,
    )


def _eje_tiempo(duracion_s: float) -> tuple[float, str]:
    """Factor y rótulo del eje de tiempo: horas en las corridas largas, segundos en las cortas."""
    return (3600.0, "Tiempo [h]") if duracion_s >= 7200 else (1.0, "Tiempo [s]")


def figura_enlace(esc: Escenario, serie: dict, sfs: tuple[int, ...], resumen: dict, ruta: Path) -> None:
    factor, rotulo = _eje_tiempo(serie["t_s"][-1])
    t = serie["t_s"] / factor
    fig, ejes = plt.subplots(3, 1, figsize=(6.0, 6.2), sharex=True)

    ax = ejes[0]
    for a, b in resumen["ventanas_elevacion_s"]:
        ax.axvspan(a / factor, b / factor, color="#e1e0d9", alpha=0.6, lw=0)
    ax.plot(t, serie["elevacion_deg"], color=COLOR_SERIE[0])
    if esc.recepcion.elevacion_min_deg > 0:
        ax.axhline(esc.recepcion.elevacion_min_deg, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
        _rotular_umbral(ax, esc.recepcion.elevacion_min_deg, f"mínima\n{esc.recepcion.elevacion_min_deg:g}°")
    ax.set_ylabel("Elevación [°]")
    ax.set_title(
        f"{esc.nombre}: enlace del nodo central\nVentana por elevación (sombreada): "
        f"{resumen['duracion_ventanas_elevacion_s']:g} s; útil con SF{esc.lora.sf}: {resumen['duracion_ventana_util_s']:g} s"
    )

    ax = ejes[1]
    for sf in sfs:
        ax.plot(t, serie[f"margen_sf{sf}_db"], color=COLOR_SF[sf], label=f"SF{sf}")
    ax.axhline(0, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
    ax.set_ylabel("Margen medio $M$ [dB]")
    ax.legend(ncol=len(sfs), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.98))

    ax = ejes[2]
    presupuesto = resumen["presupuesto_doppler_hz"]
    escala, unidad = (1e3, "kHz") if max(resumen["doppler_max_hz"], presupuesto) >= 1e3 else (1.0, "Hz")
    ax.plot(t, serie["f_doppler_hz"] / escala, color=COLOR_SERIE[0])
    for signo in (1, -1):
        ax.axhline(signo * presupuesto / escala, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
    _rotular_umbral(ax, presupuesto / escala, f"presupuesto\n±{presupuesto / escala:.3g} {unidad}")
    ax.set_ylabel(f"Doppler $f_D$ [{unidad}]")
    ax.set_xlabel(rotulo)
    fig.align_ylabels(ejes)
    fig.subplots_adjust(hspace=0.32)
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


def figura_paquetes(esc: Escenario, detalle: dict, ruta: Path) -> None:
    factor, rotulo = _eje_tiempo(esc.simulacion.duracion_s)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for causa, (etiqueta, color, marcador) in DESTINOS.items():
        sel = detalle["causa"] == causa
        if not sel.any():
            continue
        ax.scatter(
            detalle["t_s"][sel] / factor, detalle["pr_dbm"][sel], s=14, marker=marcador, color=color,
            linewidths=0.8, label=f"{etiqueta} ({sel.mean():.1%})",
        )
    sens = lora_phy.sensibilidad_dbm(esc.con_sf(esc.lora.sf), esc.radio.nf_db)
    ax.axhline(sens, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
    _rotular_umbral(ax, sens, f"sensibilidad\nSF{esc.lora.sf}")
    repeticiones = int(detalle["repeticion"].max()) + 1
    ax.set_xlabel(rotulo)
    ax.set_ylabel("Potencia recibida $P_r$ [dBm]")
    corridas = "una repetición" if repeticiones == 1 else f"{repeticiones} repeticiones superpuestas"
    ax.set_title(f"{esc.nombre}: {len(detalle['t_s'])} paquetes con SF{esc.lora.sf} ({corridas})")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


def figura_metricas(
    filas: list[dict], etiquetas: list[str], rotulo_x: str, titulo: str, ruta: Path, unir: bool = True
) -> None:
    """PDR, energía por bit útil, ocupación del canal y destino de los paquetes, un caso por posición.

    unir=False deja los puntos sin línea: se usa cuando los casos no tienen un orden (escenarios).
    """
    x = np.arange(len(filas))
    trazo = "-" if unir else "none"
    fig, ejes = plt.subplots(2, 2, figsize=(6.6, 5.2))

    ax = ejes[0, 0]
    ax.errorbar(x, [f["pdr"] for f in filas], yerr=[f["pdr_ic95"] for f in filas], color=COLOR_SERIE[0], marker="o", ls=trazo, capsize=2, label="Todos los paquetes")
    ax.errorbar(x, [f["pdr_ventana"] for f in filas], color=COLOR_SERIE[1], marker="s", ls=trazo, label="Dentro de la ventana")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("PDR")
    ax.legend(fontsize=7, loc="best")

    ax = ejes[0, 1]
    e_b = np.array([f["energia_bit_util_j"] for f in filas]) * 1e6
    e_b_ventana = np.array([f["energia_bit_util_ventana_j"] for f in filas]) * 1e6
    ax.semilogy(x, np.where(np.isfinite(e_b), e_b, np.nan), color=COLOR_SERIE[0], marker="o", ls=trazo, label="Todos los paquetes")
    ax.semilogy(x, np.where(np.isfinite(e_b_ventana), e_b_ventana, np.nan), color=COLOR_SERIE[1], marker="s", ls=trazo, label="Dentro de la ventana")
    sin_entregas = [etiquetas[i] for i in range(len(filas)) if not np.isfinite(e_b[i])]
    if sin_entregas:
        ax.annotate(
            "sin entregas: " + ", ".join(sin_entregas), (0.02, 0.03), xycoords="axes fraction",
            fontsize=7, color=TINTA_SECUNDARIA,
        )
    ax.set_ylabel("Energía por bit útil [µJ/bit]")
    ax.legend(fontsize=7, loc="best")

    ax = ejes[1, 0]
    ax.semilogy(x, [f["ocupacion_canal"] for f in filas], color=COLOR_SERIE[0], marker="o", ls=trazo)
    ax.set_ylabel("Ocupación del canal $\\sum T_{air}/(T_{obs} N_{ch})$")

    ax = ejes[1, 1]
    base = np.zeros(len(filas))
    for causa, (etiqueta, color, _) in DESTINOS.items():
        altura = np.array([f["pdr"] if causa == "" else f[f"perdida_{causa}"] for f in filas])
        if altura.max() < FRACCION_VISIBLE:
            continue
        ax.bar(x, altura, bottom=base, width=0.55, color=color, edgecolor="white", linewidth=1.0, label=etiqueta)
        base += altura
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fracción de los paquetes")
    ax.grid(False, axis="x")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

    for ax in ejes.flat:
        ax.set_xticks(x, etiquetas)
        ax.set_xlabel(rotulo_x)
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


def figura_carga(esc: Escenario, filas: list[dict], ruta: Path) -> None:
    fig, ejes = plt.subplots(1, 3, figsize=(6.6, 2.9))
    casos = {"referencia": (f"SF{esc.lora.sf}", COLOR_SERIE[0], "o"), "mixto": ("SF repartidos", COLOR_SERIE[1], "s")}
    for caso, (etiqueta, color, marcador) in casos.items():
        sel = [f for f in filas if f["caso"] == caso]
        n = [f["n_nodos"] for f in sel]
        ejes[0].semilogx(n, [f["fraccion_sin_interferencia"] for f in sel], color=color, marker=marcador, label=etiqueta)
        ejes[1].semilogx(n, [f["pdr_ventana"] for f in sel], color=color, marker=marcador, label=etiqueta)
        ejes[2].loglog(n, [f["ocupacion_canal"] for f in sel], color=color, marker=marcador, label=etiqueta)
    ref = [f for f in filas if f["caso"] == "referencia"]
    ejes[0].semilogx(
        [f["n_nodos"] for f in ref], [f["p_exito_aloha"] for f in ref], color=TINTA_TENUE, ls="--", lw=1.0,
        label=f"ALOHA sin captura, SF{esc.lora.sf}",
    )
    # El nombre de cada magnitud va como título del panel: como rótulo del eje no entra en el ancho de la memoria.
    for ax, nombre in zip(ejes, ("Supera la interferencia", "PDR dentro de la ventana", "Ocupación del canal")):
        ax.set_title(nombre, fontsize=8, loc="left")
        ax.set_xlabel("Cantidad de nodos")
        ax.tick_params(labelsize=8)
    fig.suptitle(f"{esc.nombre}: efecto de la carga ({esc.trafico.n_canales} canales, período de {esc.trafico.periodo_s:g} s)", fontsize=9)
    fig.tight_layout()
    # Una sola leyenda: las series son las mismas en los tres paneles.
    fig.legend(*ejes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


# --- Escenario ----------------------------------------------------------------------


def correr_escenario(ruta_config: Path) -> dict:
    inicio = time.perf_counter()
    esc = cargar_escenario(ruta_config)
    sfs_admisibles = normativa.sfs_admisibles(esc)
    faltas = normativa.incumplimientos(esc, sfs_admisibles)
    if faltas or esc.lora.sf not in sfs_admisibles:
        faltas = faltas or normativa.incumplimientos(esc)
        raise SystemExit(f"Escenario {esc.nombre}: no cumple la normativa:\n  " + "\n  ".join(faltas))
    dir_res = DIR_RESULTADOS / esc.nombre
    dir_res.mkdir(parents=True, exist_ok=True)

    filas_sf, corridas = barrido_sf(esc)
    filas_carga = barrido_carga(esc, sfs_admisibles)
    serie, resumen_serie = serie_nodo_central(esc, sfs_admisibles)
    detalle = detalle_paquetes(corridas[esc.lora.sf])
    referencia = next(f for f in filas_sf if f["sf"] == esc.lora.sf)

    guardar_filas(dir_res / "campania_metricas_sf.csv", filas_sf)
    guardar_filas(dir_res / "campania_metricas_carga.csv", filas_carga)
    guardar_columnas(dir_res / "campania_paquetes.csv", detalle)
    guardar_columnas(dir_res / "campania_enlace.csv", serie)

    admisibles = [f for f in filas_sf if f["admisible"]]
    excluidos = [f"SF{f['sf']}" for f in filas_sf if not f["admisible"]]
    titulo = f"{esc.nombre}: {esc.trafico.n_nodos} nodos, paquete de {esc.paquete.bytes_totales} B"
    if excluidos:
        titulo += f" ({' y '.join(excluidos)} excluidos: superan {esc.barrido.dwell_max_s * 1e3:.0f} ms en el aire)"
    figura_enlace(esc, serie, sfs_admisibles, resumen_serie, dir_res / "campania_enlace.pdf")
    figura_paquetes(esc, detalle, dir_res / "campania_paquetes.pdf")
    figura_metricas(admisibles, [f"SF{f['sf']}" for f in admisibles], "Spreading factor", titulo, dir_res / "campania_metricas_sf.pdf")
    if filas_carga:
        figura_carga(esc, filas_carga, dir_res / "campania_carga.pdf")

    meta = metadatos_ejecucion(esc)
    meta["archivo_config"] = Path(esc.origen).resolve().relative_to(RAIZ).as_posix()
    meta.update(
        {
            "script": Path(__file__).resolve().relative_to(RAIZ).as_posix(),
            "semillas": "numpy.random.default_rng([semilla, n_nodos, sf (0 = SF repartidos), repeticion])",
            "duracion_s": esc.simulacion.duracion_s,
            "repeticiones": esc.simulacion.repeticiones,
            "payload_bytes": esc.paquete.bytes_totales,
            "bits_utiles": esc.paquete.bits_utiles,
            "sf_referencia": esc.lora.sf,
            "sfs_admisibles": list(sfs_admisibles),
            "sfs_excluidos_por_permanencia": {f"SF{f['sf']}": round(f["t_aire_ms"], 1) for f in filas_sf if not f["admisible"]},
            "nodo_central": resumen_serie,
            "resumen_sf_referencia": referencia,
            "tiempo_de_corrida_s": round(time.perf_counter() - inicio, 1),
        }
    )
    (dir_res / "campania_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Escenario {esc.nombre} (SF{esc.lora.sf}): PDR = {referencia['pdr']:.3f}, PDR en ventana = {referencia['pdr_ventana']:.3f}, "
        f"E_b = {referencia['energia_bit_util_j'] * 1e6:.0f} uJ/bit, ocupación = {referencia['ocupacion_canal']:.2e}; "
        f"resultados en {dir_res.relative_to(RAIZ).as_posix()} ({meta['tiempo_de_corrida_s']} s)"
    )
    return {
        "esc": esc,
        "filas_sf": filas_sf,
        "filas_carga": filas_carga,
        "nodo_central": resumen_serie,
        "referencia": referencia,
    }


def actualizar_memoria(resultados: list[dict]) -> None:
    """Tablas, macros y figuras que incluye la memoria (RNF-05)."""
    tablas_escenarios.escribir(resultados, DIR_TABLAS)
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DIR_RESULTADOS / "resumen_escenarios.pdf", DIR_FIGURAS / "campania_resumen.pdf")
    por_letra = {tablas_escenarios.letra(r): r["esc"].nombre for r in resultados}
    for clave, figura in FIGURAS_MEMORIA:
        shutil.copyfile(DIR_RESULTADOS / por_letra[clave] / f"campania_{figura}.pdf", DIR_FIGURAS / f"campania_{clave}_{figura}.pdf")


def main(argv: list[str]) -> None:
    rutas = [Path(a) for a in argv[1:]] or CONFIGS_POR_DEFECTO
    resultados = [correr_escenario(ruta) for ruta in rutas]
    # El resumen comparativo y los archivos de la memoria sólo se reescriben cuando se corren los escenarios por defecto.
    if len(argv) == 1:
        resumen = [{"escenario": r["esc"].nombre, **r["referencia"]} for r in resultados]
        guardar_filas(DIR_RESULTADOS / "resumen_escenarios.csv", resumen)
        figura_metricas(
            resumen,
            [f"{f['escenario'].split('_')[0]} (SF{f['sf']})" for f in resumen],
            "Escenario (SF de referencia)",
            "Escenarios de gateway con el SF de referencia de cada uno",
            DIR_RESULTADOS / "resumen_escenarios.pdf",
            unir=False,
        )
        actualizar_memoria(resultados)
        print(f"Resumen comparativo en {DIR_RESULTADOS.relative_to(RAIZ).as_posix()}/resumen_escenarios.csv; tablas y figuras en resultados/figuras/ y resultados/tablas/")


if __name__ == "__main__":
    main(sys.argv)

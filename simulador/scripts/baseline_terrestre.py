"""Experimento baseline del escenario A (gateway terrestre estática).

Genera, a partir de un archivo de escenario TOML:
  - resultados/<escenario>/*.csv y metadatos.json
  - resultados/figuras/baseline_*.pdf
  - resultados/tablas/*.tex (incluidas directamente por la memoria LaTeX)

Uso (desde la raíz del repositorio):
    python simulador/scripts/baseline_terrestre.py [ruta/escenario.toml]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lorasim import enlace, geometria, lora_phy, normativa, trayectorias  # noqa: E402
from lorasim.config import Escenario, cargar_escenario, metadatos_ejecucion  # noqa: E402

CONFIG_POR_DEFECTO = RAIZ / "simulador" / "configs" / "escenario_A_terrestre.toml"
# La tabla de deriva por Doppler rate usa la órbita y el paquete del escenario satelital.
CONFIG_DERIVA = RAIZ / "simulador" / "configs" / "escenario_D_leo.toml"
DIR_FIGURAS = RAIZ / "resultados" / "figuras"
DIR_TABLAS = RAIZ / "resultados" / "tablas"

ETIQUETA_MODELO = {
    "espacio_libre": "Espacio libre",
    "log_distancia": "Log-distancia",
    "dos_rayos": "Dos rayos",
}
# Probabilidad objetivo para el alcance con shadowing.
P_OBJETIVO = 0.9
# Tope del rango de velocidades del dron de la tabla de escenarios de la memoria (5 a 15 m/s),
# para la cota de Doppler del capítulo de requerimientos.
V_DRON_MAX_M_S = 15.0
# Referencias de frecuencia del nodo y de la gateway [ppm]: los cristales del ejemplo de la
# AN1200.80 y referencias TCXO (las mismas de simulador/configs/sensibilidad.toml).
REFERENCIAS_FRECUENCIA = (("Cristales", 25.0, 5.0), ("TCXO", 2.0, 2.0))
CRITERIOS_DERIVA = (("paquete", "por paquete"), ("simbolo", "por símbolo"))
# Instantes con que se recorre la ventana para la fracción que cumple los criterios de Doppler.
PUNTOS_VENTANA = 4001

plt.rcParams.update(
    {
        "figure.figsize": (6.0, 3.8),
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)


def contar_pruebas() -> tuple[int, int]:
    """Pruebas automáticas del simulador: todas, y las del baseline (test_lora_phy.py y test_enlace.py)."""
    import unittest

    cargador = unittest.TestLoader()
    tests, raiz = str(RAIZ / "simulador" / "tests"), str(RAIZ / "simulador")
    total = cargador.discover(tests, top_level_dir=raiz).countTestCases()
    baseline = sum(cargador.discover(tests, pattern=patron, top_level_dir=raiz).countTestCases()
                   for patron in ("test_lora_phy.py", "test_enlace.py"))
    return total, baseline


def guardar_csv(ruta: Path, columnas: dict[str, np.ndarray]) -> None:
    claves = list(columnas)
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(claves)
        for fila in zip(*(np.atleast_1d(columnas[k]) for k in claves)):
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in fila])


def escribir_tabla_tex(ruta: Path, comentario: str, cuerpo: str) -> None:
    ruta.write_text(f"% {comentario}\n% Archivo generado automáticamente: no editar a mano.\n{cuerpo}", encoding="utf-8")


def margen_por_probabilidad(p: float, sigma_db: float) -> float:
    """Margen medio necesario para que Phi(M / sigma) = p."""
    from statistics import NormalDist

    return NormalDist().inv_cdf(p) * sigma_db


def tabla_parametros_baseline(esc: Escenario) -> None:
    """Tabla de parámetros del escenario de referencia, leída del TOML."""
    r, g, lo, pq, pr = esc.radio, esc.geometria, esc.lora, esc.paquete, esc.propagacion
    modelo = ETIQUETA_MODELO[pr.tipo].lower()
    if pr.tipo == "log_distancia":
        modelo += f", $n={pr.exponente:g}$"
    muestras = ("una muestra" if pq.n_muestras == 1 else f"{pq.n_muestras} muestras") + f" de {pq.bits_por_muestra} bits"
    filas = [
        ("Frecuencia $f_c$", f"\\SI{{{r.f_hz / 1e6:g}}}{{MHz}}", "Banda 915--928 MHz (SUP-03)"),
        ("Potencia $P_t$", f"\\SI{{{r.pt_dbm:g}}}{{dBm}}", f"PIRE \\SI{{{r.pt_dbm + r.gt_dbi:.2f}}}{{dBm}}; exige salto de frecuencia (RS-06)"),
        ("Ganancias $G_t$ / $G_r$", f"\\SI{{{r.gt_dbi:g}}}{{dBi}} / \\SI{{{r.gr_dbi:g}}}{{dBi}}", "Dipolo / antena de gateway"),
        ("Pérdidas misceláneas $L_{misc}$", f"\\SI{{{r.perdidas_misc_db:g}}}{{dB}}", "Conectores, cables, polarización"),
        (
            "Figura de ruido $NF$",
            f"\\SI{{{r.nf_db:g}}}{{dB}}",
            f"Piso de ruido \\SI{{{lora_phy.piso_ruido_dbm(lo.bw_hz, r.nf_db):.1f}}}{{dBm}} en \\SI{{{lo.bw_hz / 1e3:g}}}{{kHz}}",
        ),
        (
            "Alturas $h_g$ / $h_n$ / canopeo",
            f"\\SI{{{g.h_gw_m:g}}}{{m}} / \\SI{{{g.h_nodo_m:g}}}{{m}} / \\SI{{{g.h_cultivo_m:g}}}{{m}}",
            "SUP-04",
        ),
        (
            "LoRa",
            f"BW \\SI{{{lo.bw_hz / 1e3:g}}}{{kHz}}, CR 4/{4 + lo.cr}",
            f"Preámbulo {lo.n_preambulo}, header {'explícito' if lo.header_explicito else 'implícito'}, {'CRC' if lo.crc else 'sin CRC'}",
        ),
        (
            "Payload PHY",
            f"\\SI{{{pq.bytes_totales}}}{{B}}",
            f"Formato {pq.formato} con {muestras} y el overhead de LoRaWAN (Sección~\\ref{{sec:paquetizacion}}); el mismo de la campaña",
        ),
        ("Propagación", f"{modelo}, $\\sigma=\\SI{{{pr.sigma_shadowing_db:g}}}{{dB}}$", "A calibrar"),
        ("Consumo en TX", f"\\SI{{{esc.energia.corriente_tx_a * 1e3:g}}}{{mA}} a \\SI{{{esc.energia.tension_v:g}}}{{V}}", "Supuesto (SUP-08)"),
        ("Dwell time", f"\\SI{{{esc.barrido.dwell_max_s * 1e3:g}}}{{ms}}", "SUP-03"),
    ]
    cuerpo = (
        "\\begin{tabularx}{\\textwidth}{L{4.4cm} L{4.6cm} Y}\n\\toprule\n"
        "Parámetro & Valor & Observación \\\\\n\\midrule\n"
        + "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in filas)
        + "\n\\bottomrule\n\\end{tabularx}\n"
    )
    escribir_tabla_tex(DIR_TABLAS / "tabla_baseline_parametros.tex", f"Parámetros del escenario {esc.nombre}", cuerpo)


def tabla_parametros_sf(esc: Escenario, dir_res: Path) -> dict[str, list]:
    n = esc.paquete.bytes_totales
    filas, csv_cols = [], {k: [] for k in ("sf", "tsym_ms", "rb_bps", "toa_ms", "sens_dbm", "ldro", "payload_max_dwell", "energia_mj")}
    for sf in esc.barrido.sfs:
        cfg = esc.con_sf(sf)
        toa = lora_phy.tiempo_en_aire(cfg, n)
        pmax = lora_phy.payload_maximo_por_dwell(cfg, esc.barrido.dwell_max_s)
        e = enlace.energia_por_paquete_j(cfg, n, esc.energia)
        valores = (
            sf,
            lora_phy.duracion_simbolo(cfg) * 1e3,
            lora_phy.tasa_bits_nominal(cfg),
            toa * 1e3,
            lora_phy.sensibilidad_dbm(cfg, esc.radio.nf_db),
            int(lora_phy.ldro_activo(cfg)),
            -1 if pmax is None else pmax,
            e * 1e3,
        )
        for k, v in zip(csv_cols, valores):
            csv_cols[k].append(v)
        pmax_txt = "--" if pmax is None else str(pmax)
        filas.append(
            f"{sf} & {valores[1]:.3f} & {valores[2]:.0f} & {valores[3]:.1f} & ${valores[4]:.1f}$ & "
            f"{'sí' if valores[5] else 'no'} & {pmax_txt} & {valores[7]:.2f} \\\\"
        )
    guardar_csv(dir_res / "parametros_por_sf.csv", {k: np.array(v) for k, v in csv_cols.items()})
    bw_khz = esc.lora.bw_hz / 1e3
    cuerpo = (
        "\\begin{tabular}{rrrrrcrr}\n\\toprule\n"
        "SF & $T_{sym}$ [ms] & $R_b$ [bit/s] & $T_{air}$ [ms] & $S_{rx}$ [dBm] & LDRO & "
        f"$L_{{max}}$ [B] & $E_p$ [mJ] \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    escribir_tabla_tex(
        DIR_TABLAS / "tabla_parametros_sf.tex",
        f"BW = {bw_khz:g} kHz, CR = 4/{4 + esc.lora.cr}, payload = {n} B, dwell = {esc.barrido.dwell_max_s} s",
        cuerpo,
    )
    return csv_cols


def figura_margen(esc: Escenario, dir_res: Path) -> None:
    d = esc.barrido.distancias()
    fig, ax = plt.subplots()
    columnas = {"d_h_m": d}
    for sf in esc.barrido.sfs:
        r = enlace.evaluar_enlace(d, esc.con_sf(sf), esc.radio, esc.geometria, esc.propagacion)
        columnas[f"margen_sf{sf}_db"] = r["margen_db"]
        ax.semilogx(d / 1e3, r["margen_db"], label=f"SF{sf}")
    columnas["pr_dbm"] = r["pr_dbm"]
    guardar_csv(dir_res / "margen_vs_distancia.csv", columnas)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Distancia horizontal [km]")
    ax.set_ylabel("Margen de enlace $M$ [dB]")
    ax.set_title(f"Margen medio, modelo {ETIQUETA_MODELO[esc.propagacion.tipo].lower()} (n = {esc.propagacion.exponente})")
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(DIR_FIGURAS / "baseline_margen_vs_distancia.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figura_modelos(esc: Escenario, dir_res: Path) -> None:
    d = esc.barrido.distancias()
    cfg = esc.con_sf(esc.lora.sf)
    fig, ax = plt.subplots()
    columnas = {"d_h_m": d}
    for tipo, etiqueta in ETIQUETA_MODELO.items():
        r = enlace.evaluar_enlace(d, cfg, esc.radio, esc.geometria, esc.con_propagacion(tipo=tipo))
        columnas[f"pr_{tipo}_dbm"] = r["pr_dbm"]
        ax.semilogx(d / 1e3, r["pr_dbm"], label=etiqueta)
    guardar_csv(dir_res / "pr_por_modelo.csv", columnas)
    for sf, estilo in ((7, "--"), (12, ":")):
        s = lora_phy.sensibilidad_dbm(esc.con_sf(sf), esc.radio.nf_db)
        ax.axhline(s, color="gray", ls=estilo, lw=1)
        ax.annotate(f"$S_{{rx}}$ SF{sf}", (d[0] / 1e3, s), xytext=(2, 2), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Distancia horizontal [km]")
    ax.set_ylabel("Potencia recibida $P_r$ [dBm]")
    ax.set_title(f"$P_r$ según modelo de propagación ($h_g$ = {esc.geometria.h_gw_m:g} m, $h_n$ = {esc.geometria.h_nodo_m:g} m)")
    ax.legend(fontsize=8)
    fig.savefig(DIR_FIGURAS / "baseline_modelos_propagacion.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figura_probabilidad(esc: Escenario, dir_res: Path) -> None:
    d = esc.barrido.distancias()
    fig, ax = plt.subplots()
    columnas = {"d_h_m": d}
    for sf in esc.barrido.sfs:
        r = enlace.evaluar_enlace(d, esc.con_sf(sf), esc.radio, esc.geometria, esc.propagacion)
        columnas[f"p_sf{sf}"] = r["p_recepcion"]
        ax.semilogx(d / 1e3, r["p_recepcion"], label=f"SF{sf}")
    guardar_csv(dir_res / "probabilidad_recepcion.csv", columnas)
    ax.axhline(P_OBJETIVO, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Distancia horizontal [km]")
    ax.set_ylabel("Probabilidad de recepción")
    ax.set_title(f"Recepción con shadowing log-normal ($\\sigma$ = {esc.propagacion.sigma_shadowing_db:g} dB)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(DIR_FIGURAS / "baseline_prob_recepcion.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figura_toa(esc: Escenario, dir_res: Path) -> None:
    n = np.arange(0, 256)
    fig, ax = plt.subplots()
    columnas = {"payload_bytes": n}
    for sf in esc.barrido.sfs:
        cfg = esc.con_sf(sf)
        toa = np.array([lora_phy.tiempo_en_aire(cfg, int(k)) for k in n])
        columnas[f"toa_sf{sf}_s"] = toa
        ax.semilogy(n, toa * 1e3, label=f"SF{sf}")
    guardar_csv(dir_res / "toa_vs_payload.csv", columnas)
    ax.axhline(esc.barrido.dwell_max_s * 1e3, color="k", lw=0.8, ls="--")
    ax.annotate(f"dwell {esc.barrido.dwell_max_s * 1e3:.0f} ms", (200, esc.barrido.dwell_max_s * 1e3), xytext=(0, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Payload PHY [bytes]")
    ax.set_ylabel("Tiempo en aire [ms]")
    ax.set_title(f"Tiempo en aire (BW = {esc.lora.bw_hz / 1e3:g} kHz, CR = 4/{4 + esc.lora.cr})")
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(DIR_FIGURAS / "baseline_toa_vs_payload.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figura_fresnel(esc: Escenario, dir_res: Path) -> None:
    d = np.geomspace(100, esc.barrido.d_max_m, 120)
    fig, ax = plt.subplots()
    columnas = {"d_h_m": d}
    for h_obs in (0.0, 0.4, esc.geometria.h_cultivo_m, 1.0):
        desp = np.array([
            geometria.despeje_fresnel_minimo(x, esc.geometria.h_nodo_m, esc.geometria.h_gw_m, esc.radio.f_hz, h_obs)
            for x in d
        ])
        columnas[f"despeje_hobs_{h_obs:g}"] = desp
        # En la figura el despeje se expresa en % del radio de la primera zona de Fresnel.
        ax.semilogx(d / 1e3, 100 * desp, label=f"Altura del obstáculo: {h_obs:g} m")
    guardar_csv(dir_res / "despeje_fresnel.csv", columnas)
    ax.axhline(60, color="k", lw=0.8, ls="--", label="Criterio: 60 % de $F_1$")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("Distancia horizontal [km]")
    ax.set_ylabel("Despeje [% de $F_1$]")
    ax.set_title(f"Despeje de la primera zona de Fresnel ($h_n$ = {esc.geometria.h_nodo_m:g} m, $h_g$ = {esc.geometria.h_gw_m:g} m)")
    ax.legend(fontsize=8)
    fig.savefig(DIR_FIGURAS / "baseline_fresnel.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def tabla_alcance(esc: Escenario, dir_res: Path) -> dict[str, list]:
    sigma = esc.propagacion.sigma_shadowing_db
    m_p = margen_por_probabilidad(P_OBJETIVO, sigma)
    filas = []
    csv_cols = {"sf": [], **{f"{t}_m0_km": [] for t in ETIQUETA_MODELO}, **{f"{t}_p90_km": [] for t in ETIQUETA_MODELO}}
    for sf in esc.barrido.sfs:
        cfg = esc.con_sf(sf)
        celdas = [str(sf)]
        csv_cols["sf"].append(sf)
        for tipo in ETIQUETA_MODELO:
            prop = esc.con_propagacion(tipo=tipo)
            for etiqueta, margen in (("m0", esc.barrido.margen_requerido_db), ("p90", m_p)):
                d = enlace.alcance_maximo_m(cfg, esc.radio, esc.geometria, prop, margen, d_max_m=2e6) / 1e3
                csv_cols[f"{tipo}_{etiqueta}_km"].append(d)
                if tipo == "espacio_libre" and etiqueta == "p90":
                    continue
                celdas.append(f"{d:.1f}" if d < 1e3 else f"{d:.0f}")
        filas.append(" & ".join(celdas) + " \\\\")
    guardar_csv(dir_res / "alcance_maximo.csv", {k: np.array(v) for k, v in csv_cols.items()})
    cuerpo = (
        "\\begin{tabular}{rrrrrr}\n\\toprule\n"
        " & Espacio libre & \\multicolumn{2}{c}{Log-distancia} & \\multicolumn{2}{c}{Dos rayos} \\\\\n"
        "\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
        f"SF & $M\\geq 0$ & $M\\geq 0$ & $P\\geq {P_OBJETIVO:g}$ & $M\\geq 0$ & $P\\geq {P_OBJETIVO:g}$ \\\\\n\\midrule\n"
        + "\n".join(filas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    escribir_tabla_tex(
        DIR_TABLAS / "tabla_alcance.tex",
        f"Alcance horizontal [km]; P >= {P_OBJETIVO} equivale a M >= {m_p:.2f} dB con sigma = {sigma} dB",
        cuerpo,
    )
    return csv_cols


def tabla_doppler_leo(f_hz: float) -> dict[str, list]:
    filas = []
    cotas = {"fd_hz": [], "tasa_hz_s": []}
    for h_km in (400, 500, 600, 800):
        fd, rate, v = geometria.cotas_doppler_leo(h_km * 1e3, f_hz)
        cotas["fd_hz"].append(fd)
        cotas["tasa_hz_s"].append(rate)
        filas.append(f"{h_km} & {v / 1e3:.2f} & {fd / 1e3:.1f} & {rate:.0f} \\\\")
    cuerpo = (
        "\\begin{tabular}{rrrr}\n\\toprule\n"
        "$h$ [km] & $v$ [km/s] & $|f_D|_{max}$ [kHz] & $|\\dot f_D|_{max}$ [Hz/s] \\\\\n\\midrule\n"
        + "\n".join(filas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    escribir_tabla_tex(DIR_TABLAS / "tabla_doppler_leo.tex", f"Pasaje cenital, f = {f_hz / 1e6:g} MHz", cuerpo)
    return cotas


def tabla_deriva_doppler(esc: Escenario) -> dict[str, list[int]]:
    """Deriva por Doppler rate en el peor caso LEO frente a la tolerancia de AN1200.80.

    Usa la altura de la órbita y el paquete del escenario satelital (esc). Devuelve
    los SF que cumplen cada criterio.
    """
    payload = esc.paquete.bytes_totales
    h_km = esc.geometria.h_gw_m / 1e3
    _, rate, _ = geometria.cotas_doppler_leo(h_km * 1e3, esc.radio.f_hz)
    filas = []
    cumplen = {"paquete": [], "simbolo": []}
    for sf in esc.barrido.sfs:
        cfg = esc.con_sf(sf)
        t_air = lora_phy.tiempo_en_aire(cfg, payload)
        t_sym = lora_phy.duracion_simbolo(cfg)
        d_paq, tol_paq = rate * t_air, lora_phy.deriva_maxima_paquete_hz(cfg)
        d_sym, tol_sym = rate * t_sym, lora_phy.deriva_maxima_simbolo_hz(cfg)
        if d_paq <= tol_paq:
            cumplen["paquete"].append(sf)
        if d_sym <= tol_sym:
            cumplen["simbolo"].append(sf)
        filas.append(
            f"SF{sf} & {t_air * 1e3:.0f} & {d_paq:.1f} & {tol_paq:.1f} & {'sí' if d_paq <= tol_paq else 'no'}"
            f" & {d_sym:.2f} & {tol_sym:.2f} & {'sí' if d_sym <= tol_sym else 'no'} \\\\"
        )
    cuerpo = (
        "\\begin{tabular}{lrrrcrrc}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{SX127x / SX1301 (paquete)} & \\multicolumn{3}{c}{LR11xx / SX1302 (símbolo)} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
        "SF & $T_{air}$ [ms] & Deriva [Hz] & Tol. [Hz] & Cumple"
        " & Deriva [Hz] & Tol. [Hz] & Cumple \\\\\n\\midrule\n"
        + "\n".join(filas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    escribir_tabla_tex(
        DIR_TABLAS / "tabla_deriva_doppler.tex",
        f"LEO h = {h_km:g} km, |df/dt| = {rate:.0f} Hz/s (cenit), payload = {payload} B, BW = {esc.lora.bw_hz / 1e3:g} kHz",
        cuerpo,
    )
    return cumplen


def tabla_fraccion_doppler(esc: Escenario) -> dict[tuple[str, str, int], float]:
    """Fracción de la ventana de un pasaje cenital en que se cumplen los dos criterios de Doppler.

    Usa la órbita, la elevación mínima y el paquete del escenario satelital (esc).
    A diferencia de la tabla de deriva, que evalúa cada criterio en su peor caso,
    aplica los dos a la vez en cada instante de la ventana.
    """
    tray = trayectorias.TrayectoriaCircular(h_gw_m=esc.geometria.h_gw_m, h_nodo_m=esc.geometria.h_nodo_m)
    ventana = tray.ventana_analitica(esc.recepcion.elevacion_min_deg)
    cin = tray.evaluar(np.linspace(ventana.t_inicio_s, ventana.t_fin_s, PUNTOS_VENTANA))
    payload = esc.paquete.bytes_totales
    fracciones, filas = {}, []
    for nombre, ppm_tx, ppm_rx in REFERENCIAS_FRECUENCIA:
        for criterio, texto in CRITERIOS_DERIVA:
            celdas = []
            for sf in esc.barrido.sfs:
                ev = trayectorias.evaluar_doppler(cin, esc.con_sf(sf), esc.radio.f_hz, payload, ppm_tx, ppm_rx, criterio)
                fracciones[(nombre, criterio, sf)] = float(ev.cumple.mean())
                celdas.append(f"{100 * ev.cumple.mean():.0f}")
            filas.append(f"{nombre} ({ppm_tx:g} + {ppm_rx:g} ppm) & {texto} & " + " & ".join(celdas) + " \\\\")
    cuerpo = (
        f"\\begin{{tabular}}{{ll{'r' * len(esc.barrido.sfs)}}}\n\\toprule\n"
        "Referencia & Deriva & " + " & ".join(f"SF{sf}" for sf in esc.barrido.sfs) + " \\\\\n\\midrule\n"
        + "\n".join(filas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    escribir_tabla_tex(
        DIR_TABLAS / "tabla_fraccion_doppler.tex",
        f"Porcentaje de la ventana (elevación >= {esc.recepcion.elevacion_min_deg:g}°) de un pasaje cenital a "
        f"{esc.geometria.h_gw_m / 1e3:g} km que cumple corrimiento y deriva, payload = {payload} B",
        cuerpo,
    )
    return fracciones


def _macros_tablas(
    esc: Escenario,
    esc_leo: Escenario,
    por_sf: dict[str, list],
    alcance: dict[str, list],
    doppler_leo: dict[str, list],
    deriva: dict[str, list[int]],
    fraccion: dict[tuple[str, str, int], float],
) -> dict[str, str]:
    """Valores que el texto deduce de las tablas generadas (parámetros por SF, alcance y Doppler)."""
    sfs, toa, sens, l_max = por_sf["sf"], por_sf["toa_ms"], por_sf["sens_dbm"], por_sf["payload_max_dwell"]
    i_min, i_max = sfs.index(min(sfs)), sfs.index(max(sfs))
    # Mayor SF cuyo tiempo en aire con el payload de referencia respeta la permanencia.
    admitidos = [i for i, t in enumerate(toa) if t <= esc.barrido.dwell_max_s * 1e3]
    i_dwell = max(admitidos, key=lambda i: sfs[i])
    # Mayor SF que admite algún payload dentro de la permanencia, y los SF que no admiten ninguno.
    con_lmax = [i for i, l in enumerate(l_max) if l >= 0]
    i_lmax = max(con_lmax, key=lambda i: sfs[i])
    excluidos = [f"SF{sfs[i]}" for i in range(len(sfs)) if l_max[i] < 0]
    # Reducción del alcance al pedir P >= P_OBJETIVO en lugar de M >= 0 (modelos con shadowing calculado).
    reducciones = [
        100 * (1 - p90 / m0)
        for tipo in ("log_distancia", "dos_rayos")
        for m0, p90 in zip(alcance[f"{tipo}_m0_km"], alcance[f"{tipo}_p90_km"])
    ]
    j_min = alcance["sf"].index(min(alcance["sf"]))
    dif_modelos = 100 * (alcance["dos_rayos_m0_km"][j_min] / alcance["log_distancia_m0_km"][j_min] - 1)
    fd_max = max(doppler_leo["fd_hz"])
    return {
        "PayloadBaselineBytes": str(esc.paquete.bytes_totales),
        "FormatoBaseline": esc.paquete.formato,
        "SigmaBaselineDb": f"{esc.propagacion.sigma_shadowing_db:g}",
        "SFMaxDwellBaseline": str(sfs[i_dwell]),
        "SFMaxLmax": str(sfs[i_lmax]),
        "LmaxSFMaxLmaxBytes": str(l_max[i_lmax]),
        "SFExcluidosDwell": " y ".join([", ".join(excluidos[:-1]), excluidos[-1]]) if len(excluidos) > 1 else "".join(excluidos),
        "SensSFMaxDwellDbm": f"{sens[i_dwell]:.1f}",
        "MejoraSensSFDb": f"{sens[i_min] - sens[i_max]:.1f}",
        "RazonToaSFmaxSFmin": f"{toa[i_max] / toa[i_min]:.0f}",
        "ReduccionAlcanceMinPct": f"{min(reducciones):.0f}",
        "ReduccionAlcanceMaxPct": f"{max(reducciones):.0f}",
        "DifAlcanceDosRayosSFminPct": f"{dif_modelos:.0f}",
        "DopplerLeoMinKHz": f"{min(doppler_leo['fd_hz']) / 1e3:.1f}",
        "DopplerLeoMaxKHz": f"{fd_max / 1e3:.1f}",
        "DopplerLeoMaxPctCanal": f"{100 * fd_max / esc.lora.bw_hz:.0f}",
        "TasaDopplerLeoMinHzS": f"{min(doppler_leo['tasa_hz_s']):.0f}",
        "TasaDopplerLeoMaxHzS": f"{max(doppler_leo['tasa_hz_s']):.0f}",
        "AlturaDerivaLeoKm": f"{esc_leo.geometria.h_gw_m / 1e3:g}",
        "PayloadDerivaBytes": str(esc_leo.paquete.bytes_totales),
        "FormatoDeriva": esc_leo.paquete.formato,
        "SFMaxDerivaPaquete": str(max(deriva["paquete"])),
        "SFMaxDerivaSimbolo": str(max(deriva["simbolo"])),
        # Fracción de la ventana que cumple los dos criterios de Doppler con el SF del escenario satelital.
        "SFFraccionDoppler": str(esc_leo.lora.sf),
        "FraccionDopplerCristalesPaqueteSFPct": f"{100 * fraccion[('Cristales', 'paquete', esc_leo.lora.sf)]:.0f}",
        "FraccionDopplerCristalesSimboloSFPct": f"{100 * fraccion[('Cristales', 'simbolo', esc_leo.lora.sf)]:.0f}",
        "FraccionDopplerTcxoPaqueteSFPct": f"{100 * fraccion[('TCXO', 'paquete', esc_leo.lora.sf)]:.0f}",
        "FraccionDopplerTcxoSimboloSFPct": f"{100 * fraccion[('TCXO', 'simbolo', esc_leo.lora.sf)]:.0f}",
        "FraccionDopplerCristalesSFminPct": f"{100 * fraccion[('Cristales', 'simbolo', min(esc_leo.barrido.sfs))]:.0f}",
        "DronVelMaxMS": f"{V_DRON_MAX_M_S:g}",
        "DopplerDronMaxHz": f"{geometria.doppler_hz(V_DRON_MAX_M_S, esc.radio.f_hz):.0f}",
    }


def macros_valores(esc: Escenario, adicionales: dict[str, str]) -> None:
    """Valores citados en el texto de la memoria, para que no queden desactualizados."""
    g = esc.geometria
    cfg = esc.con_sf(esc.lora.sf)
    d_ref = 5000.0
    r_ref = enlace.evaluar_enlace(d_ref, cfg, esc.radio, g, esc.propagacion)
    pruebas_total, pruebas_baseline = contar_pruebas()
    valores = {
        "PruebasTotal": f"{pruebas_total}",
        "PruebasBaseline": f"{pruebas_baseline}",
        "AlturaGatewayM": f"{g.h_gw_m:g}",
        "AlturaNodoM": f"{g.h_nodo_m:g}",
        "HorizonteRadioKm": f"{geometria.horizonte_radio_m(g.h_gw_m, g.h_nodo_m) / 1e3:.1f}",
        "MargenPobjetivoDb": f"{margen_por_probabilidad(P_OBJETIVO, esc.propagacion.sigma_shadowing_db):.1f}",
        "Pobjetivo": f"{P_OBJETIVO:g}",
        "CruceDosRayosM": f"{4 * np.pi * g.h_gw_m * g.h_nodo_m * esc.radio.f_hz / geometria.C:.0f}",
        "PrCincoKmDbm": f"{r_ref['pr_dbm'][0]:.1f}",
        "MargenCincoKmSFsieteDb": f"{r_ref['margen_db'][0]:.1f}",
        "PisoRuidoDbm": f"{lora_phy.piso_ruido_dbm(esc.lora.bw_hz, esc.radio.nf_db):.1f}",
        "PIREdbm": f"{esc.radio.pt_dbm + esc.radio.gt_dbi:.2f}",
        # Corriente de transmisión supuesta (SUP-08), la misma en los cuatro escenarios.
        "CorrienteTxMa": f"{esc.energia.corriente_tx_a * 1e3:g}",
        # Presupuesto de Doppler (AN1200.80, sec. 2.1) con los cristales del ejemplo de la nota
        # (25 ppm nodo, 5 ppm gateway) y con referencias TCXO de 2 ppm en ambos extremos.
        "CorrimientoMaxKHz": f"{lora_phy.corrimiento_maximo_hz(esc.lora.bw_hz) / 1e3:.2f}",
        "PresupuestoDopplerXtalKHz": f"{lora_phy.presupuesto_doppler_hz(esc.lora.bw_hz, esc.radio.f_hz, *REFERENCIAS_FRECUENCIA[0][1:]) / 1e3:.1f}",
        # Sistema híbrido de la norma ENACOM-Q2-63.03 (punto 5.5) con los canales del escenario (D-51).
        "PotenciaMaxHibridoDbm": f"{normativa.potencia_maxima_hibrido_dbm(esc.lora.bw_hz):.0f}",
        "PeriodoPermanenciaHibridoS": f"{normativa.periodo_permanencia_s(esc.trafico.n_canales):g}",
        "PresupuestoDopplerTcxoKHz": f"{lora_phy.presupuesto_doppler_hz(esc.lora.bw_hz, esc.radio.f_hz, *REFERENCIAS_FRECUENCIA[1][1:]) / 1e3:.1f}",
        **adicionales,
    }
    cuerpo = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in valores.items())
    escribir_tabla_tex(DIR_TABLAS / "valores_baseline.tex", f"Macros del escenario {esc.nombre}", cuerpo)


def main(argv: list[str]) -> None:
    ruta = Path(argv[1]) if len(argv) > 1 else CONFIG_POR_DEFECTO
    esc = cargar_escenario(ruta)
    esc_leo = cargar_escenario(CONFIG_DERIVA)
    np.random.seed(esc.semilla)  # el baseline es determinístico; se registra igual
    dir_res = RAIZ / "resultados" / esc.nombre
    for carpeta in (dir_res, DIR_FIGURAS, DIR_TABLAS):
        carpeta.mkdir(parents=True, exist_ok=True)

    tabla_parametros_baseline(esc)
    por_sf = tabla_parametros_sf(esc, dir_res)
    alcance = tabla_alcance(esc, dir_res)
    doppler_leo = tabla_doppler_leo(esc.radio.f_hz)
    deriva = tabla_deriva_doppler(esc_leo)
    fraccion = tabla_fraccion_doppler(esc_leo)
    macros_valores(esc, _macros_tablas(esc, esc_leo, por_sf, alcance, doppler_leo, deriva, fraccion))
    figura_margen(esc, dir_res)
    figura_modelos(esc, dir_res)
    figura_probabilidad(esc, dir_res)
    figura_toa(esc, dir_res)
    figura_fresnel(esc, dir_res)

    meta = metadatos_ejecucion(esc)
    meta["archivo_config"] = Path(esc.origen).resolve().relative_to(RAIZ).as_posix()
    # La tabla de deriva por Doppler sale del escenario satelital.
    meta["config_deriva_doppler"] = {
        "archivo": Path(esc_leo.origen).resolve().relative_to(RAIZ).as_posix(),
        "sha256": esc_leo.sha256,
    }
    (dir_res / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Escenario {esc.nombre}: resultados en {dir_res.relative_to(RAIZ)}, figuras y tablas en resultados/figuras/ y resultados/tablas/")


if __name__ == "__main__":
    main(sys.argv)

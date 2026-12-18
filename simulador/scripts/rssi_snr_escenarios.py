"""RSSI y SNR de los paquetes recibidos en los escenarios de gateway A, B, C y D.

Corre la campaña de paquetes de cada escenario (lorasim.recepcion) y grafica el
RSSI y la SNR que reportaría la gateway (lorasim.medicion) en función de la
distancia al nodo (slant range) y del tiempo, para compararlos con las columnas
rssi y snr de los eventos de subida (event_up) del servidor de red.

    N    = -174 + 10 log10(BW) + NF
    SNR  = max(min(P_r - N, snr_techo_db) + e, snr_piso_db),  e ~ N(0, sigma_snr_db)
    RSSI = 10 log10(10^(P_r/10) + 10^(N/10)) + offset_rssi_db

redondeados a la resolución de la gateway (sección [medicion]).

P_r incluye el shadowing de [propagacion] y, si se pide, un desvanecimiento
rápido Rayleigh o Rician sorteado por paquete. Escribe en resultados/<escenario>/:

  rssi_snr_paquetes.csv     un renglón por paquete que llega a la gateway
  reporte_gateway.csv       un renglón por paquete recibido, con las columnas del CSV de
                            radio del servidor de red (metricas.reporte_gateway)
  rssi_snr_distancia.pdf    RSSI y SNR en función del slant range
  rssi_snr_tiempo.pdf       RSSI y SNR en función del tiempo
y, cuando se corren los cuatro escenarios por defecto, resultados/rssi_snr_resumen.pdf.
No modifica la memoria.

Uso (desde la raíz del repositorio):
    python simulador/scripts/rssi_snr_escenarios.py [escenario.toml ...]
        [--desvanecimiento {config,ninguno,rayleigh,rician}] [--k-db K] [--repeticiones R]
Por defecto usa el desvanecimiento de cada archivo de configuración ("ninguno")
y las repeticiones de la sección [simulacion] de cada escenario.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Mismo estilo, colores y CSV que la campaña de paquetes (módulo de este mismo directorio).
from campania_escenarios import (  # noqa: E402
    COLOR_SERIE,
    CONFIGS_POR_DEFECTO,
    DIR_RESULTADOS,
    TINTA_SECUNDARIA,
    TINTA_TENUE,
    _eje_tiempo,
    _rotular_umbral,
    guardar_columnas,
)
from lorasim import enlace, lora_phy, medicion, metricas, recepcion  # noqa: E402
from lorasim.config import Escenario, cargar_escenario  # noqa: E402
from lorasim.propagacion import DESVANECIMIENTOS  # noqa: E402

PUNTOS_CURVA = 400
# Identifica las corridas de este script en las semillas, para no repetir las de la campaña.
ID_SEMILLA = 7700


def preparar(esc: Escenario, desvanecimiento: str, k_db: float | None) -> Escenario:
    """Escenario con el desvanecimiento pedido por línea de comandos ("config" deja el del archivo)."""
    cambios = {}
    if desvanecimiento != "config":
        cambios["desvanecimiento"] = desvanecimiento
    if k_db is not None:
        cambios["factor_k_db"] = k_db
    return replace(esc, propagacion=esc.con_propagacion(**cambios)) if cambios else esc


def correr(esc: Escenario, repeticiones: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Paquetes que llegan a la gateway en repeticiones independientes, con el SF de referencia,
    y el reporte de la gateway (sólo los recibidos)."""
    columnas: dict[str, list] = {}
    campanias = [recepcion.simular(esc, np.random.default_rng([esc.semilla, ID_SEMILLA, r])) for r in range(repeticiones)]
    for r, c in enumerate(campanias):
        sel = c.llega
        datos = {
            "repeticion": np.full(int(sel.sum()), r),
            "t_s": c.t_s[sel],
            "nodo": c.nodo[sel],
            "sf": c.sf[sel],
            "slant_range_m": c.slant_range_m[sel],
            "elevacion_deg": c.elevacion_deg[sel],
            "pr_dbm": c.pr_dbm[sel],
            "rssi_dbm": c.rssi_dbm[sel],
            "snr_db": c.snr_db[sel],
            "recibido": c.recibido[sel].astype(int),
            "causa": c.causa[sel],
        }
        for clave, valor in datos.items():
            columnas.setdefault(clave, []).append(valor)
    paquetes = {clave: np.concatenate(valores) for clave, valores in columnas.items()}
    return paquetes, metricas.reporte_gateway(campanias)


def _sin_error(esc: Escenario) -> medicion.ParametrosMedicion:
    """Reporte de la gateway sin el error de estimación de la SNR ni el redondeo, para las curvas medias."""
    return replace(esc.medicion, sigma_snr_db=0.0, paso_rssi_db=0.0, paso_snr_db=0.0)


def curva_media(esc: Escenario, r_m: np.ndarray) -> dict[str, np.ndarray]:
    """RSSI y SNR sin shadowing ni desvanecimiento en función del slant range."""
    h_gw = esc.trayectoria_gateway().h_gw_m
    perdida = esc.propagacion.perdida_media_db(r_m, esc.radio.f_hz, esc.geometria.h_nodo_m, h_gw)
    pr = enlace.potencia_recibida_dbm(perdida, esc.radio)
    return {"r_m": r_m, **medicion.evaluar(pr, esc.lora.bw_hz, esc.radio.nf_db, _sin_error(esc))}


def serie_nodo_central(esc: Escenario) -> dict[str, np.ndarray]:
    """RSSI y SNR medios del nodo central en función del tiempo."""
    gateway = esc.trayectoria_gateway()
    tray = recepcion.trayectoria_vista_desde(gateway, esc.nodos.centro_x_m, esc.nodos.centro_y_m)
    t = np.linspace(0.0, min(esc.simulacion.duracion_s, recepcion.fin_trayectoria_s(gateway)), 2001)
    cin = tray.evaluar(t)
    balance = enlace.evaluar_enlace_cinematica(cin, esc.lora, esc.radio, esc.propagacion, tray.h_nodo_m)
    reporte = medicion.evaluar(balance["pr_dbm"], esc.lora.bw_hz, esc.radio.nf_db, _sin_error(esc))
    visible = cin.elevacion_deg >= 0
    return {"t_s": t, **{k: np.where(visible, v, np.nan) for k, v in reporte.items()}}


def _descripcion(esc: Escenario) -> str:
    prop = esc.propagacion
    texto = f"$\\sigma$ = {prop.sigma_shadowing_db:g} dB"
    if prop.desvanecimiento == "rayleigh":
        texto += ", Rayleigh"
    elif prop.desvanecimiento == "rician":
        texto += f", Rician K = {prop.factor_k_db:g} dB"
    return texto


def _umbrales(ax_rssi, ax_snr, esc: Escenario) -> None:
    ruido = medicion.ruido_dbm(esc.lora.bw_hz, esc.radio.nf_db) + esc.medicion.offset_rssi_db
    ax_rssi.axhline(ruido, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
    _rotular_umbral(ax_rssi, ruido, "piso de\nruido")
    snr_req = lora_phy.SNR_REQUERIDA_DB[esc.lora.sf]
    ax_snr.axhline(snr_req, color=TINTA_SECUNDARIA, lw=0.8, ls="--")
    _rotular_umbral(ax_snr, snr_req, f"requerida\nSF{esc.lora.sf}")
    ax_snr.axhline(esc.medicion.snr_piso_db, color=TINTA_TENUE, lw=0.8, ls=":")
    if abs(esc.medicion.snr_piso_db - snr_req) > 1.5:
        _rotular_umbral(ax_snr, esc.medicion.snr_piso_db, "piso\nreportado")
    if np.isfinite(esc.medicion.snr_techo_db):
        ax_snr.axhline(esc.medicion.snr_techo_db, color=TINTA_TENUE, lw=0.8, ls=":")
        _rotular_umbral(ax_snr, esc.medicion.snr_techo_db, "techo\nreportado")


def _puntos(ax, x, y, recibido) -> None:
    ax.scatter(x[~recibido], y[~recibido], s=8, marker="x", color=TINTA_TENUE, linewidths=0.6, label="Perdido (la gateway no lo reporta)")
    ax.scatter(x[recibido], y[recibido], s=10, color=COLOR_SERIE[0], alpha=0.7, linewidths=0, label="Recibido")


def figura_distancia(esc: Escenario, paquetes: dict, ruta: Path) -> None:
    r_km = paquetes["slant_range_m"] / 1e3
    recibido = paquetes["recibido"].astype(bool)
    curva = curva_media(esc, np.geomspace(r_km.min(), r_km.max(), PUNTOS_CURVA) * 1e3)
    fig, ejes = plt.subplots(2, 1, figsize=(6.0, 5.4), sharex=True)
    for ax, clave, rotulo in ((ejes[0], "rssi_dbm", "RSSI [dBm]"), (ejes[1], "snr_db", "SNR [dB]")):
        _puntos(ax, r_km, paquetes[clave], recibido)
        ax.plot(curva["r_m"] / 1e3, curva[clave], color=COLOR_SERIE[1], label="Valor medio (sin desvanecimiento)")
        ax.set_ylabel(rotulo)
    _umbrales(ejes[0], ejes[1], esc)
    if r_km.max() / r_km.min() > 5:
        ejes[1].set_xscale("log")
    ejes[1].set_xlabel("Distancia nodo-gateway (slant range) [km]")
    ejes[0].set_title(
        f"{esc.nombre}: RSSI y SNR por paquete, SF{esc.lora.sf} ({_descripcion(esc)})\n"
        f"{int(recibido.sum())} recibidos de {len(recibido)} que llegan a la gateway"
    )
    ejes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.align_ylabels(ejes)
    fig.savefig(ruta)
    plt.close(fig)


def figura_tiempo(esc: Escenario, paquetes: dict, ruta: Path) -> None:
    serie = serie_nodo_central(esc)
    factor, rotulo = _eje_tiempo(serie["t_s"][-1])
    recibido = paquetes["recibido"].astype(bool)
    t = paquetes["t_s"] / factor
    fig, ejes = plt.subplots(2, 1, figsize=(6.0, 5.4), sharex=True)
    for ax, clave, rotulo_y in ((ejes[0], "rssi_dbm", "RSSI [dBm]"), (ejes[1], "snr_db", "SNR [dB]")):
        _puntos(ax, t, paquetes[clave], recibido)
        ax.plot(serie["t_s"] / factor, serie[clave], color=COLOR_SERIE[1], label="Nodo central, valor medio")
        ax.set_ylabel(rotulo_y)
    _umbrales(ejes[0], ejes[1], esc)
    ejes[1].set_xlabel(rotulo)
    repeticiones = int(paquetes["repeticion"].max()) + 1
    superpuestas = "" if repeticiones == 1 else f", {repeticiones} repeticiones superpuestas"
    ejes[0].set_title(f"{esc.nombre}: RSSI y SNR en el tiempo, SF{esc.lora.sf} ({_descripcion(esc)}{superpuestas})")
    ejes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.align_ylabels(ejes)
    fig.savefig(ruta)
    plt.close(fig)


def figura_resumen(resultados: list[tuple[Escenario, dict]], ruta: Path) -> None:
    """RSSI y SNR de los paquetes recibidos de todos los escenarios, en función de la distancia."""
    fig, ejes = plt.subplots(1, 2, figsize=(6.6, 3.2))
    for i, (esc, paquetes) in enumerate(resultados):
        sel = paquetes["recibido"].astype(bool)
        r_km = paquetes["slant_range_m"][sel] / 1e3
        etiqueta = f"{esc.nombre.split('_')[0]} (SF{esc.lora.sf})"
        for ax, clave in zip(ejes, ("rssi_dbm", "snr_db")):
            ax.scatter(r_km, paquetes[clave][sel], s=6, alpha=0.6, linewidths=0, color=COLOR_SERIE[i % len(COLOR_SERIE)], label=etiqueta)
    for ax, rotulo in zip(ejes, ("RSSI [dBm]", "SNR [dB]")):
        ax.set_xscale("log")
        ax.set_xlabel("Slant range [km]")
        ax.set_ylabel(rotulo)
    fig.suptitle("Paquetes recibidos: RSSI y SNR reportados por la gateway", fontsize=9)
    fig.tight_layout()
    fig.legend(*ejes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, markerscale=2)
    fig.savefig(ruta)
    plt.close(fig)


def correr_escenario(ruta: Path, args) -> tuple[Escenario, dict]:
    esc = preparar(cargar_escenario(ruta), args.desvanecimiento, args.k_db)
    paquetes, reporte = correr(esc, args.repeticiones or esc.simulacion.repeticiones)
    dir_res = DIR_RESULTADOS / esc.nombre
    dir_res.mkdir(parents=True, exist_ok=True)
    guardar_columnas(dir_res / "rssi_snr_paquetes.csv", paquetes)
    guardar_columnas(dir_res / "reporte_gateway.csv", reporte)
    figura_distancia(esc, paquetes, dir_res / "rssi_snr_distancia.pdf")
    figura_tiempo(esc, paquetes, dir_res / "rssi_snr_tiempo.pdf")
    sel = paquetes["recibido"].astype(bool)
    if sel.any():
        resumen = (
            f"RSSI de {paquetes['rssi_dbm'][sel].min():.1f} a {paquetes['rssi_dbm'][sel].max():.1f} dBm, "
            f"SNR de {paquetes['snr_db'][sel].min():.1f} a {paquetes['snr_db'][sel].max():.1f} dB"
        )
    else:
        resumen = "ningún paquete recibido"
    modelo = _descripcion(esc).replace("$\\sigma$", "sigma")
    print(f"Escenario {esc.nombre} ({modelo}): {int(sel.sum())} paquetes recibidos, {resumen}; "
          f"figuras en {dir_res.relative_to(RAIZ).as_posix()}/rssi_snr_*.pdf")
    return esc, paquetes


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="RSSI y SNR de los paquetes recibidos en los escenarios de gateway.")
    parser.add_argument("configs", nargs="*", type=Path, help="escenarios TOML (por defecto, A a D)")
    parser.add_argument("--desvanecimiento", choices=("config", *DESVANECIMIENTOS), default="config",
                        help="desvanecimiento rápido por paquete (por defecto, el del archivo de configuración)")
    parser.add_argument("--k-db", type=float, default=None, help="factor K del canal Rician [dB]")
    parser.add_argument("--repeticiones", type=int, default=None,
                        help="corridas independientes por escenario (por defecto, las de [simulacion])")
    args = parser.parse_args(argv[1:])
    if args.repeticiones is not None and args.repeticiones < 1:
        parser.error("--repeticiones debe ser >= 1")
    resultados = [correr_escenario(ruta, args) for ruta in (args.configs or CONFIGS_POR_DEFECTO)]
    if not args.configs:
        figura_resumen(resultados, DIR_RESULTADOS / "rssi_snr_resumen.pdf")
        print(f"Resumen de los cuatro escenarios en {DIR_RESULTADOS.relative_to(RAIZ).as_posix()}/rssi_snr_resumen.pdf")


if __name__ == "__main__":
    main(sys.argv)

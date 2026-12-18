"""Transmisión dentro de la ventana y pasajes laterales del satélite.

Dos análisis sobre la campaña de escenarios, con las definiciones de
simulador/configs/ventana.toml:

  políticas          en B, C y D compara la transmisión periódica de referencia,
                     que ignora dónde está la gateway, con la política "ventana"
                     del módulo trafico: el nodo conoce su ventana y transmite en
                     un instante al azar dentro de ella o alrededor de la máxima
                     elevación, con error de horario y con varios paquetes.
  pasajes laterales  en D desplaza la traza del satélite respecto del centro de
                     la región, con la política periódica y con un paquete en la
                     máxima elevación, con el error de horario que dio el mayor
                     PDR en el pasaje cenital (así las colisiones entre nodos que
                     apuntan al mismo instante no ocultan el efecto del enlace).

Cada caso usa las semillas de campania_escenarios.py, de modo que la fila
periódica coincide con la campaña y las diferencias se deben a la política.

Escribe resultados/ventana/*.csv, resultados/ventana/ventana_metadatos.json y,
para la memoria, resultados/tablas/tabla_ventana_politicas.tex,
resultados/tablas/valores_ventana.tex y resultados/figuras/ventana_pasajes_laterales.pdf.

Uso (desde la raíz del repositorio):
    python simulador/scripts/transmision_en_ventana.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import campania_escenarios as campania  # noqa: E402  (módulo de este mismo directorio)
from lorasim import geometria  # noqa: E402
from lorasim.config import Escenario, cargar_escenario, metadatos_ejecucion, sha256_texto  # noqa: E402
from tablas_escenarios import energia_uj, escribir_tex, etiqueta, letra  # noqa: E402

CONFIG_VENTANA = campania.DIR_CONFIGS / "ventana.toml"
DIR_RES = campania.DIR_RESULTADOS / "ventana"
NUMERALES = {1: "Uno", 2: "Dos", 4: "Cuatro", 8: "Ocho", 10: "Diez", 30: "Treinta", 60: "Sesenta"}


# --- Políticas de transmisión ------------------------------------------------------


def variantes(esc: Escenario, definicion: dict) -> list[dict]:
    """Una fila por política, con el escenario modificado; la primera es la referencia periódica."""
    p = definicion["politicas"]

    def en_ventana(**cambios) -> Escenario:
        trafico = replace(esc.trafico, politica="ventana", separacion_s=p["separacion_s"], **cambios)
        return replace(esc, trafico=trafico)

    filas = [
        {"grupo": "referencia", "clave": "Periodica", "etiqueta": "Periódica (referencia)", "escenario": esc},
        {"grupo": "ubicacion", "clave": "Azar", "etiqueta": "En la ventana, instante al azar", "escenario": en_ventana(ubicacion="uniforme")},
        {"grupo": "ubicacion", "clave": "Centro", "etiqueta": "En la ventana, máxima elevación", "escenario": en_ventana(ubicacion="centro")},
    ]
    for error in p["error_horario_s"]:
        filas.append(
            {
                "grupo": "error",
                "clave": f"Error{NUMERALES[int(error)]}",
                "etiqueta": f"Máxima elevación, $\\sigma_t$ = {error:g} s",
                "escenario": en_ventana(ubicacion="centro", error_horario_s=error),
            }
        )
    for k in p["paquetes_por_ventana"]:
        filas.append(
            {
                "grupo": "paquetes",
                "clave": f"Paquetes{NUMERALES[k]}",
                "etiqueta": f"Máxima elevación, {k} paquetes",
                "escenario": en_ventana(ubicacion="centro", paquetes_por_ventana=k),
            }
        )
    return filas


def metricas(caso: Escenario, repeticiones: int) -> dict:
    corridas = campania.correr(caso, caso.trafico.n_nodos, (caso.lora.sf,), repeticiones)
    fila = campania.fila_metricas(caso, corridas)
    nodos_mision = repeticiones * caso.trafico.n_nodos
    fila["transmitidos_por_nodo"] = fila["n_tx"] / nodos_mision
    fila["entregados_por_nodo"] = fila["n_rx"] / nodos_mision
    return fila


def correr_politicas(ruta: Path, definicion: dict) -> dict:
    inicio = time.perf_counter()
    esc = cargar_escenario(ruta)
    filas = []
    for v in variantes(esc, definicion):
        fila = {"escenario": esc.nombre, "grupo": v["grupo"], "clave": v["clave"], "etiqueta": v["etiqueta"]}
        fila.update(metricas(v["escenario"], esc.simulacion.repeticiones))
        filas.append(fila)
    referencia = filas[0]
    for fila in filas:
        fila["factor_energia_bit_util"] = referencia["energia_bit_util_j"] / fila["energia_bit_util_j"]
    meta = metadatos_ejecucion(esc)
    meta["archivo_config"] = Path(esc.origen).resolve().relative_to(RAIZ).as_posix()
    meta["tiempo_de_corrida_s"] = round(time.perf_counter() - inicio, 1)
    print(f"Escenario {esc.nombre}: {len(filas)} políticas ({meta['tiempo_de_corrida_s']} s)")
    return {"esc": esc, "filas": filas, "meta": meta}


# --- Pasajes laterales -------------------------------------------------------------


def elevacion_maxima_deg(esc: Escenario) -> float:
    """Elevación máxima del pasaje visto desde el centro de la región."""
    tray = esc.trayectoria_gateway()
    return float(tray.evaluar(tray.t0_s).elevacion_deg[0])


def desplazamiento_visible_km(esc: Escenario) -> float:
    """Mayor desplazamiento de la traza con el que el centro de la región ve el pasaje sobre la elevación mínima."""
    tray = esc.trayectoria_gateway()
    eps = math.radians(esc.recepcion.elevacion_min_deg)
    r_n = geometria.RADIO_TIERRA_M + tray.h_nodo_m
    theta_max = math.acos(r_n / tray.radio_m * math.cos(eps)) - eps
    return geometria.RADIO_TIERRA_M * theta_max / 1e3


def mejor_error_horario(resultado: dict, definicion: dict) -> float:
    """Error de horario [s] de la variante "máxima elevación" con mayor PDR (0 = instante exacto)."""
    errores = {"Centro": 0.0, **{f"Error{NUMERALES[int(e)]}": e for e in definicion["politicas"]["error_horario_s"]}}
    candidatas = [f for f in resultado["filas"] if f["clave"] in errores]
    return errores[max(candidatas, key=lambda f: f["pdr"])["clave"]]


def correr_pasajes(ruta: Path, definicion: dict, error_horario_s: float) -> dict:
    inicio = time.perf_counter()
    esc = cargar_escenario(ruta)
    p = definicion["pasajes_laterales"]
    centro = replace(esc.trafico, politica="ventana", ubicacion="centro", error_horario_s=error_horario_s)
    politicas = {"Periodica": esc, "Centro": replace(esc, trafico=centro)}
    filas = []
    for km in p["desplazamiento_km"]:
        beta = esc.trayectoria.beta_deg + math.degrees(km * 1e3 / geometria.RADIO_TIERRA_M)
        for clave, base in politicas.items():
            caso = replace(base, trayectoria=replace(base.trayectoria, beta_deg=beta))
            fila = {"desplazamiento_km": km, "beta_deg": beta, "politica": clave, "elevacion_max_deg": elevacion_maxima_deg(caso)}
            fila.update(metricas(caso, p["repeticiones"]))
            filas.append(fila)
    segundos = round(time.perf_counter() - inicio, 1)
    print(f"Pasajes laterales de {esc.nombre}: {len(filas)} casos ({segundos} s)")
    return {
        "esc": esc,
        "filas": filas,
        "visible_km": desplazamiento_visible_km(esc),
        "pdr_util": p["pdr_util"],
        "error_horario_s": error_horario_s,
        "tiempo_s": segundos,
    }


def resumen_pasajes(pasajes: dict) -> dict[str, float]:
    """Promedios sobre pasajes con desplazamiento uniforme entre 0 y el límite de visibilidad.

    Más allá del último desplazamiento simulado se toma entrega nula: el
    margen ya es negativo en todo el pasaje.
    """
    visible = pasajes["visible_km"]
    resumen = {"visible_km": visible}
    for clave in ("Periodica", "Centro"):
        filas = [f for f in pasajes["filas"] if f["politica"] == clave]
        km = np.array([f["desplazamiento_km"] for f in filas] + [visible], dtype=float)
        entregados = np.array([f["entregados_por_nodo"] for f in filas] + [0.0])
        resumen[f"entregados_medio_{clave}"] = float(np.trapezoid(entregados, km) / visible)
    centro = [f for f in pasajes["filas"] if f["politica"] == "Centro"]
    km = np.array([f["desplazamiento_km"] for f in centro], dtype=float)
    pdr = np.array([f["pdr"] for f in centro])
    util = pasajes["pdr_util"]
    debajo = np.flatnonzero(pdr < util)
    if pdr[0] < util:
        resumen["util_km"] = 0.0
    elif debajo.size == 0:
        resumen["util_km"] = float(km[-1])
    else:
        # Primer cruce por debajo del umbral, interpolado linealmente.
        i = int(debajo[0])
        resumen["util_km"] = float(np.interp(util, [pdr[i], pdr[i - 1]], [km[i], km[i - 1]]))
    resumen["util_fraccion"] = resumen["util_km"] / visible
    return resumen


def figura_pasajes(pasajes: dict, resumen: dict, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    etiquetas = {
        "Periodica": "Periódica",
        "Centro": f"En la ventana, máxima elevación (σt = {pasajes['error_horario_s']:g} s)",
    }
    for color, clave in zip(campania.COLOR_SERIE, ("Periodica", "Centro")):
        filas = [f for f in pasajes["filas"] if f["politica"] == clave]
        km = [f["desplazamiento_km"] for f in filas]
        ax.plot(km, [f["pdr"] for f in filas], marker="o", ms=3, lw=1.5, color=color, label=etiquetas[clave])
    ax.axhline(pasajes["pdr_util"], color=campania.TINTA_TENUE, lw=0.8, ls=":")
    ax.axvline(resumen["visible_km"], color=campania.TINTA_SECUNDARIA, lw=0.8, ls="--")
    ax.annotate(
        f"límite de visibilidad ({resumen['visible_km']:.0f} km)",
        (resumen["visible_km"], 0.95), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=7,
        color=campania.TINTA_SECUNDARIA,
    )
    filas = [f for f in pasajes["filas"] if f["politica"] == "Centro"]
    arriba = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: np.interp(x, [f["desplazamiento_km"] for f in filas], [f["elevacion_max_deg"] for f in filas]),
            lambda e: np.interp(e, [f["elevacion_max_deg"] for f in filas][::-1], [f["desplazamiento_km"] for f in filas][::-1]),
        ),
    )
    arriba.set_xlabel("Elevación máxima del pasaje [°]", fontsize=8)
    arriba.tick_params(labelsize=7)
    ax.set_xlabel("Desplazamiento de la traza respecto del centro de la región [km]", fontsize=8)
    ax.set_ylabel("PDR", fontsize=8)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.85))
    fig.tight_layout()
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


# --- Memoria -----------------------------------------------------------------------


def _energia(valor_j: float) -> str:
    return energia_uj(valor_j) if math.isfinite(valor_j) else "$\\infty$"


def tabla_politicas(resultados: list[dict]) -> str:
    n = len(resultados)
    lineas, grupo_anterior = [], None
    for i, base in enumerate(resultados[0]["filas"]):
        if grupo_anterior is not None and base["grupo"] != grupo_anterior:
            lineas.append("\\midrule")
        grupo_anterior = base["grupo"]
        celdas = [base["etiqueta"]]
        for r in resultados:
            fila = r["filas"][i]
            celdas += [f"{fila['pdr']:.3f}", _energia(fila["energia_bit_util_j"])]
        lineas.append(" & ".join(celdas) + " \\\\")
    encabezado = " & ".join(f"\\multicolumn{{2}}{{c}}{{{etiqueta(r)}}}" for r in resultados)
    reglas = "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(n))
    return (
        f"\\begin{{tabular}}{{l*{{{n}}}{{rr}}}}\n\\toprule\n"
        f" & {encabezado} \\\\\n{reglas}\n"
        "Política & " + " & ".join(["$\\PDR$ & $E_b$"] * n) + " \\\\\n\\midrule\n"
        + "\n".join(lineas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def macros(resultados: list[dict], pasajes: dict, resumen: dict, definicion: dict) -> dict[str, str]:
    valores = {"VenSeparacionS": f"{definicion['politicas']['separacion_s']:g}"}
    for r in resultados:
        x = letra(r)
        for fila in r["filas"]:
            prefijo = f"Ven{x}{fila['clave']}"
            valores[f"{prefijo}Pdr"] = f"{fila['pdr']:.3f}"
            valores[f"{prefijo}Eb"] = f"{fila['energia_bit_util_j'] * 1e6:.0f}"
            valores[f"{prefijo}FactorEb"] = f"{fila['factor_energia_bit_util']:.1f}"
            valores[f"{prefijo}Entregados"] = f"{fila['entregados_por_nodo']:.2f}"
            valores[f"{prefijo}CoSfPct"] = f"{100 * fila['perdida_co_sf']:.1f}"
    valores.update(
        {
            "VenLatVisibleKm": f"{resumen['visible_km']:.0f}",
            "VenLatUtilKm": f"{resumen['util_km']:.0f}",
            "VenLatUtilPct": f"{100 * resumen['util_fraccion']:.0f}",
            "VenLatPdrUtil": f"{pasajes['pdr_util']:g}",
            "VenLatEntregadosPeriodica": f"{resumen['entregados_medio_Periodica']:.2f}",
            "VenLatEntregadosCentro": f"{resumen['entregados_medio_Centro']:.2f}",
            "VenLatRepeticiones": str(definicion["pasajes_laterales"]["repeticiones"]),
            "VenLatErrorS": f"{pasajes['error_horario_s']:g}",
        }
    )
    return valores


def main() -> None:
    contenido = CONFIG_VENTANA.read_bytes()
    definicion = tomllib.loads(contenido.decode("utf-8"))
    rutas = {ruta.stem.split("_")[1]: ruta for ruta in campania.CONFIGS_POR_DEFECTO}
    resultados = [correr_politicas(rutas[x], definicion) for x in definicion["politicas"]["escenarios"]]
    resultado_d = next(r for r in resultados if r["esc"].nombre == cargar_escenario(rutas["D"]).nombre)
    pasajes = correr_pasajes(rutas["D"], definicion, mejor_error_horario(resultado_d, definicion))
    resumen = resumen_pasajes(pasajes)

    DIR_RES.mkdir(parents=True, exist_ok=True)
    campania.guardar_filas(DIR_RES / "politicas.csv", [f for r in resultados for f in r["filas"]])
    campania.guardar_filas(DIR_RES / "pasajes_laterales.csv", pasajes["filas"])
    figura_pasajes(pasajes, resumen, DIR_RES / "pasajes_laterales.pdf")
    meta = {
        "script": Path(__file__).resolve().relative_to(RAIZ).as_posix(),
        "archivo_definicion": CONFIG_VENTANA.relative_to(RAIZ).as_posix(),
        "sha256_definicion": sha256_texto(contenido),
        "semillas": "las de campania_escenarios.py: numpy.random.default_rng([semilla, n_nodos, sf, repeticion])",
        "escenarios": [r["meta"] for r in resultados],
        "pasajes_laterales": {"escenario": pasajes["esc"].nombre, "tiempo_de_corrida_s": pasajes["tiempo_s"], **resumen},
    }
    (DIR_RES / "ventana_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    campania.DIR_TABLAS.mkdir(parents=True, exist_ok=True)
    nombres = ", ".join(r["esc"].nombre for r in resultados)
    escribir_tex(campania.DIR_TABLAS / "tabla_ventana_politicas.tex", f"Políticas de transmisión de {nombres}", tabla_politicas(resultados))
    cuerpo = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros(resultados, pasajes, resumen, definicion).items())
    escribir_tex(campania.DIR_TABLAS / "valores_ventana.tex", f"Macros de la transmisión en la ventana ({nombres})", cuerpo)
    campania.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    figura_pasajes(pasajes, resumen, campania.DIR_FIGURAS / "ventana_pasajes_laterales.pdf")
    print(f"Resultados en {DIR_RES.relative_to(RAIZ).as_posix()}/; tabla, macros y figura en resultados/figuras/ y resultados/tablas/")


if __name__ == "__main__":
    main()

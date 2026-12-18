"""Tablas y macros de la memoria con el análisis de sensibilidad.

Lo usa sensibilidad_escenarios.py. Escribe en resultados/tablas/:

  tabla_sensibilidad.tex          PDR y energía por bit útil de cada variación, por escenario
  tabla_sensibilidad_captura.tex  efecto del umbral de captura con la mayor carga
  valores_sensibilidad.tex        macros con los valores que cita el texto
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from tablas_escenarios import cientifica, energia_uj, escribir_tex, etiqueta, letra

NUMERALES = {0: "Cero", 1: "Uno", 2: "Dos", 3: "Tres", 5: "Cinco", 6: "Seis", 15: "Quince", 60: "Sesenta", 300: "Cinco", 3600: "Sesenta"}


def _energia(valor_j: float) -> str:
    return energia_uj(valor_j) if math.isfinite(valor_j) else "$\\infty$"


def tabla(resultados: list[dict]) -> str:
    """Una fila por variación y dos columnas (PDR y E_b) por escenario."""
    n = len(resultados)
    lineas, grupo_anterior = [], None
    for i, base in enumerate(resultados[0]["filas"]):
        if grupo_anterior is not None and base["grupo"] != grupo_anterior:
            lineas.append("\\midrule")
        grupo_anterior = base["grupo"]
        celdas = [base["etiqueta"].replace("°", "\\textdegree{}")]
        for r in resultados:
            fila = r["filas"][i]
            if not fila["aplica"]:
                celdas += ["--", "--"]
            elif fila["es_referencia"] and base["grupo"] != "referencia":
                celdas.append("\\multicolumn{2}{c}{referencia}")
            else:
                celdas += [f"{fila['pdr']:.3f}", _energia(fila["energia_bit_util_j"])]
        lineas.append(" & ".join(celdas) + " \\\\")
    encabezado = " & ".join(f"\\multicolumn{{2}}{{c}}{{{etiqueta(r)}}}" for r in resultados)
    reglas = "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(n))
    return (
        f"\\begin{{tabular}}{{l*{{{n}}}{{rr}}}}\n\\toprule\n"
        f" & {encabezado} \\\\\n{reglas}\n"
        "Variación & " + " & ".join(["$\\PDR$ & $E_b$"] * n) + " \\\\\n\\midrule\n"
        + "\n".join(lineas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def tabla_captura(resultados: list[dict]) -> str:
    lineas = []
    for r in resultados:
        if not r["captura"]:
            continue
        ref = r["captura"][0]
        celdas = [etiqueta(r), f"\\num{{{ref['n_nodos']}}}", cientifica(ref["carga_g_analitica"]), f"{ref['p_exito_aloha']:.4f}"]
        celdas += [f"{f['fraccion_sin_interferencia']:.4f}" for f in r["captura"]]
        lineas.append(" & ".join(celdas) + " \\\\")
    gammas = [f["gamma_cap_db"] for f in resultados[0]["captura"]]
    return (
        f"\\begin{{tabular}}{{lrrr*{{{len(gammas)}}}{{r}}}}\n\\toprule\n"
        f" & & & & \\multicolumn{{{len(gammas)}}}{{c}}{{Supera la interferencia}} \\\\\n\\cmidrule(lr){{5-{4 + len(gammas)}}}\n"
        "Escenario & $N$ & $G$ & $e^{-2G}$ & " + " & ".join(f"$\\gamma_{{cap}}=\\SI{{{g:g}}}{{dB}}$" for g in gammas) + " \\\\\n\\midrule\n"
        + "\n".join(lineas)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def _sufijo(clave: str) -> str | None:
    """Nombre de macro para una variación, o None si alguno de sus números no tiene nombre."""
    partes = []
    for parte in clave.split("_"):
        coincide = re.fullmatch(r"([+-]?)(\d+(?:\.\d+)?)", parte)
        if not coincide:
            partes.append(parte.capitalize())
            continue
        numero = float(coincide.group(2))
        if numero != int(numero) or int(numero) not in NUMERALES:
            return None
        partes.append({"": "", "+": "Mas", "-": "Menos"}[coincide.group(1)] + NUMERALES[int(numero)])
    return "".join(partes)


def macros(resultados: list[dict]) -> dict[str, str]:
    valores = {}
    for r in resultados:
        clave = letra(r)
        for fila in r["filas"]:
            sufijo = _sufijo(fila["clave"])
            if sufijo is None or not fila["aplica"]:
                continue
            valores[f"Sen{clave}Pdr{sufijo}"] = f"{fila['pdr']:.3f}"
            valores[f"Sen{clave}PdrVentana{sufijo}"] = f"{fila['pdr_ventana']:.3f}"
            valores[f"Sen{clave}Eb{sufijo}"] = _energia(fila["energia_bit_util_j"])
            valores[f"Sen{clave}Paquetes{sufijo}"] = f"{fila['paquetes_por_corrida']:.1f}"
            valores[f"Sen{clave}Ocupacion{sufijo}"] = cientifica(fila["ocupacion_canal"])
            if math.isfinite(fila["razon_energia_bit_util"]):
                valores[f"Sen{clave}RazonEb{sufijo}"] = f"{fila['razon_energia_bit_util']:.1f}"
        for fila in r["captura"]:
            sufijo = NUMERALES.get(int(fila["gamma_cap_db"])) if fila["gamma_cap_db"] == int(fila["gamma_cap_db"]) else None
            if sufijo:
                valores[f"Sen{clave}SuperaCaptura{sufijo}Pct"] = f"{100 * fila['fraccion_sin_interferencia']:.1f}"
        if r["captura"]:
            valores[f"Sen{clave}CapturaNodos"] = str(r["captura"][0]["n_nodos"])
    return valores


def escribir(resultados: list[dict], dir_tablas: Path) -> None:
    dir_tablas.mkdir(parents=True, exist_ok=True)
    escribir_tex(
        dir_tablas / "tabla_sensibilidad.tex",
        "Sensibilidad con el SF de referencia: PDR y E_b [uJ/bit] al cambiar un parámetro por vez; -- indica que no aplica",
        tabla(resultados),
    )
    escribir_tex(
        dir_tablas / "tabla_sensibilidad_captura.tex",
        "Fracción de paquetes que supera la interferencia según el umbral de captura, con la mayor carga del barrido de nodos",
        tabla_captura(resultados),
    )
    cuerpo = "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in macros(resultados).items())
    escribir_tex(dir_tablas / "valores_sensibilidad.tex", "Macros del análisis de sensibilidad", cuerpo)

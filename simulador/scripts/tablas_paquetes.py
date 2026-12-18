"""Tablas y macros de la memoria con la comparación de paquetización.

Lo usa comparacion_paquetes.py. Escribe en resultados/tablas/:

  tabla_paquetes_formatos.tex    header de cada formato
  tabla_paquetes_tamanos.tex     payload, eficiencia y tiempo en aire por formato y K
  tabla_paquetes_escenarios.tex  efecto de K en cada escenario (formato de referencia: A, o M en el satélite)
  tabla_paquetes_muestras.tex    payload, eficiencia y K máximo por SF con la muestra de referencia y la ampliada
  valores_paquetes.tex           macros con los valores que cita el texto
  valores_paquetes_muestras.tex  macros de la muestra ampliada (sufijo Ampl)
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from lorasim import paquetes
from tablas_escenarios import NUMERALES, energia_uj, escribir_tex, etiqueta, letra

NOMBRE_CAMPO = {
    "id_nodo": "identificador de nodo",
    "secuencia": "secuencia",
    "tiempo_relativo": "tiempo relativo",
    "tiempo_absoluto": "tiempo absoluto",
}
NUMERAL_K = {1: "uno", 2: "dos", 4: "cuatro", 8: "ocho", 16: "dieciseis"}


def _campos(header) -> str:
    """Descripción de un header; el primario de CCSDS se nombra como un bloque."""
    if not header:
        return "Ninguno (DevAddr y FCnt de LoRaWAN)"
    partes = []
    if tuple(header[: len(paquetes.HEADER_PRIMARIO_CCSDS)]) == paquetes.HEADER_PRIMARIO_CCSDS:
        partes.append(f"header primario CCSDS ({sum(c.bits for c in paquetes.HEADER_PRIMARIO_CCSDS)})")
        header = header[len(paquetes.HEADER_PRIMARIO_CCSDS) :]
    partes += [f"{NOMBRE_CAMPO.get(c.nombre, c.nombre.replace('_', ' '))} ({c.bits})" for c in header]
    texto = ", ".join(partes)
    return texto[0].upper() + texto[1:]


def _sfs_admisibles(esc, maximos: list[dict]) -> list[int]:
    return [sf for sf in esc.barrido.sfs if any(f[f"k_max_sf{sf}"] > 0 for f in maximos)]


def tabla_formatos(esc, maximos: list[dict]) -> str:
    lineas = []
    for fila in maximos:
        fmt = replace(esc.paquete, formato=fila["formato"]).formato_paquete()
        gateway = "igual" if fmt.header_gateway is None else _campos(fmt.header_gateway)
        celdas = [fila["formato"], _campos(fmt.header), str(fmt.bytes_header), gateway, str(fmt.bytes_header_gateway)]
        lineas.append(" & ".join(celdas) + " \\\\")
    return (
        "\\begin{tabularx}{\\textwidth}{l Y r Y r}\n\\toprule\n"
        " & \\multicolumn{2}{c}{Header en el enlace LoRa} & \\multicolumn{2}{c}{Header a la salida de la gateway} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Formato & Campos (bits) & [B] & Campos (bits) & [B] \\\\\n\\midrule\n"
        + "\n".join(lineas)
        + "\n\\bottomrule\n\\end{tabularx}\n"
    )


def tabla_tamanos(esc, tamanos: list[dict], maximos: list[dict]) -> str:
    sfs = _sfs_admisibles(esc, maximos)
    bloques = []
    # A y C son iguales en el enlace LoRa: se muestran en un mismo bloque.
    for formatos, nombre in ((("A", "C"), "A y C"), (("B",), "B"), (("M",), "M")):
        filas = [f for f in tamanos if f["formato"] == formatos[0]]
        lineas = []
        for i, f in enumerate(filas):
            primera = f"\\multirow{{{len(filas)}}}{{*}}{{{nombre}}}" if i == 0 else ""
            celdas = [primera, str(f["n_muestras"]), str(f["payload_bytes"]), f"{f['eficiencia']:.2f}"]
            celdas += [f"{f[f't_aire_sf{sf}_ms']:.1f}" if f[f"admisible_sf{sf}"] else "--" for sf in sfs]
            celdas.append(f"{f[f'energia_muestra_sf{sfs[0]}_mj']:.2f}")
            lineas.append(" & ".join(celdas) + " \\\\")
        bloques.append("\n".join(lineas))
    return (
        f"\\begin{{tabular}}{{lrrr*{{{len(sfs)}}}{{r}}r}}\n\\toprule\n"
        f" & & & & \\multicolumn{{{len(sfs)}}}{{c}}{{$T_{{air}}$ [ms]}} & $E_p/K$ [mJ] \\\\\n"
        f"\\cmidrule(lr){{5-{4 + len(sfs)}}}\\cmidrule(lr){{{5 + len(sfs)}-{5 + len(sfs)}}}\n"
        "Formato & $K$ & $L$ [B] & $\\eta$ & " + " & ".join(f"SF{sf}" for sf in sfs) + f" & SF{sfs[0]} \\\\\n\\midrule\n"
        + "\n\\midrule\n".join(bloques)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def _filas_mostradas(resultado: dict, sfs: list[int], formato: str | None = None) -> list[dict]:
    """Filas de un formato (por defecto, el de referencia del escenario) con los SF dados."""
    formato = formato or resultado["esc"].paquete.formato
    filas = [f for f in resultado["filas"] if f["formato"] == formato and f["sf"] in sfs]
    return sorted(filas, key=lambda f: (-f["sf"], f["n_muestras"]))


def tabla_escenarios(resultados: list[dict], sfs_por_escenario: dict[str, list[int]]) -> str:
    bloques = []
    for r in resultados:
        filas = _filas_mostradas(r, sfs_por_escenario[r["esc"].nombre])
        lineas = []
        for i, f in enumerate(filas):
            primera = f"\\multirow{{{len(filas)}}}{{*}}{{{etiqueta(r)}}}" if i == 0 else ""
            celdas = [
                primera,
                str(f["sf"]),
                str(f["n_muestras"]),
                f"{f['t_aire_ms']:.1f}",
                f"{f['pdr']:.3f}",
                f"{f['pdr_ventana']:.3f}",
                f"{f['muestras_entregadas_por_corrida']:.1f}",
                energia_uj(f["energia_bit_util_j"]),
                energia_uj(f["energia_bit_util_ventana_j"]),
                f"{f['latencia_media_s'] / 60:.0f}",
            ]
            lineas.append(" & ".join(celdas) + " \\\\")
        bloques.append("\n".join(lineas))
    return (
        "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
        "Escenario & SF & $K$ & $T_{air}$ [ms] & $\\PDR$ & $\\PDR_w$ & Muestras & $E_b$ & $E_{b,w}$ & Espera [min] \\\\\n"
        "\\midrule\n" + "\n\\midrule\n".join(bloques) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def macros(resultados: list[dict], esc, tamanos: list[dict], maximos: list[dict], sfs_por_escenario: dict[str, list[int]]) -> dict[str, str]:
    valores = {
        "PaqPeriodoMuestreoMin": f"{esc.trafico.periodo_s / 60:g}",
        "PaqOverheadMacBytes": str(paquetes.OVERHEAD_LORAWAN_BYTES),
        "PaqBitsMuestra": str(esc.paquete.bits_por_muestra),
        "PaqBytesMuestra": str(paquetes.bytes_carga(1, esc.paquete.bytes_por_muestra)),
    }
    for fila in maximos:
        fmt = replace(esc.paquete, formato=fila["formato"]).formato_paquete()
        valores[f"PaqHeader{fila['formato']}Bytes"] = str(fmt.bytes_header)
        valores[f"PaqHeaderGateway{fila['formato']}Bytes"] = str(fmt.bytes_header_gateway)
        for sf in _sfs_admisibles(esc, maximos):
            valores[f"PaqKmax{fila['formato']}SF{NUMERALES[sf]}"] = str(fila[f"k_max_sf{sf}"])
            valores[f"PaqPayloadMaxSF{NUMERALES[sf]}"] = str(fila[f"payload_max_sf{sf}"])
            # Bits de aplicación que entran con esa SF: payload PHY máximo menos el overhead de la pila.
            valores[f"PaqBitsAppMaxSF{NUMERALES[sf]}"] = str(8 * (fila[f"payload_max_sf{sf}"] - fmt.bytes_mac))
    # Tamaños y sobrecosto del formato B respecto del A (mismo K y SF): cociente de tiempos en aire.
    por_caso = {(f["formato"], f["n_muestras"]): f for f in tamanos}
    for (formato, k), f in por_caso.items():
        if k in NUMERAL_K:
            valores[f"PaqL{formato}K{NUMERAL_K[k]}"] = str(f["payload_bytes"])
            valores[f"PaqEta{formato}K{NUMERAL_K[k]}"] = f"{f['eficiencia']:.2f}"
            valores[f"PaqLGateway{formato}K{NUMERAL_K[k]}"] = str(f["payload_gateway_bytes"])
    for (formato, k), f in por_caso.items():
        if formato != "B" or k not in NUMERAL_K:
            continue
        a = por_caso[("A", k)]
        for sf in _sfs_admisibles(esc, maximos):
            if f[f"admisible_sf{sf}"] and a[f"admisible_sf{sf}"]:
                sobrecosto = f[f"t_aire_sf{sf}_ms"] / a[f"t_aire_sf{sf}_ms"] - 1
                valores[f"PaqSobrecostoBSF{NUMERALES[sf]}K{NUMERAL_K[k]}Pct"] = f"{100 * sobrecosto:.0f}"

    for r in resultados:
        clave, sfs = letra(r), sfs_por_escenario[r["esc"].nombre]
        for formato in ("A", "B", "M"):
            for f in _filas_mostradas(r, sfs, formato):
                if f["n_muestras"] not in NUMERAL_K:
                    continue
                sufijo = f"{formato}SF{NUMERALES[f['sf']]}K{NUMERAL_K[f['n_muestras']]}"
                valores[f"Paq{clave}Eb{sufijo}"] = energia_uj(f["energia_bit_util_j"])
                valores[f"Paq{clave}EbMj{sufijo}"] = f"{f['energia_bit_util_j'] * 1e3:.2f}" if math.isfinite(f["energia_bit_util_j"]) else "--"
                valores[f"Paq{clave}Muestras{sufijo}"] = f"{f['muestras_entregadas_por_corrida']:.1f}"
                valores[f"Paq{clave}Pdr{sufijo}"] = f"{f['pdr']:.3f}"
                valores[f"Paq{clave}PdrVentana{sufijo}"] = f"{f['pdr_ventana']:.3f}"
        # Ahorro de energía por bit útil al pasar de K = 1 al mayor K, con el SF y el formato de referencia.
        ref = [f for f in _filas_mostradas(r, [r["esc"].lora.sf])]
        if len(ref) > 1:
            primero, ultimo = ref[0], ref[-1]
            valores[f"Paq{clave}KMayor"] = str(ultimo["n_muestras"])
            valores[f"Paq{clave}AhorroPct"] = f"{100 * (1 - ultimo['energia_bit_util_ventana_j'] / primero['energia_bit_util_ventana_j']):.0f}"
            valores[f"Paq{clave}HuecoKMayorH"] = f"{ultimo['periodo_paquete_s'] / 3600:.1f}"
            valores[f"Paq{clave}EsperaKMayorH"] = f"{ultimo['latencia_media_s'] / 3600:.1f}"
    return valores


def escribir(resultados: list[dict], esc, tamanos: list[dict], maximos: list[dict], sfs_por_escenario: dict[str, list[int]], dir_tablas: Path) -> None:
    dir_tablas.mkdir(parents=True, exist_ok=True)
    escribir_tex(dir_tablas / "tabla_paquetes_formatos.tex", "Headers de los formatos A, B, C y M y mayor K con tiempo en aire admisible", tabla_formatos(esc, maximos))
    escribir_tex(
        dir_tablas / "tabla_paquetes_tamanos.tex",
        "Payload, eficiencia, tiempo en aire y energía por muestra; -- indica que supera la permanencia máxima",
        tabla_tamanos(esc, tamanos, maximos),
    )
    escribir_tex(
        dir_tablas / "tabla_paquetes_escenarios.tex",
        "Efecto de K por escenario con su formato de referencia; E_b y E_b,w en uJ/bit; muestras entregadas por misión",
        tabla_escenarios(resultados, sfs_por_escenario),
    )
    cuerpo = "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in macros(resultados, esc, tamanos, maximos, sfs_por_escenario).items())
    escribir_tex(dir_tablas / "valores_paquetes.tex", "Macros de la comparación de paquetización", cuerpo)


# --- Muestra de referencia y muestra ampliada ------------------------------------------

# A y C son iguales en el enlace LoRa: se muestran en una misma fila.
FILAS_FORMATO = ((("A", "C"), "A y C"), (("B",), "B"), (("M",), "M"))


def _sfs_con_payload(maximos: list[dict], esc) -> list[int]:
    """SF cuyo tiempo de permanencia admite algún payload."""
    return [sf for sf in esc.barrido.sfs if maximos[0][f"payload_max_sf{sf}"] >= 0]


def _bloque_muestra(rotulo: str, esc, tamanos: list[dict], maximos: list[dict], sfs: list[int]) -> str:
    una = {f["formato"]: f for f in tamanos if f["n_muestras"] == 1}
    kmax = {f["formato"]: f for f in maximos}
    rotulos = [rotulo, f"({esc.paquete.bits_por_muestra} bits)"] + [""] * len(FILAS_FORMATO)
    lineas = []
    for i, (formatos, nombre) in enumerate(FILAS_FORMATO):
        f = una[formatos[0]]
        celdas = [rotulos[i], nombre, str(f["payload_bytes"]), f"{f['eficiencia']:.2f}"]
        celdas += [str(kmax[formatos[0]][f"k_max_sf{sf}"]) for sf in sfs]
        lineas.append(" & ".join(celdas) + " \\\\")
    return "\n".join(lineas)


def tabla_muestras(esc, esc_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl) -> str:
    sfs = _sfs_con_payload(maximos, esc)
    return (
        f"\\begin{{tabular}}{{llrr*{{{len(sfs)}}}{{r}}}}\n\\toprule\n"
        f" & & \\multicolumn{{2}}{{c}}{{$K=1$}} & \\multicolumn{{{len(sfs)}}}{{c}}{{$K_{{max}}$}} \\\\\n"
        f"\\cmidrule(lr){{3-4}}\\cmidrule(lr){{5-{4 + len(sfs)}}}\n"
        "Muestra & Formato & $L$ [B] & $\\eta$ & " + " & ".join(f"SF{sf}" for sf in sfs) + " \\\\\n\\midrule\n"
        + _bloque_muestra("Referencia", esc, tamanos, maximos, sfs)
        + "\n\\midrule\n"
        + _bloque_muestra("Ampliada", esc_ampl, tamanos_ampl, maximos_ampl, sfs)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def macros_muestras(resultados, resultados_ampl, esc, esc_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl) -> dict[str, str]:
    valores = {
        "PaqBitsMuestraAmpl": str(esc_ampl.paquete.bits_por_muestra),
        "PaqBytesMuestraAmpl": str(paquetes.bytes_carga(1, esc_ampl.paquete.bytes_por_muestra)),
    }
    for f in tamanos_ampl:
        if f["n_muestras"] == 1:
            valores[f"PaqL{f['formato']}KunoAmpl"] = str(f["payload_bytes"])
            valores[f"PaqEta{f['formato']}KunoAmpl"] = f"{f['eficiencia']:.2f}"
    # Energía de radio por muestra transmitida (E_p/K) con una muestra por paquete, con las dos muestras.
    for filas, sufijo in ((tamanos, ""), (tamanos_ampl, "Ampl")):
        for f in filas:
            if f["n_muestras"] != 1:
                continue
            for sf in esc.barrido.sfs:
                if f.get(f"admisible_sf{sf}"):
                    valores[f"PaqEm{f['formato']}SF{NUMERALES[sf]}Kuno{sufijo}"] = f"{f[f'energia_muestra_sf{sf}_mj']:.1f}"
    for fila in maximos_ampl:
        for sf in _sfs_con_payload(maximos_ampl, esc_ampl):
            valores[f"PaqKmax{fila['formato']}SF{NUMERALES[sf]}Ampl"] = str(fila[f"k_max_sf{sf}"])
    # Mayor muestra que entra sola en un paquete de cada formato: no depende de la muestra.
    for fila in maximos:
        fmt = replace(esc.paquete, formato=fila["formato"]).formato_paquete()
        for sf in _sfs_con_payload(maximos, esc):
            bits = 8 * (fila[f"payload_max_sf{sf}"] - fmt.bytes_mac - fmt.bytes_header - fmt.integridad_bytes)
            valores[f"PaqBitsMuestraMax{fila['formato']}SF{NUMERALES[sf]}"] = str(max(bits, 0))
    # Campaña con una muestra por paquete, con los mismos SF que muestra la tabla de escenarios.
    for r in resultados_ampl:
        clave = letra(r)
        for f in r["filas"]:
            if f["n_muestras"] != 1:
                continue
            sufijo = f"{f['formato']}SF{NUMERALES[f['sf']]}KunoAmpl"
            valores[f"Paq{clave}Eb{sufijo}"] = energia_uj(f["energia_bit_util_j"])
            valores[f"Paq{clave}EbMj{sufijo}"] = f"{f['energia_bit_util_j'] * 1e3:.2f}" if math.isfinite(f["energia_bit_util_j"]) else "--"
            valores[f"Paq{clave}Muestras{sufijo}"] = f"{f['muestras_entregadas_por_corrida']:.1f}"
            valores[f"Paq{clave}Pdr{sufijo}"] = f"{f['pdr']:.3f}"
            valores[f"Paq{clave}PdrVentana{sufijo}"] = f"{f['pdr_ventana']:.3f}"
            valores[f"Paq{clave}Taire{sufijo}"] = f"{f['t_aire_ms']:.1f}"
    for r in resultados:
        clave = letra(r)
        for f in r["filas"]:
            if f["n_muestras"] == 1:
                valores[f"Paq{clave}Taire{f['formato']}SF{NUMERALES[f['sf']]}Kuno"] = f"{f['t_aire_ms']:.1f}"
    return valores


def escribir_muestras(resultados, resultados_ampl, esc, esc_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl, dir_tablas: Path) -> None:
    dir_tablas.mkdir(parents=True, exist_ok=True)
    escribir_tex(
        dir_tablas / "tabla_paquetes_muestras.tex",
        "Payload y eficiencia con una muestra y mayor K con tiempo en aire admisible, con la muestra de referencia y la ampliada",
        tabla_muestras(esc, esc_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl),
    )
    cuerpo = "".join(
        f"\\newcommand{{\\{n}}}{{{v}}}\n"
        for n, v in macros_muestras(resultados, resultados_ampl, esc, esc_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl).items()
    )
    escribir_tex(dir_tablas / "valores_paquetes_muestras.tex", "Macros de la muestra ampliada en la comparación de paquetización", cuerpo)


# --- Tabla de variables (capítulo de requerimientos) -------------------------------


def _filas_variables(variables) -> list[str]:
    filas = []
    for v in variables:
        resolucion = v.resolucion_tex or f"\\SI{{{v.resolucion:g}}}{{{v.unidad}}}"
        rango = f"\\SIrange{{{v.minimo:g}}}{{{v.maximo:g}}}{{{v.unidad}}}"
        filas.append(f"{v.nombre} & {rango} & {resolucion} & {v.niveles} & {v.bits} \\\\")
    filas.append(f"Banderas de estado (una por variable) & -- & -- & -- & {len(variables)} \\\\")
    filas.append(f"\\multicolumn{{4}}{{l}}{{Total por muestra}} & {paquetes.bits_muestra(variables)} \\\\")
    return filas


def tabla_variables() -> str:
    """Variables, rangos, resoluciones, niveles y bits de las dos muestras (Tabla de variables)."""
    lineas = [
        "\\begin{tabular}{L{5.6cm} r r r r}",
        "\\toprule",
        "Variable & Rango & Resolución & Niveles & Bits \\\\",
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Muestra de referencia: variables del firmware del INTA}} \\\\",
        *_filas_variables(paquetes.VARIABLES_REFERENCIA),
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Muestra ampliada}} \\\\",
        *_filas_variables(paquetes.VARIABLES_AMPLIADA),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lineas) + "\n"


def escribir_tabla_variables(dir_tablas: Path) -> None:
    dir_tablas.mkdir(parents=True, exist_ok=True)
    escribir_tex(
        dir_tablas / "tabla_variables.tex",
        "Variables de las muestras de referencia y ampliada, con su costo en bits (lorasim/paquetes.py)",
        tabla_variables(),
    )

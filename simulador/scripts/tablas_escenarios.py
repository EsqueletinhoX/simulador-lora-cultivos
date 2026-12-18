"""Tablas y macros de la memoria con los resultados de la campaña de escenarios.

Lo usa campania_escenarios.py cuando corre los cuatro escenarios por defecto.
Escribe en resultados/tablas/:

  tabla_escenarios_parametros.tex   parámetros de cada escenario, leídos de los TOML
  tabla_escenarios_resultados.tex   PDR, energía por bit útil y ocupación con el SF de referencia
  tabla_escenarios_perdidas.tex     destino de los paquetes por causa de pérdida
  tabla_escenarios_sf.tex           métricas por spreading factor
  tabla_escenarios_carga.tex        efecto de la cantidad de nodos
  valores_escenarios.tex            macros con los valores que cita el texto

Cada resultado es el diccionario que devuelve campania_escenarios.correr_escenario:
esc, filas_sf, filas_carga, nodo_central y referencia.
"""

from __future__ import annotations

import math
from pathlib import Path

from lorasim import geometria, normativa
from lorasim.interferencia import cargar_umbrales_croce
from lorasim.trayectorias import TrayectoriaCircular, TrayectoriaGrilla

ETIQUETAS = {"A": "A. Terrestre", "B": "B. Dron", "C": "C. Globo", "D": "D. Satélite LEO"}
NUMERALES = {7: "siete", 8: "ocho", 9: "nueve", 10: "diez", 11: "once", 12: "doce"}
CAUSAS = ("ventana", "sensibilidad", "doppler", "co_sf", "inter_sf")


def letra(resultado: dict) -> str:
    return resultado["esc"].nombre.split("_")[0]


def etiqueta(resultado: dict) -> str:
    return ETIQUETAS.get(letra(resultado), resultado["esc"].nombre.replace("_", r"\_"))


def escribir_tex(ruta: Path, comentario: str, cuerpo: str) -> None:
    ruta.write_text(f"% {comentario}\n% Archivo generado automáticamente: no editar a mano.\n{cuerpo}", encoding="utf-8")


# --- Formato ------------------------------------------------------------------------


def cientifica(x: float) -> str:
    """Número en notación científica con dos cifras, en modo matemático."""
    if x == 0:
        return "0"
    exponente = math.floor(math.log10(abs(x)))
    mantisa = x / 10**exponente
    if round(mantisa, 1) >= 10:
        mantisa, exponente = mantisa / 10, exponente + 1
    return f"${mantisa:.1f}\\times10^{{{exponente}}}$"


def porcentaje(fraccion: float) -> str:
    """Fracción como porcentaje con un decimal; las fracciones no nulas menores que 0.05 % no se redondean a cero."""
    if fraccion == 0:
        return "0"
    if fraccion < 0.0005:
        return "$<0.1$"
    return f"{100 * fraccion:.1f}"


def energia_uj(valor_j: float) -> str:
    return f"{valor_j * 1e6:.0f}" if math.isfinite(valor_j) else "--"


def longitud(metros: float) -> str:
    return f"\\SI{{{metros / 1e3:g}}}{{km}}" if metros >= 1000 else f"\\SI{{{metros:g}}}{{m}}"


def duracion(segundos: float) -> str:
    return f"\\SI{{{segundos / 3600:g}}}{{h}}" if segundos >= 3600 else f"\\SI{{{segundos:g}}}{{s}}"


# --- Parámetros ---------------------------------------------------------------------


def _movimiento(esc) -> str:
    tray = esc.trayectoria
    if tray is None:
        return "Estática"
    if isinstance(tray, TrayectoriaGrilla):
        return f"Grilla de {tray.n_pasadas} pasadas, tierra plana"
    if isinstance(tray, TrayectoriaCircular):
        return "Órbita circular" if tray.v_m_s is None else "Deriva recta, Tierra esférica"
    return "Recta, tierra plana"


def _velocidad(esc) -> str:
    tray = esc.trayectoria
    if tray is None:
        return "--"
    v = tray.velocidad_m_s if isinstance(tray, TrayectoriaCircular) else tray.v_m_s
    return f"\\SI{{{v / 1e3:.2f}}}{{km/s}}" if v >= 1000 else f"\\SI{{{v:g}}}{{m/s}}"


def _centro_nodos(esc) -> str:
    """Ubicación del centro del rectángulo de nodos respecto de la gateway o de su recorrido."""
    tray, nodos = esc.trayectoria, esc.nodos
    if tray is None:
        return f"A {longitud(math.hypot(nodos.centro_x_m, nodos.centro_y_m))} de la gateway"
    if isinstance(tray, TrayectoriaGrilla):
        desvio = math.hypot(nodos.centro_x_m - tray.centro_x_m, nodos.centro_y_m - tray.centro_y_m)
        return "Centro de la grilla" if desvio == 0 else f"A {longitud(desvio)} del centro de la grilla"
    if isinstance(tray, TrayectoriaCircular):
        return "Sobre la traza" if nodos.centro_y_m == 0 else f"A {longitud(abs(nodos.centro_y_m))} de la traza"
    return "Sobre el recorrido" if nodos.centro_y_m == tray.y0_m else f"A {longitud(abs(nodos.centro_y_m - tray.y0_m))} del recorrido"


def _propagacion(esc) -> str:
    prop = esc.propagacion
    nombre = {"espacio_libre": "Espacio libre", "log_distancia": f"Log-distancia, $n={prop.exponente:g}$", "dos_rayos": "Dos rayos"}[prop.tipo]
    if prop.perdida_vegetacion_db:
        nombre += f", $L_{{veg}}=\\SI{{{prop.perdida_vegetacion_db:g}}}{{dB}}$"
    return nombre


def tabla_parametros(resultados: list[dict]) -> str:
    escenarios = [r["esc"] for r in resultados]
    n = len(escenarios)

    def por_escenario(funcion) -> list[str]:
        return [funcion(e) for e in escenarios]

    filas = [
        ("Altura de la gateway $h_g$", por_escenario(lambda e: longitud(e.trayectoria_gateway().h_gw_m))),
        ("Movimiento de la gateway", por_escenario(_movimiento)),
        ("Velocidad", por_escenario(_velocidad)),
        ("Nodos $N$", por_escenario(lambda e: str(e.trafico.n_nodos))),
        ("Área de los nodos", por_escenario(lambda e: f"{longitud(e.nodos.largo_m)} $\\times$ {longitud(e.nodos.ancho_m)}")),
        ("Centro del área", por_escenario(_centro_nodos)),
        ("Propagación", por_escenario(_propagacion)),
        ("Shadowing $\\sigma$", por_escenario(lambda e: f"\\SI{{{e.propagacion.sigma_shadowing_db:g}}}{{dB}}")),
        ("Ganancia de la gateway $G_r$", por_escenario(lambda e: f"\\SI{{{e.radio.gr_dbi:g}}}{{dBi}}")),
        ("Pérdidas misceláneas $L_{misc}$", por_escenario(lambda e: f"\\SI{{{e.radio.perdidas_misc_db:g}}}{{dB}}")),
        (
            "Elevación mínima $\\epsilon_{min}$",
            por_escenario(lambda e: f"\\SI{{{e.recepcion.elevacion_min_deg:g}}}{{\\degree}}" if e.recepcion.elevacion_min_deg else "--"),
        ),
        (
            "Error de frecuencia, nodo + gateway",
            por_escenario(lambda e: f"{e.recepcion.ppm_tx:g} + \\SI{{{e.recepcion.ppm_rx:g}}}{{ppm}}"),
        ),
        ("Deriva tolerada por Doppler", por_escenario(lambda e: {"paquete": "Por paquete", "simbolo": "Por símbolo"}[e.recepcion.criterio_deriva])),
        ("SF de referencia", por_escenario(lambda e: str(e.lora.sf))),
        ("Duración observada $T_{obs}$", por_escenario(lambda e: duracion(e.simulacion.duracion_s))),
        ("Repeticiones", por_escenario(lambda e: str(e.simulacion.repeticiones))),
    ]
    comunes = [
        (
            "Nodo y receptor",
            por_escenario(
                lambda e: f"$P_t=\\SI{{{e.radio.pt_dbm:g}}}{{dBm}}$, $G_t=\\SI{{{e.radio.gt_dbi:g}}}{{dBi}}$, "
                f"$NF=\\SI{{{e.radio.nf_db:g}}}{{dB}}$, $f_c=\\SI{{{e.radio.f_hz / 1e6:g}}}{{MHz}}$"
            ),
        ),
        (
            "LoRa",
            por_escenario(lambda e: f"BW \\SI{{{e.lora.bw_hz / 1e3:g}}}{{kHz}}, CR 4/{4 + e.lora.cr}, preámbulo de {e.lora.n_preambulo} símbolos"),
        ),
        (
            "Paquete",
            por_escenario(
                lambda e: f"Formato {e.paquete.formato}, {e.paquete.n_muestras} muestra{'s' if e.paquete.n_muestras > 1 else ''} "
                f"de {e.paquete.bits_por_muestra} bits: $L=\\SI{{{e.paquete.bytes_totales}}}{{B}}$"
            ),
        ),
        (
            "Tráfico",
            por_escenario(
                lambda e: f"$T_s=\\SI{{{e.trafico.periodo_s:g}}}{{s}}$, jitter de hasta \\SI{{{e.trafico.jitter_s:g}}}{{s}}, "
                f"$N_{{ch}}={e.trafico.n_canales}$ canales"
            ),
        ),
        (
            "Interferencia",
            por_escenario(
                lambda e: f"Nivel {e.interferencia.nivel}, $\\gamma_{{cap}}=\\SI{{{e.interferencia.gamma_cap_db:g}}}{{dB}}$, "
                + {"simulacion": "Tabla~I", "sx1272": "Tabla~II"}[e.interferencia.tabla]
                + " de Croce et al."
            ),
        ),
        (
            "Consumo en transmisión",
            por_escenario(lambda e: f"\\SI{{{e.energia.corriente_tx_a * 1e3:g}}}{{mA}} a \\SI{{{e.energia.tension_v:g}}}{{V}}"),
        ),
    ]
    lineas = []
    for nombre, celdas in filas:
        lineas.append(f"{nombre} & " + " & ".join(celdas) + " \\\\")
    lineas.append("\\midrule")
    for nombre, celdas in comunes:
        # Los parámetros iguales en todos los escenarios ocupan una sola celda.
        if len(set(celdas)) == 1:
            lineas.append(f"{nombre} & \\multicolumn{{{n}}}{{l}}{{{celdas[0]}}} \\\\")
        else:
            lineas.append(f"{nombre} & " + " & ".join(celdas) + " \\\\")
    return (
        f"\\begin{{tabularx}}{{\\textwidth}}{{L{{4.1cm}} *{{{n}}}{{Y}}}}\n\\toprule\n"
        "Parámetro & " + " & ".join(etiqueta(r) for r in resultados) + " \\\\\n\\midrule\n"
        + "\n".join(lineas)
        + "\n\\bottomrule\n\\end{tabularx}\n"
    )


# --- Resultados ---------------------------------------------------------------------


def _celdas_metricas(f: dict) -> list[str]:
    return [
        f"{f['pdr']:.3f}",
        f"{f['pdr_ventana']:.3f}",
        energia_uj(f["energia_bit_util_j"]),
        energia_uj(f["energia_bit_util_ventana_j"]),
        cientifica(f["ocupacion_canal"]),
    ]


def tabla_resultados(resultados: list[dict]) -> str:
    lineas = []
    for r in resultados:
        f = r["referencia"]
        celdas = [etiqueta(r), str(f["sf"]), f"{f['t_aire_ms']:.1f}", str(f["n_tx"]), f"{f['pdr']:.3f} $\\pm$ {f['pdr_ic95']:.3f}"]
        lineas.append(" & ".join(celdas + _celdas_metricas(f)[1:]) + " \\\\")
    return (
        "\\begin{tabular}{lrrrcrrrr}\n\\toprule\n"
        "Escenario & SF & $T_{air}$ [ms] & $N_{tx}$ & $\\PDR$ & $\\PDR_w$ & $E_b$ & $E_{b,w}$ & $U$ \\\\\n"
        "\\midrule\n" + "\n".join(lineas) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def tabla_perdidas(resultados: list[dict]) -> str:
    lineas = []
    for r in resultados:
        f = r["referencia"]
        celdas = [etiqueta(r), porcentaje(f["pdr"])] + [porcentaje(f[f"perdida_{causa}"]) for causa in CAUSAS]
        lineas.append(" & ".join(celdas) + " \\\\")
    return (
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{5}{c}{Perdidos por} \\\\\n\\cmidrule(lr){3-7}\n"
        "Escenario & Recibidos & Ventana & Sensibilidad & Doppler & Co-SF & Inter-SF \\\\\n"
        "\\midrule\n" + "\n".join(lineas) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def tabla_sf(resultados: list[dict]) -> str:
    bloques = []
    for r in resultados:
        admisibles = [f for f in r["filas_sf"] if f["admisible"]]
        lineas = []
        for i, f in enumerate(admisibles):
            primera = f"\\multirow{{{len(admisibles)}}}{{*}}{{{etiqueta(r)}}}" if i == 0 else ""
            lineas.append(" & ".join([primera, str(f["sf"]), f"{f['t_aire_ms']:.1f}"] + _celdas_metricas(f)) + " \\\\")
        bloques.append("\n".join(lineas))
    return (
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        "Escenario & SF & $T_{air}$ [ms] & $\\PDR$ & $\\PDR_w$ & $E_b$ & $E_{b,w}$ & $U$ \\\\\n"
        "\\midrule\n" + "\n\\midrule\n".join(bloques) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def tabla_carga(resultados: list[dict]) -> str:
    bloques = []
    for r in resultados:
        cantidades = list(dict.fromkeys(f["n_nodos"] for f in r["filas_carga"]))
        lineas = []
        for i, n in enumerate(cantidades):
            ref = next(f for f in r["filas_carga"] if f["n_nodos"] == n and f["caso"] == "referencia")
            mix = next(f for f in r["filas_carga"] if f["n_nodos"] == n and f["caso"] == "mixto")
            primera = f"\\multirow{{{len(cantidades)}}}{{*}}{{{etiqueta(r)}}}" if i == 0 else ""
            celdas = [
                primera,
                f"\\num{{{n}}}",
                cientifica(ref["carga_g_analitica"]),
                f"{ref['p_exito_aloha']:.4f}",
                f"{ref['fraccion_sin_interferencia']:.4f}",
                f"{mix['fraccion_sin_interferencia']:.4f}",
                f"{ref['pdr_ventana']:.3f}",
                f"{mix['pdr_ventana']:.3f}",
            ]
            lineas.append(" & ".join(celdas) + " \\\\")
        if lineas:
            bloques.append("\n".join(lineas))
    return (
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        " & & & & \\multicolumn{2}{c}{Supera la interferencia} & \\multicolumn{2}{c}{$\\PDR_w$} \\\\\n"
        "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
        "Escenario & $N$ & $G$ & $e^{-2G}$ & SF ref. & SF repartidos & SF ref. & SF repartidos \\\\\n"
        "\\midrule\n" + "\n\\midrule\n".join(bloques) + "\n\\bottomrule\n\\end{tabular}\n"
    )


# --- Macros -------------------------------------------------------------------------


def _fila_sf(resultado: dict, sf: int) -> dict:
    return next(f for f in resultado["filas_sf"] if f["sf"] == sf)


def macros(resultados: list[dict]) -> dict[str, str]:
    """Valores citados en el texto de la memoria, como {nombre de macro: valor}."""
    por_letra = {letra(r): r for r in resultados}
    primero = resultados[0]
    esc0 = primero["esc"]
    valores = {
        "EscPayloadBytes": str(esc0.paquete.bytes_totales),
        "EscBitsUtiles": str(esc0.paquete.bits_utiles),
        "EscCanales": str(esc0.trafico.n_canales),
        "EscPeriodoMin": f"{esc0.trafico.periodo_s / 60:g}",
        "EscJitterS": f"{esc0.trafico.jitter_s:g}",
        "EscDwellMs": f"{esc0.barrido.dwell_max_s * 1e3:.0f}",
    }
    for f in primero["filas_sf"]:
        valores[f"EscTaireSF{NUMERALES[f['sf']]}Ms"] = f"{f['t_aire_ms']:.1f}"
    # Umbrales inter-SF de la tabla de Croce et al. entre los SF admitidos: cuánto más fuerte debe ser el interferente.
    admitidos = [f["sf"] for f in primero["filas_sf"] if f["admisible"]]
    umbrales = cargar_umbrales_croce(esc0.interferencia.tabla)
    entre_sf = [-umbrales[(a, b)] for a in admitidos for b in admitidos if a != b]
    valores["EscSFAdmitidoMin"] = str(min(admitidos))
    valores["EscSFAdmitidoMax"] = str(max(admitidos))
    valores["EscUmbralInterSFMinDb"] = f"{min(entre_sf):g}"
    valores["EscUmbralInterSFMaxDb"] = f"{max(entre_sf):g}"

    for clave, r in por_letra.items():
        f, nodo, esc = r["referencia"], r["nodo_central"], r["esc"]
        valores.update(
            {
                f"Esc{clave}Pdr": f"{f['pdr']:.3f}",
                f"Esc{clave}PdrVentana": f"{f['pdr_ventana']:.3f}",
                f"Esc{clave}Eb": energia_uj(f["energia_bit_util_j"]),
                f"Esc{clave}EbVentana": energia_uj(f["energia_bit_util_ventana_j"]),
                f"Esc{clave}RelEb": f"{f['energia_bit_util_j'] / f['energia_bit_util_ventana_j']:.1f}",
                f"Esc{clave}FueraVentanaPct": f"{100 * f['perdida_ventana']:.0f}",
                f"Esc{clave}SensibilidadPct": f"{100 * f['perdida_sensibilidad']:.1f}",
                f"Esc{clave}PaquetesPorCorrida": f"{f['paquetes_por_corrida']:.1f}",
                f"Esc{clave}Nodos": str(esc.trafico.n_nodos),
                f"Esc{clave}SF": str(esc.lora.sf),
                f"Esc{clave}Formato": esc.paquete.formato,
                f"Esc{clave}PayloadBytes": str(esc.paquete.bytes_totales),
                f"Esc{clave}SFAdmitidoMax": str(max(normativa.sfs_admisibles(esc))),
                f"Esc{clave}VentanaS": f"{nodo['duracion_ventanas_elevacion_s']:.0f}",
                f"Esc{clave}VentanaH": f"{nodo['duracion_ventanas_elevacion_s'] / 3600:.1f}",
                f"Esc{clave}VentanaUtilS": f"{nodo['duracion_ventana_util_s']:.0f}",
                f"Esc{clave}Ventanas": str(len(nodo["ventanas_elevacion_s"])),
                f"Esc{clave}MargenMinVentanaDb": f"{nodo['margen_min_ventana_db']:.1f}",
                f"Esc{clave}MargenMaxDb": f"{nodo['margen_max_db']:.1f}",
                f"Esc{clave}DopplerMaxHz": f"{nodo['doppler_max_hz']:.0f}",
                f"Esc{clave}DopplerMaxKHz": f"{nodo['doppler_max_hz'] / 1e3:.1f}",
                f"Esc{clave}TasaDopplerMaxHzS": f"{nodo['tasa_doppler_max_hz_s']:.0f}",
                f"Esc{clave}PresupuestoDopplerKHz": f"{nodo['presupuesto_doppler_hz'] / 1e3:.1f}",
                f"Esc{clave}ElevMinDeg": f"{esc.recepcion.elevacion_min_deg:g}",
                f"Esc{clave}GrDbi": f"{esc.radio.gr_dbi:g}",
                f"Esc{clave}SigmaDb": f"{esc.propagacion.sigma_shadowing_db:g}",
                f"Esc{clave}DuracionS": f"{esc.simulacion.duracion_s:g}",
            }
        )
        # Tiempo en aire del paquete de referencia y ciclo de trabajo de un nodo, T_air / T_s.
        t_aire_ref_ms = _fila_sf(r, esc.lora.sf)["t_aire_ms"]
        valores[f"Esc{clave}TaireMs"] = f"{t_aire_ref_ms:.1f}"
        valores[f"Esc{clave}CicloTrabajo"] = cientifica(t_aire_ref_ms / 1e3 / esc.trafico.periodo_s)
        # Con gateway en altura: distancia a la que el suelo empieza a obstruir la primera zona de
        # Fresnel, 4 h_t h_r / lambda (Rappaport, cap. 2 de la memoria), frente al slant range en el
        # borde de la ventana (elevación mínima, Tierra esférica).
        if esc.recepcion.elevacion_min_deg > 0:
            h_g, h_n = esc.trayectoria_gateway().h_gw_m, esc.geometria.h_nodo_m
            obstruccion = 4 * h_g * h_n / geometria.longitud_onda(esc.radio.f_hz)
            eps = math.radians(esc.recepcion.elevacion_min_deg)
            r_g, r_n = geometria.RADIO_TIERRA_M + h_g, geometria.RADIO_TIERRA_M + h_n
            borde = math.sqrt(r_g**2 - (r_n * math.cos(eps)) ** 2) - r_n * math.sin(eps)
            for nombre, valor in (("ObstruccionFresnel", obstruccion), ("RangoBordeVentana", borde)):
                valores[f"Esc{clave}{nombre}M"] = f"{valor:.0f}"
                valores[f"Esc{clave}{nombre}Km"] = f"{valor / 1e3:.0f}"
        # Por SF admisible: PDR y energía por bit útil.
        for fila in r["filas_sf"]:
            if fila["admisible"]:
                sufijo = f"SF{NUMERALES[fila['sf']]}"
                valores[f"Esc{clave}Pdr{sufijo}"] = f"{fila['pdr']:.3f}"
                valores[f"Esc{clave}Eb{sufijo}"] = energia_uj(fila["energia_bit_util_j"])
                valores[f"Esc{clave}EbMj{sufijo}"] = (
                    f"{fila['energia_bit_util_j'] * 1e3:.2f}" if math.isfinite(fila["energia_bit_util_j"]) else "--"
                )
        # Carga máxima del barrido.
        if r["filas_carga"]:
            n_max = max(fila["n_nodos"] for fila in r["filas_carga"])
            ref = next(fila for fila in r["filas_carga"] if fila["n_nodos"] == n_max and fila["caso"] == "referencia")
            valores[f"Esc{clave}CargaMaxNodos"] = str(n_max)
            valores[f"Esc{clave}SuperaCargaMaxPct"] = f"{100 * ref['fraccion_sin_interferencia']:.1f}"
            valores[f"Esc{clave}AlohaCargaMaxPct"] = f"{100 * ref['p_exito_aloha']:.1f}"

    if "A" in por_letra and "D" in por_letra:
        a, d = por_letra["A"]["referencia"], por_letra["D"]["referencia"]
        valores["EscDRelEbA"] = f"{d['energia_bit_util_j'] / a['energia_bit_util_j']:.0f}"

    todas = [fila for r in resultados for fila in r["filas_carga"]]
    hasta_cien = [fila["fraccion_sin_interferencia"] for fila in todas if fila["n_nodos"] <= 100]
    if hasta_cien:
        valores["EscNoSuperaHastaCienMaxPct"] = f"{100 * (1 - min(hasta_cien)):.1f}"
    if todas:
        valores["EscInterSFMaxPorDiezMil"] = f"{1e4 * max(fila['perdida_inter_sf'] for fila in todas):.1f}"
        permanencias = [fila["permanencia_max_s"] for fila in todas] + [
            fila["permanencia_max_s"] for r in resultados for fila in r["filas_sf"] if fila["admisible"]
        ]
        valores["EscPermanenciaMaxMs"] = f"{1e3 * max(permanencias):.1f}"
    return valores


def escribir(resultados: list[dict], dir_tablas: Path) -> None:
    dir_tablas.mkdir(parents=True, exist_ok=True)
    nombres = ", ".join(r["esc"].nombre for r in resultados)
    escribir_tex(dir_tablas / "tabla_escenarios_parametros.tex", f"Parámetros de los escenarios {nombres}", tabla_parametros(resultados))
    escribir_tex(
        dir_tablas / "tabla_escenarios_resultados.tex",
        "SF de referencia de cada escenario; E_b y E_b,w en uJ/bit; PDR con intervalo de confianza del 95 %",
        tabla_resultados(resultados),
    )
    escribir_tex(dir_tablas / "tabla_escenarios_perdidas.tex", "Destino de los paquetes transmitidos [%], SF de referencia", tabla_perdidas(resultados))
    escribir_tex(dir_tablas / "tabla_escenarios_sf.tex", "Métricas por SF; E_b y E_b,w en uJ/bit", tabla_sf(resultados))
    escribir_tex(
        dir_tablas / "tabla_escenarios_carga.tex",
        "Barrido de la cantidad de nodos; G y exp(-2G) con el SF de referencia",
        tabla_carga(resultados),
    )
    cuerpo = "".join(f"\\newcommand{{\\{nombre}}}{{{valor}}}\n" for nombre, valor in macros(resultados).items())
    escribir_tex(dir_tablas / "valores_escenarios.tex", f"Macros de la campaña de los escenarios {nombres}", cuerpo)

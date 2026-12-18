"""Métricas de una campaña de paquetes (memoria, Sección "Métricas"; RM-08).

A partir de una o varias corridas de recepcion.simular (repeticiones de un
mismo caso) calcula:

    PDR              N_rx / N_tx, sobre todos los paquetes transmitidos en T_obs
    PDR en ventana   N_rx / N_w, sobre los paquetes transmitidos dentro de la
                     ventana válida (separa la visibilidad del resto de las pérdidas)
    E_b              energía de radio por bit útil entregado: toda la energía de
                     transmisión dividida por los bits útiles recibidos. Con
                     paquetes iguales es E_p / (b_u PDR), la expresión de la memoria
    ocupación        utilización del canal vista por la gateway, sum(T_air) /
                     (T_obs N_ch), con los paquetes que llegan a la gateway
    carga ofrecida   lo mismo con todos los paquetes transmitidos: es la G de
                     trafico.carga_ofrecida medida en la corrida
    goodput          b_u N_rx / T_obs
    fracción sin     de los paquetes que llegan a la gateway, los que cumplen el
    interferencia    criterio de interferencia (comparable con exp(-2G) de ALOHA)
    RSSI y SNR       media, desvío y percentiles 10, 50 y 90 del RSSI y la SNR que
                     la gateway reporta de los paquetes recibidos (módulo medicion)

reporte_gateway arma, además, la tabla por paquete que exportaría el servidor de
red (una fila por uplink recibido, con best_rssi_dbm y best_snr_db), para
comparar el simulador con las mediciones de la campaña (lorasim.mediciones).

Las repeticiones se acumulan: los conteos, las energías y los tiempos se suman
antes de calcular los cocientes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from . import normativa
from .enlace import Energia
from .recepcion import CAUSAS, Campania

# Cuantil normal del intervalo de confianza del 95 %.
Z_95 = 1.959964


def rachas_perdidas(campania: Campania) -> np.ndarray:
    """Longitud de cada racha de paquetes consecutivos de un mismo nodo que no se reciben.

    Sólo se cuentan los paquetes transmitidos dentro de la ventana válida: mide
    los huecos que dejan las pérdidas del enlace y de la interferencia, no la
    falta de visibilidad. Si cada paquete lleva K muestras tomadas cada T_s, una
    racha de n paquetes deja un hueco de n K T_s en la serie de mediciones.
    """
    en_ventana = np.flatnonzero(campania.en_ventana)
    if en_ventana.size == 0:
        return np.empty(0, dtype=int)
    orden = en_ventana[np.lexsort((campania.t_s[en_ventana], campania.nodo[en_ventana]))]
    nodo, recibido = campania.nodo[orden], campania.recibido[orden]
    # Una racha termina donde cambia el nodo o el resultado de la recepción.
    cambio = (nodo[1:] != nodo[:-1]) | (recibido[1:] != recibido[:-1])
    inicios = np.concatenate(([0], np.flatnonzero(cambio) + 1))
    longitudes = np.diff(np.concatenate((inicios, [orden.size])))
    return longitudes[~recibido[inicios]]


PERCENTILES_REPORTE = (10, 50, 90)


def reporte_gateway(campanias: Campania | Sequence[Campania]) -> dict[str, np.ndarray]:
    """Uplinks que reportaría la gateway, con las columnas del CSV de radio del servidor de red.

    Una fila por paquete recibido, en orden de llegada dentro de cada corrida.
    f_cnt es el contador de tramas de cada nodo, que cuenta también los paquetes
    perdidos, como el del nodo real: los huecos en f_cnt son las pérdidas.
    slant_range_m y elevacion_deg permiten graficar contra la distancia, como
    con la posición de la planilla de campo.
    """
    if isinstance(campanias, Campania):
        campanias = [campanias]
    columnas: dict[str, list[np.ndarray]] = {}
    for r, c in enumerate(campanias):
        # Contador de tramas: posición de cada paquete entre los de su nodo, en orden temporal.
        orden = np.lexsort((c.t_s, c.nodo))
        f_cnt = np.empty(len(c), dtype=int)
        inicios = np.searchsorted(c.nodo[orden], c.nodo[orden], side="left")
        f_cnt[orden] = np.arange(len(c)) - inicios
        sel = np.flatnonzero(c.recibido)
        datos = {
            "repeticion": np.full(sel.size, r),
            "t_s": c.t_s[sel],
            "nodo": c.nodo[sel],
            "f_cnt": f_cnt[sel],
            "spreading_factor": c.sf[sel],
            "slant_range_m": c.slant_range_m[sel],
            "elevacion_deg": c.elevacion_deg[sel],
            "pr_dbm": c.pr_dbm[sel],
            "best_rssi_dbm": c.rssi_dbm[sel],
            "best_snr_db": c.snr_db[sel],
        }
        for clave, valor in datos.items():
            columnas.setdefault(clave, []).append(valor)
    return {clave: np.concatenate(valores) for clave, valores in columnas.items()}


def _estadisticos(prefijo: str, valores: np.ndarray) -> dict[str, float]:
    """Media, desvío y percentiles de valores; nan si no hay ninguno."""
    hay = valores.size > 0
    resultado = {
        f"{prefijo}_media": float(valores.mean()) if hay else math.nan,
        f"{prefijo}_desvio": float(valores.std()) if hay else math.nan,
    }
    for q in PERCENTILES_REPORTE:
        resultado[f"{prefijo}_p{q}"] = float(np.percentile(valores, q)) if hay else math.nan
    return resultado


def resumir(campanias: Campania | Sequence[Campania], energia: Energia, bits_utiles: int) -> dict[str, float]:
    """Métricas acumuladas de las repeticiones de un caso.

    bits_utiles es b_u, los bits de muestras de cada paquete
    (config.ParametrosPaquete.bits_utiles). Los cocientes sin denominador
    quedan en nan, salvo las energías por bit, que valen inf si no se recibió
    ningún paquete.
    """
    if isinstance(campanias, Campania):
        campanias = [campanias]
    if not campanias:
        raise ValueError("Hace falta al menos una corrida")
    n_tx = sum(len(c) for c in campanias)
    n_ventana = sum(int(c.en_ventana.sum()) for c in campanias)
    n_rx = sum(int(c.recibido.sum()) for c in campanias)
    t_obs_canal = sum(c.duracion_s * c.n_canales for c in campanias)
    t_obs = sum(c.duracion_s for c in campanias)
    t_aire_total = sum(float(c.t_aire_s.sum()) for c in campanias)
    t_aire_gateway = sum(float(c.t_aire_s[c.llega].sum()) for c in campanias)
    t_aire_ventana = sum(float(c.t_aire_s[c.en_ventana].sum()) for c in campanias)
    n_llegan = sum(int(c.llega.sum()) for c in campanias)
    n_sin_interferencia = sum(int((c.llega & c.cumple_interferencia).sum()) for c in campanias)
    potencia_w = energia.tension_v * energia.corriente_tx_a

    pdr = n_rx / n_tx if n_tx else math.nan
    bits_entregados = bits_utiles * n_rx
    resumen = {
        "repeticiones": len(campanias),
        "n_tx": n_tx,
        "n_ventana": n_ventana,
        "n_rx": n_rx,
        "pdr": pdr,
        "pdr_ic95": Z_95 * math.sqrt(pdr * (1 - pdr) / n_tx) if n_tx else math.nan,
        "pdr_ventana": n_rx / n_ventana if n_ventana else math.nan,
        "fraccion_en_ventana": n_ventana / n_tx if n_tx else math.nan,
        "fraccion_sin_interferencia": n_sin_interferencia / n_llegan if n_llegan else math.nan,
        "paquetes_por_corrida": n_rx / len(campanias),
        "energia_paquete_j": potencia_w * t_aire_total / n_tx if n_tx else math.nan,
        "energia_bit_util_j": potencia_w * t_aire_total / bits_entregados if n_rx else math.inf,
        "energia_bit_util_ventana_j": potencia_w * t_aire_ventana / bits_entregados if n_rx else math.inf,
        "ocupacion_canal": t_aire_gateway / t_obs_canal,
        "carga_ofrecida": t_aire_total / t_obs_canal,
        "goodput_bps": bits_entregados / t_obs,
        "permanencia_max_s": max(
            normativa.permanencia_maxima_s(c.t_s, c.t_aire_s, c.nodo, c.canal, normativa.periodo_permanencia_s(c.n_canales))
            for c in campanias
        ),
    }
    for causa in CAUSAS:
        perdidos = sum(int(np.count_nonzero(c.causa == causa)) for c in campanias)
        resumen[f"perdida_{causa}"] = perdidos / n_tx if n_tx else math.nan
    # RSSI y SNR de lo que reporta la gateway: sólo los paquetes recibidos.
    resumen.update(_estadisticos("rssi_dbm", np.concatenate([c.rssi_dbm[c.recibido] for c in campanias])))
    resumen.update(_estadisticos("snr_db", np.concatenate([c.snr_db[c.recibido] for c in campanias])))
    rachas = np.concatenate([rachas_perdidas(c) for c in campanias])
    resumen["racha_perdida_media"] = float(rachas.mean()) if rachas.size else math.nan
    resumen["racha_perdida_max"] = int(rachas.max()) if rachas.size else 0
    return resumen

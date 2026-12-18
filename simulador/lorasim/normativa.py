"""Verificaciones regulatorias del escenario (memoria, "Restricciones del enlace y regulatorias").

Los límites son los que la memoria toma de la Res. ENACOM 4653/2019 y de la
norma ENACOM-Q2-63.03 V23.1 (Res. 1132/2023) para 915-928 MHz. La categoría
sale de la cantidad de canales sobre los que salta el nodo:

- Salto de frecuencia con al menos 50 frecuencias (canales de menos de
  250 kHz): hasta 1 W de cresta y 4 W de PIRE, con 1 dB menos de potencia por
  cada dB de ganancia de antena por encima de 6 dBi; permanencia de 0.4 s como
  máximo en cualquier canal dentro de 20 s.
- Sistema híbrido (Q2-63.03, punto 5.5), con salto entre menos de 50 canales:
  potencia de cresta menor a 1 W, densidad espectral menor a 8 dBm en 3 kHz con
  el salto desactivado, y permanencia de 0.4 s como máximo dentro de un período
  de 0.4 s por la cantidad de canales (D-51). La densidad se calcula suponiendo
  la potencia repartida en forma uniforme en el ancho de banda de LoRa.
- Un solo canal ("otros sistemas"): PIRE de -7 dBm como máximo.

Como criterio de diseño se exige además que cada transmisión no supere 0.4 s
(SUP-03); ese valor es el dwell_max_s del escenario.

El módulo no modifica el escenario: informa los incumplimientos para que quien
arma la corrida decida.
"""

from __future__ import annotations

import math

import numpy as np

from . import lora_phy

N_CANALES_SALTO_MIN = 50
POTENCIA_CRESTA_MAX_DBM = 30.0       # 1 W
PIRE_SALTO_MAX_DBM = 36.0            # 4 W
GANANCIA_SIN_REDUCCION_DBI = 6.0
PIRE_CANAL_FIJO_MAX_DBM = -7.0       # 200 uW
DENSIDAD_HIBRIDO_MAX_DBM = 8.0       # en 3 kHz, con el salto desactivado
ANCHO_DENSIDAD_HZ = 3e3
PERMANENCIA_MAX_S = 0.4
PERIODO_PERMANENCIA_S = 20.0

CATEGORIAS = ("salto", "hibrido", "otros")


def categoria(n_canales: int) -> str:
    """Categoría de la norma según la cantidad de canales sobre los que salta el nodo."""
    if n_canales >= N_CANALES_SALTO_MIN:
        return "salto"
    if n_canales >= 2:
        return "hibrido"
    return "otros"


def periodo_permanencia_s(n_canales: int) -> float:
    """Período en que se mide la permanencia: 20 s con salto; 0.4 s por canal en un sistema híbrido."""
    if categoria(n_canales) == "hibrido":
        return PERMANENCIA_MAX_S * n_canales
    return PERIODO_PERMANENCIA_S


def potencia_maxima_hibrido_dbm(bw_hz: float, gt_dbi: float = 0.0) -> float:
    """Potencia conducida máxima de un sistema híbrido: la menor entre 1 W y el límite de densidad espectral."""
    por_densidad = DENSIDAD_HIBRIDO_MAX_DBM + 10 * math.log10(bw_hz / ANCHO_DENSIDAD_HZ)
    return min(POTENCIA_CRESTA_MAX_DBM, por_densidad) - max(gt_dbi - GANANCIA_SIN_REDUCCION_DBI, 0.0)


def tiempo_en_aire_s(escenario, sf: int) -> float:
    """T_air del paquete de aplicación del escenario transmitido con el SF dado [s]."""
    return lora_phy.tiempo_en_aire(escenario.con_sf(sf), escenario.paquete.bytes_totales)


def cumple_permanencia(escenario, sf: int) -> bool:
    """True si una transmisión con ese SF no supera la permanencia máxima del escenario."""
    return tiempo_en_aire_s(escenario, sf) <= escenario.barrido.dwell_max_s


def sfs_admisibles(escenario) -> tuple[int, ...]:
    """SF del barrido del escenario cuyo tiempo en aire respeta la permanencia máxima."""
    return tuple(sf for sf in escenario.barrido.sfs if cumple_permanencia(escenario, sf))


def incumplimientos(escenario, sfs=None) -> list[str]:
    """Lista de incumplimientos regulatorios del escenario (vacía si no hay ninguno).

    sfs: spreading factors que se van a transmitir; por defecto, el del escenario.
    """
    radio, n_canales = escenario.radio, escenario.trafico.n_canales
    pire = radio.pt_dbm + radio.gt_dbi
    faltas = []
    if escenario.barrido.dwell_max_s > PERMANENCIA_MAX_S:
        faltas.append(
            f"dwell_max_s = {escenario.barrido.dwell_max_s:g} s supera la permanencia máxima de {PERMANENCIA_MAX_S:g} s"
        )
    for sf in sfs if sfs is not None else (escenario.lora.sf,):
        t_aire = tiempo_en_aire_s(escenario, sf)
        if t_aire > escenario.barrido.dwell_max_s:
            faltas.append(
                f"SF{sf}: tiempo en aire de {t_aire * 1e3:.1f} ms con {escenario.paquete.bytes_totales} B, "
                f"mayor que la permanencia máxima de {escenario.barrido.dwell_max_s * 1e3:.0f} ms (SUP-03)"
            )
    tipo = categoria(n_canales)
    if tipo == "salto":
        potencia_max = POTENCIA_CRESTA_MAX_DBM - max(radio.gt_dbi - GANANCIA_SIN_REDUCCION_DBI, 0.0)
        if radio.pt_dbm > potencia_max:
            faltas.append(f"Potencia de {radio.pt_dbm:g} dBm mayor que el máximo de {potencia_max:g} dBm con salto de frecuencia")
        if pire > PIRE_SALTO_MAX_DBM:
            faltas.append(f"PIRE de {pire:g} dBm mayor que el máximo de {PIRE_SALTO_MAX_DBM:g} dBm con salto de frecuencia")
    elif tipo == "hibrido":
        potencia_max = potencia_maxima_hibrido_dbm(escenario.lora.bw_hz, radio.gt_dbi)
        if radio.pt_dbm > potencia_max:
            faltas.append(
                f"Potencia de {radio.pt_dbm:g} dBm mayor que el máximo de {potencia_max:.1f} dBm de un sistema híbrido "
                f"con {escenario.lora.bw_hz / 1e3:g} kHz (densidad < {DENSIDAD_HIBRIDO_MAX_DBM:g} dBm en 3 kHz, D-51)"
            )
    elif pire > PIRE_CANAL_FIJO_MAX_DBM:
        faltas.append(
            f"PIRE de {pire:g} dBm en un solo canal: el máximo es {PIRE_CANAL_FIJO_MAX_DBM:g} dBm (RS-06)"
        )
    return faltas


def permanencia_maxima_s(t_inicio_s, t_aire_s, nodo, canal, periodo_s: float = PERIODO_PERMANENCIA_S) -> float:
    """Mayor tiempo de transmisión que un nodo acumula en un mismo canal dentro de periodo_s [s].

    Para cada paquete se suman su tiempo en aire y el de los paquetes siguientes
    del mismo nodo y canal que empiezan antes de periodo_s. Un paquete que
    empieza dentro del período se cuenta entero, de modo que el resultado es una
    cota superior de la ocupación real. Devuelve 0 si no hay paquetes.
    """
    t = np.asarray(t_inicio_s, dtype=float)
    if t.size == 0:
        return 0.0
    t_aire = np.broadcast_to(np.asarray(t_aire_s, dtype=float), t.shape)
    nodo, canal = np.asarray(nodo), np.asarray(canal)
    orden = np.lexsort((t, canal, nodo))
    t, t_aire, nodo, canal = t[orden], t_aire[orden], nodo[orden], canal[orden]
    acumulado = t_aire.copy()
    for k in range(1, t.size):
        # Pares (i, i + k) del mismo nodo y canal que empiezan con menos de periodo_s de diferencia.
        juntos = (nodo[k:] == nodo[:-k]) & (canal[k:] == canal[:-k]) & (t[k:] - t[:-k] < periodo_s)
        if not juntos.any():
            break
        acumulado[:-k] += np.where(juntos, t_aire[k:], 0.0)
    return float(acumulado.max())

"""Link budget y modelo de recepción determinístico/probabilístico del baseline.

P_r = P_t + G_t + G_r - L_prop(d) - L_misc
SNR = P_r - N,   N = -174 + 10 log10(BW) + NF
M   = P_r - S_rx(SF, BW) = SNR - SNR_req(SF)

Con shadowing log-normal de desvío sigma, la probabilidad de que el paquete
supere la sensibilidad es P = Phi(M / sigma). Con sigma = 0 el criterio es
determinístico: P = 1 si M >= 0, 0 en caso contrario.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import geometria, lora_phy
from .lora_phy import ConfiguracionLoRa
from .propagacion import ModeloPropagacion


DIAGRAMAS_NODO = ("constante", "dipolo_vertical")


@dataclass(frozen=True)
class Radio:
    """Parámetros de RF del par nodo-gateway.

    gt_dbi es la ganancia máxima de la antena del nodo. Con diagrama_nodo =
    "constante" se usa en cualquier dirección; con "dipolo_vertical" se le suma
    el diagrama de un dipolo de media onda vertical en función de la elevación
    con que el nodo ve la gateway (ganancia_relativa_dipolo_db).
    """

    f_hz: float = 915e6
    pt_dbm: float = 14.0
    gt_dbi: float = 2.15
    gr_dbi: float = 3.0
    perdidas_misc_db: float = 2.0
    nf_db: float = 6.0
    diagrama_nodo: str = "constante"

    def __post_init__(self) -> None:
        if self.diagrama_nodo not in DIAGRAMAS_NODO:
            raise ValueError(f"Diagrama de antena desconocido: {self.diagrama_nodo!r} (opciones: {DIAGRAMAS_NODO})")


def ganancia_relativa_dipolo_db(elevacion_deg):
    """Diagrama de un dipolo de media onda vertical respecto de su máximo, en dB.

    Con theta el ángulo desde el eje del dipolo (theta = 90° - elevación), el
    diagrama de potencia es [cos(pi/2 cos theta) / sin theta]^2: vale 1 en el
    horizonte (0 dB) y tiende a 0 hacia el cenit (nulo, -inf dB).
    """
    # Con theta desde el eje, cos(pi/2 cos theta) = sin(pi sin^2(theta/2)): evita restar números
    # casi iguales cerca del nulo, donde la forma directa da 0/0 por redondeo.
    theta = np.pi / 2 - np.abs(np.radians(np.asarray(elevacion_deg, dtype=float)))
    with np.errstate(divide="ignore", invalid="ignore"):
        relativa = np.sin(np.pi * np.sin(theta / 2) ** 2) / np.sin(theta)
        db = 20 * np.log10(relativa)
    return np.where(theta <= 0, -np.inf, db)[()]


@dataclass(frozen=True)
class Geometria:
    """Geometría estática del escenario terrestre (tierra plana)."""

    h_gw_m: float = 10.0
    h_nodo_m: float = 1.0
    h_cultivo_m: float = 0.6


@dataclass(frozen=True)
class Energia:
    """Consumo del transceptor durante la transmisión."""

    tension_v: float = 3.3
    corriente_tx_a: float = 0.045


def probabilidad_recepcion(margen_db, sigma_db):
    """P(P_r + X >= S_rx) con X ~ N(0, sigma^2)."""
    m = np.asarray(margen_db, dtype=float)
    if sigma_db == 0:
        return (m >= 0).astype(float)
    return 0.5 * (1 + np.vectorize(math.erf)(m / (sigma_db * math.sqrt(2))))


def energia_por_paquete_j(cfg: ConfiguracionLoRa, n_bytes: int, energia: Energia) -> float:
    """Energía de radio en transmisión, E_p = V I_tx T_air [J]."""
    return energia.tension_v * energia.corriente_tx_a * lora_phy.tiempo_en_aire(cfg, n_bytes)


def evaluar_enlace(
    d_h_m,
    cfg: ConfiguracionLoRa,
    radio: Radio,
    geo: Geometria,
    prop: ModeloPropagacion,
) -> dict[str, np.ndarray]:
    """Evalúa todas las magnitudes del link budget para una o varias distancias horizontales."""
    d_h = np.atleast_1d(np.asarray(d_h_m, dtype=float))
    r = geometria.slant_range(d_h, geo.h_gw_m, geo.h_nodo_m)
    return {
        "d_h_m": d_h,
        "slant_range_m": r,
        "elevacion_deg": geometria.angulo_elevacion_deg(d_h, geo.h_gw_m, geo.h_nodo_m),
        **_balance(r, cfg, radio, prop, geo.h_nodo_m, geo.h_gw_m),
    }


def evaluar_enlace_cinematica(
    cinematica,
    cfg: ConfiguracionLoRa,
    radio: Radio,
    prop: ModeloPropagacion,
    h_nodo_m: float,
) -> dict[str, np.ndarray]:
    """Link budget en función del tiempo para una gateway móvil.

    cinematica es el resultado de evaluar una trayectoria (trayectorias.Cinematica):
    aporta el slant range, la altura de la gateway y la elevación en cada instante,
    en lugar de la geometría estática de tierra plana de evaluar_enlace. El balance
    de potencia es el mismo.
    """
    r = np.atleast_1d(np.asarray(cinematica.slant_range_m, dtype=float))
    ajuste_gt = 0.0
    if radio.diagrama_nodo == "dipolo_vertical":
        ajuste_gt = np.atleast_1d(ganancia_relativa_dipolo_db(cinematica.elevacion_deg))
    return {
        "t_s": cinematica.t_s,
        "d_h_m": cinematica.d_h_m,
        "slant_range_m": r,
        "elevacion_deg": cinematica.elevacion_deg,
        **_balance(r, cfg, radio, prop, h_nodo_m, cinematica.h_gw_m, ajuste_gt),
    }


def potencia_recibida_dbm(perdida_db, radio: Radio, ajuste_gt_db=0.0):
    """P_r = P_t + G_t + G_r - L - L_misc [dBm], con ajuste_gt_db sumado a G_t (diagrama del nodo)."""
    return radio.pt_dbm + radio.gt_dbi + ajuste_gt_db + radio.gr_dbi - np.asarray(perdida_db, dtype=float) - radio.perdidas_misc_db


def _balance(
    r, cfg: ConfiguracionLoRa, radio: Radio, prop: ModeloPropagacion, h_nodo_m, h_gw_m, ajuste_gt_db=0.0
) -> dict[str, np.ndarray]:
    """Potencia recibida, SNR y margen para el slant range r [m].

    ajuste_gt_db se suma a la ganancia del nodo (diagrama de la antena).
    """
    perdida = prop.perdida_media_db(r, radio.f_hz, h_nodo_m, h_gw_m)
    pr = potencia_recibida_dbm(perdida, radio, ajuste_gt_db)
    ruido = lora_phy.piso_ruido_dbm(cfg.bw_hz, radio.nf_db)
    sens = lora_phy.sensibilidad_dbm(cfg, radio.nf_db)
    margen = pr - sens
    return {
        "perdida_db": perdida,
        "pr_dbm": pr,
        "ruido_dbm": np.full_like(r, ruido),
        "snr_db": pr - ruido,
        "sensibilidad_dbm": np.full_like(r, sens),
        "margen_db": margen,
        "p_recepcion": probabilidad_recepcion(margen, prop.sigma_shadowing_db),
    }


def alcance_maximo_m(
    cfg: ConfiguracionLoRa,
    radio: Radio,
    geo: Geometria,
    prop: ModeloPropagacion,
    margen_requerido_db: float = 0.0,
    d_min_m: float = 1.0,
    d_max_m: float = 1e6,
    tolerancia_m: float = 1.0,
) -> float:
    """Distancia horizontal máxima para la que M(d) >= margen_requerido_db (bisección).

    Se asume margen monótono decreciente con la distancia, lo cual vale para los
    tres modelos de propagación implementados. Devuelve d_max_m si el enlace
    cierra en todo el intervalo y nan si no cierra ni siquiera en d_min_m.
    """

    def margen(d: float) -> float:
        return float(evaluar_enlace(d, cfg, radio, geo, prop)["margen_db"][0]) - margen_requerido_db

    if margen(d_min_m) < 0:
        return float("nan")
    if margen(d_max_m) >= 0:
        return d_max_m
    lo, hi = d_min_m, d_max_m
    while hi - lo > tolerancia_m:
        medio = math.sqrt(lo * hi) if hi / lo > 2 else 0.5 * (lo + hi)
        if margen(medio) >= 0:
            lo = medio
        else:
            hi = medio
    return lo

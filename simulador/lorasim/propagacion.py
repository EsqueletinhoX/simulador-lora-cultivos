"""Modelos de pérdida de propagación para el baseline.

- espacio_libre: FSPL (ITU-R P.525).
- log_distancia: PL(d0) + 10 n log10(d/d0), con PL(d0) = FSPL(d0) por defecto.
- dos_rayos: tierra plana; FSPL hasta la distancia de cruce y 40 log10(d) después.

Las pérdidas por vegetación/clutter (L_veg) y por absorción atmosférica (L_atm)
se suman como términos explícitos, y el shadowing se describe por su desvío
estándar (se usa en el modelo de recepción). El desvanecimiento rápido
(Rayleigh o Rician) se sortea por paquete con desvanecimiento_db y se suma al
shadowing; por defecto no hay ("ninguno"). L_atm vale 0 por defecto: a 915 MHz
la absorción por gases es mínima y queda por debajo del rango de ITU-R P.676.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometria import C, longitud_onda

MODELOS = ("espacio_libre", "log_distancia", "dos_rayos")
DESVANECIMIENTOS = ("ninguno", "rayleigh", "rician")


def perdida_espacio_libre_db(d_m, f_hz):
    """L_FS = 20 log10(4 pi d f / c) [dB]."""
    d = np.asarray(d_m, dtype=float)
    return 20 * np.log10(4 * np.pi * d * np.asarray(f_hz, dtype=float) / C)


def perdida_log_distancia_db(d_m, f_hz, n, d0_m=1.0, pl_d0_db=None):
    """PL(d) = PL(d0) + 10 n log10(d / d0) [dB]."""
    if pl_d0_db is None:
        pl_d0_db = perdida_espacio_libre_db(d0_m, f_hz)
    return pl_d0_db + 10 * n * np.log10(np.asarray(d_m, dtype=float) / d0_m)


def distancia_cruce_dos_rayos(h_tx_m, h_rx_m, f_hz):
    """d_c = 4 pi h_t h_r / lambda [m]: a partir de aquí domina la aproximación de tierra plana."""
    return 4 * np.pi * h_tx_m * h_rx_m / longitud_onda(f_hz)


def perdida_dos_rayos_db(d_m, h_tx_m, h_rx_m, f_hz):
    """Pérdida de tierra plana por tramos [dB].

    Para d < d_c se usa FSPL; para d >= d_c, L = 40 log10(d) - 20 log10(h_t h_r).
    Ambas expresiones coinciden en d = d_c, por lo que la curva es continua.
    """
    d = np.asarray(d_m, dtype=float)
    d_c = distancia_cruce_dos_rayos(h_tx_m, h_rx_m, f_hz)
    tierra_plana = 40 * np.log10(d) - 20 * np.log10(h_tx_m * h_rx_m)
    return np.where(d < d_c, perdida_espacio_libre_db(d, f_hz), tierra_plana)


def desvanecimiento_db(tipo: str, factor_k_db: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Ganancia de desvanecimiento rápido de n paquetes, 10 log10 |h|^2 [dB], con E[|h|^2] = 1.

    rayleigh: h ~ CN(0, 1), |h|^2 exponencial de media 1.
    rician:   h = sqrt(K/(K+1)) + sqrt(1/(K+1)) CN(0, 1), con K = 10^(factor_k_db/10).
    ninguno:  0 dB, sin consumir números aleatorios (las corridas sin
              desvanecimiento no cambian con la semilla).
    """
    if tipo not in DESVANECIMIENTOS:
        raise ValueError(f"Desvanecimiento desconocido: {tipo!r}. Opciones: {DESVANECIMIENTOS}")
    if tipo == "ninguno":
        return np.zeros(n)
    difuso = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    if tipo == "rayleigh":
        h = difuso
    else:
        k = 10 ** (factor_k_db / 10)
        h = np.sqrt(k / (k + 1)) + np.sqrt(1 / (k + 1)) * difuso
    return 10 * np.log10(np.abs(h) ** 2)


@dataclass(frozen=True)
class ModeloPropagacion:
    tipo: str = "log_distancia"
    exponente: float = 2.8
    d0_m: float = 1.0
    sigma_shadowing_db: float = 0.0
    perdida_vegetacion_db: float = 0.0
    perdida_atmosferica_db: float = 0.0
    desvanecimiento: str = "ninguno"
    factor_k_db: float = 6.0

    def __post_init__(self) -> None:
        if self.tipo not in MODELOS:
            raise ValueError(f"Modelo de propagación desconocido: {self.tipo}. Opciones: {MODELOS}")
        if self.sigma_shadowing_db < 0:
            raise ValueError("El desvío de shadowing no puede ser negativo")
        if self.perdida_atmosferica_db < 0:
            raise ValueError("La pérdida atmosférica no puede ser negativa")
        if self.desvanecimiento not in DESVANECIMIENTOS:
            raise ValueError(f"Desvanecimiento desconocido: {self.desvanecimiento!r}. Opciones: {DESVANECIMIENTOS}")

    def perdida_media_db(self, d_m, f_hz, h_tx_m, h_rx_m):
        """Pérdida media de trayecto (sin shadowing) incluyendo L_veg y L_atm [dB]."""
        if self.tipo == "espacio_libre":
            base = perdida_espacio_libre_db(d_m, f_hz)
        elif self.tipo == "log_distancia":
            base = perdida_log_distancia_db(d_m, f_hz, self.exponente, self.d0_m)
        else:
            base = perdida_dos_rayos_db(d_m, h_tx_m, h_rx_m, f_hz)
        return base + self.perdida_vegetacion_db + self.perdida_atmosferica_db

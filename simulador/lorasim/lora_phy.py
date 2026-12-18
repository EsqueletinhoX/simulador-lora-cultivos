"""Modelo de capa física LoRa: duración de símbolo, tasa, tiempo en aire y sensibilidad.

Las expresiones siguen el datasheet Semtech SX1276/77/78/79 (Rev. 7, sec. 4.1.1),
la nota de aplicación AN1200.22 (piso de ruido) y la AN1200.80 (inmunidad al
Doppler). No se usan valores tabulados de tiempo en aire: todo se calcula a partir
de la configuración.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Densidad espectral de ruido térmico, 10 log10(kT * 1000) [dBm/Hz] (AN1200.22, sec. 4.2).
DENSIDAD_RUIDO_DBM_HZ = -174.0

# SNR mínima de demodulación por spreading factor (datasheet SX1276 Rev. 7, sec. 4.1.1.2, Tabla 13).
SNR_REQUERIDA_DB = {
    6: -5.0,
    7: -7.5,
    8: -10.0,
    9: -12.5,
    10: -15.0,
    11: -17.5,
    12: -20.0,
}

# Umbral de duración de símbolo a partir del cual se activa Low Data Rate Optimize.
UMBRAL_LDRO_S = 16e-3


@dataclass(frozen=True)
class ConfiguracionLoRa:
    """Parámetros de capa física de una transmisión LoRa.

    cr es el índice de coding rate: 1..4 corresponde a 4/5..4/8.
    ldro=None deja que se decida automáticamente según la duración de símbolo.
    """

    sf: int = 7
    bw_hz: float = 125e3
    cr: int = 1
    n_preambulo: int = 8
    header_explicito: bool = True
    crc: bool = True
    ldro: bool | None = None

    def __post_init__(self) -> None:
        if self.sf not in SNR_REQUERIDA_DB:
            raise ValueError(f"SF fuera de rango (6..12): {self.sf}")
        if self.cr not in (1, 2, 3, 4):
            raise ValueError(f"CR debe ser 1..4 (4/5..4/8): {self.cr}")
        if self.bw_hz <= 0:
            raise ValueError("El ancho de banda debe ser positivo")
        if self.n_preambulo < 6:
            raise ValueError("El preámbulo programable mínimo es de 6 símbolos")
        if self.sf == 6 and self.header_explicito:
            raise ValueError("SF6 sólo admite header implícito")

    @property
    def coding_rate(self) -> float:
        """Coding rate como fracción (4/5 .. 4/8)."""
        return 4.0 / (4 + self.cr)


def duracion_simbolo(cfg: ConfiguracionLoRa) -> float:
    """Duración de un símbolo chirp, T_sym = 2^SF / BW [s]."""
    return 2**cfg.sf / cfg.bw_hz


def ldro_activo(cfg: ConfiguracionLoRa) -> bool:
    """Indica si corresponde Low Data Rate Optimize (DE = 1)."""
    if cfg.ldro is not None:
        return cfg.ldro
    return duracion_simbolo(cfg) > UMBRAL_LDRO_S


def simbolos_payload(cfg: ConfiguracionLoRa, n_bytes: int) -> int:
    """Cantidad de símbolos de header + payload (incluye los 8 símbolos fijos)."""
    if not 0 <= n_bytes <= 255:
        raise ValueError(f"El payload LoRa debe estar entre 0 y 255 bytes: {n_bytes}")
    de = 1 if ldro_activo(cfg) else 0
    ih = 0 if cfg.header_explicito else 1
    crc = 1 if cfg.crc else 0
    numerador = 8 * n_bytes - 4 * cfg.sf + 28 + 16 * crc - 20 * ih
    denominador = 4 * (cfg.sf - 2 * de)
    return 8 + max(math.ceil(numerador / denominador) * (cfg.cr + 4), 0)


def tiempo_preambulo(cfg: ConfiguracionLoRa) -> float:
    """Duración del preámbulo, (N_pre + 4.25) T_sym [s]."""
    return (cfg.n_preambulo + 4.25) * duracion_simbolo(cfg)


def tiempo_en_aire(cfg: ConfiguracionLoRa, n_bytes: int) -> float:
    """Tiempo en aire total del paquete LoRa [s]."""
    return tiempo_preambulo(cfg) + simbolos_payload(cfg, n_bytes) * duracion_simbolo(cfg)


def tasa_bits_nominal(cfg: ConfiguracionLoRa) -> float:
    """Tasa de bits equivalente, R_b = SF * BW / 2^SF * CR [bit/s]."""
    return cfg.sf * cfg.bw_hz / 2**cfg.sf * cfg.coding_rate


def piso_ruido_dbm(bw_hz: float, nf_db: float) -> float:
    """Potencia de ruido referida a la entrada del receptor [dBm]."""
    return DENSIDAD_RUIDO_DBM_HZ + 10 * math.log10(bw_hz) + nf_db


def sensibilidad_dbm(cfg: ConfiguracionLoRa, nf_db: float = 6.0) -> float:
    """Sensibilidad estimada, S = -174 + 10 log10(BW) + NF + SNR_req [dBm]."""
    return piso_ruido_dbm(cfg.bw_hz, nf_db) + SNR_REQUERIDA_DB[cfg.sf]


# --- Inmunidad al Doppler (Semtech AN1200.80 Rev. 1.0, 2023, sec. 2) ---------------


def corrimiento_maximo_hz(bw_hz: float) -> float:
    """Error de frecuencia total admisible, BW/4 [Hz] (AN1200.80, sec. 2.1).

    Es un presupuesto que comparten el Doppler y los errores de los cristales
    del transmisor y del receptor.
    """
    return bw_hz / 4


def presupuesto_doppler_hz(bw_hz: float, f_hz: float, ppm_tx: float, ppm_rx: float) -> float:
    """Doppler admisible tras descontar los errores de cristal [Hz] (AN1200.80, sec. 2.1)."""
    return corrimiento_maximo_hz(bw_hz) - (ppm_tx + ppm_rx) * 1e-6 * f_hz


def deriva_maxima_paquete_hz(cfg: ConfiguracionLoRa) -> float:
    """Deriva de frecuencia tolerable en todo el paquete, BW/(3·2^SF) [Hz].

    Receptores SX12xx y SX1301 o anteriores (AN1200.80, sec. 2.2, ec. 3).
    """
    return cfg.bw_hz / (3 * 2**cfg.sf)


def deriva_maxima_simbolo_hz(cfg: ConfiguracionLoRa) -> float:
    """Deriva de frecuencia tolerable en un símbolo, 0.1·BW/2^SF [Hz].

    Receptores LR11xx y SX1302 o posteriores (AN1200.80, sec. 2.3, ec. 4).
    """
    return 0.1 * cfg.bw_hz / 2**cfg.sf


def payload_maximo_por_dwell(cfg: ConfiguracionLoRa, dwell_s: float) -> int | None:
    """Mayor payload [bytes] cuyo tiempo en aire no supera dwell_s, o None si ninguno.

    El datasheet SX1276 (sec. 4.1.1.7) define el payload de 1 a 255 bytes: un SF cuyo
    paquete de 1 byte ya supera dwell_s no admite ningún payload (SF11 y SF12 con 400 ms).
    """
    mejor = None
    for n in range(1, 256):
        if tiempo_en_aire(cfg, n) <= dwell_s:
            mejor = n
        else:
            break
    return mejor

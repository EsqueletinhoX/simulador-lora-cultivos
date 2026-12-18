"""RSSI y SNR tal como los reporta la gateway en cada paquete recibido.

Permite comparar las salidas del simulador con las columnas best_rssi_dbm y
best_snr_db de los uplinks que exporta el servidor de red (lorasim.mediciones).
Con P_r la potencia recibida del paquete (con shadowing y desvanecimiento, si
los hay) y N el piso de ruido térmico referido a la entrada,

    N    = -174 + 10 log10(BW) + NF                                  [dBm]
    SNR  = max(min(P_r - N, SNR_techo) + e, SNR_piso),  e ~ N(0, sigma_snr)   [dB]
    RSSI = 10 log10(10^(P_r/10) + 10^(N/10)) + offset                          [dBm]

y cada valor se redondea a la resolución con que lo informa la gateway.

- La SNR se satura abajo porque el concentrador no reporta valores por debajo
  de unos -20 dB, y arriba porque la estima a partir del ruido del propio
  demodulador: con señales fuertes deja de crecer y queda dispersa alrededor
  de un valor fijo. En los uplinks con RSSI >= -90 dBm de la campaña de
  diciembre de 2026 (Kerlink del INTA), donde la SNR real supera los 25 dB, la
  SNR reportada queda alrededor de 10 dB, con un desvío de 1.5 dB y nunca por
  encima de unos 14 dB (valores en simulador/scripts/saturacion_snr.py). e es
  ese error de estimación; se sortea por paquete y sólo si sigma_snr_db > 0.
- El RSSI es la potencia total en el canal (señal más ruido), por lo que no
  baja del piso de ruido aunque la señal esté por debajo. El offset representa
  la calibración del front-end de la gateway.
- Resolución: la Kerlink informa el RSSI en pasos de 1 dB y la SNR en pasos de
  0.25 dB (valores como 11.8, 12.2 y 12.5 en los CSV).

NF se toma de la sección [radio] del escenario y el resto, de [medicion].

Supuesto: la SNR es la relación señal a ruido térmico; no incluye la
interferencia de otros paquetes (esa queda en Campania.sinr_db).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import lora_phy


@dataclass(frozen=True)
class ParametrosMedicion:
    """Cómo reporta la gateway el RSSI y la SNR (sección [medicion]).

    Los valores por defecto (sin techo, sin error de estimación y sin
    redondeo) dan la SNR y el RSSI del modelo de enlace sin el efecto del
    receptor; los escenarios cargan los de la gateway del INTA.
    """

    snr_piso_db: float = -20.0
    offset_rssi_db: float = 0.0
    snr_techo_db: float = math.inf
    sigma_snr_db: float = 0.0
    paso_rssi_db: float = 0.0
    paso_snr_db: float = 0.0

    def __post_init__(self) -> None:
        if self.snr_techo_db <= self.snr_piso_db:
            raise ValueError("snr_techo_db debe ser mayor que snr_piso_db")
        if self.sigma_snr_db < 0:
            raise ValueError("sigma_snr_db no puede ser negativo")
        if self.paso_rssi_db < 0 or self.paso_snr_db < 0:
            raise ValueError("Los pasos de resolución no pueden ser negativos")


def cuantizar(valor, paso: float) -> np.ndarray:
    """Redondea al múltiplo de paso más cercano; paso = 0 deja el valor como está."""
    valor = np.asarray(valor, dtype=float)
    return np.round(valor / paso) * paso if paso > 0 else valor


def ruido_dbm(bw_hz: float, nf_db: float) -> float:
    """N = -174 + 10 log10(BW) + NF [dBm]."""
    return lora_phy.piso_ruido_dbm(bw_hz, nf_db)


def snr_db(pr_dbm, ruido, snr_piso_db: float = -20.0, snr_techo_db: float = math.inf) -> np.ndarray:
    """SNR reportada, P_r - N saturada entre snr_piso_db y snr_techo_db [dB]."""
    return np.clip(np.asarray(pr_dbm, dtype=float) - ruido, snr_piso_db, snr_techo_db)


def rssi_dbm(pr_dbm, ruido, offset_db: float = 0.0) -> np.ndarray:
    """RSSI, potencia de señal más ruido en el canal más el offset de calibración [dBm]."""
    pr = np.asarray(pr_dbm, dtype=float)
    return 10 * np.log10(10 ** (pr / 10) + 10 ** (ruido / 10)) + offset_db


def evaluar(
    pr_dbm,
    bw_hz: float,
    nf_db: float,
    parametros: ParametrosMedicion = ParametrosMedicion(),
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """RSSI y SNR reportados para potencias recibidas pr_dbm.

    rng hace falta sólo si parametros.sigma_snr_db > 0; sin error de
    estimación no se consumen números aleatorios.
    """
    n = ruido_dbm(bw_hz, nf_db)
    p = parametros
    pr = np.asarray(pr_dbm, dtype=float)
    snr = snr_db(pr, n, -math.inf, p.snr_techo_db)
    if p.sigma_snr_db > 0:
        if rng is None:
            raise ValueError("Con sigma_snr_db > 0 hace falta un generador aleatorio")
        snr = snr + rng.normal(0.0, p.sigma_snr_db, size=snr.shape)
    return {
        "rssi_dbm": cuantizar(rssi_dbm(pr, n, p.offset_rssi_db), p.paso_rssi_db),
        "snr_db": cuantizar(np.maximum(snr, p.snr_piso_db), p.paso_snr_db),
    }

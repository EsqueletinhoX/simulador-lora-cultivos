"""Geometría del enlace nodo-gateway: slant range, elevación, Fresnel y Doppler.

Todas las funciones aceptan escalares o arreglos de numpy.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0  # velocidad de la luz [m/s]
RADIO_TIERRA_M = 6_371_000.0
MU_TIERRA = 3.986004418e14  # parámetro gravitacional estándar [m^3/s^2]


def longitud_onda(f_hz):
    return C / np.asarray(f_hz, dtype=float)


def slant_range(d_h_m, h_gw_m, h_nodo_m):
    """Distancia directa R = sqrt(d_h^2 + (h_g - h_n)^2) [m]."""
    return np.hypot(np.asarray(d_h_m, dtype=float), np.asarray(h_gw_m) - np.asarray(h_nodo_m))


def angulo_elevacion_deg(d_h_m, h_gw_m, h_nodo_m):
    """Ángulo de elevación visto desde el nodo [grados], tierra plana."""
    return np.degrees(np.arctan2(np.asarray(h_gw_m) - np.asarray(h_nodo_m), np.asarray(d_h_m, dtype=float)))


def radio_fresnel(d1_m, d2_m, f_hz, n=1):
    """Radio de la n-ésima zona de Fresnel en un punto a d1 y d2 de los extremos [m]."""
    d1 = np.asarray(d1_m, dtype=float)
    d2 = np.asarray(d2_m, dtype=float)
    return np.sqrt(n * longitud_onda(f_hz) * d1 * d2 / (d1 + d2))


def despeje_fresnel_minimo(d_h_m, h_tx_m, h_rx_m, f_hz, h_obstaculo_m, muestras=200):
    """Mínimo, a lo largo del trayecto, de (altura del rayo directo - obstáculo) / F1.

    Modela un obstáculo uniforme de altura h_obstaculo_m (p. ej. el canopeo del
    cultivo) sobre tierra plana. Valores >= 0.6 suelen considerarse despeje
    suficiente; valores negativos indican rayo directo obstruido.
    """
    if d_h_m <= 0:
        raise ValueError("La distancia horizontal debe ser positiva")
    x = np.linspace(0, d_h_m, muestras + 2)[1:-1]
    h_rayo = h_tx_m + (h_rx_m - h_tx_m) * x / d_h_m
    f1 = radio_fresnel(x, d_h_m - x, f_hz)
    return float(np.min((h_rayo - h_obstaculo_m) / f1))


def horizonte_radio_m(h1_m, h2_m, k=4 / 3):
    """Distancia máxima con línea de vista sobre Tierra esférica de radio efectivo k*R [m]."""
    r_ef = k * RADIO_TIERRA_M
    return float(np.sqrt(2 * r_ef * h1_m) + np.sqrt(2 * r_ef * h2_m))


def doppler_hz(v_radial_m_s, f_hz):
    """Corrimiento Doppler f_D = v_r / c * f_c [Hz] (v_r > 0: acercamiento)."""
    return np.asarray(v_radial_m_s, dtype=float) / C * np.asarray(f_hz, dtype=float)


def cotas_doppler_leo(h_m, f_hz):
    """Cotas de Doppler para un pasaje cenital de un satélite en órbita circular.

    Modelo simplificado: Tierra esférica sin rotación, pasaje por el cenit.
    Devuelve (Doppler máximo [Hz] en el horizonte, tasa de Doppler máxima [Hz/s]
    en el cenit, velocidad orbital [m/s]).
    """
    r = RADIO_TIERRA_M + h_m
    v = np.sqrt(MU_TIERRA / r)
    v_radial_max = v * RADIO_TIERRA_M / r
    aceleracion_radial_max = v**2 * RADIO_TIERRA_M / (r * h_m)
    return (
        float(doppler_hz(v_radial_max, f_hz)),
        float(doppler_hz(aceleracion_radial_max, f_hz)),
        float(v),
    )

"""Generación de tráfico periódico y verificación con ALOHA puro (memoria, Sección de tráfico).

Cada nodo j transmite en

    t_{j,m} = phi_j + m T_s + delta_{j,m},   phi_j ~ U(0, T_s),   delta_{j,m} ~ U(0, J)

con J el jitter máximo. El canal de cada paquete se sortea de manera uniforme
entre N_ch canales (salto de frecuencia, decisión D-10). Es la política
"periodica": el nodo transmite sin saber si la gateway está a la vista.

La política "ventana" representa un nodo que conoce el plan de vuelo o las
efemérides de la gateway y guarda sus muestras para transmitirlas dentro de su
ventana de visibilidad (almacenamiento y reenvío, RS-05). Cada nodo transmite
paquetes_por_ventana paquetes por misión, ubicados:

    centro     alrededor del instante de máxima elevación, separados
               separacion_s entre sí (el centro del intervalo de visibilidad
               en un pasaje simétrico; Andreadis et al., Alvarez et al.);
    uniforme   en instantes al azar dentro de la ventana.

error_horario_s es el desvío de un corrimiento común a todos los paquetes de un
nodo en una misión (viento, error en el horario de partida o del reloj). Un
nodo sin ventana no transmite. La carga ofrecida normalizada por canal es

    G = N T_air / (T_s N_ch)

y la verificación analítica es la probabilidad de éxito de ALOHA puro sin
captura, P_s = exp(-2G).

El generador aleatorio siempre se recibe como argumento (numpy.random.Generator)
para que la semilla quede registrada por quien arma la corrida (RNF-01).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


POLITICAS = ("periodica", "ventana")
UBICACIONES = ("centro", "uniforme")


@dataclass(frozen=True)
class ParametrosTrafico:
    """Tráfico de una población de nodos idénticos.

    jitter_s es la cota J del retardo aleatorio que cada nodo suma a cada
    transmisión (0 <= delta < J). Debe ser menor o igual que el período para
    que las transmisiones de un mismo nodo conserven su orden. Los campos
    paquetes_por_ventana, ubicacion, separacion_s y error_horario_s sólo se
    usan con la política "ventana".
    """

    n_nodos: int = 10
    periodo_s: float = 900.0
    jitter_s: float = 0.0
    n_canales: int = 1
    politica: str = "periodica"
    paquetes_por_ventana: int = 1
    ubicacion: str = "centro"
    separacion_s: float = 20.0
    error_horario_s: float = 0.0

    def __post_init__(self) -> None:
        if self.politica not in POLITICAS:
            raise ValueError(f"Política de transmisión desconocida: {self.politica!r} (opciones: {POLITICAS})")
        if self.ubicacion not in UBICACIONES:
            raise ValueError(f"Ubicación desconocida: {self.ubicacion!r} (opciones: {UBICACIONES})")
        if self.paquetes_por_ventana < 1:
            raise ValueError("paquetes_por_ventana debe ser >= 1")
        if self.separacion_s < 0 or self.error_horario_s < 0:
            raise ValueError("separacion_s y error_horario_s deben ser no negativos")
        if self.n_nodos < 1:
            raise ValueError("n_nodos debe ser >= 1")
        if self.periodo_s <= 0:
            raise ValueError("periodo_s debe ser positivo")
        if not 0 <= self.jitter_s <= self.periodo_s:
            raise ValueError("jitter_s debe estar entre 0 y periodo_s")
        if self.n_canales < 1:
            raise ValueError("n_canales debe ser >= 1")


@dataclass(frozen=True)
class Transmisiones:
    """Transmisiones generadas, ordenadas por instante de inicio."""

    t_s: np.ndarray
    nodo: np.ndarray
    canal: np.ndarray

    def __len__(self) -> int:
        return len(self.t_s)


def generar_transmisiones(
    trafico: ParametrosTrafico,
    duracion_s: float,
    rng: np.random.Generator,
) -> Transmisiones:
    """Instantes de inicio de transmisión de todos los nodos en [0, duracion_s)."""
    if duracion_s <= 0:
        raise ValueError("duracion_s debe ser positiva")
    n, ts = trafico.n_nodos, trafico.periodo_s
    fase = rng.uniform(0.0, ts, size=n)
    # Con jitter se arranca en m = -1: las transmisiones del período anterior que
    # el retardo empuja dentro de [0, T_s) evitan un transitorio inicial con
    # menos tráfico que en régimen.
    m = np.arange(-1 if trafico.jitter_s > 0 else 0, math.ceil(duracion_s / ts))
    t = fase[:, None] + m[None, :] * ts
    if trafico.jitter_s > 0:
        t = t + rng.uniform(0.0, trafico.jitter_s, size=t.shape)
    nodo = np.broadcast_to(np.arange(n)[:, None], t.shape)
    canal = rng.integers(0, trafico.n_canales, size=t.shape)

    dentro = (t >= 0) & (t < duracion_s)
    t, nodo, canal = t[dentro], nodo[dentro], canal[dentro]
    orden = np.argsort(t, kind="stable")
    return Transmisiones(t_s=t[orden], nodo=nodo[orden], canal=canal[orden])


def generar_en_ventana(
    trafico: ParametrosTrafico,
    ventanas: list[list[tuple[float, float]]],
    t_max_elevacion_s: list[float | None],
    t_aire_s: list[float],
    rng: np.random.Generator,
) -> Transmisiones:
    """Transmisiones de la política "ventana": cada nodo transmite dentro de su ventana de visibilidad.

    ventanas[j] son los intervalos (inicio, fin) en que el nodo j ve la gateway
    con la elevación mínima; t_max_elevacion_s[j], el instante de máxima
    elevación (None si el nodo no tiene ventana) y t_aire_s[j], el tiempo en
    aire de sus paquetes. Con ubicacion = "centro" el instante medio de los
    paquetes se reparte alrededor de la máxima elevación; con "uniforme", el
    inicio se sortea de modo que el paquete entre completo en alguna ventana.
    Luego se suma el error de horario, común a los paquetes de cada nodo.
    """
    n = trafico.n_nodos
    if not len(ventanas) == len(t_max_elevacion_s) == len(t_aire_s) == n:
        raise ValueError("Hace falta una lista de ventanas, un instante y un tiempo en aire por nodo")
    k = trafico.paquetes_por_ventana
    tiempos, nodos = [], []
    for j in range(n):
        if not ventanas[j]:
            continue
        if trafico.ubicacion == "centro":
            desplazamientos = (np.arange(k) - (k - 1) / 2) * trafico.separacion_s
            t = t_max_elevacion_s[j] + desplazamientos - t_aire_s[j] / 2
        else:
            inicio = np.array([a for a, _ in ventanas[j]])
            utiles = np.clip(np.array([b for _, b in ventanas[j]]) - inicio - t_aire_s[j], 0.0, None)
            if utiles.sum() <= 0:
                continue
            # Posición al azar sobre la unión de las ventanas en las que entra un paquete completo.
            limites = np.cumsum(utiles)
            u = np.sort(rng.uniform(0.0, limites[-1], size=k))
            cual = np.searchsorted(limites, u, side="right")
            t = inicio[cual] + u - (limites[cual] - utiles[cual])
        if trafico.error_horario_s > 0:
            t = t + rng.normal(0.0, trafico.error_horario_s)
        tiempos.append(t)
        nodos.append(np.full(k, j))
    if not tiempos:
        vacio = np.empty(0)
        return Transmisiones(t_s=vacio, nodo=vacio.astype(int), canal=vacio.astype(int))
    t, nodo = np.concatenate(tiempos), np.concatenate(nodos)
    canal = rng.integers(0, trafico.n_canales, size=t.size)
    orden = np.argsort(t, kind="stable")
    return Transmisiones(t_s=t[orden], nodo=nodo[orden], canal=canal[orden])


# --- Carga ofrecida y referencias analíticas --------------------------------------


def carga_ofrecida(n_nodos: int, t_air_s: float, periodo_s: float, n_canales: int = 1) -> float:
    """Carga ofrecida normalizada por canal, G = N T_air / (T_s N_ch)."""
    if periodo_s <= 0 or n_canales < 1:
        raise ValueError("periodo_s debe ser positivo y n_canales >= 1")
    return n_nodos * t_air_s / (periodo_s * n_canales)


def prob_exito_aloha(g):
    """Probabilidad de éxito de ALOHA puro sin captura, P_s = exp(-2G)."""
    return np.exp(-2.0 * np.asarray(g, dtype=float))[()]


def prob_exito_periodico(n_nodos: int, t_air_s: float, periodo_s: float, n_canales: int = 1) -> float:
    """Probabilidad de éxito con N nodos periódicos de fase uniforme, sin captura.

    Cada uno de los otros N-1 nodos cae en la ventana vulnerable de 2 T_air
    y en el mismo canal con probabilidad 2 T_air / (T_s N_ch):

        P_s = (1 - 2 T_air / (T_s N_ch))^(N-1)

    Tiende a exp(-2G) cuando N crece con G fijo: es la referencia exacta para
    poblaciones chicas, donde la aproximación de Poisson de ALOHA no vale.
    Es exacta sin jitter y una muy buena aproximación con jitter si
    T_air << T_s.
    """
    p = 2.0 * t_air_s / (periodo_s * n_canales)
    return max(1.0 - p, 0.0) ** (n_nodos - 1)


# --- Verificación por simulación --------------------------------------------------


def sin_colision(t_inicio_s, t_air_s, canal=None) -> np.ndarray:
    """Indica, por paquete, si no se superpone con ningún otro en su canal.

    Es el nivel 1 del modelo de interferencia (colisión destructiva, mismo SF,
    sin captura), que alcanza para contrastar con ALOHA puro. t_air_s puede
    ser un escalar o un valor por paquete. Los intervalos que sólo se tocan
    en un extremo no colisionan.
    """
    t = np.asarray(t_inicio_s, dtype=float)
    fin = t + np.broadcast_to(np.asarray(t_air_s, dtype=float), t.shape)
    canal = np.zeros(t.shape, dtype=int) if canal is None else np.asarray(canal)
    libre = np.ones(t.shape, dtype=bool)
    for c in np.unique(canal):
        idx = np.flatnonzero(canal == c)
        idx = idx[np.argsort(t[idx], kind="stable")]
        ti, fi = t[idx], fin[idx]
        choca = np.zeros(len(idx), dtype=bool)
        # Con algún paquete anterior: empieza antes de que termine el más largo de ellos.
        choca[1:] |= ti[1:] < np.maximum.accumulate(fi)[:-1]
        # Con algún paquete posterior: el siguiente empieza antes de que éste termine.
        choca[:-1] |= ti[1:] < fi[:-1]
        libre[idx] = ~choca
    return libre


def prob_exito_simulada(
    trafico: ParametrosTrafico,
    t_air_s: float,
    duracion_s: float,
    rng: np.random.Generator,
) -> float:
    """Fracción de paquetes sin colisión en una corrida de duracion_s."""
    tx = generar_transmisiones(trafico, duracion_s, rng)
    if len(tx) == 0:
        return float("nan")
    return float(np.mean(sin_colision(tx.t_s, t_air_s, tx.canal)))

"""Interferencia y captura entre paquetes LoRa (memoria, Sección "Interferencia y captura").

Dos paquetes interfieren si sus intervalos [t, t + T_air] se superponen en el
mismo canal. El paquete de referencia i sobrevive si, para cada SF interferente
k, la relación señal-interferencia cumple

    SIR_{i,k} = P_{r,i} - I_k >= gamma(SF_i, k)        [dB]

donde I_k es la potencia de los interferentes de SF k y gamma depende del nivel:

    Nivel 1  colisión destructiva: gamma = +inf si k = SF_i (cualquier
             superposición co-SF destruye el paquete) y -inf si k != SF_i
             (SF ortogonales).
    Nivel 2  captura co-SF: gamma = gamma_cap si k = SF_i; SF ortogonales.
    Nivel 3  interferencia inter-SF: gamma = gamma_cap si k = SF_i y el umbral
             de Croce et al. 2018 (Tabla I, simulación, o Tabla II, SX1272) si
             k != SF_i. Los umbrales se leen de datos/croce2018_umbral_sir.csv.

Con varios interferentes del mismo SF, I_k es la suma en unidades lineales de
los que están activos a la vez, evaluada en el peor instante del paquete
(combinacion="suma"), o la potencia del más fuerte (combinacion="par"). Además
se informa la relación señal-interferencia-ruido de la memoria,

    SINR_i = p_i / (n + sum_{j != i} p_j)              [lineal]

con todos los interferentes del canal. La SINR es sólo una métrica: no decide
la recepción.

El módulo no decide sensibilidad ni SNR (criterios 1 y 2 de recepción, en
enlace.py): sólo el criterio 3. Ver docs/modulos/interferencia.md.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

NIVELES = (1, 2, 3)
TABLAS_CROCE = ("simulacion", "sx1272")
COMBINACIONES = ("suma", "par")

# Umbral de captura co-SF de referencia [dB] (decisión D-13 de la bitácora).
GAMMA_CAP_REFERENCIA_DB = 6.0

# Margen numérico de las comparaciones con umbral [dB]: evita que el redondeo
# de punto flotante decida un caso que está exactamente en el umbral.
TOLERANCIA_DB = 1e-9

RUTA_CROCE = Path(__file__).resolve().parents[1] / "datos" / "croce2018_umbral_sir.csv"

# Causas de pérdida que informa evaluar().
CAUSA_CO_SF = "co_sf"
CAUSA_INTER_SF = "inter_sf"


# --- Potencias --------------------------------------------------------------------


def dbm_a_mw(p_dbm: float) -> float:
    """Potencia en mW a partir de dBm."""
    return 10 ** (p_dbm / 10)


def mw_a_dbm(p_mw: float) -> float:
    """Potencia en dBm a partir de mW (-inf si es nula)."""
    return 10 * math.log10(p_mw) if p_mw > 0 else -math.inf


def suma_potencias_dbm(potencias_dbm: Iterable[float]) -> float:
    """Suma en unidades lineales de potencias dadas en dBm [dBm].

    Devuelve -inf si no hay ninguna. Con una sola potencia la devuelve sin
    pasar por unidades lineales, para no introducir redondeo.
    """
    potencias = list(potencias_dbm)
    if len(potencias) == 1:
        return potencias[0]
    return mw_a_dbm(math.fsum(dbm_a_mw(p) for p in potencias))


def sinr_db(pr_dbm: float, interferentes_dbm: Iterable[float], ruido_dbm: float | None = None) -> float:
    """SINR = p / (n + sum p_j) [dB], con las potencias en dBm.

    ruido_dbm=None omite el ruido (queda la SIR frente a la suma). Sin ruido
    ni interferentes devuelve +inf.
    """
    terminos = list(interferentes_dbm)
    if ruido_dbm is not None:
        terminos.append(ruido_dbm)
    return pr_dbm - suma_potencias_dbm(terminos)


# --- Umbrales de Croce et al. 2018 ------------------------------------------------


@lru_cache(maxsize=None)
def _leer_csv_croce(ruta: str) -> dict[str, dict[tuple[int, int], float]]:
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = csv.DictReader(linea for linea in f if linea.strip() and not linea.startswith("#"))
        tablas: dict[str, dict[tuple[int, int], float]] = {}
        for fila in filas:
            tabla = tablas.setdefault(fila["fuente"], {})
            sf_ref = int(fila["sf_ref"])
            for columna, valor in fila.items():
                if columna.startswith("sf_int_") and valor not in (None, ""):
                    tabla[(sf_ref, int(columna.removeprefix("sf_int_")))] = float(valor)
    return tablas


def cargar_umbrales_croce(tabla: str = "simulacion", ruta: str | Path | None = None) -> dict[tuple[int, int], float]:
    """Umbrales de SIR [dB] de Croce et al. 2018 como {(sf_ref, sf_int): umbral}.

    tabla="simulacion" es la Tabla I (SF6 a SF12) y tabla="sx1272" la Tabla II
    (medida, SF7 a SF12). El paquete de referencia se recibe si
    SIR = P_ref - P_int >= umbral. La diagonal es la captura co-SF.
    """
    if tabla not in TABLAS_CROCE:
        raise ValueError(f"Tabla desconocida: {tabla!r} (opciones: {TABLAS_CROCE})")
    return dict(_leer_csv_croce(str(ruta or RUTA_CROCE))[tabla])


# --- Entradas y parámetros --------------------------------------------------------


@dataclass(frozen=True)
class PaqueteEnAire:
    """Paquete tal como llega al receptor.

    canal identifica el canal de frecuencia (índice o cualquier valor
    comparable): sólo interfieren paquetes con el mismo canal. pr_dbm es la
    potencia recibida, que se supone constante durante el paquete.
    """

    t_inicio_s: float
    t_aire_s: float
    canal: Hashable
    sf: int
    pr_dbm: float

    @property
    def t_fin_s(self) -> float:
        return self.t_inicio_s + self.t_aire_s


@dataclass(frozen=True)
class ModeloInterferencia:
    """Opciones del modelo de interferencia.

    nivel: 1 (colisión destructiva), 2 (captura co-SF) o 3 (inter-SF).
    gamma_cap_db: umbral de captura co-SF [dB] de los niveles 2 y 3. None usa
        la diagonal de la tabla elegida (0 dB en la Tabla I, 1 dB en la II).
    tabla: "simulacion" (Tabla I de Croce et al.) o "sx1272" (Tabla II).
    combinacion: "suma" agrega los interferentes simultáneos de un mismo SF;
        "par" evalúa cada interferente por separado (decide el más fuerte).
    ruido_dbm: piso de ruido para la SINR informada; None la calcula sin ruido.
    """

    nivel: int = 3
    gamma_cap_db: float | None = GAMMA_CAP_REFERENCIA_DB
    tabla: str = "simulacion"
    combinacion: str = "suma"
    ruido_dbm: float | None = None

    def __post_init__(self) -> None:
        if self.nivel not in NIVELES:
            raise ValueError(f"Nivel de interferencia desconocido: {self.nivel!r} (opciones: {NIVELES})")
        if self.tabla not in TABLAS_CROCE:
            raise ValueError(f"Tabla desconocida: {self.tabla!r} (opciones: {TABLAS_CROCE})")
        if self.combinacion not in COMBINACIONES:
            raise ValueError(f"Combinación desconocida: {self.combinacion!r} (opciones: {COMBINACIONES})")

    def umbral_sir_db(self, sf_ref: int, sf_int: int) -> float:
        """Umbral gamma(sf_ref, sf_int) [dB] que debe superar la SIR del paquete de referencia.

        Devuelve +inf si la superposición siempre destruye el paquete y -inf si
        el interferente se ignora (SF supuestos ortogonales).
        """
        if sf_ref == sf_int:
            if self.nivel == 1:
                return math.inf
            if self.gamma_cap_db is not None:
                return self.gamma_cap_db
            return self._umbral_croce(sf_ref, sf_int)
        if self.nivel < 3:
            return -math.inf
        return self._umbral_croce(sf_ref, sf_int)

    def _umbral_croce(self, sf_ref: int, sf_int: int) -> float:
        try:
            return _leer_csv_croce(str(RUTA_CROCE))[self.tabla][(sf_ref, sf_int)]
        except KeyError:
            raise ValueError(
                f"La tabla '{self.tabla}' de Croce et al. no tiene umbral para SF{sf_ref} frente a SF{sf_int}"
            ) from None


@dataclass(frozen=True)
class ResultadoPaquete:
    """Resultado del criterio de interferencia para un paquete.

    recibido: True si el paquete sobrevive a la interferencia.
    causa: None si se recibe; si no, "co_sf" o "inter_sf".
    interferentes: índices (en la lista de entrada) de los paquetes que se
        superponen con éste en su canal, de cualquier SF.
    sir_db: SIR [dB] frente a los interferentes de cada SF, {SF: SIR}.
    sinr_db: SINR [dB] en el peor instante, con todos los interferentes del
        canal y el ruido del modelo (+inf si no hay ninguno de los dos). Es
        una métrica: no interviene en recibido.
    """

    recibido: bool
    causa: str | None
    interferentes: tuple[int, ...]
    sir_db: dict[int, float]
    sinr_db: float


# --- Evaluación -------------------------------------------------------------------


def _fin(paquete) -> float:
    return paquete.t_inicio_s + paquete.t_aire_s


def se_superponen(a, b) -> bool:
    """True si a y b comparten canal y sus intervalos se superponen.

    La superposición debe tener duración positiva: un paquete que empieza en
    el instante exacto en que termina otro no interfiere con él.
    """
    return a.canal == b.canal and a.t_inicio_s < _fin(b) and b.t_inicio_s < _fin(a)


def _superposiciones(paquetes: Sequence) -> list[list[int]]:
    """Para cada paquete, índices de los que se superponen con él en su canal."""
    vecinos: list[list[int]] = [[] for _ in paquetes]
    por_canal: dict[Hashable, list[int]] = {}
    for i, paquete in enumerate(paquetes):
        por_canal.setdefault(paquete.canal, []).append(i)
    for indices in por_canal.values():
        indices.sort(key=lambda i: paquetes[i].t_inicio_s)
        activos: list[int] = []
        for i in indices:
            t_i = paquetes[i].t_inicio_s
            # Barrido por instante de inicio: sólo siguen activos los que no terminaron.
            activos = [k for k in activos if _fin(paquetes[k]) > t_i]
            for k in activos:
                vecinos[i].append(k)
                vecinos[k].append(i)
            activos.append(i)
    for lista in vecinos:
        lista.sort()
    return vecinos


def _potencia_pico_dbm(paquete, interferentes: Sequence) -> float:
    """Mayor potencia agregada de los interferentes activos a la vez durante el paquete [dBm].

    La suma de los interferentes activos es constante por tramos y sólo crece
    cuando empieza alguno, así que alcanza con evaluarla en esos instantes.
    """
    pico = -math.inf
    for j in interferentes:
        instante = max(j.t_inicio_s, paquete.t_inicio_s)
        activos = [k.pr_dbm for k in interferentes if k.t_inicio_s <= instante < _fin(k)]
        pico = max(pico, suma_potencias_dbm(activos))
    return pico


def evaluar(paquetes: Sequence, modelo: ModeloInterferencia | None = None) -> list[ResultadoPaquete]:
    """Aplica el modelo de interferencia a una lista de paquetes.

    paquetes: objetos con los atributos t_inicio_s, t_aire_s, canal, sf y
        pr_dbm (por ejemplo PaqueteEnAire). No hace falta que estén ordenados.
    Devuelve un ResultadoPaquete por paquete, en el orden de entrada.
    """
    modelo = modelo or ModeloInterferencia()
    for paquete in paquetes:
        if not paquete.t_aire_s > 0:
            raise ValueError(f"El tiempo en aire debe ser positivo: {paquete.t_aire_s}")
        if not math.isfinite(paquete.pr_dbm):
            raise ValueError(f"La potencia recibida debe ser finita: {paquete.pr_dbm}")

    resultados = []
    for paquete, indices in zip(paquetes, _superposiciones(paquetes)):
        interferentes = [paquetes[j] for j in indices]

        sir_por_sf: dict[int, float] = {}
        causa = None
        for sf in sorted({j.sf for j in interferentes}):
            grupo = [j for j in interferentes if j.sf == sf]
            if modelo.combinacion == "suma":
                potencia = _potencia_pico_dbm(paquete, grupo)
            else:
                potencia = max(j.pr_dbm for j in grupo)
            sir = paquete.pr_dbm - potencia
            sir_por_sf[sf] = sir
            if sir < modelo.umbral_sir_db(paquete.sf, sf) - TOLERANCIA_DB:
                if sf == paquete.sf:
                    causa = CAUSA_CO_SF
                elif causa is None:
                    causa = CAUSA_INTER_SF

        terminos = [_potencia_pico_dbm(paquete, interferentes)] if interferentes else []
        sinr = sinr_db(paquete.pr_dbm, terminos, modelo.ruido_dbm)

        resultados.append(
            ResultadoPaquete(
                recibido=causa is None,
                causa=causa,
                interferentes=tuple(indices),
                sir_db=sir_por_sf,
                sinr_db=sinr,
            )
        )
    return resultados

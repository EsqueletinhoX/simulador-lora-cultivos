"""Recepción incremental de una campaña de paquetes (memoria, "Link budget y recepción"; RM-06).

Conecta los módulos del simulador, sin agregarles lógica propia:

    trafico        instante, nodo y canal de cada transmisión
    paquetes       payload de capa física L(K) (config.ParametrosPaquete)
    lora_phy       tiempo en aire de cada paquete
    trayectorias   cinemática del enlace de cada nodo con la gateway
    enlace         potencia recibida y sensibilidad
    interferencia  colisión, captura co-SF e interferencia inter-SF

Un paquete se recibe si cumple los cinco criterios de la memoria:

    1-2  sensibilidad y SNR: P_r + X_sigma >= S_rx (equivalentes con ruido térmico);
    3    interferencia: módulo interferencia, con todos los paquetes que llegan a
         la gateway, estén o no por encima de la sensibilidad;
    4    ventana válida: elevación >= elevacion_min_deg al inicio y al final del
         paquete, con la gateway presente;
    5    Doppler: corrimiento y deriva de la AN1200.80 (trayectorias.evaluar_doppler).

Supuestos de conexión:

- Con la política "periodica", los nodos transmiten con el tráfico periódico
  del módulo trafico, sin saber si la gateway está a la vista (tráfico no
  confirmado). Con la política "ventana", cada nodo conoce su ventana de
  visibilidad (plan de vuelo o efemérides) y transmite sólo dentro de ella
  (trafico.generar_en_ventana); la ventana y el instante de máxima elevación
  se calculan sobre una grilla de PASOS_VENTANA instantes de la misión. No se
  modela cómo se acumulan las muestras entre misiones.
- Con una trayectoria que tiene principio y fin (el vuelo en grilla), la
  gateway sólo está presente entre 0 y su duración.
- La cinemática se evalúa por nodo: la trayectoria de la gateway se traslada a
  la posición de cada nodo (trayectoria_vista_desde).
- La potencia recibida es la del instante medio del paquete y se supone
  constante durante el paquete, como pide el módulo de interferencia. El
  Doppler se evalúa al inicio del paquete, como en trayectorias.evaluar_doppler.
- El shadowing X_sigma y el desvanecimiento rápido (propagacion.desvanecimiento_db,
  "ninguno" por defecto) son independientes por paquete y afectan tanto al
  criterio de sensibilidad como a la potencia con la que el paquete interfiere.
- rssi_dbm y snr_db son los valores que la gateway reportaría para cada
  paquete (módulo medicion, sección [medicion]): se calculan para todos los
  paquetes, pero la gateway sólo informa los recibidos (metricas.reporte_gateway).
- Un paquete llega a la gateway (e interfiere) si en su instante medio la
  elevación es no negativa; por debajo del horizonte no hay línea de vista.
- El tiempo en aire de cada paquete no puede superar la permanencia máxima del
  escenario (SUP-03): si la supera, simular() se niega a correr.
- Cuando un paquete falla más de un criterio, la pérdida se atribuye en este
  orden: ventana, sensibilidad, Doppler, interferencia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import enlace, geometria, interferencia, lora_phy, medicion, propagacion, trafico, trayectorias
from .config import Escenario
from .interferencia import CAUSA_CO_SF, CAUSA_INTER_SF, PaqueteEnAire
from .trayectorias import Cinematica, TrayectoriaCircular, TrayectoriaGrilla, TrayectoriaRecta

CAUSA_VENTANA = "ventana"
CAUSA_SENSIBILIDAD = "sensibilidad"
CAUSA_DOPPLER = "doppler"

# Causas de pérdida, en el orden en que se atribuyen.
CAUSAS = (CAUSA_VENTANA, CAUSA_SENSIBILIDAD, CAUSA_DOPPLER, CAUSA_CO_SF, CAUSA_INTER_SF)


@dataclass(frozen=True)
class Campania:
    """Paquetes de una corrida y resultado de cada criterio de recepción.

    Los arreglos tienen un elemento por paquete, ordenados por instante de
    inicio, salvo x_nodo_m, y_nodo_m y sf_nodo, que tienen uno por nodo.
    La geometría y la potencia corresponden al instante medio del paquete; el
    Doppler, al inicio. pr_dbm y margen_db incluyen el shadowing y el
    desvanecimiento. rssi_dbm y snr_db son los que reportaría la gateway
    (módulo medicion); sinr_db, en cambio, incluye la interferencia.
    """

    duracion_s: float
    n_nodos: int
    n_canales: int
    payload_bytes: int
    x_nodo_m: np.ndarray
    y_nodo_m: np.ndarray
    sf_nodo: np.ndarray
    t_s: np.ndarray
    nodo: np.ndarray
    canal: np.ndarray
    sf: np.ndarray
    t_aire_s: np.ndarray
    d_h_m: np.ndarray
    slant_range_m: np.ndarray
    elevacion_deg: np.ndarray
    pr_dbm: np.ndarray
    margen_db: np.ndarray
    rssi_dbm: np.ndarray
    snr_db: np.ndarray
    f_doppler_hz: np.ndarray
    tasa_doppler_hz_s: np.ndarray
    sinr_db: np.ndarray
    llega: np.ndarray
    en_ventana: np.ndarray
    cumple_sensibilidad: np.ndarray
    cumple_doppler: np.ndarray
    cumple_interferencia: np.ndarray
    recibido: np.ndarray
    causa: np.ndarray

    def __len__(self) -> int:
        return len(self.t_s)


def trayectoria_vista_desde(trayectoria, x_m: float, y_m: float):
    """Trayectoria de la gateway referida a un nodo ubicado en (x_m, y_m).

    Las trayectorias suponen el nodo en el origen; para un nodo en otra posición
    se traslada la trayectoria. En tierra plana x e y son coordenadas
    cartesianas. En la trayectoria circular x es el arco medido a lo largo de la
    traza de la gateway (retrasa el instante de máxima elevación) e y el arco
    transversal (se suma al desplazamiento lateral beta).
    """
    if isinstance(trayectoria, TrayectoriaRecta):
        return replace(trayectoria, x0_m=trayectoria.x0_m - x_m, y0_m=trayectoria.y0_m - y_m)
    if isinstance(trayectoria, TrayectoriaGrilla):
        return replace(trayectoria, centro_x_m=trayectoria.centro_x_m - x_m, centro_y_m=trayectoria.centro_y_m - y_m)
    if isinstance(trayectoria, TrayectoriaCircular):
        v_traza_m_s = geometria.RADIO_TIERRA_M * trayectoria.velocidad_angular_rad_s
        return replace(
            trayectoria,
            t0_s=trayectoria.t0_s + x_m / v_traza_m_s,
            beta_deg=trayectoria.beta_deg + math.degrees(y_m / geometria.RADIO_TIERRA_M),
        )
    raise TypeError(f"Trayectoria no soportada: {type(trayectoria).__name__}")


def fin_trayectoria_s(trayectoria) -> float:
    """Instante en que la gateway deja de estar disponible (inf si la trayectoria no termina)."""
    return float(getattr(trayectoria, "duracion_s", math.inf))


# Instantes de la grilla con que se buscan la ventana y la máxima elevación de cada nodo (política "ventana").
PASOS_VENTANA = 4001
# Resolución máxima de esa grilla [s].
PASO_VENTANA_MAX_S = 1.0


def ventana_de_nodo(tray_j, duracion_s: float, elevacion_min_deg: float) -> tuple[list[tuple[float, float]], float | None]:
    """Ventanas de visibilidad de un nodo durante la misión y su instante de máxima elevación.

    tray_j es la trayectoria vista desde el nodo (trayectoria_vista_desde). Si
    el nodo no ve la gateway con la elevación mínima, devuelve ([], None).
    """
    fin = min(duracion_s, fin_trayectoria_s(tray_j))
    puntos = max(PASOS_VENTANA, int(math.ceil(fin / PASO_VENTANA_MAX_S)) + 1)
    t = np.linspace(0.0, fin, puntos)
    cin = tray_j.evaluar(t)
    ventanas = trayectorias.ventanas_visibilidad(cin, elevacion_min_deg)
    if not ventanas:
        return [], None
    return [(v.t_inicio_s, v.t_fin_s) for v in ventanas], float(t[int(np.argmax(cin.elevacion_deg))])


def _tramo(cinematica: Cinematica, inicio: int, fin: int) -> Cinematica:
    return Cinematica(**{campo: getattr(cinematica, campo)[inicio:fin] for campo in Cinematica.__dataclass_fields__})


def simular(
    escenario: Escenario,
    rng: np.random.Generator,
    n_nodos: int | None = None,
    sfs_nodos=None,
) -> Campania:
    """Genera el tráfico del escenario durante simulacion.duracion_s y decide la recepción de cada paquete.

    n_nodos reemplaza la cantidad de nodos de la sección [trafico] (barrido de carga).
    sfs_nodos es la lista de SF que se reparte cíclicamente entre los nodos (el
    nodo j usa sfs_nodos[j % len]); por defecto todos usan el SF del escenario.
    """
    esc = escenario
    parametros = esc.trafico if n_nodos is None else replace(esc.trafico, n_nodos=n_nodos)
    n = parametros.n_nodos
    sf_nodo = np.resize(np.asarray([esc.lora.sf] if sfs_nodos is None else sfs_nodos, dtype=int), n)

    payload = esc.paquete.bytes_totales
    cfg_por_sf = {int(sf): esc.con_sf(int(sf)) for sf in np.unique(sf_nodo)}
    t_aire_por_sf = {sf: lora_phy.tiempo_en_aire(cfg, payload) for sf, cfg in cfg_por_sf.items()}
    for sf, t_aire in t_aire_por_sf.items():
        if t_aire > esc.barrido.dwell_max_s:
            raise ValueError(
                f"SF{sf} con {payload} B tiene un tiempo en aire de {t_aire * 1e3:.1f} ms, mayor que la "
                f"permanencia máxima de {esc.barrido.dwell_max_s * 1e3:.0f} ms (SUP-03)"
            )

    # Orden fijo de los sorteos, para que la semilla determine la corrida: posiciones, tráfico, shadowing,
    # desvanecimiento (que no consume números si es "ninguno").
    x_nodo, y_nodo = esc.nodos.posiciones(n, rng)
    tray = esc.trayectoria_gateway()
    if parametros.politica == "periodica":
        tx = trafico.generar_transmisiones(parametros, esc.simulacion.duracion_s, rng)
    else:
        ventanas, t_max = [], []
        for j in range(n):
            tray_j = trayectoria_vista_desde(tray, float(x_nodo[j]), float(y_nodo[j]))
            v, t_c = ventana_de_nodo(tray_j, esc.simulacion.duracion_s, esc.recepcion.elevacion_min_deg)
            ventanas.append(v)
            t_max.append(t_c)
        t_aire_nodo = [t_aire_por_sf[int(s)] for s in sf_nodo]
        tx = trafico.generar_en_ventana(parametros, ventanas, t_max, t_aire_nodo, rng)
    n_paquetes = len(tx)
    sigma = esc.propagacion.sigma_shadowing_db
    sombra = rng.normal(0.0, sigma, size=n_paquetes) if sigma > 0 else np.zeros(n_paquetes)
    prop = esc.propagacion
    sombra = sombra + propagacion.desvanecimiento_db(prop.desvanecimiento, prop.factor_k_db, n_paquetes, rng)

    sf = sf_nodo[tx.nodo]
    t_aire = np.array([t_aire_por_sf[int(s)] for s in sf_nodo])[tx.nodo]
    d_h, rango, elevacion, pr, margen, f_doppler, tasa_doppler = (np.empty(n_paquetes) for _ in range(7))
    llega, en_ventana, cumple_doppler = (np.zeros(n_paquetes, dtype=bool) for _ in range(3))

    t_fin_tray = fin_trayectoria_s(tray)
    # Una trayectoria con fin (vuelo) también tiene principio: antes de t = 0 la gateway no está.
    t_ini_tray = 0.0 if math.isfinite(t_fin_tray) else -math.inf
    rec = esc.recepcion
    orden = np.argsort(tx.nodo, kind="stable")
    cortes = np.searchsorted(tx.nodo[orden], np.arange(n + 1))
    for j in range(n):
        idx = orden[cortes[j] : cortes[j + 1]]
        m = idx.size
        if m == 0:
            continue
        cfg, t_aire_j = cfg_por_sf[int(sf_nodo[j])], t_aire_por_sf[int(sf_nodo[j])]
        tray_j = trayectoria_vista_desde(tray, float(x_nodo[j]), float(y_nodo[j]))
        t_inicio = tx.t_s[idx]
        # Inicio, instante medio y final de cada paquete, en una sola evaluación de la trayectoria.
        instantes = np.concatenate([t_inicio, t_inicio + t_aire_j / 2, t_inicio + t_aire_j])
        cin = tray_j.evaluar(np.clip(instantes, t_ini_tray, t_fin_tray))
        inicio, medio, final = _tramo(cin, 0, m), _tramo(cin, m, 2 * m), _tramo(cin, 2 * m, 3 * m)

        balance = enlace.evaluar_enlace_cinematica(medio, cfg, esc.radio, esc.propagacion, tray_j.h_nodo_m)
        doppler = trayectorias.evaluar_doppler(
            inicio, cfg, esc.radio.f_hz, payload, rec.ppm_tx, rec.ppm_rx, rec.criterio_deriva
        )
        d_h[idx], rango[idx], elevacion[idx] = medio.d_h_m, medio.slant_range_m, medio.elevacion_deg
        pr[idx] = balance["pr_dbm"] + sombra[idx]
        margen[idx] = pr[idx] - balance["sensibilidad_dbm"]
        f_doppler[idx], tasa_doppler[idx] = doppler.f_doppler_hz, doppler.tasa_doppler_hz_s
        cumple_doppler[idx] = doppler.cumple

        gateway_presente = (t_inicio >= t_ini_tray) & (t_inicio + t_aire_j <= t_fin_tray)
        llega[idx] = gateway_presente & (medio.elevacion_deg >= 0)
        en_ventana[idx] = (
            llega[idx]
            & (inicio.elevacion_deg >= rec.elevacion_min_deg)
            & (final.elevacion_deg >= rec.elevacion_min_deg)
        )

    # Criterio 3: sólo interfieren los paquetes que llegan a la gateway.
    modelo = esc.interferencia
    if modelo.ruido_dbm is None:
        modelo = replace(modelo, ruido_dbm=lora_phy.piso_ruido_dbm(esc.lora.bw_hz, esc.radio.nf_db))
    indices = np.flatnonzero(llega)
    en_aire = [
        PaqueteEnAire(float(tx.t_s[i]), float(t_aire[i]), int(tx.canal[i]), int(sf[i]), float(pr[i])) for i in indices
    ]
    cumple_interferencia = np.ones(n_paquetes, dtype=bool)
    causa_interferencia = np.full(n_paquetes, "", dtype="U16")
    sinr = np.full(n_paquetes, np.nan)
    for i, resultado in zip(indices, interferencia.evaluar(en_aire, modelo)):
        cumple_interferencia[i] = resultado.recibido
        causa_interferencia[i] = resultado.causa or ""
        sinr[i] = resultado.sinr_db

    cumple_sensibilidad = margen >= 0
    # Último sorteo de la corrida: el error de estimación de la SNR, si lo hay.
    reporte = medicion.evaluar(pr, esc.lora.bw_hz, esc.radio.nf_db, esc.medicion, rng)
    recibido = en_ventana & cumple_sensibilidad & cumple_doppler & cumple_interferencia
    causa = np.select(
        [~en_ventana, ~cumple_sensibilidad, ~cumple_doppler, ~cumple_interferencia],
        [CAUSA_VENTANA, CAUSA_SENSIBILIDAD, CAUSA_DOPPLER, causa_interferencia],
        default="",
    )
    return Campania(
        duracion_s=esc.simulacion.duracion_s,
        n_nodos=n,
        n_canales=parametros.n_canales,
        payload_bytes=payload,
        x_nodo_m=x_nodo,
        y_nodo_m=y_nodo,
        sf_nodo=sf_nodo,
        t_s=tx.t_s,
        nodo=tx.nodo,
        canal=tx.canal,
        sf=sf,
        t_aire_s=t_aire,
        d_h_m=d_h,
        slant_range_m=rango,
        elevacion_deg=elevacion,
        pr_dbm=pr,
        margen_db=margen,
        rssi_dbm=reporte["rssi_dbm"],
        snr_db=reporte["snr_db"],
        f_doppler_hz=f_doppler,
        tasa_doppler_hz_s=tasa_doppler,
        sinr_db=sinr,
        llega=llega,
        en_ventana=en_ventana,
        cumple_sensibilidad=cumple_sensibilidad,
        cumple_doppler=cumple_doppler,
        cumple_interferencia=cumple_interferencia,
        recibido=recibido,
        causa=causa,
    )

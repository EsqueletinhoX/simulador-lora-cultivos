"""Trayectorias de la gateway móvil: dron, globo y satélite en órbita circular.

Cada trayectoria se evalúa en un conjunto de instantes y devuelve la cinemática
del enlace vista desde el nodo (memoria, "Geometría" y "Dinámica y Doppler"):
distancia horizontal, slant range, elevación, velocidad radial y aceleración
radial. Sobre esa cinemática se calculan las ventanas de visibilidad y los
criterios de inmunidad al Doppler de la AN1200.80 implementados en lora_phy.

Convenciones:
- El nodo está fijo en el origen; la gateway se mueve.
- La velocidad radial es positiva en acercamiento, v_r = -dR/dt, igual que en
  geometria.doppler_hz. La aceleración radial es a_r = dv_r/dt, de modo que la
  tasa de Doppler es doppler_hz(a_r, f).
- Los resultados son siempre arreglos 1-D, aunque se evalúe un solo instante.

Modelos:
- TrayectoriaRecta y TrayectoriaGrilla usan tierra plana (escenario B y, a
  elevaciones altas, C).
- TrayectoriaCircular usa Tierra esférica sin rotación: órbita circular del
  escenario D o, con la velocidad impuesta, una plataforma a altura constante
  (globo) cuando la curvatura terrestre no es despreciable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import geometria, lora_phy
from .lora_phy import ConfiguracionLoRa

# Criterios de deriva de la AN1200.80: por paquete (SX127x, SX1301) o por símbolo (LR11xx, SX1302).
CRITERIOS_DERIVA = ("paquete", "simbolo")


@dataclass(frozen=True)
class Cinematica:
    """Cinemática del enlace nodo-gateway en los instantes t_s (arreglos de igual longitud).

    d_h_m es la distancia horizontal sobre tierra plana o el arco sobre la
    superficie en Tierra esférica.
    """

    t_s: np.ndarray
    d_h_m: np.ndarray
    h_gw_m: np.ndarray
    slant_range_m: np.ndarray
    elevacion_deg: np.ndarray
    v_radial_m_s: np.ndarray
    a_radial_m_s2: np.ndarray


@dataclass(frozen=True)
class Ventana:
    """Intervalo de tiempo [t_inicio_s, t_fin_s]."""

    t_inicio_s: float
    t_fin_s: float

    @property
    def duracion_s(self) -> float:
        return self.t_fin_s - self.t_inicio_s


def _instantes(t_s) -> np.ndarray:
    return np.atleast_1d(np.asarray(t_s, dtype=float))


def _cinematica_plana(t, x, y, h_gw, h_nodo, vx, vy, vz) -> Cinematica:
    """Cinemática sobre tierra plana para la posición (x, y, h_gw) y la velocidad (vx, vy, vz)."""
    if np.any(h_gw <= h_nodo):
        raise ValueError("La gateway debe permanecer por encima del nodo")
    d_h = np.hypot(x, y)
    r = geometria.slant_range(d_h, h_gw, h_nodo)
    v_r = -(x * vx + y * vy + (h_gw - h_nodo) * vz) / r
    # Con velocidad constante, d2R/dt2 = (|v|^2 - (dR/dt)^2) / R.
    a_r = -(vx**2 + vy**2 + vz**2 - v_r**2) / r
    return Cinematica(
        t_s=t,
        d_h_m=d_h,
        h_gw_m=h_gw,
        slant_range_m=r,
        elevacion_deg=geometria.angulo_elevacion_deg(d_h, h_gw, h_nodo),
        v_radial_m_s=v_r,
        a_radial_m_s2=a_r,
    )


@dataclass(frozen=True)
class TrayectoriaRecta:
    """Movimiento rectilíneo uniforme sobre tierra plana (dron o globo).

    La gateway avanza en +x: x(t) = x0_m + v_m_s t, con distancia horizontal
    mínima y0_m al nodo. La altura es h_gw_m + v_vertical_m_s t, lo que permite
    representar el ascenso o el descenso lineal de un globo.
    """

    h_gw_m: float
    v_m_s: float
    x0_m: float = 0.0
    y0_m: float = 0.0
    v_vertical_m_s: float = 0.0
    h_nodo_m: float = 1.0

    def __post_init__(self) -> None:
        if self.v_m_s < 0:
            raise ValueError("La velocidad debe ser no negativa (el sentido lo fija x0_m)")
        if self.h_gw_m <= self.h_nodo_m:
            raise ValueError("La gateway debe estar por encima del nodo")

    def evaluar(self, t_s) -> Cinematica:
        t = _instantes(t_s)
        return _cinematica_plana(
            t,
            x=self.x0_m + self.v_m_s * t,
            y=self.y0_m,
            h_gw=self.h_gw_m + self.v_vertical_m_s * t,
            h_nodo=self.h_nodo_m,
            vx=self.v_m_s,
            vy=0.0,
            vz=self.v_vertical_m_s,
        )


@dataclass(frozen=True)
class TrayectoriaGrilla:
    """Barrido en grilla (zigzag) de un dron a altura y velocidad constantes, tierra plana.

    Las pasadas son paralelas al eje x, de longitud largo_m, y están separadas
    separacion_m en y. Se distribuyen en forma simétrica respecto del centro y
    cubren a lo sumo ancho_m. El recorrido empieza en t = 0 en el extremo de
    menor x de la pasada de menor y, y termina en t = duracion_s.

    Los giros son instantáneos: la velocidad radial es discontinua en los
    vértices y la aceleración radial sólo describe los tramos rectos.
    """

    h_gw_m: float
    v_m_s: float
    largo_m: float
    ancho_m: float
    separacion_m: float
    centro_x_m: float = 0.0
    centro_y_m: float = 0.0
    h_nodo_m: float = 1.0

    def __post_init__(self) -> None:
        if self.v_m_s <= 0:
            raise ValueError("La velocidad debe ser positiva")
        if self.h_gw_m <= self.h_nodo_m:
            raise ValueError("La gateway debe estar por encima del nodo")
        if self.largo_m <= 0 or self.separacion_m <= 0 or self.ancho_m < 0:
            raise ValueError("Largo y separación deben ser positivos y el ancho no negativo")

    @property
    def n_pasadas(self) -> int:
        return int(math.floor(self.ancho_m / self.separacion_m + 1e-9)) + 1

    def waypoints(self) -> np.ndarray:
        """Vértices del recorrido, arreglo (2 n_pasadas, 2) con columnas x, y [m]."""
        x_min = self.centro_x_m - self.largo_m / 2
        x_max = self.centro_x_m + self.largo_m / 2
        y_inicial = self.centro_y_m - (self.n_pasadas - 1) * self.separacion_m / 2
        puntos = []
        for i in range(self.n_pasadas):
            y = y_inicial + i * self.separacion_m
            extremos = (x_min, x_max) if i % 2 == 0 else (x_max, x_min)
            puntos += [(extremos[0], y), (extremos[1], y)]
        return np.array(puntos)

    @property
    def longitud_m(self) -> float:
        return self.n_pasadas * self.largo_m + (self.n_pasadas - 1) * self.separacion_m

    @property
    def duracion_s(self) -> float:
        return self.longitud_m / self.v_m_s

    def evaluar(self, t_s) -> Cinematica:
        t = _instantes(t_s)
        tolerancia_s = 1e-9 * max(self.duracion_s, 1.0)
        if np.any(t < -tolerancia_s) or np.any(t > self.duracion_s + tolerancia_s):
            raise ValueError(f"Instantes fuera del recorrido (0 a {self.duracion_s:g} s)")
        puntos = self.waypoints()
        tramos = np.diff(puntos, axis=0)
        longitudes = np.hypot(tramos[:, 0], tramos[:, 1])
        direcciones = tramos / longitudes[:, None]
        inicio_tramo = np.concatenate(([0.0], np.cumsum(longitudes)[:-1]))
        s = np.clip(self.v_m_s * t, 0.0, self.longitud_m)
        i = np.clip(np.searchsorted(inicio_tramo, s, side="right") - 1, 0, len(longitudes) - 1)
        posicion = puntos[i] + direcciones[i] * (s - inicio_tramo[i])[:, None]
        velocidad = self.v_m_s * direcciones[i]
        return _cinematica_plana(
            t,
            x=posicion[:, 0],
            y=posicion[:, 1],
            h_gw=np.full_like(t, self.h_gw_m),
            h_nodo=self.h_nodo_m,
            vx=velocidad[:, 0],
            vy=velocidad[:, 1],
            vz=0.0,
        )


@dataclass(frozen=True)
class TrayectoriaCircular:
    """Trayectoria circular alrededor de la Tierra esférica sin rotación.

    La gateway recorre un círculo máximo de radio R_T + h_gw_m. El ángulo central
    theta entre el nodo y el punto subsatelital cumple
    cos(theta) = cos(beta) cos(omega (t - t0)), con beta el desplazamiento lateral
    angular del pasaje y t0 el instante de máxima elevación.

    Con v_m_s = None la velocidad es la orbital, sqrt(mu / r) (satélite del
    escenario D). Con un valor de v_m_s se representa una plataforma que deriva
    a altura constante (globo), para la que beta = y0 / R_T.

    Al no modelarse la rotación terrestre, el pasaje se repite en cada vuelta:
    sólo tiene sentido físico el pasaje centrado en t0.
    """

    h_gw_m: float
    beta_deg: float = 0.0
    t0_s: float = 0.0
    v_m_s: float | None = None
    h_nodo_m: float = 0.0

    def __post_init__(self) -> None:
        if self.h_gw_m <= self.h_nodo_m:
            raise ValueError("La gateway debe estar por encima del nodo")
        if not -90 < self.beta_deg < 90:
            raise ValueError("El desplazamiento lateral debe estar entre -90 y 90 grados")
        if self.v_m_s is not None and self.v_m_s <= 0:
            raise ValueError("La velocidad debe ser positiva")

    @property
    def radio_m(self) -> float:
        return geometria.RADIO_TIERRA_M + self.h_gw_m

    @property
    def velocidad_m_s(self) -> float:
        if self.v_m_s is not None:
            return self.v_m_s
        return math.sqrt(geometria.MU_TIERRA / self.radio_m)

    @property
    def velocidad_angular_rad_s(self) -> float:
        return self.velocidad_m_s / self.radio_m

    @property
    def periodo_s(self) -> float:
        return 2 * math.pi / self.velocidad_angular_rad_s

    def evaluar(self, t_s) -> Cinematica:
        t = _instantes(t_s)
        r = self.radio_m
        r_n = geometria.RADIO_TIERRA_M + self.h_nodo_m
        w = self.velocidad_angular_rad_s
        beta = math.radians(self.beta_deg)
        fase = w * (t - self.t0_s)
        cos_theta = math.cos(beta) * np.cos(fase)
        sin_theta = np.hypot(np.sin(fase), math.sin(beta) * np.cos(fase))
        theta = np.arctan2(sin_theta, cos_theta)
        # R^2 = r^2 + r_n^2 - 2 r r_n cos(theta), escrito sin cancelación cerca del cenit.
        rango = np.sqrt((r - r_n) ** 2 + 4 * r * r_n * np.sin(theta / 2) ** 2)
        elevacion = np.degrees(np.arctan2(r * cos_theta - r_n, r * sin_theta))
        dr_dt = r * r_n * w * math.cos(beta) * np.sin(fase) / rango
        d2r_dt2 = (r * r_n * w**2 * cos_theta - dr_dt**2) / rango
        return Cinematica(
            t_s=t,
            d_h_m=geometria.RADIO_TIERRA_M * theta,
            h_gw_m=np.full_like(t, self.h_gw_m),
            slant_range_m=rango,
            elevacion_deg=elevacion,
            v_radial_m_s=-dr_dt,
            a_radial_m_s2=-d2r_dt2,
        )

    def ventana_analitica(self, elevacion_min_deg: float) -> Ventana | None:
        """Ventana con elevación >= elevacion_min_deg del pasaje centrado en t0, o None si no la alcanza."""
        eps = math.radians(elevacion_min_deg)
        r_n = geometria.RADIO_TIERRA_M + self.h_nodo_m
        theta_max = math.acos(r_n / self.radio_m * math.cos(eps)) - eps
        cos_fase = math.cos(theta_max) / math.cos(math.radians(self.beta_deg))
        if cos_fase > 1:
            return None
        semi_duracion = math.acos(cos_fase) / self.velocidad_angular_rad_s
        return Ventana(self.t0_s - semi_duracion, self.t0_s + semi_duracion)


def ajustar_pasaje_circular(t_s, slant_range_m, elevacion_deg, h_nodo_m: float = 0.0,
                            escala_rango_m: float = 5e3, escala_elevacion_deg: float = 0.5,
                            iteraciones_max: int = 200) -> TrayectoriaCircular:
    """TrayectoriaCircular que mejor reproduce la distancia y la elevación medidas en un pasaje.

    Sirve para llevar al modelo un pasaje real (por ejemplo, uno registrado por una estación de
    TinyGS) sin sus efemérides. La altura inicial sale de cada punto, (R_T + h)^2 =
    r_n^2 + d^2 + 2 r_n d sen(e); la altura, el desplazamiento lateral y el instante de máxima
    elevación se ajustan por mínimos cuadrados (Levenberg-Marquardt), con los residuos de distancia y
    de elevación divididos por escala_rango_m y escala_elevacion_deg. beta y -beta dan la misma
    distancia, elevación y Doppler: se devuelve beta >= 0. Hacen falta al menos tres puntos.
    """
    t = _instantes(t_s)
    d = np.asarray(slant_range_m, dtype=float)
    e = np.asarray(elevacion_deg, dtype=float)
    if not len(t) == len(d) == len(e):
        raise ValueError("Los instantes, las distancias y las elevaciones deben tener la misma longitud")
    if len(t) < 3:
        raise ValueError("Hacen falta al menos tres puntos del pasaje")
    r_n = geometria.RADIO_TIERRA_M + h_nodo_m
    h0 = float(np.median(np.sqrt(r_n**2 + d**2 + 2 * r_n * d * np.sin(np.radians(e))))) - geometria.RADIO_TIERRA_M

    def residuos(p) -> np.ndarray:
        tray = TrayectoriaCircular(h_gw_m=p[0], beta_deg=float(np.clip(p[1], -89.0, 89.0)), t0_s=p[2], h_nodo_m=h_nodo_m)
        c = tray.evaluar(t)
        return np.concatenate([(c.slant_range_m - d) / escala_rango_m, (c.elevacion_deg - e) / escala_elevacion_deg])

    pasos = np.array([100.0, 1e-3, 0.05])

    def levenberg_marquardt(p):
        r = residuos(p)
        costo, lam = float(r @ r), 1e-3
        for _ in range(iteraciones_max):
            jac = np.column_stack([(residuos(p + dp) - residuos(p - dp)) / (2 * dp.sum()) for dp in np.diag(pasos)])
            jtj, g = jac.T @ jac, jac.T @ r
            mejora = False
            while lam < 1e12:
                delta = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-12), -g)
                q = p + delta
                q[0] = max(q[0], h_nodo_m + 1e3)  # deja lugar a la derivada numérica
                rq = residuos(q)
                cq = float(rq @ rq)
                if cq < costo:
                    mejora = costo - cq > 1e-12 * max(costo, 1.0)
                    p, r, costo, lam = q, rq, cq, lam / 3
                    break
                lam *= 3
            if not mejora:
                break
        return p, costo

    t_max = float(t[np.argmax(e)])
    inicios = [np.array([h0, b, t0]) for b in (2.0, 10.0, 25.0, 45.0) for t0 in (t_max, t_max - 300.0, t_max + 300.0)]
    p, _ = min((levenberg_marquardt(p0) for p0 in inicios), key=lambda x: x[1])
    return TrayectoriaCircular(h_gw_m=float(p[0]), beta_deg=abs(float(np.clip(p[1], -89.0, 89.0))), t0_s=float(p[2]),
                               h_nodo_m=h_nodo_m)


def intervalos_sobre_umbral(t_s, valor, umbral: float) -> list[Ventana]:
    """Intervalos en los que valor(t) >= umbral, con los cruces interpolados linealmente.

    t_s debe ser estrictamente creciente. Un intervalo que llega al borde de la
    grilla de tiempo queda truncado en ese borde.
    """
    t = np.asarray(t_s, dtype=float)
    exceso = np.asarray(valor, dtype=float) - umbral
    if t.ndim != 1 or t.shape != exceso.shape or t.size < 2:
        raise ValueError("t_s y valor deben ser arreglos 1-D de igual longitud, con al menos dos muestras")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t_s debe ser estrictamente creciente")
    dentro = exceso >= 0
    k = np.flatnonzero(dentro[1:] != dentro[:-1])
    bordes = list(t[k] - exceso[k] * (t[k + 1] - t[k]) / (exceso[k + 1] - exceso[k]))
    if dentro[0]:
        bordes.insert(0, t[0])
    if dentro[-1]:
        bordes.append(t[-1])
    return [Ventana(float(a), float(b)) for a, b in zip(bordes[::2], bordes[1::2])]


def ventanas_visibilidad(cinematica: Cinematica, elevacion_min_deg: float) -> list[Ventana]:
    """Ventanas en las que la elevación de la gateway es >= elevacion_min_deg."""
    return intervalos_sobre_umbral(cinematica.t_s, cinematica.elevacion_deg, elevacion_min_deg)


@dataclass(frozen=True)
class EvaluacionDoppler:
    """Doppler de una trayectoria frente a los dos criterios de la AN1200.80 (sec. 2)."""

    f_doppler_hz: np.ndarray
    tasa_doppler_hz_s: np.ndarray
    presupuesto_doppler_hz: float
    cumple_corrimiento: np.ndarray
    deriva_hz: np.ndarray
    deriva_maxima_hz: float
    cumple_deriva: np.ndarray

    @property
    def cumple(self) -> np.ndarray:
        return self.cumple_corrimiento & self.cumple_deriva


def evaluar_doppler(
    cinematica: Cinematica,
    cfg: ConfiguracionLoRa,
    f_hz: float,
    n_bytes: int,
    ppm_tx: float,
    ppm_rx: float,
    criterio_deriva: str,
) -> EvaluacionDoppler:
    """Aplica en cada instante los criterios de corrimiento y de deriva de la AN1200.80.

    Corrimiento: |f_D| no debe superar BW/4 menos el error de los cristales
    (ppm_tx + ppm_rx). Deriva: |tasa de Doppler| por el tiempo en aire
    (criterio_deriva = "paquete": SX127x, SX1301) o por la duración de símbolo
    ("simbolo": LR11xx, SX1302) no debe superar la tolerancia de cada generación.
    La deriva se evalúa con la tasa instantánea al inicio del paquete.
    """
    if criterio_deriva == "paquete":
        duracion = lora_phy.tiempo_en_aire(cfg, n_bytes)
        deriva_maxima = lora_phy.deriva_maxima_paquete_hz(cfg)
    elif criterio_deriva == "simbolo":
        duracion = lora_phy.duracion_simbolo(cfg)
        deriva_maxima = lora_phy.deriva_maxima_simbolo_hz(cfg)
    else:
        raise ValueError(f"Criterio de deriva desconocido: {criterio_deriva!r} (opciones: {CRITERIOS_DERIVA})")
    f_d = geometria.doppler_hz(cinematica.v_radial_m_s, f_hz)
    tasa = geometria.doppler_hz(cinematica.a_radial_m_s2, f_hz)
    presupuesto = lora_phy.presupuesto_doppler_hz(cfg.bw_hz, f_hz, ppm_tx, ppm_rx)
    deriva = np.abs(tasa) * duracion
    return EvaluacionDoppler(
        f_doppler_hz=f_d,
        tasa_doppler_hz_s=tasa,
        presupuesto_doppler_hz=presupuesto,
        cumple_corrimiento=np.abs(f_d) <= presupuesto,
        deriva_hz=deriva,
        deriva_maxima_hz=deriva_maxima,
        cumple_deriva=deriva <= deriva_maxima,
    )

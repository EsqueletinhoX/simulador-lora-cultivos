"""Análisis de las mediciones de la campaña de validación (memoria, capítulo 8; RV-01 a RV-03).

Entradas (formato en mediciones/README.md):

- El CSV de radio que exporta el monitor del servidor ChirpStack del INTA
  (``network_<devEui>_<desde>_<hasta>.csv``): una fila por uplink recibido, con
  ``time_utc`` (ISO 8601), ``dev_eui``, ``f_cnt``, ``spreading_factor``,
  ``frequency_hz``, ``best_rssi_dbm`` y ``best_snr_db``, entre otras. El
  registrador propio (scripts/registrador_gateway.py) escribe las mismas
  columnas a partir de lo que reenvía la gateway (protocolo UDP de Semtech),
  sin servidor de red.
- La planilla de campo (``planilla_puntos.csv``): una fila por posición del
  nodo, con el intervalo de medición en hora local, el SF, la potencia, la
  posición y las alturas.
- Opcional: el registro serie del nodo con las líneas ``[ENSAYO]`` del
  firmware de ensayo (tiempo en aire).

Cálculos:

- Cada uplink se asigna a la posición cuyo intervalo lo contiene (y cuyo SF y
  dispositivo coinciden, si la planilla los indica). Si la planilla trae el
  primer y el último contador de tramas que mostró el nodo, se asigna por
  contador, que no depende del reloj. Los uplinks repetidos con el mismo
  contador (retransmisiones) se cuentan una vez.
- PDR = recibidos / esperados. Sin contadores en la planilla, esperados =
  último contador - primero + 1 dentro del intervalo, por tramos: si el nodo
  se vuelve a unir a la red, el contador vuelve a empezar y se abre otro tramo.
  Las pérdidas antes del primer paquete recibido o después del último no se
  ven, por eso el protocolo anota los contadores.
- Intervalo de confianza del 95 % del PDR con el método binomial exacto
  (Clopper-Pearson), como pide el capítulo 8.
- Potencia de la señal: la RSSI que informa la gateway incluye el ruido. Con
  RSSI = 10 log10(S + N) y SNR = S/N, la señal es
  S = RSSI + SNR - 10 log10(1 + 10^(SNR/10)) [dB], que coincide con la RSSI
  cuando la SNR es alta y la corrige cerca de la sensibilidad.
- Ajuste log-distancia sobre las posiciones: PL(d) = A + 10 n log10(d), con
  PL = P_t + G_t + G_r - S. La pendiente da n y la dispersión de los
  residuos entre posiciones, sigma. A incluye L_misc, L_veg y los
  corrimientos de potencia y de RSSI, que no pueden separarse sin
  instrumental (capítulo 8, "Efecto de la falta de calibración absoluta").
"""

from __future__ import annotations

import base64
import csv
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

RADIO_TIERRA_MEDIO_M = 6_371_008.8
# Al asignar por contador, sólo se miran los uplinks a menos de este tiempo del intervalo
# anotado: evita confundir contadores iguales de otra sesión (después de una nueva unión).
TOLERANCIA_CONTADOR = timedelta(minutes=15)
# Un uplink con un contador ya recibido dentro de este tiempo es una retransmisión
# (RadioLib repite los confirmados sin respuesta a los pocos segundos).
VENTANA_REPETIDO = timedelta(seconds=60)


# --- Lectura -----------------------------------------------------------------------


@dataclass(frozen=True)
class Uplink:
    t: datetime
    dev_eui: str
    f_cnt: int
    sf: int
    frecuencia_hz: float
    rssi_dbm: float
    snr_db: float


@dataclass(frozen=True)
class Posicion:
    """Una fila de la planilla de campo: una posición del nodo durante un intervalo.

    punto agrupa las posiciones que están a la misma distancia nominal (o que
    repiten una misma configuración); posicion las distingue dentro del punto.
    """

    punto: str
    posicion: str
    ensayo: str
    inicio: datetime
    fin: datetime
    sf: int | None = None
    potencia_dbm: float | None = None
    dev_eui: str | None = None
    fcnt_inicio: int | None = None
    fcnt_fin: int | None = None
    distancia_m: float | None = None
    lat: float | None = None
    lon: float | None = None
    altura_nodo_m: float | None = None
    inclinacion_deg: float | None = None
    temperatura_c: float | None = None
    notas: str = ""

    @property
    def nombre(self) -> str:
        return f"{self.punto}{self.posicion}"


def _float(texto) -> float | None:
    texto = (texto or "").strip().replace(",", ".")
    return float(texto) if texto else None


def _int(texto) -> int | None:
    texto = (texto or "").strip()
    return int(texto) if texto else None


def hora_utc(texto: str) -> datetime:
    """'2026-12-08T13:45:12.123Z' -> datetime con zona UTC."""
    return datetime.fromisoformat(texto.strip().replace("Z", "+00:00")).astimezone(timezone.utc)


def leer_red(rutas) -> list[Uplink]:
    """Uplinks de uno o varios CSV de radio del monitor, ordenados por hora."""
    if isinstance(rutas, (str, Path)):
        rutas = [rutas]
    uplinks = []
    for ruta in rutas:
        with open(ruta, newline="", encoding="utf-8-sig") as f:
            for fila in csv.DictReader(f):
                if not (fila.get("best_rssi_dbm") or "").strip():
                    continue
                if (fila.get("crc_ok") or "1").strip() in ("0", "false"):
                    continue  # tramas con error de CRC que reenvió la gateway
                uplinks.append(
                    Uplink(
                        t=hora_utc(fila["time_utc"]),
                        # Sin servidor de red (ABP, registrador propio) el nodo se identifica por su DevAddr.
                        dev_eui=(fila.get("dev_eui") or fila.get("dev_addr") or "").strip().lower(),
                        f_cnt=int(fila["f_cnt"]),
                        sf=int(fila["spreading_factor"]),
                        frecuencia_hz=_float(fila.get("frequency_hz")) or math.nan,
                        rssi_dbm=float(fila["best_rssi_dbm"]),
                        # Con señal muy débil la gateway a veces informa el RSSI sin la SNR: el
                        # paquete cuenta para el PDR, pero no para la señal ni la SNR medias.
                        snr_db=_float(fila.get("best_snr_db")) if _float(fila.get("best_snr_db")) is not None else math.nan,
                    )
                )
    return sorted(uplinks, key=lambda u: u.t)


# --- Registro directo de la gateway (protocolo UDP de Semtech) ----------------------

# Columnas del CSV de radio del monitor del INTA, más las que agrega el registrador propio.
COLUMNAS_RED = (
    "time_utc", "dev_eui", "device_name", "dev_addr", "f_cnt", "f_port", "dr", "adr", "confirmed",
    "frequency_hz", "spreading_factor", "bandwidth_hz", "code_rate", "gateway_count", "best_gateway_id",
    "best_rssi_dbm", "best_snr_db", "crc_ok", "phy_bytes", "fopts_bytes", "rssis_dbm", "foff_hz", "tmst",
)
_DATR = re.compile(r"SF(\d+)BW(\d+)")


def campos_trama(phy: bytes) -> dict | None:
    """DevAddr, contador, FPort y tamaños de una trama LoRaWAN de datos de subida (LoRaWAN 1.0.x).

    PHYPayload = MHDR(1) | DevAddr(4) | FCtrl(1) | FCnt(2) | FOpts(0..15) | [FPort(1) | FRMPayload] | MIC(4).
    Devuelve None si no es un uplink de datos (por ejemplo, un join request).
    """
    if len(phy) < 12:
        return None
    tipo = phy[0] >> 5
    if tipo not in (2, 4):  # 2: unconfirmed data up; 4: confirmed data up
        return None
    fctrl = phy[5]
    fopts = fctrl & 0x0F
    resto = len(phy) - 8 - fopts - 4  # FPort + FRMPayload
    return {
        "dev_addr": phy[1:5][::-1].hex(),
        "f_cnt": int.from_bytes(phy[6:8], "little"),
        "adr": bool(fctrl & 0x80),
        "confirmed": tipo == 4,
        "fopts_bytes": fopts,
        "f_port": phy[8 + fopts] if resto > 0 else None,
        "app_bytes": max(resto - 1, 0),
    }


def fila_desde_rxpk(rxpk: dict, recibido: datetime, gateway_id: str) -> dict | None:
    """Fila del CSV de radio para un paquete 'rxpk' del packet forwarder de Semtech.

    La hora es la de la computadora que recibe (recibido, con zona): la del
    paquete ('time') sólo existe si la gateway tiene GPS o NTP. Devuelve None si
    no es LoRa o no es un uplink de datos.
    """
    if rxpk.get("modu") != "LORA":
        return None
    datr = _DATR.fullmatch(str(rxpk.get("datr", "")))
    if datr is None:
        return None
    phy = base64.b64decode(rxpk.get("data", ""))
    trama = campos_trama(phy)
    if trama is None:
        return None
    sf, bw_khz = int(datr.group(1)), int(datr.group(2))
    return {
        "time_utc": recibido.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{recibido.microsecond // 1000:03d}Z",
        "dev_eui": "",
        "device_name": "",
        "dev_addr": trama["dev_addr"],
        "f_cnt": trama["f_cnt"],
        "f_port": "" if trama["f_port"] is None else trama["f_port"],
        "dr": 12 - sf if bw_khz == 125 else "",
        "adr": str(trama["adr"]).lower(),
        "confirmed": str(trama["confirmed"]).lower(),
        "frequency_hz": int(round(float(rxpk["freq"]) * 1e6)),
        "spreading_factor": sf,
        "bandwidth_hz": bw_khz * 1000,
        "code_rate": rxpk.get("codr", ""),
        "gateway_count": 1,
        "best_gateway_id": gateway_id,
        # RSSI del canal (señal más ruido), la misma que guarda ChirpStack; los concentradores
        # SX1302 informan además la de la señal sola ('rssis') y el corrimiento de frecuencia ('foff').
        "best_rssi_dbm": rxpk.get("rssi"),
        "best_snr_db": rxpk.get("lsnr"),
        "crc_ok": int(rxpk.get("stat", 1) == 1),
        "phy_bytes": len(phy),
        "fopts_bytes": trama["fopts_bytes"],
        "rssis_dbm": rxpk.get("rssis", ""),
        "foff_hz": rxpk.get("foff", ""),
        "tmst": rxpk.get("tmst", ""),
    }


def leer_planilla(ruta, desfase_utc_h: float = -3.0) -> list[Posicion]:
    """Posiciones de la planilla de campo; las horas están en hora local (UTC-3 en Argentina).

    Las filas sin punto o cuyo punto empieza con '#' se ignoran (comentarios).
    """
    zona = timezone(timedelta(hours=desfase_utc_h))
    posiciones = []
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        for fila in csv.DictReader(f):
            punto = (fila.get("punto") or "").strip()
            if not punto or punto.startswith("#"):
                continue
            fecha = fila["fecha"].strip()

            def hora(clave: str) -> datetime:
                local = datetime.fromisoformat(f"{fecha}T{fila[clave].strip()}").replace(tzinfo=zona)
                return local.astimezone(timezone.utc)

            inicio, fin = hora("hora_inicio"), hora("hora_fin")
            if fin <= inicio:
                raise ValueError(f"{punto}: la hora de fin no es posterior a la de inicio")
            posiciones.append(
                Posicion(
                    punto=punto,
                    posicion=(fila.get("posicion") or "").strip(),
                    ensayo=(fila.get("ensayo") or "").strip().upper(),
                    inicio=inicio,
                    fin=fin,
                    sf=_int(fila.get("sf")),
                    potencia_dbm=_float(fila.get("potencia_dbm")),
                    dev_eui=(fila.get("dev_eui") or "").strip().lower() or None,
                    fcnt_inicio=_int(fila.get("fcnt_inicio")),
                    fcnt_fin=_int(fila.get("fcnt_fin")),
                    distancia_m=_float(fila.get("distancia_m")),
                    lat=_float(fila.get("lat")),
                    lon=_float(fila.get("lon")),
                    altura_nodo_m=_float(fila.get("altura_nodo_m")),
                    inclinacion_deg=_float(fila.get("inclinacion_deg")),
                    temperatura_c=_float(fila.get("temperatura_c")),
                    notas=(fila.get("notas") or "").strip(),
                )
            )
    return posiciones


_CLAVE_VALOR = re.compile(r"(\w+)=(-?[\d.]+)")


def leer_registro_nodo(ruta) -> list[dict[str, float]]:
    """Líneas '[ENSAYO] clave=valor ...' del registro serie del nodo, como diccionarios numéricos.

    El firmware de ensayo imprime una por uplink (docs/campania_mediciones.md), por
    ejemplo '[ENSAYO] fcnt=12 sf=7 pot=14 app_bytes=9 toa_ms=56 estado=0'. El resto del
    registro (y cualquier prefijo de hora que agregue el monitor serie) se ignora.
    """
    registros = []
    with open(ruta, encoding="utf-8", errors="replace") as f:
        for linea in f:
            if "[ENSAYO]" not in linea:
                continue
            valores = {k: float(v) for k, v in _CLAVE_VALOR.findall(linea.split("[ENSAYO]", 1)[1])}
            if valores:
                registros.append(valores)
    return registros


# --- Estadística -------------------------------------------------------------------


def distancia_haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia sobre la superficie terrestre entre dos puntos [m]."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * RADIO_TIERRA_MEDIO_M * math.asin(math.sqrt(a))


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) con X ~ Bin(n, p), sumando en escala logarítmica (sirve para n grandes)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    return min(
        1.0,
        sum(math.exp(base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q) for i in range(k + 1)),
    )


def intervalo_clopper_pearson(k: int, n: int, nivel: float = 0.95) -> tuple[float, float]:
    """Intervalo binomial exacto para k éxitos en n ensayos."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Hace falta 0 <= k <= n y n > 0")
    alfa = 1 - nivel

    def raiz(j: int, objetivo: float) -> float:
        # P(X <= j | p) decrece con p: bisección del p en que vale objetivo.
        bajo, alto = 0.0, 1.0
        for _ in range(60):
            medio = (bajo + alto) / 2
            if _binomial_cdf(j, n, medio) > objetivo:
                bajo = medio
            else:
                alto = medio
        return (bajo + alto) / 2

    # Cota inferior: P(X >= k | p) = alfa/2, o sea P(X <= k - 1 | p) = 1 - alfa/2.
    # Cota superior: P(X <= k | p) = alfa/2.
    inferior = 0.0 if k == 0 else raiz(k - 1, 1 - alfa / 2)
    superior = 1.0 if k == n else raiz(k, alfa / 2)
    return inferior, superior


def potencia_senal_dbm(rssi_dbm, snr_db):
    """Potencia de la señal sin el ruido: RSSI + SNR - 10 log10(1 + 10^(SNR/10))."""
    rssi, snr = np.asarray(rssi_dbm, dtype=float), np.asarray(snr_db, dtype=float)
    return rssi + snr - 10 * np.log10(1 + 10 ** (snr / 10))


def ruido_dbm(rssi_dbm, snr_db):
    """Potencia de ruido en el ancho de banda del canal: RSSI - 10 log10(1 + 10^(SNR/10)).

    Sólo tiene sentido con SNR baja (cerca o por debajo de 0 dB): con SNR alta la
    RSSI es casi toda señal y la resta amplifica el error de la medición.
    """
    rssi, snr = np.asarray(rssi_dbm, dtype=float), np.asarray(snr_db, dtype=float)
    return rssi - 10 * np.log10(1 + 10 ** (snr / 10))


def media_potencia_db(valores_db) -> float:
    """Promedio en potencia (no en dB): el que corresponde a la potencia media local."""
    return float(10 * np.log10(np.mean(10 ** (np.asarray(valores_db, dtype=float) / 10))))


# --- Resultados por posición -------------------------------------------------------


@dataclass
class ResultadoPosicion:
    posicion: Posicion
    distancia_m: float | None
    recibidos: int
    esperados: int
    tramos: int
    pdr: float
    pdr_ic: tuple[float, float]
    rssi_media_dbm: float
    rssi_desvio_db: float
    senal_media_dbm: float
    snr_media_db: float
    snr_desvio_db: float
    canales: int
    periodo_medio_s: float
    ruido_dbm: float = math.nan


SNR_MAX_RUIDO_DB = 0.0  # paquetes con los que se estima el piso de ruido


def _tramos(uplinks: list[Uplink]) -> list[dict[int, Uplink]]:
    """Agrupa uplinks ordenados por hora en tramos de contador creciente, sin repetidos.

    Un contador ya visto poco antes (VENTANA_REPETIDO) es una retransmisión y se
    descarta; un contador menor que el mayor del tramo, en cambio, indica que el
    nodo se volvió a unir a la red y abre otro tramo.
    """
    tramos: list[dict[int, Uplink]] = []
    for u in uplinks:
        actual = tramos[-1] if tramos else None
        if actual is not None and u.f_cnt in actual and u.t - actual[u.f_cnt].t <= VENTANA_REPETIDO:
            continue
        if actual is None or u.f_cnt < max(actual):
            tramos.append({})
        tramos[-1][u.f_cnt] = u
    return tramos


def _distancia(pos: Posicion, gateway_lat, gateway_lon) -> float | None:
    if pos.distancia_m is not None:
        return pos.distancia_m
    if None not in (pos.lat, pos.lon, gateway_lat, gateway_lon):
        return distancia_haversine_m(gateway_lat, gateway_lon, pos.lat, pos.lon)
    return None


def resultados_por_posicion(
    uplinks: list[Uplink], posiciones: list[Posicion], gateway_lat: float | None = None, gateway_lon: float | None = None
) -> list[ResultadoPosicion]:
    """PDR, RSSI, SNR y distancia de cada posición de la planilla."""
    resultados = []
    for pos in posiciones:

        def coincide(u: Uplink) -> bool:
            return (pos.sf is None or u.sf == pos.sf) and (pos.dev_eui is None or u.dev_eui == pos.dev_eui)

        if pos.fcnt_inicio is not None and pos.fcnt_fin is not None:
            # Por contador: lo que transmitió el nodo, aunque el reloj del registro esté corrido.
            # Si el nodo se volvió a unir a la red, los mismos contadores aparecen en dos sesiones
            # (tramos): se usa sólo la de la posición, la que tiene más paquetes del rango dentro
            # del intervalo de la planilla (y, si el reloj está corrido, más paquetes del rango).
            def en_rango(u: Uplink) -> bool:
                return pos.fcnt_inicio <= u.f_cnt <= pos.fcnt_fin

            sesiones = _tramos(
                [
                    u
                    for u in uplinks
                    if coincide(u) and pos.inicio - TOLERANCIA_CONTADOR <= u.t <= pos.fin + TOLERANCIA_CONTADOR
                ]
            )

            def puntaje(sesion: dict[int, Uplink]) -> tuple[int, int]:
                adentro = sum(1 for u in sesion.values() if en_rango(u) and pos.inicio <= u.t <= pos.fin)
                return adentro, sum(1 for u in sesion.values() if en_rango(u))

            sesion = max(sesiones, key=puntaje) if sesiones else {}
            unicos = {k: u for k, u in sesion.items() if en_rango(u)}
            tramos = [unicos] if unicos else []
            esperados = pos.fcnt_fin - pos.fcnt_inicio + 1
        else:
            tramos = _tramos([u for u in uplinks if coincide(u) and pos.inicio <= u.t <= pos.fin])
            esperados = sum(max(t) - min(t) + 1 for t in tramos)
        recibidos_lista = [u for t in tramos for u in t.values()]
        recibidos = len(recibidos_lista)
        distancia = _distancia(pos, gateway_lat, gateway_lon)
        if esperados <= 0:
            resultados.append(
                ResultadoPosicion(pos, distancia, 0, 0, 0, math.nan, (math.nan, math.nan), *([math.nan] * 5), 0, math.nan)
            )
            continue
        rssi_todos = np.array([u.rssi_dbm for u in recibidos_lista])
        snr_todos = np.array([u.snr_db for u in recibidos_lista])
        # Señal, SNR y RSSI salen de los paquetes con SNR informada (la potencia de señal la necesita).
        con_snr = np.isfinite(snr_todos)
        rssi, snr = rssi_todos[con_snr], snr_todos[con_snr]
        hay, varios = len(snr) > 0, len(snr) > 1
        # Período medio: tiempo entre el primer y el último contador de cada tramo, dividido por los contadores entre ellos.
        periodos = [(t[max(t)].t - t[min(t)].t).total_seconds() / (max(t) - min(t)) for t in tramos if max(t) > min(t)]
        resultados.append(
            ResultadoPosicion(
                posicion=pos,
                distancia_m=distancia,
                recibidos=recibidos,
                esperados=esperados,
                tramos=len(tramos),
                pdr=recibidos / esperados,
                pdr_ic=intervalo_clopper_pearson(recibidos, esperados),
                rssi_media_dbm=float(np.mean(rssi)) if hay else math.nan,
                rssi_desvio_db=float(np.std(rssi, ddof=1)) if varios else math.nan,
                # Promedio en potencia: atenúa el desvanecimiento rápido (capítulo 8, EC-01).
                senal_media_dbm=media_potencia_db(potencia_senal_dbm(rssi, snr)) if hay else math.nan,
                snr_media_db=float(np.mean(snr)) if hay else math.nan,
                snr_desvio_db=float(np.std(snr, ddof=1)) if varios else math.nan,
                canales=len({u.frecuencia_hz for u in recibidos_lista}),
                periodo_medio_s=float(np.mean(periodos)) if periodos else math.nan,
                ruido_dbm=media_potencia_db(ruido_dbm(rssi[snr <= SNR_MAX_RUIDO_DB], snr[snr <= SNR_MAX_RUIDO_DB]))
                if (snr <= SNR_MAX_RUIDO_DB).any()
                else math.nan,
            )
        )
    return resultados


@dataclass
class ResultadoPunto:
    """Posiciones de un mismo punto combinadas: PDR conjunto y dispersión de la señal entre posiciones."""

    punto: str
    ensayo: str
    distancia_m: float | None
    posiciones: int
    recibidos: int
    esperados: int
    pdr: float
    pdr_ic: tuple[float, float]
    senal_media_dbm: float
    senal_desvio_entre_posiciones_db: float


def combinar_por_punto(resultados: list[ResultadoPosicion]) -> list[ResultadoPunto]:
    """Agrupa por (ensayo, punto) en el orden en que aparecen en la planilla."""
    grupos: dict[tuple[str, str], list[ResultadoPosicion]] = {}
    for r in resultados:
        grupos.setdefault((r.posicion.ensayo, r.posicion.punto), []).append(r)
    puntos = []
    for (ensayo, punto), rs in grupos.items():
        recibidos = sum(r.recibidos for r in rs)
        esperados = sum(r.esperados for r in rs)
        distancias = [r.distancia_m for r in rs if r.distancia_m is not None]
        senales = [r.senal_media_dbm for r in rs if not math.isnan(r.senal_media_dbm)]
        puntos.append(
            ResultadoPunto(
                punto=punto,
                ensayo=ensayo,
                distancia_m=float(np.mean(distancias)) if distancias else None,
                posiciones=len(rs),
                recibidos=recibidos,
                esperados=esperados,
                pdr=recibidos / esperados if esperados else math.nan,
                pdr_ic=intervalo_clopper_pearson(recibidos, esperados) if esperados else (math.nan, math.nan),
                senal_media_dbm=media_potencia_db(senales) if senales else math.nan,
                senal_desvio_entre_posiciones_db=float(np.std(senales, ddof=1)) if len(senales) > 1 else math.nan,
            )
        )
    return puntos


# --- Recorridos con GPS --------------------------------------------------------------


@dataclass(frozen=True)
class TrazaGPS:
    """Recorrido grabado con GPS (GPX): posición en función de la hora, interpolada linealmente."""

    t_s: np.ndarray  # segundos desde la época Unix (UTC), crecientes
    lat: np.ndarray
    lon: np.ndarray

    @property
    def inicio(self) -> datetime:
        return datetime.fromtimestamp(float(self.t_s[0]), timezone.utc)

    @property
    def fin(self) -> datetime:
        return datetime.fromtimestamp(float(self.t_s[-1]), timezone.utc)

    def posicion(self, instante: datetime) -> tuple[float, float] | None:
        """(lat, lon) en ese instante, o None fuera del recorrido grabado."""
        s = instante.timestamp()
        if not self.t_s[0] <= s <= self.t_s[-1]:
            return None
        return float(np.interp(s, self.t_s, self.lat)), float(np.interp(s, self.t_s, self.lon))


def leer_gpx(ruta) -> TrazaGPS:
    """Puntos de traza (trkpt) con hora de un GPX 1.0 o 1.1 (Strava, Open GPX Tracker), ordenados por hora."""
    import xml.etree.ElementTree as ET

    def nombre(elem) -> str:
        return elem.tag.rsplit("}", 1)[-1]

    puntos = []
    for elem in ET.parse(ruta).getroot().iter():
        if nombre(elem) != "trkpt":
            continue
        hora = next((h.text for h in elem if nombre(h) == "time" and h.text), None)
        if hora is None:
            continue
        puntos.append((hora_utc(hora).timestamp(), float(elem.get("lat")), float(elem.get("lon"))))
    if len(puntos) < 2:
        raise ValueError(f"{ruta}: el GPX no tiene al menos dos puntos con hora")
    puntos.sort()
    t, lat, lon = (np.array(c) for c in zip(*puntos))
    return TrazaGPS(t, lat, lon)


def contadores_esperados(uplinks: list[Uplink], minimo: int = 3) -> list[tuple[int, datetime, Uplink | None]]:
    """Todos los contadores de cada sesión entre el primero y el último recibido, con su hora.

    Para cada tramo (sesión) con al menos ``minimo`` contadores, ajusta la hora en función del
    contador por cuadrados mínimos (el firmware transmite con período fijo) y devuelve
    (contador, hora, uplink): la hora real si el paquete llegó, la del ajuste si se perdió
    (uplink None). Sirve para ubicar en el recorrido también los paquetes perdidos. Las
    pérdidas antes del primer contador recibido o después del último no se ven.
    """
    salida = []
    for tramo in _tramos(sorted(uplinks, key=lambda u: u.t)):
        if len(tramo) < minimo:
            continue
        k = np.array(sorted(tramo))
        t0 = tramo[int(k[0])].t
        # Segundos desde el primer paquete: con la hora Unix entera el ajuste pierde resolución.
        s = np.array([(tramo[c].t - t0).total_seconds() for c in k])
        pendiente, ordenada = np.polyfit(k - k[0], s, 1)
        for c in range(int(k[0]), int(k[-1]) + 1):
            u = tramo.get(c)
            t = u.t if u is not None else t0 + timedelta(seconds=float(pendiente * (c - k[0]) + ordenada))
            salida.append((c, t, u))
    return salida


def perdidas_por_sesion(paquetes, primera_desde_recibido: bool = True) -> list[dict]:
    """Recibidos, esperados y paquetes perdidos de cada sesión LoRaWAN de un nodo instalado.

    ``paquetes`` es una secuencia de (DevAddr, FCnt) en orden de llegada. Cada DevAddr nueva es una
    sesión (un join) y su contador de tramas empieza en 0, así que los contadores que faltan desde 0
    hasta el último recibido son paquetes perdidos. En la primera sesión, si ``primera_desde_recibido``,
    se cuenta desde el primer contador recibido, porque no se sabe desde cuándo el nodo estaba en su
    lugar. Los repetidos se cuentan una vez. Las pérdidas después del último contador recibido de cada
    sesión no se ven. Devuelve, por sesión, los contadores perdidos y el largo de cada racha de
    pérdidas consecutivas.
    """
    sesiones: list[tuple[str, list[int]]] = []
    for dev_addr, f_cnt in paquetes:
        if not sesiones or sesiones[-1][0] != dev_addr:
            sesiones.append((dev_addr, []))
        sesiones[-1][1].append(int(f_cnt))
    salida = []
    for i, (dev_addr, contadores) in enumerate(sesiones):
        recibidos = sorted(set(contadores))
        inicio = recibidos[0] if (i == 0 and primera_desde_recibido) else 0
        presentes = set(recibidos)
        perdidos = [k for k in range(inicio, recibidos[-1] + 1) if k not in presentes]
        rachas: list[int] = []
        for j, k in enumerate(perdidos):
            if j and k == perdidos[j - 1] + 1:
                rachas[-1] += 1
            else:
                rachas.append(1)
        salida.append({
            "dev_addr": dev_addr, "primero": inicio, "ultimo": recibidos[-1], "recibidos": len(recibidos),
            "esperados": recibidos[-1] - inicio + 1, "perdidos": perdidos, "rachas": rachas,
        })
    return salida


# --- Ajuste log-distancia y comparación con el modelo ------------------------------


@dataclass(frozen=True)
class AjusteLogDistancia:
    """PL(d) = A + 10 n log10(d / 1 m) ajustado por mínimos cuadrados sobre las posiciones."""

    a_db: float
    n: float
    sigma_db: float
    puntos: int

    def perdida_db(self, d_m):
        return self.a_db + 10 * self.n * np.log10(np.asarray(d_m, dtype=float))


def ajustar_log_distancia(distancias_m, perdidas_db) -> AjusteLogDistancia:
    """Regresión de la pérdida contra 10 log10(d); sigma es el desvío de los residuos (n - 2 grados de libertad)."""
    d = np.asarray(distancias_m, dtype=float)
    pl = np.asarray(perdidas_db, dtype=float)
    if d.size < 3:
        raise ValueError("Hacen falta al menos tres posiciones para ajustar n y sigma")
    x = 10 * np.log10(d)
    n, a = np.polyfit(x, pl, 1)
    residuos = pl - (a + n * x)
    return AjusteLogDistancia(a_db=float(a), n=float(n), sigma_db=float(np.sqrt(np.sum(residuos**2) / (d.size - 2))), puntos=int(d.size))


@dataclass(frozen=True)
class AjusteCensurado:
    """PL(d) = PL(d0) + L_0 + 10 n log10(min(d, d_q) / d0) + 10 n_extra log10(max(d, d_q) / d_q).

    PL(d0) es el espacio libre a d0, como en el modelo; n es el exponente hasta el quiebre d_q y
    n_extra el exponente desde ahí (por ejemplo, donde se pierde la vista): no se suma a n, porque el
    primer término deja de crecer en d_q. L_0 es una
    pérdida fija que no depende de la distancia (una ventana o un árbol junto a la gateway): vale 0
    salvo que se ajuste. Sin quiebre, n_extra = 0. n puede fijarse en lugar de ajustarse.
    """

    n: float
    n_extra: float
    perdida_fija_db: float
    sigma_db: float
    pl_d0_db: float
    d0_m: float
    d_quiebre_m: float | None
    puntos: int
    recibidos: int
    iteraciones: int

    def perdida_db(self, d_m):
        d = np.asarray(d_m, dtype=float)
        x1, x2 = _regresores_quiebre(d, self.d0_m, self.d_quiebre_m)
        return self.pl_d0_db + self.perdida_fija_db + self.n * x1 + self.n_extra * x2

    def log_verosimilitud(self, distancias_m, perdidas_db, recibido, perdida_max_db) -> float:
        """Log-verosimilitud censurada de un conjunto de paquetes (para comparar ajustes)."""
        rec = np.asarray(recibido, dtype=bool)
        mu = self.perdida_db(distancias_m)
        z_rec = (np.asarray(perdidas_db, dtype=float)[rec] - mu[rec]) / self.sigma_db
        z_perd = (np.asarray(perdida_max_db, dtype=float)[~rec] - mu[~rec]) / self.sigma_db
        cola = np.array([0.5 * math.erfc(z / math.sqrt(2.0)) for z in z_perd])
        return float(np.sum(-0.5 * z_rec**2 - math.log(self.sigma_db * math.sqrt(2 * math.pi)))
                     + np.sum(np.log(np.maximum(cola, 1e-300))))


def _regresores_quiebre(d, d0_m, d_quiebre_m):
    if d_quiebre_m is None:
        return 10 * np.log10(d / d0_m), np.zeros_like(d)
    return 10 * np.log10(np.minimum(d, d_quiebre_m) / d0_m), 10 * np.log10(np.maximum(d, d_quiebre_m) / d_quiebre_m)


def ajustar_log_distancia_censurado(distancias_m, perdidas_db, recibido, perdida_max_db, pl_d0_db, d0_m=1.0,
                                    d_quiebre_m=None, n_fijo=None, perdida_fija_libre=False,
                                    iteraciones_max=2000, tolerancia=1e-7) -> AjusteCensurado:
    """Ajuste log-distancia que también usa los paquetes perdidos (regresión censurada, Tobit).

    Un paquete recibido aporta su pérdida medida; uno perdido sólo dice que su pérdida superó la
    máxima que admite el enlace (perdida_max_db = PIRE + G_r - L_misc - S_rx de su SF). Ajustar sólo
    con los recibidos subestima la pérdida cerca del borde, donde llegan únicamente los paquetes con
    desvanecimiento a favor. Máxima verosimilitud con pérdida ~ N(PL(d), sigma^2) por el algoritmo
    EM: cada perdido se reemplaza por la esperanza condicional E[PL | PL > perdida_max] (y su
    segundo momento) y se vuelve a ajustar por cuadrados mínimos, hasta converger.

    Con n_fijo, el exponente no se ajusta. Con perdida_fija_libre se ajusta también L_0; en un
    tramo corto de distancias L_0 y n casi no se pueden separar, así que conviene fijar uno de los dos.
    """
    d = np.asarray(distancias_m, dtype=float)
    rec = np.asarray(recibido, dtype=bool)
    x1, x2 = _regresores_quiebre(d, d0_m, d_quiebre_m)
    desplazamiento = pl_d0_db + (n_fijo * x1 if n_fijo is not None else 0.0)
    y = np.where(rec, np.asarray(perdidas_db, dtype=float), np.nan) - desplazamiento
    a = np.asarray(perdida_max_db, dtype=float) - desplazamiento
    if rec.sum() < 3:
        raise ValueError("Hacen falta al menos tres paquetes recibidos")
    columnas, nombres = [], []
    if n_fijo is None:
        columnas.append(x1); nombres.append("n")
    if d_quiebre_m is not None:
        columnas.append(x2); nombres.append("n_extra")
    if perdida_fija_libre:
        columnas.append(np.ones_like(d)); nombres.append("l0")
    if not columnas:
        raise ValueError("No queda ningún parámetro para ajustar")
    x = np.column_stack(columnas)
    beta = np.linalg.lstsq(x[rec], y[rec], rcond=None)[0]
    sigma = float(np.std(y[rec] - x[rec] @ beta)) or 1.0
    raiz2 = math.sqrt(2.0)
    phi = np.vectorize(lambda z: math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi), otypes=[float])
    cola = np.vectorize(lambda z: 0.5 * math.erfc(z / raiz2), otypes=[float])
    k = 0
    for k in range(1, iteraciones_max + 1):
        mu = x @ beta
        alfa = (a[~rec] - mu[~rec]) / sigma
        q = cola(alfa)
        # Cociente de Mills; para alfa muy grande la cola se anula y tiende a alfa.
        lam = np.where(q > 1e-300, phi(alfa) / np.maximum(q, 1e-300), alfa)
        ey = y.copy()
        ey[~rec] = mu[~rec] + sigma * lam
        ey2 = y**2
        ey2[~rec] = mu[~rec] ** 2 + sigma**2 + sigma * (a[~rec] + mu[~rec]) * lam
        beta_nuevo = np.linalg.lstsq(x, ey, rcond=None)[0]
        mu_nuevo = x @ beta_nuevo
        sigma_nuevo = float(np.sqrt(np.mean(ey2 - 2 * mu_nuevo * ey + mu_nuevo**2)))
        cambio = float(np.max(np.abs(beta_nuevo - beta))) + abs(sigma_nuevo - sigma)
        beta, sigma = beta_nuevo, sigma_nuevo
        if cambio < tolerancia:
            break
    valores = dict(zip(nombres, (float(b) for b in beta)))
    return AjusteCensurado(n=valores.get("n", float(n_fijo) if n_fijo is not None else 0.0), n_extra=valores.get("n_extra", 0.0),
                           perdida_fija_db=valores.get("l0", 0.0), sigma_db=sigma, pl_d0_db=float(pl_d0_db), d0_m=float(d0_m),
                           d_quiebre_m=d_quiebre_m, puntos=int(d.size), recibidos=int(rec.sum()), iteraciones=k)


def dividir_ajuste_verificacion(distancias_m, grupos=None) -> tuple[list[int], list[int]]:
    """Índices para ajustar y para verificar (capítulo 8, RV-03).

    Los grupos (los puntos de la planilla) se ordenan por distancia media y se
    alternan: todas las posiciones de un punto quedan del mismo lado, de modo que
    la verificación predice distancias que el ajuste no usó y la división no
    depende del orden de las posiciones dentro de cada punto. Sin grupos, cada
    elemento es su propio grupo.
    """
    d = np.asarray(distancias_m, dtype=float)
    grupos = list(range(d.size)) if grupos is None else list(grupos)
    claves = list(dict.fromkeys(grupos))
    media = {g: float(np.mean([d[i] for i in range(d.size) if grupos[i] == g])) for g in claves}
    orden = sorted(claves, key=lambda g: media[g])
    pares = set(orden[0::2])
    ajuste = [i for i in range(d.size) if grupos[i] in pares]
    verificacion = [i for i in range(d.size) if grupos[i] not in pares]
    return ajuste, verificacion


def errores(medidos, predichos) -> dict[str, float]:
    """Error medio y cuadrático medio de la predicción (medido menos predicho)."""
    e = np.asarray(medidos, dtype=float) - np.asarray(predichos, dtype=float)
    return {"medio_db": float(np.mean(e)), "rms_db": float(np.sqrt(np.mean(e**2))), "puntos": int(e.size)}


def snr_umbral_db(snr_db, pdr, nivel: float = 0.5) -> float:
    """SNR en la que el PDR cruza el nivel (interpolación lineal entre los dos valores vecinos).

    Los pares se ordenan por SNR. Devuelve nan si el PDR no cruza el nivel.
    """
    snr = np.asarray(snr_db, dtype=float)
    p = np.asarray(pdr, dtype=float)
    orden = np.argsort(snr)
    snr, p = snr[orden], p[orden]
    for i in range(len(snr) - 1):
        if (p[i] - nivel) * (p[i + 1] - nivel) <= 0 and p[i] != p[i + 1]:
            return float(snr[i] + (nivel - p[i]) * (snr[i + 1] - snr[i]) / (p[i + 1] - p[i]))
    return math.nan

"""Carga de escenarios desde archivos TOML y registro de metadatos de ejecución.

Además de las secciones del baseline (radio, lora, geometria, propagacion,
energia, barrido), un escenario puede definir:

    [trayectoria]    movimiento de la gateway (recta, grilla o circular); sin
                     esta sección la gateway es estática (escenario A)
    [nodos]          rectángulo en el que se distribuyen los nodos
    [trafico]        ParametrosTrafico: nodos, período, jitter y canales
    [paquete]        formato A, B, C o M, muestras por paquete y pila (LoRaWAN o LoRa)
    [interferencia]  ModeloInterferencia: nivel, gamma_cap, tabla y combinación
    [recepcion]      elevación mínima y criterios de Doppler (D-14)
    [simulacion]     duración observada, repeticiones y barrido de nodos

Todas tienen valores por defecto, de modo que un archivo que sólo trae las
secciones del baseline se sigue cargando igual.
"""

from __future__ import annotations

import hashlib
import platform
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paquetes
from .enlace import Energia, Geometria, Radio
from .interferencia import ModeloInterferencia
from .lora_phy import ConfiguracionLoRa
from .medicion import ParametrosMedicion
from .paquetes import FormatoPaquete
from .propagacion import ModeloPropagacion
from .trafico import ParametrosTrafico
from .trayectorias import CRITERIOS_DERIVA, TrayectoriaCircular, TrayectoriaGrilla, TrayectoriaRecta

Trayectoria = TrayectoriaRecta | TrayectoriaGrilla | TrayectoriaCircular

# Clases de trayectoria que admite la clave "tipo" de la sección [trayectoria].
TRAYECTORIAS = {
    "recta": TrayectoriaRecta,
    "grilla": TrayectoriaGrilla,
    "circular": TrayectoriaCircular,
}

FORMATOS = {
    "A": paquetes.formato_a,
    "B": paquetes.formato_b,
    "C": paquetes.formato_c,
    "M": paquetes.formato_m,
}


@dataclass(frozen=True)
class Barrido:
    d_min_m: float = 50.0
    d_max_m: float = 20_000.0
    puntos: int = 400
    sfs: tuple[int, ...] = (7, 8, 9, 10, 11, 12)
    margen_requerido_db: float = 0.0
    dwell_max_s: float = 0.4

    def distancias(self) -> np.ndarray:
        return np.geomspace(self.d_min_m, self.d_max_m, self.puntos)


@dataclass(frozen=True)
class ParametrosPaquete:
    """Paquete de aplicación que transmite cada nodo.

    El tamaño de la muestra es un parámetro del escenario (SUP-01); 53 bits es
    la muestra de referencia de la tabla de variables de la memoria, la de las
    variables del firmware del INTA. pila indica
    si el payload de aplicación viaja dentro de una trama LoRaWAN ("lorawan",
    13 B de overhead) o directamente sobre LoRa ("lora").
    """

    formato: str = "A"
    n_muestras: int = 1
    bits_por_muestra: int = paquetes.BITS_MUESTRA_REFERENCIA
    integridad_bytes: int = 0
    pila: str = "lorawan"

    def __post_init__(self) -> None:
        if self.formato not in FORMATOS:
            raise ValueError(f"Formato de paquete desconocido: {self.formato!r} (opciones: {tuple(FORMATOS)})")
        if self.pila not in paquetes.OVERHEAD_PILA_BYTES:
            raise ValueError(f"Pila desconocida: {self.pila!r} (opciones: {tuple(paquetes.OVERHEAD_PILA_BYTES)})")
        if self.formato == "M" and self.pila != "lorawan":
            raise ValueError("El formato M usa DevAddr y FCnt de LoRaWAN: requiere pila = 'lorawan'")

    @property
    def bytes_por_muestra(self) -> float:
        return self.bits_por_muestra / 8

    def formato_paquete(self) -> FormatoPaquete:
        return FORMATOS[self.formato](integridad_bytes=self.integridad_bytes).con_pila(self.pila)

    @property
    def bytes_totales(self) -> int:
        """L(K): payload de capa física, con el overhead de LoRaWAN si corresponde [bytes]."""
        return self.formato_paquete().bytes_totales(self.n_muestras, self.bytes_por_muestra)

    @property
    def bits_utiles(self) -> int:
        """b_u = K b_s: bits de muestras que lleva cada paquete."""
        return paquetes.bits_carga(self.n_muestras, self.bytes_por_muestra)


@dataclass(frozen=True)
class DistribucionNodos:
    """Rectángulo en el que los nodos se ubican con distribución uniforme.

    Las coordenadas son las de la trayectoria: x en el sentido de avance de la
    gateway e y transversal, con la gateway estática en el origen. Con
    largo_m = ancho_m = 0 todos los nodos quedan en el centro.
    """

    largo_m: float = 0.0
    ancho_m: float = 0.0
    centro_x_m: float = 0.0
    centro_y_m: float = 0.0

    def __post_init__(self) -> None:
        if self.largo_m < 0 or self.ancho_m < 0:
            raise ValueError("Las dimensiones del rectángulo de nodos no pueden ser negativas")

    def posiciones(self, n_nodos: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Coordenadas (x, y) [m] de n_nodos nodos."""
        x = self.centro_x_m + self.largo_m * (rng.random(n_nodos) - 0.5)
        y = self.centro_y_m + self.ancho_m * (rng.random(n_nodos) - 0.5)
        return x, y


@dataclass(frozen=True)
class ParametrosRecepcion:
    """Criterios de ventana válida y de Doppler (criterios 4 y 5 de recepción).

    elevacion_min_deg define la ventana válida T_w. ppm_tx, ppm_rx y
    criterio_deriva son los de la AN1200.80 (decisión D-14): error de la
    referencia de frecuencia del nodo y de la gateway, y deriva tolerada por
    paquete (SX127x, SX1301) o por símbolo (LR11xx, SX1302). Los valores por
    defecto son los cristales del ejemplo de la nota y el criterio más exigente.
    """

    elevacion_min_deg: float = 0.0
    ppm_tx: float = 25.0
    ppm_rx: float = 5.0
    criterio_deriva: str = "paquete"

    def __post_init__(self) -> None:
        if self.criterio_deriva not in CRITERIOS_DERIVA:
            raise ValueError(f"Criterio de deriva desconocido: {self.criterio_deriva!r} (opciones: {CRITERIOS_DERIVA})")
        if self.ppm_tx < 0 or self.ppm_rx < 0:
            raise ValueError("Los errores de frecuencia en ppm no pueden ser negativos")


@dataclass(frozen=True)
class ParametrosSimulacion:
    """Campaña de paquetes: duración observada T_obs, repeticiones y barridos.

    n_nodos_barrido es el barrido de carga y n_muestras_barrido, el de la
    cantidad de muestras K que agrupa cada paquete en la comparación de
    paquetización. bits_por_muestra_ampliada es la muestra ampliada con la que
    esa comparación repite el análisis, para ver el efecto de una muestra mayor.
    """

    duracion_s: float = 3600.0
    repeticiones: int = 1
    n_nodos_barrido: tuple[int, ...] = ()
    n_muestras_barrido: tuple[int, ...] = ()
    bits_por_muestra_ampliada: int = paquetes.BITS_MUESTRA_AMPLIADA

    def __post_init__(self) -> None:
        if self.duracion_s <= 0:
            raise ValueError("duracion_s debe ser positiva")
        if self.repeticiones < 1:
            raise ValueError("repeticiones debe ser >= 1")
        if any(n < 1 for n in self.n_nodos_barrido):
            raise ValueError("n_nodos_barrido debe tener valores >= 1")
        if any(k < 1 for k in self.n_muestras_barrido):
            raise ValueError("n_muestras_barrido debe tener valores >= 1")
        if self.bits_por_muestra_ampliada < 1:
            raise ValueError("bits_por_muestra_ampliada debe ser >= 1")


@dataclass(frozen=True)
class Escenario:
    nombre: str
    descripcion: str
    semilla: int
    radio: Radio
    lora: ConfiguracionLoRa
    geometria: Geometria
    propagacion: ModeloPropagacion
    energia: Energia
    barrido: Barrido
    trayectoria: Trayectoria | None = None
    nodos: DistribucionNodos = DistribucionNodos()
    trafico: ParametrosTrafico = ParametrosTrafico()
    paquete: ParametrosPaquete = ParametrosPaquete()
    interferencia: ModeloInterferencia = ModeloInterferencia()
    recepcion: ParametrosRecepcion = ParametrosRecepcion()
    simulacion: ParametrosSimulacion = ParametrosSimulacion()
    medicion: ParametrosMedicion = ParametrosMedicion()
    origen: str = field(default="", compare=False)
    sha256: str = field(default="", compare=False)

    def con_sf(self, sf: int) -> ConfiguracionLoRa:
        """Copia de la configuración LoRa con otro spreading factor."""
        datos = asdict(self.lora)
        datos["sf"] = sf
        return ConfiguracionLoRa(**datos)

    def con_propagacion(self, **cambios) -> ModeloPropagacion:
        datos = asdict(self.propagacion)
        datos.update(cambios)
        return ModeloPropagacion(**datos)

    def trayectoria_gateway(self) -> Trayectoria:
        """Trayectoria de la gateway; si el escenario no define una, gateway estática.

        La gateway estática es una TrayectoriaRecta de velocidad nula ubicada en
        el origen, a la altura h_gw_m de la sección [geometria].
        """
        if self.trayectoria is not None:
            return self.trayectoria
        return TrayectoriaRecta(h_gw_m=self.geometria.h_gw_m, v_m_s=0.0, h_nodo_m=self.geometria.h_nodo_m)


def _cargar_trayectoria(datos: dict, geometria: Geometria) -> Trayectoria | None:
    """Trayectoria de la sección [trayectoria], o None si el escenario no la trae.

    Las alturas de la gateway y del nodo se toman de [geometria] salvo que la
    sección las defina.
    """
    if not datos:
        return None
    datos = dict(datos)
    tipo = datos.pop("tipo", None)
    if tipo not in TRAYECTORIAS:
        raise ValueError(f"Tipo de trayectoria desconocido: {tipo!r} (opciones: {tuple(TRAYECTORIAS)})")
    datos.setdefault("h_gw_m", geometria.h_gw_m)
    datos.setdefault("h_nodo_m", geometria.h_nodo_m)
    return TRAYECTORIAS[tipo](**datos)


def sha256_texto(contenido: bytes) -> str:
    """SHA-256 de un archivo de texto con los fines de línea llevados a LF.

    Git en Windows puede escribir los archivos con CRLF; sin normalizar, el mismo
    archivo daría un hash distinto según el sistema en que se clonó.
    """
    return hashlib.sha256(contenido.replace(b"\r\n", b"\n")).hexdigest()


def cargar_escenario(ruta: str | Path) -> Escenario:
    ruta = Path(ruta)
    contenido = ruta.read_bytes()
    datos = tomllib.loads(contenido.decode("utf-8"))
    barrido = dict(datos.get("barrido", {}))
    if "sfs" in barrido:
        barrido["sfs"] = tuple(barrido["sfs"])
    simulacion = dict(datos.get("simulacion", {}))
    for clave in ("n_nodos_barrido", "n_muestras_barrido"):
        if clave in simulacion:
            simulacion[clave] = tuple(simulacion[clave])
    geometria = Geometria(**datos.get("geometria", {}))
    return Escenario(
        nombre=datos["escenario"]["nombre"],
        descripcion=datos["escenario"].get("descripcion", ""),
        semilla=int(datos["escenario"].get("semilla", 0)),
        radio=Radio(**datos.get("radio", {})),
        lora=ConfiguracionLoRa(**datos.get("lora", {})),
        geometria=geometria,
        propagacion=ModeloPropagacion(**datos.get("propagacion", {})),
        energia=Energia(**datos.get("energia", {})),
        barrido=Barrido(**barrido),
        trayectoria=_cargar_trayectoria(datos.get("trayectoria", {}), geometria),
        nodos=DistribucionNodos(**datos.get("nodos", {})),
        trafico=ParametrosTrafico(**datos.get("trafico", {})),
        paquete=ParametrosPaquete(**datos.get("paquete", {})),
        interferencia=ModeloInterferencia(**datos.get("interferencia", {})),
        recepcion=ParametrosRecepcion(**datos.get("recepcion", {})),
        simulacion=ParametrosSimulacion(**simulacion),
        medicion=ParametrosMedicion(**datos.get("medicion", {})),
        origen=str(ruta),
        sha256=sha256_texto(contenido),
    )


def metadatos_entorno() -> dict:
    """Fecha de la corrida y versiones del software (RNF-01)."""
    import matplotlib

    return {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "plataforma": platform.platform(),
    }


def metadatos_ejecucion(escenario: Escenario) -> dict:
    """Información mínima para reproducir una corrida."""
    return {
        "escenario": escenario.nombre,
        "archivo_config": escenario.origen,
        "sha256_config": escenario.sha256,
        "semilla": escenario.semilla,
        **metadatos_entorno(),
    }

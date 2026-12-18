"""Formatos de paquete de aplicación A, B, C y M (memoria, Sección de paquetización).

El payload se describe como una lista de campos con su tamaño en bits (RM-07).
Para un paquete que agrupa K muestras de b_s bits:

    L(K) = L_MAC + L_hdr + ceil(K b_s / 8) + L_int,     eta = K b_s / (8 L(K))

donde L_MAC es el overhead de LoRaWAN (13 B, o 0 sin LoRaWAN), L_hdr el header
de aplicación y L_int el control de integridad opcional. L(K) es el payload
que recibe la capa física: es el n_bytes de lora_phy.tiempo_en_aire.

El tamaño de la muestra no está fijado en el código: las variables y sus
resoluciones dependen del grupo usuario (SUP-01), por lo que la cantidad de
muestras y los bytes por muestra son siempre argumentos. Los anchos de los
campos de header son supuestos de diseño modificables (ver
docs/modulos/paquetes_trafico.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Variable:
    """Variable de sensado cuantizada en forma uniforme entre minimo y maximo.

    unidad se escribe en notación de siunitx, porque la Tabla de variables de la
    memoria se genera a partir de estas definiciones (RNF-05). resolucion_tex
    permite mostrar la resolución en otra unidad (por ejemplo, 10 mV en lugar de
    0.01 V); no cambia el cálculo.
    """

    nombre: str
    minimo: float
    maximo: float
    resolucion: float
    unidad: str
    resolucion_tex: str = ""

    def __post_init__(self) -> None:
        if self.maximo <= self.minimo or self.resolucion <= 0:
            raise ValueError(f"Rango o resolución inválidos para {self.nombre}")

    @property
    def niveles(self) -> int:
        """Cantidad de valores representables: (máximo - mínimo) / resolución + 1."""
        return round((self.maximo - self.minimo) / self.resolucion) + 1

    @property
    def bits(self) -> int:
        """Bits del campo: ceil(log2(niveles))."""
        return math.ceil(math.log2(self.niveles))


def bits_muestra(variables) -> int:
    """Bits de una muestra: los campos de las variables más una bandera de estado por variable."""
    return sum(v.bits for v in variables) + len(variables)


# Muestras de la Tabla de variables de la memoria (SUP-01). Los rangos son de
# aplicación supuestos. La muestra no lleva contador de secuencia propio: la
# secuencia la dan el header de aplicación (A, B, C) o el FCnt de LoRaWAN (M).
# - Referencia: las cinco variables que mide el firmware del INTA, con sus resoluciones.
# - Ampliada: el conjunto que el trabajo adoptó al comienzo, antes de conocer el
#   firmware del INTA, para un nodo con más sensores. Muestra cómo cambian las
#   conclusiones cuando la muestra crece.
VARIABLES_REFERENCIA = (
    Variable("Temperatura del aire", -20, 50, 0.1, r"\celsius"),
    Variable("Humedad relativa del aire", 0, 100, 0.5, r"\percent"),
    Variable("Presión atmosférica", 900, 1100, 1, "hPa"),
    Variable("Temperatura de suelo (termocupla)", -10, 50, 0.1, r"\celsius"),
    Variable("Salida de la sonda de humedad de suelo", 0, 3300, 1, "mV"),
)
VARIABLES_AMPLIADA = (
    Variable("Humedad volumétrica de suelo", 0, 60, 0.1, r"\percent"),
    Variable("Temperatura de suelo", -10, 50, 0.1, r"\celsius"),
    Variable("Conductividad eléctrica de suelo", 0, 10, 0.01, "dS/m"),
    Variable("Temperatura del aire", -20, 50, 0.1, r"\celsius"),
    Variable("Humedad relativa del aire", 0, 100, 0.5, r"\percent"),
    Variable("Precipitación acumulada", 0, 200, 0.2, "mm"),
    Variable("Radiación solar global", 0, 1500, 1, "W/m^2"),
    Variable("Tensión de batería", 2.5, 4.5, 0.01, "V", resolucion_tex=r"\SI{10}{mV}"),
)
BITS_MUESTRA_REFERENCIA = bits_muestra(VARIABLES_REFERENCIA)
BYTES_MUESTRA_REFERENCIA = BITS_MUESTRA_REFERENCIA / 8
BITS_MUESTRA_AMPLIADA = bits_muestra(VARIABLES_AMPLIADA)
BYTES_MUESTRA_AMPLIADA = BITS_MUESTRA_AMPLIADA / 8


# Payload máximo de un paquete LoRa (campo de longitud de 8 bits).
PAYLOAD_LORA_MAX_BYTES = 255

# Overhead de LoRaWAN dentro del payload PHY, sin FOpts (LoRaWAN L2 1.0.4):
# MHDR 1 B y MIC 4 B (sec. 4.1, Tabla 2), FHDR de 7 B = DevAddr 4 + FCtrl 1 +
# FCnt 2 (sec. 4.3.1, Tabla 6) y FPort 1 B (sec. 4.3.2, Tabla 10).
OVERHEAD_LORAWAN_BYTES = 1 + 7 + 1 + 4
# Capa que transporta el payload de aplicación y su overhead en el payload PHY.
OVERHEAD_PILA_BYTES = {"lorawan": OVERHEAD_LORAWAN_BYTES, "lora": 0}


@dataclass(frozen=True)
class Campo:
    """Campo de un header: nombre y tamaño en bits."""

    nombre: str
    bits: int

    def __post_init__(self) -> None:
        if self.bits <= 0:
            raise ValueError(f"El campo '{self.nombre}' debe tener al menos 1 bit")


def _bytes(bits: int) -> int:
    return math.ceil(bits / 8)


@dataclass(frozen=True)
class FormatoPaquete:
    """Formato de paquete de aplicación.

    header: campos que viajan por el enlace LoRa delante de las muestras.
    integridad_bytes: control de integridad de aplicación (L_int), 0 si no se usa.
    header_gateway: si no es None, header del paquete que la gateway reconstruye
        y reenvía (formato C). No viaja por el enlace LoRa.
    bytes_mac: overhead de la capa que transporta el payload de aplicación
        (L_MAC): OVERHEAD_LORAWAN_BYTES con LoRaWAN, 0 con LoRa sin LoRaWAN.
        Viaja por el enlace LoRa pero no sale de la gateway.
    """

    nombre: str
    header: tuple[Campo, ...]
    integridad_bytes: int = 0
    header_gateway: tuple[Campo, ...] | None = None
    bytes_mac: int = 0

    def __post_init__(self) -> None:
        if self.integridad_bytes < 0:
            raise ValueError("integridad_bytes no puede ser negativo")
        if self.bytes_mac < 0:
            raise ValueError("bytes_mac no puede ser negativo")

    # --- Tamaños en el enlace LoRa -------------------------------------------------

    @property
    def bits_header(self) -> int:
        return sum(c.bits for c in self.header)

    @property
    def bytes_header(self) -> int:
        """L_hdr: header de aplicación, redondeado a bytes enteros."""
        return _bytes(self.bits_header)

    def bytes_aplicacion(self, n_muestras: int, bytes_por_muestra: float) -> int:
        """Payload de aplicación (FRMPayload con LoRaWAN): L(K) sin L_MAC [bytes]."""
        return self.bytes_header + bytes_carga(n_muestras, bytes_por_muestra) + self.integridad_bytes

    def bytes_totales(self, n_muestras: int, bytes_por_muestra: float) -> int:
        """L(K): payload de capa física del paquete que transmite el nodo [bytes]."""
        return self.bytes_mac + self.bytes_aplicacion(n_muestras, bytes_por_muestra)

    def eficiencia(self, n_muestras: int, bytes_por_muestra: float) -> float:
        """eta: fracción del payload ocupada por bits de muestras."""
        bits = bits_carga(n_muestras, bytes_por_muestra)
        return bits / (8 * self.bytes_totales(n_muestras, bytes_por_muestra))

    def muestras_maximas(self, bytes_por_muestra: float, bytes_max: int) -> int:
        """Mayor K tal que L(K) <= bytes_max (0 si no entra ni una muestra).

        bytes_max es típicamente lora_phy.payload_maximo_por_dwell(cfg, dwell).
        """
        bits_disponibles = 8 * (bytes_max - self.bytes_mac - self.bytes_header - self.integridad_bytes)
        if bits_disponibles <= 0:
            return 0
        return bits_disponibles // _bits_por_muestra(bytes_por_muestra)

    # --- Tamaños después de la gateway (formato C) ---------------------------------

    @property
    def bytes_header_gateway(self) -> int:
        """Header del paquete a la salida de la gateway [bytes]."""
        if self.header_gateway is None:
            return self.bytes_header
        return _bytes(sum(c.bits for c in self.header_gateway))

    def bytes_totales_gateway(self, n_muestras: int, bytes_por_muestra: float) -> int:
        """Tamaño del paquete a la salida de la gateway [bytes].

        Es el payload de aplicación salvo en el formato C, donde la gateway
        reemplaza el header compacto por el reconstruido. No incluye L_MAC:
        el overhead de LoRaWAN termina en la gateway y el servidor de red.
        """
        return (
            self.bytes_header_gateway
            + bytes_carga(n_muestras, bytes_por_muestra)
            + self.integridad_bytes
        )

    def con_integridad(self, integridad_bytes: int) -> "FormatoPaquete":
        """Copia del formato con otro control de integridad (p. ej. 2 para CRC-16)."""
        return replace(self, integridad_bytes=integridad_bytes)

    def con_pila(self, pila: str) -> "FormatoPaquete":
        """Copia del formato transportado por LoRaWAN ("lorawan") o por LoRa sin LoRaWAN ("lora")."""
        if pila not in OVERHEAD_PILA_BYTES:
            raise ValueError(f"Pila desconocida: {pila!r} (opciones: {tuple(OVERHEAD_PILA_BYTES)})")
        return replace(self, bytes_mac=OVERHEAD_PILA_BYTES[pila])


# --- Carga útil -------------------------------------------------------------------


def _bits_por_muestra(bytes_por_muestra: float) -> int:
    bits = round(8 * bytes_por_muestra)
    if bits <= 0 or not math.isclose(bits, 8 * bytes_por_muestra, abs_tol=1e-9):
        raise ValueError(
            f"bytes_por_muestra debe ser positivo y equivaler a bits enteros: {bytes_por_muestra}"
        )
    return bits


def bits_carga(n_muestras: int, bytes_por_muestra: float) -> int:
    """Bits útiles del paquete, K b_s."""
    if n_muestras < 1 or n_muestras != int(n_muestras):
        raise ValueError(f"n_muestras debe ser un entero >= 1: {n_muestras}")
    return int(n_muestras) * _bits_por_muestra(bytes_por_muestra)


def bytes_carga(n_muestras: int, bytes_por_muestra: float) -> int:
    """Bytes ocupados por K muestras empaquetadas a nivel de bit, ceil(K b_s / 8).

    bytes_por_muestra puede ser fraccionario (91 bits = 11.375 bytes): las
    muestras se concatenan sin relleno y sólo se rellena el último byte. Con
    un valor entero cada muestra queda alineada a byte.
    """
    return _bytes(bits_carga(n_muestras, bytes_por_muestra))


# --- Formatos A, B, C y M ---------------------------------------------------------

# Header primario del CCSDS Space Packet Protocol: 6 bytes.
HEADER_PRIMARIO_CCSDS = (
    Campo("version", 3),
    Campo("tipo", 1),
    Campo("bandera_header_secundario", 1),
    Campo("apid", 11),
    Campo("banderas_secuencia", 2),
    Campo("contador_secuencia", 14),
    Campo("longitud_datos", 16),
)


def _header_compacto(bits_id: int, bits_secuencia: int, bits_tiempo: int) -> tuple[Campo, ...]:
    return (
        Campo("id_nodo", bits_id),
        Campo("secuencia", bits_secuencia),
        Campo("tiempo_relativo", bits_tiempo),
    )


def formato_a(
    bits_id: int = 8,
    bits_secuencia: int = 8,
    bits_tiempo: int = 16,
    integridad_bytes: int = 0,
) -> FormatoPaquete:
    """Formato A, compacto específico: identificador de nodo, secuencia y tiempo relativo."""
    return FormatoPaquete(
        nombre="A",
        header=_header_compacto(bits_id, bits_secuencia, bits_tiempo),
        integridad_bytes=integridad_bytes,
    )


def formato_b(bits_tiempo: int = 16, integridad_bytes: int = 0) -> FormatoPaquete:
    """Formato B, inspirado en CCSDS: header primario completo (cota superior de overhead).

    bits_tiempo es un header secundario con la referencia temporal que exige
    RS-01; con bits_tiempo=0 queda sólo el header primario de 6 bytes.
    """
    header = HEADER_PRIMARIO_CCSDS
    if bits_tiempo:
        header += (Campo("tiempo_relativo", bits_tiempo),)
    return FormatoPaquete(nombre="B", header=header, integridad_bytes=integridad_bytes)


def formato_c(
    bits_id: int = 8,
    bits_secuencia: int = 8,
    bits_tiempo: int = 16,
    bits_tiempo_absoluto: int = 32,
    integridad_bytes: int = 0,
) -> FormatoPaquete:
    """Formato C, encapsulación flexible: A en el enlace LoRa y CCSDS en la gateway.

    La gateway mapea el identificador de nodo a APID y el tiempo relativo a
    absoluto (bits_tiempo_absoluto): el overhead queda fuera del enlace LoRa.
    """
    return FormatoPaquete(
        nombre="C",
        header=_header_compacto(bits_id, bits_secuencia, bits_tiempo),
        integridad_bytes=integridad_bytes,
        header_gateway=HEADER_PRIMARIO_CCSDS + (Campo("tiempo_absoluto", bits_tiempo_absoluto),),
    )


def formato_m(integridad_bytes: int = 0) -> FormatoPaquete:
    """Formato M, mínimo sobre LoRaWAN: sin header de aplicación.

    El identificador de nodo y la secuencia los dan DevAddr y FCnt de LoRaWAN,
    y la gateway asigna la marca de tiempo al recibir. Con K > 1 el tiempo de
    cada muestra se deduce del de recepción y del período de muestreo, que debe
    ser fijo y conocido. Sólo tiene sentido con pila "lorawan".
    """
    return FormatoPaquete(nombre="M", header=(), integridad_bytes=integridad_bytes)


def formatos_referencia(integridad_bytes: int = 0) -> dict[str, FormatoPaquete]:
    """Los cuatro formatos con sus anchos de campo por defecto, sin overhead de LoRaWAN."""
    return {
        "A": formato_a(integridad_bytes=integridad_bytes),
        "B": formato_b(integridad_bytes=integridad_bytes),
        "C": formato_c(integridad_bytes=integridad_bytes),
        "M": formato_m(integridad_bytes=integridad_bytes),
    }

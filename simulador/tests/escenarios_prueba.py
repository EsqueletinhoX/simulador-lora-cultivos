"""Escenarios armados en memoria para las pruebas de integración."""

from lorasim.config import (
    Barrido,
    DistribucionNodos,
    Escenario,
    ParametrosPaquete,
    ParametrosRecepcion,
    ParametrosSimulacion,
)
from lorasim.enlace import Energia, Geometria, Radio
from lorasim.interferencia import ModeloInterferencia
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.propagacion import ModeloPropagacion
from lorasim.trafico import ParametrosTrafico


# Paquete de 16 B: 4 B de header del formato A + 91 bits (12 B), sin overhead de LoRaWAN.
PAQUETE_PRUEBA = ParametrosPaquete(bits_por_muestra=91, pila="lora")


def escenario(**cambios) -> Escenario:
    """Escenario estático de referencia: un nodo a 1 km, sin shadowing, 64 canales.

    Los argumentos reemplazan campos completos de Escenario (por ejemplo
    trafico=ParametrosTrafico(...)).

    El paquete es fijo y no sigue a los valores de referencia: una muestra de
    91 bits en el formato A sobre LoRa sin LoRaWAN, 16 B de payload PHY. Los
    valores calculados a mano de las pruebas (51.456 ms con SF7, 329.728 ms
    con SF10) dependen de ese tamaño.
    """
    campos = dict(
        nombre="prueba",
        descripcion="",
        semilla=1,
        radio=Radio(),
        lora=ConfiguracionLoRa(sf=7),
        geometria=Geometria(),
        propagacion=ModeloPropagacion(tipo="log_distancia", exponente=2.8, sigma_shadowing_db=0.0),
        energia=Energia(),
        barrido=Barrido(),
        nodos=DistribucionNodos(centro_x_m=1000.0),
        trafico=ParametrosTrafico(n_nodos=1, periodo_s=900.0, jitter_s=0.0, n_canales=64),
        paquete=PAQUETE_PRUEBA,
        interferencia=ModeloInterferencia(),
        recepcion=ParametrosRecepcion(),
        simulacion=ParametrosSimulacion(duracion_s=9000.0),
    )
    campos.update(cambios)
    return Escenario(**campos)

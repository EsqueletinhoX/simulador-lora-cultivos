"""lorasim: marco de modelado de enlaces LoRa para mediciones in situ en cultivos.

Módulos del modelo (actividad 4 del plan):

    geometria, propagacion, lora_phy, enlace   baseline de gateway terrestre
    paquetes, trafico                          formatos A/B/C/M, overhead de LoRaWAN y tráfico periódico
    interferencia                              colisión, captura co-SF e inter-SF
    trayectorias                               dron, globo y satélite; ventanas y Doppler
    recepcion                                  cadena de recepción incremental (RM-06)
    metricas                                   PDR, energía por bit útil, ocupación del canal
    normativa                                  verificaciones de ENACOM (permanencia, canales)
    config                                     escenarios en TOML y metadatos de ejecución
"""

__version__ = "1.0.0"

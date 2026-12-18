# Simulador de enlaces LoRa para mediciones in situ en cultivos

Simulador de enlaces LoRa entre nodos de medición en un lote y una gateway terrestre o no terrestre. Modela cuatro escenarios de gateway: A, terrestre; B, dron; C, globo; D, satélite de órbita baja. Incluye propagación, capa física LoRa y link budget, paquetes y tráfico, interferencia y captura, trayectorias de la gateway con sus ventanas de visibilidad y su Doppler, y la RSSI y la SNR que reportaría la gateway.

Se desarrolló en el Proyecto Integrador de Ingeniería Electrónica *Modelado y simulación de enlaces LoRa para mediciones in situ en cultivos con gateways terrestres y no terrestres* (Facultad de Ciencias Exactas, Físicas y Naturales, Universidad Nacional de Córdoba), de Luca Baccino y Octavio Baccino, con la dirección del Ing. Horacio A. Mendoza y la codirección del Ing. Santiago M. Henn. En los comentarios del código, «la memoria» es ese informe, y los códigos SUP-xx, RM-xx, RNF-xx y D-xx remiten a sus supuestos, requerimientos y decisiones.

Versión 1.0.0.

## Estructura

```
simulador/
  lorasim/    paquete del modelo: geometria, propagacion, lora_phy, enlace, paquetes, trafico,
              interferencia, trayectorias, recepcion, metricas, medicion, mediciones, normativa, config
  configs/    escenarios A a D en TOML y variantes de los análisis
  datos/      umbrales de SIR entre SF de Croce et al. (2018)
  scripts/    un script por experimento
  tests/      pruebas automáticas (unittest)
resultados/   lo que escriben los experimentos (no se versiona)
```

## Instalación

Se requiere Python 3.11 o superior con NumPy y Matplotlib:

```
pip install -r requirements.txt
```

## Pruebas automáticas

Comprueban cada módulo del modelo, la cadena completa y que la configuración de los cuatro escenarios respeta sus supuestos. Si todo funciona, la salida termina con `OK`:

```
python -m unittest discover -s simulador/tests -t simulador
```

## Experimentos

Todos los comandos se ejecutan desde la raíz del repositorio. Cada experimento lee los escenarios de `simulador/configs/` y escribe en `resultados/` tablas en CSV, figuras en PDF y, salvo el de RSSI y SNR, un archivo de metadatos en JSON. Las figuras y las tablas en LaTeX del informe quedan además en `resultados/figuras/` y `resultados/tablas/`. Los experimentos no dependen unos de otros; los que repiten la campaña de paquetes tardan algunos minutos cada uno.

| Experimento | Comando | Resultados |
|---|---|---|
| Link budget del escenario A: potencia recibida con cada modelo de propagación, margen y probabilidad de recepción en función de la distancia, alcance por SF, despeje de Fresnel y tiempo en aire | `python simulador/scripts/baseline_terrestre.py` | `resultados/A_terrestre_baseline/` |
| Campaña de paquetes de los cuatro escenarios: PDR, energía por bit útil y ocupación del canal por SF y en función de la cantidad de nodos | `python simulador/scripts/campania_escenarios.py` | `resultados/<escenario>/campania_*`, `resultados/resumen_escenarios.*` |
| RSSI y SNR que reportaría la gateway, en función de la distancia y del tiempo; `reporte_gateway.csv` tiene las columnas del CSV de radio del servidor de red | `python simulador/scripts/rssi_snr_escenarios.py` | `resultados/<escenario>/rssi_snr_*`, `reporte_gateway.csv` |
| Análisis de sensibilidad, un parámetro por vez (`simulador/configs/sensibilidad.toml`) | `python simulador/scripts/sensibilidad_escenarios.py` | `resultados/sensibilidad*`, `resultados/<escenario>/sensibilidad.csv` |
| Paquetización: formatos de paquete y cantidad de muestras por paquete | `python simulador/scripts/comparacion_paquetes.py` | `resultados/paquetizacion_*`, `resultados/<escenario>/paquetizacion_metricas*.csv` |
| Transmisión dentro de la ventana de visibilidad y pasajes laterales del satélite (`simulador/configs/ventana.toml`) | `python simulador/scripts/transmision_en_ventana.py` | `resultados/ventana/` |

`rssi_snr_escenarios.py` admite `--desvanecimiento rayleigh` o `--desvanecimiento rician --k-db K` para sumar desvanecimiento rápido.

## Escenarios propios

Los parámetros de cada escenario están en `simulador/configs/escenario_*.toml`, agrupados por sección: escenario (nombre, descripción y semilla), radio y LoRa, geometría y trayectoria de la gateway, nodos, propagación, energía, tráfico, paquete, interferencia, recepción, simulación (duración y repeticiones), barrido de SF y reporte de la gateway. Para probar otra configuración se copia uno de esos archivos, se cambian el campo `nombre` de la sección `[escenario]` y los valores que se quieran, y se pasa el archivo como argumento:

```
python simulador/scripts/campania_escenarios.py mi_escenario.toml
python simulador/scripts/rssi_snr_escenarios.py mi_escenario.toml
```

Los resultados quedan en `resultados/<nombre>/`, sin modificar los de los cuatro escenarios de referencia ni su comparación.

## Semillas y metadatos

Los archivos de metadatos guardan los archivos de configuración que usó cada corrida con su hash SHA-256, la semilla, las versiones de Python, NumPy y Matplotlib, la plataforma y la fecha. Si el hash no coincide con el del archivo actual, la configuración cambió desde esa corrida. En la campaña, cada repetición usa un generador aleatorio inicializado con la semilla del escenario, la cantidad de nodos, el SF y el número de repetición, de modo que un caso da siempre el mismo resultado. La sensibilidad y la ventana usan las mismas semillas, de modo que sus diferencias con la campaña se deben sólo al parámetro o a la política que cambia; la paquetización usa semillas propias, iguales para todos los formatos.

## Mediciones

Los datos de la validación experimental del informe se tomaron con equipos del INTA y le pertenecen, por lo que no se incluyen en este repositorio, ni tampoco los scripts que los analizan. El módulo `lorasim.mediciones` lee el CSV de radio que exporta el servidor de red, el mismo formato de `reporte_gateway.csv`.

## Cómo citar

Los datos para citar este software están en `CITATION.cff`; GitHub los muestra en "Cite this repository". Cada versión está archivada en Zenodo: [10.5281/zenodo.25393899](https://doi.org/10.5281/zenodo.25393899) reúne todas las versiones, y [10.5281/zenodo.25393900](https://doi.org/10.5281/zenodo.25393900) es la versión 1.0.0, la que acompaña al informe.

## Licencia

MIT (ver `LICENSE`).

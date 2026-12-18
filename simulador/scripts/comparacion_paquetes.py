"""Comparación de alternativas de paquetización (formatos A, B, C y M; K muestras por paquete).

Tiene dos partes:

1. Tamaños (analítica, sin simulación): header de cada formato, payload L(K),
   eficiencia, tiempo en aire y energía por muestra para cada SF, y la mayor
   cantidad de muestras que entra en un paquete sin superar la permanencia máxima.
2. Campaña por escenario: para cada formato, K y SF admisible se repite la
   campaña de paquetes (lorasim.recepcion) y se calculan PDR, energía por bit
   útil, muestras entregadas, huecos por pérdidas y latencia.
3. Muestra ampliada: repite los tamaños y, con una muestra por paquete, la
   campaña con la muestra ampliada (simulacion.bits_por_muestra_ampliada), con
   las mismas semillas, para ver qué cambia cuando la muestra crece.

Supuestos:
- Cada nodo toma una muestra por período T_s (trafico.periodo_s) y transmite un
  paquete cada K T_s con las K últimas muestras. La cantidad de información
  generada no depende de K.
- El formato C viaja por el enlace LoRa con el header del formato A: en el aire
  es idéntico a A y sólo cambia el paquete que reconstruye la gateway. Por eso
  la campaña simula A, B y M.
- Todos los formatos viajan con la pila del escenario (LoRaWAN: 13 B más en el
  payload PHY).
- Las repeticiones se multiplican por K para simular una cantidad de paquetes
  parecida en todos los casos.

Escribe resultados/paquetizacion_*.csv, resultados/<escenario>/paquetizacion_metricas*.csv,
resultados/paquetizacion.pdf y, para la memoria, resultados/tablas/tabla_paquetes_*.tex,
resultados/tablas/valores_paquetes.tex y resultados/figuras/paquetizacion.pdf.

Uso (desde la raíz del repositorio):
    python simulador/scripts/comparacion_paquetes.py
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import campania_escenarios as campania  # noqa: E402  (módulo de este mismo directorio)
import tablas_escenarios  # noqa: E402
import tablas_paquetes  # noqa: E402
from lorasim import enlace, lora_phy, metricas, normativa, recepcion  # noqa: E402
from lorasim.config import FORMATOS, Escenario, cargar_escenario, metadatos_ejecucion  # noqa: E402

DIR_RESULTADOS = campania.DIR_RESULTADOS
# Formatos que se simulan: C es igual a A en el enlace LoRa.
FORMATOS_EN_AIRE = ("A", "B", "M")
COLOR_FORMATO = {"A": campania.COLOR_SERIE[0], "B": campania.COLOR_SERIE[1], "M": campania.COLOR_SERIE[2]}
MARCADOR_FORMATO = {"A": "o", "B": "s", "M": "^"}
NOMBRE_ESCENARIO = {"A": "terrestre", "B": "dron", "C": "globo", "D": "satélite"}
# Distingue las semillas de esta comparación de las de campania_escenarios.py.
SEMILLA_PAQUETES = 7


def con_muestra(esc: Escenario, bits_por_muestra: int) -> Escenario:
    """Escenario con otro tamaño de muestra."""
    return replace(esc, paquete=replace(esc.paquete, bits_por_muestra=bits_por_muestra))


def con_paquete(esc: Escenario, formato: str, n_muestras: int) -> Escenario:
    """Escenario con otro formato y K muestras por paquete; el paquete sale cada K períodos de muestreo."""
    return replace(
        esc,
        paquete=replace(esc.paquete, formato=formato, n_muestras=n_muestras),
        trafico=replace(esc.trafico, periodo_s=n_muestras * esc.trafico.periodo_s),
    )


# --- Tamaños ------------------------------------------------------------------------


def tabla_formatos(esc: Escenario) -> list[dict]:
    """Header de cada formato en el enlace LoRa y a la salida de la gateway."""
    filas = []
    for nombre in FORMATOS:
        fmt = replace(esc.paquete, formato=nombre).formato_paquete()
        filas.append(
            {
                "formato": nombre,
                "campos_header": " + ".join(f"{c.nombre} ({c.bits})" for c in fmt.header),
                "bits_header": fmt.bits_header,
                "bytes_header": fmt.bytes_header,
                "campos_header_gateway": " + ".join(f"{c.nombre} ({c.bits})" for c in (fmt.header_gateway or fmt.header)),
                "bytes_header_gateway": fmt.bytes_header_gateway,
            }
        )
    return filas


def tabla_tamanos(esc: Escenario) -> list[dict]:
    """Payload, eficiencia, tiempo en aire y energía por muestra de cada formato, K y SF."""
    filas = []
    for nombre in FORMATOS:
        for k in esc.simulacion.n_muestras_barrido:
            paquete = replace(esc.paquete, formato=nombre, n_muestras=k)
            fmt = paquete.formato_paquete()
            fila = {
                "formato": nombre,
                "n_muestras": k,
                "payload_bytes": paquete.bytes_totales,
                "payload_gateway_bytes": fmt.bytes_totales_gateway(k, paquete.bytes_por_muestra),
                "eficiencia": fmt.eficiencia(k, paquete.bytes_por_muestra),
            }
            for sf in esc.barrido.sfs:
                cfg = esc.con_sf(sf)
                t_aire = lora_phy.tiempo_en_aire(cfg, paquete.bytes_totales)
                fila[f"t_aire_sf{sf}_ms"] = t_aire * 1e3
                fila[f"admisible_sf{sf}"] = int(t_aire <= esc.barrido.dwell_max_s)
                fila[f"energia_muestra_sf{sf}_mj"] = enlace.energia_por_paquete_j(cfg, paquete.bytes_totales, esc.energia) / k * 1e3
            filas.append(fila)
    return filas


def muestras_maximas(esc: Escenario) -> list[dict]:
    """Mayor K por formato y SF con tiempo en aire dentro de la permanencia máxima."""
    filas = []
    for nombre in FORMATOS:
        fmt = replace(esc.paquete, formato=nombre).formato_paquete()
        fila = {"formato": nombre}
        for sf in esc.barrido.sfs:
            payload_max = lora_phy.payload_maximo_por_dwell(esc.con_sf(sf), esc.barrido.dwell_max_s)
            fila[f"payload_max_sf{sf}"] = -1 if payload_max is None else payload_max
            fila[f"k_max_sf{sf}"] = 0 if payload_max is None else fmt.muestras_maximas(esc.paquete.bytes_por_muestra, payload_max)
        filas.append(fila)
    return filas


# --- Campaña ------------------------------------------------------------------------


def correr_caso(esc: Escenario, formato: str, k: int, sf: int) -> dict | None:
    """Métricas de un caso, o None si el paquete no respeta la permanencia máxima con ese SF."""
    caso = replace(con_paquete(esc, formato, k), lora=esc.con_sf(sf))
    if not normativa.cumple_permanencia(caso, sf):
        return None
    repeticiones = esc.simulacion.repeticiones * k
    # La semilla no depende del formato: A, B y M se comparan con las mismas posiciones, tráfico y shadowing.
    corridas = [recepcion.simular(caso, np.random.default_rng([esc.semilla, SEMILLA_PAQUETES, k, sf, r])) for r in range(repeticiones)]
    resumen = metricas.resumir(corridas, esc.energia, caso.paquete.bits_utiles)
    periodo_paquete = caso.trafico.periodo_s
    fila = {
        "escenario": esc.nombre,
        "formato": formato,
        "n_muestras": k,
        "sf": sf,
        "payload_bytes": caso.paquete.bytes_totales,
        "t_aire_ms": normativa.tiempo_en_aire_s(caso, sf) * 1e3,
        "periodo_paquete_s": periodo_paquete,
        **resumen,
        # Cada paquete recibido entrega K muestras.
        "muestras_entregadas_por_corrida": k * resumen["n_rx"] / repeticiones,
        "muestras_generadas_por_corrida": k * resumen["n_tx"] / repeticiones,
        "energia_por_muestra_j": resumen["energia_bit_util_j"] * esc.paquete.bits_por_muestra,
        # Una racha de n paquetes perdidos deja un hueco de n K T_s en la serie de mediciones.
        "hueco_medio_s": resumen["racha_perdida_media"] * periodo_paquete,
        "hueco_max_s": resumen["racha_perdida_max"] * periodo_paquete,
        # Espera media de una muestra hasta que se transmite su paquete: (K - 1) T_s / 2.
        "latencia_media_s": (k - 1) * esc.trafico.periodo_s / 2,
    }
    return fila


def correr_escenario(ruta_config: Path, ampliada: bool = False) -> dict:
    """Campaña de un escenario; con ampliada, la muestra ampliada y sólo K = 1."""
    inicio = time.perf_counter()
    esc = cargar_escenario(ruta_config)
    faltas = normativa.incumplimientos(esc)
    if faltas:
        raise SystemExit(f"Escenario {esc.nombre}: no cumple la normativa:\n  " + "\n  ".join(faltas))
    if ampliada:
        esc = con_muestra(esc, esc.simulacion.bits_por_muestra_ampliada)
    ks = (1,) if ampliada else esc.simulacion.n_muestras_barrido
    filas = []
    for formato in FORMATOS_EN_AIRE:
        for k in ks:
            for sf in normativa.sfs_admisibles(con_paquete(esc, formato, k)):
                filas.append(correr_caso(esc, formato, k, sf))
    dir_res = DIR_RESULTADOS / esc.nombre
    dir_res.mkdir(parents=True, exist_ok=True)
    archivo = "paquetizacion_metricas_ampliada.csv" if ampliada else "paquetizacion_metricas.csv"
    campania.guardar_filas(dir_res / archivo, filas)
    meta = metadatos_ejecucion(esc)
    meta["archivo_config"] = Path(esc.origen).resolve().relative_to(RAIZ).as_posix()
    meta["bits_por_muestra"] = esc.paquete.bits_por_muestra
    meta["tiempo_de_corrida_s"] = round(time.perf_counter() - inicio, 1)
    print(f"Escenario {esc.nombre}: {len(filas)} casos en {dir_res.relative_to(RAIZ).as_posix()}/{archivo} ({meta['tiempo_de_corrida_s']} s)")
    return {"esc": esc, "filas": filas, "meta": meta}


def sfs_a_mostrar(resultado: dict) -> list[int]:
    """SF de referencia del escenario y, si con él sólo entra un valor de K, también el SF anterior.

    Cuenta los K admisibles con el formato de referencia del escenario.
    """
    esc, filas = resultado["esc"], resultado["filas"]
    ref = esc.lora.sf
    ks = {f["n_muestras"] for f in filas if f["sf"] == ref and f["formato"] == esc.paquete.formato}
    return [ref] if len(ks) > 1 else [ref - 1, ref]


# --- Figura -------------------------------------------------------------------------


def figura(resultados: list[dict], ruta: Path) -> None:
    """Energía por bit útil en función de K para los formatos A, B y M, un panel por escenario.

    Si con el SF de referencia entra una sola muestra (el satélite), se dibuja el SF anterior, que admite
    varios K, y el de referencia queda como una línea de referencia rotulada en el gráfico. El satélite va
    en mJ/bit, como en el texto; los demás, en µJ/bit.
    """
    fig, ejes = plt.subplots(2, 2, figsize=(6.6, 5.0))
    for ax, r in zip(ejes.flat, resultados):
        esc = r["esc"]
        letra = tablas_escenarios.letra(r)
        sfs = sfs_a_mostrar(r)
        escala, unidad = (1e3, "mJ/bit") if len(sfs) > 1 else (1e6, "µJ/bit")
        sf_curva, sf_ref = min(sfs), esc.lora.sf

        def serie(formato: str, sf: int) -> dict[int, float]:
            sel = sorted((f for f in r["filas"] if f["formato"] == formato and f["sf"] == sf), key=lambda f: f["n_muestras"])
            return {f["n_muestras"]: f["energia_bit_util_j"] * escala for f in sel if math.isfinite(f["energia_bit_util_j"])}

        for formato in FORMATOS_EN_AIRE:
            s = serie(formato, sf_curva)
            ax.plot(list(s), list(s.values()), color=COLOR_FORMATO[formato], marker=MARCADOR_FORMATO[formato], label=f"Formato {formato}")
        titulo = f"Escenario {letra} ({NOMBRE_ESCENARIO[letra]}): SF{sf_curva}"
        if sf_ref != sf_curva:
            ref = {f: e for f in FORMATOS_EN_AIRE for e in serie(f, sf_ref).values()}
            e_ref = max(ref.values())
            ax.axhline(e_ref, color="0.35", lw=1.5, ls=(0, (6, 4)))
            con = " y ".join(sorted(ref))
            ax.text(max(esc.simulacion.n_muestras_barrido) * 1.2, e_ref * 1.03, f"SF{sf_ref}, una muestra ({con}): {e_ref:.2f} {unidad}",
                    fontsize=7, ha="right", va="bottom", color="0.25")
        ax.set_title(titulo, fontsize=8, loc="left")
        if ax in list(ejes[1]):
            ax.set_xlabel("Muestras por paquete $K$", fontsize=8)
        ax.set_ylabel(f"Energía por bit útil [{unidad}]", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(esc.simulacion.n_muestras_barrido, [str(v) for v in esc.simulacion.n_muestras_barrido])
        ax.set_xlim(min(esc.simulacion.n_muestras_barrido) / 1.3, max(esc.simulacion.n_muestras_barrido) * 1.3)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=2.0, h_pad=1.2)
    fig.legend(*ejes[0, 0].get_legend_handles_labels(), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    resultados = [correr_escenario(ruta) for ruta in campania.CONFIGS_POR_DEFECTO]
    resultados_ampl = [correr_escenario(ruta, ampliada=True) for ruta in campania.CONFIGS_POR_DEFECTO]
    esc0 = resultados[0]["esc"]  # el paquete, LoRa y la energía son comunes a los cuatro escenarios
    esc0_ampl = resultados_ampl[0]["esc"]
    formatos, tamanos, maximos = tabla_formatos(esc0), tabla_tamanos(esc0), muestras_maximas(esc0)
    tamanos_ampl, maximos_ampl = tabla_tamanos(esc0_ampl), muestras_maximas(esc0_ampl)
    campania.guardar_filas(DIR_RESULTADOS / "paquetizacion_formatos.csv", formatos)
    campania.guardar_filas(DIR_RESULTADOS / "paquetizacion_tamanos.csv", tamanos)
    campania.guardar_filas(DIR_RESULTADOS / "paquetizacion_muestras_maximas.csv", maximos)
    campania.guardar_filas(DIR_RESULTADOS / "paquetizacion_tamanos_ampliada.csv", tamanos_ampl)
    campania.guardar_filas(DIR_RESULTADOS / "paquetizacion_muestras_maximas_ampliada.csv", maximos_ampl)
    figura(resultados, DIR_RESULTADOS / "paquetizacion.pdf")
    meta = {
        "script": Path(__file__).resolve().relative_to(RAIZ).as_posix(),
        "semillas": f"numpy.random.default_rng([semilla, {SEMILLA_PAQUETES}, K, sf, repeticion]), iguales para los formatos A, B y M",
        "repeticiones": "repeticiones del escenario multiplicadas por K",
        "escenarios": [r["meta"] for r in resultados],
        "escenarios_muestra_ampliada": [r["meta"] for r in resultados_ampl],
    }
    (DIR_RESULTADOS / "paquetizacion_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sfs_por_escenario = {r["esc"].nombre: sfs_a_mostrar(r) for r in resultados}
    tablas_paquetes.escribir(resultados, esc0, tamanos, maximos, sfs_por_escenario, campania.DIR_TABLAS)
    tablas_paquetes.escribir_muestras(
        resultados, resultados_ampl, esc0, esc0_ampl, tamanos, maximos, tamanos_ampl, maximos_ampl, campania.DIR_TABLAS
    )
    tablas_paquetes.escribir_tabla_variables(campania.DIR_TABLAS)
    campania.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DIR_RESULTADOS / "paquetizacion.pdf", campania.DIR_FIGURAS / "paquetizacion.pdf")
    print(f"Tablas de tamaños y figura en {DIR_RESULTADOS.relative_to(RAIZ).as_posix()}/paquetizacion_*; tablas y figura en resultados/figuras/ y resultados/tablas/")


if __name__ == "__main__":
    main()

"""Análisis de sensibilidad de los escenarios de gateway.

Para cada escenario se cambia un parámetro por vez alrededor de su configuración
de referencia y se repite la campaña de paquetes con el SF de referencia. Las
variaciones se leen de simulador/configs/sensibilidad.toml:

  margen de enlace   desplazamiento en dB; equivale a cambiar pérdidas adicionales,
                     ganancia de antena, potencia, figura de ruido o margen requerido
  período            período de muestreo y transmisión
  shadowing          desvío sigma
  elevación mínima   sólo en los escenarios que definen una
  Doppler            referencia de frecuencia y criterio de deriva (AN1200.80)
  antena del nodo    diagrama de un dipolo vertical en función de la elevación
  captura            umbral gamma_cap, con la mayor carga del barrido de nodos

Cada variante usa las mismas semillas que la referencia (las de
campania_escenarios.py), de modo que las diferencias se deben al parámetro y
la fila de referencia coincide con la campaña de escenarios.

Escribe resultados/<escenario>/sensibilidad.csv, resultados/sensibilidad_captura.csv,
resultados/sensibilidad.pdf y, para la memoria, resultados/tablas/tabla_sensibilidad*.tex,
resultados/tablas/valores_sensibilidad.tex y resultados/figuras/sensibilidad.pdf.

Uso (desde la raíz del repositorio):
    python simulador/scripts/sensibilidad_escenarios.py
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "simulador"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import campania_escenarios as campania  # noqa: E402  (módulo de este mismo directorio)
import tablas_escenarios  # noqa: E402
import tablas_sensibilidad  # noqa: E402
from lorasim import normativa, trafico  # noqa: E402
from lorasim.config import Escenario, cargar_escenario, metadatos_ejecucion, sha256_texto  # noqa: E402

CONFIG_SENSIBILIDAD = campania.DIR_CONFIGS / "sensibilidad.toml"
DIR_RESULTADOS = campania.DIR_RESULTADOS
CRITERIOS = {"paquete": "deriva por paquete", "simbolo": "deriva por símbolo"}
DIAGRAMAS = {"dipolo_vertical": "Dipolo vertical en el nodo"}


def variantes(esc: Escenario, definicion: dict) -> list[dict]:
    """Variantes de un escenario: una fila por variación, con el escenario modificado o None.

    escenario=None indica que la variación no corresponde a este escenario
    (por ejemplo, la elevación mínima con gateway fija). es_referencia marca la
    fila cuya configuración coincide con la del escenario.
    """
    var = definicion["variaciones"]
    filas = [{"grupo": "referencia", "clave": "referencia", "etiqueta": "Referencia", "escenario": esc, "es_referencia": True}]

    def agregar(grupo: str, clave: str, etiqueta: str, modificado: Escenario | None) -> None:
        filas.append(
            {"grupo": grupo, "clave": clave, "etiqueta": etiqueta, "escenario": modificado, "es_referencia": modificado == esc}
        )

    for delta in var["margen_db"]:
        radio = replace(esc.radio, perdidas_misc_db=esc.radio.perdidas_misc_db - delta)
        agregar("margen", f"margen_{delta:+g}", f"Margen {delta:+g} dB".replace("-", "$-$"), replace(esc, radio=radio))
    for periodo in var["periodo_s"]:
        agregar("periodo", f"periodo_{periodo:g}", f"Período de {periodo / 60:g} min", replace(esc, trafico=replace(esc.trafico, periodo_s=periodo)))
    for delta in var["sigma_db"]:
        sigma = max(esc.propagacion.sigma_shadowing_db + delta, 0.0)
        agregar("sigma", f"sigma_{delta:+g}", f"Shadowing {delta:+g} dB".replace("-", "$-$"), replace(esc, propagacion=esc.con_propagacion(sigma_shadowing_db=sigma)))
    for elevacion in var["elevacion_min_deg"]:
        aplica = esc.recepcion.elevacion_min_deg > 0
        modificado = replace(esc, recepcion=replace(esc.recepcion, elevacion_min_deg=elevacion)) if aplica else None
        agregar("elevacion", f"elevacion_{elevacion:g}", f"Elevación mínima de {elevacion:g}°", modificado)
    for referencia in definicion["referencia_frecuencia"]:
        for criterio in var["criterio_deriva"]:
            recepcion_mod = replace(esc.recepcion, ppm_tx=referencia["ppm_tx"], ppm_rx=referencia["ppm_rx"], criterio_deriva=criterio)
            agregar(
                "doppler", f"doppler_{referencia['nombre'].lower()}_{criterio}", f"{referencia['nombre']}, {CRITERIOS[criterio]}",
                replace(esc, recepcion=recepcion_mod),
            )
    for diagrama in var.get("diagrama_nodo", []):
        agregar("antena", f"antena_{diagrama}", DIAGRAMAS[diagrama], replace(esc, radio=replace(esc.radio, diagrama_nodo=diagrama)))
    return filas


def correr_escenario(ruta_config: Path, definicion: dict) -> dict:
    inicio = time.perf_counter()
    esc = cargar_escenario(ruta_config)
    sf, repeticiones = esc.lora.sf, esc.simulacion.repeticiones
    filas = []
    for variante in variantes(esc, definicion):
        fila = {"escenario": esc.nombre, "grupo": variante["grupo"], "clave": variante["clave"], "etiqueta": variante["etiqueta"]}
        fila["aplica"] = int(variante["escenario"] is not None)
        fila["es_referencia"] = int(variante["es_referencia"])
        if variante["escenario"] is not None:
            caso = variante["escenario"]
            fila.update(campania.fila_metricas(caso, campania.correr(caso, caso.trafico.n_nodos, (sf,), repeticiones)))
        filas.append(fila)
    referencia = filas[0]
    for fila in filas:
        if fila["aplica"]:
            fila["delta_pdr"] = fila["pdr"] - referencia["pdr"]
            fila["razon_energia_bit_util"] = fila["energia_bit_util_j"] / referencia["energia_bit_util_j"]

    # Captura co-SF: sólo importa con carga alta, así que se evalúa con el mayor N del barrido de nodos.
    captura = []
    if esc.simulacion.n_nodos_barrido:
        n = max(esc.simulacion.n_nodos_barrido)
        rep_carga = max(1, math.ceil(repeticiones * esc.trafico.n_nodos / n))
        g = trafico.carga_ofrecida(n, normativa.tiempo_en_aire_s(esc, sf), esc.trafico.periodo_s, esc.trafico.n_canales)
        for gamma in [esc.interferencia.gamma_cap_db, *definicion["variaciones"]["gamma_cap_db"]]:
            caso = replace(esc, interferencia=replace(esc.interferencia, gamma_cap_db=gamma))
            fila = {"escenario": esc.nombre, "n_nodos": n, "gamma_cap_db": gamma, "carga_g_analitica": g, "p_exito_aloha": float(trafico.prob_exito_aloha(g))}
            fila.update(campania.fila_metricas(caso, campania.correr(caso, n, (sf,), rep_carga)))
            captura.append(fila)

    dir_res = DIR_RESULTADOS / esc.nombre
    dir_res.mkdir(parents=True, exist_ok=True)
    campania.guardar_filas(dir_res / "sensibilidad.csv", filas)
    meta = metadatos_ejecucion(esc)
    meta["archivo_config"] = Path(esc.origen).resolve().relative_to(RAIZ).as_posix()
    meta["tiempo_de_corrida_s"] = round(time.perf_counter() - inicio, 1)
    print(f"Escenario {esc.nombre}: {sum(f['aplica'] for f in filas)} casos en {dir_res.relative_to(RAIZ).as_posix()}/sensibilidad.csv ({meta['tiempo_de_corrida_s']} s)")
    return {"esc": esc, "filas": filas, "captura": captura, "meta": meta}


def figura(resultados: list[dict], ruta: Path) -> None:
    """PDR de cada variante frente a la referencia, un panel por escenario."""
    etiquetas = [f["etiqueta"].replace("$-$", "−") for f in resultados[0]["filas"][1:]]
    posiciones = list(range(len(etiquetas), 0, -1))
    fig, ejes = plt.subplots(1, len(resultados), figsize=(6.6, 4.0), sharey=True)
    for ax, r in zip(ejes, resultados):
        referencia = r["filas"][0]["pdr"]
        for y, fila in zip(posiciones, r["filas"][1:]):
            if not fila["aplica"]:
                continue
            # Barra fina desde la referencia hasta el valor de la variante, con un punto en el extremo.
            ax.plot([referencia, fila["pdr"]], [y, y], color=campania.COLOR_SERIE[0], lw=2.0, solid_capstyle="butt")
            ax.plot(fila["pdr"], y, marker="o", ms=3.5, color=campania.COLOR_SERIE[0])
        ax.axvline(referencia, color=campania.TINTA_SECUNDARIA, lw=0.8, ls="--")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_title(f"{tablas_escenarios.letra(r)}: ref. {referencia:.2f}", fontsize=8, loc="left")
        ax.set_xlabel("PDR", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(False, axis="y")
    ejes[0].set_yticks(posiciones, etiquetas, fontsize=7)
    fig.tight_layout()
    fig.savefig(ruta, metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    contenido = CONFIG_SENSIBILIDAD.read_bytes()
    definicion = tomllib.loads(contenido.decode("utf-8"))
    resultados = [correr_escenario(ruta, definicion) for ruta in campania.CONFIGS_POR_DEFECTO]
    captura = [fila for r in resultados for fila in r["captura"]]
    campania.guardar_filas(DIR_RESULTADOS / "sensibilidad_captura.csv", captura)
    figura(resultados, DIR_RESULTADOS / "sensibilidad.pdf")
    meta = {
        "script": Path(__file__).resolve().relative_to(RAIZ).as_posix(),
        "archivo_variaciones": CONFIG_SENSIBILIDAD.relative_to(RAIZ).as_posix(),
        "sha256_variaciones": sha256_texto(contenido),
        "semillas": "las de campania_escenarios.py: numpy.random.default_rng([semilla, n_nodos, sf, repeticion])",
        "escenarios": [r["meta"] for r in resultados],
    }
    (DIR_RESULTADOS / "sensibilidad_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    tablas_sensibilidad.escribir(resultados, campania.DIR_TABLAS)
    campania.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DIR_RESULTADOS / "sensibilidad.pdf", campania.DIR_FIGURAS / "sensibilidad.pdf")
    print(f"Figura y tabla de captura en {DIR_RESULTADOS.relative_to(RAIZ).as_posix()}/sensibilidad*; tablas y figura en resultados/figuras/ y resultados/tablas/")


if __name__ == "__main__":
    main()

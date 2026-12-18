"""Pruebas de las métricas de campaña y de las verificaciones regulatorias."""

import math
import unittest
from dataclasses import replace

import numpy as np

from lorasim import enlace, metricas, normativa, recepcion, trafico
from lorasim.config import DistribucionNodos, ParametrosPaquete, ParametrosSimulacion
from lorasim.enlace import Radio
from lorasim.interferencia import ModeloInterferencia
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.propagacion import ModeloPropagacion
from lorasim.trafico import ParametrosTrafico

from .escenarios_prueba import PAQUETE_PRUEBA, escenario

T_AIRE_SF7_16B = 51.456e-3


def rng(semilla=1):
    return np.random.default_rng(semilla)


class MetricasTest(unittest.TestCase):
    def test_todo_recibido(self):
        # 5 nodos sin jitter durante 10 períodos: 50 paquetes de 51.456 ms en 64 canales.
        esc = escenario(trafico=ParametrosTrafico(n_nodos=5, periodo_s=900.0, n_canales=64))
        r = metricas.resumir(recepcion.simular(esc, rng()), esc.energia, esc.paquete.bits_utiles)
        self.assertEqual((r["n_tx"], r["n_ventana"], r["n_rx"]), (50, 50, 50))
        self.assertEqual(r["pdr"], 1.0)
        self.assertEqual(r["pdr_ventana"], 1.0)
        # E_p = 3.3 V x 45 mA x 51.456 ms = 7.641 mJ; E_b = E_p / 91 bits = 83.97 uJ/bit.
        self.assertAlmostEqual(r["energia_paquete_j"], 7.641216e-3, places=9)
        self.assertAlmostEqual(r["energia_bit_util_j"], 7.641216e-3 / 91, places=12)
        # Ocupación = carga ofrecida G = N T_air / (T_s N_ch).
        g = trafico.carga_ofrecida(5, T_AIRE_SF7_16B, 900.0, 64)
        self.assertAlmostEqual(r["carga_ofrecida"], g, places=12)
        self.assertAlmostEqual(r["ocupacion_canal"], g, places=12)
        # Goodput = 91 bits x 50 paquetes / 9000 s.
        self.assertAlmostEqual(r["goodput_bps"], 91 * 50 / 9000.0)
        self.assertAlmostEqual(r["permanencia_max_s"], T_AIRE_SF7_16B)

    def test_energia_por_bit_util_es_la_de_la_memoria(self):
        # E_b = E_p / (b_u PDR), con PDR < 1 por el shadowing.
        esc = escenario(
            propagacion=ModeloPropagacion(sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(centro_x_m=7000.0),
            trafico=ParametrosTrafico(n_nodos=50, periodo_s=900.0, n_canales=100_000),
        )
        r = metricas.resumir(recepcion.simular(esc, rng(3)), esc.energia, esc.paquete.bits_utiles)
        e_p = enlace.energia_por_paquete_j(esc.lora, esc.paquete.bytes_totales, esc.energia)
        self.assertTrue(0.4 < r["pdr"] < 0.9)
        self.assertAlmostEqual(r["energia_bit_util_j"], e_p / (esc.paquete.bits_utiles * r["pdr"]), places=12)
        self.assertAlmostEqual(r["pdr"] + r["perdida_sensibilidad"], 1.0)
        self.assertAlmostEqual(r["pdr_ic95"], 1.959964 * math.sqrt(r["pdr"] * (1 - r["pdr"]) / r["n_tx"]))

    def test_las_perdidas_y_el_pdr_suman_uno(self):
        esc = escenario(
            propagacion=ModeloPropagacion(sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(largo_m=9900.0, centro_x_m=5050.0),
            trafico=ParametrosTrafico(n_nodos=100, periodo_s=10.0, jitter_s=10.0, n_canales=1),
            simulacion=ParametrosSimulacion(duracion_s=500.0),
        )
        r = metricas.resumir(recepcion.simular(esc, rng(4), sfs_nodos=(7, 9)), esc.energia, esc.paquete.bits_utiles)
        self.assertAlmostEqual(r["pdr"] + sum(r[f"perdida_{c}"] for c in recepcion.CAUSAS), 1.0)
        self.assertGreater(r["perdida_co_sf"], 0.05)
        self.assertGreater(r["perdida_inter_sf"], 0.0)
        self.assertLess(r["fraccion_sin_interferencia"], 0.9)

    def test_sin_entregas_la_energia_por_bit_es_infinita(self):
        esc = escenario(nodos=DistribucionNodos(centro_x_m=50_000.0))
        r = metricas.resumir(recepcion.simular(esc, rng()), esc.energia, esc.paquete.bits_utiles)
        self.assertEqual(r["pdr"], 0.0)
        self.assertEqual(r["energia_bit_util_j"], math.inf)
        self.assertEqual(r["goodput_bps"], 0.0)

    def test_las_repeticiones_se_acumulan(self):
        esc = escenario(
            propagacion=ModeloPropagacion(sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(centro_x_m=7000.0),
            trafico=ParametrosTrafico(n_nodos=20, periodo_s=900.0, n_canales=64),
        )
        a, b = recepcion.simular(esc, rng(1)), recepcion.simular(esc, rng(2))
        ra, rb, juntas = (metricas.resumir(c, esc.energia, 91) for c in (a, b, [a, b]))
        self.assertEqual(juntas["repeticiones"], 2)
        self.assertEqual(juntas["n_tx"], ra["n_tx"] + rb["n_tx"])
        self.assertEqual(juntas["n_rx"], ra["n_rx"] + rb["n_rx"])
        self.assertAlmostEqual(juntas["pdr"], (ra["n_rx"] + rb["n_rx"]) / (ra["n_tx"] + rb["n_tx"]))
        self.assertAlmostEqual(juntas["ocupacion_canal"], (ra["ocupacion_canal"] + rb["ocupacion_canal"]) / 2)
        self.assertAlmostEqual(juntas["paquetes_por_corrida"], juntas["n_rx"] / 2)
        with self.assertRaises(ValueError):
            metricas.resumir([], esc.energia, 91)

    def test_la_ocupacion_solo_cuenta_lo_que_llega_a_la_gateway(self):
        from lorasim.trayectorias import TrayectoriaGrilla

        # El dron vuela 40 s de los 100 s observados: llega el 40 % del tráfico.
        esc = escenario(
            propagacion=ModeloPropagacion(tipo="espacio_libre"),
            trayectoria=TrayectoriaGrilla(h_gw_m=60.0, v_m_s=10.0, largo_m=400.0, ancho_m=0.0, separacion_m=100.0),
            nodos=DistribucionNodos(),
            trafico=ParametrosTrafico(n_nodos=2000, periodo_s=100.0, n_canales=64),
            simulacion=ParametrosSimulacion(duracion_s=100.0),
        )
        r = metricas.resumir(recepcion.simular(esc, rng(5)), esc.energia, 91)
        self.assertAlmostEqual(r["ocupacion_canal"] / r["carga_ofrecida"], 0.4, delta=0.03)
        self.assertAlmostEqual(r["pdr_ventana"], r["n_rx"] / r["n_ventana"])
        # La energía gastada fuera de la ventana también se paga: E_b total > E_b en ventana.
        self.assertAlmostEqual(r["energia_bit_util_j"] / r["energia_bit_util_ventana_j"], 1 / r["fraccion_en_ventana"], places=9)


class PermanenciaMaximaTest(unittest.TestCase):
    def test_un_paquete(self):
        self.assertEqual(normativa.permanencia_maxima_s([5.0], 0.3, [0], [2]), 0.3)
        self.assertEqual(normativa.permanencia_maxima_s([], 0.3, [], []), 0.0)

    def test_mismo_nodo_y_canal_dentro_de_20_s(self):
        # Dos paquetes de 0.3 s separados 10 s en el mismo canal: 0.6 s en 20 s.
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 10.0], 0.3, [0, 0], [3, 3]), 0.6)
        # Tres dentro de 20 s.
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 8.0, 19.0], 0.3, [0, 0, 0], [3, 3, 3]), 0.9)
        # El tercero queda fuera del período del primero, pero dentro del período del segundo.
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 15.0, 30.0], 0.3, [0, 0, 0], [3, 3, 3]), 0.6)

    def test_no_se_suman_otro_canal_otro_nodo_ni_fuera_del_periodo(self):
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 10.0], 0.3, [0, 0], [3, 4]), 0.3)
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 10.0], 0.3, [0, 1], [3, 3]), 0.3)
        self.assertAlmostEqual(normativa.permanencia_maxima_s([0.0, 20.0], 0.3, [0, 0], [3, 3]), 0.3)

    def test_tiempos_en_aire_distintos_y_entrada_desordenada(self):
        t, t_aire = [12.0, 0.0, 5.0, 40.0], [0.1, 0.2, 0.3, 0.4]
        # Nodo 0, canal 1: paquetes en 0, 5 y 12 s (0.2 + 0.3 + 0.1); el de 40 s queda aparte.
        self.assertAlmostEqual(normativa.permanencia_maxima_s(t, t_aire, [0, 0, 0, 0], [1, 1, 1, 1]), 0.6)

    def test_trafico_periodico_con_jitter_cumple(self):
        # Período de 900 s y jitter de 30 s: dos paquetes de un nodo nunca distan menos de 870 s.
        esc = escenario(
            lora=ConfiguracionLoRa(sf=10),
            trafico=ParametrosTrafico(n_nodos=50, periodo_s=900.0, jitter_s=30.0, n_canales=64),
            simulacion=ParametrosSimulacion(duracion_s=90_000.0),
        )
        c = recepcion.simular(esc, rng(6))
        maximo = normativa.permanencia_maxima_s(c.t_s, c.t_aire_s, c.nodo, c.canal)
        self.assertAlmostEqual(maximo, 329.728e-3)
        self.assertLessEqual(maximo, normativa.PERMANENCIA_MAX_S)


class IncumplimientosTest(unittest.TestCase):
    def test_escenario_valido(self):
        self.assertEqual(normativa.incumplimientos(escenario()), [])
        self.assertEqual(normativa.sfs_admisibles(escenario()), (7, 8, 9, 10))

    def test_tiempo_en_aire(self):
        # 16 B: SF10 = 329.7 ms (cumple), SF11 = 659.5 ms y SF12 = 1318.9 ms (no cumplen).
        esc = escenario()
        self.assertAlmostEqual(normativa.tiempo_en_aire_s(esc, 10), 329.728e-3)
        self.assertTrue(normativa.cumple_permanencia(esc, 10))
        self.assertFalse(normativa.cumple_permanencia(esc, 11))
        faltas = normativa.incumplimientos(esc, (10, 11, 12))
        self.assertEqual(len(faltas), 2)
        self.assertIn("SF11", faltas[0])
        self.assertIn("SF12", faltas[1])

    def test_el_payload_decide_el_sf_maximo(self):
        # Dos muestras (27 B) ya no entran en SF10: SF10 admite 24 B como máximo con 400 ms.
        esc = escenario(paquete=replace(PAQUETE_PRUEBA, n_muestras=2))
        self.assertEqual(esc.paquete.bytes_totales, 27)
        self.assertEqual(normativa.sfs_admisibles(esc), (7, 8, 9))

    def test_dwell_del_escenario_no_puede_superar_la_norma(self):
        esc = escenario()
        esc = replace(esc, barrido=replace(esc.barrido, dwell_max_s=1.0))
        self.assertIn("dwell_max_s", normativa.incumplimientos(esc)[0])

    def test_un_solo_canal_queda_en_menos_7_dbm(self):
        # 14 dBm + 2.15 dBi en un canal fijo no encuadra (RS-06).
        fijo = escenario(trafico=ParametrosTrafico(n_canales=1))
        self.assertIn("un solo canal", normativa.incumplimientos(fijo)[0])
        baja = escenario(trafico=ParametrosTrafico(n_canales=1), radio=Radio(pt_dbm=-9.15))
        self.assertEqual(normativa.incumplimientos(baja), [])

    def test_categoria_y_periodo_de_permanencia(self):
        self.assertEqual([normativa.categoria(n) for n in (1, 2, 8, 49, 50, 64)],
                         ["otros", "hibrido", "hibrido", "hibrido", "salto", "salto"])
        # Híbrido: 0.4 s por la cantidad de canales; salto: 20 s.
        self.assertAlmostEqual(normativa.periodo_permanencia_s(8), 3.2)
        self.assertEqual(normativa.periodo_permanencia_s(64), 20.0)

    def test_sistema_hibrido_limitado_por_densidad(self):
        # 8 dBm en 3 kHz con 125 kHz: 8 + 10 log10(125/3) = 24.2 dBm conducidos.
        self.assertAlmostEqual(normativa.potencia_maxima_hibrido_dbm(125e3), 8 + 10 * math.log10(125 / 3), places=9)
        # Con 500 kHz la densidad permitiría 30.2 dBm, pero manda el límite de 1 W.
        self.assertEqual(normativa.potencia_maxima_hibrido_dbm(500e3), 30.0)
        ocho = ParametrosTrafico(n_canales=8)
        self.assertEqual(normativa.incumplimientos(escenario(trafico=ocho, radio=Radio(pt_dbm=22.0))), [])
        faltas = normativa.incumplimientos(escenario(trafico=ocho, radio=Radio(pt_dbm=25.0)))
        self.assertEqual(len(faltas), 1)
        self.assertIn("híbrido", faltas[0])

    def test_limites_de_potencia_con_salto(self):
        self.assertEqual(normativa.incumplimientos(escenario(radio=Radio(pt_dbm=30.0))), [])
        self.assertEqual(len(normativa.incumplimientos(escenario(radio=Radio(pt_dbm=30.5)))), 1)
        # Antena de 8 dBi: el máximo baja 2 dB, a 28 dBm.
        self.assertEqual(normativa.incumplimientos(escenario(radio=Radio(pt_dbm=28.0, gt_dbi=8.0))), [])
        # Con 28.5 dBm se exceden la potencia (28 dBm) y la PIRE (36.5 > 36 dBm).
        self.assertEqual(len(normativa.incumplimientos(escenario(radio=Radio(pt_dbm=28.5, gt_dbi=8.0)))), 2)


class InterferenciaComoMetricaTest(unittest.TestCase):
    def test_fraccion_sin_interferencia_frente_a_aloha(self):
        esc = escenario(
            interferencia=ModeloInterferencia(nivel=1),
            trafico=ParametrosTrafico(n_nodos=100, periodo_s=10.0, jitter_s=10.0, n_canales=4),
            simulacion=ParametrosSimulacion(duracion_s=2000.0),
        )
        r = metricas.resumir(recepcion.simular(esc, rng(7)), esc.energia, 91)
        g = trafico.carga_ofrecida(100, T_AIRE_SF7_16B, 10.0, 4)
        self.assertAlmostEqual(r["carga_ofrecida"], g, delta=0.01 * g)
        self.assertAlmostEqual(r["fraccion_sin_interferencia"], float(trafico.prob_exito_aloha(g)), delta=0.02)
        self.assertAlmostEqual(r["pdr"], r["fraccion_sin_interferencia"])


class RachasPerdidasTest(unittest.TestCase):
    def campania(self, nodo, recibido, en_ventana=None):
        """Campaña armada a mano: sólo importan el nodo, el orden temporal y el resultado de cada paquete."""
        base = recepcion.simular(escenario(), rng())
        n = len(nodo)
        recibido = np.array(recibido, dtype=bool)
        return replace(
            base,
            t_s=np.arange(n, dtype=float) * 900.0,
            nodo=np.array(nodo),
            canal=np.zeros(n, dtype=int),
            t_aire_s=np.full(n, T_AIRE_SF7_16B),
            llega=np.ones(n, dtype=bool),
            cumple_interferencia=np.ones(n, dtype=bool),
            recibido=recibido,
            rssi_dbm=np.full(n, -100.0),
            snr_db=np.full(n, 10.0),
            causa=np.where(recibido, "", "sensibilidad"),
            en_ventana=np.ones(n, dtype=bool) if en_ventana is None else np.array(en_ventana, dtype=bool),
        )

    def test_rachas_por_nodo(self):
        # Nodo 0: recibido, perdido, perdido, recibido -> una racha de 2.
        # Nodo 1: perdido, recibido, perdido -> dos rachas de 1.
        c = self.campania([0, 0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 1, 0])
        self.assertEqual(sorted(metricas.rachas_perdidas(c)), [1, 1, 2])

    def test_las_rachas_no_cruzan_de_un_nodo_a_otro(self):
        # El último paquete del nodo 0 y el primero del nodo 1 se pierden: son dos rachas de 1, no una de 2.
        c = self.campania([0, 0, 1, 1], [1, 0, 0, 1])
        self.assertEqual(sorted(metricas.rachas_perdidas(c)), [1, 1])

    def test_paquetes_intercalados_en_el_tiempo(self):
        # Los paquetes de los dos nodos se alternan; cada nodo pierde dos seguidos.
        c = self.campania([0, 1, 0, 1, 0, 1], [0, 1, 0, 0, 1, 0])
        self.assertEqual(sorted(metricas.rachas_perdidas(c)), [2, 2])

    def test_solo_cuentan_los_paquetes_dentro_de_la_ventana(self):
        # El segundo paquete está fuera de la ventana: quedan recibido, perdido, recibido.
        c = self.campania([0, 0, 0, 0], [1, 0, 0, 1], en_ventana=[1, 0, 1, 1])
        self.assertEqual(list(metricas.rachas_perdidas(c)), [1])
        vacia = self.campania([0, 0], [0, 0], en_ventana=[0, 0])
        self.assertEqual(len(metricas.rachas_perdidas(vacia)), 0)

    def test_resumen(self):
        c = self.campania([0, 0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 1, 0])
        r = metricas.resumir(c, escenario().energia, 91)
        self.assertAlmostEqual(r["racha_perdida_media"], 4 / 3)
        self.assertEqual(r["racha_perdida_max"], 2)
        sin_perdidas = metricas.resumir(self.campania([0, 0], [1, 1]), escenario().energia, 91)
        self.assertTrue(math.isnan(sin_perdidas["racha_perdida_media"]))
        self.assertEqual(sin_perdidas["racha_perdida_max"], 0)


if __name__ == "__main__":
    unittest.main()

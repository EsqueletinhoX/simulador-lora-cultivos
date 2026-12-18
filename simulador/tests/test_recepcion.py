"""Pruebas de la cadena de recepción: trayectoria -> enlace -> tráfico -> interferencia.

Cada prueba contrasta la cadena completa con una referencia de uno de los
módulos que conecta: el link budget del baseline, las expresiones de ALOHA del
módulo de tráfico, la ventana analítica y el presupuesto de Doppler.
"""

import math
import unittest
from dataclasses import replace

import numpy as np

from lorasim import enlace, geometria, lora_phy, recepcion, trafico
from lorasim.config import DistribucionNodos, ParametrosRecepcion, ParametrosSimulacion
from lorasim.enlace import Geometria, Radio
from lorasim.interferencia import ModeloInterferencia
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.propagacion import ModeloPropagacion
from lorasim.trafico import ParametrosTrafico
from lorasim.trayectorias import TrayectoriaCircular, TrayectoriaGrilla, TrayectoriaRecta

from .escenarios_prueba import escenario

T_AIRE_SF7_16B = 51.456e-3  # (8 + 4.25 + 38) símbolos de 1.024 ms


def rng(semilla=1):
    return np.random.default_rng(semilla)


class EnlaceCinematicaTest(unittest.TestCase):
    def test_gateway_estatica_reproduce_el_link_budget_del_baseline(self):
        cfg, radio, geo, prop = ConfiguracionLoRa(sf=9), Radio(), Geometria(), ModeloPropagacion(tipo="dos_rayos")
        d = np.array([50.0, 400.0, 3000.0])
        base = enlace.evaluar_enlace(d, cfg, radio, geo, prop)
        for i, d_i in enumerate(d):
            cin = TrayectoriaRecta(h_gw_m=geo.h_gw_m, v_m_s=0.0, x0_m=d_i, h_nodo_m=geo.h_nodo_m).evaluar(0.0)
            movil = enlace.evaluar_enlace_cinematica(cin, cfg, radio, prop, geo.h_nodo_m)
            for clave in ("slant_range_m", "elevacion_deg", "perdida_db", "pr_dbm", "snr_db", "margen_db"):
                self.assertAlmostEqual(float(movil[clave][0]), float(base[clave][i]), places=9, msg=clave)

    def test_el_margen_sigue_al_slant_range(self):
        # Espacio libre: duplicar el slant range quita 6.02 dB de margen.
        sat = TrayectoriaCircular(h_gw_m=500e3)
        cin = sat.evaluar([0.0, 200.0])
        r = enlace.evaluar_enlace_cinematica(cin, ConfiguracionLoRa(sf=10), Radio(), ModeloPropagacion(tipo="espacio_libre"), 0.0)
        esperado = 20 * math.log10(cin.slant_range_m[1] / cin.slant_range_m[0])
        self.assertAlmostEqual(float(r["margen_db"][0] - r["margen_db"][1]), esperado, places=9)
        np.testing.assert_array_equal(r["t_s"], cin.t_s)


class TrayectoriaVistaDesdeTest(unittest.TestCase):
    def test_recta(self):
        # La gateway pasa por x = 300 m en t = 60 s; el nodo está 40 m al costado.
        dron = TrayectoriaRecta(h_gw_m=50.0, v_m_s=10.0, x0_m=-300.0)
        cin = recepcion.trayectoria_vista_desde(dron, 300.0, 40.0).evaluar(60.0)
        self.assertAlmostEqual(float(cin.d_h_m[0]), 40.0)
        self.assertAlmostEqual(float(cin.v_radial_m_s[0]), 0.0)

    def test_grilla(self):
        # El recorrido empieza en el vértice (-200, -100); el nodo está en (100, 300).
        dron = TrayectoriaGrilla(h_gw_m=50.0, v_m_s=10.0, largo_m=400.0, ancho_m=200.0, separacion_m=100.0)
        cin = recepcion.trayectoria_vista_desde(dron, 100.0, 300.0).evaluar(0.0)
        self.assertAlmostEqual(float(cin.d_h_m[0]), math.hypot(300.0, 400.0))

    def test_circular_desplazamiento_a_lo_largo_de_la_traza(self):
        # Un nodo 70 km más adelante ve la máxima elevación 70 km / v_traza después.
        sat = TrayectoriaCircular(h_gw_m=500e3, t0_s=100.0)
        vista = recepcion.trayectoria_vista_desde(sat, 70e3, 0.0)
        v_traza = geometria.RADIO_TIERRA_M * sat.velocidad_angular_rad_s
        self.assertAlmostEqual(vista.t0_s, 100.0 + 70e3 / v_traza)
        self.assertAlmostEqual(vista.beta_deg, 0.0)
        self.assertAlmostEqual(float(vista.evaluar(vista.t0_s).elevacion_deg[0]), 90.0, places=3)

    def test_circular_desplazamiento_transversal(self):
        # 100 km al costado de la traza: beta = 100 km / R_T y arco mínimo de 100 km.
        globo = TrayectoriaCircular(h_gw_m=20e3, v_m_s=10.0)
        vista = recepcion.trayectoria_vista_desde(globo, 0.0, 100e3)
        self.assertAlmostEqual(vista.beta_deg, math.degrees(100e3 / geometria.RADIO_TIERRA_M))
        self.assertAlmostEqual(float(vista.evaluar(vista.t0_s).d_h_m[0]), 100e3, places=3)

    def test_trayectoria_desconocida(self):
        with self.assertRaises(TypeError):
            recepcion.trayectoria_vista_desde(object(), 0.0, 0.0)


class GatewayEstaticaTest(unittest.TestCase):
    def test_margen_igual_al_del_baseline(self):
        esc = escenario()
        c = recepcion.simular(esc, rng())
        base = enlace.evaluar_enlace(1000.0, esc.lora, esc.radio, esc.geometria, esc.propagacion)
        self.assertEqual(len(c), 10)  # 9000 s / 900 s, un nodo sin jitter
        np.testing.assert_allclose(c.margen_db, float(base["margen_db"][0]), atol=1e-9)
        np.testing.assert_allclose(c.t_aire_s, T_AIRE_SF7_16B)
        self.assertEqual(c.payload_bytes, 16)
        self.assertTrue(c.recibido.all())
        self.assertTrue((c.causa == "").all())
        np.testing.assert_array_equal(c.f_doppler_hz, 0.0)

    def test_fuera_de_alcance_se_pierde_por_sensibilidad(self):
        esc = escenario(nodos=DistribucionNodos(centro_x_m=50_000.0))
        c = recepcion.simular(esc, rng())
        self.assertFalse(c.recibido.any())
        self.assertTrue((c.causa == recepcion.CAUSA_SENSIBILIDAD).all())
        self.assertTrue(c.llega.all())  # igual llega a la gateway e interfiere

    def test_pdr_con_shadowing_coincide_con_la_probabilidad_del_baseline(self):
        # Todos los nodos a 7 km y tantos canales que no hay colisiones: PDR = Phi(M / sigma).
        esc = escenario(
            propagacion=ModeloPropagacion(tipo="log_distancia", exponente=2.8, sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(centro_x_m=7000.0),
            trafico=ParametrosTrafico(n_nodos=400, periodo_s=900.0, jitter_s=30.0, n_canales=100_000),
        )
        c = recepcion.simular(esc, rng(7))
        base = enlace.evaluar_enlace(7000.0, esc.lora, esc.radio, esc.geometria, esc.propagacion)
        p = float(base["p_recepcion"][0])
        self.assertTrue(0.55 < p < 0.75)  # el caso no es trivial
        self.assertGreater(len(c), 3900)
        # Tres desvíos de la proporción binomial con unas 4000 muestras: 0.022.
        self.assertAlmostEqual(c.recibido.mean(), p, delta=0.022)
        self.assertEqual(set(c.causa), {"", recepcion.CAUSA_SENSIBILIDAD})

    def test_misma_semilla_misma_corrida(self):
        esc = escenario(
            propagacion=ModeloPropagacion(sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(largo_m=4000.0, ancho_m=2000.0, centro_x_m=5000.0),
            trafico=ParametrosTrafico(n_nodos=20, periodo_s=900.0, jitter_s=30.0, n_canales=64),
        )
        a, b, otra = recepcion.simular(esc, rng(3)), recepcion.simular(esc, rng(3)), recepcion.simular(esc, rng(4))
        for campo in ("t_s", "nodo", "canal", "pr_dbm", "recibido", "x_nodo_m"):
            np.testing.assert_array_equal(getattr(a, campo), getattr(b, campo))
        self.assertFalse(np.array_equal(a.pr_dbm, otra.pr_dbm))


class PermanenciaTest(unittest.TestCase):
    def test_sf_que_supera_los_400_ms_no_corre(self):
        # SF11 con 16 B: 659.5 ms; SF12: 1318.9 ms (SUP-03).
        for sf in (11, 12):
            with self.assertRaisesRegex(ValueError, "SUP-03"):
                recepcion.simular(escenario(lora=ConfiguracionLoRa(sf=sf)), rng())

    def test_tampoco_si_sólo_algunos_nodos_lo_usan(self):
        esc = escenario(trafico=ParametrosTrafico(n_nodos=4, n_canales=64))
        with self.assertRaisesRegex(ValueError, "SF12"):
            recepcion.simular(esc, rng(), sfs_nodos=(7, 12))

    def test_sf10_es_el_mayor_admitido_con_16_bytes(self):
        c = recepcion.simular(escenario(lora=ConfiguracionLoRa(sf=10)), rng())
        self.assertLessEqual(float(c.t_aire_s.max()), 0.4)
        self.assertAlmostEqual(float(c.t_aire_s[0]), 329.728e-3)


class InterferenciaEnLaCadenaTest(unittest.TestCase):
    def alta_carga(self, **cambios):
        # T_air = 51.456 ms, T_s = 10 s, 100 nodos, 1 canal: G = 0.515.
        campos = dict(
            trafico=ParametrosTrafico(n_nodos=100, periodo_s=10.0, jitter_s=10.0, n_canales=1),
            simulacion=ParametrosSimulacion(duracion_s=2000.0),
        )
        campos.update(cambios)
        return escenario(**campos)

    def test_nivel_1_reproduce_aloha_puro(self):
        esc = self.alta_carga(interferencia=ModeloInterferencia(nivel=1))
        c = recepcion.simular(esc, rng(5))
        g = trafico.carga_ofrecida(100, T_AIRE_SF7_16B, 10.0, 1)
        self.assertAlmostEqual(g, 0.51456)
        self.assertGreater(len(c), 19_000)
        self.assertAlmostEqual(c.recibido.mean(), float(trafico.prob_exito_aloha(g)), delta=0.02)
        self.assertAlmostEqual(c.recibido.mean(), trafico.prob_exito_periodico(100, T_AIRE_SF7_16B, 10.0, 1), delta=0.015)
        self.assertEqual(set(c.causa), {"", "co_sf"})

    def test_nivel_1_coincide_con_el_detector_del_modulo_de_trafico(self):
        esc = self.alta_carga(interferencia=ModeloInterferencia(nivel=1))
        c = recepcion.simular(esc, rng(6))
        np.testing.assert_array_equal(c.cumple_interferencia, trafico.sin_colision(c.t_s, c.t_aire_s, c.canal))

    def test_los_canales_reparten_la_carga(self):
        esc = self.alta_carga(
            interferencia=ModeloInterferencia(nivel=1),
            trafico=ParametrosTrafico(n_nodos=100, periodo_s=10.0, jitter_s=10.0, n_canales=8),
        )
        c = recepcion.simular(esc, rng(8))
        g = trafico.carga_ofrecida(100, T_AIRE_SF7_16B, 10.0, 8)
        self.assertAlmostEqual(c.recibido.mean(), float(trafico.prob_exito_aloha(g)), delta=0.02)

    def test_la_captura_recupera_paquetes(self):
        # Nodos entre 100 m y 10 km: la diferencia de potencia permite capturar.
        nodos = DistribucionNodos(largo_m=9900.0, centro_x_m=5050.0)
        recibidos = {}
        for nivel in (1, 2):
            esc = self.alta_carga(nodos=nodos, interferencia=ModeloInterferencia(nivel=nivel))
            c = recepcion.simular(esc, rng(9))
            recibidos[nivel] = c.cumple_interferencia
        self.assertTrue(np.all(recibidos[2] | ~recibidos[1]))  # el nivel 2 no pierde lo que el 1 recibe
        self.assertGreater(recibidos[2].mean(), recibidos[1].mean() + 0.1)

    def test_inter_sf_solo_actua_en_el_nivel_3(self):
        # SF7 y SF9 alternados con potencias muy distintas (umbrales de Croce: -13 y -17 dB).
        nodos = DistribucionNodos(largo_m=9900.0, centro_x_m=5050.0)
        causas = {}
        for nivel in (2, 3):
            esc = self.alta_carga(nodos=nodos, interferencia=ModeloInterferencia(nivel=nivel))
            c = recepcion.simular(esc, rng(10), sfs_nodos=(7, 9))
            causas[nivel] = c.causa
            self.assertEqual(set(np.unique(c.sf)), {7, 9})
            np.testing.assert_array_equal(c.sf, c.sf_nodo[c.nodo])
        self.assertNotIn("inter_sf", causas[2])
        self.assertGreater(np.count_nonzero(causas[3] == "inter_sf"), 20)

    def test_el_tiempo_en_aire_depende_del_sf_de_cada_nodo(self):
        esc = self.alta_carga()
        c = recepcion.simular(esc, rng(11), sfs_nodos=(7, 9))
        np.testing.assert_allclose(c.t_aire_s[c.sf == 7], T_AIRE_SF7_16B)
        np.testing.assert_allclose(c.t_aire_s[c.sf == 9], lora_phy.tiempo_en_aire(ConfiguracionLoRa(sf=9), 16))

    def test_n_nodos_reemplaza_al_del_escenario(self):
        c = recepcion.simular(self.alta_carga(), rng(12), n_nodos=7)
        self.assertEqual(c.n_nodos, 7)
        self.assertEqual(set(c.nodo), set(range(7)))


class SateliteTest(unittest.TestCase):
    def leo(self, **cambios):
        campos = dict(
            radio=Radio(pt_dbm=30.0),  # potencia alta: el enlace cierra en toda la ventana
            lora=ConfiguracionLoRa(sf=7),
            propagacion=ModeloPropagacion(tipo="espacio_libre"),
            trayectoria=TrayectoriaCircular(h_gw_m=500e3, t0_s=360.0, h_nodo_m=1.0),
            nodos=DistribucionNodos(),
            trafico=ParametrosTrafico(n_nodos=600, periodo_s=720.0, jitter_s=0.0, n_canales=100_000),
            recepcion=ParametrosRecepcion(elevacion_min_deg=10.0, ppm_tx=2.0, ppm_rx=2.0, criterio_deriva="simbolo"),
            simulacion=ParametrosSimulacion(duracion_s=720.0),
        )
        campos.update(cambios)
        return escenario(**campos)

    def test_la_ventana_es_la_analitica(self):
        esc = self.leo()
        c = recepcion.simular(esc, rng(2))
        ventana = esc.trayectoria.ventana_analitica(10.0)
        self.assertAlmostEqual(ventana.duracion_s, 442.6, delta=0.5)
        esperado = (c.t_s >= ventana.t_inicio_s) & (c.t_s + c.t_aire_s <= ventana.t_fin_s)
        np.testing.assert_array_equal(c.en_ventana, esperado)
        self.assertTrue(40 < esperado.sum() < len(c))
        # Con TCXO, criterio por símbolo y potencia de sobra, se recibe todo lo que cae en la ventana.
        np.testing.assert_array_equal(c.recibido, esperado)
        self.assertEqual(set(c.causa), {"", recepcion.CAUSA_VENTANA})

    def test_bajo_el_horizonte_no_llega_ni_interfiere(self):
        esc = self.leo()
        c = recepcion.simular(esc, rng(2))
        horizonte = esc.trayectoria.ventana_analitica(0.0)
        fuera = (c.t_s + c.t_aire_s < horizonte.t_inicio_s) | (c.t_s > horizonte.t_fin_s)
        self.assertGreater(fuera.sum(), 5)
        self.assertFalse(c.llega[fuera].any())
        self.assertTrue(np.isnan(c.sinr_db[fuera]).all())

    def test_con_cristales_el_corrimiento_solo_entra_cerca_del_cenit(self):
        # 25 + 5 ppm dejan 3.8 kHz para el Doppler (AN1200.80), frente a 21 kHz en el horizonte.
        esc = self.leo(recepcion=ParametrosRecepcion(elevacion_min_deg=10.0, ppm_tx=25.0, ppm_rx=5.0, criterio_deriva="simbolo"))
        c = recepcion.simular(esc, rng(2))
        presupuesto = lora_phy.presupuesto_doppler_hz(125e3, 915e6, 25.0, 5.0)
        np.testing.assert_array_equal(c.cumple_doppler, np.abs(c.f_doppler_hz) <= presupuesto)
        self.assertAlmostEqual(float(np.abs(c.f_doppler_hz).max()), 21.5e3, delta=0.3e3)
        en_ventana = c.en_ventana
        self.assertTrue(0.02 < c.recibido[en_ventana].mean() < 0.12)
        self.assertIn(recepcion.CAUSA_DOPPLER, set(c.causa))

    def test_deriva_por_paquete_excluye_el_cenit_con_sf10(self):
        # Tasa en el cenit de 328 Hz/s por 329.7 ms = 108 Hz, frente a 40.7 Hz de tolerancia.
        base = dict(lora=ConfiguracionLoRa(sf=10))
        por_paquete = self.leo(recepcion=ParametrosRecepcion(10.0, 2.0, 2.0, "paquete"), **base)
        por_simbolo = self.leo(recepcion=ParametrosRecepcion(10.0, 2.0, 2.0, "simbolo"), **base)
        a, b = recepcion.simular(por_paquete, rng(2)), recepcion.simular(por_simbolo, rng(2))
        cerca_del_cenit = np.abs(a.t_s - 360.0) < 20.0
        self.assertGreater(cerca_del_cenit.sum(), 10)
        self.assertFalse(a.cumple_doppler[cerca_del_cenit].any())
        self.assertTrue(b.cumple_doppler.all())
        self.assertAlmostEqual(float(np.abs(a.tasa_doppler_hz_s).max()), 328.0, delta=5.0)


class PoliticaVentanaTest(unittest.TestCase):
    """Política "ventana": los nodos conocen el pasaje y transmiten sólo dentro de su ventana."""

    def leo(self, **trafico_cambios):
        campos = dict(n_nodos=200, n_canales=100_000, politica="ventana", paquetes_por_ventana=1)
        campos.update(trafico_cambios)
        return SateliteTest().leo(trafico=ParametrosTrafico(**campos))

    def test_centro_transmite_en_el_cenit(self):
        c = recepcion.simular(self.leo(), rng(5))
        self.assertEqual(len(c), 200)
        self.assertTrue(c.en_ventana.all())
        # El instante medio del paquete coincide con la máxima elevación, con la resolución de la grilla.
        paso = 720.0 / (recepcion.PASOS_VENTANA - 1)
        np.testing.assert_allclose(c.t_s + c.t_aire_s / 2, 360.0, atol=paso)
        self.assertGreater(float(c.elevacion_deg.min()), 89.0)

    def test_uniforme_reparte_en_toda_la_ventana(self):
        c = recepcion.simular(self.leo(ubicacion="uniforme"), rng(5))
        self.assertTrue(c.en_ventana.all())
        self.assertGreater(float(np.std(c.t_s)), 80.0)

    def test_sin_ventana_no_transmite(self):
        # Pasaje desplazado 20 grados: el nodo nunca ve el satélite sobre 10 grados.
        esc = self.leo()
        esc = replace(esc, trayectoria=replace(esc.trayectoria, beta_deg=20.0))
        self.assertEqual(len(recepcion.simular(esc, rng(5))), 0)

    def test_antes_del_vuelo_no_hay_gateway(self):
        dron = TrayectoriaGrilla(h_gw_m=60.0, v_m_s=10.0, largo_m=400.0, ancho_m=0.0, separacion_m=100.0)
        esc = escenario(
            propagacion=ModeloPropagacion(tipo="espacio_libre"),
            trayectoria=dron,
            nodos=DistribucionNodos(),
            trafico=ParametrosTrafico(n_nodos=300, n_canales=100_000, politica="ventana", error_horario_s=60.0),
            simulacion=ParametrosSimulacion(duracion_s=40.0),
        )
        c = recepcion.simular(esc, rng(6))
        fuera = (c.t_s < 0) | (c.t_s + c.t_aire_s > 40.0)
        self.assertGreater(fuera.sum(), 50)
        self.assertFalse(c.llega[fuera].any())
        np.testing.assert_array_equal(c.recibido, ~fuera)


class DiagramaDipoloTest(unittest.TestCase):
    def test_valores_del_diagrama(self):
        # [cos(pi/2 sin e) / cos e]^2: 1 en el horizonte, 0.667 (-1.76 dB) a 30 grados y nulo en el cenit.
        self.assertAlmostEqual(float(enlace.ganancia_relativa_dipolo_db(0.0)), 0.0, places=12)
        self.assertAlmostEqual(float(enlace.ganancia_relativa_dipolo_db(30.0)), 10 * math.log10(2 / 3), places=9)
        self.assertEqual(float(enlace.ganancia_relativa_dipolo_db(90.0)), -math.inf)
        self.assertAlmostEqual(float(enlace.ganancia_relativa_dipolo_db(-30.0)), 10 * math.log10(2 / 3), places=9)
        with self.assertRaises(ValueError):
            Radio(diagrama_nodo="parche")

    def test_el_dipolo_vertical_resta_ganancia_cerca_del_cenit(self):
        sat = TrayectoriaCircular(h_gw_m=500e3, t0_s=0.0)
        cin = sat.evaluar([0.0, 60.0, 200.0])
        prop, cfg = ModeloPropagacion(tipo="espacio_libre"), ConfiguracionLoRa(sf=10)
        constante = enlace.evaluar_enlace_cinematica(cin, cfg, Radio(), prop, 0.0)
        dipolo = enlace.evaluar_enlace_cinematica(cin, cfg, Radio(diagrama_nodo="dipolo_vertical"), prop, 0.0)
        diferencia = dipolo["pr_dbm"] - constante["pr_dbm"]
        np.testing.assert_allclose(diferencia, enlace.ganancia_relativa_dipolo_db(cin.elevacion_deg), atol=1e-9)
        self.assertEqual(float(diferencia[0]), -math.inf)
        self.assertTrue(-40 < float(diferencia[1]) < float(diferencia[2]) < 0)


class DronTest(unittest.TestCase):
    def test_despues_del_vuelo_no_hay_gateway(self):
        # Una pasada de 400 m a 10 m/s: el vuelo dura 40 s y la corrida, 100 s.
        dron = TrayectoriaGrilla(h_gw_m=60.0, v_m_s=10.0, largo_m=400.0, ancho_m=0.0, separacion_m=100.0)
        esc = escenario(
            propagacion=ModeloPropagacion(tipo="espacio_libre"),
            trayectoria=dron,
            nodos=DistribucionNodos(),
            trafico=ParametrosTrafico(n_nodos=500, periodo_s=100.0, jitter_s=0.0, n_canales=100_000),
            simulacion=ParametrosSimulacion(duracion_s=100.0),
        )
        self.assertEqual(recepcion.fin_trayectoria_s(dron), 40.0)
        self.assertEqual(recepcion.fin_trayectoria_s(TrayectoriaRecta(h_gw_m=60.0, v_m_s=10.0)), math.inf)
        c = recepcion.simular(esc, rng(4))
        durante = c.t_s + c.t_aire_s <= 40.0
        np.testing.assert_array_equal(c.llega, durante)
        np.testing.assert_array_equal(c.recibido, durante)
        self.assertTrue((c.causa[~durante] == recepcion.CAUSA_VENTANA).all())

    def test_ventana_de_cobertura_por_elevacion(self):
        # A 60 m de altura, elevación >= 30 grados equivale a d_h <= 59 / tan(30) = 102.2 m.
        dron = TrayectoriaRecta(h_gw_m=60.0, v_m_s=10.0, x0_m=-500.0)
        esc = escenario(
            propagacion=ModeloPropagacion(tipo="espacio_libre"),
            trayectoria=dron,
            nodos=DistribucionNodos(),
            trafico=ParametrosTrafico(n_nodos=500, periodo_s=100.0, jitter_s=0.0, n_canales=100_000),
            recepcion=ParametrosRecepcion(elevacion_min_deg=30.0),
            simulacion=ParametrosSimulacion(duracion_s=100.0),
        )
        c = recepcion.simular(esc, rng(4))
        radio = 59.0 / math.tan(math.radians(30.0))
        x_inicio, x_final = -500.0 + 10.0 * c.t_s, -500.0 + 10.0 * (c.t_s + c.t_aire_s)
        esperado = (np.abs(x_inicio) <= radio) & (np.abs(x_final) <= radio)
        np.testing.assert_array_equal(c.en_ventana, esperado)
        np.testing.assert_array_equal(c.recibido, esperado)
        # Doppler del dron: a lo sumo v f / c = 30.5 Hz.
        self.assertLess(float(np.abs(c.f_doppler_hz).max()), 30.6)


class EquivalenciaDelMargenTest(unittest.TestCase):
    """Base del análisis de sensibilidad: varios parámetros sólo desplazan el margen de enlace."""

    def recibidos(self, radio):
        esc = escenario(
            radio=radio,
            propagacion=ModeloPropagacion(sigma_shadowing_db=6.0),
            nodos=DistribucionNodos(largo_m=4000.0, centro_x_m=6000.0),
            trafico=ParametrosTrafico(n_nodos=50, periodo_s=900.0, jitter_s=30.0, n_canales=64),
        )
        return recepcion.simular(esc, rng(3)).recibido

    def test_tres_db_de_perdidas_antena_potencia_o_ruido_dan_la_misma_recepcion(self):
        # Referencia: 3 dB más de pérdidas misceláneas (5 dB en lugar de 2 dB).
        referencia = self.recibidos(Radio(perdidas_misc_db=5.0))
        self.assertTrue(0.3 < referencia.mean() < 0.95)  # el caso no es trivial
        equivalentes = {
            "antena de la gateway": Radio(gr_dbi=0.0),  # 3 dBi -> 0 dBi
            "antena del nodo": Radio(gt_dbi=-0.85),  # 2.15 dBi -> -0.85 dBi
            "potencia": Radio(pt_dbm=11.0),  # 14 dBm -> 11 dBm
            "figura de ruido": Radio(nf_db=9.0),  # 6 dB -> 9 dB
        }
        for nombre, radio in equivalentes.items():
            np.testing.assert_array_equal(self.recibidos(radio), referencia, err_msg=nombre)
        self.assertGreater(self.recibidos(Radio()).mean(), referencia.mean())


class EscenariosDelRepositorioTest(unittest.TestCase):
    """Los cuatro escenarios de configs/ corren de punta a punta con su configuración."""

    def test_los_cuatro_escenarios_corren(self):
        from pathlib import Path

        from lorasim.config import cargar_escenario

        configs = Path(__file__).resolve().parents[1] / "configs"
        fraccion_en_ventana = {}
        for nombre in ("A_terrestre", "B_dron", "C_globo", "D_leo"):
            esc = cargar_escenario(configs / f"escenario_{nombre}.toml")
            # Corrida corta: sólo se comprueba que la cadena funciona con cada configuración.
            if nombre in ("A_terrestre", "C_globo"):
                esc = replace(esc, trafico=replace(esc.trafico, n_nodos=20))
            c = recepcion.simular(esc, rng(esc.semilla))
            self.assertGreater(len(c), 0, nombre)
            self.assertLessEqual(float(c.t_aire_s.max()), 0.4, nombre)
            self.assertEqual(c.recibido.sum() + np.count_nonzero(c.causa != ""), len(c), nombre)
            fraccion_en_ventana[nombre] = c.en_ventana.mean()
        self.assertEqual(fraccion_en_ventana["A_terrestre"], 1.0)
        for nombre in ("B_dron", "C_globo", "D_leo"):
            self.assertTrue(0.0 < fraccion_en_ventana[nombre] < 1.0, nombre)


if __name__ == "__main__":
    unittest.main()

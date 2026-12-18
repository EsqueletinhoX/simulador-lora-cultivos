import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataclasses import replace

from lorasim import enlace, lora_phy, medicion, metricas, propagacion, recepcion
from lorasim.config import DistribucionNodos, cargar_escenario
from lorasim.medicion import ParametrosMedicion
from lorasim.propagacion import ModeloPropagacion
from lorasim.trafico import ParametrosTrafico

from .escenarios_prueba import escenario

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# Reporte de la Kerlink del INTA, ajustado a la campaña de diciembre de 2026 (sección [medicion]).
GATEWAY_INTA = ParametrosMedicion(
    snr_piso_db=-20.0, offset_rssi_db=0.0, snr_techo_db=10.3, sigma_snr_db=1.5, paso_rssi_db=1.0, paso_snr_db=0.25
)


def rng(semilla: int = 1) -> np.random.Generator:
    return np.random.default_rng(semilla)


class RuidoSnrRssiTest(unittest.TestCase):
    def test_ruido_con_125_khz_y_nf_6_db(self):
        # -174 + 10 log10(125e3) + 6 = -117.03 dBm
        self.assertAlmostEqual(medicion.ruido_dbm(125e3, 6.0), -117.03, places=2)
        self.assertEqual(medicion.ruido_dbm(125e3, 6.0), lora_phy.piso_ruido_dbm(125e3, 6.0))

    def test_snr_es_pr_menos_ruido_con_piso(self):
        n = medicion.ruido_dbm(125e3, 6.0)
        np.testing.assert_allclose(medicion.snr_db([n + 10, n - 5], n), [10.0, -5.0])
        np.testing.assert_allclose(medicion.snr_db([n - 30], n), [-20.0])
        np.testing.assert_allclose(medicion.snr_db([n - 30], n, snr_piso_db=-25.0), [-25.0])

    def test_rssi_suma_senal_y_ruido(self):
        n = -117.0
        # Señal igual al ruido: 3 dB por encima de cada uno.
        self.assertAlmostEqual(float(medicion.rssi_dbm(n, n)), n + 10 * math.log10(2), places=9)
        # Señal muy fuerte: RSSI = P_r; muy débil: RSSI = N.
        self.assertAlmostEqual(float(medicion.rssi_dbm(-60.0, n)), -60.0, places=4)
        self.assertAlmostEqual(float(medicion.rssi_dbm(-160.0, n)), n, places=3)

    def test_offset_de_calibracion(self):
        sin = medicion.evaluar([-100.0], 125e3, 6.0)
        con = medicion.evaluar([-100.0], 125e3, 6.0, ParametrosMedicion(offset_rssi_db=-3.5))
        self.assertAlmostEqual(float(con["rssi_dbm"][0] - sin["rssi_dbm"][0]), -3.5)
        self.assertEqual(float(con["snr_db"][0]), float(sin["snr_db"][0]))


class ReceptorDeLaGatewayTest(unittest.TestCase):
    N = 50_000

    def test_techo_satura_la_snr_de_las_senales_fuertes(self):
        n = medicion.ruido_dbm(125e3, 6.0)
        p = ParametrosMedicion(snr_techo_db=10.4)
        np.testing.assert_allclose(medicion.evaluar([n + 5, n + 40], 125e3, 6.0, p)["snr_db"], [5.0, 10.4])
        # El RSSI no se satura.
        self.assertAlmostEqual(float(medicion.evaluar([-40.0], 125e3, 6.0, p)["rssi_dbm"][0]), -40.0, places=6)

    def test_error_de_estimacion_alrededor_del_techo(self):
        reporte = medicion.evaluar(np.full(self.N, -40.0), 125e3, 6.0, replace(GATEWAY_INTA, paso_snr_db=0.0), rng(3))
        self.assertAlmostEqual(float(reporte["snr_db"].mean()), GATEWAY_INTA.snr_techo_db, delta=0.03)
        self.assertAlmostEqual(float(reporte["snr_db"].std()), 1.5, delta=0.03)

    def test_error_de_estimacion_respeta_el_piso(self):
        p = ParametrosMedicion(sigma_snr_db=3.0)
        snr = medicion.evaluar(np.full(1000, -150.0), 125e3, 6.0, p, rng(4))["snr_db"]
        self.assertTrue((snr >= -20.0).all())

    def test_sin_error_no_consume_numeros(self):
        a = rng(5)
        medicion.evaluar([-100.0, -110.0], 125e3, 6.0, ParametrosMedicion(snr_techo_db=10.0), a)
        self.assertEqual(a.random(), rng(5).random())

    def test_error_sin_generador(self):
        with self.assertRaisesRegex(ValueError, "generador"):
            medicion.evaluar([-100.0], 125e3, 6.0, ParametrosMedicion(sigma_snr_db=1.0))

    def test_resolucion_de_la_gateway(self):
        pr = np.linspace(-130.0, -60.0, 997)
        reporte = medicion.evaluar(pr, 125e3, 6.0, GATEWAY_INTA, rng(6))
        np.testing.assert_allclose(reporte["rssi_dbm"], np.round(reporte["rssi_dbm"]))
        np.testing.assert_allclose(reporte["snr_db"] * 4, np.round(reporte["snr_db"] * 4))
        self.assertLessEqual(float(np.max(np.abs(reporte["rssi_dbm"] - medicion.evaluar(pr, 125e3, 6.0)["rssi_dbm"]))), 0.5)

    def test_parametros_invalidos(self):
        with self.assertRaisesRegex(ValueError, "techo"):
            ParametrosMedicion(snr_piso_db=-20.0, snr_techo_db=-25.0)
        with self.assertRaisesRegex(ValueError, "sigma"):
            ParametrosMedicion(sigma_snr_db=-1.0)
        with self.assertRaisesRegex(ValueError, "pasos"):
            ParametrosMedicion(paso_rssi_db=-1.0)


class DesvanecimientoTest(unittest.TestCase):
    N = 200_000

    def potencia_media(self, ganancia_db):
        return float(np.mean(10 ** (ganancia_db / 10)))

    def test_ninguno_no_consume_numeros(self):
        a = rng(5)
        np.testing.assert_array_equal(propagacion.desvanecimiento_db("ninguno", 6.0, 10, a), np.zeros(10))
        self.assertEqual(a.random(), rng(5).random())

    def test_rayleigh_potencia_exponencial_de_media_1(self):
        g = 10 ** (propagacion.desvanecimiento_db("rayleigh", 0.0, self.N, rng()) / 10)
        self.assertAlmostEqual(g.mean(), 1.0, delta=0.01)
        # P(|h|^2 < 0.1) = 1 - exp(-0.1)
        self.assertAlmostEqual(float(np.mean(g < 0.1)), 1 - math.exp(-0.1), delta=0.003)

    def test_rician_conserva_la_potencia_y_se_achica_con_k(self):
        bajo = propagacion.desvanecimiento_db("rician", 0.0, self.N, rng(2))
        alto = propagacion.desvanecimiento_db("rician", 20.0, self.N, rng(3))
        self.assertAlmostEqual(self.potencia_media(bajo), 1.0, delta=0.01)
        self.assertAlmostEqual(self.potencia_media(alto), 1.0, delta=0.01)
        self.assertGreater(bajo.std(), 3 * alto.std())

    def test_tipo_invalido(self):
        with self.assertRaisesRegex(ValueError, "Desvanecimiento"):
            ModeloPropagacion(desvanecimiento="nakagami")


class MedicionEnLaCampaniaTest(unittest.TestCase):
    def test_sin_aleatoriedad_coincide_con_el_link_budget(self):
        c = recepcion.simular(escenario(), rng())
        n = medicion.ruido_dbm(125e3, 6.0)
        np.testing.assert_allclose(c.snr_db, np.maximum(c.pr_dbm - n, -20.0))
        np.testing.assert_allclose(c.rssi_dbm, 10 * np.log10(10 ** (c.pr_dbm / 10) + 10 ** (n / 10)))

    def test_rayleigh_agrega_dispersion_por_paquete(self):
        campos = dict(
            nodos=DistribucionNodos(centro_x_m=1000.0),
            trafico=ParametrosTrafico(n_nodos=200, periodo_s=900.0, jitter_s=30.0, n_canales=100_000),
        )
        fijo = recepcion.simular(escenario(**campos), rng(4))
        rayleigh = recepcion.simular(escenario(propagacion=ModeloPropagacion(desvanecimiento="rayleigh"), **campos), rng(4))
        self.assertAlmostEqual(float(np.ptp(fijo.pr_dbm)), 0.0, places=9)
        self.assertGreater(float(rayleigh.pr_dbm.std()), 4.0)  # desvío de 10 log10 de una exponencial: 5.6 dB
        # El desvanecimiento entra al criterio de sensibilidad y al reporte.
        np.testing.assert_allclose(rayleigh.margen_db - fijo.margen_db, rayleigh.pr_dbm - fijo.pr_dbm)
        self.assertTrue((rayleigh.snr_db >= -20.0).all())


class ReporteGatewayTest(unittest.TestCase):
    """Salida por paquete comparable con el CSV de radio del servidor de red (lorasim.mediciones)."""

    def campania(self, semilla=7, **cambios):
        campos = dict(
            propagacion=ModeloPropagacion(sigma_shadowing_db=8.0),
            nodos=DistribucionNodos(centro_x_m=6000.0, largo_m=4000.0, ancho_m=4000.0),
            trafico=ParametrosTrafico(n_nodos=20, periodo_s=600.0, jitter_s=60.0, n_canales=8),
            medicion=GATEWAY_INTA,
        )
        campos.update(cambios)
        return recepcion.simular(escenario(**campos), rng(semilla))

    def test_el_error_de_la_snr_no_cambia_la_recepcion(self):
        con = self.campania()
        sin = self.campania(medicion=replace(GATEWAY_INTA, sigma_snr_db=0.0))
        np.testing.assert_array_equal(con.recibido, sin.recibido)
        np.testing.assert_array_equal(con.pr_dbm, sin.pr_dbm)
        self.assertFalse(np.array_equal(con.snr_db, sin.snr_db))

    def test_solo_los_recibidos_con_las_columnas_del_servidor(self):
        c = self.campania()
        self.assertTrue(0 < c.recibido.sum() < len(c))  # hay pérdidas por sensibilidad
        reporte = metricas.reporte_gateway(c)
        for columna in ("t_s", "f_cnt", "spreading_factor", "best_rssi_dbm", "best_snr_db"):
            self.assertIn(columna, reporte)
        self.assertEqual(reporte["t_s"].size, int(c.recibido.sum()))
        np.testing.assert_array_equal(reporte["best_rssi_dbm"], c.rssi_dbm[c.recibido])
        np.testing.assert_array_equal(reporte["best_snr_db"], c.snr_db[c.recibido])

    def test_f_cnt_cuenta_tambien_los_perdidos(self):
        c = self.campania()
        reporte = metricas.reporte_gateway(c)
        for nodo in np.unique(c.nodo):
            propios = c.nodo == nodo
            esperado = np.flatnonzero(c.recibido[propios][np.argsort(c.t_s[propios], kind="stable")])
            np.testing.assert_array_equal(np.sort(reporte["f_cnt"][reporte["nodo"] == nodo]), esperado)

    def test_varias_repeticiones(self):
        corridas = [self.campania(semilla=s) for s in (1, 2)]
        reporte = metricas.reporte_gateway(corridas)
        self.assertEqual(reporte["repeticion"].size, sum(int(c.recibido.sum()) for c in corridas))
        self.assertEqual(set(reporte["repeticion"].tolist()), {0, 1})

    def test_resumen_con_estadisticos_de_lo_reportado(self):
        corridas = [self.campania(semilla=s) for s in (1, 2)]
        resumen = metricas.resumir(corridas, enlace.Energia(), 91)
        rssi = np.concatenate([c.rssi_dbm[c.recibido] for c in corridas])
        snr = np.concatenate([c.snr_db[c.recibido] for c in corridas])
        self.assertAlmostEqual(resumen["rssi_dbm_media"], float(rssi.mean()))
        self.assertAlmostEqual(resumen["snr_db_p50"], float(np.median(snr)))
        self.assertAlmostEqual(resumen["snr_db_desvio"], float(snr.std()))
        self.assertLessEqual(resumen["snr_db_p90"], 10.3 + 4 * 1.5)

    def test_resumen_sin_recibidos(self):
        c = self.campania(nodos=DistribucionNodos(centro_x_m=500_000.0))
        self.assertEqual(int(c.recibido.sum()), 0)
        resumen = metricas.resumir(c, enlace.Energia(), 91)
        self.assertTrue(math.isnan(resumen["rssi_dbm_media"]))
        self.assertEqual(metricas.reporte_gateway(c)["best_snr_db"].size, 0)


class ConfiguracionTest(unittest.TestCase):
    def test_escenarios_traen_la_seccion_medicion(self):
        for archivo in ("escenario_A_terrestre.toml", "escenario_B_dron.toml", "escenario_C_globo.toml", "escenario_D_leo.toml"):
            esc = cargar_escenario(CONFIGS / archivo)
            self.assertEqual(esc.medicion, GATEWAY_INTA)
            self.assertEqual(esc.propagacion.desvanecimiento, "ninguno")
            self.assertEqual(esc.radio.nf_db, 6.0)

    def test_secciones_desde_toml(self):
        texto = (
            '[escenario]\nnombre = "m"\n[medicion]\nsnr_piso_db = -22.5\noffset_rssi_db = 2.0\n'
            '[propagacion]\ndesvanecimiento = "rician"\nfactor_k_db = 9.0\n'
        )
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "e.toml"
            ruta.write_text(texto, encoding="utf-8")
            esc = cargar_escenario(ruta)
        self.assertEqual(esc.medicion, ParametrosMedicion(-22.5, 2.0))
        self.assertEqual((esc.propagacion.desvanecimiento, esc.propagacion.factor_k_db), ("rician", 9.0))


if __name__ == "__main__":
    unittest.main()

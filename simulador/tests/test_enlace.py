import math
import unittest
from pathlib import Path

import numpy as np

from lorasim import enlace, geometria, propagacion
from lorasim.config import cargar_escenario
from lorasim.enlace import Geometria, Radio
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.propagacion import ModeloPropagacion

CONFIG_A = Path(__file__).resolve().parents[1] / "configs" / "escenario_A_terrestre.toml"


class PropagacionTest(unittest.TestCase):
    def test_fspl_coincide_con_formula_en_km_mhz(self):
        # ITU-R P.525-5, ec. (6): L = 32.4 + 20 log10(f_MHz) + 20 log10(d_km).
        # Se usa la constante exacta (32.448) para verificar a 0.01 dB.
        esperado = 32.45 + 20 * math.log10(915) + 20 * math.log10(5)
        self.assertAlmostEqual(float(propagacion.perdida_espacio_libre_db(5000, 915e6)), esperado, places=2)

    def test_log_distancia_con_n2_es_espacio_libre(self):
        d = np.array([10, 100, 1000, 10000])
        np.testing.assert_allclose(
            propagacion.perdida_log_distancia_db(d, 915e6, n=2.0),
            propagacion.perdida_espacio_libre_db(d, 915e6),
        )

    def test_dos_rayos_es_continuo_en_cruce(self):
        d_c = propagacion.distancia_cruce_dos_rayos(1.0, 10.0, 915e6)
        izq = propagacion.perdida_dos_rayos_db(d_c * (1 - 1e-9), 1.0, 10.0, 915e6)
        der = propagacion.perdida_dos_rayos_db(d_c * (1 + 1e-9), 1.0, 10.0, 915e6)
        self.assertAlmostEqual(float(izq), float(der), places=4)

    def test_modelo_invalido(self):
        with self.assertRaises(ValueError):
            ModeloPropagacion(tipo="okumura")

    def test_vegetacion_y_atmosfera_se_suman_a_la_perdida(self):
        base = ModeloPropagacion(tipo="espacio_libre")
        con_terminos = ModeloPropagacion(tipo="espacio_libre", perdida_vegetacion_db=4.0, perdida_atmosferica_db=0.5)
        d = np.array([100.0, 1e6])
        np.testing.assert_allclose(
            con_terminos.perdida_media_db(d, 915e6, 1.0, 10.0) - base.perdida_media_db(d, 915e6, 1.0, 10.0), 4.5
        )

    def test_perdida_atmosferica_nula_por_defecto_y_no_negativa(self):
        self.assertEqual(ModeloPropagacion().perdida_atmosferica_db, 0.0)
        with self.assertRaises(ValueError):
            ModeloPropagacion(perdida_atmosferica_db=-1.0)


class GeometriaTest(unittest.TestCase):
    def test_slant_range_y_elevacion(self):
        self.assertAlmostEqual(float(geometria.slant_range(4, 4, 1)), 5.0)
        self.assertAlmostEqual(float(geometria.angulo_elevacion_deg(1, 2, 1)), 45.0)

    def test_horizonte_radio(self):
        # Regla práctica: d [km] = 4.12 (sqrt(h1) + sqrt(h2)) con h en metros
        self.assertAlmostEqual(geometria.horizonte_radio_m(10, 1) / 1e3, 4.12 * (10**0.5 + 1), delta=0.05)

    def test_doppler_leo_500km(self):
        fd_max, rate_max, v = geometria.cotas_doppler_leo(500e3, 915e6)
        self.assertAlmostEqual(v, 7616, delta=5)
        self.assertAlmostEqual(fd_max, 21.5e3, delta=0.2e3)
        self.assertAlmostEqual(rate_max, 328, delta=5)

    def test_despeje_fresnel_disminuye_con_cultivo_mas_alto(self):
        bajo = geometria.despeje_fresnel_minimo(2000, 1.0, 10.0, 915e6, 0.2)
        alto = geometria.despeje_fresnel_minimo(2000, 1.0, 10.0, 915e6, 0.9)
        self.assertGreater(bajo, alto)


class EnlaceTest(unittest.TestCase):
    def setUp(self):
        self.radio = Radio()
        self.geo = Geometria()
        self.cfg = ConfiguracionLoRa(sf=7)

    def test_balance_de_potencia(self):
        prop = ModeloPropagacion(tipo="espacio_libre")
        r = enlace.evaluar_enlace(1000, self.cfg, self.radio, self.geo, prop)
        perdida = float(propagacion.perdida_espacio_libre_db(r["slant_range_m"][0], 915e6))
        esperado = 14 + 2.15 + 3 - perdida - 2
        self.assertAlmostEqual(float(r["pr_dbm"][0]), esperado, places=9)
        self.assertAlmostEqual(float(r["margen_db"][0]), float(r["snr_db"][0]) + 7.5, places=9)

    def test_probabilidad_recepcion(self):
        self.assertEqual(float(enlace.probabilidad_recepcion(0.1, 0)), 1.0)
        self.assertEqual(float(enlace.probabilidad_recepcion(-0.1, 0)), 0.0)
        self.assertAlmostEqual(float(enlace.probabilidad_recepcion(0, 6)), 0.5)
        self.assertAlmostEqual(float(enlace.probabilidad_recepcion(6, 6)), 0.8413, places=4)

    def test_alcance_maximo_coincide_con_margen_cero(self):
        prop = ModeloPropagacion(tipo="log_distancia", exponente=2.8)
        d = enlace.alcance_maximo_m(self.cfg, self.radio, self.geo, prop)
        m = enlace.evaluar_enlace(d, self.cfg, self.radio, self.geo, prop)["margen_db"][0]
        self.assertAlmostEqual(float(m), 0.0, delta=0.01)

    def test_alcance_crece_con_sf(self):
        prop = ModeloPropagacion()
        alcances = [
            enlace.alcance_maximo_m(ConfiguracionLoRa(sf=sf), self.radio, self.geo, prop) for sf in range(7, 13)
        ]
        self.assertEqual(alcances, sorted(alcances))


class ConfigTest(unittest.TestCase):
    def test_carga_escenario_A(self):
        esc = cargar_escenario(CONFIG_A)
        self.assertEqual(esc.lora.sf, 7)
        self.assertEqual(esc.barrido.sfs, (7, 8, 9, 10, 11, 12))
        self.assertEqual(len(esc.sha256), 64)
        self.assertEqual(esc.con_sf(12).sf, 12)


if __name__ == "__main__":
    unittest.main()

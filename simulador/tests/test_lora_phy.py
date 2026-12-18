import unittest

from lorasim import lora_phy
from lorasim.lora_phy import ConfiguracionLoRa


class TiempoEnAireTest(unittest.TestCase):
    """Valores de referencia calculados a mano con la fórmula del datasheet SX1276
    y coincidentes con la calculadora de Semtech (payload PHY de 20 bytes)."""

    def test_sf7_bw125_cr45(self):
        cfg = ConfiguracionLoRa(sf=7, bw_hz=125e3, cr=1)
        self.assertEqual(lora_phy.simbolos_payload(cfg, 20), 43)
        self.assertAlmostEqual(lora_phy.tiempo_en_aire(cfg, 20), 56.576e-3, places=6)

    def test_sf10_bw125_sin_ldro(self):
        cfg = ConfiguracionLoRa(sf=10, bw_hz=125e3, cr=1)
        self.assertFalse(lora_phy.ldro_activo(cfg))
        self.assertAlmostEqual(lora_phy.tiempo_en_aire(cfg, 20), 370.688e-3, places=6)

    def test_sf12_bw125_activa_ldro(self):
        cfg = ConfiguracionLoRa(sf=12, bw_hz=125e3, cr=1)
        self.assertTrue(lora_phy.ldro_activo(cfg))
        self.assertEqual(lora_phy.simbolos_payload(cfg, 20), 28)
        self.assertAlmostEqual(lora_phy.tiempo_en_aire(cfg, 20), 1318.912e-3, places=6)

    def test_ldro_no_se_activa_en_sf12_bw500(self):
        cfg = ConfiguracionLoRa(sf=12, bw_hz=500e3)
        self.assertFalse(lora_phy.ldro_activo(cfg))

    def test_toa_crece_con_payload_y_sf(self):
        for sf in range(7, 12):
            a = ConfiguracionLoRa(sf=sf)
            b = ConfiguracionLoRa(sf=sf + 1)
            self.assertLess(lora_phy.tiempo_en_aire(a, 20), lora_phy.tiempo_en_aire(b, 20))
        cfg = ConfiguracionLoRa()
        toas = [lora_phy.tiempo_en_aire(cfg, n) for n in range(0, 256)]
        self.assertEqual(toas, sorted(toas))

    def test_payload_fuera_de_rango(self):
        with self.assertRaises(ValueError):
            lora_phy.tiempo_en_aire(ConfiguracionLoRa(), 256)

    def test_payload_maximo_por_dwell(self):
        # SF10 admite 20 bytes en 400 ms; SF11 sólo un paquete vacío y SF12 ninguno.
        self.assertGreaterEqual(lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=10), 0.4), 20)
        self.assertIsNone(lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=11), 0.4))
        self.assertIsNone(lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=12), 0.4))


class SensibilidadTest(unittest.TestCase):
    def test_sensibilidad_sf7_y_sf12(self):
        # -174 + 10 log10(125e3) + 6 + SNR_req
        self.assertAlmostEqual(lora_phy.sensibilidad_dbm(ConfiguracionLoRa(sf=7)), -124.53, places=2)
        self.assertAlmostEqual(lora_phy.sensibilidad_dbm(ConfiguracionLoRa(sf=12)), -137.03, places=2)

    def test_tasa_bits_sf7(self):
        self.assertAlmostEqual(lora_phy.tasa_bits_nominal(ConfiguracionLoRa(sf=7)), 5468.75, places=2)

    def test_validaciones(self):
        with self.assertRaises(ValueError):
            ConfiguracionLoRa(sf=13)
        with self.assertRaises(ValueError):
            ConfiguracionLoRa(cr=5)
        with self.assertRaises(ValueError):
            ConfiguracionLoRa(sf=6, header_explicito=True)


class InmunidadDopplerTest(unittest.TestCase):
    def test_presupuesto_ejemplo_an1200_80(self):
        # AN1200.80, sec. 2.1: 868 MHz, 125 kHz, 25 ppm en el nodo y 5 ppm en la gateway
        # dejan 5.21 kHz de margen para el Doppler.
        self.assertAlmostEqual(lora_phy.presupuesto_doppler_hz(125e3, 868e6, 25, 5), 5210, delta=1)

    def test_deriva_tolerable_por_generacion(self):
        cfg7, cfg12 = ConfiguracionLoRa(sf=7), ConfiguracionLoRa(sf=12)
        self.assertAlmostEqual(lora_phy.deriva_maxima_paquete_hz(cfg7), 125e3 / 384, places=6)
        self.assertAlmostEqual(lora_phy.deriva_maxima_simbolo_hz(cfg12), 3.0518, places=3)
        # La tolerancia cae a la mitad por cada SF adicional.
        self.assertAlmostEqual(
            lora_phy.deriva_maxima_paquete_hz(cfg7) / lora_phy.deriva_maxima_paquete_hz(cfg12), 32.0
        )


if __name__ == "__main__":
    unittest.main()

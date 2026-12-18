import unittest

from lorasim import lora_phy, paquetes
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.paquetes import Campo, FormatoPaquete


class CargaTest(unittest.TestCase):
    def test_muestra_alineada_a_byte(self):
        self.assertEqual(paquetes.bytes_carga(1, 12), 12)
        self.assertEqual(paquetes.bytes_carga(4, 12), 48)

    def test_muestra_de_91_bits_empaquetada(self):
        b = 91 / 8
        self.assertEqual(paquetes.bits_carga(1, b), 91)
        self.assertEqual(paquetes.bytes_carga(1, b), 12)  # ceil(91/8)
        self.assertEqual(paquetes.bytes_carga(2, b), 23)  # ceil(182/8), no 24
        self.assertEqual(paquetes.bytes_carga(8, b), 91)

    def test_muestra_de_referencia_de_53_bits(self):
        # Cinco variables del firmware del INTA (48 bits) y una bandera por variable.
        b = paquetes.BYTES_MUESTRA_REFERENCIA
        self.assertEqual(paquetes.bits_carga(1, b), 53)
        self.assertEqual(paquetes.bytes_carga(1, b), 7)  # ceil(53/8)
        self.assertEqual(paquetes.bytes_carga(2, b), 14)  # ceil(106/8)

    def test_niveles_y_bits_de_una_variable(self):
        # -20 a 50 °C con 0.1 °C: 701 niveles, 10 bits; 0 a 3300 mV con 1 mV: 3301 niveles, 12 bits.
        temp = paquetes.Variable("T", -20, 50, 0.1, "C")
        self.assertEqual((temp.niveles, temp.bits), (701, 10))
        sonda = paquetes.Variable("V", 0, 3300, 1, "mV")
        self.assertEqual((sonda.niveles, sonda.bits), (3301, 12))
        # 256 niveles entran justo en 8 bits; 257 necesitan 9.
        self.assertEqual(paquetes.Variable("x", 0, 255, 1, "").bits, 8)
        self.assertEqual(paquetes.Variable("x", 0, 256, 1, "").bits, 9)
        with self.assertRaises(ValueError):
            paquetes.Variable("x", 1, 0, 1, "")

    def test_tamano_de_las_muestras_sale_de_sus_variables(self):
        # Referencia: 10 + 8 + 8 + 10 + 12 = 48 bits y 5 banderas. Ampliada: 77 bits y 8 banderas.
        self.assertEqual(sum(v.bits for v in paquetes.VARIABLES_REFERENCIA), 48)
        self.assertEqual(paquetes.BITS_MUESTRA_REFERENCIA, 53)
        self.assertEqual(sum(v.bits for v in paquetes.VARIABLES_AMPLIADA), 77)
        self.assertEqual(paquetes.BITS_MUESTRA_AMPLIADA, 85)

    def test_muestra_ampliada_de_85_bits(self):
        b = paquetes.BYTES_MUESTRA_AMPLIADA
        self.assertEqual(paquetes.bits_carga(1, b), 85)
        self.assertEqual(paquetes.bytes_carga(1, b), 11)  # ceil(85/8)
        self.assertEqual(paquetes.bytes_carga(2, b), 22)  # ceil(170/8)

    def test_argumentos_invalidos(self):
        for n, b in ((0, 12), (-1, 12), (1.5, 12), (1, 0), (1, -2), (1, 11.3)):
            with self.assertRaises(ValueError):
                paquetes.bytes_carga(n, b)


class FormatosTest(unittest.TestCase):
    def test_headers_por_defecto(self):
        f = paquetes.formatos_referencia()
        self.assertEqual(f["A"].bytes_header, 4)
        self.assertEqual(f["B"].bytes_header, 8)
        self.assertEqual(f["C"].bytes_header, 4)

    def test_header_primario_ccsds_es_de_6_bytes(self):
        self.assertEqual(sum(c.bits for c in paquetes.HEADER_PRIMARIO_CCSDS), 48)
        self.assertEqual(paquetes.formato_b(bits_tiempo=0).bytes_header, 6)

    def test_tamano_total_sigue_la_ecuacion(self):
        # L(K) = L_hdr + ceil(K b_s / 8) + L_int
        for nombre, fmt in paquetes.formatos_referencia(integridad_bytes=2).items():
            for k in (1, 2, 5):
                for b in (10, 11.375, 12):
                    esperado = fmt.bytes_header + paquetes.bytes_carga(k, b) + 2
                    self.assertEqual(fmt.bytes_totales(k, b), esperado, nombre)

    def test_valores_de_referencia_una_muestra(self):
        # Muestra de 53 bits (7 B) sin LoRaWAN: A y C 11 B, B 15 B, M 7 B.
        b = paquetes.BYTES_MUESTRA_REFERENCIA
        f = paquetes.formatos_referencia()
        self.assertEqual(f["A"].bytes_totales(1, b), 11)
        self.assertEqual(f["B"].bytes_totales(1, b), 15)
        self.assertEqual(f["C"].bytes_totales(1, b), 11)
        self.assertEqual(f["M"].bytes_totales(1, b), 7)
        # Con LoRaWAN se suman 13 B a todos.
        for nombre, esperado in (("A", 24), ("B", 28), ("C", 24), ("M", 20)):
            self.assertEqual(f[nombre].con_pila("lorawan").bytes_totales(1, b), esperado, nombre)

    def test_valores_de_la_muestra_ampliada(self):
        # Muestra de 85 bits (11 B) con LoRaWAN: A y C 28 B, B 32 B, M 24 B.
        b = paquetes.BYTES_MUESTRA_AMPLIADA
        f = paquetes.formatos_referencia()
        for nombre, esperado in (("A", 28), ("B", 32), ("C", 28), ("M", 24)):
            self.assertEqual(f[nombre].con_pila("lorawan").bytes_totales(1, b), esperado, nombre)

    def test_c_iguala_a_en_el_aire_y_supera_a_b_en_la_gateway(self):
        a, b, c = (paquetes.formatos_referencia()[k] for k in "ABC")
        for k in (1, 3, 8):
            self.assertEqual(c.bytes_totales(k, 12), a.bytes_totales(k, 12))
            self.assertEqual(c.bytes_totales_gateway(k, 12), 10 + 12 * k)
            self.assertGreaterEqual(c.bytes_totales_gateway(k, 12), b.bytes_totales(k, 12))
        # A y B no cambian de tamaño en la gateway.
        self.assertEqual(a.bytes_totales_gateway(2, 12), a.bytes_totales(2, 12))
        self.assertEqual(b.bytes_totales_gateway(2, 12), b.bytes_totales(2, 12))

    def test_anchos_de_campo_parametrizables(self):
        fmt = paquetes.formato_a(bits_id=7, bits_secuencia=6, bits_tiempo=12)
        self.assertEqual(fmt.bits_header, 25)
        self.assertEqual(fmt.bytes_header, 4)
        self.assertEqual(paquetes.formato_a(bits_id=16).bytes_header, 5)

    def test_integridad(self):
        fmt = paquetes.formato_a()
        self.assertEqual(fmt.con_integridad(2).bytes_totales(1, 12), fmt.bytes_totales(1, 12) + 2)
        self.assertEqual(fmt.integridad_bytes, 0)
        with self.assertRaises(ValueError):
            fmt.con_integridad(-1)

    def test_campo_invalido(self):
        with self.assertRaises(ValueError):
            Campo("vacio", 0)


class EficienciaTest(unittest.TestCase):
    def test_definicion(self):
        fmt = paquetes.formato_a()
        self.assertAlmostEqual(fmt.eficiencia(1, 12), 12 / 16)
        self.assertAlmostEqual(fmt.eficiencia(1, 11.375), 91 / (8 * 16))

    def test_crece_con_k_y_a_es_mas_eficiente_que_b(self):
        a, b = paquetes.formato_a(), paquetes.formato_b()
        ef = [a.eficiencia(k, 12) for k in range(1, 10)]
        self.assertEqual(ef, sorted(ef))
        self.assertLess(ef[-1], 1.0)
        for k in range(1, 10):
            self.assertGreater(a.eficiencia(k, 12), b.eficiencia(k, 12))


class MuestrasMaximasTest(unittest.TestCase):
    def test_coherente_con_bytes_totales(self):
        for fmt in paquetes.formatos_referencia(integridad_bytes=2).values():
            for b in (10, 11.375, 12):
                for l_max in (8, 16, 24, 51, 115, 255):
                    k = fmt.muestras_maximas(b, l_max)
                    if k > 0:
                        self.assertLessEqual(fmt.bytes_totales(k, b), l_max)
                    self.assertGreater(fmt.bytes_totales(k + 1, b), l_max)

    def test_no_entra_ninguna(self):
        self.assertEqual(paquetes.formato_b().muestras_maximas(12, 8), 0)
        self.assertEqual(paquetes.formato_b().muestras_maximas(12, 4), 0)

    def test_con_restriccion_de_dwell(self):
        # SF10, BW 125 kHz, dwell de 400 ms: 24 bytes como máximo (bitácora).
        cfg = ConfiguracionLoRa(sf=10)
        l_max = lora_phy.payload_maximo_por_dwell(cfg, 0.4)
        self.assertEqual(l_max, 24)
        # Sin LoRaWAN: 20 B para muestras con A y 16 B con B.
        b = paquetes.BYTES_MUESTRA_AMPLIADA
        self.assertEqual(paquetes.formato_a().muestras_maximas(b, l_max), 1)
        self.assertEqual(paquetes.formato_b().muestras_maximas(b, l_max), 1)
        b = paquetes.BYTES_MUESTRA_REFERENCIA
        self.assertEqual(paquetes.formato_a().muestras_maximas(b, l_max), 3)
        self.assertEqual(paquetes.formato_b().muestras_maximas(b, l_max), 2)
        # En SF7 entran varias muestras por paquete y A agrupa al menos tantas como B.
        l_max = lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=7), 0.4)
        self.assertGreaterEqual(
            paquetes.formato_a().muestras_maximas(b, l_max),
            paquetes.formato_b().muestras_maximas(b, l_max),
        )


class IntegracionPhyTest(unittest.TestCase):
    def test_tiempo_en_aire_no_decrece_con_el_overhead(self):
        b = paquetes.BYTES_MUESTRA_REFERENCIA
        for sf in range(7, 13):
            cfg = ConfiguracionLoRa(sf=sf)
            toa_a = lora_phy.tiempo_en_aire(cfg, paquetes.formato_a().bytes_totales(1, b))
            toa_b = lora_phy.tiempo_en_aire(cfg, paquetes.formato_b().bytes_totales(1, b))
            self.assertLessEqual(toa_a, toa_b)

    def test_formato_generico(self):
        fmt = FormatoPaquete("X", (Campo("id", 4), Campo("seq", 5)))
        self.assertEqual(fmt.bytes_header, 2)
        self.assertEqual(fmt.bytes_totales(3, 2), 8)


class LoRaWANTest(unittest.TestCase):
    def test_overhead_de_13_bytes(self):
        # MHDR 1 + FHDR sin FOpts 7 (DevAddr 4, FCtrl 1, FCnt 2) + FPort 1 + MIC 4.
        self.assertEqual(paquetes.OVERHEAD_LORAWAN_BYTES, 13)
        self.assertEqual(paquetes.OVERHEAD_PILA_BYTES, {"lorawan": 13, "lora": 0})

    def test_con_pila(self):
        a = paquetes.formato_a()
        self.assertEqual(a.con_pila("lorawan").bytes_mac, 13)
        self.assertEqual(a.con_pila("lora").bytes_mac, 0)
        self.assertEqual(a.con_pila("lorawan").bytes_aplicacion(1, 12), a.bytes_totales(1, 12))
        with self.assertRaises(ValueError):
            a.con_pila("zigbee")
        with self.assertRaises(ValueError):
            FormatoPaquete("X", (), bytes_mac=-1)

    def test_la_gateway_no_reenvia_el_overhead_de_lorawan(self):
        for f in paquetes.formatos_referencia().values():
            con = f.con_pila("lorawan")
            self.assertEqual(con.bytes_totales_gateway(2, 12), f.bytes_totales_gateway(2, 12), f.nombre)
            self.assertEqual(con.bytes_totales(2, 12), f.bytes_totales(2, 12) + 13, f.nombre)

    def test_eficiencia_sobre_el_payload_phy(self):
        m = paquetes.formato_m().con_pila("lorawan")
        self.assertAlmostEqual(m.eficiencia(1, 85 / 8), 85 / (8 * 24))

    def test_payload_de_aplicacion_maximo_de_au915_con_dwell(self):
        # LoRaWAN Regional Parameters RP002-1.0.5, Tabla 45 (UplinkDwellTime = 1):
        # N = 242, 125, 53 y 11 B para DR5..DR2 = SF7..SF10 con 125 kHz.
        for sf, n in ((7, 242), (8, 125), (9, 53), (10, 11)):
            maximo = lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=sf), 0.4)
            self.assertEqual(maximo - paquetes.OVERHEAD_LORAWAN_BYTES, n, sf)

    def test_sf10_solo_admite_el_formato_m_con_85_bits(self):
        maximo = lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=10), 0.4)  # 24 B
        f = {k: v.con_pila("lorawan") for k, v in paquetes.formatos_referencia().items()}
        self.assertEqual(f["M"].muestras_maximas(85 / 8, maximo), 1)
        self.assertEqual(f["M"].muestras_maximas(88 / 8, maximo), 1)  # 88 bits es el máximo
        self.assertEqual(f["M"].muestras_maximas(89 / 8, maximo), 0)
        self.assertEqual(f["M"].muestras_maximas(91 / 8, maximo), 0)
        for nombre in "ABC":
            self.assertEqual(f[nombre].muestras_maximas(85 / 8, maximo), 0, nombre)
        # Sin LoRaWAN, el formato A con 91 bits sí entraba (16 B).
        self.assertEqual(paquetes.formato_a().muestras_maximas(91 / 8, maximo), 1)

    def test_sf10_admite_a_c_y_m_con_la_muestra_de_referencia(self):
        # 53 bits: A y C llegan justo a 24 B (56 bits de muestra como máximo); B no entra.
        maximo = lora_phy.payload_maximo_por_dwell(ConfiguracionLoRa(sf=10), 0.4)  # 24 B
        f = {k: v.con_pila("lorawan") for k, v in paquetes.formatos_referencia().items()}
        for nombre, esperado in (("A", 1), ("B", 0), ("C", 1), ("M", 1)):
            self.assertEqual(f[nombre].muestras_maximas(53 / 8, maximo), esperado, nombre)
        self.assertEqual(f["A"].muestras_maximas(56 / 8, maximo), 1)
        self.assertEqual(f["A"].muestras_maximas(57 / 8, maximo), 0)


if __name__ == "__main__":
    unittest.main()

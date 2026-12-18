"""Pruebas de la configuración de los escenarios A, B, C y D.

Comprueban que cada archivo de configs/ respeta la tabla de escenarios de la
memoria, la permanencia de 400 ms (SUP-03) y las decisiones D-10, D-13 y D-14.
"""

import tempfile
import unittest
from pathlib import Path

from lorasim import geometria, lora_phy, normativa, paquetes
from lorasim.config import ParametrosPaquete, ParametrosRecepcion, ParametrosSimulacion, cargar_escenario, sha256_texto
from lorasim.trayectorias import TrayectoriaCircular, TrayectoriaGrilla, TrayectoriaRecta

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARCHIVOS = {
    "A": "escenario_A_terrestre.toml",
    "B": "escenario_B_dron.toml",
    "C": "escenario_C_globo.toml",
    "D": "escenario_D_leo.toml",
}

MINIMO = """
[escenario]
nombre = "minimo"
"""


def cargar_texto(texto: str):
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "escenario.toml"
        ruta.write_text(texto, encoding="utf-8")
        return cargar_escenario(ruta)


class EscenariosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.esc = {letra: cargar_escenario(CONFIGS / archivo) for letra, archivo in ARCHIVOS.items()}

    def test_nombres(self):
        nombres = [self.esc[letra].nombre for letra in "ABCD"]
        self.assertEqual(nombres, ["A_terrestre_baseline", "B_dron", "C_globo", "D_leo"])
        self.assertEqual(len({e.semilla for e in self.esc.values()}), 4)

    def test_las_secciones_del_baseline_no_cambiaron(self):
        a = self.esc["A"]
        self.assertEqual((a.lora.sf, a.geometria.h_gw_m, a.propagacion.tipo), (7, 10.0, "log_distancia"))
        self.assertEqual((a.barrido.puntos, a.barrido.dwell_max_s), (400, 0.4))
        # El baseline usa el paquete de la campaña (formato A con LoRaWAN), no un payload propio.
        self.assertEqual((a.paquete.formato, a.paquete.bytes_totales), ("A", 24))

    def test_a_gateway_estatica(self):
        a = self.esc["A"]
        self.assertIsNone(a.trayectoria)
        gateway = a.trayectoria_gateway()
        self.assertIsInstance(gateway, TrayectoriaRecta)
        self.assertEqual((gateway.v_m_s, gateway.h_gw_m, gateway.h_nodo_m), (0.0, a.geometria.h_gw_m, a.geometria.h_nodo_m))
        cin = gateway.evaluar([0.0, 1000.0])
        self.assertEqual(float(cin.v_radial_m_s[1]), 0.0)
        self.assertEqual(float(cin.a_radial_m_s2[1]), 0.0)
        self.assertEqual(a.recepcion.elevacion_min_deg, 0.0)

    def test_b_dron_dentro_de_la_tabla_de_escenarios(self):
        b = self.esc["B"]
        self.assertIsInstance(b.trayectoria, TrayectoriaGrilla)
        self.assertTrue(30 <= b.trayectoria.h_gw_m <= 120)
        self.assertTrue(5 <= b.trayectoria.v_m_s <= 15)
        self.assertEqual(b.trayectoria.h_gw_m, b.geometria.h_gw_m)
        self.assertEqual(b.trayectoria.n_pasadas, 4)
        # La corrida dura un vuelo completo y la grilla cubre el lote.
        self.assertAlmostEqual(b.simulacion.duracion_s, b.trayectoria.duracion_s)
        self.assertEqual((b.nodos.largo_m, b.nodos.ancho_m), (b.trayectoria.largo_m, b.trayectoria.ancho_m))

    def test_c_globo_dentro_de_la_tabla_de_escenarios(self):
        c = self.esc["C"]
        self.assertIsInstance(c.trayectoria, TrayectoriaCircular)
        self.assertTrue(18e3 <= c.trayectoria.h_gw_m <= 35e3)
        self.assertTrue(5 <= c.trayectoria.velocidad_m_s <= 30)
        # La ventana del nodo central entra completa en la corrida.
        ventana = c.trayectoria.ventana_analitica(c.recepcion.elevacion_min_deg)
        self.assertGreaterEqual(ventana.t_inicio_s, 0.0)
        self.assertLessEqual(ventana.t_fin_s, c.simulacion.duracion_s)

    def test_d_satelite_dentro_de_la_tabla_de_escenarios(self):
        d = self.esc["D"]
        self.assertIsInstance(d.trayectoria, TrayectoriaCircular)
        self.assertTrue(400e3 <= d.trayectoria.h_gw_m <= 800e3)
        self.assertIsNone(d.trayectoria.v_m_s)  # velocidad orbital
        self.assertAlmostEqual(d.trayectoria.velocidad_m_s, 7.5e3, delta=0.2e3)
        horizonte = d.trayectoria.ventana_analitica(0.0)
        self.assertGreaterEqual(horizonte.t_inicio_s, 0.0)
        self.assertLessEqual(horizonte.t_fin_s, d.simulacion.duracion_s)

    def test_tiempo_en_aire_de_referencia_hasta_400_ms(self):
        # SUP-03 y norma ENACOM-Q2-63.03: ninguna transmisión supera 0.4 s.
        for letra, esc in self.esc.items():
            t_aire = lora_phy.tiempo_en_aire(esc.lora, esc.paquete.bytes_totales)
            self.assertLessEqual(esc.barrido.dwell_max_s, 0.4, letra)
            self.assertLessEqual(t_aire, esc.barrido.dwell_max_s, letra)
            # Con LoRaWAN y la muestra de referencia, SF10 admite una muestra con A (24 B) y con M (20 B).
            esperado = (7, 8, 9, 10)
            self.assertEqual(normativa.sfs_admisibles(esc), esperado, letra)
            self.assertEqual(normativa.incumplimientos(esc, normativa.sfs_admisibles(esc)), [], letra)

    def test_d52_sub_banda_de_8_canales_como_sistema_hibrido(self):
        for letra, esc in self.esc.items():
            self.assertEqual(esc.trafico.n_canales, 8, letra)
            self.assertEqual(normativa.categoria(esc.trafico.n_canales), "hibrido", letra)

    def test_d13_gamma_cap_de_referencia(self):
        for letra, esc in self.esc.items():
            self.assertEqual(esc.interferencia.gamma_cap_db, 6.0, letra)
            self.assertEqual(esc.interferencia.nivel, 3, letra)

    def test_d14_referencia_de_frecuencia_y_receptor_son_parametros(self):
        d = self.esc["D"].recepcion
        self.assertEqual((d.ppm_tx, d.ppm_rx, d.criterio_deriva), (2.0, 2.0, "simbolo"))
        # Con esos parámetros el corrimiento de un pasaje LEO a 500 km entra en el presupuesto.
        doppler_max, _, _ = geometria.cotas_doppler_leo(500e3, 915e6)
        self.assertLess(doppler_max, lora_phy.presupuesto_doppler_hz(125e3, 915e6, d.ppm_tx, d.ppm_rx))
        for letra in "ABC":
            r = self.esc[letra].recepcion
            self.assertEqual((r.ppm_tx, r.ppm_rx, r.criterio_deriva), (25.0, 5.0, "paquete"), letra)

    def test_paquete_y_trafico_comunes(self):
        for letra, esc in self.esc.items():
            # 13 B de LoRaWAN + 53 bits de muestra (7 B) + 4 B de header del formato A; D usa M, sin header.
            self.assertEqual(esc.paquete.pila, "lorawan", letra)
            self.assertEqual(esc.paquete.formato, "M" if letra == "D" else "A", letra)
            self.assertEqual(esc.paquete.bytes_totales, 20 if letra == "D" else 24, letra)
            self.assertEqual(esc.paquete.bits_utiles, 53, letra)
            self.assertEqual(esc.simulacion.bits_por_muestra_ampliada, 85, letra)
            # Los TOML repiten el tamaño de las muestras: deben coincidir con el que dan sus variables.
            self.assertEqual(esc.paquete.bits_por_muestra, paquetes.BITS_MUESTRA_REFERENCIA, letra)
            self.assertEqual(esc.simulacion.bits_por_muestra_ampliada, paquetes.BITS_MUESTRA_AMPLIADA, letra)
            self.assertEqual(esc.trafico.periodo_s, 600.0, letra)  # SUP-02: firmware del INTA
            self.assertLessEqual(esc.trafico.jitter_s, esc.trafico.periodo_s - 20.0, letra)
            self.assertEqual(esc.radio.pt_dbm, 14.0, letra)


class CargaTest(unittest.TestCase):
    def test_escenario_minimo_usa_los_valores_por_defecto(self):
        esc = cargar_texto(MINIMO)
        self.assertIsNone(esc.trayectoria)
        self.assertEqual(esc.paquete, ParametrosPaquete())
        self.assertEqual(esc.recepcion, ParametrosRecepcion())
        self.assertEqual(esc.simulacion, ParametrosSimulacion())
        self.assertEqual(esc.interferencia.gamma_cap_db, 6.0)

    def test_trayectoria_toma_las_alturas_de_geometria(self):
        esc = cargar_texto(MINIMO + '[geometria]\nh_gw_m = 80.0\nh_nodo_m = 2.0\n[trayectoria]\ntipo = "recta"\nv_m_s = 12.0\nx0_m = -500.0\n')
        self.assertEqual(esc.trayectoria, TrayectoriaRecta(h_gw_m=80.0, v_m_s=12.0, x0_m=-500.0, h_nodo_m=2.0))
        propia = cargar_texto(MINIMO + '[trayectoria]\ntipo = "recta"\nv_m_s = 12.0\nh_gw_m = 45.0\n')
        self.assertEqual(propia.trayectoria.h_gw_m, 45.0)

    def test_trayectoria_desconocida(self):
        with self.assertRaisesRegex(ValueError, "trayectoria"):
            cargar_texto(MINIMO + '[trayectoria]\ntipo = "espiral"\n')
        with self.assertRaisesRegex(ValueError, "trayectoria"):
            cargar_texto(MINIMO + "[trayectoria]\nv_m_s = 5.0\n")

    def test_secciones_invalidas(self):
        with self.assertRaisesRegex(ValueError, "Formato"):
            cargar_texto(MINIMO + '[paquete]\nformato = "Z"\n')
        with self.assertRaisesRegex(ValueError, "deriva"):
            cargar_texto(MINIMO + '[recepcion]\ncriterio_deriva = "ninguno"\n')
        with self.assertRaises(ValueError):
            cargar_texto(MINIMO + "[simulacion]\nduracion_s = 0.0\n")
        with self.assertRaises(ValueError):
            cargar_texto(MINIMO + "[nodos]\nlargo_m = -1.0\n")

    def test_barrido_de_nodos_es_una_tupla(self):
        esc = cargar_texto(MINIMO + "[simulacion]\nn_nodos_barrido = [10, 100]\n")
        self.assertEqual(esc.simulacion.n_nodos_barrido, (10, 100))
        esc = cargar_texto(MINIMO + "[simulacion]\nn_muestras_barrido = [1, 4]\n")
        self.assertEqual(esc.simulacion.n_muestras_barrido, (1, 4))
        with self.assertRaises(ValueError):
            cargar_texto(MINIMO + "[simulacion]\nn_muestras_barrido = [0]\n")

    def test_los_escenarios_barren_las_muestras_por_paquete(self):
        for archivo in ARCHIVOS.values():
            esc = cargar_escenario(CONFIGS / archivo)
            self.assertEqual(esc.simulacion.n_muestras_barrido, (1, 2, 4, 8, 16), archivo)


class ParametrosPaqueteTest(unittest.TestCase):
    def test_tamanos_por_formato(self):
        # Una muestra de 53 bits (7 B) con LoRaWAN (13 B): A y C llevan 4 B de header, B 8 B y M ninguno.
        self.assertEqual(ParametrosPaquete(formato="A").bytes_totales, 24)
        self.assertEqual(ParametrosPaquete(formato="B").bytes_totales, 28)
        self.assertEqual(ParametrosPaquete(formato="C").bytes_totales, 24)
        self.assertEqual(ParametrosPaquete(formato="M").bytes_totales, 20)
        self.assertEqual(ParametrosPaquete(formato="A", integridad_bytes=2).bytes_totales, 26)
        self.assertEqual(ParametrosPaquete(formato="A", bits_por_muestra=85).bytes_totales, 28)
        # Sin LoRaWAN no se suman los 13 B.
        self.assertEqual(ParametrosPaquete(formato="A", pila="lora").bytes_totales, 11)
        self.assertEqual(ParametrosPaquete(formato="A", bits_por_muestra=91, pila="lora").bytes_totales, 16)

    def test_pila_invalida_o_m_sin_lorawan(self):
        with self.assertRaises(ValueError):
            ParametrosPaquete(pila="zigbee")
        with self.assertRaises(ValueError):
            ParametrosPaquete(formato="M", pila="lora")

    def test_bits_utiles(self):
        # Dos muestras de 53 bits: 106 bits útiles en 13 + 4 + 14 = 31 B.
        p = ParametrosPaquete(n_muestras=2)
        self.assertEqual(p.bits_utiles, 106)
        self.assertEqual(p.bytes_totales, 31)
        self.assertEqual(p.formato_paquete().nombre, "A")


if __name__ == "__main__":
    unittest.main()


class HashConfiguracionTest(unittest.TestCase):
    """El hash registrado en los metadatos no depende de los fines de línea del archivo."""

    def test_crlf_y_lf_dan_el_mismo_hash(self):
        texto = '[simulacion]\nsemilla = 1\n'.encode("utf-8")
        self.assertEqual(sha256_texto(texto), sha256_texto(texto.replace(b"\n", b"\r\n")))
        self.assertNotEqual(sha256_texto(texto), sha256_texto(texto.replace(b"1", b"2")))

    def test_el_escenario_registra_el_hash_normalizado(self):
        ruta = CONFIGS / "escenario_B_dron.toml"
        with tempfile.TemporaryDirectory() as tmp:
            lf, crlf = Path(tmp) / "lf.toml", Path(tmp) / "crlf.toml"
            contenido = ruta.read_bytes().replace(b"\r\n", b"\n")
            lf.write_bytes(contenido)
            crlf.write_bytes(contenido.replace(b"\n", b"\r\n"))
            self.assertEqual(cargar_escenario(lf).sha256, cargar_escenario(crlf).sha256)

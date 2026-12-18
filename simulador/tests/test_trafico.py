import math
import unittest

import numpy as np

from lorasim import lora_phy, trafico
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.trafico import ParametrosTrafico


class GeneracionTest(unittest.TestCase):
    def test_sin_jitter_es_estrictamente_periodico(self):
        p = ParametrosTrafico(n_nodos=5, periodo_s=10.0)
        tx = trafico.generar_transmisiones(p, 1000.0, np.random.default_rng(1))
        self.assertEqual(len(tx), 5 * 100)
        for j in range(5):
            t = tx.t_s[tx.nodo == j]
            self.assertEqual(len(t), 100)
            self.assertTrue(0 <= t[0] < 10.0)
            np.testing.assert_allclose(np.diff(t), 10.0)

    def test_fases_distintas_y_uniformes(self):
        p = ParametrosTrafico(n_nodos=20_000, periodo_s=60.0)
        tx = trafico.generar_transmisiones(p, 60.0, np.random.default_rng(2))
        self.assertEqual(len(tx), 20_000)
        self.assertEqual(len(np.unique(tx.t_s)), 20_000)
        self.assertAlmostEqual(tx.t_s.mean(), 30.0, delta=0.5)
        self.assertAlmostEqual(tx.t_s.std(), 60.0 / math.sqrt(12), delta=0.3)

    def test_jitter_acotado(self):
        ts, jit = 10.0, 2.0
        p = ParametrosTrafico(n_nodos=4, periodo_s=ts, jitter_s=jit)
        tx = trafico.generar_transmisiones(p, 5000.0, np.random.default_rng(3))
        for j in range(4):
            t = tx.t_s[tx.nodo == j]
            desvio = np.diff(t) - ts  # delta_{m+1} - delta_m
            self.assertTrue(np.all(np.abs(desvio) < jit))
            self.assertGreater(np.abs(desvio).max(), 0.5 * jit)
            self.assertTrue(np.all(np.diff(t) > 0))
            # Retardo respecto de la grilla nominal del nodo: uniforme en [0, J).
            resto = (t - t[0]) % ts
            resto = np.minimum(resto, ts - resto)
            self.assertTrue(np.all(resto < jit))

    def test_ordenadas_y_dentro_de_la_duracion(self):
        p = ParametrosTrafico(n_nodos=30, periodo_s=7.0, jitter_s=7.0, n_canales=8)
        tx = trafico.generar_transmisiones(p, 100.0, np.random.default_rng(4))
        self.assertTrue(np.all(np.diff(tx.t_s) >= 0))
        self.assertTrue(np.all((tx.t_s >= 0) & (tx.t_s < 100.0)))
        self.assertEqual(len(tx.t_s), len(tx.nodo))
        self.assertEqual(len(tx.t_s), len(tx.canal))

    def test_sin_transitorio_inicial_con_jitter(self):
        # La tasa en el primer período debe ser la de régimen, N / T_s.
        p = ParametrosTrafico(n_nodos=20_000, periodo_s=10.0, jitter_s=10.0)
        tx = trafico.generar_transmisiones(p, 50.0, np.random.default_rng(6))
        cuenta, _ = np.histogram(tx.t_s, bins=10, range=(0.0, 50.0))
        np.testing.assert_allclose(cuenta, 10_000, rtol=0.04)

    def test_canales_uniformes(self):
        p = ParametrosTrafico(n_nodos=100, periodo_s=1.0, n_canales=8)
        tx = trafico.generar_transmisiones(p, 200.0, np.random.default_rng(5))
        cuenta = np.bincount(tx.canal, minlength=8)
        self.assertEqual(len(cuenta), 8)
        np.testing.assert_allclose(cuenta / len(tx), 1 / 8, atol=0.01)

    def test_reproducible_con_la_misma_semilla(self):
        p = ParametrosTrafico(n_nodos=10, periodo_s=5.0, jitter_s=1.0, n_canales=4)
        a = trafico.generar_transmisiones(p, 100.0, np.random.default_rng(42))
        b = trafico.generar_transmisiones(p, 100.0, np.random.default_rng(42))
        c = trafico.generar_transmisiones(p, 100.0, np.random.default_rng(43))
        np.testing.assert_array_equal(a.t_s, b.t_s)
        np.testing.assert_array_equal(a.canal, b.canal)
        self.assertFalse(np.array_equal(a.t_s, c.t_s))

    def test_parametros_invalidos(self):
        for kwargs in (
            {"n_nodos": 0},
            {"periodo_s": 0.0},
            {"jitter_s": -1.0},
            {"periodo_s": 10.0, "jitter_s": 11.0},
            {"n_canales": 0},
        ):
            with self.assertRaises(ValueError):
                ParametrosTrafico(**kwargs)
        with self.assertRaises(ValueError):
            trafico.generar_transmisiones(ParametrosTrafico(), 0.0, np.random.default_rng(0))


class CargaTest(unittest.TestCase):
    def test_carga_ofrecida(self):
        self.assertAlmostEqual(trafico.carga_ofrecida(100, 0.05, 10.0), 0.5)
        self.assertAlmostEqual(trafico.carga_ofrecida(100, 0.05, 10.0, n_canales=8), 0.0625)

    def test_caso_de_la_memoria(self):
        # 10 nodos, SF7, 20 bytes, T_s = 15 min: ciclo de trabajo de 6.3e-5 por nodo.
        toa = lora_phy.tiempo_en_aire(ConfiguracionLoRa(sf=7), 20)
        self.assertAlmostEqual(trafico.carga_ofrecida(1, toa, 900.0), 6.3e-5, delta=0.05e-5)
        g = trafico.carga_ofrecida(10, toa, 900.0)
        self.assertGreater(trafico.prob_exito_aloha(g), 0.998)

    def test_aloha(self):
        self.assertEqual(trafico.prob_exito_aloha(0.0), 1.0)
        self.assertAlmostEqual(trafico.prob_exito_aloha(0.5), math.exp(-1.0))
        np.testing.assert_allclose(
            trafico.prob_exito_aloha(np.array([0.1, 1.0])), np.exp([-0.2, -2.0])
        )

    def test_periodico_tiende_a_aloha(self):
        self.assertEqual(trafico.prob_exito_periodico(1, 0.05, 10.0), 1.0)
        self.assertAlmostEqual(trafico.prob_exito_periodico(2, 1.0, 10.0), 0.8)
        g = 0.25
        errores = []
        for n in (10, 100, 1000, 10_000):
            ps = trafico.prob_exito_periodico(n, g * 10.0 / n, 10.0)
            errores.append(abs(ps - trafico.prob_exito_aloha(g)))
        self.assertEqual(errores, sorted(errores, reverse=True))
        self.assertLess(errores[-1], 1e-4)


class ColisionTest(unittest.TestCase):
    def test_casos_a_mano(self):
        t = [0.0, 0.5, 2.0, 3.0, 10.0]
        np.testing.assert_array_equal(
            trafico.sin_colision(t, 1.0), [False, False, True, True, True]
        )

    def test_el_orden_de_entrada_no_importa(self):
        t = np.array([10.0, 3.0, 0.5, 2.0, 0.0])
        np.testing.assert_array_equal(
            trafico.sin_colision(t, 1.0), [True, True, False, True, False]
        )

    def test_canales_distintos_no_colisionan(self):
        np.testing.assert_array_equal(
            trafico.sin_colision([0.0, 0.5, 0.7], 1.0, canal=[0, 1, 0]), [False, True, False]
        )

    def test_duraciones_distintas(self):
        # El primer paquete, largo, tapa al tercero aunque el segundo ya terminó.
        np.testing.assert_array_equal(
            trafico.sin_colision([0.0, 1.0, 3.0, 6.0], [5.0, 0.5, 0.5, 0.5]),
            [False, False, False, True],
        )

    def test_vacio(self):
        self.assertEqual(len(trafico.sin_colision([], 1.0)), 0)


class VerificacionAlohaTest(unittest.TestCase):
    """La simulación debe reproducir P_s = exp(-2G) (memoria, Sección de tráfico)."""

    T_AIR = 0.05
    PERIODO = 10.0

    def _simular(self, n_nodos, n_canales, semilla, jitter=PERIODO, duracion=3000.0):
        p = ParametrosTrafico(
            n_nodos=n_nodos, periodo_s=self.PERIODO, jitter_s=jitter, n_canales=n_canales
        )
        return trafico.prob_exito_simulada(
            p, self.T_AIR, duracion, np.random.default_rng(semilla)
        )

    def test_un_canal(self):
        for n in (20, 50, 100, 200):
            g = trafico.carga_ofrecida(n, self.T_AIR, self.PERIODO)
            ps = self._simular(n, 1, semilla=100 + n)
            self.assertAlmostEqual(ps, trafico.prob_exito_aloha(g), delta=0.02, msg=f"N={n}")
            self.assertAlmostEqual(
                ps, trafico.prob_exito_periodico(n, self.T_AIR, self.PERIODO), delta=0.015
            )

    def test_varios_canales(self):
        n, n_ch = 400, 8
        g = trafico.carga_ofrecida(n, self.T_AIR, self.PERIODO, n_ch)
        self.assertAlmostEqual(g, 0.25)
        ps = self._simular(n, n_ch, semilla=7)
        self.assertAlmostEqual(ps, trafico.prob_exito_aloha(g), delta=0.02)

    def test_sin_jitter_promediando_fases(self):
        # Sin jitter cada par de nodos colisiona siempre o nunca: se promedian realizaciones.
        n = 50
        ps = np.mean(
            [self._simular(n, 1, semilla=s, jitter=0.0, duracion=100.0) for s in range(400)]
        )
        self.assertAlmostEqual(
            ps, trafico.prob_exito_periodico(n, self.T_AIR, self.PERIODO), delta=0.015
        )

    def test_un_solo_nodo_nunca_colisiona(self):
        self.assertEqual(self._simular(1, 1, semilla=0), 1.0)


if __name__ == "__main__":
    unittest.main()


class VentanaTest(unittest.TestCase):
    """Política "ventana": cada nodo transmite dentro de su ventana de visibilidad."""

    def parametros(self, **cambios):
        campos = dict(n_nodos=3, n_canales=64, politica="ventana", paquetes_por_ventana=3, separacion_s=20.0)
        campos.update(cambios)
        return ParametrosTrafico(**campos)

    def test_centro_alrededor_de_la_maxima_elevacion(self):
        ventanas = [[(100.0, 200.0)], [], [(500.0, 600.0), (700.0, 800.0)]]
        tx = trafico.generar_en_ventana(self.parametros(), ventanas, [150.0, None, 760.0], [0.1] * 3, np.random.default_rng(1))
        # El nodo sin ventana no transmite; el instante medio de cada paquete cae en t_c - 20, t_c y t_c + 20.
        self.assertEqual(len(tx), 6)
        self.assertEqual(set(tx.nodo.tolist()), {0, 2})
        np.testing.assert_allclose(tx.t_s[tx.nodo == 0] + 0.05, [130.0, 150.0, 170.0])
        np.testing.assert_allclose(tx.t_s[tx.nodo == 2] + 0.05, [740.0, 760.0, 780.0])
        self.assertTrue(np.all(np.diff(tx.t_s) >= 0))

    def test_uniforme_dentro_de_las_ventanas(self):
        ventanas = [[(0.0, 10.0), (100.0, 110.0)]]
        p = self.parametros(n_nodos=1, paquetes_por_ventana=400, ubicacion="uniforme")
        tx = trafico.generar_en_ventana(p, ventanas, [5.0], [1.0], np.random.default_rng(2))
        # El paquete entero entra en la ventana: el inicio está en [0, 9] o en [100, 109].
        dentro = ((tx.t_s >= 0) & (tx.t_s <= 9)) | ((tx.t_s >= 100) & (tx.t_s <= 109))
        self.assertTrue(dentro.all())
        self.assertTrue(0.4 < np.mean(tx.t_s < 50) < 0.6)

    def test_el_error_de_horario_es_comun_a_los_paquetes_de_un_nodo(self):
        p = self.parametros(n_nodos=1, error_horario_s=30.0)
        tx = trafico.generar_en_ventana(p, [[(0.0, 1000.0)]], [500.0], [0.1], np.random.default_rng(3))
        np.testing.assert_allclose(np.diff(tx.t_s), [20.0, 20.0])
        self.assertGreater(abs(tx.t_s[1] + 0.05 - 500.0), 1e-6)

    def test_validaciones(self):
        for cambios in ({"politica": "otra"}, {"ubicacion": "borde"}, {"paquetes_por_ventana": 0}, {"error_horario_s": -1.0}):
            with self.assertRaises(ValueError):
                self.parametros(**cambios)
        with self.assertRaises(ValueError):
            trafico.generar_en_ventana(self.parametros(), [[]], [None], [0.1], np.random.default_rng(1))

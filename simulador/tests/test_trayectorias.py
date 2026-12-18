import math
import unittest

import numpy as np

from lorasim import geometria, lora_phy, trayectorias
from lorasim.lora_phy import ConfiguracionLoRa
from lorasim.trayectorias import TrayectoriaCircular, TrayectoriaGrilla, TrayectoriaRecta, Ventana

F_HZ = 915e6


def derivada_numerica(funcion, t, paso_s=1e-2):
    """Derivada central de funcion(t) -> arreglo."""
    t = np.asarray(t, dtype=float)
    return (funcion(t + paso_s) - funcion(t - paso_s)) / (2 * paso_s)


def verificar_derivadas(caso, trayectoria, t, rtol=1e-6, atol=1e-6):
    """Comprueba v_r = -dR/dt y a_r = dv_r/dt contra derivadas numéricas."""
    cin = trayectoria.evaluar(t)
    v_r = -derivada_numerica(lambda x: trayectoria.evaluar(x).slant_range_m, t)
    a_r = derivada_numerica(lambda x: trayectoria.evaluar(x).v_radial_m_s, t)
    np.testing.assert_allclose(cin.v_radial_m_s, v_r, rtol=rtol, atol=atol)
    np.testing.assert_allclose(cin.a_radial_m_s2, a_r, rtol=rtol, atol=atol)
    caso.assertEqual(cin.t_s.shape, cin.slant_range_m.shape)


class TrayectoriaRectaTest(unittest.TestCase):
    def setUp(self):
        # Dron a 100 m, 15 m/s, que pasa a 30 m del nodo en t = 20 s.
        self.dron = TrayectoriaRecta(h_gw_m=100.0, v_m_s=15.0, x0_m=-300.0, y0_m=30.0, h_nodo_m=1.0)

    def test_punto_de_maximo_acercamiento(self):
        cin = self.dron.evaluar(20.0)
        self.assertAlmostEqual(float(cin.d_h_m[0]), 30.0)
        self.assertAlmostEqual(float(cin.slant_range_m[0]), math.hypot(30.0, 99.0))
        self.assertAlmostEqual(float(cin.elevacion_deg[0]), math.degrees(math.atan2(99.0, 30.0)))
        self.assertAlmostEqual(float(cin.v_radial_m_s[0]), 0.0)
        # En el máximo acercamiento a_r = -v^2 / R.
        self.assertAlmostEqual(float(cin.a_radial_m_s2[0]), -(15.0**2) / math.hypot(30.0, 99.0))

    def test_coincide_con_la_ecuacion_de_la_memoria(self):
        # d_h = sqrt(x^2 + y0^2), v_r = -x v / R (memoria, Ec. de trayectorias lineales).
        t = np.linspace(0, 40, 9)
        cin = self.dron.evaluar(t)
        x = -300.0 + 15.0 * t
        np.testing.assert_allclose(cin.d_h_m, np.hypot(x, 30.0))
        np.testing.assert_allclose(cin.slant_range_m, geometria.slant_range(cin.d_h_m, 100.0, 1.0))
        np.testing.assert_allclose(cin.v_radial_m_s, -x * 15.0 / cin.slant_range_m)

    def test_signo_y_simetria_de_la_velocidad_radial(self):
        cin = self.dron.evaluar([10.0, 30.0])
        self.assertGreater(cin.v_radial_m_s[0], 0)  # acercamiento
        self.assertAlmostEqual(float(cin.v_radial_m_s[0]), -float(cin.v_radial_m_s[1]))
        self.assertAlmostEqual(float(cin.slant_range_m[0]), float(cin.slant_range_m[1]))

    def test_derivadas_con_y_sin_velocidad_vertical(self):
        t = np.linspace(1, 39, 20)
        verificar_derivadas(self, self.dron, t)
        globo = TrayectoriaRecta(h_gw_m=20e3, v_m_s=10.0, x0_m=-40e3, y0_m=5e3, v_vertical_m_s=-3.0)
        verificar_derivadas(self, globo, np.linspace(100, 5000, 30))
        np.testing.assert_allclose(globo.evaluar([0.0, 1000.0]).h_gw_m, [20e3, 17e3])

    def test_doppler_del_dron_es_despreciable(self):
        # Bitácora (2026-10-18): unos 46 Hz con 15 m/s a 915 MHz.
        lejos = TrayectoriaRecta(h_gw_m=100.0, v_m_s=15.0, x0_m=-1e6)
        f_d = geometria.doppler_hz(lejos.evaluar(0.0).v_radial_m_s, F_HZ)
        self.assertAlmostEqual(float(f_d[0]), 45.8, delta=0.1)

    def test_validaciones(self):
        with self.assertRaises(ValueError):
            TrayectoriaRecta(h_gw_m=1.0, v_m_s=10.0, h_nodo_m=1.0)
        with self.assertRaises(ValueError):
            TrayectoriaRecta(h_gw_m=100.0, v_m_s=-1.0)
        with self.assertRaises(ValueError):  # el descenso llega a la altura del nodo
            TrayectoriaRecta(h_gw_m=100.0, v_m_s=5.0, v_vertical_m_s=-10.0).evaluar(10.0)


class TrayectoriaGrillaTest(unittest.TestCase):
    def setUp(self):
        # Cinco pasadas de 400 m separadas 50 m, centradas sobre el nodo.
        self.grilla = TrayectoriaGrilla(
            h_gw_m=50.0, v_m_s=10.0, largo_m=400.0, ancho_m=200.0, separacion_m=50.0, h_nodo_m=1.0
        )

    def test_recorrido(self):
        puntos = self.grilla.waypoints()
        self.assertEqual(self.grilla.n_pasadas, 5)
        self.assertEqual(puntos.shape, (10, 2))
        np.testing.assert_allclose(puntos[0], (-200.0, -100.0))
        np.testing.assert_allclose(puntos[-1], (200.0, 100.0))
        self.assertAlmostEqual(self.grilla.longitud_m, 5 * 400 + 4 * 50)
        self.assertAlmostEqual(self.grilla.duracion_s, 220.0)

    def test_extremos_y_paso_sobre_el_nodo(self):
        cin = self.grilla.evaluar([0.0, 110.0, 220.0])
        np.testing.assert_allclose(cin.d_h_m, [math.hypot(200, 100), 0.0, math.hypot(200, 100)], atol=1e-9)
        self.assertAlmostEqual(float(cin.slant_range_m[1]), 49.0)
        self.assertAlmostEqual(float(cin.elevacion_deg[1]), 90.0)
        self.assertAlmostEqual(float(cin.v_radial_m_s[1]), 0.0)

    def test_posicion_continua_y_rapidez_constante(self):
        t = np.arange(0, 220.0, 0.01)
        cin = self.grilla.evaluar(t)
        # |dR| <= v dt: no hay saltos de posición en los giros.
        self.assertLessEqual(float(np.max(np.abs(np.diff(cin.slant_range_m)))), 10.0 * 0.01 + 1e-9)
        self.assertLessEqual(float(np.max(np.abs(cin.v_radial_m_s))), 10.0)

    def test_derivadas_en_los_tramos_rectos(self):
        # Vértices en t = 40, 45, 85, 90, ... s; se evalúa lejos de ellos.
        verificar_derivadas(self, self.grilla, np.array([10.0, 42.0, 60.0, 100.0, 150.0, 200.0]))

    def test_una_ventana_por_pasada_cercana(self):
        # Con elevación mínima de 30 grados sólo se ve la gateway a menos de 49 / tan(30) = 84.9 m:
        # las pasadas en y = -50, 0 y 50 m.
        cin = self.grilla.evaluar(np.arange(0, 220.0, 0.05))
        ventanas = trayectorias.ventanas_visibilidad(cin, 30.0)
        self.assertEqual(len(ventanas), 3)
        radio = 49.0 / math.tan(math.radians(30.0))
        self.assertAlmostEqual(ventanas[1].duracion_s, 2 * radio / 10.0, delta=0.01)
        self.assertAlmostEqual(ventanas[0].duracion_s, 2 * math.sqrt(radio**2 - 50.0**2) / 10.0, delta=0.01)

    def test_instantes_fuera_del_recorrido(self):
        with self.assertRaises(ValueError):
            self.grilla.evaluar(221.0)
        with self.assertRaises(ValueError):
            self.grilla.evaluar(-1.0)

    def test_una_sola_pasada(self):
        recta = TrayectoriaGrilla(h_gw_m=50.0, v_m_s=10.0, largo_m=400.0, ancho_m=0.0, separacion_m=50.0)
        self.assertEqual(recta.n_pasadas, 1)
        equivalente = TrayectoriaRecta(h_gw_m=50.0, v_m_s=10.0, x0_m=-200.0)
        t = np.linspace(0, 40, 11)
        np.testing.assert_allclose(recta.evaluar(t).slant_range_m, equivalente.evaluar(t).slant_range_m)
        np.testing.assert_allclose(recta.evaluar(t).v_radial_m_s, equivalente.evaluar(t).v_radial_m_s, atol=1e-12)


class TrayectoriaCircularTest(unittest.TestCase):
    def test_pasaje_cenital_reproduce_cotas_doppler_leo(self):
        for h_m in (400e3, 500e3, 600e3, 800e3):
            with self.subTest(h_km=h_m / 1e3):
                fd_max, tasa_max, v = geometria.cotas_doppler_leo(h_m, F_HZ)
                sat = TrayectoriaCircular(h_gw_m=h_m)
                self.assertAlmostEqual(sat.velocidad_m_s, v, places=6)

                # Horizonte (elevación 0) a la entrada y a la salida, y cenit en t0.
                ventana = sat.ventana_analitica(0.0)
                cin = sat.evaluar([ventana.t_inicio_s, 0.0, ventana.t_fin_s])
                np.testing.assert_allclose(cin.elevacion_deg, [0.0, 90.0, 0.0], atol=1e-6)
                self.assertAlmostEqual(float(cin.slant_range_m[1]), h_m, places=3)
                f_d = geometria.doppler_hz(cin.v_radial_m_s, F_HZ)
                tasa = geometria.doppler_hz(cin.a_radial_m_s2, F_HZ)
                np.testing.assert_allclose(f_d, [fd_max, 0.0, -fd_max], rtol=1e-9, atol=1e-6)
                self.assertAlmostEqual(float(tasa[1]), -tasa_max, delta=1e-9 * tasa_max)

                # Sobre todo el pasaje visible, las cotas son efectivamente los máximos.
                t = np.linspace(ventana.t_inicio_s, ventana.t_fin_s, 2001)
                pasaje = sat.evaluar(t)
                f_d = np.abs(geometria.doppler_hz(pasaje.v_radial_m_s, F_HZ))
                tasa = np.abs(geometria.doppler_hz(pasaje.a_radial_m_s2, F_HZ))
                self.assertAlmostEqual(float(f_d.max()), fd_max, delta=1e-9 * fd_max)
                self.assertAlmostEqual(float(tasa.max()), tasa_max, delta=1e-9 * tasa_max)
                self.assertEqual(int(np.argmax(tasa)), 1000)

    def test_coincide_con_la_ecuacion_de_la_memoria(self):
        # cos(theta) = cos(beta) cos(omega (t - t0)); R y sin(eps) según la Ec. de órbita circular.
        sat = TrayectoriaCircular(h_gw_m=600e3, beta_deg=8.0, t0_s=120.0)
        t = np.linspace(-200, 500, 15)
        cin = sat.evaluar(t)
        r, r_t = geometria.RADIO_TIERRA_M + 600e3, geometria.RADIO_TIERRA_M
        cos_theta = math.cos(math.radians(8.0)) * np.cos(sat.velocidad_angular_rad_s * (t - 120.0))
        rango = np.sqrt(r**2 + r_t**2 - 2 * r * r_t * cos_theta)
        np.testing.assert_allclose(cin.slant_range_m, rango, rtol=1e-12)
        np.testing.assert_allclose(np.sin(np.radians(cin.elevacion_deg)), (r * cos_theta - r_t) / rango, atol=1e-12)
        np.testing.assert_allclose(cin.d_h_m, r_t * np.arccos(cos_theta), rtol=1e-9)

    def test_derivadas(self):
        sat = TrayectoriaCircular(h_gw_m=500e3, beta_deg=5.0)
        verificar_derivadas(self, sat, np.linspace(-400, 400, 41), rtol=1e-5, atol=1e-4)

    def test_periodo_orbital(self):
        sat = TrayectoriaCircular(h_gw_m=500e3)
        self.assertAlmostEqual(sat.periodo_s, 2 * math.pi * math.sqrt(sat.radio_m**3 / geometria.MU_TIERRA), places=6)
        self.assertAlmostEqual(sat.periodo_s / 60, 94.5, delta=0.1)

    def test_ventana_numerica_coincide_con_la_analitica(self):
        sat = TrayectoriaCircular(h_gw_m=500e3, beta_deg=5.0, t0_s=50.0)
        analitica = sat.ventana_analitica(10.0)
        numerica = trayectorias.ventanas_visibilidad(sat.evaluar(np.arange(-600.0, 700.0, 1.0)), 10.0)
        self.assertEqual(len(numerica), 1)
        self.assertAlmostEqual(numerica[0].t_inicio_s, analitica.t_inicio_s, delta=0.05)
        self.assertAlmostEqual(numerica[0].t_fin_s, analitica.t_fin_s, delta=0.05)
        # La ventana es simétrica respecto de t0 y se acorta al subir la elevación mínima.
        self.assertAlmostEqual((analitica.t_inicio_s + analitica.t_fin_s) / 2, 50.0)
        self.assertLess(sat.ventana_analitica(30.0).duracion_s, analitica.duracion_s)

    def test_desplazamiento_lateral(self):
        cenital = TrayectoriaCircular(h_gw_m=500e3)
        lateral = TrayectoriaCircular(h_gw_m=500e3, beta_deg=10.0)
        en_t0_lateral, en_t0_cenital = lateral.evaluar(0.0), cenital.evaluar(0.0)
        self.assertLess(float(en_t0_lateral.elevacion_deg[0]), 90.0)
        self.assertLess(abs(float(en_t0_lateral.a_radial_m_s2[0])), abs(float(en_t0_cenital.a_radial_m_s2[0])))
        self.assertLess(lateral.ventana_analitica(0.0).duracion_s, cenital.ventana_analitica(0.0).duracion_s)

    def test_pasaje_sin_visibilidad(self):
        # A 500 km el horizonte está a theta = acos(R_T / r) = 22 grados del punto subsatelital.
        sat = TrayectoriaCircular(h_gw_m=500e3, beta_deg=25.0)
        self.assertIsNone(sat.ventana_analitica(0.0))
        cin = sat.evaluar(np.arange(-900.0, 900.0, 5.0))
        self.assertEqual(trayectorias.ventanas_visibilidad(cin, 0.0), [])

    def test_validaciones(self):
        with self.assertRaises(ValueError):
            TrayectoriaCircular(h_gw_m=0.0)
        with self.assertRaises(ValueError):
            TrayectoriaCircular(h_gw_m=500e3, beta_deg=90.0)
        with self.assertRaises(ValueError):
            TrayectoriaCircular(h_gw_m=20e3, v_m_s=0.0)


VELOCIDAD_ANGULAR_TIERRA_RAD_S = 7.2921159e-5


def pasaje_vectorial(t_s, h_m, inclinacion_deg, latitud_deg, corrimiento_longitud_deg=0.0, w_tierra_rad_s=0.0):
    """Slant range [m] y elevación [grados] calculados con vectores de posición.

    Formulación independiente de TrayectoriaCircular: órbita circular de inclinación
    dada (nodo ascendente sobre el eje x) y nodo terrestre en la latitud indicada.
    Con corrimiento de longitud nulo, el satélite pasa por el cenit del nodo en t = 0.
    w_tierra_rad_s agrega la rotación terrestre, que el módulo no modela.
    """
    t = np.asarray(t_s, dtype=float)
    r = geometria.RADIO_TIERRA_M + h_m
    w = math.sqrt(geometria.MU_TIERRA / r**3)
    inc, lat = math.radians(inclinacion_deg), math.radians(latitud_deg)
    u_0 = math.asin(math.sin(lat) / math.sin(inc))
    lon_0 = math.atan2(math.sin(u_0) * math.cos(inc), math.cos(u_0)) + math.radians(corrimiento_longitud_deg)
    u = u_0 + w * t
    satelite = r * np.array([np.cos(u), np.sin(u) * math.cos(inc), np.sin(u) * math.sin(inc)])
    lon = lon_0 + w_tierra_rad_s * t
    cenit = np.array([math.cos(lat) * np.cos(lon), math.cos(lat) * np.sin(lon), np.full_like(t, math.sin(lat))])
    p = satelite - geometria.RADIO_TIERRA_M * cenit
    vertical = (p * cenit).sum(axis=0)
    horizontal = np.linalg.norm(p - vertical * cenit, axis=0)
    return np.linalg.norm(p, axis=0), np.degrees(np.arctan2(vertical, horizontal))


class AjustePasajeTest(unittest.TestCase):
    """ajustar_pasaje_circular recupera la órbita de un pasaje a partir de su distancia y elevación."""

    def test_recupera_la_orbita_con_ruido(self):
        rng = np.random.default_rng(20261211)
        t = np.arange(0.0, 136.0, 15.0)
        for beta_deg in (20.0, -20.0, 3.0):
            with self.subTest(beta_deg=beta_deg):
                real = TrayectoriaCircular(h_gw_m=900e3, beta_deg=beta_deg, t0_s=60.0)
                c = real.evaluar(t)
                ajuste = trayectorias.ajustar_pasaje_circular(
                    t, c.slant_range_m + rng.normal(0, 1e3, len(t)), c.elevacion_deg + rng.normal(0, 0.1, len(t))
                )
                self.assertAlmostEqual(ajuste.h_gw_m, 900e3, delta=5e3)
                self.assertAlmostEqual(ajuste.beta_deg, abs(beta_deg), delta=1.0)
                self.assertAlmostEqual(ajuste.t0_s, 60.0, delta=3.0)
                fd_real = geometria.doppler_hz(c.v_radial_m_s, 400e6)
                fd_ajuste = geometria.doppler_hz(ajuste.evaluar(t).v_radial_m_s, 400e6)
                np.testing.assert_allclose(fd_ajuste, fd_real, rtol=0, atol=60.0)

    def test_pasaje_que_no_incluye_la_maxima_elevacion(self):
        real = TrayectoriaCircular(h_gw_m=600e3, beta_deg=8.0, t0_s=0.0)
        t = np.arange(150.0, 300.0, 15.0)
        c = real.evaluar(t)
        ajuste = trayectorias.ajustar_pasaje_circular(t, c.slant_range_m, c.elevacion_deg)
        self.assertAlmostEqual(ajuste.h_gw_m, 600e3, delta=100.0)
        self.assertAlmostEqual(ajuste.beta_deg, 8.0, delta=0.05)
        self.assertAlmostEqual(ajuste.t0_s, 0.0, delta=0.5)

    def test_validaciones(self):
        with self.assertRaises(ValueError):
            trayectorias.ajustar_pasaje_circular([0.0, 15.0], [1e6, 1.1e6], [40.0, 38.0])
        with self.assertRaises(ValueError):
            trayectorias.ajustar_pasaje_circular([0.0, 15.0, 30.0], [1e6, 1.1e6], [40.0, 38.0, 35.0])


class ContrasteVectorialTest(unittest.TestCase):
    """TrayectoriaCircular frente a un modelo 3-D que no comparte sus expresiones cerradas."""

    LATITUD_DEG = -31.4  # Córdoba

    def test_pasaje_cenital_con_orbita_inclinada(self):
        t = np.linspace(-600, 600, 1201)
        for h_m in (400e3, 500e3, 800e3):
            with self.subTest(h_km=h_m / 1e3):
                rango, elevacion = pasaje_vectorial(t, h_m, 97.4, self.LATITUD_DEG)
                cin = TrayectoriaCircular(h_gw_m=h_m).evaluar(t)
                np.testing.assert_allclose(cin.slant_range_m, rango, rtol=0, atol=1e-6)
                np.testing.assert_allclose(cin.elevacion_deg, elevacion, rtol=0, atol=1e-6)

    def test_pasaje_lateral(self):
        # Órbita polar y nodo en el ecuador, corrido beta grados en longitud.
        t = np.linspace(-600, 600, 1201)
        for beta_deg in (3.0, 8.0, 15.0):
            with self.subTest(beta_deg=beta_deg):
                rango, elevacion = pasaje_vectorial(t, 500e3, 90.0, 0.0, corrimiento_longitud_deg=beta_deg)
                cin = TrayectoriaCircular(h_gw_m=500e3, beta_deg=beta_deg).evaluar(t)
                np.testing.assert_allclose(cin.slant_range_m, rango, rtol=0, atol=1e-6)
                np.testing.assert_allclose(cin.elevacion_deg, elevacion, rtol=0, atol=1e-6)

    def test_error_por_ignorar_la_rotacion_terrestre(self):
        # Pasaje cenital a 500 km sobre la latitud de Córdoba. Desvío, en porcentaje, del modelo con
        # rotación respecto del módulo: (Doppler máximo con elevación >= 0, tasa máxima, ventana).
        # Una órbita retrógrada aumenta la velocidad relativa; una prógrada la reduce.
        esperado = {97.4: (1.0, 2.0, -1.0), 51.6: (-4.0, -7.9, 4.2), 35.0: (-5.4, -10.5, 5.7)}
        fd_max, tasa_max, _ = geometria.cotas_doppler_leo(500e3, F_HZ)
        ventana = TrayectoriaCircular(h_gw_m=500e3).ventana_analitica(0.0)
        t = np.arange(-700.0, 700.0, 0.05)
        for inclinacion_deg, (d_fd, d_tasa, d_ventana) in esperado.items():
            with self.subTest(inclinacion_deg=inclinacion_deg):
                rango, elevacion = pasaje_vectorial(
                    t, 500e3, inclinacion_deg, self.LATITUD_DEG, w_tierra_rad_s=VELOCIDAD_ANGULAR_TIERRA_RAD_S
                )
                v_r = -np.gradient(rango, t)
                f_d = np.abs(geometria.doppler_hz(v_r, F_HZ))
                tasa = np.abs(geometria.doppler_hz(np.gradient(v_r, t), F_HZ))[2:-2]
                (visible,) = trayectorias.intervalos_sobre_umbral(t, elevacion, 0.0)
                self.assertAlmostEqual(100 * (f_d[elevacion >= 0].max() / fd_max - 1), d_fd, delta=0.1)
                self.assertAlmostEqual(100 * (tasa.max() / tasa_max - 1), d_tasa, delta=0.1)
                self.assertAlmostEqual(100 * (visible.duracion_s / ventana.duracion_s - 1), d_ventana, delta=0.1)


class GloboTest(unittest.TestCase):
    """Globo a 20 km con deriva de 10 m/s: tierra plana frente a Tierra esférica."""

    def setUp(self):
        self.plano = TrayectoriaRecta(h_gw_m=20e3, v_m_s=10.0, h_nodo_m=0.0)
        self.esferico = TrayectoriaCircular(h_gw_m=20e3, v_m_s=10.0)

    def test_ambos_modelos_coinciden_cerca_del_nadir(self):
        t = np.linspace(-500, 500, 21)  # hasta 5 km del nodo
        plano, esferico = self.plano.evaluar(t), self.esferico.evaluar(t)
        np.testing.assert_allclose(esferico.slant_range_m, plano.slant_range_m, rtol=1e-3)
        np.testing.assert_allclose(esferico.elevacion_deg, plano.elevacion_deg, atol=0.1)
        np.testing.assert_allclose(esferico.v_radial_m_s, plano.v_radial_m_s, atol=0.02)

    def test_la_tierra_plana_sobreestima_la_ventana_a_baja_elevacion(self):
        t = np.arange(-40e3, 40e3, 10.0)
        plana = trayectorias.ventanas_visibilidad(self.plano.evaluar(t), 5.0)
        self.assertEqual(len(plana), 1)
        self.assertAlmostEqual(plana[0].duracion_s, 2 * 20e3 / math.tan(math.radians(5.0)) / 10.0, delta=1.0)
        self.assertLess(self.esferico.ventana_analitica(5.0).duracion_s, plana[0].duracion_s)

    def test_horizonte_geometrico(self):
        # El arco hasta el horizonte coincide con horizonte_radio_m sin refracción (k = 1).
        ventana = self.esferico.ventana_analitica(0.0)
        cin = self.esferico.evaluar(ventana.t_fin_s)
        self.assertAlmostEqual(float(cin.elevacion_deg[0]), 0.0, places=6)
        self.assertAlmostEqual(float(cin.d_h_m[0]), geometria.horizonte_radio_m(20e3, 0.0, k=1), delta=5e3)


class VentanasTest(unittest.TestCase):
    def test_cruces_interpolados(self):
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        valor = np.array([-1.0, 1.0, 3.0, 1.0, -1.0])
        self.assertEqual(trayectorias.intervalos_sobre_umbral(t, valor, 0.0), [Ventana(0.5, 3.5)])
        self.assertEqual(trayectorias.intervalos_sobre_umbral(t, valor, 2.0), [Ventana(1.5, 2.5)])
        self.assertEqual(trayectorias.intervalos_sobre_umbral(t, valor, 5.0), [])

    def test_intervalos_truncados_en_los_bordes(self):
        t = np.arange(7.0)
        valor = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
        ventanas = trayectorias.intervalos_sobre_umbral(t, valor, 0.0)
        self.assertEqual(ventanas, [Ventana(0.0, 1.5), Ventana(3.5, 4.5), Ventana(5.5, 6.0)])
        self.assertAlmostEqual(sum(v.duracion_s for v in ventanas), 3.0)

    def test_siempre_visible(self):
        t = np.arange(5.0)
        self.assertEqual(trayectorias.intervalos_sobre_umbral(t, np.ones(5), 0.0), [Ventana(0.0, 4.0)])

    def test_entradas_invalidas(self):
        with self.assertRaises(ValueError):
            trayectorias.intervalos_sobre_umbral([0.0, 1.0], [1.0], 0.0)
        with self.assertRaises(ValueError):
            trayectorias.intervalos_sobre_umbral([0.0, 0.0, 1.0], [1.0, 1.0, 1.0], 0.0)


class CriteriosDopplerTest(unittest.TestCase):
    def setUp(self):
        self.sat = TrayectoriaCircular(h_gw_m=500e3)
        ventana = self.sat.ventana_analitica(0.0)
        self.pasaje = self.sat.evaluar(np.linspace(ventana.t_inicio_s, ventana.t_fin_s, 1001))
        self.cenit = self.sat.evaluar(0.0)

    def test_corrimiento_segun_la_referencia_de_frecuencia(self):
        cfg = ConfiguracionLoRa(sf=7)
        # Cristales de 25 + 5 ppm: quedan 3.8 kHz y el Doppler LEO (~21.6 kHz) sólo entra cerca del cenit.
        xtal = trayectorias.evaluar_doppler(self.pasaje, cfg, F_HZ, 20, 25, 5, "paquete")
        self.assertAlmostEqual(xtal.presupuesto_doppler_hz, lora_phy.presupuesto_doppler_hz(125e3, F_HZ, 25, 5))
        self.assertFalse(xtal.cumple_corrimiento[0])
        self.assertFalse(xtal.cumple_corrimiento[-1])
        self.assertTrue(xtal.cumple_corrimiento[500])
        np.testing.assert_array_equal(
            xtal.cumple_corrimiento, np.abs(xtal.f_doppler_hz) <= xtal.presupuesto_doppler_hz
        )
        # TCXO de 2 ppm en ambos extremos: quedan 27.6 kHz y se cumple en todo el pasaje.
        tcxo = trayectorias.evaluar_doppler(self.pasaje, cfg, F_HZ, 20, 2, 2, "paquete")
        self.assertTrue(tcxo.cumple_corrimiento.all())

    def test_deriva_en_el_cenit_reproduce_la_tabla_de_la_memoria(self):
        # Memoria, tabla de deriva por Doppler rate (500 km, 20 bytes): con receptores de primera
        # generación sólo SF7 a SF9; con los de última generación, todos salvo SF12.
        _, tasa_max, _ = geometria.cotas_doppler_leo(500e3, F_HZ)
        for sf in range(7, 13):
            cfg = ConfiguracionLoRa(sf=sf)
            paquete = trayectorias.evaluar_doppler(self.cenit, cfg, F_HZ, 20, 2, 2, "paquete")
            simbolo = trayectorias.evaluar_doppler(self.cenit, cfg, F_HZ, 20, 2, 2, "simbolo")
            self.assertAlmostEqual(float(paquete.deriva_hz[0]), tasa_max * lora_phy.tiempo_en_aire(cfg, 20), places=6)
            self.assertAlmostEqual(float(simbolo.deriva_hz[0]), tasa_max * lora_phy.duracion_simbolo(cfg), places=6)
            self.assertEqual(paquete.deriva_maxima_hz, lora_phy.deriva_maxima_paquete_hz(cfg))
            self.assertEqual(simbolo.deriva_maxima_hz, lora_phy.deriva_maxima_simbolo_hz(cfg))
            self.assertEqual(bool(paquete.cumple_deriva[0]), sf <= 9, msg=f"SF{sf} por paquete")
            self.assertEqual(bool(simbolo.cumple_deriva[0]), sf <= 11, msg=f"SF{sf} por símbolo")

    def test_cumple_combina_ambos_criterios(self):
        # SF10 con TCXO y receptor de primera generación: el corrimiento entra en todo el pasaje,
        # pero la deriva sólo se tolera lejos del cenit, donde la tasa de Doppler es menor.
        ev = trayectorias.evaluar_doppler(self.pasaje, ConfiguracionLoRa(sf=10), F_HZ, 20, 2, 2, "paquete")
        self.assertTrue(ev.cumple_corrimiento.all())
        self.assertFalse(ev.cumple[500])
        self.assertTrue(ev.cumple[0])
        np.testing.assert_array_equal(ev.cumple, ev.cumple_corrimiento & ev.cumple_deriva)

    def test_dron_peor_caso_del_escenario_b(self):
        # Dron a 30 m y 15 m/s que pasa sobre el nodo, con cristales de 25 + 5 ppm.
        dron = TrayectoriaRecta(h_gw_m=30.0, v_m_s=15.0, x0_m=-495.0)
        cin = dron.evaluar(np.linspace(0, 66, 201))  # la muestra 100 cae sobre el nodo
        # La tasa máxima es v^2 / R sobre el nodo: 15^2 / 29 m/s^2, unos 23.7 Hz/s.
        tasa_max = geometria.doppler_hz(15.0**2 / 29.0, F_HZ)
        for sf in range(7, 13):
            cfg = ConfiguracionLoRa(sf=sf)
            paquete = trayectorias.evaluar_doppler(cin, cfg, F_HZ, 20, 25, 5, "paquete")
            simbolo = trayectorias.evaluar_doppler(cin, cfg, F_HZ, 20, 25, 5, "simbolo")
            self.assertAlmostEqual(float(np.abs(paquete.tasa_doppler_hz_s).max()), float(tasa_max), places=6)
            # El corrimiento (46 Hz como máximo) entra siempre en el presupuesto.
            self.assertTrue(paquete.cumple_corrimiento.all())
            self.assertTrue(simbolo.cumple.all(), msg=f"SF{sf} por símbolo")
            # La deriva por paquete sólo se excede con SF12, cuyo tiempo en aire supera 1 s.
            self.assertEqual(bool(paquete.cumple.all()), sf <= 11, msg=f"SF{sf} por paquete")

    def test_criterio_desconocido(self):
        with self.assertRaises(ValueError):
            trayectorias.evaluar_doppler(self.cenit, ConfiguracionLoRa(), F_HZ, 20, 2, 2, "sx1302")


if __name__ == "__main__":
    unittest.main()
